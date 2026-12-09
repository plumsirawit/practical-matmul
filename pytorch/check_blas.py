"""Held-out SGEMM checks and matched eager workloads on the local XPU."""

import argparse
import json
import random
import statistics
import time

import torch
from torch.nn import functional as F

import practical_matmul_xpu as local


def oracle(a, b, addend, alpha, beta):
    aa, bb = a.cpu().double(), b.cpu().double()
    product = aa @ bb
    scale = abs(alpha) * (aa.abs() @ bb.abs())
    expected = alpha * product
    if beta != 0:
        other = addend.cpu().double()
        expected += beta * other
        scale += abs(beta) * other.abs()
    return expected, (1e-5 + 1e-5 * scale)


def verify(actual, expected, limit):
    error = ((actual.cpu().double() - expected).abs() / limit).max().item()
    if not error <= 1:
        raise AssertionError(f"FP64 tolerance exceeded ({error})")
    return error


def native(a, b, addend=None, alpha=1, beta=0, mode=1):
    result = torch.ops.practical_matmul.try_sgemm(a, b, addend, alpha, beta, mode)
    assert result is not None, "expected a native FP32 path"
    return result


def check_contract():
    a = torch.randint(-2, 3, (19, 81), device="xpu", dtype=torch.int32).float()[:, 1:75:2]
    b = torch.randint(-2, 3, (51, 51), device="xpu", dtype=torch.int32).float()[2:47, 4:41].T
    d = torch.randint(-2, 3, (a.size(0), 1), device="xpu", dtype=torch.int32).float()
    expected = (a.cpu().double() @ b.cpu().double()) * 2 - d.cpu().double() * 3
    assert torch.equal(native(a, b, d, 2, -3).cpu().double(), expected)
    # GEMM's beta=0 ignores the addend. Alpha=0 similarly skips the product.
    nan_add = torch.full((a.size(0), b.size(1)), float("nan"), device="xpu")
    assert torch.equal(native(a, b, nan_add).cpu().double(), a.cpu().double() @ b.cpu().double())
    assert torch.equal(native(torch.full_like(a, float("inf")), b, d, 0, 2).cpu(),
                       (2 * d.cpu()).expand(a.size(0), b.size(1)))
    # Transpose A, broadcast B across batches, and use a different bias per batch.
    a = torch.randn((5, 31, 17), device="xpu").transpose(-2, -1)
    b = torch.randn((1, 31, 23), device="xpu").expand(5, -1, -1)
    d = torch.randn((5, 1, 1), device="xpu")
    expected, limit = oracle(a, b, d, -0.75, 0.25)
    verify(native(a, b, d, -0.75, 0.25), expected, limit)
    verify(local.baddbmm(d, a, b, alpha=-0.75, beta=0.25, policy="native"), expected, limit)
    naive = local.matmul(a, b, policy="native")
    verify(naive, *oracle(a, b, None, 1, 0))
    a, b = [torch.randn(s, device="xpu") for s in ((3, 17, 32), (1, 32, 48))]
    b = b.expand(3, -1, -1)
    d = torch.randn((48,), device="xpu")
    verify(native(a, b, d, 0.75, -0.5), *oracle(a, b, d, 0.75, -0.5))
    verify(native(a, b), *oracle(a, b, None, 1, 0))
    # Rebind the input and check a value that triggers XMX's FP32 fallback.
    a, w, d = [torch.rand(s, device="xpu") - 0.5 for s in ((1024, 1024), (1024, 1024), (1024,))]
    w[0, 1] = 128.0
    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(stream):
        changed = a + 0.125
        result = native(changed, w.T, d, 0.5, 1)
        consumer = result + 0.125
    torch.xpu.current_stream().wait_stream(stream)
    verify(consumer - 0.125, *oracle(changed, w.T, d, 0.5, 1))
    prepared = local.PreparedLinear(w, d)
    other = local.PreparedLinear(w * 0.5, d)
    ref, limit = oracle(a, prepared.right, d, 1, 1)
    verify(prepared(a), ref, limit)
    verify(prepared(a), ref, limit)
    verify(other(a), *oracle(a, other.right, d, 1, 1))
    verify(prepared(a), ref, limit)
    old_version = prepared.right._version
    prepared.right[0, 0] += 64
    assert prepared.right._version > old_version
    verify(prepared(a), *oracle(a, prepared.right, d, 1, 1))
    empty_a = torch.empty((2, 0), device="xpu")
    empty_b = torch.empty((0, 3), device="xpu")
    assert torch.equal(local.mm(empty_a, empty_b, policy="native"), torch.mm(empty_a, empty_b))
    half_a, half_b = torch.ones((2, 3), device="xpu").half(), torch.ones((3, 4), device="xpu").half()
    assert torch.equal(local.mm(half_a, half_b, policy="native"), torch.mm(half_a, half_b))


def measure(label, shape, methods, repeats, seed, error, native_paths=None):
    order = list(methods.items())
    rng = random.Random(seed)
    samples = {name: [] for name in methods}
    for step in range(10 + repeats):
        rng.shuffle(order)
        for name, run in order:
            begin = time.perf_counter_ns()
            output = run()
            torch.xpu.current_stream().synchronize()
            elapsed = time.perf_counter_ns() - begin
            del output
            if step >= 10:
                samples[name].append(elapsed)
    medians = {name: statistics.median(times) for name, times in samples.items()}
    print(json.dumps({"op": label, "shape": shape, "seed": seed, "warmups": 10, "median_ns": medians,
                      "samples_ns": samples, "max_scaled_error": error, "torch": torch.__version__,
                      "onednn_math": torch.backends.mkldnn.matmul.fp32_precision,
                      "native_paths": native_paths}), flush=True)


LINEAR_SHAPES = (
    (1, 1024, 4096), (16, 1024, 4096), (128, 768, 3072), (128, 1024, 4096),
    (512, 1024, 4096), (1024, 1024, 1024), (1024, 1024, 4096), (1024, 4096, 1024), (2048, 2048, 2048),
)
BATCH_SHAPES = ((8, 128, 64, 128), (8, 128, 128, 64), (16, 64, 64, 64))


def benchmark(args):
    for m, k, n in LINEAR_SHAPES:
        a = torch.randn((m, k), device="xpu")
        w = torch.randn((n, k), device="xpu") / k ** 0.5
        d = torch.randn((n,), device="xpu")
        prepared = local.PreparedLinear(w, d)
        methods = {"torch": lambda: F.linear(a, w, d),
                   "native": lambda: local.linear(a, w, d, policy="native"),
                   "auto": lambda: local.linear(a, w, d), "prepared": lambda: prepared(a)}
        ref, limit = oracle(a, w.T, d, 1, 1)
        raw = native(a, w.T, d, beta=1)
        errors = {name: verify(run(), ref, limit) for name, run in methods.items()}
        errors["direct_native"] = verify(raw, ref, limit)
        selected = {name: torch.ops.practical_matmul.try_sgemm(a, right, add, 1, 1, mode) is not None
                    for name, right, add, mode in (
                        ("auto", w.T, d, 0), ("prepared", prepared.right, prepared.bias, 3))}
        measure("linear", [m, k, n], methods, args.repeats, args.seed, errors, selected)
    for batch, m, k, n in BATCH_SHAPES:
        a, b = [torch.randn(s, device="xpu") for s in ((batch, m, k), (batch, k, n))]
        methods = {"torch": lambda: torch.bmm(a, b),
                   "native": lambda: local.bmm(a, b, policy="native"),
                   "auto": lambda: local.bmm(a, b)}
        ref, limit = oracle(a, b, None, 1, 0)
        errors = {name: verify(run(), ref, limit) for name, run in methods.items()}
        errors["direct_native"] = verify(native(a, b), ref, limit)
        measure("bmm", [batch, m, k, n], methods, args.repeats, args.seed, errors)

    for m in (128, 512, 1024):
        a = torch.randn((m, 1024), device="xpu")
        w1 = torch.randn((4096, 1024), device="xpu") / 32
        w2 = torch.randn((1024, 4096), device="xpu") / 64
        d1, d2 = [torch.randn((n,), device="xpu") / 4 for n in (4096, 1024)]
        p1, p2 = local.PreparedLinear(w1, d1), local.PreparedLinear(w2, d2)

        def mlp(linear):
            return linear(F.gelu(linear(a, w1, d1)), w2, d2)

        methods = {"torch": lambda: mlp(F.linear), "native": lambda: mlp(
            lambda x, w, d: local.linear(x, w, d, policy="native")), "auto": lambda: mlp(local.linear),
            "prepared": lambda: p2(F.gelu(p1(a)))}
        hidden = F.gelu(F.linear(a.cpu().double(), w1.cpu().double(), d1.cpu().double()))
        ref = F.linear(hidden, w2.cpu().double(), d2.cpu().double())
        limit = 1e-5 + 2e-5 * (hidden.abs() @ w2.cpu().double().T.abs() + d2.cpu().double().abs())
        errors = {name: verify(run(), ref, limit) for name, run in methods.items()}
        measure("mlp", [m, 1024, 4096, 1024], methods, args.repeats, args.seed, errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("--seed", type=int, default=9661)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.mkldnn.matmul.fp32_precision = "ieee"
    local.load(args.library)
    with torch.inference_mode():
        check_contract()
        if args.check_only:
            print("SGEMM contract checks passed", flush=True)
        else:
            benchmark(args)
