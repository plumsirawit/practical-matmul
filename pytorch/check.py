"""Validate and time the local operator against the installed PyTorch's torch.mm."""

import argparse
import json
import random
import statistics
import time

import torch

from practical_matmul_xpu import load, mm


def check_result(a, b, actual):
    lhs, rhs = a.cpu().double(), b.cpu().double()
    reference = lhs @ rhs
    limit = 1e-5 + 1e-5 * (lhs.abs() @ rhs.abs())
    scaled_error = ((actual.cpu().double() - reference).abs() / limit).max().item()
    if not scaled_error <= 1.0:
        raise AssertionError(f"FP64 reference tolerance exceeded: {scaled_error}")
    return scaled_error


def check_fallbacks(a, b):
    # This view is contiguous but its device pointer is no longer block-aligned.
    unaligned = torch.empty(a.numel() + 1, dtype=a.dtype, device=a.device)[1:].view_as(a)
    unaligned.copy_(a)
    unsupported = [(a.T, b), (a[:17], b), (unaligned, b), (a.half(), b.half())]
    for lhs, rhs in unsupported:
        assert torch.ops.practical_matmul.try_mm(lhs, rhs) is None
        torch.testing.assert_close(mm(lhs, rhs), torch.mm(lhs, rhs))
    host = torch.ones((2, 2))
    torch.testing.assert_close(mm(host, host), torch.mm(host, host))


def check_training_fallback():
    a, b = [torch.ones((1024, 1024), device="xpu") for _ in range(2)]
    a.requires_grad_()
    mm(a, b).sum().backward()
    torch.testing.assert_close(a.grad, torch.full_like(a, 1024.0))
    with torch.autocast("xpu", dtype=torch.bfloat16):
        result = mm(a, b)
        assert result.dtype == torch.bfloat16


def run(size, repeats, seed):
    gen = torch.Generator().manual_seed(seed)
    a, b = [torch.randn((size, size), generator=gen).to("xpu") for _ in range(2)]
    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(stream):
        # Enqueue producers on this stream before calling the native operator.
        c = torch.ops.practical_matmul.try_mm(a + 0.125, b * 0.5)
        assert c is not None, "the native path did not accept the PyTorch XPU allocation"
        # Verify subsequent PyTorch work observes the result.
        consumed = c + 0.5
    torch.xpu.current_stream().wait_stream(stream)
    stream_error = check_result(a + 0.125, b * 0.5, consumed - 0.5)

    # Run the same cached plan with different input storage and exercise its FP32 guard.
    wide = a.clone()
    wide[-1, size // 2] = 1024.0
    guard_result = torch.ops.practical_matmul.try_mm(wide, b)
    assert guard_result is not None
    guard_error = check_result(wide, b, guard_result)
    native_error = check_result(a, b, mm(a, b))
    stock_error = check_result(a, b, torch.mm(a, b))
    if size == 1024:
        check_fallbacks(a, b)
        integers = [torch.randint(-2, 3, (size, size), generator=gen).float() for _ in range(2)]
        exact = torch.ops.practical_matmul.try_mm(*(x.to("xpu") for x in integers))
        assert exact is not None and torch.equal(exact.cpu(), integers[0] @ integers[1])

    methods = [("local_xmx", mm), ("torch_mm", torch.mm)]
    random_order = random.Random(seed)
    samples = {name: [] for name, _ in methods}
    for index in range(10 + repeats):
        random_order.shuffle(methods)
        for name, function in methods:
            t = time.perf_counter_ns()
            output = function(a, b)
            torch.xpu.current_stream().synchronize()
            elapsed = time.perf_counter_ns() - t
            del output
            if index >= 10:
                samples[name].append(elapsed)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {
        "shape": [size] * 3, "seed": seed, "warmups": 10, "samples_ns": samples, "median_ns": medians,
        "speedup": medians["torch_mm"] / medians["local_xmx"],
        "max_scaled_error": {"native": native_error, "stock": stock_error, "guard": guard_error, "stream": stream_error},
        "torch": torch.__version__, "torch_xpu": torch.version.xpu, "device": str(torch.xpu.get_device_properties()),
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "onednn_matmul_precision": torch.backends.mkldnn.matmul.fp32_precision,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=9560)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mkldnn.matmul.fp32_precision = "ieee"
    load(args.library)
    check_training_fallback()
    with torch.inference_mode():
        for size in (1024, 2048):
            print(json.dumps(run(size, args.repeats, args.seed)), flush=True)
