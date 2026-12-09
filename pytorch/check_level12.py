"""Reference checks and matched eager PyTorch Level 1 and Level 2 timings."""

import argparse
import json
import math
import random
import statistics
import time

import torch

import practical_matmul_xpu as local


def tensor(shape):
    return torch.randn(shape, device="xpu")


def check(actual, expected, scale):
    assert actual is not None
    absolute = (actual.cpu().double() - expected).abs()
    error = (absolute / (1e-5 + 1e-5 * scale)).max().item()
    if not math.isfinite(error) or error > 1:
        raise AssertionError(f"FP64 output tolerance exceeded: {error}")
    return error, absolute.max().item()


def verify_contract():
    op = torch.ops.practical_matmul
    x, y = tensor((263,))[1::2], tensor((131,))
    dx, dy = x.cpu().double(), y.cpu().double()
    nan = torch.full_like(x, float("nan"))
    for immediate in (False, True):
        check(op.try_axpby(x, y, 0.25, -0.75, immediate), 0.25 * dx - 0.75 * dy, 0.25 * dx.abs() + 0.75 * dy.abs())
        assert torch.equal(op.try_axpby(x, nan, 1, 0, immediate), x)
        assert torch.equal(op.try_axpby(nan, y, 0, 1, immediate), y)
        for op_id, expected, scale in [(0, dx @ dy, (dx * dy).abs().sum()), (1, dx.abs().sum(), dx.abs().sum()),
                                        (2, dx.norm(), dx.norm())]:
            check(op.try_reduce(x, y if op_id == 0 else None, op_id, immediate), expected, scale)
        for values in [[1e30, -2e30], [1e-35, -2e-35], [1e30, 1e-36], [1e-45, -1e-45], [0.0, 0.0]]:
            v = torch.tensor(values, device="xpu")
            torch.testing.assert_close(op.try_reduce(v, None, 2, immediate).cpu().double(),
                                       v.cpu().double().norm().float().double(), atol=0, rtol=1e-6)
        for values, wants_nan in [([float("inf"), 1.0], False), ([float("inf"), float("nan")], True)]:
            v = torch.tensor(values, device="xpu")
            result = op.try_reduce(v, None, 2, immediate)
            assert (result.isnan() if wants_nan else result.isposinf()).item()
        a = tensor((71, 107))[1:65:2, 3:99:2]
        p, q = tensor((a.size(1),)), tensor((a.size(0),))
        da, dp, dq = a.cpu().double(), p.cpu().double(), q.cpu().double()
        check(op.try_gemv(a, p, q, 0.75, -0.5, 0, False, immediate), 0.75 * (da @ dp) - 0.5 * dq,
              0.75 * (da.abs() @ dp.abs()) + 0.5 * dq.abs())
        check(op.try_ger(q, p, a, 0.75, -0.5, immediate), 0.75 * torch.outer(dq, dp) - 0.5 * da,
              0.75 * torch.outer(dq.abs(), dp.abs()) + 0.5 * da.abs())
        nan_a = torch.full_like(a, float("nan"))
        assert torch.equal(op.try_gemv(nan_a, p, q, 0, 1, 0, False, immediate), q)
        assert torch.equal(op.try_ger(q, p, nan_a, 0, 0, immediate), torch.zeros_like(a))
        expanded = dp[:1].expand_as(dp)
        check(op.try_gemv(a, p[:1].expand_as(p), q[:1], 1, -0.5, 0, False, immediate),
              da @ expanded - 0.5 * dq[0], da.abs() @ expanded.abs() + 0.5 * dq[0].abs())
        # The opposite triangle and a unit diagonal must not read the stored values.
        data = tensor((63, 63))
        v = tensor((63,))
        for upper in (False, True):
            selected = data.triu() if upper else data.tril()
            stored = torch.full_like(data, float("nan"))
            indices = torch.triu_indices(63, 63, device="xpu") if upper else torch.tril_indices(63, 63, device="xpu")
            stored[indices[0], indices[1]] = selected[indices[0], indices[1]]
            host = selected.cpu().double()
            sym = host + (host.triu(1) if upper else host.tril(-1)).T
            dv = v.cpu().double()
            check(op.try_gemv(stored, v, None, 1, 0, 2 if upper else 1, False, immediate),
                  sym @ dv, sym.abs() @ dv.abs())
            stored.diagonal().fill_(float("nan"))
            host.diagonal().fill_(1)
            check(op.try_gemv(stored, v, None, 1, 0, 4 if upper else 3, True, immediate),
                  host @ dv, host.abs() @ dv.abs())
            for column_major in (False, True):
                stable = selected * 0.01
                stable.diagonal().fill_(1.25)
                inputs = stable.T.contiguous().T if column_major else stable.clone()
                for unit in (False, True):
                    if unit:
                        inputs.diagonal().fill_(float("nan"))
                    expected = torch.linalg.solve_triangular(stable.cpu().double(), dv.unsqueeze(1),
                                                              upper=upper, unitriangular=unit).squeeze(1)
                    check(op.try_trsv(inputs, v, upper, unit, immediate), expected, expected.abs())
        # Verify the two-stage result is visible to a downstream consumer.
        stream = torch.xpu.Stream()
        stream.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(stream):
            z = tensor((131072,))
            result = op.try_reduce(z, z, 0, immediate) + 1.0
        torch.xpu.current_stream().wait_stream(stream)
        expected = (z.cpu().double().square().sum() + 1)
        check(result, expected, expected)
    assert local.dot(torch.ones(8), torch.ones(8), policy="native").item() == 8
    assert local.nrm2(torch.empty((0,), device="xpu"), policy="native").item() == 0
    assert local.trmv(torch.eye(3, device="xpu"), torch.ones(3, device="xpu")).sum().item() == 3


def sample(name, shape, methods, expected, scale, repeats, seed, layout=None):
    errors = {label: check(method(), expected, scale) for label, method in methods.items()}
    rng = random.Random(seed)
    order = list(methods)
    samples = {label: [] for label in methods}
    stream = torch.xpu.current_stream()
    for step in range(10 + repeats):
        rng.shuffle(order)
        for label in order:
            start = time.perf_counter_ns()
            result = methods[label]()
            stream.synchronize()
            duration = time.perf_counter_ns() - start
            del result
            if step >= 10:
                samples[label].append(duration)
    print(json.dumps({"op": name, "shape": shape, "layout": layout, "seed": seed, "warmups": 10,
                      "median_ns": {k: statistics.median(v) for k, v in samples.items()},
                      "samples_ns": samples, "max_scaled_error": {k: e[0] for k, e in errors.items()},
                      "max_absolute_error": {k: e[1] for k, e in errors.items()}, "torch": torch.__version__,
                      "onednn_math": torch.backends.mkldnn.matmul.fp32_precision}), flush=True)


def benchmark(args):
    policies = ("queued", "immediate", "auto")
    for n in (1024, 65536, 1048576, 4194304):
        torch.xpu.empty_cache()
        x, y = tensor((n,)), tensor((n,))
        dx, dy = x.cpu().double(), y.cpu().double()
        for name, fn, stock, expected, scale in [
            ("dot", lambda p: local.dot(x, y, policy=p), lambda: torch.dot(x, y),
             dx @ dy, (dx * dy).abs().sum()),
            ("asum", lambda p: local.asum(x, policy=p), lambda: x.abs().sum(),
             dx.abs().sum(), dx.abs().sum()),
            ("nrm2", lambda p: local.nrm2(x, policy=p), lambda: torch.linalg.vector_norm(x),
             dx.norm(), dx.norm()),
            ("axpy", lambda p: local.axpy(x, y, alpha=0.75, policy=p),
             lambda: torch.add(y, x, alpha=0.75), 0.75 * dx + dy, 0.75 * dx.abs() + dy.abs()),
            ("axpby", lambda p: local.axpby(x, y, alpha=0.75, beta=-0.5, policy=p),
             lambda: torch.add(-0.5 * y, x, alpha=0.75),
             0.75 * dx - 0.5 * dy, 0.75 * dx.abs() + 0.5 * dy.abs()),
        ]:
            sample(name, [n], {"torch": stock, **{p: lambda p=p: fn(p) for p in policies}},
                   expected, scale, args.repeats, args.seed)
    for rows, columns in ((128, 1024), (4096, 1024), (1024, 4096), (4096, 4096)):
        torch.xpu.empty_cache()
        for col in (False, True):
            a = tensor((columns, rows)).T if col else tensor((rows, columns))
            x, y = tensor((columns,)), tensor((rows,))
            da, dx, dy = a.cpu().double(), x.cpu().double(), y.cpu().double()
            sample("addmv", [rows, columns], {
                "torch": lambda: torch.addmv(y, a, x, alpha=0.75, beta=-0.5),
                **{p: lambda p=p: local.addmv(y, a, x, alpha=0.75, beta=-0.5, policy=p) for p in policies}},
                0.75 * (da @ dx) - 0.5 * dy, 0.75 * (da.abs() @ dx.abs()) + 0.5 * dy.abs(),
                args.repeats, args.seed, "column" if col else "row")
    del a, x, y, da, dx, dy
    torch.xpu.empty_cache()
    for rows, columns in ((128, 256), (1024, 1024)):
        a, x, y = tensor((rows, columns)), tensor((rows,)), tensor((columns,))
        da = a.cpu().double()
        outer = torch.outer(x.cpu().double(), y.cpu().double())
        sample("addr", [rows, columns], {
            "torch": lambda: torch.addr(a, x, y, alpha=0.75, beta=-0.5),
            **{p: lambda p=p: local.addr(a, x, y, alpha=0.75, beta=-0.5, policy=p) for p in policies}},
            0.75 * outer - 0.5 * da, 0.75 * outer.abs() + 0.5 * da.abs(), args.repeats, args.seed)
    for n in (64, 256, 512):
        a = tensor((n, n)).tril() * (0.25 / n)
        a.diagonal().fill_(1.25)
        rhs = tensor((n,))
        expected = torch.linalg.solve_triangular(a.cpu().double(), rhs.cpu().double().unsqueeze(1),
                                                  upper=False).squeeze(1)
        sample("trsv", [n], {"torch": lambda: torch.linalg.solve_triangular(a, rhs.unsqueeze(1), upper=False).squeeze(1),
                              **{p: lambda p=p: local.trsv(a, rhs, policy=p) for p in policies}},
               expected, expected.abs(), args.repeats, args.seed, "row")
    for operation in (local.symv, local.trmv):
        n = 1024
        a, x = tensor((n, n)), tensor((n,))
        triangle = a.tril()
        dense = triangle + a.tril(-1).T if operation is local.symv else triangle
        da, dx = dense.cpu().double(), x.cpu().double()
        def composed():
            lower = a.tril()
            return torch.mv(lower + a.tril(-1).T if operation is local.symv else lower, x)

        sample(operation.__name__, [n], {
            "torch_composed": composed,
            "torch_materialized": lambda: torch.mv(dense, x),
            **{p: lambda p=p: operation(a, x, policy=p) for p in policies}},
            da @ dx, da.abs() @ dx.abs(), args.repeats, args.seed, "row")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("--seed", type=int, default=9781)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.mkldnn.matmul.fp32_precision = "ieee"
    local.load(args.library)
    with torch.inference_mode():
        verify_contract()
        if args.check_only:
            print("Level 1 and Level 2 contract checks passed")
        else:
            benchmark(args)
