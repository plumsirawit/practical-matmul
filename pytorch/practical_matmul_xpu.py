"""Explicit PyTorch entry points for the local Level Zero BLAS backend."""

from pathlib import Path

import torch
from torch.nn import functional

_POLICIES = {"auto": 0, "native": 1, "fp32": 2}


def load(library):
    """Load the operator library built against this PyTorch installation."""
    torch.ops.load_library(str(Path(library).resolve(strict=True)))


def _eligible(*tensors):
    return (not torch.compiler.is_compiling()
            and all(t is None or (type(t) is torch.Tensor and t.device.type == "xpu") for t in tensors)
            and not torch.is_autocast_enabled("xpu")
            and not (torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)))


def _try_gemm(a, b, addend, alpha, beta, policy):
    if (isinstance(alpha, (float, int)) and isinstance(beta, (float, int))
            and _eligible(a, b, addend)):
        return torch.ops.practical_matmul.try_sgemm(a, b, addend, alpha, beta, _POLICIES[policy])
    return None


def mm(a, b, *, policy="auto"):
    """Multiply matrices using the local backend when eligible."""
    if not _eligible(a, b):
        return torch.mm(a, b)
    if policy == "auto" and a.is_contiguous() and b.is_contiguous():
        result = torch.ops.practical_matmul.try_mm(a, b)
        if result is not None:
            return result
    result = _try_gemm(a, b, None, 1, 0, policy)
    return torch.mm(a, b) if result is None else result


def addmm(input, a, b, *, beta=1, alpha=1, policy="auto"):
    """Compute alpha * (a @ b) + beta * input with PyTorch broadcast semantics."""
    result = _try_gemm(a, b, input, alpha, beta, policy) if a.dim() == b.dim() == 2 else None
    return torch.addmm(input, a, b, beta=beta, alpha=alpha) if result is None else result


def bmm(a, b, *, policy="auto"):
    """Multiply batches of matrices."""
    if policy == "auto" or a.dim() != 3 or b.dim() != 3:
        return torch.bmm(a, b)
    result = _try_gemm(a, b, None, 1, 0, policy)
    return torch.bmm(a, b) if result is None else result


def baddbmm(input, a, b, *, beta=1, alpha=1, policy="auto"):
    """Compute batched GEMM and add a broadcastable input."""
    if policy == "auto" or a.dim() != 3 or b.dim() != 3:
        return torch.baddbmm(input, a, b, beta=beta, alpha=alpha)
    result = _try_gemm(a, b, input, alpha, beta, policy)
    return torch.baddbmm(input, a, b, beta=beta, alpha=alpha) if result is None else result


def matmul(a, b, *, policy="auto"):
    """Dispatch 2D and same-batch 3D cases to the local GEMM wrappers."""
    if a.dim() == b.dim() == 2:
        return mm(a, b, policy=policy)
    if a.dim() == b.dim() == 3 and a.size(0) == b.size(0):
        return bmm(a, b, policy=policy)
    return torch.matmul(a, b)


def linear(input, weight, bias=None, *, policy="auto"):
    """Apply a linear layer with the usual contiguous PyTorch weight layout."""
    if (not _eligible(input, weight, bias) or input.dim() < 1 or input.numel() == 0
            or weight.dim() != 2 or not input.is_contiguous()
            or (bias is not None and (bias.dim() != 1 or bias.size(0) != weight.size(0)))):
        return functional.linear(input, weight, bias)
    matrix = input.view(-1, input.size(-1))
    result = _try_gemm(matrix, weight.transpose(0, 1), bias, 1, int(bias is not None), policy)
    if result is None:
        return functional.linear(input, weight, bias)
    return result.view(*input.shape[:-1], weight.size(0))


class PreparedLinear(torch.nn.Module):
    """Inference snapshot with a reusable native packed right operand."""

    def __init__(self, weight, bias=None):
        super().__init__()
        if weight.dim() != 2 or (bias is not None and (bias.dim() != 1 or bias.size(0) != weight.size(0))):
            raise ValueError("expected weight [output, input] and optional output bias")
        # Keep ordinary version counters even if the snapshot is created during inference.
        with torch.inference_mode(False), torch.no_grad():
            self.register_buffer("right", weight.detach().T.clone(memory_format=torch.contiguous_format))
            self.register_buffer("bias", bias.detach().clone() if bias is not None else None)
        self.eval()

    @classmethod
    def from_linear(cls, module):
        return cls(module.weight, module.bias)

    def forward(self, input):
        if (self.training or not _eligible(input, self.right, self.bias) or input.dim() < 1
                or input.numel() == 0 or not input.is_contiguous()):
            return functional.linear(input, self.right.T, self.bias)
        matrix = input.view(-1, input.size(-1))
        result = torch.ops.practical_matmul.try_sgemm(matrix, self.right, self.bias, 1, int(self.bias is not None), 3)
        if result is None:
            return functional.linear(input, self.right.T, self.bias)
        return result.view(*input.shape[:-1], self.right.size(1))


def _level12(operation, inputs, args, policy, automatic=None):
    if (policy == "auto" and automatic is None) or not _eligible(*inputs):
        return None
    if policy == "auto" and not automatic():
        return None
    if policy not in ("auto", "native", "immediate", "queued"):
        raise ValueError("expected policy auto, native, immediate or queued")
    return getattr(torch.ops.practical_matmul, operation)(*args, policy != "queued")


def _contiguous_vector(x):
    return x.dim() == 1 and x.dtype == torch.float32 and x.is_contiguous()


def _large_row_gemv(a, x):
    return (a.dtype == torch.float32 and a.is_contiguous() and _contiguous_vector(x)
            and a.shape in ((4096, 1024), (1024, 4096), (4096, 4096)))


def _structured_gemv(a, x):
    return a.shape == (1024, 1024) and a.dtype == torch.float32 and a.is_contiguous() and _contiguous_vector(x)


def _scaled(x, alpha):
    if alpha == 0:
        return torch.where(torch.zeros((), dtype=torch.bool, device=x.device), x, 0)
    return alpha * x


def axpby(x, y, *, alpha=1, beta=1, policy="auto"):
    """Return alpha*x + beta*y, skipping an input with a zero coefficient."""
    result = _level12("try_axpby", (x, y), (x, y, alpha, beta), policy,
                      lambda: alpha != 0 and beta not in (0, 1) and 1048576 <= x.numel() <= 4194304
                      and _contiguous_vector(x) and _contiguous_vector(y))
    if result is not None:
        return result
    other = _scaled(y, beta) if beta != 1 else y
    return torch.add(other, x, alpha=alpha) if alpha != 0 else other + _scaled(x, alpha)


def axpy(x, y, *, alpha=1, policy="auto"):
    return axpby(x, y, alpha=alpha, policy=policy)


def scal(x, alpha, *, policy="auto"):
    result = _level12("try_axpby", (x,), (x, None, alpha, 0), policy)
    return _scaled(x, alpha) if result is None else result


def dot(x, y, *, policy="auto"):
    result = _level12("try_reduce", (x, y), (x, y, 0), policy)
    return torch.dot(x, y) if result is None else result


def asum(x, *, policy="auto"):
    result = _level12("try_reduce", (x,), (x, None, 1), policy,
                      lambda: 65536 <= x.numel() <= 4194304 and _contiguous_vector(x))
    return x.abs().sum() if result is None else result


def nrm2(x, *, policy="auto"):
    result = _level12("try_reduce", (x,), (x, None, 2), policy,
                      lambda: x.numel() == 65536 and _contiguous_vector(x))
    return torch.linalg.vector_norm(x) if result is None else result


def addmv(input, a, x, *, alpha=1, beta=1, policy="auto"):
    result = _level12("try_gemv", (a, x, input), (a, x, input, alpha, beta, 0, False), policy,
                      lambda: _large_row_gemv(a, x))
    return torch.addmv(input, a, x, alpha=alpha, beta=beta) if result is None else result


def mv(a, x, *, policy="auto"):
    result = _level12("try_gemv", (a, x), (a, x, None, 1, 0, 0, False), policy, lambda: _large_row_gemv(a, x))
    return torch.mv(a, x) if result is None else result


def addr(input, x, y, *, alpha=1, beta=1, policy="auto"):
    result = _level12("try_ger", (x, y, input), (x, y, input, alpha, beta), policy)
    return torch.addr(input, x, y, alpha=alpha, beta=beta) if result is None else result


def outer(x, y, *, policy="auto"):
    result = _level12("try_ger", (x, y), (x, y, None, 1, 0), policy)
    return torch.outer(x, y) if result is None else result


def symv(a, x, *, upper=False, policy="auto"):
    structure = 2 if upper else 1
    result = _level12("try_gemv", (a, x), (a, x, None, 1, 0, structure, False), policy,
                      lambda: not upper and _structured_gemv(a, x))
    if result is not None:
        return result
    triangle = torch.triu(a) if upper else torch.tril(a)
    opposite = torch.triu(a, diagonal=1) if upper else torch.tril(a, diagonal=-1)
    return torch.mv(triangle + opposite.T, x)


def trmv(a, x, *, upper=False, unit=False, policy="auto"):
    structure = 4 if upper else 3
    result = _level12("try_gemv", (a, x), (a, x, None, 1, 0, structure, unit), policy,
                      lambda: not upper and not unit and _structured_gemv(a, x))
    if result is not None:
        return result
    triangle = torch.triu(a, diagonal=int(unit)) if upper else torch.tril(a, diagonal=-int(unit))
    if unit:
        triangle = triangle + torch.eye(a.size(0), dtype=a.dtype, device=a.device)
    return torch.mv(triangle, x)


def trsv(a, rhs, *, upper=False, unit=False, policy="auto"):
    """Solve a real triangular system with a single right-hand-side vector."""
    result = _level12("try_trsv", (a, rhs), (a, rhs, upper, unit), policy)
    if result is not None:
        return result
    return torch.linalg.solve_triangular(a, rhs.unsqueeze(-1), upper=upper, unitriangular=unit).squeeze(-1)
