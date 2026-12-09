"""Explicit local PyTorch entry point for the guarded mixed-precision plans."""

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
