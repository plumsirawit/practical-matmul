"""Explicit local PyTorch entry point for the guarded mixed-precision plans."""

from pathlib import Path

import torch


def load(library):
    """Load the operator library built against this PyTorch installation."""
    torch.ops.load_library(str(Path(library).resolve(strict=True)))


def mm(a, b):
    """Multiply matrices, opting into the guarded XMX plan when eligible."""
    if (torch.compiler.is_compiling() or a.device.type != "xpu" or a.device != b.device
            or type(a) is not torch.Tensor or type(b) is not torch.Tensor
            or torch.is_autocast_enabled("xpu")
            or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))):
        return torch.mm(a, b)
    result = torch.ops.practical_matmul.try_mm(a, b)
    return torch.mm(a, b) if result is None else result
