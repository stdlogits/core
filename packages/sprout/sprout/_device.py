"""Small internal device and precision helpers for ``sprout``."""

from __future__ import annotations

import torch


def f64_device(device: torch.device | str | None = None) -> torch.device:
    """Return a device supporting IEEE FP64 (falls back to CPU when given MPS)."""
    if device is None:
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "mps":
        return torch.device("cpu")
    return dev


def work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote sub-FP32 dtypes to FP32 while preserving FP64."""
    return torch.promote_types(dtype, torch.float32)


def solve_triangular_lower_unit(mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``mat @ X = rhs`` for unit lower-triangular ``mat``, with MPS CPU fallback."""
    try:
        return torch.linalg.solve_triangular(mat, rhs, upper=False, unitriangular=True)
    except (NotImplementedError, RuntimeError):
        if mat.device.type != "mps":
            raise
        return torch.linalg.solve_triangular(
            mat.cpu(), rhs.cpu(), upper=False, unitriangular=True
        ).to(device=mat.device, dtype=mat.dtype)
