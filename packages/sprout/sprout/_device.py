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


_ft = getattr(torch._C, "_functorch", None)
_peek_interpreter_stack = getattr(_ft, "peek_interpreter_stack", None)
_is_gradtrackingtensor = getattr(_ft, "is_gradtrackingtensor", None)
_is_batchedtensor = getattr(_ft, "is_batchedtensor", None)


def is_functorch_or_forward_ad(*tensors: torch.Tensor | None) -> bool:
    """Whether a ``torch.func``/functorch interpreter or forward-mode AD dual is active."""
    if torch.compiler.is_compiling():
        return False
    if _peek_interpreter_stack is not None and _peek_interpreter_stack() is not None:
        return True
    for t in tensors:
        if t is None:
            continue
        if torch.autograd.forward_ad.unpack_dual(t)[1] is not None:
            return True
        if _is_gradtrackingtensor is not None and _is_gradtrackingtensor(t):
            return True
        if _is_batchedtensor is not None and _is_batchedtensor(t):
            return True
    return False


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
