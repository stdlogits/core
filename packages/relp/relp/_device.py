"""Minimal internal device, dtype promotion, and IEEE FP32 precision helpers."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator

import torch


@functools.cache
def _cuda_sm_major(device_index: int) -> int:
    return int(torch.cuda.get_device_capability(device_index)[0])


def f64_device(dev: torch.device | str) -> torch.device:
    """Device for FP64 linear algebra: ``dev`` on CUDA, else CPU (MPS lacks float64)."""
    d = torch.device(dev)
    return d if d.type == "cuda" else torch.device("cpu")


def promote_work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Accumulation/work dtype: FP32 for half/bf16/fp32, FP64 for fp64."""
    return torch.promote_types(dtype, torch.float32)


@contextlib.contextmanager
def no_tf32() -> Iterator[None]:
    """Run FP32 matmuls at full IEEE precision (disabling TF32 for the block)."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev)


__all__ = ["f64_device", "no_tf32", "promote_work_dtype"]
