"""Optional CUDA Triton and Apple Silicon MPS Metal kernels for :mod:`relp`."""

from __future__ import annotations

from relp.kernels import cuda, mps


def has_cuda_kernels() -> bool:
    """Whether CUDA + Triton kernels are available on this machine."""
    return cuda.available()


def has_mps_kernels() -> bool:
    """Whether Apple Silicon MPS Metal shader kernels are available on this machine."""
    return mps.available()


__all__ = ["cuda", "has_cuda_kernels", "has_mps_kernels", "mps"]
