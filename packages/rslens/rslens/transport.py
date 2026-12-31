"""R-lens and S-lens Jacobian transport estimators built directly on ``relp.layers``.

Supports:
- Standard pre-norm, sandwich, outputs-only, parallel residual, gated/bTGA softmax attention,
  Gated DeltaNet / bGDN, sparse MoE, and Block Attention Residual (BAR) stacks (including
  attention-only BAR stacks with ``mlp=None``).
- Both ``rules="relp"`` and ``rules="standard"`` derivatives.
- Position-weighted (``doc_weighting="positions"``) and equal-document-weighted
  (``doc_weighting="equal"``) split-half accumulation.
- Single-pass fused ``cov + R + S`` estimation via :func:`joint_doc` and ``relp.linearize(..., cov_callback=...)``.
- Targeted covector pullback via :func:`input_reads_doc`.
- Layer-major contracted-MLP tiling, split Attention/DeltaNet compiled steps, optional CUDA
  SR-FP8 caching, adaptive OOM / MPS async zero-row retry, exact rectangular subspace ``basis``,
  and approximate Hutchinson probing (``n_probes``, marking ``RSLenses.is_probed = True``).
"""

from __future__ import annotations

import contextlib
import functools
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, cast

import torch
import torch.nn as nn
from relp._device import no_tf32, promote_work_dtype
from relp.adapters import (
    from_module,
    get_layers,
    module as _layer_module,
    norm_to_spec,
    parts as _layer_parts,
)
from relp.kernels import cuda as cuda_kernels
from relp.layers import (
    CovCallback,
    DeltaNet,
    DenseMLP,
    Layer,
    MLPChunk,
    MoE,
    RouterMap,
    contract_chunk_fp8,
    jvp,
    linearize,
    mix_jvp,
    mix_vjp,
    mlp_bmm_jvp,
    mlp_bmm_vjp,
    mlp_chunk_jvp,
    mlp_chunk_vjp,
    moe_jvp_layer,
    moe_vjp_layer,
    offload,
    prefetch,
    quantize_mix_fp8,
    resident,
    router_jvp,
    rows,
    slice_mlp,
    vjp,
)
from relp.layers.compose import _fp8_scale, _mlp_layer_vjp
from relp.layers.mlp import _contract_rows
from relp.layers.norms import MLP_CHUNK, _dtype, _pure_scale
from relp.rules import Rules
from relp.spec import AttentionSpec, DeltaNetSpec, DenseMLPSpec, NormSpec, StackSpec

from rslens.hessian import (
    HessianAccumulator,
    HessianSide,
    KernelBank,
    _avail_cpu_bytes,
    _avail_cuda_bytes,
    _safe_to,
    doc_hessian,
)
from rslens.metric import RSLenses, Sums

log = logging.getLogger(__name__)

SKIP_FIRST: int = 16
TARGETS: dict[str, tuple[str, ...]] = {"R": ("out", "mid"), "S": ("mid", "out")}
BAR_TARGETS: dict[str, tuple[str, ...]] = {"R": ("out", "mid", "in", "attn"), "S": ("mid", "out")}
DIM_BATCH: int = 256

DocWeighting = Literal["positions", "equal"]
CompileSteps = bool | Literal["auto"]

_FP8_SEEDS: dict[torch.device, torch.Tensor] = {}
_MAX_OUTER_DIRS: int | None = None


class AsyncZeroRowsError(RuntimeError):
    """Raised when an accelerator returns an all-zero staged block (async command-queue exhaustion)."""


class Accumulator:
    """Split-half accumulator of per-document Jacobian estimates ``[layer, d_out, d_in]`` per target.

    Supports ``doc_weighting="positions"`` (each document weighted by its valid position count)
    and ``doc_weighting="equal"`` (each document weighted equally regardless of length).
    """

    def __init__(
        self,
        layers: Mapping[str, int],
        d: int,
        device: torch.device | str = "cpu",
        *,
        d_in: int | None = None,
        d_out: int | None = None,
        doc_weighting: DocWeighting = "positions",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if doc_weighting not in ("positions", "equal"):
            raise ValueError(f"doc_weighting must be 'positions' or 'equal', got {doc_weighting!r}")
        dev = torch.device(device)
        if dtype == torch.float64 and dev.type == "mps":
            dtype = torch.float32
        out_dim = d if d_out is None else int(d_out)
        in_dim = d if d_in is None else int(d_in)
        self.sums: dict[tuple[str, int], torch.Tensor] = {
            (t, h): torch.zeros(int(n), out_dim, in_dim, device=dev, dtype=dtype)
            for t, n in layers.items()
            for h in (0, 1)
        }
        self.n_docs: list[int] = [0, 0]
        self.weights: list[float] = [0.0, 0.0]
        self.doc_weighting: DocWeighting = doc_weighting

    def mean(self, target: str, half: int | None = None) -> torch.Tensor:
        """Weighted mean ``[n_layers, d_out, d_in]`` across both halves (or one ``half``)."""
        halves = (0, 1) if half is None else (half,)
        w = sum(self.weights[h] for h in halves)
        if w <= 0.0:
            return torch.full_like(self.sums[(target, 0)], float("nan"))
        total = self.sums[(target, halves[0])].clone()
        for h in halves[1:]:
            total.add_(self.sums[(target, h)])
        return total.div_(w)

    def _pop_mean(self, target: str) -> torch.Tensor:
        """Compute weighted mean across both halves in place and release both half buffers."""
        t0 = self.sums.pop((target, 0))
        t1 = self.sums.pop((target, 1))
        w = self.weights[0] + self.weights[1]
        if w <= 0.0:
            del t1
            return t0.fill_(float("nan"))
        t0.add_(t1)
        del t1
        return t0.div_(w)

    def split_half(self, target: str) -> list[float]:
        """Per layer, ``||mean_even - mean_odd||_F / ||mean||_F`` (``nan`` if a half is empty)."""
        a = self.sums[(target, 0)]
        b = self.sums[(target, 1)]
        w0, w1 = self.weights
        n_l = int(a.shape[0])
        if n_l == 0:
            return []
        if not (w0 > 0.0 and w1 > 0.0):
            return [float("nan")] * n_l
        ratios: list[torch.Tensor] = []
        w_tot = w0 + w1
        for l in range(n_l):
            m0 = a[l] / w0
            m1 = b[l] / w1
            mm = (a[l] + b[l]) / w_tot
            ratios.append((m0 - m1).norm() / mm.norm().clamp_min(1e-12))
        return [float(x) for x in torch.stack(ratios).cpu().tolist()]

    def merge(self, other: Accumulator) -> Accumulator:
        """Merge ``other`` into ``self`` in place and return ``self``."""
        if self.doc_weighting != other.doc_weighting:
            raise ValueError(
                f"Cannot merge Accumulators with different doc_weighting: "
                f"{self.doc_weighting!r} vs {other.doc_weighting!r}"
            )
        if set(self.sums.keys()) != set(other.sums.keys()):
            raise ValueError(
                f"Cannot merge Accumulators with different target keys: "
                f"{sorted(self.sums.keys())!r} vs {sorted(other.sums.keys())!r}"
            )
        for key, tensor in other.sums.items():
            dst = self.sums[key]
            if dst.shape != tensor.shape:
                raise ValueError(
                    f"Cannot merge Accumulators with mismatched shape for {key!r}: "
                    f"{tuple(dst.shape)} vs {tuple(tensor.shape)}"
                )
        for key, tensor in other.sums.items():
            dst = self.sums[key]
            dst.add_(_safe_to(tensor, dst.device, dst.dtype))
        self.n_docs = [a + b for a, b in zip(self.n_docs, other.n_docs, strict=True)]
        self.weights = [a + b for a, b in zip(self.weights, other.weights, strict=True)]
        return self

    def state(
        self,
        device: torch.device | str | None = None,
        *,
        clone: bool = False,
    ) -> dict[str, Any]:
        """Return a plain dict snapshot of this accumulator.

        When ``device`` is provided (e.g. ``device="cpu"``), tensors are copied directly to that
        device without an intermediate same-device ``.clone()`` (0 bytes extra GPU VRAM).
        When ``device is None``, returns detached views unless ``clone=True``.
        """
        if device is not None:
            dev = torch.device(device)
            sums = {k: _safe_to(v.detach(), dev, copy=True) for k, v in self.sums.items()}
        elif clone:
            sums = {k: v.detach().clone() for k, v in self.sums.items()}
        else:
            sums = {k: v.detach() for k, v in self.sums.items()}
        return {
            "sums": sums,
            "n_docs": list(self.n_docs),
            "weights": list(self.weights),
            "doc_weighting": self.doc_weighting,
        }

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        device: torch.device | str | None = None,
        *,
        clone: bool = False,
    ) -> Accumulator:
        """Restore an :class:`Accumulator` from :meth:`state`."""
        acc = cls.__new__(cls)
        dev = None if device is None else torch.device(device)
        raw_sums: Mapping[tuple[str, int], torch.Tensor] = state["sums"]
        acc.sums = {}
        for k, v in raw_sums.items():
            if dev is None:
                acc.sums[k] = v.detach().clone() if clone else v.detach()
            elif dev.type == "mps" and v.dtype == torch.float64:
                acc.sums[k] = v.detach().float().to(dev)
            else:
                acc.sums[k] = v.detach().to(device=dev, copy=clone)
        acc.n_docs = [int(x) for x in state["n_docs"]]
        acc.weights = [float(w) for w in state["weights"]]
        acc.doc_weighting = state.get("doc_weighting", "positions")
        return acc


class _BARRouterWeightAcc:
    """Internal weighted accumulator for BAR mean routing weights across documents."""

    def __init__(self, n_layers: int, doc_weighting: DocWeighting, dtype: torch.dtype) -> None:
        self.n_layers = n_layers
        self.doc_weighting = doc_weighting
        self.dtype = dtype
        self.attn_sums: list[torch.Tensor | None] = [None] * n_layers
        self.mlp_sums: list[torch.Tensor | None] = [None] * n_layers
        self.readout_sum: torch.Tensor | None = None
        self.total_w: float = 0.0

    def record(
        self,
        maps: Sequence[Layer],
        *,
        bidir_skip: tuple[int, int, int] | None = None,
    ) -> None:
        if not maps:
            return
        n_rows = (
            bidir_skip[0] * (bidir_skip[1] - bidir_skip[2])
            if bidir_skip is not None
            else int(maps[0].n_rows)
        )
        if n_rows <= 0:
            return
        w_doc = 1.0 if self.doc_weighting == "equal" else float(n_rows)

        def _row_mean(w: torch.Tensor) -> torch.Tensor:
            w_det = w.detach()
            if bidir_skip is not None:
                w_det = _slice_bidir_rows(w_det, bidir_skip)
            return w_det.mean(dim=0).to("cpu").to(self.dtype) * w_doc

        for l_idx, m in enumerate(maps):
            if m.r_attn is not None:
                wm = _row_mean(m.r_attn.w)
                prev = self.attn_sums[l_idx]
                self.attn_sums[l_idx] = wm if prev is None else (prev + wm)
            if m.r_mlp is not None:
                wm = _row_mean(m.r_mlp.w)
                prev = self.mlp_sums[l_idx]
                self.mlp_sums[l_idx] = wm if prev is None else (prev + wm)
        last_ro = maps[-1].r_readout
        if last_ro is not None:
            wm = _row_mean(last_ro.w)
            self.readout_sum = wm if self.readout_sum is None else (self.readout_sum + wm)
        self.total_w += w_doc

    def finish(
        self,
        device: torch.device,
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], torch.Tensor | None]:
        if self.total_w <= 0.0:
            return [None] * self.n_layers, [None] * self.n_layers, None

        def _norm(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            out = t / self.total_w
            if device.type == "mps" and out.dtype == torch.float64:
                return out.float().to(device)
            return out.to(device)

        return (
            [_norm(t) for t in self.attn_sums],
            [_norm(t) for t in self.mlp_sums],
            _norm(self.readout_sum),
        )


def target_layers(lens: str, target: str, n: int, *, bar: bool = False) -> int:
    """Number of layers held by ``(lens, target)`` for an ``n``-layer stack."""
    return n - 1 if ((lens, target) == ("R", "out") and not bar) else n


def _is_bar_maps(maps: Sequence[Layer | None]) -> bool:
    """Detect BAR stacks (routers or passthrough cell boundaries), matching ``relp.layers.compose``."""
    return any(
        m is not None
        and (m.opens or m.closes or m.r_attn is not None or m.r_mlp is not None or m.r_readout is not None)
        for m in maps
    )


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, AsyncZeroRowsError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if any(
            tok in msg
            for tok in ("out of memory", "can't allocate memory", "cannot allocate memory", "command buffer")
        ):
            return True
        if "mpsgraph" in msg and any(tok in msg for tok in ("memory", "alloc", "size", "buffer")):
            return True
    return False


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


class _AsyncCpuRing:
    """Reusable CUDA copy-stream + 2-slot flat pinned host staging ring cached on CPU-backed accumulators."""

    def __init__(self, dev: torch.device, cap_numel: int, dtype: torch.dtype, *, n_tensors: int = 1) -> None:
        self.key = (dev, dtype, n_tensors)
        self.dev = dev
        self.dtype = dtype
        self.n_tensors = n_tensors
        self.cap_numel = max(1, int(cap_numel))
        self.stream = torch.cuda.Stream(device=dev)
        self.slots: list[tuple[tuple[torch.Tensor, ...], torch.cuda.Event, torch.cuda.Event]] = []
        self.pending: list[tuple[Callable[[tuple[torch.Tensor, ...]], Any], tuple[torch.Tensor, ...], tuple[int, ...]] | None] = []
        with torch.inference_mode(False):
            for _ in range(2):
                pins = tuple(
                    torch.empty(self.cap_numel, dtype=dtype, device="cpu", pin_memory=True) for _ in range(n_tensors)
                )
                self.slots.append((pins, torch.cuda.Event(), torch.cuda.Event()))
                self.pending.append(None)
        self.next_slot: int = 0

    def ensure_capacity(self, numel: int) -> None:
        if numel <= self.cap_numel:
            return
        self.flush(accumulate=True)
        self.cap_numel = int(numel)
        with torch.inference_mode(False):
            for slot in range(len(self.slots)):
                _, ready_ev, done_ev = self.slots[slot]
                pins = tuple(
                    torch.empty(self.cap_numel, dtype=self.dtype, device="cpu", pin_memory=True)
                    for _ in range(self.n_tensors)
                )
                self.slots[slot] = (pins, ready_ev, done_ev)

    def drain_slot(self, slot: int, *, accumulate: bool = True) -> None:
        pend = self.pending[slot]
        if pend is None:
            return
        fn, _keep, shape = pend
        pins, _ready_ev, done_ev = self.slots[slot]
        done_ev.synchronize()
        self.pending[slot] = None
        if accumulate:
            n = 1
            for dim in shape:
                n *= dim
            fn(tuple(p[:n].view(shape) for p in pins))

    def flush(self, *, accumulate: bool = True) -> None:
        for slot in range(len(self.pending)):
            self.drain_slot(slot, accumulate=accumulate)

    def enqueue(
        self,
        tensors: tuple[torch.Tensor, ...],
        apply_fn: Callable[[tuple[torch.Tensor, ...]], Any],
    ) -> None:
        shape = tuple(int(s) for s in tensors[0].shape)
        numel = int(tensors[0].numel())
        self.ensure_capacity(numel)
        slot = self.next_slot
        self.next_slot = (slot + 1) % len(self.slots)
        self.drain_slot(slot, accumulate=True)
        pins, ready_ev, done_ev = self.slots[slot]
        staged = tuple(t.detach().to(dtype=self.dtype).contiguous() for t in tensors)
        ready_ev.record(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready_ev)
            for p, s in zip(pins, staged, strict=True):
                s.record_stream(self.stream)
                p[:numel].view(shape).copy_(s, non_blocking=True)
            done_ev.record(self.stream)
        self.pending[slot] = (apply_fn, staged, shape)


def _get_async_ring(
    owner: Any,
    dev: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    n_tensors: int = 1,
) -> _AsyncCpuRing:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    key = (dev, dtype, n_tensors)
    ring: _AsyncCpuRing | None = getattr(owner, "_async_ring", None)
    if ring is None or ring.key != key:
        if ring is not None:
            ring.flush(accumulate=True)
        ring = _AsyncCpuRing(dev, numel, dtype, n_tensors=n_tensors)
        setattr(owner, "_async_ring", ring)
    else:
        ring.ensure_capacity(numel)
    return ring


def _discard_async_ring(owner: Any) -> None:
    if owner is None:
        return
    ring: _AsyncCpuRing | None = getattr(owner, "_async_ring", None)
    if ring is not None:
        ring.flush(accumulate=False)


class _DocOut:
    """Per-document accumulation target.

    - On MPS (``dev.type == "mps"``): stages writes on CPU so asynchronous Metal zero-row
      collapse can be checked once per document and rolled back atomically on retry.
    - On CUDA with CPU-backed ``acc``: uses a cached 2-slot pinned-memory async D2H ring on
      ``acc`` so transfers overlap with the next layer's GPU work (making non-contiguous inputs
      contiguous on GPU before D2H transfer).
    - On CUDA with GPU-backed ``acc`` or pure CPU: accumulates directly in-place with zero
      staging buffers. Sets ``dirty[0] = True`` on the first direct write so retry logic never
      silently double-counts after a mid-sweep failure.
    """

    def __init__(
        self,
        acc: Accumulator,
        kinds: set[str],
        half: int,
        dev: torch.device,
        dirty: list[bool] | None = None,
    ) -> None:
        self.acc = acc
        self.half = half
        self.dev = dev
        self.staged: bool = dev.type == "mps"
        self._dirty = dirty
        if self.staged:
            stage_cache: dict[str, torch.Tensor] | None = getattr(acc, "_mps_stage_bufs", None)
            if stage_cache is None:
                stage_cache = {}
                setattr(acc, "_mps_stage_bufs", stage_cache)
            self.bufs: dict[str, torch.Tensor] = {}
            for t in kinds:
                ref = acc.sums[(t, half)]
                cached = stage_cache.get(t)
                if cached is not None and cached.shape == ref.shape and cached.dtype == ref.dtype:
                    cached.zero_()
                    self.bufs[t] = cached
                else:
                    with torch.inference_mode(False):
                        buf = torch.zeros(ref.shape, device="cpu", dtype=ref.dtype)
                    stage_cache[t] = buf
                    self.bufs[t] = buf
        else:
            self.bufs = {t: acc.sums[(t, half)] for t in kinds}
        first_buf = next(iter(self.bufs.values())) if self.bufs else None
        self._async_cpu: bool = (
            (not self.staged)
            and dev.type == "cuda"
            and first_buf is not None
            and first_buf.device.type == "cpu"
        )
        self._active_rings: list[_AsyncCpuRing] = []

    def target_layers(self, kind: str) -> int:
        return int(self.bufs[kind].shape[0])

    def _mark_dirty(self) -> None:
        if not self.staged and self._dirty is not None:
            self._dirty[0] = True

    def _ring_for(self, shape: tuple[int, ...], dtype: torch.dtype) -> _AsyncCpuRing:
        ring = _get_async_ring(self.acc, self.dev, shape, dtype, n_tensors=1)
        if ring not in self._active_rings:
            self._active_rings.append(ring)
        return ring

    def flush(self, *, accumulate: bool = True) -> None:
        for ring in self._active_rings:
            ring.flush(accumulate=accumulate)

    def add(self, kind: str, layer: int, val: torch.Tensor) -> None:
        dst = self.bufs[kind]
        self._mark_dirty()
        if self._async_cpu and val.device.type == "cuda" and dst.device.type == "cpu":
            ring = self._ring_for(tuple(int(s) for s in val.shape), dst.dtype)
            ring.enqueue((val,), lambda pins, _d=dst, _l=layer: _d[_l].add_(pins[0]))
            return
        dst[layer].add_(_safe_to(val, dst.device, dst.dtype))

    def add_many(self, targets: Sequence[tuple[str, int]], val: torch.Tensor) -> None:
        if not targets:
            return
        if len(targets) == 1:
            self.add(targets[0][0], targets[0][1], val)
            return
        self._mark_dirty()
        first_dst = self.bufs[targets[0][0]]
        if self._async_cpu and val.device.type == "cuda" and first_dst.device.type == "cpu":
            t_list = list(targets)
            ring = self._ring_for(tuple(int(s) for s in val.shape), first_dst.dtype)

            def _apply(pins: tuple[torch.Tensor, ...]) -> None:
                p = pins[0]
                for kind, layer in t_list:
                    self.bufs[kind][layer].add_(p)

            ring.enqueue((val,), _apply)
            return
        conv = _safe_to(val, first_dst.device, first_dst.dtype)
        for kind, layer in targets:
            dst = self.bufs[kind]
            if dst.device == conv.device and dst.dtype == conv.dtype:
                dst[layer].add_(conv)
            else:
                dst[layer].add_(_safe_to(val, dst.device, dst.dtype))

    def add_cols(self, kind: str, layer: int, start: int, end: int, val: torch.Tensor) -> None:
        dst = self.bufs[kind]
        self._mark_dirty()
        if self._async_cpu and val.device.type == "cuda" and dst.device.type == "cpu":
            ring = self._ring_for(tuple(int(s) for s in val.shape), dst.dtype)
            ring.enqueue((val,), lambda pins, _d=dst, _l=layer, _s=start, _e=end: _d[_l, :, _s:_e].add_(pins[0]))
            return
        src = val.contiguous() if (val.device.type != "cpu" and dst.device.type == "cpu" and not val.is_contiguous()) else val
        dst[layer, :, start:end].add_(_safe_to(src, dst.device, dst.dtype))

    def add_many_cols(
        self,
        targets: Sequence[tuple[str, int]],
        start: int,
        end: int,
        val: torch.Tensor,
    ) -> None:
        if not targets:
            return
        if len(targets) == 1:
            self.add_cols(targets[0][0], targets[0][1], start, end, val)
            return
        self._mark_dirty()
        first_dst = self.bufs[targets[0][0]]
        if self._async_cpu and val.device.type == "cuda" and first_dst.device.type == "cpu":
            t_list = list(targets)
            ring = self._ring_for(tuple(int(s) for s in val.shape), first_dst.dtype)

            def _apply(pins: tuple[torch.Tensor, ...]) -> None:
                p = pins[0]
                for kind, layer in t_list:
                    self.bufs[kind][layer, :, start:end].add_(p)

            ring.enqueue((val,), _apply)
            return
        src = (
            val.contiguous()
            if (val.device.type != "cpu" and first_dst.device.type == "cpu" and not val.is_contiguous())
            else val
        )
        conv = _safe_to(src, first_dst.device, first_dst.dtype)
        for kind, layer in targets:
            dst = self.bufs[kind]
            if dst.device == conv.device and dst.dtype == conv.dtype:
                dst[layer, :, start:end].add_(conv)
            else:
                dst[layer, :, start:end].add_(_safe_to(src, dst.device, dst.dtype))

    def add_rows(self, kind: str, layer: int, start: int, end: int, val: torch.Tensor) -> None:
        dst = self.bufs[kind]
        self._mark_dirty()
        if self._async_cpu and val.device.type == "cuda" and dst.device.type == "cpu":
            ring = self._ring_for(tuple(int(s) for s in val.shape), dst.dtype)
            ring.enqueue((val,), lambda pins, _d=dst, _l=layer, _s=start, _e=end: _d[_l, _s:_e].add_(pins[0]))
            return
        dst[layer, start:end].add_(_safe_to(val, dst.device, dst.dtype))

    def add_many_rows(
        self,
        targets: Sequence[tuple[str, int]],
        start: int,
        end: int,
        val: torch.Tensor,
    ) -> None:
        if not targets:
            return
        if len(targets) == 1:
            self.add_rows(targets[0][0], targets[0][1], start, end, val)
            return
        self._mark_dirty()
        first_dst = self.bufs[targets[0][0]]
        if self._async_cpu and val.device.type == "cuda" and first_dst.device.type == "cpu":
            t_list = list(targets)
            ring = self._ring_for(tuple(int(s) for s in val.shape), first_dst.dtype)

            def _apply(pins: tuple[torch.Tensor, ...]) -> None:
                p = pins[0]
                for kind, layer in t_list:
                    self.bufs[kind][layer, start:end].add_(p)

            ring.enqueue((val,), _apply)
            return
        conv = _safe_to(val, first_dst.device, first_dst.dtype)
        for kind, layer in targets:
            dst = self.bufs[kind]
            if dst.device == conv.device and dst.dtype == conv.dtype:
                dst[layer, start:end].add_(conv)
            else:
                dst[layer, start:end].add_(_safe_to(val, dst.device, dst.dtype))

    def commit(self, w_doc: float) -> None:
        self.flush(accumulate=True)
        if self.staged:
            for t, val in self.bufs.items():
                dst = self.acc.sums[(t, self.half)]
                dst.add_(val if dst.device.type == "cpu" else val.to(device=dst.device))
        self.acc.n_docs[self.half] += 1
        self.acc.weights[self.half] += w_doc


_HESS_STAGE_MAX_BYTES: int = 2 << 30


class _DocHess:
    """Per-document Hessian accumulation target mirroring :class:`_DocOut`.

    When ``acc`` lives on CPU and compute runs on CUDA, reuses a cached 2-slot pinned-memory
    async D2H ring on ``acc`` (zero per-doc ``cudaHostAlloc`` / stream / event creation).
    """

    def __init__(
        self,
        acc: HessianAccumulator,
        half: int,
        dev: torch.device,
        dirty: list[bool] | None = None,
    ) -> None:
        self.acc = acc
        self.half = half
        self.dev = dev
        self.staged: bool = dev.type == "mps"
        self._dirty = dirty
        self._touched: bool = False
        self.targets: set[str] = set(acc.targets)
        sides: tuple[HessianSide, ...] = ("out", "in")
        if self.staged:
            stage_cache: dict[tuple[str, HessianSide], torch.Tensor] | None = getattr(acc, "_mps_stage_bufs", None)
            if stage_cache is None:
                stage_cache = {}
                setattr(acc, "_mps_stage_bufs", stage_cache)
            self.bufs: dict[tuple[str, HessianSide], torch.Tensor] = {}
            for t in self.targets:
                for side in sides:
                    ref = acc.sums[(t, side, half)]
                    cached = stage_cache.get((t, side))
                    if cached is not None and cached.shape == ref.shape and cached.dtype == ref.dtype:
                        cached.zero_()
                        self.bufs[(t, side)] = cached
                    else:
                        with torch.inference_mode(False):
                            buf = torch.zeros(ref.shape, device="cpu", dtype=ref.dtype)
                        stage_cache[(t, side)] = buf
                        self.bufs[(t, side)] = buf
        else:
            self.bufs = {
                (t, side): acc.sums[(t, side, half)]
                for t in self.targets
                for side in sides
            }
        first_buf = next(iter(self.bufs.values())) if self.bufs else None
        self._async_cpu: bool = (
            (not self.staged)
            and dev.type == "cuda"
            and first_buf is not None
            and first_buf.device.type == "cpu"
        )
        self._ring: _AsyncCpuRing | None = None
        if self._async_cpu and first_buf is not None:
            d_sz = int(first_buf.shape[-1])
            self._ring = _get_async_ring(acc, dev, (d_sz, d_sz), first_buf.dtype, n_tensors=2)

    def flush(self, *, accumulate: bool = True) -> None:
        if self._ring is not None:
            self._ring.flush(accumulate=accumulate)

    def add_many(
        self,
        targets: Sequence[tuple[str, int]],
        So: torch.Tensor,
        Si: torch.Tensor,
        w_doc: float,
    ) -> None:
        if not targets:
            return
        self._touched = True
        if not self.staged and self._dirty is not None:
            self._dirty[0] = True
        first_o = self.bufs[(targets[0][0], "out")]
        if self._ring is not None and So.device.type == "cuda":
            t_list = list(targets)

            def _apply(pins: tuple[torch.Tensor, ...]) -> None:
                po, pi = pins
                for kind, layer in t_list:
                    self.bufs[(kind, "out")][layer].add_(po, alpha=w_doc)
                    self.bufs[(kind, "in")][layer].add_(pi, alpha=w_doc)

            self._ring.enqueue((So, Si), _apply)
            return

        first_i = self.bufs[(targets[0][0], "in")]
        so_conv = _safe_to(So, first_o.device, first_o.dtype)
        si_conv = _safe_to(Si, first_i.device, first_i.dtype)
        for kind, layer in targets:
            dst_o = self.bufs[(kind, "out")]
            dst_i = self.bufs[(kind, "in")]
            if dst_o.device == so_conv.device and dst_o.dtype == so_conv.dtype:
                dst_o[layer].add_(so_conv, alpha=w_doc)
            else:
                dst_o[layer].add_(_safe_to(So, dst_o.device, dst_o.dtype), alpha=w_doc)
            if dst_i.device == si_conv.device and dst_i.dtype == si_conv.dtype:
                dst_i[layer].add_(si_conv, alpha=w_doc)
            else:
                dst_i[layer].add_(_safe_to(Si, dst_i.device, dst_i.dtype), alpha=w_doc)

    def commit(self, w_doc: float) -> None:
        self.flush(accumulate=True)
        if not self._touched:
            return
        if self.staged:
            for (t, side), val in self.bufs.items():
                dst = self.acc.sums[(t, side, self.half)]
                dst.add_(val if dst.device.type == "cpu" else val.to(device=dst.device))
        self.acc.record_doc(self.half, w_doc)


def _vjp_with_mid(
    m: Layer,
    G: torch.Tensor,
    row_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pull cotangents back through one layer, also returning the per-position ``mid`` cotangent."""
    work = promote_work_dtype(_dtype(m))
    Gw = G.to(work)
    if m.s is not None:
        Gw = Gw * m.s
    gm = _mlp_layer_vjp(m, _apply_gain(Gw, m.mlp_gain, work=work))
    if m.parallel:
        ga = mix_vjp(m, _apply_gain(Gw, m.attn_gain, work=work))
        Gw = Gw + gm + ga
        est = (Gw * row_w[None, :, None]).sum(dim=1)
        return Gw, Gw, est, est
    Gw = Gw + gm
    g_mid = Gw
    mid_est = (g_mid * row_w[None, :, None]).sum(dim=1)
    ga = mix_vjp(m, _apply_gain(Gw, m.attn_gain, work=work))
    Gw = Gw + ga
    return Gw, g_mid, mid_est, (Gw * row_w[None, :, None]).sum(dim=1)


def _check_doc_mps_zeros(
    doc_out: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    dim_batch: int,
    expect_nonzero: bool,
    sweep_dim: int | None = None,
    skip_zero_layers: Mapping[str, set[int]] | None = None,
) -> None:
    """Check once per document (on CPU-staged output, zero GPU sync) for MPS async zero-row collapse.

    When ``sweep_dim`` is provided (``-1`` for R-lens rows, ``-2`` for S-lens columns when
    ``basis is None``), checks per-direction maxima along the sweep axis so partial-block Metal
    silent zeroing is caught. When ``dim_batch <= 1``, genuine zero rows/layers (e.g. ablated
    weights or nullspace bases) are accepted cleanly without raising.
    """
    if device.type != "mps" or not expect_nonzero or dim_batch <= 1:
        return
    for t, val in doc_out.items():
        if val.numel() == 0:
            continue
        skip_set = None if skip_zero_layers is None else skip_zero_layers.get(t)
        if sweep_dim is not None:
            dir_zero = (val.amax(dim=sweep_dim) == 0.0) & (val.amin(dim=sweep_dim) == 0.0)
            for l_idx in range(int(dir_zero.shape[0])):
                if skip_set is not None and l_idx in skip_set:
                    continue
                if bool(dir_zero[l_idx].any().item()):
                    raise AsyncZeroRowsError(
                        f"MPS transport pass returned zero direction(s) for target {t!r} "
                        f"layer {l_idx} at dim_batch={dim_batch}"
                    )
        else:
            layer_zero = (val.amax(dim=(-2, -1)) == 0.0) & (val.amin(dim=(-2, -1)) == 0.0)
            for l_idx in range(int(layer_zero.shape[0])):
                if skip_set is not None and l_idx in skip_set:
                    continue
                if bool(layer_zero[l_idx].item()):
                    raise AsyncZeroRowsError(
                        f"MPS transport pass returned an all-zero layer Jacobian for target {t!r} "
                        f"layer {l_idx} at dim_batch={dim_batch}"
                    )


def _row_weights(
    N: int,
    mask: torch.Tensor | None,
    doc_weighting: DocWeighting,
    device: torch.device,
    work: torch.dtype,
) -> tuple[torch.Tensor, float]:
    """Build per-row sum weights ``[N]`` and document weight scalar."""
    if mask is None:
        count = float(N)
        if doc_weighting == "equal":
            if count <= 0.0:
                return torch.zeros(N, device=device, dtype=work), 0.0
            return torch.full((N,), 1.0 / count, device=device, dtype=work), 1.0
        return torch.ones(N, device=device, dtype=work), count
    base = _safe_to(mask.detach(), device, work).reshape(N)
    count = float(base.sum().item())
    if doc_weighting == "equal":
        if count <= 0.0:
            return base, 0.0
        return base / count, 1.0
    return base, count


def _tangent_dtype(maps: Sequence[Layer]) -> torch.dtype:
    dt = _dtype(maps[0])
    if dt == torch.float64:
        return torch.float64
    if dt == torch.bfloat16:
        return torch.bfloat16
    if dt == torch.float16:
        _, _, dev = rows(maps)
        if dev.type != "cuda" or torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return torch.float32


def _sweep_tf32_ctx(maps: Sequence[Layer | None]) -> contextlib.AbstractContextManager[None]:
    """Force full IEEE FP32 on FP32 models; half-precision models honor the caller's TF32 setting."""
    if any(m is not None and _dtype(m) == torch.float32 for m in maps):
        return no_tf32()
    return contextlib.nullcontext()


def _blocks(k: int, dim_batch: int, N: int = 128) -> list[tuple[int, int]]:
    shift = (max(0, N - 1) // 128).bit_length()
    b_eff = max(1, min(dim_batch, max(32, dim_batch >> shift)))
    return [(s, min(b_eff, k - s)) for s in range(0, k, b_eff)]


def _contracts(maps: Sequence[Layer], tangents: int, d: int) -> bool:
    """Whether to use the layer-major contracted-MLP sweep."""
    return tangents == d and bool(maps)


def _contract_mlp_chunk(c: MLPChunk) -> torch.Tensor:
    """Contract a non-FP8 dense MLP chunk into ``[n, d, d]`` matching ``mlp_bmm_jvp`` / ``mlp_bmm_vjp``."""
    dt = c.mlp.wd.dtype
    rescale = dt == torch.float16
    fold_in = (not c.fp8) and _pure_scale(c.n2, rescale)
    return _contract_rows(c.mlp, c.n2.a.to(dt) if (fold_in and c.n2 is not None) else None)


def _alloc_cpu_stage(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    dev: torch.device,
) -> torch.Tensor:
    """Allocate a CPU staging buffer (pinned on CUDA for non-blocking D2H copies, falling back cleanly)."""
    if dev.type == "cuda":
        try:
            return torch.empty(shape, device="cpu", dtype=dtype, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(shape, device="cpu", dtype=dtype)


def _avail_mps_bytes() -> int | None:
    if hasattr(torch, "mps") and hasattr(torch.mps, "recommended_max_memory"):
        rec = int(torch.mps.recommended_max_memory())
        alloc = int(torch.mps.current_allocated_memory()) if hasattr(torch.mps, "current_allocated_memory") else 0
        return max(0, rec - alloc)
    return None


def _fp8_rmax(w: torch.Tensor) -> torch.Tensor:
    """Cached per-neuron row maxima ``[F]`` fp32 keyed on ``(w.device, w._version)``."""
    if w.is_inference():
        return w.abs().amax(dim=1).float()
    key = (w.device, int(w._version))
    cached: tuple[tuple[torch.device, int], torch.Tensor] | None = getattr(w, "_fp8_rmax_cache", None)
    if cached is None or cached[0] != key:
        with torch.inference_mode(False), torch.no_grad():
            r = w.abs().amax(dim=1).float()
        setattr(w, "_fp8_rmax_cache", (key, r))
        return r
    return cached[1]


def _mlp_chunk(d: int, fp8: bool, dev: torch.device) -> int:
    base = 2 * MLP_CHUNK if fp8 else MLP_CHUNK
    if dev.type != "cuda":
        return base
    try:
        total_b = int(torch.cuda.get_device_properties(dev).total_memory)
    except Exception:
        return base
    if d <= 2048 and total_b >= (40 << 30):
        return 128 if fp8 else 64
    if d <= 4096 and total_b >= (70 << 30):
        return 64 if fp8 else 32
    return base


def _outer_tile(
    k: int,
    N: int,
    d: int,
    n_bufs: int,
    tdt: torch.dtype,
    dev: torch.device,
    dim_batch: int,
    *,
    max_outer_dirs: int | None = None,
) -> int:
    """Choose outer direction tile size ``k_outer <= k`` bounding ``[k_outer, N, d]`` working VRAM.

    On CUDA, queries available VRAM once per document (outside the layer loop) and sizes ``k_outer`` to
    fit within ~50% of available VRAM rounded down to a multiple of ``dim_batch`` (at least
    ``min(k, max(1, dim_batch))``), returning ``k`` unchanged whenever all directions fit in one
    pass. On CPU/MPS returns ``k`` unless bounded by ``max_outer_dirs`` or ``_MAX_OUTER_DIRS``.
    """
    k_i = max(1, int(k))
    cap = max_outer_dirs
    if _MAX_OUTER_DIRS is not None:
        cap = _MAX_OUTER_DIRS if cap is None else min(cap, _MAX_OUTER_DIRS)
    out = k_i
    avail_bytes: int | None = None
    if dev.type == "cuda":
        avail_bytes = _avail_cuda_bytes(dev)
    elif dev.type == "mps":
        avail_bytes = _avail_mps_bytes()
    if avail_bytes is not None:
        elem_bytes = torch.empty((), dtype=tdt).element_size()
        per_dir = max(1, int(n_bufs) * int(N) * int(d) * int(elem_bytes))
        single_pass_headroom = max(12 << 30, int(0.25 * float(avail_bytes)))
        if k_i * per_dir <= avail_bytes - single_pass_headroom:
            out = k_i
        else:
            raw_k = int((0.50 * float(avail_bytes)) // per_dir)
            shift = (max(0, int(N) - 1) // 128).bit_length()
            b_eff = max(1, min(int(dim_batch), max(32, int(dim_batch) >> shift)))
            if raw_k >= k_i:
                out = k_i
            elif raw_k >= b_eff:
                out = (raw_k // b_eff) * b_eff
            else:
                out = max(1, raw_k)
    if cap is not None:
        out = max(1, min(out, int(cap)))
    return out


_MCache = dict[int, list[tuple[torch.Tensor, torch.Tensor | None]]]


def _m_cache_bytes(m_cache: _MCache | None) -> int:
    if not m_cache:
        return 0
    return sum(
        int(m_t.numel()) * int(m_t.element_size())
        for chunks in m_cache.values()
        for m_t, _ in chunks
    )


def _outer_tile_evicting_cache(
    m_cache: _MCache | None,
    k: int,
    N: int,
    d: int,
    n_bufs: int,
    tdt: torch.dtype,
    dev: torch.device,
    dim_batch: int,
    *,
    max_outer_dirs: int | None = None,
) -> int:
    """Compute ``k_outer``, evicting cached MLP contractions if needed so cache never forces tiling."""
    k_outer = _outer_tile(k, N, d, n_bufs, tdt, dev, dim_batch, max_outer_dirs=max_outer_dirs)
    cap = max_outer_dirs
    if _MAX_OUTER_DIRS is not None:
        cap = _MAX_OUTER_DIRS if cap is None else min(cap, _MAX_OUTER_DIRS)
    target_k = k if cap is None else min(k, int(cap))
    if m_cache and dev.type in ("cuda", "mps") and k_outer < target_k:
        evicted = False
        for layer_id in sorted(m_cache.keys(), reverse=True):
            m_cache.pop(layer_id, None)
            evicted = True
            k_outer = _outer_tile(k, N, d, n_bufs, tdt, dev, dim_batch, max_outer_dirs=max_outer_dirs)
            if k_outer >= target_k:
                break
        if evicted:
            _empty_device_cache(dev)
    return k_outer


def _can_cache_m(
    dev: torch.device,
    need_bytes: int,
    reserve_bytes: int = 0,
    *,
    cached_bytes: int = 0,
) -> bool:
    if dev.type == "cuda":
        with torch.cuda.device(dev):
            free_b, total_b = torch.cuda.mem_get_info(dev)
            avail_b = free_b + (torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
        return avail_b - need_bytes > max(8 << 30, int(total_b * 0.25), int(reserve_bytes))
    if dev.type == "mps":
        if hasattr(torch, "mps") and hasattr(torch.mps, "recommended_max_memory"):
            rec = int(torch.mps.recommended_max_memory())
            alloc = int(torch.mps.current_allocated_memory()) if hasattr(torch.mps, "current_allocated_memory") else 0
            avail_b = max(0, rec - alloc)
            return avail_b - need_bytes > max(int(rec * 0.25), int(reserve_bytes))
        return False
    avail_cpu = _avail_cpu_bytes()
    return (
        cached_bytes + need_bytes <= min(2 << 30, avail_cpu // 2)
        and avail_cpu - (cached_bytes + need_bytes) > int(reserve_bytes)
    )


def _dequant_fp8(m8: torch.Tensor, s: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return (m8.float() * s).to(dt)


def _seed(b: int, N: int, d: int, start: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.zeros(b, N, d, device=device, dtype=dtype)
    i = torch.arange(b, device=device)
    x[i, :, start + i] = 1.0
    return x


def _fp8_seed(holder: Any, device: torch.device) -> torch.Tensor:
    if holder is not None and not isinstance(holder, StackSpec):
        s: torch.Tensor | None = getattr(holder, "_fp8_seed", None)
        if s is None or s.device != device:
            with torch.inference_mode(False):
                s = torch.tensor(1, dtype=torch.int32, device=device)
            setattr(holder, "_fp8_seed", s)
    else:
        s = _FP8_SEEDS.get(device)
        if s is None:
            with torch.inference_mode(False):
                s = torch.tensor(1, dtype=torch.int32, device=device)
            _FP8_SEEDS[device] = s
    s.add_(1000003)
    return s


_COMPILE_FAILED: set[tuple[Callable[..., Any], str]] = set()


@functools.cache
def _compiled(step: Callable[..., Any]) -> Callable[..., Any]:
    if torch._dynamo.config.cache_size_limit < 64:
        torch._dynamo.config.cache_size_limit = 64
    return torch.compile(step, dynamic=True)


@functools.cache
def _compiled_with_fallback(step: Callable[..., Any], dev_type: str) -> Callable[..., Any]:
    compiled_fn = _compiled(step)
    key = (step, dev_type)
    name = getattr(step, "__name__", repr(step))

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if key in _COMPILE_FAILED:
            return step(*args, **kwargs)
        try:
            return compiled_fn(*args, **kwargs)
        except RuntimeError as exc:
            if _is_oom(exc):
                raise
            _COMPILE_FAILED.add(key)
            log.warning("rslens: compiled step %s failed on %s (%s); falling back to eager", name, dev_type, exc)
            return step(*args, **kwargs)

    return _wrapped


def _should_compile(compile_steps: CompileSteps, device: torch.device, d: int) -> bool:
    """Resolve ``compile_steps``: ``"auto"`` compiles on CUDA (MPS eager beats Inductor and avoids Metal Dynamo crashes)."""
    if compile_steps == "auto":
        return device.type == "cuda"
    return bool(compile_steps) and device.type in ("cuda", "mps")


def _maybe_compile(step: Callable[..., Any], device: torch.device, enable: bool) -> Callable[..., Any]:
    if not (enable and device.type in ("cuda", "mps")):
        return step
    if (step, device.type) in _COMPILE_FAILED:
        return step
    return _compiled_with_fallback(step, device.type)


def _input_read_mlp_step(m: Layer, G: torch.Tensor) -> torch.Tensor:
    Gw = G * m.s if m.s is not None else G
    if m.mlp is None:
        return Gw
    return Gw + _mlp_layer_vjp(m, _apply_gain(Gw, m.mlp_gain))


def _input_read_mix_step(m: Layer, G: torch.Tensor) -> torch.Tensor:
    if m.mix is None:
        return G
    return G + mix_vjp(m, _apply_gain(G, m.attn_gain))


def _input_read_dn_step(m: Layer, G: torch.Tensor) -> torch.Tensor:
    return _input_read_mix_step(m, G)


def _input_read_par_step(m: Layer, G: torch.Tensor) -> torch.Tensor:
    Gw = G * m.s if m.s is not None else G
    out = Gw
    if m.mlp is not None:
        out = out + _mlp_layer_vjp(m, _apply_gain(Gw, m.mlp_gain))
    if m.mix is not None:
        out = out + mix_vjp(m, _apply_gain(Gw, m.attn_gain))
    return out


def _input_read_par_dn_step(m: Layer, G: torch.Tensor) -> torch.Tensor:
    return _input_read_par_step(m, G)


def _res_resident(model_or_spec: StackSpec | nn.Module, layer: int) -> None:
    if isinstance(model_or_spec, nn.Module):
        resident(model_or_spec, layer)


def _res_prefetch(model_or_spec: StackSpec | nn.Module, layer: int) -> None:
    if isinstance(model_or_spec, nn.Module):
        prefetch(model_or_spec, layer)


def _has_offload(model_or_spec: StackSpec | nn.Module) -> bool:
    return isinstance(model_or_spec, nn.Module) and getattr(model_or_spec, "_offload", None) is not None


def _has_bidirectional_attn(model_or_spec: StackSpec | nn.Module) -> bool:
    """Return True if any attention block in ``model_or_spec`` uses ``causal=False``."""
    if isinstance(model_or_spec, StackSpec):
        return any(isinstance(b.mixer, AttentionSpec) and not b.mixer.causal for b in model_or_spec.blocks)
    cfg = getattr(model_or_spec, "config", None)
    if cfg is not None and getattr(cfg, "is_causal", None) is False:
        return True
    try:
        for layer in get_layers(model_or_spec):
            mod = None
            try:
                mod = _layer_module(layer, _layer_parts(layer).mixer)
            except Exception:
                mod = None
            candidates = (
                (mod,)
                if mod is not None
                else (getattr(layer, attr, None) for attr in ("attn", "self_attn", "attention"))
            )
            for m in candidates:
                if m is not None and (
                    getattr(m, "causal", True) is False or getattr(m, "is_causal", True) is False
                ):
                    return True
    except Exception:
        pass
    return False


def _input_batch_seq_len(
    inputs: torch.Tensor,
    embeds: torch.Tensor | None,
    drop_last: bool,
) -> tuple[int, int]:
    """Resolve ``(B, T_eff)`` matching ``relp.layers.compose._run``."""
    if embeds is not None or inputs.is_floating_point():
        h_raw = inputs if embeds is None else embeds
        if h_raw.ndim == 2:
            B, T_raw = 1, int(h_raw.shape[0])
        elif h_raw.ndim == 3:
            B, T_raw = int(h_raw.shape[0]), int(h_raw.shape[1])
        else:
            raise ValueError(f"Floating inputs/embeds must be 2D or 3D, got shape {tuple(h_raw.shape)}")
    else:
        if inputs.ndim == 1:
            B, T_raw = 1, int(inputs.shape[0])
        elif inputs.ndim == 2:
            B, T_raw = int(inputs.shape[0]), int(inputs.shape[1])
        else:
            raise ValueError(f"Token-ID inputs must be 1D or 2D, got shape {tuple(inputs.shape)}")
    T_eff = (T_raw - 1) if drop_last else T_raw
    return B, T_eff


def _resolve_bidir_skip(
    target: StackSpec | nn.Module,
    inputs: torch.Tensor,
    embeds: torch.Tensor | None,
    drop_last: bool,
    eff_skip: int,
    maps: Sequence[Layer | None] | None = None,
) -> tuple[int, int, int] | None:
    """Return ``(B, T_eff, eff_skip)`` when bidirectional attention must linearize at ``first=0`` and mask ``< eff_skip``."""
    if eff_skip <= 0 or not _has_bidirectional_attn(target):
        return None
    B, T_eff = _input_batch_seq_len(inputs, embeds, drop_last)
    if eff_skip >= T_eff:
        raise ValueError(f"first valid position {eff_skip} outside [0, {T_eff})")
    if maps is not None:
        active = [m for m in maps if m is not None]
        if active and int(active[0].n_rows) == B * (T_eff - eff_skip):
            return None
    return (B, T_eff, eff_skip)


def _slice_bidir_rows(x: torch.Tensor, bidir_skip: tuple[int, int, int]) -> torch.Tensor:
    B, T_eff, skip = bidir_skip
    if B == 1:
        return x[skip:]
    return x.view(B, T_eff, *x.shape[1:])[:, skip:].reshape(B * (T_eff - skip), *x.shape[1:])


def _keep_hess_rows(x: torch.Tensor, bidir_skip: tuple[int, int, int] | None) -> torch.Tensor:
    if bidir_skip is None:
        return x
    B, T_eff, skip = bidir_skip
    if B == 1:
        return x[:, skip:, :]
    return x.view(int(x.shape[0]), B, T_eff, int(x.shape[2]))[:, :, skip:, :].reshape(
        int(x.shape[0]), B * (T_eff - skip), int(x.shape[2])
    )


def _wrap_bidir_cov_cb(
    cb: CovCallback | None,
    bidir_skip: tuple[int, int, int] | None,
) -> CovCallback | None:
    if cb is None or bidir_skip is None:
        return cb

    def _wrapped(point: str, layer: int, x: torch.Tensor, centre: bool) -> None:
        if x.numel() == 0:
            return
        cb(point, layer, _slice_bidir_rows(x, bidir_skip), centre)

    return _wrapped


def _apply_bidir_skip_mask(
    mask: torch.Tensor | None,
    bidir_skip: tuple[int, int, int],
) -> torch.Tensor:
    """Zero positions ``< skip`` while accepting caller masks of length ``N_kept`` or ``N_full``."""
    B, T_eff, skip = bidir_skip
    N_full = B * T_eff
    N_kept = B * (T_eff - skip)
    if mask is None:
        out = torch.ones((B, T_eff), dtype=torch.float32)
        out[:, :skip] = 0.0
        return out.reshape(N_full)
    flat = mask.detach().reshape(-1)
    n_m = int(flat.numel())
    if n_m == N_kept:
        if B == 1:
            return torch.cat((torch.zeros(skip, device=flat.device, dtype=flat.dtype), flat), dim=0)
        z = torch.zeros((B, skip), device=flat.device, dtype=flat.dtype)
        return torch.cat((z, flat.view(B, T_eff - skip)), dim=1).reshape(N_full)
    if n_m == N_full:
        out = flat.clone().view(B, T_eff)
        out[:, :skip] = 0
        return out.reshape(N_full)
    raise ValueError(
        f"Row mask length {n_m} does not match kept length {N_kept} or full length {N_full}"
    )


def _resolve_sweep_masks(
    N: int,
    a_rows: torch.Tensor | None,
    b_rows: torch.Tensor | None,
    bidir_skip: tuple[int, int, int] | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int, bool]:
    user_has_masks = (a_rows is not None) or (b_rows is not None)
    if bidir_skip is None:
        return a_rows, b_rows, N, user_has_masks
    return (
        _apply_bidir_skip_mask(a_rows, bidir_skip),
        _apply_bidir_skip_mask(b_rows, bidir_skip),
        bidir_skip[0] * (bidir_skip[1] - bidir_skip[2]),
        user_has_masks,
    )


def _stage_or_doc_hess(
    G: torch.Tensor,
    est: torch.Tensor,
    w_doc: float,
    site_key: tuple[str, int],
    W: torch.Tensor,
    w_pos: torch.Tensor | None,
    tiled_g: dict[tuple[str, int], torch.Tensor] | None,
    tiled_j: dict[tuple[str, int], torch.Tensor] | None,
    idx_dev_map: Mapping[tuple[str, int], torch.Tensor | None],
    idx_cpu_map: Mapping[tuple[str, int], torch.Tensor | None],
    o_start: int,
    o_end: int,
    dev: torch.device,
    bidir_skip: tuple[int, int, int] | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Stage ``G`` into CPU buffers when tiled, otherwise compute ``doc_hessian`` directly."""
    g_kept = _keep_hess_rows(G, bidir_skip)
    if tiled_g is not None and tiled_j is not None:
        if site_key in tiled_g:
            ix = idx_dev_map.get(site_key)
            g_sel = g_kept if ix is None else g_kept.index_select(1, ix)
            nb = dev.type == "cuda"
            tiled_g[site_key][o_start:o_end].copy_(g_sel.detach(), non_blocking=nb)
            tiled_j[site_key][o_start:o_end].copy_(est.detach(), non_blocking=nb)
        return None
    idx = (idx_cpu_map if w_pos is not None else idx_dev_map).get(site_key)
    return doc_hessian(g_kept, est / w_doc, W, idx=idx, w_positions=w_pos)


def _sample_positions_maps(
    acc_hess: HessianAccumulator,
    N: int,
    sites: list[tuple[str, int]],
    dev: torch.device,
    *,
    doc_id: int,
) -> tuple[dict[tuple[str, int], torch.Tensor | None], dict[tuple[str, int], torch.Tensor | None]]:
    """Build both device and CPU position-index maps in a single H2D copy (zero GPU syncs)."""
    if not sites or acc_hess.max_positions is None or N <= acc_hess.max_positions:
        empty: dict[tuple[str, int], torch.Tensor | None] = dict.fromkeys(sites)
        return empty, dict(empty)
    cpu_rows = [acc_hess.sample_positions(N, layer, pt, doc_id=doc_id) for pt, layer in sites]
    cpu_map: dict[tuple[str, int], torch.Tensor | None] = {sk: cpu_rows[i] for i, sk in enumerate(sites)}
    if dev.type == "cpu":
        return cpu_map, cpu_map
    packed = torch.stack([r for r in cpu_rows if r is not None], dim=0).to(device=dev, dtype=torch.long)
    dev_map: dict[tuple[str, int], torch.Tensor | None] = {sk: packed[i] for i, sk in enumerate(sites)}
    return dev_map, cpu_map


def _resolve_target(model_or_spec: StackSpec | nn.Module) -> StackSpec | nn.Module:
    """Resolve a non-offloaded ``nn.Module`` to :class:`relp.StackSpec` once (filling Sprout embeds if needed)."""
    if not isinstance(model_or_spec, nn.Module) or _has_offload(model_or_spec):
        return model_or_spec
    spec = from_module(model_or_spec)
    emb_w = spec.embed_weight
    pos_w = spec.embed_pos_weight
    changed = False
    if emb_w is None:
        emb_mod = getattr(model_or_spec, "embed", None)
        if isinstance(emb_mod, nn.Embedding):
            emb_w = emb_mod.weight
            changed = True
    if pos_w is None:
        pos_mod = getattr(model_or_spec, "pos_embed", None)
        if isinstance(pos_mod, nn.Embedding):
            pos_w = pos_mod.weight
            changed = True
    return replace(spec, embed_weight=emb_w, embed_pos_weight=pos_w) if changed else spec


# ---------------------------------------------------------------------------
# Layer-major step kernels (preserve work dtype: FP64 when model is FP64, else FP32)
# ---------------------------------------------------------------------------

def _s_full_step(m: Layer, X: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    X_out, mid = jvp(m, X)
    w3 = rw[None, :, None]
    return X_out, (mid * w3).sum(dim=1), (X_out * w3).sum(dim=1)


def _s_full_step_with_mid(
    m: Layer, X: torch.Tensor, rw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    X_out, mid = jvp(m, X)
    w3 = rw[None, :, None]
    return mid, X_out, (mid * w3).sum(dim=1), (X_out * w3).sum(dim=1)


def _apply_gain(
    x: torch.Tensor,
    gain: float | torch.Tensor,
    *,
    work: torch.dtype | None = None,
) -> torch.Tensor:
    """Scale ``x`` by a scalar float or 0-D tensor gain without Dynamo graph breaks or GPU syncs."""
    if isinstance(gain, torch.Tensor):
        xw = x if (work is None or x.dtype == work) else x.to(work)
        return xw * gain.to(device=xw.device, dtype=xw.dtype)
    if gain != 1.0:
        xw = x if (work is None or x.dtype == work) else x.to(work)
        return xw * gain
    return x


def _s_mix_step(
    m: Layer,
    X: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = X.dtype
    work = promote_work_dtype(dt)
    xf = X.to(work)
    a = _apply_gain(mix_jvp(m, xf, fp8_w, seed), m.attn_gain)
    mid = xf + a
    return mid.to(dt), (mid * rw[None, :, None]).sum(dim=1)


def _s_dn_step(
    m: Layer,
    X: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _s_mix_step(m, X, rw, fp8_w, seed)


def _s_mix_par_step(
    m: Layer,
    X: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    dt = X.dtype
    work = promote_work_dtype(dt)
    a = _apply_gain(mix_jvp(m, X.to(work), fp8_w, seed), m.attn_gain)
    return a.to(dt)


def _s_dn_par_step(
    m: Layer,
    X: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    return _s_mix_par_step(m, X, fp8_w, seed)


def _s_mlp_step(
    c: MLPChunk,
    Xc: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = _apply_gain(mlp_chunk_jvp(c, Xc), mlp_gain)
    out = Xc.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_mlp_par_step(
    c: MLPChunk,
    Xc: torch.Tensor,
    Ac: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = _apply_gain(mlp_chunk_jvp(c, Xc), mlp_gain)
    out = Xc.to(work) + Ac.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_mlp_bmm_step(
    c: MLPChunk,
    M: torch.Tensor,
    Xc: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = _apply_gain(mlp_bmm_jvp(c, M, Xc), mlp_gain)
    out = Xc.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_mlp_bmm_par_step(
    c: MLPChunk,
    M: torch.Tensor,
    Xc: torch.Tensor,
    Ac: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = _apply_gain(mlp_bmm_jvp(c, M, Xc), mlp_gain)
    out = Xc.to(work) + Ac.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _r_mlp_step(
    c: MLPChunk,
    Gc: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gc.dtype
    work = promote_work_dtype(dt)
    gf = Gc.to(work) * c.s if c.s is not None else Gc
    g_in = _apply_gain(gf, mlp_gain, work=work)
    G = gf.to(work) + mlp_chunk_vjp(c, g_in)
    return G.to(dt), (G * rw[None, :, None]).sum(dim=1)


def _r_mlp_par_step(c: MLPChunk, Gc: torch.Tensor, mlp_gain: float | torch.Tensor) -> torch.Tensor:
    dt = Gc.dtype
    g_in = _apply_gain(Gc, mlp_gain, work=promote_work_dtype(dt))
    return mlp_chunk_vjp(c, g_in).to(dt)


def _r_mlp_bmm_step(
    c: MLPChunk,
    M: torch.Tensor,
    Gc: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gc.dtype
    work = promote_work_dtype(dt)
    gf = Gc.to(work) * c.s if c.s is not None else Gc
    g_in = _apply_gain(gf, mlp_gain, work=work)
    G = gf.to(work) + mlp_bmm_vjp(c, M, g_in)
    return G.to(dt), (G * rw[None, :, None]).sum(dim=1)


def _r_mlp_bmm_par_step(
    c: MLPChunk,
    M: torch.Tensor,
    Gc: torch.Tensor,
    mlp_gain: float | torch.Tensor,
) -> torch.Tensor:
    dt = Gc.dtype
    g_in = _apply_gain(Gc, mlp_gain, work=promote_work_dtype(dt))
    return mlp_bmm_vjp(c, M, g_in).to(dt)


def _r_mix_step(
    m: Layer,
    G: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = G.dtype
    work = promote_work_dtype(dt)
    gf = G.to(work)
    g_in = _apply_gain(gf, m.attn_gain)
    G2 = gf + mix_vjp(m, g_in, fp8_w, seed)
    return G2.to(dt), (G2 * rw[None, :, None]).sum(dim=1)


def _r_dn_step(
    m: Layer,
    G: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _r_mix_step(m, G, rw, fp8_w, seed)


def _r_mix_par_step(
    m: Layer,
    G: torch.Tensor,
    Gm: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = G.dtype
    work = promote_work_dtype(dt)
    gf = G.to(work)
    g_in = _apply_gain(gf, m.attn_gain)
    G2 = gf + Gm.to(work) + mix_vjp(m, g_in, fp8_w, seed)
    return G2.to(dt), (G2 * rw[None, :, None]).sum(dim=1)


def _r_dn_par_step(
    m: Layer,
    G: torch.Tensor,
    Gm: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _r_mix_par_step(m, G, Gm, rw, fp8_w, seed)


def _s_moe_step(m: Layer, Xb: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xb.dtype
    work = promote_work_dtype(dt)
    xf = Xb.to(work)
    z = _apply_gain(moe_jvp_layer(m, xf), m.mlp_gain)
    out = xf + z
    if m.s is not None:
        out = out * m.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_moe_par_step(m: Layer, Xb: torch.Tensor, Ab: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xb.dtype
    work = promote_work_dtype(dt)
    xf = Xb.to(work)
    z = _apply_gain(moe_jvp_layer(m, xf), m.mlp_gain)
    out = xf + Ab.to(work) + z
    if m.s is not None:
        out = out * m.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _r_moe_step(m: Layer, Gb: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gb.dtype
    work = promote_work_dtype(dt)
    gf = Gb.to(work) * m.s if m.s is not None else Gb.to(work)
    g_in = _apply_gain(gf, m.mlp_gain)
    G = gf + moe_vjp_layer(m, g_in)
    return G.to(dt), (G * rw[None, :, None]).sum(dim=1)


def _r_moe_par_step(m: Layer, Gb: torch.Tensor) -> torch.Tensor:
    dt = Gb.dtype
    work = promote_work_dtype(dt)
    g_in = _apply_gain(Gb.to(work), m.mlp_gain)
    return moe_vjp_layer(m, g_in).to(dt)


# ---------------------------------------------------------------------------
# Compiled BAR router & sublayer step kernels (fixed-arity + bmm vectorized)
# ---------------------------------------------------------------------------

def _bar_router_jvp_accum(
    out: torch.Tensor,
    t_s: torch.Tensor,
    w_s: torch.Tensor,
    u_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = out.dtype
    ts = t_s.to(work)
    return out + w_s[None, :, None] * ts, (ts * u_s[None]).sum(dim=-1)


def _bar_router_jvp_finish(
    out: torch.Tensor,
    dls: torch.Tensor,
    w: torch.Tensor,
    vals: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    wdl = (w[None] * dls).sum(dim=-1, keepdim=True)
    coeff = w[None] * (dls - wdl)
    res = out + torch.bmm(coeff.transpose(0, 1), vals).transpose(0, 1)
    return res.to(out_dtype)


def _bar_router_jvp_sum_finish(
    out: torch.Tensor,
    dls: torch.Tensor,
    w: torch.Tensor,
    vals: torch.Tensor,
    rw: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    wdl = (w[None] * dls).sum(dim=-1, keepdim=True)
    coeff = w[None] * (dls - wdl)
    res = out + torch.bmm(coeff.transpose(0, 1), vals).transpose(0, 1)
    return res.to(out_dtype), (res * rw[None, :, None]).sum(dim=1)


def _bar_router_jvp_step(
    rmap: RouterMap,
    *srcs: torch.Tensor,
) -> torch.Tensor:
    return router_jvp(rmap, list(srcs)).to(srcs[0].dtype)


def _bar_router_jvp_sum_step(
    rmap: RouterMap,
    rw: torch.Tensor,
    *srcs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = router_jvp(rmap, list(srcs))
    return out.to(srcs[0].dtype), (out * rw[None, :, None]).sum(dim=1)


def _bar_reduce_rows(x: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
    work = promote_work_dtype(x.dtype)
    return (x.to(work) * rw[None, :, None]).sum(dim=1)


def _bar_router_vjp_coeffs_pre(
    w: torch.Tensor,
    vals_t: torch.Tensor,
    g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized router VJP coefficients from pre-cast ``w`` and ``vals.mT``."""
    gf = g.to(w.dtype)
    gws = torch.bmm(gf.transpose(0, 1), vals_t).transpose(0, 1)
    wgw = (gws * w[None]).sum(dim=-1, keepdim=True)
    return gf, w[None] * (gws - wgw)


def _bar_router_vjp_coeffs(
    rmap: RouterMap,
    g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fixed-arity vectorized router VJP coefficients via a single ``torch.bmm``."""
    work = promote_work_dtype(g.dtype)
    w = rmap.w.to(work)
    vals = rmap.vals.to(work)
    u = rmap.u.to(work)
    gf, coeff = _bar_router_vjp_coeffs_pre(w, vals.mT, g)
    return gf, w, coeff, u


def _bar_router_vjp_accum(
    d_s: torch.Tensor,
    gf: torch.Tensor,
    w_s: torch.Tensor,
    coeff_s: torch.Tensor,
    u_s: torch.Tensor,
) -> torch.Tensor:
    acc = d_s.to(gf.dtype)
    acc.addcmul_(w_s[None, :, None], gf)
    acc.addcmul_(coeff_s.unsqueeze(-1), u_s[None])
    return acc if acc.dtype == d_s.dtype else acc.to(d_s.dtype)


def _bar_router_vjp_step(rmap: RouterMap, g: torch.Tensor, *dsts: torch.Tensor) -> None:
    """In-place reverse derivative through a BAR router into slots ``1 .. n_total - 1`` (slot 0 is ``e_tok``)."""
    if not dsts:
        return
    gf, w, coeff, u = _bar_router_vjp_coeffs(rmap, g)
    for s in range(1, len(dsts) + 1):
        d_s = dsts[s - 1]
        d_s.copy_(_bar_router_vjp_accum(d_s, gf, w[:, s], coeff[:, :, s], u[:, s]))


def _bar_passthru_vjp(g: torch.Tensor, dsts: list[torch.Tensor], sl: slice) -> None:
    """Reverse derivative for ``router is None`` (primal returned ``srcs[-1]``)."""
    if not dsts:
        return
    work = promote_work_dtype(g.dtype)
    d_last = dsts[-1][sl]
    d_last.copy_((d_last.to(work) + g.to(work)).to(d_last.dtype))


def _s_bar_mix_open(
    m: Layer,
    x: torch.Tensor,
    gain: float | torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    work = promote_work_dtype(x.dtype)
    a = _apply_gain(mix_jvp(m, x.to(work), fp8_w, seed), gain)
    return a.to(x.dtype)


def _s_bar_mix_add(
    m: Layer,
    x: torch.Tensor,
    partial: torch.Tensor,
    gain: float | torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    work = promote_work_dtype(x.dtype)
    a = _apply_gain(mix_jvp(m, x.to(work), fp8_w, seed), gain)
    return (partial.to(work) + a).to(x.dtype)


def _s_bar_dn_open(
    m: Layer,
    x: torch.Tensor,
    gain: float | torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    return _s_bar_mix_open(m, x, gain, fp8_w, seed)


def _s_bar_dn_add(
    m: Layer,
    x: torch.Tensor,
    partial: torch.Tensor,
    gain: float | torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    return _s_bar_mix_add(m, x, partial, gain, fp8_w, seed)


def _s_bar_mlp_add(
    c: MLPChunk,
    Xc: torch.Tensor,
    partial_c: torch.Tensor,
    gain: float | torch.Tensor,
) -> torch.Tensor:
    work = promote_work_dtype(Xc.dtype)
    dz = _apply_gain(mlp_chunk_jvp(c, Xc), gain)
    return (partial_c.to(work) + dz).to(Xc.dtype)


def _s_bar_mlp_bmm_add(
    c: MLPChunk,
    M: torch.Tensor,
    Xc: torch.Tensor,
    partial_c: torch.Tensor,
    gain: float | torch.Tensor,
) -> torch.Tensor:
    work = promote_work_dtype(Xc.dtype)
    dz = _apply_gain(mlp_bmm_jvp(c, M, Xc), gain)
    return (partial_c.to(work) + dz).to(Xc.dtype)


def _s_bar_moe_add(
    m: Layer,
    Xb: torch.Tensor,
    partial_b: torch.Tensor,
    gain: float | torch.Tensor,
) -> torch.Tensor:
    work = promote_work_dtype(Xb.dtype)
    dz = _apply_gain(moe_jvp_layer(m, Xb.to(work)), gain)
    return (partial_b.to(work) + dz).to(Xb.dtype)


def _r_bar_mlp_step(
    c: MLPChunk,
    Gc: torch.Tensor,
    gain: float | torch.Tensor,
    rw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gc.dtype
    g_in = _apply_gain(Gc, gain, work=promote_work_dtype(dt))
    gm = mlp_chunk_vjp(c, g_in)
    return gm.to(dt), (gm * rw[None, :, None]).sum(dim=1)


def _r_bar_mlp_bmm_step(
    c: MLPChunk,
    M: torch.Tensor,
    Gc: torch.Tensor,
    gain: float | torch.Tensor,
    rw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gc.dtype
    g_in = _apply_gain(Gc, gain, work=promote_work_dtype(dt))
    gm = mlp_bmm_vjp(c, M, g_in)
    return gm.to(dt), (gm * rw[None, :, None]).sum(dim=1)


def _r_bar_moe_step(
    m: Layer,
    Gb: torch.Tensor,
    gain: float | torch.Tensor,
    rw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = promote_work_dtype(Gb.dtype)
    g_in = _apply_gain(Gb.to(work), gain)
    gm = moe_vjp_layer(m, g_in)
    return gm.to(Gb.dtype), (gm * rw[None, :, None]).sum(dim=1)


def _r_bar_mix_step(
    m: Layer,
    G: torch.Tensor,
    gain: float | torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = promote_work_dtype(G.dtype)
    g_in = _apply_gain(G.to(work), gain)
    ga = mix_vjp(m, g_in, fp8_w, seed)
    return ga.to(G.dtype), (ga * rw[None, :, None]).sum(dim=1)


def _r_bar_dn_step(
    m: Layer,
    G: torch.Tensor,
    gain: float | torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _r_bar_mix_step(m, G, gain, rw, fp8_w, seed)


def _s_lens_bar(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    source_rows: torch.Tensor | None,
    target_rows: torch.Tensor | None,
    source: int,
    consume: bool,
    m_cache: _MCache | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
    dirty: list[bool] | None = None,
    max_outer_dirs: int | None = None,
    outer_used: list[int | None] | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
    bidir_skip: tuple[int, int, int] | None = None,
) -> None:
    """BAR S-lens sweep carrying the cell bank through ``attn_router``, mixer, ``mlp_router``, MLP, and ``readout_router``."""
    if source != 0:
        raise ValueError("BAR S-lens requires source=0")
    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    L = len(maps)
    if not (0 <= source < L):
        raise ValueError(f"source layer {source} out of range [0, {L})")
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    user_has_masks = (source_rows is not None) or (target_rows is not None)
    eff_source_rows = _apply_bidir_skip_mask(source_rows, bidir_skip) if bidir_skip is not None else source_rows
    eff_target_rows = _apply_bidir_skip_mask(target_rows, bidir_skip) if bidir_skip is not None else target_rows
    N_hess = bidir_skip[0] * (bidir_skip[1] - bidir_skip[2]) if bidir_skip is not None else N
    rw, w_doc = _row_weights(N, eff_target_rows, acc.doc_weighting, dev, work)
    src = None if eff_source_rows is None else _safe_to(eff_source_rows.detach(), dev, work)[None, :, None]
    if acc_hess is not None and acc_hess.doc_weighting != acc.doc_weighting:
        raise ValueError(
            f"acc_hess.doc_weighting ({acc_hess.doc_weighting!r}) != acc.doc_weighting ({acc.doc_weighting!r})"
        )
    hess_active = (
        acc_hess is not None
        and kernels is not None
        and basis is None
        and not user_has_masks
        and w_doc > 0.0
        and N_hess >= 2
    )
    if hess_active and isinstance(kernels, KernelBank):
        kernels.prepare()
    hess_targets: set[str] = set(acc_hess.targets) if (hess_active and acc_hess is not None) else set()
    doc_seq = sum(acc_hess.n_docs) if acc_hess is not None else 0

    n_closed = sum(1 for m in maps if m is not None and m.closes)
    last_closes = bool(maps[-1] is not None and maps[-1].closes)
    n_bufs = max(3, 2 + n_closed + (0 if last_closes else 1))
    k_outer = _outer_tile_evicting_cache(
        m_cache, k, N, d, n_bufs, tdt, dev, dim_batch, max_outer_dirs=max_outer_dirs
    )
    if outer_used is not None:
        outer_used[0] = k_outer

    if hess_active and k_outer < d:
        log.warning("rslens: skipping BAR S-Hessian on tiled doc (k_outer=%d < d=%d)", k_outer, d)
        hess_active = False

    local_m_cache: _MCache | None = m_cache if m_cache is not None else ({} if k_outer < k else None)
    seed = _fp8_seed(model_or_spec, dev) if fp8 else None
    r_jvp_acc = _maybe_compile(_bar_router_jvp_accum, dev, compile_steps)
    r_jvp_fin = _maybe_compile(_bar_router_jvp_finish, dev, compile_steps)
    r_jvp_sum_fin = _maybe_compile(_bar_router_jvp_sum_finish, dev, compile_steps)
    r_red = _maybe_compile(_bar_reduce_rows, dev, compile_steps)
    mix_at_open = _maybe_compile(_s_bar_mix_open, dev, compile_steps)
    mix_at_add = _maybe_compile(_s_bar_mix_add, dev, compile_steps)
    mix_dn_open = _maybe_compile(_s_bar_dn_open, dev, compile_steps)
    mix_dn_add = _maybe_compile(_s_bar_dn_add, dev, compile_steps)
    mlp_add = _maybe_compile(_s_bar_mlp_add, dev, compile_steps)
    mlp_bmm_add = _maybe_compile(_s_bar_mlp_bmm_add, dev, compile_steps)
    moe_add = _maybe_compile(_s_bar_moe_add, dev, compile_steps)
    dequant = _maybe_compile(_dequant_fp8, dev, compile_steps) if fp8 else None

    def _prep_jvp_router(rmap: RouterMap) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return rmap.w.to(work), rmap.u.to(work), rmap.vals.to(work)

    def _run_bar_jvp(
        pre: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        src_list: list[torch.Tensor],
        sl: slice,
        rw_t: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if len(src_list) == 1:
            t0 = src_list[0][sl]
            if rw_t is None:
                return t0
            return t0, r_red(t0, rw_t)
        w_r, u_r, v_r = pre
        t0_raw = src_list[0][sl]
        t0_w = t0_raw.to(work)
        out_t = w_r[:, 0][None, :, None] * t0_w
        dls = [(t0_w * u_r[:, 0][None]).sum(dim=-1)]
        for s_i in range(1, len(src_list)):
            out_t, dl_i = r_jvp_acc(out_t, src_list[s_i][sl], w_r[:, s_i], u_r[:, s_i])
            dls.append(dl_i)
        dls_t = torch.stack(dls, dim=-1)
        if rw_t is None:
            return r_jvp_fin(out_t, dls_t, w_r, v_r, t0_raw.dtype)
        return r_jvp_sum_fin(out_t, dls_t, w_r, v_r, rw_t, t0_raw.dtype)
    doc_out = _DocOut(acc, kinds, half, dev, dirty=dirty)
    doc_hess = _DocHess(acc_hess, half, dev, dirty=dirty) if (hess_active and acc_hess is not None) else None
    bar_idx_map, bar_idx_cpu = (
        _sample_positions_maps(
            acc_hess,
            N_hess,
            [(pt, l) for l in range(L) for pt in ("mid", "out")],
            dev,
            doc_id=doc_seq,
        )
        if (doc_hess is not None and acc_hess is not None)
        else ({}, {})
    )

    try:
        for o_start in range(0, k, k_outer):
            o_b = min(k_outer, k - o_start)
            o_end = o_start + o_b
            consume_pass = consume and (o_end >= k)
            blocks = _blocks(o_b, dim_batch, N)

            X0 = (
                _seed(o_b, N, d, o_start, dev, tdt)
                if basis is None
                else _safe_to(basis[o_start:o_end].detach(), dev, tdt)[:, None].expand(o_b, N, d).contiguous()
            )
            if src is not None:
                X0.mul_(src.to(tdt))

            bank: list[torch.Tensor] = [X0]
            partial: torch.Tensor | None = None
            buf: torch.Tensor | None = None

            def _ensure_buf() -> torch.Tensor:
                nonlocal buf
                if buf is None:
                    buf = torch.empty(o_b, N, d, device=dev, dtype=tdt)
                return buf

            for layer in range(L):
                m = maps[layer]
                assert m is not None
                _res_resident(model_or_spec, layer)
                if layer + 1 < L:
                    _res_prefetch(model_or_spec, layer + 1)
                if layer == 0:
                    x_attn = bank[0]
                else:
                    attn_srcs = bank if (m.opens or partial is None) else [*bank, partial]
                    want_out = ("out" in kinds) or (doc_hess is not None and "out" in hess_targets)
                    est = torch.empty(o_b, d, device=dev, dtype=work) if want_out else None
                    if m.r_attn is None:
                        x_attn = attn_srcs[-1]
                        if est is not None:
                            for start, b in blocks:
                                if cancel_check is not None:
                                    cancel_check()
                                sl = slice(start, start + b)
                                est[sl] = r_red(x_attn[sl], rw)
                    else:
                        b_t = _ensure_buf()
                        pre_a = _prep_jvp_router(m.r_attn)
                        for start, b in blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            if est is not None:
                                res_jvp = _run_bar_jvp(pre_a, attn_srcs, sl, rw)
                                assert isinstance(res_jvp, tuple)
                                b_t[sl], est[sl] = res_jvp
                            else:
                                res_jvp = _run_bar_jvp(pre_a, attn_srcs, sl)
                                assert isinstance(res_jvp, torch.Tensor)
                                b_t[sl] = res_jvp
                        x_attn = b_t
                    if est is not None:
                        if "out" in kinds:
                            doc_out.add_cols("out", layer - 1, o_start, o_end, est.mT)
                        if doc_hess is not None and "out" in hess_targets:
                            assert kernels is not None
                            W_out, w_pos = _kernel_and_pos(kernels, ("in", layer))
                            if W_out is not None:
                                Si_r, So_r = doc_hessian(
                                    _keep_hess_rows(x_attn, bidir_skip),
                                    est / w_doc,
                                    W_out,
                                    idx=(bar_idx_cpu if w_pos is not None else bar_idx_map).get(("out", layer - 1)),
                                    w_positions=w_pos,
                                )
                                doc_hess.add_many([("out", layer - 1)], So_r, Si_r, w_doc)
                                del Si_r, So_r

                if m.mix is not None:
                    mix8 = quantize_mix_fp8(m, seed, vjp=False) if (fp8 and seed is not None) else None
                    is_dn = isinstance(m.mix, DeltaNet)
                    if m.opens or partial is None:
                        partial = torch.empty(o_b, N, d, device=dev, dtype=tdt)
                        mix_fn = mix_dn_open if is_dn else mix_at_open
                        for start, b in blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            partial[sl] = (
                                mix_fn(m, x_attn[sl], m.attn_gain, mix8, seed)
                                if fp8
                                else mix_fn(m, x_attn[sl], m.attn_gain)
                            )
                    else:
                        mix_fn = mix_dn_add if is_dn else mix_at_add
                        for start, b in blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            partial[sl] = (
                                mix_fn(m, x_attn[sl], partial[sl], m.attn_gain, mix8, seed)
                                if fp8
                                else mix_fn(m, x_attn[sl], partial[sl], m.attn_gain)
                            )
                elif m.opens or partial is None:
                    partial = torch.zeros(o_b, N, d, device=dev, dtype=tdt)

                mlp_srcs = [*bank, partial]
                want_mid = ("mid" in kinds) or (doc_hess is not None and "mid" in hess_targets)
                est_mid = torch.empty(o_b, d, device=dev, dtype=work) if want_mid else None
                if m.r_mlp is None:
                    x_mlp = mlp_srcs[-1]
                    if est_mid is not None:
                        for start, b in blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            est_mid[sl] = r_red(x_mlp[sl], rw)
                else:
                    b_t = _ensure_buf()
                    pre_m = _prep_jvp_router(m.r_mlp)
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        if est_mid is not None:
                            res_jvp = _run_bar_jvp(pre_m, mlp_srcs, sl, rw)
                            assert isinstance(res_jvp, tuple)
                            b_t[sl], est_mid[sl] = res_jvp
                        else:
                            res_jvp = _run_bar_jvp(pre_m, mlp_srcs, sl)
                            assert isinstance(res_jvp, torch.Tensor)
                            b_t[sl] = res_jvp
                    x_mlp = b_t

                defer_mid = layer == 0
                mid_hess_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                if est_mid is not None:
                    if not defer_mid and "mid" in kinds:
                        doc_out.add_cols("mid", layer, o_start, o_end, est_mid.mT)
                    if doc_hess is not None and "mid" in hess_targets:
                        assert kernels is not None
                        W_mid, w_pos = _kernel_and_pos(kernels, ("mid", layer))
                        if W_mid is not None:
                            Si_r, So_r = doc_hessian(
                                _keep_hess_rows(x_mlp, bidir_skip),
                                est_mid / w_doc,
                                W_mid,
                                idx=(bar_idx_cpu if w_pos is not None else bar_idx_map).get(("mid", layer)),
                                w_positions=w_pos,
                            )
                            if defer_mid:
                                mid_hess_pair = (So_r, Si_r)
                            else:
                                doc_hess.add_many([("mid", layer)], So_r, Si_r, w_doc)
                                del Si_r, So_r

                if isinstance(m.mlp, DenseMLP):
                    cached_m = (
                        None
                        if local_m_cache is None
                        else (local_m_cache.pop(layer, None) if consume_pass else local_m_cache.get(layer, None))
                    )
                    elem_m = 1 if fp8 else m.mlp.wd.element_size()
                    cache_tile = (
                        (local_m_cache is not None)
                        and (cached_m is None)
                        and (o_start == 0)
                        and (k_outer < k)
                        and _can_cache_m(dev, N * d * d * elem_m, cached_bytes=_m_cache_bytes(local_m_cache))
                    )
                    s_m_chunks: list[tuple[torch.Tensor, torch.Tensor | None]] | None = [] if cache_tile else None
                    chunk = _mlp_chunk(d, fp8, dev)
                    if fp8 and cached_m is None and seed is not None:
                        wd8: tuple[torch.Tensor, torch.Tensor] | None = cuda_kernels.sr_fp8(
                            m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd)
                        )
                        w_max: tuple[torch.Tensor, torch.Tensor | None] | None = (
                            _fp8_rmax(m.mlp.wg),
                            None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu),
                        )
                    else:
                        wd8 = None
                        w_max = None
                    for ci, r0 in enumerate(range(0, N, chunk)):
                        if cancel_check is not None:
                            cancel_check()
                        r1 = min(r0 + chunk, N)
                        sub = slice_mlp(m, r0, r1)
                        if cached_m is not None:
                            M_raw, sM = cached_m[ci]
                            if sM is not None:
                                assert dequant is not None
                                M = dequant(M_raw, sM, m.mlp.wd.dtype)
                            else:
                                M = M_raw
                            partial[:, r0:r1, :] = mlp_bmm_add(
                                sub, M, x_mlp[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain
                            )
                        elif fp8 and seed is not None:
                            assert wd8 is not None
                            M = contract_chunk_fp8(sub, seed, wd8, w_max)
                            if s_m_chunks is not None:
                                s_m_chunks.append(cuda_kernels.sr_fp8(M, seed))
                            partial[:, r0:r1, :] = mlp_bmm_add(
                                sub, M, x_mlp[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain
                            )
                        elif s_m_chunks is not None:
                            M = _contract_mlp_chunk(sub)
                            s_m_chunks.append((M, None))
                            partial[:, r0:r1, :] = mlp_bmm_add(
                                sub, M, x_mlp[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain
                            )
                        else:
                            partial[:, r0:r1, :] = mlp_add(
                                sub, x_mlp[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain
                            )
                    if s_m_chunks is not None and local_m_cache is not None:
                        local_m_cache[layer] = s_m_chunks
                elif isinstance(m.mlp, MoE):
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        partial[sl] = moe_add(m, x_mlp[sl], partial[sl], m.mlp_gain)

                if defer_mid:
                    if est_mid is not None and "mid" in kinds:
                        doc_out.add_cols("mid", layer, o_start, o_end, est_mid.mT)
                    if mid_hess_pair is not None and doc_hess is not None:
                        doc_hess.add_many([("mid", layer)], mid_hess_pair[0], mid_hess_pair[1], w_doc)
                        del mid_hess_pair

                if m.closes:
                    bank.append(partial)
                    partial = None
                if consume_pass and layer < L - 1:
                    maps[layer] = None

            want_final_out = ("out" in kinds) or (doc_hess is not None and "out" in hess_targets)
            if want_final_out:
                last_m = maps[-1]
                assert last_m is not None
                final_srcs = bank if partial is None else [*bank, partial]
                est_f = torch.empty(o_b, d, device=dev, dtype=work)
                if last_m.r_readout is None:
                    final_buf = final_srcs[-1]
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        est_f[sl] = r_red(final_buf[sl], rw)
                else:
                    want_final_h = doc_hess is not None and "out" in hess_targets
                    b_t: torch.Tensor | None = _ensure_buf() if want_final_h else None
                    pre_ro = _prep_jvp_router(last_m.r_readout)
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        res_f = _run_bar_jvp(pre_ro, final_srcs, sl, rw)
                        assert isinstance(res_f, tuple)
                        if b_t is not None:
                            b_t[sl], est_f[sl] = res_f
                        else:
                            _, est_f[sl] = res_f
                    final_buf = b_t
                # Release bank/partial before final doc_hessian (frees up to n_closed * [o_b, N, d])
                del final_srcs, bank, partial, X0
                if "out" in kinds:
                    doc_out.add_cols("out", L - 1, o_start, o_end, est_f.mT)
                if doc_hess is not None and "out" in hess_targets and final_buf is not None:
                    assert kernels is not None
                    W_f, w_pos = _kernel_and_pos(kernels, ("in", L))
                    if W_f is not None:
                        Si_r, So_r = doc_hessian(
                            _keep_hess_rows(final_buf, bidir_skip),
                            est_f / w_doc,
                            W_f,
                            idx=(bar_idx_cpu if w_pos is not None else bar_idx_map).get(("out", L - 1)),
                            w_positions=w_pos,
                        )
                        doc_hess.add_many([("out", L - 1)], So_r, Si_r, w_doc)
                        del Si_r, So_r
                del final_buf, buf
            else:
                del bank, partial, buf, X0

            if consume_pass:
                maps[-1] = None
    except BaseException:
        doc_out.flush(accumulate=False)
        if doc_hess is not None:
            doc_hess.flush(accumulate=False)
        raise

    if doc_out.staged:
        _check_doc_mps_zeros(
            doc_out.bufs,
            dev,
            dim_batch=dim_batch,
            expect_nonzero=(w_doc > 0.0 and source_rows is None),
            sweep_dim=(-2 if basis is None else None),
        )
    if dirty is not None:
        dirty[0] = True
    doc_out.commit(w_doc)
    if doc_hess is not None:
        doc_hess.commit(w_doc)


def _r_lens_bar(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    seed_rows: torch.Tensor | None,
    read_rows: torch.Tensor | None,
    consume: bool,
    m_cache: _MCache | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
    dirty: list[bool] | None = None,
    max_outer_dirs: int | None = None,
    outer_used: list[int | None] | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
    bidir_skip: tuple[int, int, int] | None = None,
) -> None:
    """BAR R-lens sweep recording ``out``, ``mid``, ``attn``, and ``in`` (and canonical streaming Hessian)."""
    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    L = len(maps)
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    user_has_masks: bool
    eff_seed_rows, eff_read_rows, N_hess, user_has_masks = _resolve_sweep_masks(N, seed_rows, read_rows, bidir_skip)
    rw, w_doc = _row_weights(N, eff_read_rows, acc.doc_weighting, dev, work)
    seeds = None if eff_seed_rows is None else _safe_to(eff_seed_rows.detach(), dev, work)[None, :, None]
    if acc_hess is not None and acc_hess.doc_weighting != acc.doc_weighting:
        raise ValueError(
            f"acc_hess.doc_weighting ({acc_hess.doc_weighting!r}) != acc.doc_weighting ({acc.doc_weighting!r})"
        )
    hess_active = (
        acc_hess is not None
        and kernels is not None
        and basis is None
        and not user_has_masks
        and w_doc > 0.0
        and N_hess >= 2
    )
    if hess_active and isinstance(kernels, KernelBank):
        kernels.prepare()
    hess_targets: set[str] = set(acc_hess.targets) if (hess_active and acc_hess is not None) else set()
    doc_seq = sum(acc_hess.n_docs) if acc_hess is not None else 0

    eff_opens: list[bool] = []
    has_partial = False
    for m in maps:
        assert m is not None
        eo = m.opens or (not has_partial)
        eff_opens.append(eo)
        has_partial = not m.closes

    last_m = maps[-1]
    assert last_m is not None
    r_ro = last_m.r_readout
    if r_ro is not None:
        n_final = int(r_ro.w.shape[1])
    else:
        n_closed = sum(1 for m in maps if m is not None and m.closes)
        n_final = (1 + n_closed) if last_m.closes else (2 + n_closed)

    n_bufs = max(2, n_final)
    k_outer = _outer_tile(k, N, d, n_bufs, tdt, dev, dim_batch, max_outer_dirs=max_outer_dirs)
    if outer_used is not None:
        outer_used[0] = k_outer

    local_m_cache: _MCache | None = m_cache if m_cache is not None else ({} if k_outer < k else None)
    r_vjp_acc = _maybe_compile(_bar_router_vjp_accum, dev, compile_steps)
    r_red = _maybe_compile(_bar_reduce_rows, dev, compile_steps)
    seed = _fp8_seed(model_or_spec, dev) if fp8 else None
    mlp_step = _maybe_compile(_r_bar_mlp_step, dev, compile_steps)
    mlp_bmm_step = _maybe_compile(_r_bar_mlp_bmm_step, dev, compile_steps)
    moe_step = _maybe_compile(_r_bar_moe_step, dev, compile_steps)
    mix_at = _maybe_compile(_r_bar_mix_step, dev, compile_steps)
    mix_dn = _maybe_compile(_r_bar_dn_step, dev, compile_steps)
    dequant = _maybe_compile(_dequant_fp8, dev, compile_steps) if fp8 else None

    r_vjp_coeffs_pre = _maybe_compile(_bar_router_vjp_coeffs_pre, dev, compile_steps)

    def _prep_vjp_router(rmap: RouterMap) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return rmap.w.to(work), rmap.vals.to(work).mT, rmap.u.to(work)

    def _run_bar_vjp(
        pre: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        g_blk: torch.Tensor,
        dst_list: list[torch.Tensor],
        sl: slice,
    ) -> None:
        if not dst_list:
            return
        w_r, vals_t, u_r = pre
        gf, coeff = r_vjp_coeffs_pre(w_r, vals_t, g_blk)
        for s_i in range(1, len(dst_list) + 1):
            d_s = dst_list[s_i - 1][sl]
            if compile_steps:
                d_s.copy_(r_vjp_acc(d_s, gf, w_r[:, s_i], coeff[:, :, s_i], u_r[:, s_i]))
            else:
                acc = d_s.to(work)
                acc.addcmul_(w_r[:, s_i][None, :, None], gf)
                acc.addcmul_(coeff[:, :, s_i].unsqueeze(-1), u_r[:, s_i][None])
                d_s.copy_(acc)
    doc_out = _DocOut(acc, kinds, half, dev, dirty=dirty)
    skip_zero_mid: set[int] = set()
    skip_zero_in: set[int] = set()

    if hess_active and k_outer < d:
        log.warning("rslens: skipping BAR Hessian on tiled doc (k_outer=%d < d=%d)", k_outer, d)
        hess_active = False
        hess_targets = set()
    doc_hess = _DocHess(acc_hess, half, dev, dirty=dirty) if (hess_active and acc_hess is not None) else None
    bar_idx_map, bar_idx_cpu = (
        _sample_positions_maps(
            acc_hess,
            N_hess,
            [(pt, l) for l in range(L - 1, -1, -1) for pt in ("out", "mid", "attn", "in") if pt in hess_targets],
            dev,
            doc_id=doc_seq,
        )
        if (doc_hess is not None and acc_hess is not None)
        else ({}, {})
    )

    try:
        for o_start in range(0, k, k_outer):
            o_b = min(k_outer, k - o_start)
            o_end = o_start + o_b
            consume_pass = consume and (o_end >= k)
            blocks = _blocks(o_b, dim_batch, N)

            G_top = (
                _seed(o_b, N, d, o_start, dev, tdt)
                if basis is None
                else _safe_to(basis[o_start:o_end].detach(), dev, tdt)[:, None].expand(o_b, N, d).contiguous()
            )
            if seeds is not None:
                G_top.mul_(seeds.to(tdt))

            d_final = [torch.zeros(o_b, N, d, device=dev, dtype=tdt) for _ in range(max(0, n_final - 1))]
            if r_ro is None:
                if d_final:
                    d_final[-1].copy_(G_top)
            else:
                pre_ro_v = _prep_vjp_router(r_ro)
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    _run_bar_vjp(pre_ro_v, G_top[sl], d_final, sl)
            del G_top

            if last_m.closes:
                d_bank: list[torch.Tensor] = d_final
                d_partial: torch.Tensor | None = None
            else:
                d_bank = d_final[:-1]
                d_partial = d_final[-1] if d_final else None

            buf = torch.empty(o_b, N, d, device=dev, dtype=tdt)

            for layer in range(L - 1, -1, -1):
                m = maps[layer]
                assert m is not None
                _res_resident(model_or_spec, layer)
                if layer > 0:
                    _res_prefetch(model_or_spec, layer - 1)
                if m.closes:
                    d_partial = d_bank.pop()
                if d_partial is None:
                    d_partial = torch.zeros(o_b, N, d, device=dev, dtype=tdt)
                defer_h = layer == L - 1

                est_o: torch.Tensor | None = None
                want_out_row = ("out" in kinds and layer < doc_out.target_layers("out")) or ("out" in hess_targets)
                if want_out_row:
                    est_o = torch.empty(o_b, d, device=dev, dtype=work)
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        est_o[sl] = r_red(d_partial[sl], rw)
                out_hess_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                if doc_hess is not None and "out" in hess_targets and est_o is not None:
                    assert kernels is not None
                    W_out, w_pos = _kernel_and_pos(kernels, ("in", layer + 1))
                    if W_out is not None:
                        pair = doc_hessian(
                            _keep_hess_rows(d_partial, bidir_skip),
                            est_o / w_doc,
                            W_out,
                            idx=(bar_idx_cpu if w_pos is not None else bar_idx_map).get(("out", layer)),
                            w_positions=w_pos,
                        )
                        if defer_h:
                            out_hess_pair = pair
                        else:
                            doc_hess.add_many([("out", layer)], pair[0], pair[1], w_doc)
                            del pair

                m_chunks: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None
                mid_acc = torch.zeros(o_b, d, device=dev, dtype=work) if ("mid" in kinds or "mid" in hess_targets) else None
                if isinstance(m.mlp, DenseMLP):
                    cached_m = None if local_m_cache is None else local_m_cache.get(layer)
                    m_eff_h = N if (acc_hess is None or acc_hess.max_positions is None) else min(N, acc_hess.max_positions)
                    elem_b = torch.empty((), dtype=tdt).element_size()
                    s_sweep_res = n_bufs * d * N * d * elem_b
                    hess_res = int((2 * d * m_eff_h * d * elem_b) / 0.60) if doc_hess is not None else 0
                    elem_m = 1 if fp8 else m.mlp.wd.element_size()
                    cache_this = (
                        (local_m_cache is not None)
                        and (cached_m is None)
                        and (o_start == 0)
                        and _can_cache_m(
                            dev,
                            N * d * d * elem_m,
                            reserve_bytes=max(s_sweep_res, hess_res),
                            cached_bytes=_m_cache_bytes(local_m_cache),
                        )
                    )
                    if cache_this:
                        m_chunks = []
                    chunk = _mlp_chunk(d, fp8, dev)
                    wd8 = (
                        cuda_kernels.sr_fp8(m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd))
                        if (fp8 and cached_m is None and seed is not None)
                        else None
                    )
                    w_max = (
                        (_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu))
                        if (fp8 and cached_m is None)
                        else None
                    )
                    for ci, r0 in enumerate(range(0, N, chunk)):
                        if cancel_check is not None:
                            cancel_check()
                        r1 = min(r0 + chunk, N)
                        sub = slice_mlp(m, r0, r1)
                        if cached_m is not None:
                            M_raw, sM = cached_m[ci]
                            if sM is not None:
                                assert dequant is not None
                                M = dequant(M_raw, sM, m.mlp.wd.dtype)
                            else:
                                M = M_raw
                            gm, est = mlp_bmm_step(sub, M, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
                        elif fp8 and seed is not None:
                            assert wd8 is not None
                            M = contract_chunk_fp8(sub, seed, wd8, w_max)
                            if m_chunks is not None:
                                m_chunks.append(cuda_kernels.sr_fp8(M, seed))
                            gm, est = mlp_bmm_step(sub, M, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
                        elif m_chunks is not None:
                            M = _contract_mlp_chunk(sub)
                            m_chunks.append((M, None))
                            gm, est = mlp_bmm_step(sub, M, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
                        else:
                            gm, est = mlp_step(sub, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
                        buf[:, r0:r1, :] = gm
                        if mid_acc is not None:
                            mid_acc.add_(est)
                elif isinstance(m.mlp, MoE):
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        gm, est = moe_step(m, d_partial[sl], m.mlp_gain, rw)
                        buf[sl] = gm
                        if mid_acc is not None:
                            mid_acc[sl] = est
                else:
                    skip_zero_mid.add(layer)

                mid_hess_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                if doc_hess is not None and "mid" in hess_targets and mid_acc is not None and m.mlp is not None:
                    assert kernels is not None
                    W_mid, w_pos = _kernel_and_pos(kernels, ("mid", layer))
                    if W_mid is not None:
                        pair = doc_hessian(
                            _keep_hess_rows(buf, bidir_skip),
                            mid_acc / w_doc,
                            W_mid,
                            idx=(bar_idx_cpu if w_pos is not None else bar_idx_map).get(("mid", layer)),
                            w_positions=w_pos,
                        )
                        if defer_h:
                            mid_hess_pair = pair
                        else:
                            doc_hess.add_many([("mid", layer)], pair[0], pair[1], w_doc)
                            del pair

                if m.mlp is not None:
                    mlp_dst = [*d_bank, d_partial]
                    pre_m_v = None if m.r_mlp is None else _prep_vjp_router(m.r_mlp)
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        if pre_m_v is None:
                            _bar_passthru_vjp(buf[sl], mlp_dst, sl)
                        else:
                            _run_bar_vjp(pre_m_v, buf[sl], mlp_dst, sl)

                est_a: torch.Tensor | None = None
                if "attn" in kinds or "attn" in hess_targets:
                    est_a = torch.empty(o_b, d, device=dev, dtype=work)
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        est_a[sl] = r_red(d_partial[sl], rw)
                attn_hess_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                if doc_hess is not None and "attn" in hess_targets and est_a is not None:
                    assert kernels is not None
                    W_mid, w_pos = _kernel_and_pos(kernels, ("mid", layer))
                    if W_mid is not None:
                        pair = doc_hessian(
                            _keep_hess_rows(d_partial, bidir_skip),
                            est_a / w_doc,
                            W_mid,
                            idx=(bar_idx_cpu if w_pos is not None else bar_idx_map).get(("attn", layer)),
                            w_positions=w_pos,
                        )
                        if defer_h:
                            attn_hess_pair = pair
                        else:
                            doc_hess.add_many([("attn", layer)], pair[0], pair[1], w_doc)
                            del pair

                need_mix = ("in" in kinds) or ("in" in hess_targets) or (layer > 0)
                in_acc: torch.Tensor | None = None
                in_hess_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                if need_mix and m.mix is not None:
                    mix8 = quantize_mix_fp8(m, seed, vjp=True) if (fp8 and seed is not None) else None
                    mix_fn = mix_dn if isinstance(m.mix, DeltaNet) else mix_at
                    in_acc = torch.empty(o_b, d, device=dev, dtype=work) if ("in" in kinds or "in" in hess_targets) else None
                    want_in_h = doc_hess is not None and "in" in hess_targets
                    attn_dst = d_bank if eff_opens[layer] else [*d_bank, d_partial]
                    pre_a_v = (
                        None
                        if (layer == 0 or not attn_dst or m.r_attn is None)
                        else _prep_vjp_router(m.r_attn)
                    )
                    for start, b in blocks:
                        if cancel_check is not None:
                            cancel_check()
                        sl = slice(start, start + b)
                        ga, est_in = (
                            mix_fn(m, d_partial[sl], m.attn_gain, rw, mix8, seed)
                            if fp8
                            else mix_fn(m, d_partial[sl], m.attn_gain, rw)
                        )
                        if want_in_h:
                            buf[sl] = ga
                        if in_acc is not None:
                            in_acc[sl] = est_in
                        if layer > 0 and attn_dst:
                            if pre_a_v is None:
                                _bar_passthru_vjp(ga, attn_dst, sl)
                            else:
                                _run_bar_vjp(pre_a_v, ga, attn_dst, sl)
                    if want_in_h and in_acc is not None:
                        assert kernels is not None
                        W_in, w_pos = _kernel_and_pos(kernels, ("in", layer))
                        if W_in is not None:
                            pair = doc_hessian(
                                _keep_hess_rows(buf, bidir_skip),
                                in_acc / w_doc,
                                W_in,
                                idx=(bar_idx_cpu if w_pos is not None else bar_idx_map).get(("in", layer)),
                                w_positions=w_pos,
                            )
                            if defer_h:
                                in_hess_pair = pair
                            else:
                                assert doc_hess is not None
                                doc_hess.add_many([("in", layer)], pair[0], pair[1], w_doc)
                                del pair
                elif m.mix is None and "in" in kinds:
                    skip_zero_in.add(layer)

                if est_o is not None and "out" in kinds and layer < doc_out.target_layers("out"):
                    doc_out.add_rows("out", layer, o_start, o_end, est_o)
                if mid_acc is not None and "mid" in kinds:
                    doc_out.add_rows("mid", layer, o_start, o_end, mid_acc)
                if est_a is not None and "attn" in kinds:
                    doc_out.add_rows("attn", layer, o_start, o_end, est_a)
                if in_acc is not None and "in" in kinds:
                    doc_out.add_rows("in", layer, o_start, o_end, in_acc)
                if doc_hess is not None and defer_h:
                    if out_hess_pair is not None:
                        doc_hess.add_many([("out", layer)], out_hess_pair[0], out_hess_pair[1], w_doc)
                        del out_hess_pair
                    if mid_hess_pair is not None:
                        doc_hess.add_many([("mid", layer)], mid_hess_pair[0], mid_hess_pair[1], w_doc)
                        del mid_hess_pair
                    if attn_hess_pair is not None:
                        doc_hess.add_many([("attn", layer)], attn_hess_pair[0], attn_hess_pair[1], w_doc)
                        del attn_hess_pair
                    if in_hess_pair is not None:
                        doc_hess.add_many([("in", layer)], in_hess_pair[0], in_hess_pair[1], w_doc)
                        del in_hess_pair

                if eff_opens[layer]:
                    d_partial = None
                if m_chunks is not None and local_m_cache is not None:
                    local_m_cache[layer] = m_chunks
                if consume_pass:
                    maps[layer] = None

            del d_bank, d_partial, buf
    except BaseException:
        doc_out.flush(accumulate=False)
        if doc_hess is not None:
            doc_hess.flush(accumulate=False)
        raise

    if doc_out.staged:
        skip_zero_map: dict[str, set[int]] = {}
        if skip_zero_mid:
            skip_zero_map["mid"] = skip_zero_mid
        if skip_zero_in:
            skip_zero_map["in"] = skip_zero_in
        _check_doc_mps_zeros(
            doc_out.bufs,
            dev,
            dim_batch=dim_batch,
            expect_nonzero=(w_doc > 0.0 and seed_rows is None),
            sweep_dim=(-1 if basis is None else None),
            skip_zero_layers=skip_zero_map or None,
        )
    if dirty is not None:
        dirty[0] = True
    doc_out.commit(w_doc)
    if doc_hess is not None:
        doc_hess.commit(w_doc)


# ---------------------------------------------------------------------------
# Document-level S-lens, R-lens, input_reads_doc, and fused joint_doc sweeps
# ---------------------------------------------------------------------------

def _s_lens_sweep(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    source_rows: torch.Tensor | None,
    target_rows: torch.Tensor | None,
    source: int,
    consume: bool,
    m_cache: _MCache | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
    dirty: list[bool] | None = None,
    max_outer_dirs: int | None = None,
    outer_used: list[int | None] | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
    bidir_skip: tuple[int, int, int] | None = None,
) -> None:
    try:
        with _sweep_tf32_ctx(maps):
            _s_lens_sweep_body(
                model_or_spec,
                maps,
                acc,
                half,
                dim_batch=dim_batch,
                basis=basis,
                source_rows=source_rows,
                target_rows=target_rows,
                source=source,
                consume=consume,
                m_cache=m_cache,
                fp8=fp8,
                compile_steps=compile_steps,
                cancel_check=cancel_check,
                dirty=dirty,
                max_outer_dirs=max_outer_dirs,
                outer_used=outer_used,
                acc_hess=acc_hess,
                kernels=kernels,
                bidir_skip=bidir_skip,
            )
    except BaseException:
        _discard_async_ring(acc)
        _discard_async_ring(acc_hess)
        raise


def _kernel_and_pos(
    kernels: Mapping[tuple[str, int], torch.Tensor | None],
    key: tuple[str, int],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    W = kernels.get(key)
    if W is None or not isinstance(kernels, KernelBank):
        return W, None
    return W, kernels.positions_cpu(key)


def _slice_staged_kernel(
    W_full: torch.Tensor,
    idx_dev: torch.Tensor | None,
    w_pos: torch.Tensor | None,
    N: int,
    M_eff: int,
) -> torch.Tensor:
    if idx_dev is not None and M_eff < N:
        idx_cpu = idx_dev if (idx_dev.device.type == "cpu" and idx_dev.dtype == torch.long) else idx_dev.detach().to("cpu", dtype=torch.long)
        scale = float(N * (N - 1)) / float(M_eff * (M_eff - 1))
        w_dt = torch.float64 if W_full.dtype == torch.float64 else torch.float32
        w_cpu = _safe_to(W_full.detach(), "cpu", w_dt)
        if w_pos is not None:
            w_pos_cpu = w_pos if (w_pos.device.type == "cpu" and w_pos.dtype == torch.long) else w_pos.detach().to("cpu", dtype=torch.long)
            n_w = int(w_pos_cpu.numel())
            if n_w == 0:
                raise ValueError("Subsampled kernel positions are empty")
            w_loc = torch.searchsorted(w_pos_cpu, idx_cpu)
            in_bounds = w_loc < n_w
            safe_loc = w_loc.clamp_max(n_w - 1)
            if not bool((in_bounds & (w_pos_cpu.index_select(0, safe_loc) == idx_cpu)).all()):
                raise ValueError("Subsampled kernel positions do not cover requested idx")
            return w_cpu.index_select(0, w_loc).index_select(1, w_loc) * scale
        return w_cpu.index_select(0, idx_cpu).index_select(1, idx_cpu) * scale
    if w_pos is not None and int(w_pos.numel()) < N:
        raise ValueError(f"Subsampled kernel (len={int(w_pos.numel())} < N={N}) requires explicit idx")
    return W_full


def _flush_staged_s_hess(
    staged_x: dict[tuple[str, int], torch.Tensor],
    staged_j: dict[tuple[str, int], torch.Tensor],
    source: int,
    L: int,
    layer_is_par: list[bool],
    hess_targets: set[str],
    kernels: Mapping[tuple[str, int], torch.Tensor | None],
    sweep_idx_map: Mapping[tuple[str, int], torch.Tensor | None],
    doc_hess: _DocHess,
    w_doc: float,
    run_staged: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor],
    ],
) -> None:
    """Drain CPU-staged S-lens Hessian buffers into ``doc_hess`` after a sweep."""
    for layer in range(source, L):
        if ("mid", layer) in staged_x:
            mid_k_key = ("in", layer) if layer_is_par[layer] else ("mid", layer)
            W_mid, w_pos = _kernel_and_pos(kernels, mid_k_key)
            assert W_mid is not None
            So_r, Si_r = run_staged(
                staged_x.pop(("mid", layer)),
                staged_j.pop(("mid", layer)),
                W_mid,
                sweep_idx_map.get(("mid", layer)),
                w_pos,
            )
            doc_hess.add_many([("mid", layer)], So_r, Si_r, w_doc)
        if ("out", layer) in staged_x:
            W_out, w_pos = _kernel_and_pos(kernels, ("in", layer + 1))
            assert W_out is not None
            So_r, Si_r = run_staged(
                staged_x.pop(("out", layer)),
                staged_j.pop(("out", layer)),
                W_out,
                sweep_idx_map.get(("out", layer)),
                w_pos,
            )
            out_h_tgts: list[tuple[str, int]] = []
            if "out" in hess_targets:
                out_h_tgts.append(("out", layer))
            if (layer + 1 < L) and layer_is_par[layer + 1] and ("mid" in hess_targets):
                out_h_tgts.append(("mid", layer + 1))
            if out_h_tgts:
                doc_hess.add_many(out_h_tgts, So_r, Si_r, w_doc)


def _run_s_dense_mlp_chunks(
    m: Layer,
    X: torch.Tensor,
    par: torch.Tensor | None,
    rw: torch.Tensor,
    out_acc: torch.Tensor | None,
    *,
    N: int,
    chunk: int,
    fp8: bool,
    seed: torch.Tensor | None,
    wd8: tuple[torch.Tensor, torch.Tensor] | None,
    w_max: tuple[torch.Tensor, torch.Tensor | None] | None,
    cached_m: list[tuple[torch.Tensor, torch.Tensor | None]] | None,
    s_m_chunks: list[tuple[torch.Tensor, torch.Tensor | None]] | None,
    mlp_step_fn: Callable[..., Any],
    mlp_bmm_step_fn: Callable[..., Any],
    mlp_par_fn: Callable[..., Any],
    mlp_bmm_par_fn: Callable[..., Any],
    dequant: Callable[..., Any] | None,
    cancel_check: Callable[[], None] | None,
) -> None:
    assert isinstance(m.mlp, DenseMLP)
    use_par = par is not None
    for ci, r0 in enumerate(range(0, N, chunk)):
        if cancel_check is not None:
            cancel_check()
        r1 = min(r0 + chunk, N)
        sub = slice_mlp(m, r0, r1)
        M: torch.Tensor | None = None
        if cached_m is not None:
            M_raw, sM = cached_m[ci]
            if sM is not None:
                assert dequant is not None
                M = dequant(M_raw, sM, m.mlp.wd.dtype)
            else:
                M = M_raw
        elif fp8 and seed is not None:
            assert wd8 is not None
            M = contract_chunk_fp8(sub, seed, wd8, w_max)
            if s_m_chunks is not None:
                s_m_chunks.append(cuda_kernels.sr_fp8(M, seed))
        elif s_m_chunks is not None:
            M = _contract_mlp_chunk(sub)
            s_m_chunks.append((M, None))

        if M is not None:
            if use_par:
                assert par is not None
                out_c, est = mlp_bmm_par_fn(sub, M, X[:, r0:r1, :], par[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
            else:
                out_c, est = mlp_bmm_step_fn(sub, M, X[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
        else:
            if use_par:
                assert par is not None
                out_c, est = mlp_par_fn(sub, X[:, r0:r1, :], par[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
            else:
                out_c, est = mlp_step_fn(sub, X[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
        X[:, r0:r1, :] = out_c
        if out_acc is not None:
            out_acc.add_(est)


def _run_r_dense_mlp_chunks(
    m: Layer,
    G: torch.Tensor,
    dst: torch.Tensor,
    rw: torch.Tensor | None,
    mid_acc: torch.Tensor | None,
    *,
    parallel: bool,
    N: int,
    chunk: int,
    fp8: bool,
    seed: torch.Tensor | None,
    wd8: tuple[torch.Tensor, torch.Tensor] | None,
    w_max: tuple[torch.Tensor, torch.Tensor | None] | None,
    cached_m: list[tuple[torch.Tensor, torch.Tensor | None]] | None,
    m_chunks: list[tuple[torch.Tensor, torch.Tensor | None]] | None,
    mlp_step_fn: Callable[..., Any],
    mlp_bmm_step_fn: Callable[..., Any],
    mlp_par_fn: Callable[..., Any],
    mlp_bmm_par_fn: Callable[..., Any],
    dequant: Callable[..., Any] | None,
    cancel_check: Callable[[], None] | None,
) -> None:
    assert isinstance(m.mlp, DenseMLP)
    for ci, r0 in enumerate(range(0, N, chunk)):
        if cancel_check is not None:
            cancel_check()
        r1 = min(r0 + chunk, N)
        sub = slice_mlp(m, r0, r1)
        M: torch.Tensor | None = None
        if cached_m is not None:
            M_raw, sM = cached_m[ci]
            if sM is not None:
                assert dequant is not None
                M = dequant(M_raw, sM, m.mlp.wd.dtype)
            else:
                M = M_raw
        elif fp8 and seed is not None:
            assert wd8 is not None
            M = contract_chunk_fp8(sub, seed, wd8, w_max)
            if m_chunks is not None:
                m_chunks.append(cuda_kernels.sr_fp8(M, seed))
        elif m_chunks is not None:
            M = _contract_mlp_chunk(sub)
            m_chunks.append((M, None))

        if parallel:
            if M is not None:
                dst[:, r0:r1, :] = mlp_bmm_par_fn(sub, M, G[:, r0:r1, :], m.mlp_gain)
            else:
                dst[:, r0:r1, :] = mlp_par_fn(sub, G[:, r0:r1, :], m.mlp_gain)
        else:
            assert rw is not None
            if M is not None:
                g_c, est = mlp_bmm_step_fn(sub, M, G[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
            else:
                g_c, est = mlp_step_fn(sub, G[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
            dst[:, r0:r1, :] = g_c
            if mid_acc is not None:
                mid_acc.add_(est)


def _s_lens_sweep_body(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    source_rows: torch.Tensor | None,
    target_rows: torch.Tensor | None,
    source: int,
    consume: bool,
    m_cache: _MCache | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
    dirty: list[bool] | None = None,
    max_outer_dirs: int | None = None,
    outer_used: list[int | None] | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
    bidir_skip: tuple[int, int, int] | None = None,
) -> None:
    if _is_bar_maps(maps):
        _s_lens_bar(
            model_or_spec,
            maps,
            acc,
            half,
            dim_batch=dim_batch,
            basis=basis,
            source_rows=source_rows,
            target_rows=target_rows,
            source=source,
            consume=consume,
            m_cache=m_cache,
            fp8=fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
            dirty=dirty,
            max_outer_dirs=max_outer_dirs,
            outer_used=outer_used,
            acc_hess=acc_hess,
            kernels=kernels,
            bidir_skip=bidir_skip,
        )
        return

    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    L = len(maps)
    if not (0 <= source < L):
        raise ValueError(f"source layer {source} out of range [0, {L})")
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    user_has_masks = (source_rows is not None) or (target_rows is not None)
    eff_source_rows = _apply_bidir_skip_mask(source_rows, bidir_skip) if bidir_skip is not None else source_rows
    eff_target_rows = _apply_bidir_skip_mask(target_rows, bidir_skip) if bidir_skip is not None else target_rows
    N_hess = bidir_skip[0] * (bidir_skip[1] - bidir_skip[2]) if bidir_skip is not None else N
    rw, w_doc = _row_weights(N, eff_target_rows, acc.doc_weighting, dev, work)
    src = None if eff_source_rows is None else _safe_to(eff_source_rows.detach(), dev, work)[None, :, None]
    if acc_hess is not None and acc_hess.doc_weighting != acc.doc_weighting:
        raise ValueError(
            f"acc_hess.doc_weighting ({acc_hess.doc_weighting!r}) != acc.doc_weighting ({acc.doc_weighting!r})"
        )
    hess_active = (
        acc_hess is not None
        and kernels is not None
        and basis is None
        and not user_has_masks
        and 0 <= source < L
        and w_doc > 0.0
        and N_hess >= 2
    )
    if hess_active and isinstance(kernels, KernelBank):
        kernels.prepare()
    hess_targets: set[str] = set(acc_hess.targets) if (hess_active and acc_hess is not None) else set()
    doc_out = _DocOut(acc, kinds, half, dev, dirty=dirty)
    doc_hess = _DocHess(acc_hess, half, dev, dirty=dirty) if (hess_active and acc_hess is not None) else None
    doc_seq = sum(acc_hess.n_docs) if acc_hess is not None else 0
    layer_is_par: list[bool] = [bool(m is not None and m.parallel) for m in maps]
    sweep_idx_map, sweep_idx_cpu = (
        _sample_positions_maps(
            acc_hess,
            N_hess,
            [(pt, l) for l in range(source, L) for pt in ("mid", "out")],
            dev,
            doc_id=doc_seq,
        )
        if (doc_hess is not None and acc_hess is not None)
        else ({}, {})
    )
    skip_zero_layers = {t: set(range(source)) for t in kinds} if source > 0 else None

    def _run_staged_hess_s(
        X_cpu: torch.Tensor,
        Jt_cpu: torch.Tensor,
        W_full: torch.Tensor,
        idx_dev: torch.Tensor | None,
        w_pos: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute S-lens ``(Sigma_out, Sigma_in)`` from CPU-staged ``X [d_in, M_eff, d_out]``."""
        M_eff = int(X_cpu.shape[1])
        W_eff = _slice_staged_kernel(W_full, idx_dev, w_pos, N_hess, M_eff)
        need_b = 2 * X_cpu.numel() * X_cpu.element_size()
        use_gpu = dev.type == "cuda" and need_b <= int(_avail_cuda_bytes(dev) * 0.45)
        run_dev = dev if use_gpu else torch.device("cpu")
        X_run = X_cpu.to(run_dev)
        Si_r, So_r = doc_hessian(
            X_run,
            Jt_cpu.to(run_dev) / w_doc,
            W_eff.to(run_dev),
            inplace=True,
        )
        del X_run
        return So_r, Si_r

    if not _contracts(active_maps, k, d):
        if _has_offload(model_or_spec):
            raise ValueError("An offloaded stack requires the layer-major sweep (all d directions)")
        blocks = _blocks(k, dim_batch, N)
        step = _maybe_compile(_s_full_step, dev, compile_steps)
        step_mid = _maybe_compile(_s_full_step_with_mid, dev, compile_steps)
        nc_hess_x: dict[tuple[str, int], torch.Tensor] = {}
        nc_hess_j: dict[tuple[str, int], torch.Tensor] = {}
        if doc_hess is not None and acc_hess is not None:
            assert kernels is not None
            nc_sites: list[tuple[str, int]] = []
            for layer in range(source, L):
                mid_k_key = ("in", layer) if layer_is_par[layer] else ("mid", layer)
                reuse_prev_mid = layer_is_par[layer] and (layer > source)
                if (not reuse_prev_mid) and "mid" in hess_targets and kernels.get(mid_k_key) is not None:
                    nc_sites.append(("mid", layer))
                next_par_mid = (layer + 1 < L) and layer_is_par[layer + 1] and ("mid" in hess_targets)
                if ("out" in hess_targets or next_par_mid) and kernels.get(("in", layer + 1)) is not None:
                    nc_sites.append(("out", layer))
            M_eff = N_hess if acc_hess.max_positions is None else min(N_hess, acc_hess.max_positions)
            elem_b = torch.empty((), dtype=tdt).element_size()
            need_stage_b = len(nc_sites) * d * M_eff * d * elem_b
            if need_stage_b <= _HESS_STAGE_MAX_BYTES:
                for sk in nc_sites:
                    nc_hess_x[sk] = _alloc_cpu_stage((d, M_eff, d), tdt, dev)
                    nc_hess_j[sk] = _alloc_cpu_stage((d, d), work, dev)
            else:
                log.warning(
                    "rslens: skipping S-Hessian on non-contracted doc (N=%d, M=%d; CPU stage %.2f GiB > %.2f GiB)",
                    N_hess,
                    M_eff,
                    need_stage_b / (1 << 30),
                    _HESS_STAGE_MAX_BYTES / (1 << 30),
                )
                doc_hess = None
                hess_targets = set()

        for start, b in blocks:
            if cancel_check is not None:
                cancel_check()
            x = (
                _seed(b, N, d, start, dev, work)
                if basis is None
                else _safe_to(basis[start : start + b].detach(), dev, work)[:, None].expand(b, N, d).contiguous()
            )
            if src is not None:
                x = x * src
            for layer, m in enumerate(maps):
                if layer < source:
                    continue
                assert m is not None
                if doc_hess is not None:
                    x_mid, x, est_mid, est_out = step_mid(m, x, rw)
                    if ("mid", layer) in nc_hess_x:
                        ix = sweep_idx_map.get(("mid", layer))
                        xm_kept = _keep_hess_rows(x_mid, bidir_skip)
                        xm_sel = xm_kept if ix is None else xm_kept.index_select(1, ix)
                        nb = dev.type == "cuda"
                        nc_hess_x[("mid", layer)][start : start + b].copy_(xm_sel.detach().to(dtype=tdt), non_blocking=nb)
                        nc_hess_j[("mid", layer)][start : start + b].copy_(est_mid.detach(), non_blocking=nb)
                    if ("out", layer) in nc_hess_x:
                        ix = sweep_idx_map.get(("out", layer))
                        xo_kept = _keep_hess_rows(x, bidir_skip)
                        xo_sel = xo_kept if ix is None else xo_kept.index_select(1, ix)
                        nb = dev.type == "cuda"
                        nc_hess_x[("out", layer)][start : start + b].copy_(xo_sel.detach().to(dtype=tdt), non_blocking=nb)
                        nc_hess_j[("out", layer)][start : start + b].copy_(est_out.detach(), non_blocking=nb)
                else:
                    x, est_mid, est_out = step(m, x, rw)
                for kind, est in (("mid", est_mid), ("out", est_out)):
                    if kind in kinds:
                        doc_out.add_cols(kind, layer, start, start + b, est.mT)
        if doc_hess is not None:
            assert kernels is not None
            if dev.type == "cuda" and nc_hess_x:
                torch.cuda.current_stream(dev).synchronize()
            try:
                _flush_staged_s_hess(
                    nc_hess_x,
                    nc_hess_j,
                    source,
                    L,
                    layer_is_par,
                    hess_targets,
                    kernels,
                    sweep_idx_cpu,
                    doc_hess,
                    w_doc,
                    _run_staged_hess_s,
                )
            except BaseException:
                doc_out.flush(accumulate=False)
                doc_hess.flush(accumulate=False)
                raise
        if consume:
            for i in range(len(maps)):
                maps[i] = None
        if doc_out.staged:
            _check_doc_mps_zeros(
                doc_out.bufs,
                dev,
                dim_batch=dim_batch,
                expect_nonzero=(w_doc > 0.0 and source_rows is None),
                sweep_dim=(-2 if basis is None else None),
                skip_zero_layers=skip_zero_layers,
            )
        if dirty is not None:
            dirty[0] = True
        doc_out.commit(w_doc)
        if doc_hess is not None:
            doc_hess.commit(w_doc)
        return

    has_par = any(layer_is_par)
    k_outer = _outer_tile_evicting_cache(
        m_cache, k, N, d, 2 if has_par else 1, tdt, dev, dim_batch, max_outer_dirs=max_outer_dirs
    )
    if outer_used is not None:
        outer_used[0] = k_outer

    tiled_hess_x: dict[tuple[str, int], torch.Tensor] | None = None
    tiled_hess_j: dict[tuple[str, int], torch.Tensor] | None = None
    if doc_hess is not None and acc_hess is not None and k_outer < d:
        assert kernels is not None
        site_keys: list[tuple[str, int]] = []
        for layer in range(source, L):
            mid_k_key = ("in", layer) if layer_is_par[layer] else ("mid", layer)
            reuse_prev_mid = layer_is_par[layer] and (layer > source)
            if (not reuse_prev_mid) and "mid" in hess_targets and kernels.get(mid_k_key) is not None:
                site_keys.append(("mid", layer))
            next_par_mid = (layer + 1 < L) and layer_is_par[layer + 1] and ("mid" in hess_targets)
            if ("out" in hess_targets or next_par_mid) and kernels.get(("in", layer + 1)) is not None:
                site_keys.append(("out", layer))
        M_eff = N_hess if acc_hess.max_positions is None else min(N_hess, acc_hess.max_positions)
        elem_b = torch.empty((), dtype=tdt).element_size()
        need_stage_b = len(site_keys) * d * M_eff * d * elem_b
        if need_stage_b <= _HESS_STAGE_MAX_BYTES:
            tiled_hess_x = {sk: _alloc_cpu_stage((d, M_eff, d), tdt, dev) for sk in site_keys}
            tiled_hess_j = {sk: _alloc_cpu_stage((d, d), work, dev) for sk in site_keys}
        else:
            log.warning(
                "rslens: skipping S-Hessian on tiled doc (k_outer=%d < d=%d, N=%d, M=%d; CPU stage %.2f GiB > %.2f GiB)",
                k_outer,
                d,
                N_hess,
                M_eff,
                need_stage_b / (1 << 30),
                _HESS_STAGE_MAX_BYTES / (1 << 30),
            )
            doc_hess = None
            hess_targets = set()

    local_m_cache: _MCache | None = m_cache if m_cache is not None else ({} if k_outer < k else None)
    r_red = _maybe_compile(_bar_reduce_rows, dev, compile_steps)
    mix_at = _maybe_compile(_s_mix_step, dev, compile_steps)
    mix_dn = _maybe_compile(_s_dn_step, dev, compile_steps)
    mix_at_par = _maybe_compile(_s_mix_par_step, dev, compile_steps)
    mix_dn_par = _maybe_compile(_s_dn_par_step, dev, compile_steps)
    mlp_step_fn = _maybe_compile(_s_mlp_step, dev, compile_steps)
    mlp_bmm_step_fn = _maybe_compile(_s_mlp_bmm_step, dev, compile_steps)
    mlp_par_fn = _maybe_compile(_s_mlp_par_step, dev, compile_steps)
    mlp_bmm_par_fn = _maybe_compile(_s_mlp_bmm_par_step, dev, compile_steps)
    dequant = _maybe_compile(_dequant_fp8, dev, compile_steps) if fp8 else None
    moe_step_fn = _maybe_compile(_s_moe_step, dev, compile_steps)
    moe_par_fn = _maybe_compile(_s_moe_par_step, dev, compile_steps)
    seed = _fp8_seed(model_or_spec, dev) if fp8 else None

    try:
        for o_start in range(0, k, k_outer):
            o_b = min(k_outer, k - o_start)
            o_end = o_start + o_b
            consume_pass = consume and (o_end >= k)
            o_blocks = _blocks(o_b, dim_batch, N)

            X = (
                _seed(o_b, N, d, o_start, dev, tdt)
                if basis is None
                else _safe_to(basis[o_start:o_end].detach(), dev, tdt)[:, None].expand(o_b, N, d).contiguous()
            )
            if src is not None:
                X.mul_(src.to(tdt))
            par = torch.empty_like(X) if has_par else None

            for layer in range(L):
                if layer < source:
                    continue
                m = maps[layer]
                assert m is not None
                _res_resident(model_or_spec, layer)
                if layer + 1 < L:
                    _res_prefetch(model_or_spec, layer + 1)
                is_moe = isinstance(m.mlp, MoE)
                is_dense = isinstance(m.mlp, DenseMLP)
                cached_m = (
                    None
                    if (local_m_cache is None or not is_dense)
                    else (local_m_cache.pop(layer, None) if consume_pass else local_m_cache.get(layer, None))
                )
                s_m_chunks: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None
                if is_dense:
                    assert isinstance(m.mlp, DenseMLP)
                    elem_m = 1 if fp8 else m.mlp.wd.element_size()
                    if (
                        (local_m_cache is not None)
                        and (cached_m is None)
                        and (o_start == 0)
                        and (k_outer < k)
                        and _can_cache_m(dev, N * d * d * elem_m, cached_bytes=_m_cache_bytes(local_m_cache))
                    ):
                        s_m_chunks = []
                    chunk = _mlp_chunk(d, fp8, dev)
                    if fp8 and cached_m is None and seed is not None:
                        wd8: tuple[torch.Tensor, torch.Tensor] | None = cuda_kernels.sr_fp8(
                            m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd)
                        )
                        w_max: tuple[torch.Tensor, torch.Tensor | None] | None = (
                            _fp8_rmax(m.mlp.wg),
                            None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu),
                        )
                    else:
                        wd8 = None
                        w_max = None
                else:
                    chunk = 0
                    wd8 = None
                    w_max = None

                has_mix = m.mix is not None
                mix8 = quantize_mix_fp8(m, seed, vjp=False) if (fp8 and seed is not None and has_mix) else None
                is_dn = isinstance(m.mix, DeltaNet)
                mix_step_fn = mix_dn if is_dn else mix_at
                mix_par_fn = mix_dn_par if is_dn else mix_at_par

                reuse_prev_mid = m.parallel and (layer > source)
                next_par_mid = (layer + 1 < L) and layer_is_par[layer + 1]
                out_kinds: list[tuple[str, int]] = []
                if "out" in kinds:
                    out_kinds.append(("out", layer))
                if next_par_mid and "mid" in kinds:
                    out_kinds.append(("mid", layer + 1))
                out_h_tgts: list[tuple[str, int]] = []
                if doc_hess is not None:
                    if "out" in hess_targets:
                        out_h_tgts.append(("out", layer))
                    if next_par_mid and "mid" in hess_targets:
                        out_h_tgts.append(("mid", layer + 1))

                want_mid_est = (not reuse_prev_mid) and (
                    ("mid" in kinds) or (doc_hess is not None and "mid" in hess_targets)
                )
                want_out_est = bool(out_kinds or out_h_tgts)
                defer_mid = layer == source

                if m.parallel:
                    assert par is not None
                    if has_mix:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            par[sl] = mix_par_fn(m, X[sl], mix8, seed) if fp8 else mix_par_fn(m, X[sl])
                    mix8 = None
                    mid_acc = torch.empty(o_b, d, device=dev, dtype=work) if want_mid_est else None
                    mid_hess: tuple[torch.Tensor, torch.Tensor] | None = None
                    if mid_acc is not None:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            mid_acc[sl] = r_red(X[sl], rw)
                        if not defer_mid and "mid" in kinds:
                            doc_out.add_cols("mid", layer, o_start, o_end, mid_acc.mT)
                        if doc_hess is not None and "mid" in hess_targets:
                            assert kernels is not None
                            if tiled_hess_x is not None and tiled_hess_j is not None:
                                if ("mid", layer) in tiled_hess_x:
                                    ix = sweep_idx_map.get(("mid", layer))
                                    x_kept = _keep_hess_rows(X, bidir_skip)
                                    x_sel = x_kept if ix is None else x_kept.index_select(1, ix)
                                    nb = dev.type == "cuda"
                                    tiled_hess_x[("mid", layer)][o_start:o_end].copy_(x_sel.detach(), non_blocking=nb)
                                    tiled_hess_j[("mid", layer)][o_start:o_end].copy_(mid_acc.detach(), non_blocking=nb)
                            else:
                                W_mid, w_pos = _kernel_and_pos(kernels, ("in", layer))
                                if W_mid is not None:
                                    Si_r, So_r = doc_hessian(
                                        _keep_hess_rows(X, bidir_skip),
                                        mid_acc / w_doc,
                                        W_mid,
                                        idx=(sweep_idx_cpu if w_pos is not None else sweep_idx_map).get(("mid", layer)),
                                        w_positions=w_pos,
                                    )
                                    if defer_mid:
                                        mid_hess = (So_r, Si_r)
                                    else:
                                        doc_hess.add_many([("mid", layer)], So_r, Si_r, w_doc)
                                        del Si_r, So_r
                    out_acc = torch.zeros(o_b, d, device=dev, dtype=work) if want_out_est else None
                    if is_moe:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            if has_mix:
                                X[sl], est = moe_par_fn(m, X[sl], par[sl], rw)
                            else:
                                X[sl], est = moe_step_fn(m, X[sl], rw)
                            if out_acc is not None:
                                out_acc[sl] = est
                    elif is_dense:
                        _run_s_dense_mlp_chunks(
                            m,
                            X,
                            par if has_mix else None,
                            rw,
                            out_acc,
                            N=N,
                            chunk=chunk,
                            fp8=fp8,
                            seed=seed,
                            wd8=wd8,
                            w_max=w_max,
                            cached_m=cached_m,
                            s_m_chunks=s_m_chunks,
                            mlp_step_fn=mlp_step_fn,
                            mlp_bmm_step_fn=mlp_bmm_step_fn,
                            mlp_par_fn=mlp_par_fn,
                            mlp_bmm_par_fn=mlp_bmm_par_fn,
                            dequant=dequant,
                            cancel_check=cancel_check,
                        )
                        wd8 = None
                        w_max = None
                        if s_m_chunks is not None and local_m_cache is not None:
                            local_m_cache[layer] = s_m_chunks
                    else:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            xw = X[sl].to(work)
                            if has_mix:
                                xw = xw + par[sl].to(work)
                            if m.s is not None:
                                xw = xw * m.s
                            X[sl] = xw.to(tdt)
                            if out_acc is not None:
                                out_acc[sl] = (xw * rw[None, :, None]).sum(dim=1)
                    if defer_mid:
                        if mid_acc is not None and "mid" in kinds:
                            doc_out.add_cols("mid", layer, o_start, o_end, mid_acc.mT)
                        if mid_hess is not None and doc_hess is not None:
                            doc_hess.add_many([("mid", layer)], mid_hess[0], mid_hess[1], w_doc)
                            mid_hess = None
                    if out_acc is not None:
                        if out_kinds:
                            doc_out.add_many_cols(out_kinds, o_start, o_end, out_acc.mT)
                        if doc_hess is not None and out_h_tgts:
                            assert kernels is not None
                            if tiled_hess_x is not None and tiled_hess_j is not None:
                                if ("out", layer) in tiled_hess_x:
                                    ix = sweep_idx_map.get(("out", layer))
                                    x_kept = _keep_hess_rows(X, bidir_skip)
                                    x_sel = x_kept if ix is None else x_kept.index_select(1, ix)
                                    nb = dev.type == "cuda"
                                    tiled_hess_x[("out", layer)][o_start:o_end].copy_(x_sel.detach(), non_blocking=nb)
                                    tiled_hess_j[("out", layer)][o_start:o_end].copy_(out_acc.detach(), non_blocking=nb)
                            else:
                                W_out, w_pos = _kernel_and_pos(kernels, ("in", layer + 1))
                                if W_out is not None:
                                    Si_r, So_r = doc_hessian(
                                        _keep_hess_rows(X, bidir_skip),
                                        out_acc / w_doc,
                                        W_out,
                                        idx=(sweep_idx_cpu if w_pos is not None else sweep_idx_map).get(("out", layer)),
                                        w_positions=w_pos,
                                    )
                                    doc_hess.add_many(out_h_tgts, So_r, Si_r, w_doc)
                                    del Si_r, So_r
                else:
                    mid_acc = torch.empty(o_b, d, device=dev, dtype=work) if want_mid_est else None
                    if has_mix:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            X[sl], est_mid = mix_step_fn(m, X[sl], rw, mix8, seed) if fp8 else mix_step_fn(m, X[sl], rw)
                            if mid_acc is not None:
                                mid_acc[sl] = est_mid
                    elif mid_acc is not None:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            mid_acc[sl] = r_red(X[sl], rw)
                    mix8 = None
                    mid_hess = None
                    if mid_acc is not None:
                        if not defer_mid and "mid" in kinds:
                            doc_out.add_cols("mid", layer, o_start, o_end, mid_acc.mT)
                        if doc_hess is not None and "mid" in hess_targets:
                            assert kernels is not None
                            if tiled_hess_x is not None and tiled_hess_j is not None:
                                if ("mid", layer) in tiled_hess_x:
                                    ix = sweep_idx_map.get(("mid", layer))
                                    x_kept = _keep_hess_rows(X, bidir_skip)
                                    x_sel = x_kept if ix is None else x_kept.index_select(1, ix)
                                    nb = dev.type == "cuda"
                                    tiled_hess_x[("mid", layer)][o_start:o_end].copy_(x_sel.detach(), non_blocking=nb)
                                    tiled_hess_j[("mid", layer)][o_start:o_end].copy_(mid_acc.detach(), non_blocking=nb)
                            else:
                                W_mid, w_pos = _kernel_and_pos(kernels, ("mid", layer))
                                if W_mid is not None:
                                    Si_r, So_r = doc_hessian(
                                        _keep_hess_rows(X, bidir_skip),
                                        mid_acc / w_doc,
                                        W_mid,
                                        idx=(sweep_idx_cpu if w_pos is not None else sweep_idx_map).get(("mid", layer)),
                                        w_positions=w_pos,
                                    )
                                    if defer_mid:
                                        mid_hess = (So_r, Si_r)
                                    else:
                                        doc_hess.add_many([("mid", layer)], So_r, Si_r, w_doc)
                                        del Si_r, So_r
                    out_acc = torch.zeros(o_b, d, device=dev, dtype=work) if want_out_est else None
                    if is_moe:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            X[sl], est = moe_step_fn(m, X[sl], rw)
                            if out_acc is not None:
                                out_acc[sl] = est
                    elif is_dense:
                        _run_s_dense_mlp_chunks(
                            m,
                            X,
                            None,
                            rw,
                            out_acc,
                            N=N,
                            chunk=chunk,
                            fp8=fp8,
                            seed=seed,
                            wd8=wd8,
                            w_max=w_max,
                            cached_m=cached_m,
                            s_m_chunks=s_m_chunks,
                            mlp_step_fn=mlp_step_fn,
                            mlp_bmm_step_fn=mlp_bmm_step_fn,
                            mlp_par_fn=mlp_par_fn,
                            mlp_bmm_par_fn=mlp_bmm_par_fn,
                            dequant=dequant,
                            cancel_check=cancel_check,
                        )
                        wd8 = None
                        w_max = None
                        if s_m_chunks is not None and local_m_cache is not None:
                            local_m_cache[layer] = s_m_chunks
                    else:
                        if m.s is not None:
                            for start, b in o_blocks:
                                if cancel_check is not None:
                                    cancel_check()
                                sl = slice(start, start + b)
                                X[sl] = (X[sl].to(work) * m.s).to(tdt)
                        if out_acc is not None:
                            for start, b in o_blocks:
                                if cancel_check is not None:
                                    cancel_check()
                                sl = slice(start, start + b)
                                out_acc[sl] = r_red(X[sl], rw)
                    if defer_mid:
                        if mid_acc is not None and "mid" in kinds:
                            doc_out.add_cols("mid", layer, o_start, o_end, mid_acc.mT)
                        if mid_hess is not None and doc_hess is not None:
                            doc_hess.add_many([("mid", layer)], mid_hess[0], mid_hess[1], w_doc)
                            mid_hess = None
                    if out_acc is not None:
                        if out_kinds:
                            doc_out.add_many_cols(out_kinds, o_start, o_end, out_acc.mT)
                        if doc_hess is not None and out_h_tgts:
                            assert kernels is not None
                            if tiled_hess_x is not None and tiled_hess_j is not None:
                                if ("out", layer) in tiled_hess_x:
                                    ix = sweep_idx_map.get(("out", layer))
                                    x_kept = _keep_hess_rows(X, bidir_skip)
                                    x_sel = x_kept if ix is None else x_kept.index_select(1, ix)
                                    nb = dev.type == "cuda"
                                    tiled_hess_x[("out", layer)][o_start:o_end].copy_(x_sel.detach(), non_blocking=nb)
                                    tiled_hess_j[("out", layer)][o_start:o_end].copy_(out_acc.detach(), non_blocking=nb)
                            else:
                                W_out, w_pos = _kernel_and_pos(kernels, ("in", layer + 1))
                                if W_out is not None:
                                    Si_r, So_r = doc_hessian(
                                        _keep_hess_rows(X, bidir_skip),
                                        out_acc / w_doc,
                                        W_out,
                                        idx=(sweep_idx_cpu if w_pos is not None else sweep_idx_map).get(("out", layer)),
                                        w_positions=w_pos,
                                    )
                                    doc_hess.add_many(out_h_tgts, So_r, Si_r, w_doc)
                                    del Si_r, So_r
                if consume_pass:
                    maps[layer] = None

            del X, par

        if doc_hess is not None and tiled_hess_x is not None and tiled_hess_j is not None:
            assert kernels is not None
            if dev.type == "cuda" and tiled_hess_x:
                torch.cuda.current_stream(dev).synchronize()
            _flush_staged_s_hess(
                tiled_hess_x,
                tiled_hess_j,
                source,
                L,
                layer_is_par,
                hess_targets,
                kernels,
                sweep_idx_cpu,
                doc_hess,
                w_doc,
                _run_staged_hess_s,
            )
    except BaseException:
        doc_out.flush(accumulate=False)
        if doc_hess is not None:
            doc_hess.flush(accumulate=False)
        raise

    if doc_out.staged:
        _check_doc_mps_zeros(
            doc_out.bufs,
            dev,
            dim_batch=dim_batch,
            expect_nonzero=(w_doc > 0.0 and source_rows is None),
            sweep_dim=(-2 if basis is None else None),
            skip_zero_layers=skip_zero_layers,
        )
    if dirty is not None:
        dirty[0] = True
    doc_out.commit(w_doc)
    if doc_hess is not None:
        doc_hess.commit(w_doc)


def _r_lens_sweep(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    seed_rows: torch.Tensor | None,
    read_rows: torch.Tensor | None,
    consume: bool,
    m_cache: _MCache | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
    dirty: list[bool] | None = None,
    max_outer_dirs: int | None = None,
    outer_used: list[int | None] | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
    bidir_skip: tuple[int, int, int] | None = None,
) -> None:
    try:
        with _sweep_tf32_ctx(maps):
            _r_lens_sweep_body(
                model_or_spec,
                maps,
                acc,
                half,
                dim_batch=dim_batch,
                basis=basis,
                seed_rows=seed_rows,
                read_rows=read_rows,
                consume=consume,
                m_cache=m_cache,
                fp8=fp8,
                compile_steps=compile_steps,
                cancel_check=cancel_check,
                dirty=dirty,
                max_outer_dirs=max_outer_dirs,
                outer_used=outer_used,
                acc_hess=acc_hess,
                kernels=kernels,
                bidir_skip=bidir_skip,
            )
    except BaseException:
        _discard_async_ring(acc)
        _discard_async_ring(acc_hess)
        raise


def _flush_staged_r_hess(
    staged_g: dict[tuple[str, int], torch.Tensor],
    staged_j: dict[tuple[str, int], torch.Tensor],
    order: list[int],
    layer_is_par: list[bool],
    hess_targets: set[str],
    kernels: Mapping[tuple[str, int], torch.Tensor | None],
    sweep_idx_map: Mapping[tuple[str, int], torch.Tensor | None],
    doc_hess: _DocHess,
    w_doc: float,
    run_staged: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor],
    ],
) -> None:
    """Drain CPU-staged R-lens Hessian buffers into ``doc_hess`` after a sweep."""
    for layer in order:
        if layer_is_par[layer]:
            if ("in", layer) in staged_g:
                W_in, w_pos = _kernel_and_pos(kernels, ("in", layer))
                assert W_in is not None
                So, Si = run_staged(
                    staged_g.pop(("in", layer)),
                    staged_j.pop(("in", layer)),
                    W_in,
                    sweep_idx_map.get(("in", layer)),
                    w_pos,
                )
                h_tgts: list[tuple[str, int]] = []
                if "mid" in hess_targets:
                    h_tgts.append(("mid", layer))
                if "in" in hess_targets:
                    h_tgts.append(("in", layer))
                if layer > 0 and "out" in hess_targets:
                    h_tgts.append(("out", layer - 1))
                doc_hess.add_many(h_tgts, So, Si, w_doc)
        else:
            if ("mid", layer) in staged_g:
                W_mid, w_pos = _kernel_and_pos(kernels, ("mid", layer))
                assert W_mid is not None
                So, Si = run_staged(
                    staged_g.pop(("mid", layer)),
                    staged_j.pop(("mid", layer)),
                    W_mid,
                    sweep_idx_map.get(("mid", layer)),
                    w_pos,
                )
                doc_hess.add_many([("mid", layer)], So, Si, w_doc)
            if ("in", layer) in staged_g:
                W_in, w_pos = _kernel_and_pos(kernels, ("in", layer))
                assert W_in is not None
                So, Si = run_staged(
                    staged_g.pop(("in", layer)),
                    staged_j.pop(("in", layer)),
                    W_in,
                    sweep_idx_map.get(("in", layer)),
                    w_pos,
                )
                h_tgts = []
                if "in" in hess_targets:
                    h_tgts.append(("in", layer))
                if layer > 0 and "out" in hess_targets:
                    h_tgts.append(("out", layer - 1))
                doc_hess.add_many(h_tgts, So, Si, w_doc)


def _r_lens_sweep_body(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    seed_rows: torch.Tensor | None,
    read_rows: torch.Tensor | None,
    consume: bool,
    m_cache: _MCache | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
    dirty: list[bool] | None = None,
    max_outer_dirs: int | None = None,
    outer_used: list[int | None] | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
    bidir_skip: tuple[int, int, int] | None = None,
) -> None:
    if _is_bar_maps(maps):
        _r_lens_bar(
            model_or_spec,
            maps,
            acc,
            half,
            dim_batch=dim_batch,
            basis=basis,
            seed_rows=seed_rows,
            read_rows=read_rows,
            consume=consume,
            m_cache=m_cache,
            fp8=fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
            dirty=dirty,
            max_outer_dirs=max_outer_dirs,
            outer_used=outer_used,
            acc_hess=acc_hess,
            kernels=kernels,
            bidir_skip=bidir_skip,
        )
        return

    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    layer_is_par = [bool(m is not None and m.parallel) for m in maps]
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    user_has_masks: bool
    eff_seed_rows, eff_read_rows, N_hess, user_has_masks = _resolve_sweep_masks(N, seed_rows, read_rows, bidir_skip)
    rw, w_doc = _row_weights(N, eff_read_rows, acc.doc_weighting, dev, work)
    seeds = None if eff_seed_rows is None else _safe_to(eff_seed_rows.detach(), dev, work)[None, :, None]
    if acc_hess is not None and acc_hess.doc_weighting != acc.doc_weighting:
        raise ValueError(
            f"acc_hess.doc_weighting ({acc_hess.doc_weighting!r}) != acc.doc_weighting ({acc.doc_weighting!r})"
        )
    hess_active = (
        acc_hess is not None
        and kernels is not None
        and basis is None
        and not user_has_masks
        and w_doc > 0.0
        and N_hess >= 2
    )
    if hess_active and isinstance(kernels, KernelBank):
        kernels.prepare()
    hess_targets: set[str] = set(acc_hess.targets) if (hess_active and acc_hess is not None) else set()
    last = 0 if ("mid" in kinds or "in" in kinds or "mid" in hess_targets or "in" in hess_targets) else 1
    order = list(range(len(maps) - 1, last - 1, -1))
    doc_out = _DocOut(acc, kinds, half, dev, dirty=dirty)
    doc_hess = _DocHess(acc_hess, half, dev, dirty=dirty) if (hess_active and acc_hess is not None) else None
    doc_seq = sum(acc_hess.n_docs) if acc_hess is not None else 0
    sweep_idx_map, sweep_idx_cpu = (
        _sample_positions_maps(
            acc_hess,
            N_hess,
            [(pt, l) for l in order for pt in ("mid", "in")],
            dev,
            doc_id=doc_seq,
        )
        if (doc_hess is not None and acc_hess is not None)
        else ({}, {})
    )

    def _run_staged_hess(
        G_cpu: torch.Tensor,
        J_cpu: torch.Tensor,
        W_full: torch.Tensor,
        idx_dev: torch.Tensor | None,
        w_pos: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute doc_hessian from CPU-staged [d, M_eff, d] safely without OOMing GPU."""
        M_eff = int(G_cpu.shape[1])
        W_eff = _slice_staged_kernel(W_full, idx_dev, w_pos, N_hess, M_eff)
        need_b = 2 * G_cpu.numel() * G_cpu.element_size()
        use_gpu = dev.type == "cuda" and need_b <= int(_avail_cuda_bytes(dev) * 0.45)
        run_dev = dev if use_gpu else torch.device("cpu")
        G_run = G_cpu.to(run_dev)
        out = doc_hessian(
            G_run,
            J_cpu.to(run_dev) / w_doc,
            W_eff.to(run_dev),
            inplace=True,
        )
        del G_run
        return out

    if not _contracts(active_maps, k, d):
        if _has_offload(model_or_spec):
            raise ValueError("An offloaded stack requires the layer-major sweep (all d directions)")
        blocks = _blocks(k, dim_batch, N)
        vjp_fn = _maybe_compile(vjp, dev, compile_steps)
        vjp_mid_fn = _maybe_compile(_vjp_with_mid, dev, compile_steps)
        nc_hess_g: dict[tuple[str, int], torch.Tensor] = {}
        nc_hess_j: dict[tuple[str, int], torch.Tensor] = {}
        if doc_hess is not None and acc_hess is not None:
            assert kernels is not None
            nc_sites: list[tuple[str, int]] = []
            for layer in order:
                if layer_is_par[layer]:
                    if kernels.get(("in", layer)) is not None and (
                        "mid" in hess_targets or "in" in hess_targets or (layer > 0 and "out" in hess_targets)
                    ):
                        nc_sites.append(("in", layer))
                else:
                    if "mid" in hess_targets and kernels.get(("mid", layer)) is not None:
                        nc_sites.append(("mid", layer))
                    if kernels.get(("in", layer)) is not None and (
                        "in" in hess_targets or (layer > 0 and "out" in hess_targets)
                    ):
                        nc_sites.append(("in", layer))
            M_eff = N_hess if acc_hess.max_positions is None else min(N_hess, acc_hess.max_positions)
            elem_b = torch.empty((), dtype=tdt).element_size()
            need_stage_b = len(nc_sites) * d * M_eff * d * elem_b
            if need_stage_b <= _HESS_STAGE_MAX_BYTES:
                for sk in nc_sites:
                    nc_hess_g[sk] = _alloc_cpu_stage((d, M_eff, d), tdt, dev)
                    nc_hess_j[sk] = _alloc_cpu_stage((d, d), work, dev)
            else:
                log.warning(
                    "rslens: skipping Hessian on non-contracted doc (N=%d, M=%d; CPU stage %.2f GiB > %.2f GiB)",
                    N_hess,
                    M_eff,
                    need_stage_b / (1 << 30),
                    _HESS_STAGE_MAX_BYTES / (1 << 30),
                )
                doc_hess = None
                hess_targets = set()

        for start, b in blocks:
            if cancel_check is not None:
                cancel_check()
            g = (
                _seed(b, N, d, start, dev, work)
                if basis is None
                else _safe_to(basis[start : start + b].detach(), dev, work)[:, None].expand(b, N, d).contiguous()
            )
            if seeds is not None:
                g = g * seeds
            for layer in order:
                m = maps[layer]
                assert m is not None
                if doc_hess is not None:
                    g, g_mid, mid, est = vjp_mid_fn(m, g, rw)
                    if ("mid", layer) in nc_hess_g:
                        ix = sweep_idx_map.get(("mid", layer))
                        gm_kept = _keep_hess_rows(g_mid, bidir_skip)
                        gm_sel = gm_kept if ix is None else gm_kept.index_select(1, ix)
                        nb = dev.type == "cuda"
                        nc_hess_g[("mid", layer)][start : start + b].copy_(gm_sel.detach().to(dtype=tdt), non_blocking=nb)
                        nc_hess_j[("mid", layer)][start : start + b].copy_(mid.detach(), non_blocking=nb)
                    if ("in", layer) in nc_hess_g:
                        ix = sweep_idx_map.get(("in", layer))
                        g_kept = _keep_hess_rows(g, bidir_skip)
                        g_sel = g_kept if ix is None else g_kept.index_select(1, ix)
                        nb = dev.type == "cuda"
                        nc_hess_g[("in", layer)][start : start + b].copy_(g_sel.detach().to(dtype=tdt), non_blocking=nb)
                        nc_hess_j[("in", layer)][start : start + b].copy_(est.detach(), non_blocking=nb)
                else:
                    g, mid, est = vjp_fn(m, g, None, rw)
                if "mid" in kinds:
                    doc_out.add_rows("mid", layer, start, start + b, mid)
                if "in" in kinds:
                    doc_out.add_rows("in", layer, start, start + b, est)
                if layer > 0 and "out" in kinds:
                    doc_out.add_rows("out", layer - 1, start, start + b, est)
        if doc_hess is not None:
            assert kernels is not None
            if dev.type == "cuda" and nc_hess_g:
                torch.cuda.current_stream(dev).synchronize()
            try:
                _flush_staged_r_hess(
                    nc_hess_g,
                    nc_hess_j,
                    order,
                    layer_is_par,
                    hess_targets,
                    kernels,
                    sweep_idx_cpu,
                    doc_hess,
                    w_doc,
                    _run_staged_hess,
                )
            except BaseException:
                doc_out.flush(accumulate=False)
                doc_hess.flush(accumulate=False)
                raise
        if consume:
            for layer in order:
                maps[layer] = None
        if doc_out.staged:
            _check_doc_mps_zeros(
                doc_out.bufs,
                dev,
                dim_batch=dim_batch,
                expect_nonzero=(w_doc > 0.0 and seed_rows is None),
                sweep_dim=(-1 if basis is None else None),
            )
        if dirty is not None:
            dirty[0] = True
        doc_out.commit(w_doc)
        if doc_hess is not None:
            doc_hess.commit(w_doc)
        return

    has_par = any(layer_is_par)
    k_outer = _outer_tile(
        k, N, d, 2 if has_par else 1, tdt, dev, dim_batch, max_outer_dirs=max_outer_dirs
    )
    if outer_used is not None:
        outer_used[0] = k_outer

    tiled_hess_g: dict[tuple[str, int], torch.Tensor] | None = None
    tiled_hess_j: dict[tuple[str, int], torch.Tensor] | None = None
    if doc_hess is not None and acc_hess is not None and k_outer < d:
        assert kernels is not None
        site_keys: list[tuple[str, int]] = []
        for layer in order:
            if layer_is_par[layer]:
                if kernels.get(("in", layer)) is not None and (
                    "mid" in hess_targets or "in" in hess_targets or (layer > 0 and "out" in hess_targets)
                ):
                    site_keys.append(("in", layer))
            else:
                if "mid" in hess_targets and kernels.get(("mid", layer)) is not None:
                    site_keys.append(("mid", layer))
                if kernels.get(("in", layer)) is not None and (
                    "in" in hess_targets or (layer > 0 and "out" in hess_targets)
                ):
                    site_keys.append(("in", layer))
        M_eff = N_hess if acc_hess.max_positions is None else min(N_hess, acc_hess.max_positions)
        elem_b = torch.empty((), dtype=tdt).element_size()
        need_stage_b = len(site_keys) * d * M_eff * d * elem_b
        if need_stage_b <= _HESS_STAGE_MAX_BYTES:
            tiled_hess_g = {sk: _alloc_cpu_stage((d, M_eff, d), tdt, dev) for sk in site_keys}
            tiled_hess_j = {sk: _alloc_cpu_stage((d, d), work, dev) for sk in site_keys}
        else:
            log.warning(
                "rslens: skipping Hessian on tiled doc (k_outer=%d < d=%d, N=%d, M=%d; CPU stage %.2f GiB > %.2f GiB)",
                k_outer,
                d,
                N_hess,
                M_eff,
                need_stage_b / (1 << 30),
                _HESS_STAGE_MAX_BYTES / (1 << 30),
            )
            doc_hess = None
            hess_targets = set()

    local_m_cache: _MCache | None = m_cache if m_cache is not None else ({} if k_outer < k else None)
    r_red = _maybe_compile(_bar_reduce_rows, dev, compile_steps)
    mlp_step_fn = _maybe_compile(_r_mlp_step, dev, compile_steps)
    mlp_bmm_step_fn = _maybe_compile(_r_mlp_bmm_step, dev, compile_steps)
    mlp_par_fn = _maybe_compile(_r_mlp_par_step, dev, compile_steps)
    mlp_bmm_par_fn = _maybe_compile(_r_mlp_bmm_par_step, dev, compile_steps)
    moe_step_fn = _maybe_compile(_r_moe_step, dev, compile_steps)
    moe_par_fn = _maybe_compile(_r_moe_par_step, dev, compile_steps)
    mix_at = _maybe_compile(_r_mix_step, dev, compile_steps)
    mix_dn = _maybe_compile(_r_dn_step, dev, compile_steps)
    mix_at_par = _maybe_compile(_r_mix_par_step, dev, compile_steps)
    mix_dn_par = _maybe_compile(_r_dn_par_step, dev, compile_steps)
    dequant = _maybe_compile(_dequant_fp8, dev, compile_steps) if fp8 else None
    seed = _fp8_seed(model_or_spec, dev) if fp8 else None

    try:
        for o_start in range(0, k, k_outer):
            o_b = min(k_outer, k - o_start)
            o_end = o_start + o_b
            consume_pass = consume and (o_end >= k)
            o_blocks = _blocks(o_b, dim_batch, N)

            G = (
                _seed(o_b, N, d, o_start, dev, tdt)
                if basis is None
                else _safe_to(basis[o_start:o_end].detach(), dev, tdt)[:, None].expand(o_b, N, d).contiguous()
            )
            if seeds is not None:
                G.mul_(seeds.to(tdt))
            par = torch.empty_like(G) if has_par else None

            for idx, layer in enumerate(order):
                _res_resident(model_or_spec, layer)
                if idx + 1 < len(order):
                    _res_prefetch(model_or_spec, order[idx + 1])
                m = maps[layer]
                assert m is not None
                is_moe = isinstance(m.mlp, MoE)
                is_dense = isinstance(m.mlp, DenseMLP)
                cached_m = None if (local_m_cache is None or not is_dense) else local_m_cache.get(layer)
                m_eff_h = N if (acc_hess is None or acc_hess.max_positions is None) else min(N, acc_hess.max_positions)
                elem_b = torch.empty((), dtype=tdt).element_size()
                s_sweep_res = (2 if has_par else 1) * d * N * d * elem_b
                hess_res = int((2 * d * m_eff_h * d * elem_b) / 0.60) if doc_hess is not None else 0
                m_chunks: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None
                if is_dense:
                    assert isinstance(m.mlp, DenseMLP)
                    elem_m = 1 if fp8 else m.mlp.wd.element_size()
                    cache_this = (
                        (local_m_cache is not None)
                        and (cached_m is None)
                        and (o_start == 0)
                        and _can_cache_m(
                            dev,
                            N * d * d * elem_m,
                            reserve_bytes=max(s_sweep_res, hess_res),
                            cached_bytes=_m_cache_bytes(local_m_cache),
                        )
                    )
                    if cache_this:
                        m_chunks = []
                    chunk = _mlp_chunk(d, fp8, dev)
                    wd8 = (
                        cuda_kernels.sr_fp8(m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd))
                        if (fp8 and cached_m is None and seed is not None)
                        else None
                    )
                    w_max = (
                        (_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu))
                        if (fp8 and cached_m is None)
                        else None
                    )
                else:
                    chunk = 0
                    wd8 = None
                    w_max = None

                has_mix = m.mix is not None
                need_mix = has_mix and (m.parallel or layer > 0 or ("in" in kinds) or ("in" in hess_targets))
                mix8 = quantize_mix_fp8(m, seed, vjp=True) if (fp8 and seed is not None and need_mix) else None
                is_dn = isinstance(m.mix, DeltaNet)
                mix_step_fn = mix_dn if is_dn else mix_at
                mix_par_fn = mix_dn_par if is_dn else mix_at_par

                if m.parallel:
                    assert par is not None
                    if m.s is not None:
                        for start, b in o_blocks:
                            sl = slice(start, start + b)
                            G[sl] = (G[sl].to(work) * m.s).to(tdt)
                    has_par_mlp = is_moe or is_dense
                    if is_moe:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            par[sl] = moe_par_fn(m, G[sl])
                    elif is_dense:
                        _run_r_dense_mlp_chunks(
                            m,
                            G,
                            par,
                            None,
                            None,
                            parallel=True,
                            N=N,
                            chunk=chunk,
                            fp8=fp8,
                            seed=seed,
                            wd8=wd8,
                            w_max=w_max,
                            cached_m=cached_m,
                            m_chunks=m_chunks,
                            mlp_step_fn=mlp_step_fn,
                            mlp_bmm_step_fn=mlp_bmm_step_fn,
                            mlp_par_fn=mlp_par_fn,
                            mlp_bmm_par_fn=mlp_bmm_par_fn,
                            dequant=dequant,
                            cancel_check=cancel_check,
                        )
                        wd8 = None
                        w_max = None
                    need_est = (
                        ("mid" in kinds)
                        or ("in" in kinds)
                        or (layer > 0 and "out" in kinds)
                        or ("mid" in hess_targets)
                        or ("in" in hess_targets)
                        or (layer > 0 and "out" in hess_targets)
                    )
                    est_acc = torch.empty(o_b, d, device=dev, dtype=work) if need_est else None
                    if has_mix and has_par_mlp:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            G[sl], est = (
                                mix_par_fn(m, G[sl], par[sl], rw, mix8, seed)
                                if fp8
                                else mix_par_fn(m, G[sl], par[sl], rw)
                            )
                            if est_acc is not None:
                                est_acc[sl] = est
                    elif has_mix:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            G[sl], est = mix_step_fn(m, G[sl], rw, mix8, seed) if fp8 else mix_step_fn(m, G[sl], rw)
                            if est_acc is not None:
                                est_acc[sl] = est
                    elif has_par_mlp:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            g_new = G[sl].to(work) + par[sl].to(work)
                            G[sl] = g_new.to(tdt)
                            if est_acc is not None:
                                est_acc[sl] = (g_new * rw[None, :, None]).sum(dim=1)
                    elif est_acc is not None:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            est_acc[sl] = r_red(G[sl], rw)
                    mix8 = None
                    if est_acc is not None:
                        par_hess_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                        par_h_tgts: list[tuple[str, int]] = []
                        if doc_hess is not None and acc_hess is not None:
                            assert kernels is not None
                            W_in, w_pos = _kernel_and_pos(kernels, ("in", layer))
                            if "mid" in hess_targets:
                                par_h_tgts.append(("mid", layer))
                            if "in" in hess_targets:
                                par_h_tgts.append(("in", layer))
                            if layer > 0 and "out" in hess_targets:
                                par_h_tgts.append(("out", layer - 1))
                            if par_h_tgts and W_in is not None:
                                par_hess_pair = _stage_or_doc_hess(
                                    G,
                                    est_acc,
                                    w_doc,
                                    ("in", layer),
                                    W_in,
                                    w_pos,
                                    tiled_hess_g,
                                    tiled_hess_j,
                                    sweep_idx_map,
                                    sweep_idx_cpu,
                                    o_start,
                                    o_end,
                                    dev,
                                    bidir_skip,
                                )
                        est_targets: list[tuple[str, int]] = []
                        if "mid" in kinds:
                            est_targets.append(("mid", layer))
                        if "in" in kinds:
                            est_targets.append(("in", layer))
                        if layer > 0 and "out" in kinds:
                            est_targets.append(("out", layer - 1))
                        if est_targets:
                            doc_out.add_many_rows(est_targets, o_start, o_end, est_acc)
                        if par_hess_pair is not None and doc_hess is not None:
                            doc_hess.add_many(par_h_tgts, par_hess_pair[0], par_hess_pair[1], w_doc)
                            del par_hess_pair
                else:
                    mid_acc = (
                        torch.zeros(o_b, d, device=dev, dtype=work)
                        if ("mid" in kinds or "mid" in hess_targets)
                        else None
                    )
                    if is_moe:
                        for start, b in o_blocks:
                            if cancel_check is not None:
                                cancel_check()
                            sl = slice(start, start + b)
                            G[sl], est = moe_step_fn(m, G[sl], rw)
                            if mid_acc is not None:
                                mid_acc[sl] = est
                    elif is_dense:
                        _run_r_dense_mlp_chunks(
                            m,
                            G,
                            G,
                            rw,
                            mid_acc,
                            parallel=False,
                            N=N,
                            chunk=chunk,
                            fp8=fp8,
                            seed=seed,
                            wd8=wd8,
                            w_max=w_max,
                            cached_m=cached_m,
                            m_chunks=m_chunks,
                            mlp_step_fn=mlp_step_fn,
                            mlp_bmm_step_fn=mlp_bmm_step_fn,
                            mlp_par_fn=mlp_par_fn,
                            mlp_bmm_par_fn=mlp_bmm_par_fn,
                            dequant=dequant,
                            cancel_check=cancel_check,
                        )
                        wd8 = None
                        w_max = None
                    else:
                        if m.s is not None:
                            for start, b in o_blocks:
                                if cancel_check is not None:
                                    cancel_check()
                                sl = slice(start, start + b)
                                G[sl] = (G[sl].to(work) * m.s).to(tdt)
                        if mid_acc is not None:
                            for start, b in o_blocks:
                                if cancel_check is not None:
                                    cancel_check()
                                sl = slice(start, start + b)
                                mid_acc[sl] = r_red(G[sl], rw)

                    mid_hess_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                    if doc_hess is not None and acc_hess is not None and "mid" in hess_targets and mid_acc is not None:
                        assert kernels is not None
                        W_mid, w_pos = _kernel_and_pos(kernels, ("mid", layer))
                        if W_mid is not None:
                            pair = _stage_or_doc_hess(
                                G,
                                mid_acc,
                                w_doc,
                                ("mid", layer),
                                W_mid,
                                w_pos,
                                tiled_hess_g,
                                tiled_hess_j,
                                sweep_idx_map,
                                sweep_idx_cpu,
                                o_start,
                                o_end,
                                dev,
                                bidir_skip,
                            )
                            if pair is not None:
                                if idx == 0:
                                    mid_hess_pair = pair
                                else:
                                    doc_hess.add_many([("mid", layer)], pair[0], pair[1], w_doc)
                                    del pair

                    out_acc: torch.Tensor | None = None
                    if layer > 0 or ("in" in kinds) or ("in" in hess_targets):
                        need_in_est = (
                            ("in" in kinds)
                            or (layer > 0 and "out" in kinds)
                            or ("in" in hess_targets)
                            or (layer > 0 and "out" in hess_targets)
                        )
                        out_acc = torch.empty(o_b, d, device=dev, dtype=work) if need_in_est else None
                        if has_mix:
                            for start, b in o_blocks:
                                if cancel_check is not None:
                                    cancel_check()
                                sl = slice(start, start + b)
                                G[sl], est = mix_step_fn(m, G[sl], rw, mix8, seed) if fp8 else mix_step_fn(m, G[sl], rw)
                                if out_acc is not None:
                                    out_acc[sl] = est
                        elif out_acc is not None:
                            for start, b in o_blocks:
                                if cancel_check is not None:
                                    cancel_check()
                                sl = slice(start, start + b)
                                out_acc[sl] = r_red(G[sl], rw)
                    mix8 = None
                    if mid_acc is not None and "mid" in kinds:
                        doc_out.add_rows("mid", layer, o_start, o_end, mid_acc)
                    if mid_hess_pair is not None and doc_hess is not None:
                        doc_hess.add_many([("mid", layer)], mid_hess_pair[0], mid_hess_pair[1], w_doc)
                        del mid_hess_pair
                    if out_acc is not None:
                        out_targets: list[tuple[str, int]] = []
                        if "in" in kinds:
                            out_targets.append(("in", layer))
                        if layer > 0 and "out" in kinds:
                            out_targets.append(("out", layer - 1))
                        if out_targets:
                            doc_out.add_many_rows(out_targets, o_start, o_end, out_acc)
                        if doc_hess is not None and acc_hess is not None:
                            assert kernels is not None
                            W_in, w_pos = _kernel_and_pos(kernels, ("in", layer))
                            h_out_tgts: list[tuple[str, int]] = []
                            if "in" in hess_targets:
                                h_out_tgts.append(("in", layer))
                            if layer > 0 and "out" in hess_targets:
                                h_out_tgts.append(("out", layer - 1))
                            if h_out_tgts and W_in is not None:
                                out_pair = _stage_or_doc_hess(
                                    G,
                                    out_acc,
                                    w_doc,
                                    ("in", layer),
                                    W_in,
                                    w_pos,
                                    tiled_hess_g,
                                    tiled_hess_j,
                                    sweep_idx_map,
                                    sweep_idx_cpu,
                                    o_start,
                                    o_end,
                                    dev,
                                    bidir_skip,
                                )
                                if out_pair is not None:
                                    doc_hess.add_many(h_out_tgts, out_pair[0], out_pair[1], w_doc)
                                    del out_pair

                if m_chunks is not None and local_m_cache is not None:
                    local_m_cache[layer] = m_chunks
                if consume_pass:
                    maps[layer] = None

            del G, par

        if doc_hess is not None and tiled_hess_g is not None and tiled_hess_j is not None:
            assert kernels is not None
            if dev.type == "cuda" and tiled_hess_g:
                torch.cuda.current_stream(dev).synchronize()
            _flush_staged_r_hess(
                tiled_hess_g,
                tiled_hess_j,
                order,
                layer_is_par,
                hess_targets,
                kernels,
                sweep_idx_cpu,
                doc_hess,
                w_doc,
                _run_staged_hess,
            )
    except BaseException:
        doc_out.flush(accumulate=False)
        if doc_hess is not None:
            doc_hess.flush(accumulate=False)
        raise

    if doc_out.staged:
        _check_doc_mps_zeros(
            doc_out.bufs,
            dev,
            dim_batch=dim_batch,
            expect_nonzero=(w_doc > 0.0 and seed_rows is None),
            sweep_dim=(-1 if basis is None else None),
        )
    if dirty is not None:
        dirty[0] = True
    doc_out.commit(w_doc)
    if doc_hess is not None:
        doc_hess.commit(w_doc)


def _run_with_retry(
    fn: Callable[[int, bool, int | None], None],
    dim_batch: int,
    compile_steps: bool,
    device: torch.device,
    *,
    dirty: list[bool] | None = None,
    outer_used: list[int | None] | None = None,
    retry: bool = True,
    on_retry: Callable[[], None] | None = None,
) -> None:
    """Run a sweep function with adaptive ``dim_batch`` and ``k_outer`` halving on OOM / MPS zero-rows."""
    batch = max(1, int(dim_batch))
    outer_cap: int | None = None
    compiled = bool(compile_steps)
    while True:
        if outer_used is not None:
            outer_used[0] = None
        try:
            fn(batch, compiled, outer_cap)
            return
        except RuntimeError as exc:
            if dirty is not None and dirty[0]:
                raise
            is_oom = _is_oom(exc)
            if compiled and not is_oom:
                log.warning("rslens: compiled transport step failed (%s); retrying eagerly", exc)
                compiled = False
                if on_retry is not None:
                    on_retry()
                continue
            last_outer = None if outer_used is None else outer_used[0]
            can_shrink_batch = batch > 1
            can_shrink_outer = last_outer is not None and last_outer > 1
            if not retry or not is_oom or not (can_shrink_batch or can_shrink_outer):
                raise
            if can_shrink_batch:
                batch = max(1, batch // 2)
            if can_shrink_outer:
                assert last_outer is not None
                outer_cap = max(1, last_outer // 2)
            _empty_device_cache(device)
            log.warning("rslens: OOM/zero-row retry at dim_batch=%d k_outer=%s", batch, outer_cap)
            if on_retry is not None:
                on_retry()


@torch.no_grad()
def s_lens_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int = DIM_BATCH,
    basis: torch.Tensor | None = None,
    source_rows: torch.Tensor | None = None,
    target_rows: torch.Tensor | None = None,
    source: int = 0,
    maps: list[Layer] | None = None,
    consume: bool = True,
    m_cache: _MCache | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    retry: bool = True,
    cancel_check: Callable[[], None] | None = None,
    _max_outer_dirs: int | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
) -> None:
    """Add one document's S-lens estimate into ``acc`` (targets ``mid`` and/or ``out``) and optional S-Hessian."""
    if maps is not None and acc_hess is not None and kernels is None:
        raise ValueError("kernels must be provided when passing both pre-built maps and acc_hess")
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    if maps is not None and any(bool(m.fp8) != bool(use_fp8) for m in maps):
        raise ValueError(
            f"Pre-built maps have fp8={[bool(m.fp8) for m in maps]!r}, which does not match "
            f"fp8={bool(use_fp8)!r}; linearize maps with matching fp8={bool(use_fp8)!r}"
        )
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)
    bidir_skip = _resolve_bidir_skip(target, inputs, embeds, drop_last, eff_skip, maps=maps)
    lin_skip = 0 if bidir_skip is not None else eff_skip
    n_maps_expected = None if maps is None else len(maps)
    retry_max_layer = (
        None if (n_maps_expected is None or n_maps_expected <= 0) else n_maps_expected - 1
    )
    cur_kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = kernels

    def _build_maps() -> list[Layer | None]:
        nonlocal cur_kernels
        hcb = None
        if acc_hess is not None:
            hcb, built_k = acc_hess.kernel_callback(max_layer=n_maps_expected)
            hcb = _wrap_bidir_cov_cb(hcb, bidir_skip)
            cur_kernels = built_k
        return cast(
            list[Layer | None],
            linearize(
                target,
                inputs,
                embeds=embeds,
                block=block,
                skip_first=lin_skip,
                drop_last=drop_last,
                rules=rules,
                inject_resid=inject_resid,
                cov_callback=hcb,
                fp8=use_fp8,
                max_layer=retry_max_layer,
            ),
        )

    cur_maps: list[Layer | None] = (
        _build_maps()
        if maps is None
        else (cast(list[Layer | None], maps) if consume else list(maps))
    )
    active0 = [m for m in cur_maps if m is not None]
    _, d, dev = rows(active0)
    del active0
    init_compile = _should_compile(compile_steps, dev, d)
    dirty = [False]
    outer_used: list[int | None] = [None]

    def _on_retry() -> None:
        nonlocal cur_maps
        if m_cache is not None:
            m_cache.clear()
        if any(m is None for m in cur_maps):
            cur_maps = _build_maps()

    def _call(b: int, comp: bool, outer_cap: int | None) -> None:
        eff_cap = (
            outer_cap
            if _max_outer_dirs is None
            else (_max_outer_dirs if outer_cap is None else min(_max_outer_dirs, outer_cap))
        )
        _s_lens_sweep(
            target,
            cur_maps,
            acc,
            half,
            dim_batch=b,
            basis=basis,
            source_rows=source_rows,
            target_rows=target_rows,
            source=source,
            consume=consume,
            m_cache=m_cache,
            fp8=use_fp8,
            compile_steps=comp,
            cancel_check=cancel_check,
            dirty=dirty,
            max_outer_dirs=eff_cap,
            outer_used=outer_used,
            acc_hess=acc_hess,
            kernels=cur_kernels,
            bidir_skip=bidir_skip,
        )
        if consume and maps is not None:
            maps.clear()

    _run_with_retry(
        _call,
        dim_batch,
        init_compile,
        dev,
        dirty=dirty,
        outer_used=outer_used,
        retry=retry,
        on_retry=_on_retry,
    )


@torch.no_grad()
def r_lens_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int = DIM_BATCH,
    basis: torch.Tensor | None = None,
    seed_rows: torch.Tensor | None = None,
    read_rows: torch.Tensor | None = None,
    maps: list[Layer] | None = None,
    consume: bool = True,
    m_cache: _MCache | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    retry: bool = True,
    cancel_check: Callable[[], None] | None = None,
    _max_outer_dirs: int | None = None,
    acc_hess: HessianAccumulator | None = None,
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None,
) -> None:
    """Add one document's R-lens estimate into ``acc`` (targets ``out``, ``mid``, ``in``, and BAR ``attn``)."""
    if maps is not None and acc_hess is not None and kernels is None:
        raise ValueError("kernels must be provided when passing both pre-built maps and acc_hess")
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    if maps is not None and any(bool(m.fp8) != bool(use_fp8) for m in maps):
        raise ValueError(
            f"Pre-built maps have fp8={[bool(m.fp8) for m in maps]!r}, which does not match "
            f"fp8={bool(use_fp8)!r}; linearize maps with matching fp8={bool(use_fp8)!r}"
        )
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)
    bidir_skip = _resolve_bidir_skip(target, inputs, embeds, drop_last, eff_skip, maps=maps)
    lin_skip = 0 if bidir_skip is not None else eff_skip
    n_maps_expected = None if maps is None else len(maps)
    retry_max_layer = (
        None if (n_maps_expected is None or n_maps_expected <= 0) else n_maps_expected - 1
    )

    cur_kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = kernels

    def _build_maps() -> list[Layer | None]:
        nonlocal cur_kernels
        hcb = None
        if acc_hess is not None:
            # Inclusive max_layer so BAR final readout ("in", L) is captured
            hcb, built_k = acc_hess.kernel_callback(max_layer=n_maps_expected)
            hcb = _wrap_bidir_cov_cb(hcb, bidir_skip)
            cur_kernels = built_k
        return cast(
            list[Layer | None],
            linearize(
                target,
                inputs,
                embeds=embeds,
                block=block,
                skip_first=lin_skip,
                drop_last=drop_last,
                rules=rules,
                inject_resid=inject_resid,
                cov_callback=hcb,
                fp8=use_fp8,
                max_layer=retry_max_layer,
            ),
        )

    cur_maps: list[Layer | None] = (
        _build_maps()
        if maps is None
        else (cast(list[Layer | None], maps) if consume else list(maps))
    )
    active0 = [m for m in cur_maps if m is not None]
    _, d, dev = rows(active0)
    del active0
    init_compile = _should_compile(compile_steps, dev, d)
    dirty = [False]
    outer_used: list[int | None] = [None]

    def _on_retry() -> None:
        nonlocal cur_maps
        if m_cache is not None:
            m_cache.clear()
        if any(m is None for m in cur_maps):
            cur_maps = _build_maps()

    def _call(b: int, comp: bool, outer_cap: int | None) -> None:
        eff_cap = (
            outer_cap
            if _max_outer_dirs is None
            else (_max_outer_dirs if outer_cap is None else min(_max_outer_dirs, outer_cap))
        )
        _r_lens_sweep(
            target,
            cur_maps,
            acc,
            half,
            dim_batch=b,
            basis=basis,
            seed_rows=seed_rows,
            read_rows=read_rows,
            consume=consume,
            m_cache=m_cache,
            fp8=use_fp8,
            compile_steps=comp,
            cancel_check=cancel_check,
            dirty=dirty,
            max_outer_dirs=eff_cap,
            outer_used=outer_used,
            acc_hess=acc_hess,
            kernels=cur_kernels,
            bidir_skip=bidir_skip,
        )
        if consume and maps is not None:
            maps.clear()

    _run_with_retry(
        _call,
        dim_batch,
        init_compile,
        dev,
        dirty=dirty,
        outer_used=outer_used,
        retry=retry,
        on_retry=_on_retry,
    )


@torch.no_grad()
def input_reads_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    covectors: torch.Tensor,
    layers: Sequence[int],
    *,
    dim_batch: int = DIM_BATCH,
    seed_rows: torch.Tensor | None = None,
    source_rows: torch.Tensor | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    cancel_check: Callable[[], None] | None = None,
) -> torch.Tensor:
    """One document's S-lens reads of chosen covectors without fitting a full S-lens.

    Row ``i`` is ``c_i @ K_{L_i}`` (``[b, d]``, matching the S-lens ``mid`` target), for covector
    ``covectors[i]`` on the MLP input of layer ``layers[i]``. Pulls each covector down to the
    embeddings via the R-lens transpose in a single top-down pass.
    """
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)
    layer_list = [int(l) for l in layers]
    if covectors.ndim != 2:
        raise ValueError(f"covectors must be 2D [b, d], got shape {tuple(covectors.shape)}")
    if len(layer_list) != int(covectors.shape[0]):
        raise ValueError(f"layers length {len(layer_list)} != covectors rows {int(covectors.shape[0])}")

    if isinstance(target, StackSpec):
        n_total_layers = target.n_layers
        d_expected = target.d_model
        if int(covectors.shape[1]) != d_expected:
            raise ValueError(f"covectors must have shape [b, {d_expected}], got {tuple(covectors.shape)}")
        is_bar_spec = (
            target.readout_router is not None
            or target.routing_block_size > 0
            or any(b.attn_router is not None or b.mlp_router is not None for b in target.blocks)
        )
        if is_bar_spec:
            raise NotImplementedError("input_reads_doc does not support BAR models")
    else:
        n_total_layers = len(get_layers(target))
        d_expected = int(covectors.shape[1])

    if len(layer_list) == 0:
        return torch.empty(0, d_expected, device=covectors.device, dtype=promote_work_dtype(covectors.dtype))
    max_layer = max(layer_list)
    if max_layer >= n_total_layers or min(layer_list) < 0:
        raise ValueError(f"layer indices must lie in [0, {n_total_layers - 1}], got {layer_list}")

    bidir_skip = _resolve_bidir_skip(target, inputs, embeds, drop_last, eff_skip)
    lin_skip = 0 if bidir_skip is not None else eff_skip
    maps = linearize(
        target,
        inputs,
        embeds=embeds,
        block=block,
        skip_first=lin_skip,
        drop_last=drop_last,
        rules=rules,
        inject_resid=inject_resid,
        fp8=use_fp8,
        max_layer=max_layer,
    )
    if _is_bar_maps(maps):
        raise NotImplementedError("input_reads_doc does not support BAR models")
    N, d, dev = rows(maps)
    tdt = _tangent_dtype(maps)
    work = promote_work_dtype(tdt)
    if int(covectors.shape[1]) != d:
        raise ValueError(f"covectors must have shape [b, {d}], got {tuple(covectors.shape)}")
    c = _safe_to(covectors.detach(), dev, work)

    eff_seed_rows = _apply_bidir_skip_mask(seed_rows, bidir_skip) if bidir_skip is not None else seed_rows
    eff_source_rows = _apply_bidir_skip_mask(source_rows, bidir_skip) if bidir_skip is not None else source_rows
    row_w = (
        torch.ones(N, device=dev, dtype=work)
        if eff_seed_rows is None
        else _safe_to(eff_seed_rows.detach(), dev, work).reshape(N)
    )
    w_sum = row_w.sum()
    if float(w_sum.item()) <= 0.0:
        return torch.zeros(len(layer_list), d, device=dev, dtype=work)
    row_norm = row_w / w_sum
    src_w = None if eff_source_rows is None else _safe_to(eff_source_rows.detach(), dev, work).reshape(N)

    # Sort covectors descending by target layer, chunk by dim_batch, and activate rows only at
    # their injection layer so identically-zero rows are never propagated above their layer.
    n_cov = len(layer_list)
    order_idx = sorted(range(n_cov), key=lambda i: layer_list[i], reverse=True)
    out = torch.empty(n_cov, d, device=dev, dtype=work)
    use_compile = _should_compile(compile_steps, dev, d)
    mlp_vjp_fn = _maybe_compile(_input_read_mlp_step, dev, use_compile)
    mix_at_vjp_fn = _maybe_compile(_input_read_mix_step, dev, use_compile)
    mix_dn_vjp_fn = _maybe_compile(_input_read_dn_step, dev, use_compile)
    par_at_vjp_fn = _maybe_compile(_input_read_par_step, dev, use_compile)
    par_dn_vjp_fn = _maybe_compile(_input_read_par_dn_step, dev, use_compile)
    with _sweep_tf32_ctx(maps):
        for c0, b_chunk in _blocks(n_cov, dim_batch, N):
            chunk_orig = order_idx[c0 : c0 + b_chunk]
            chunk_layers = [layer_list[i] for i in chunk_orig]
            chunk_idx_t = torch.tensor(chunk_orig, device=dev, dtype=torch.long)
            c_chunk = c.index_select(0, chunk_idx_t)
            G_buf = torch.zeros(b_chunk, N, d, device=dev, dtype=work)
            active_end = 0
            chunk_max = chunk_layers[0]
            for layer in range(chunk_max, -1, -1):
                if cancel_check is not None:
                    cancel_check()
                new_end = active_end
                while new_end < b_chunk and chunk_layers[new_end] == layer:
                    new_end += 1
                if new_end == 0:
                    continue
                _res_resident(target, layer)
                if layer > 0:
                    _res_prefetch(target, layer - 1)
                m = maps[layer]
                is_dn = isinstance(m.mix, DeltaNet)
                if m.parallel:
                    if active_end > 0:
                        par_fn = par_dn_vjp_fn if is_dn else par_at_vjp_fn
                        G_buf[:active_end] = par_fn(m, G_buf[:active_end])
                    if new_end > active_end:
                        G_buf[active_end:new_end] = c_chunk[active_end:new_end, None] * row_norm[None, :, None]
                        active_end = new_end
                else:
                    if active_end > 0 and (m.s is not None or m.mlp is not None):
                        G_buf[:active_end] = mlp_vjp_fn(m, G_buf[:active_end])
                    if new_end > active_end:
                        G_buf[active_end:new_end] = c_chunk[active_end:new_end, None] * row_norm[None, :, None]
                        active_end = new_end
                    if m.mix is not None:
                        mix_fn = mix_dn_vjp_fn if is_dn else mix_at_vjp_fn
                        G_buf[:active_end] = mix_fn(m, G_buf[:active_end])
            reduced = (
                G_buf.sum(dim=1)
                if src_w is None
                else (G_buf * src_w[None, :, None]).sum(dim=1)
            )
            out.index_copy_(0, chunk_idx_t, reduced)
    return out


@torch.no_grad()
def joint_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    half: int,
    *,
    acc_r: Accumulator | None = None,
    acc_s: Accumulator | None = None,
    acc_cov: Sums | None = None,
    acc_r_hess: HessianAccumulator | None = None,
    acc_s_hess: HessianAccumulator | None = None,
    r_layers: int | None = None,
    dim_batch: int = DIM_BATCH,
    source: int = 0,
    s_basis: torch.Tensor | None = None,
    r_basis: torch.Tensor | None = None,
    source_rows: torch.Tensor | None = None,
    target_rows: torch.Tensor | None = None,
    seed_rows: torch.Tensor | None = None,
    read_rows: torch.Tensor | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    retry: bool = True,
    cancel_check: Callable[[], None] | None = None,
    _rw_acc: _BARRouterWeightAcc | None = None,
) -> None:
    """Single-pass fused ``cov + R/HR + S/HS`` document sweep sharing one ``relp.linearize`` primal."""
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)
    bidir_skip = _resolve_bidir_skip(target, inputs, embeds, drop_last, eff_skip)
    lin_skip = 0 if bidir_skip is not None else eff_skip
    cb = None if acc_cov is None else acc_cov.cov_callback(half, staged=True)
    kernels: Mapping[tuple[str, int], torch.Tensor | None] | None = None
    want_r_h = acc_r_hess is not None and acc_r is not None
    want_s_h = acc_s_hess is not None and acc_s is not None
    if want_r_h or want_s_h:
        h_owner = acc_s_hess if want_s_h else acc_r_hess
        assert h_owner is not None
        extra_accs = (acc_r_hess,) if (want_r_h and want_s_h and acc_r_hess is not None) else ()
        cb, kernels = h_owner.kernel_callback(
            cb,
            max_layer=None if want_s_h else r_layers,
            extra_accumulators=extra_accs,
        )
    cb = _wrap_bidir_cov_cb(cb, bidir_skip)
    try:
        maps = linearize(
            target,
            inputs,
            embeds=embeds,
            block=block,
            skip_first=lin_skip,
            drop_last=drop_last,
            rules=rules,
            inject_resid=inject_resid,
            cov_callback=cb,
            fp8=use_fp8,
        )
    except BaseException:
        if acc_cov is not None:
            acc_cov.flush(accumulate=False)
        raise
    if acc_cov is not None:
        acc_cov.flush(accumulate=True)
    if _rw_acc is not None:
        _rw_acc.record(maps, bidir_skip=bidir_skip)
    is_bar = _is_bar_maps(maps)
    m_cache: _MCache | None = {} if (acc_r is not None and acc_s is not None) else None
    if acc_r is not None:
        r_n = len(maps) if r_layers is None else int(r_layers)
        if is_bar and r_n != len(maps):
            raise ValueError(f"BAR R-lens requires full stack (r_layers={r_n} != {len(maps)})")
        if acc_s is None:
            del maps[r_n:]
            r_maps: list[Layer] = maps
        else:
            r_maps = list(maps[:r_n])
        r_lens_doc(
            target,
            inputs,
            acc_r,
            half,
            dim_batch=dim_batch,
            basis=r_basis,
            seed_rows=seed_rows,
            read_rows=read_rows,
            maps=r_maps,
            consume=(acc_s is None),
            m_cache=m_cache,
            skip_first=eff_skip,
            drop_last=drop_last,
            rules=rules,
            inject_resid=inject_resid,
            embeds=embeds,
            block=block,
            fp8=use_fp8,
            compile_steps=compile_steps,
            retry=retry,
            cancel_check=cancel_check,
            acc_hess=acc_r_hess,
            kernels=kernels,
        )
        del r_maps
    if acc_s is not None:
        if m_cache is not None and source > 0:
            for l in range(source):
                m_cache.pop(l, None)
        s_lens_doc(
            target,
            inputs,
            acc_s,
            half,
            dim_batch=dim_batch,
            basis=s_basis,
            source_rows=source_rows,
            target_rows=target_rows,
            source=source,
            maps=maps,
            consume=True,
            m_cache=m_cache,
            skip_first=eff_skip,
            drop_last=drop_last,
            rules=rules,
            inject_resid=inject_resid,
            embeds=embeds,
            block=block,
            fp8=use_fp8,
            compile_steps=compile_steps,
            retry=retry,
            cancel_check=cancel_check,
            acc_hess=acc_s_hess,
            kernels=kernels,
        )


# ---------------------------------------------------------------------------
# High-level fit_rs_lenses
# ---------------------------------------------------------------------------

def _haar_probes(k: int, d: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    """Haar-distributed orthonormal probe matrix ``P`` ``[k, d]`` (``P @ P.T == I_k``)."""
    g = torch.Generator().manual_seed(int(seed))
    q, r = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    signs = torch.where(torch.diagonal(r) >= 0.0, 1.0, -1.0)
    return (q * signs.unsqueeze(0)).T.to(dtype).contiguous()


def _extract_norm_gammas(
    spec: StackSpec,
    device: torch.device,
    dtype: torch.dtype,
    *,
    layers: Iterable[nn.Module] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
    """Extract ``(gamma_in [L+1, d], gamma_mid [L, d], final_norm_weight, final_norm_centred)``."""
    d = spec.d_model

    def _w(norm: NormSpec | None) -> torch.Tensor:
        if norm is None or norm.weight is None:
            return torch.ones(d, device=device, dtype=dtype)
        w = _safe_to(norm.weight.detach(), device, dtype)
        off = float(getattr(norm, "offset", 0.0))
        return w + off if off != 0.0 else w

    if layers is not None:
        n1_list: list[torch.Tensor] = []
        n2_list: list[torch.Tensor] = []
        for layer in layers:
            p = _layer_parts(layer)
            n1_list.append(_w(norm_to_spec(_layer_module(layer, p.n1))))
            n2_list.append(_w(norm_to_spec(_layer_module(layer, p.n2))))
        g_in = torch.stack([*n1_list, _w(spec.final_norm)], dim=0)
        g_mid = torch.stack(n2_list, dim=0)
    else:
        g_in = torch.stack([*(_w(b.n1) for b in spec.blocks), _w(spec.final_norm)], dim=0)
        g_mid = torch.stack([_w(b.n2) for b in spec.blocks], dim=0)
    fnw = None if (spec.final_norm is None or spec.final_norm.weight is None) else _w(spec.final_norm)
    fn_centred = bool(spec.final_norm is not None and spec.final_norm.centred)
    return g_in, g_mid, fnw, fn_centred


def _split_docs(
    inputs: torch.Tensor | Sequence[torch.Tensor],
    embeds: torch.Tensor | Sequence[torch.Tensor] | None,
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None,
) -> list[tuple[torch.Tensor, torch.Tensor | None, Mapping[tuple[int, str], torch.Tensor] | None]]:
    """Normalize ``inputs`` (1D/2D/3D tensor or sequence of tensors) into per-document tuples."""
    def _resolve_doc_embed(b: int, B: int) -> torch.Tensor | None:
        if embeds is None:
            return None
        if isinstance(embeds, torch.Tensor):
            if embeds.ndim == 3:
                if int(embeds.shape[0]) != B:
                    raise ValueError(f"embeds batch size {int(embeds.shape[0])} != inputs batch size {B}")
                return embeds[b : b + 1]
            return embeds
        if len(embeds) != B:
            raise ValueError(f"embeds length {len(embeds)} != inputs batch size {B}")
        return embeds[b]

    if isinstance(inputs, torch.Tensor):
        if inputs.is_floating_point():
            if inputs.ndim == 2:
                return [(inputs, _resolve_doc_embed(0, 1), inject_resid)]
            if inputs.ndim == 3:
                B = int(inputs.shape[0])
                docs = []
                for b in range(B):
                    eb = _resolve_doc_embed(b, B)
                    inj_b = (
                        {
                            k: (v[b : b + 1] if (v.ndim == 3 and v.shape[0] == B) else v)
                            for k, v in inject_resid.items()
                        }
                        if inject_resid is not None
                        else None
                    )
                    docs.append((inputs[b : b + 1], eb, inj_b))
                return docs
            raise ValueError(f"Floating inputs must be 2D [T, d] or 3D [B, T, d], got shape {tuple(inputs.shape)}")
        if inputs.ndim == 1:
            return [(inputs, _resolve_doc_embed(0, 1), inject_resid)]
        if inputs.ndim == 2:
            B = int(inputs.shape[0])
            docs = []
            for b in range(B):
                eb = _resolve_doc_embed(b, B)
                inj_b = (
                    {
                        k: (v[b : b + 1] if (v.ndim == 3 and v.shape[0] == B) else v)
                        for k, v in inject_resid.items()
                    }
                    if inject_resid is not None
                    else None
                )
                docs.append((inputs[b : b + 1], eb, inj_b))
            return docs
        raise ValueError(f"Token-ID inputs must be 1D [T] or 2D [B, T], got shape {tuple(inputs.shape)}")

    B_seq = len(inputs)
    docs_seq: list[tuple[torch.Tensor, torch.Tensor | None, Mapping[tuple[int, str], torch.Tensor] | None]] = []
    for idx, doc in enumerate(inputs):
        eb_i = _resolve_doc_embed(idx, B_seq)
        inj_i = (
            {
                k: (v[idx : idx + 1] if (v.ndim == 3 and v.shape[0] == B_seq) else v)
                for k, v in inject_resid.items()
            }
            if inject_resid is not None
            else None
        )
        docs_seq.append((doc, eb_i, inj_i))
    return docs_seq


def _doc_mask_at(
    masks: torch.Tensor | Sequence[torch.Tensor | None] | None,
    idx: int,
    n_docs: int,
) -> torch.Tensor | None:
    if masks is None:
        return None
    if isinstance(masks, torch.Tensor):
        if masks.ndim == 2 and int(masks.shape[0]) == n_docs:
            return masks[idx]
        return masks
    return masks[idx]


@torch.no_grad()
def fit_rs_lenses(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor | Sequence[torch.Tensor],
    *,
    rules: Rules = "relp",
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    penultimate_r: bool = True,
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    basis: torch.Tensor | None = None,
    n_probes: int | None = None,
    probe_seed: int = 0,
    doc_weighting: DocWeighting = "positions",
    dim_batch: int = DIM_BATCH,
    source_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    target_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    seed_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    read_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    cancel_check: Callable[[], None] | None = None,
    embeds: torch.Tensor | Sequence[torch.Tensor] | None = None,
    acc_device: torch.device | str = "cpu",
) -> RSLenses:
    """Fit full dual S/R lenses and residual covariances on an ``nn.Module`` or :class:`relp.StackSpec`.

    Distinguishes:
    - Exact rectangular subspace ``basis`` ``[k, d]`` (``is_probed=False``, S-lens has shape ``[L, d, k]``),
    - Approximate Haar-orthogonal Hutchinson probing ``n_probes < d`` (``is_probed=True``, reconstructs
      unbiased rank-``k`` ``[L, d, d]`` estimates and warns if ``polar()`` is called).
    """
    if basis is not None and n_probes is not None:
        raise ValueError("Specify at most one of 'basis' (exact subspace) or 'n_probes' (Hutchinson probing)")

    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)

    # Resolve non-offloaded nn.Module to StackSpec ONCE before looping over documents.
    # For offloaded modules, keep skip_blocks=True so CPU-offloaded layers are never probed upfront.
    resolved = _resolve_target(model_or_spec)
    offloaded = _has_offload(resolved)
    offload_layers: nn.ModuleList | None = None
    if isinstance(resolved, nn.Module):
        spec = from_module(resolved, skip_blocks=offloaded)
        if offloaded:
            offload_layers = get_layers(resolved)
    else:
        spec = resolved
    L = len(offload_layers) if offload_layers is not None else spec.n_layers
    d = spec.d_model
    is_bar = (
        spec.readout_router is not None
        or spec.routing_block_size > 0
        or any(b.attn_router is not None or b.mlp_router is not None for b in spec.blocks)
        or (
            offload_layers is not None
            and any(
                getattr(layer, "attn_router", None) is not None
                or getattr(layer, "mlp_router", None) is not None
                for layer in offload_layers
            )
        )
    )
    docs = _split_docs(inputs, embeds, inject_resid)
    if not docs:
        raise ValueError("fit_rs_lenses requires at least one document")
    n_docs = len(docs)

    sample_dt = torch.float32
    if spec.embed_weight is not None:
        sample_dt = spec.embed_weight.dtype
    elif spec.blocks:
        blk0 = spec.blocks[0]
        if blk0.mlp is not None:
            sample_dt = blk0.mlp.wd.dtype if isinstance(blk0.mlp, DenseMLPSpec) else blk0.mlp.gate_up_proj.dtype
        elif blk0.mixer is not None:
            sample_dt = blk0.mixer.w_qkv.dtype if isinstance(blk0.mixer, DeltaNetSpec) else blk0.mixer.wo.dtype
    elif offload_layers is not None and len(offload_layers) > 0:
        sample_dt = next(
            (p.dtype for p in offload_layers[0].parameters() if p.is_floating_point()),
            torch.float32,
        )
    acc_dev = torch.device(acc_device)
    acc_dt = torch.float64 if (sample_dt == torch.float64 and acc_dev.type != "mps") else torch.float32

    is_probed = False
    probes: torch.Tensor | None = None
    s_basis: torch.Tensor | None = None
    r_basis: torch.Tensor | None = None
    if basis is not None:
        if basis.ndim != 2 or int(basis.shape[1]) != d:
            raise ValueError(f"basis must have shape [k, {d}], got {tuple(basis.shape)}")
        s_basis = _safe_to(basis.detach(), acc_dev, acc_dt)
    elif n_probes is not None:
        k_p = int(n_probes)
        if k_p <= 0:
            raise ValueError(f"n_probes must be > 0, got {k_p}")
        if k_p < d:
            is_probed = True
            probes = _haar_probes(k_p, d, probe_seed, acc_dt)
            s_basis = probes
            r_basis = probes

    r_layers = L if (is_bar or (not penultimate_r) or L < 2) else (L - 1)
    r_target_layer = (L - 1) if is_bar else (r_layers - 1)

    s_targets = {"mid": L, "out": L}
    if is_bar:
        r_targets = {"out": L, "mid": L, "in": L, "attn": L}
    else:
        # On non-BAR models, R_out[l - 1] == R_in[l] for l >= 1; derive R_out from R_in[1:]
        # and retain only layer 0 in R_in to halve host RAM and bundle size.
        r_targets = {"mid": r_layers, "in": r_layers}

    d_s_in = d if s_basis is None else int(s_basis.shape[0])
    d_r_out = d if r_basis is None else int(r_basis.shape[0])

    acc_s = Accumulator(s_targets, d, device=acc_dev, d_in=d_s_in, doc_weighting=doc_weighting, dtype=acc_dt)
    acc_r = Accumulator(r_targets, d, device=acc_dev, d_out=d_r_out, doc_weighting=doc_weighting, dtype=acc_dt)
    acc_cov = Sums(L, d, device=acc_dev, dtype=acc_dt)
    want_r_hess = (not is_probed) and r_basis is None and seed_rows is None and read_rows is None
    want_s_hess = (not is_probed) and s_basis is None and source_rows is None and target_rows is None
    if is_bar:
        r_hess_layers: dict[str, int] = {"out": L, "mid": L, "in": L, "attn": L}
    else:
        r_hess_layers = {"mid": r_layers, "in": r_layers}
    s_hess_layers: dict[str, int] = {"mid": L, "out": L}
    acc_r_hess = (
        HessianAccumulator(r_hess_layers, d, device=acc_dev, doc_weighting=doc_weighting, dtype=acc_dt)
        if want_r_hess
        else None
    )
    acc_s_hess = (
        HessianAccumulator(s_hess_layers, d, device=acc_dev, doc_weighting=doc_weighting, dtype=acc_dt)
        if want_s_hess
        else None
    )
    rw_acc = _BARRouterWeightAcc(L, doc_weighting, acc_dt) if is_bar else None

    for idx, (doc_x, doc_emb, doc_inj) in enumerate(docs):
        if cancel_check is not None:
            cancel_check()
        half = idx % 2
        joint_doc(
            resolved,
            doc_x,
            half,
            acc_r=acc_r,
            acc_s=acc_s,
            acc_cov=acc_cov,
            acc_r_hess=acc_r_hess,
            acc_s_hess=acc_s_hess,
            r_layers=r_layers,
            dim_batch=dim_batch,
            s_basis=s_basis,
            r_basis=r_basis,
            source_rows=_doc_mask_at(source_rows, idx, n_docs),
            target_rows=_doc_mask_at(target_rows, idx, n_docs),
            seed_rows=_doc_mask_at(seed_rows, idx, n_docs),
            read_rows=_doc_mask_at(read_rows, idx, n_docs),
            skip_first=eff_skip,
            drop_last=drop_last,
            rules=rules,
            inject_resid=doc_inj,
            embeds=doc_emb,
            fp8=use_fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
            _rw_acc=rw_acc,
        )

    sh: dict[str, list[float]] = {
        "S_mid": acc_s.split_half("mid"),
        "S_out": acc_s.split_half("out"),
        "R_mid": acc_r.split_half("mid"),
        "R_in": acc_r.split_half("in"),
        "cov_in": acc_cov.split_half("in"),
        "cov_mid": acc_cov.split_half("mid"),
    }
    if "out" in r_targets:
        sh["R_out"] = acc_r.split_half("out")
    elif r_layers > 1:
        sh["R_out"] = sh["R_in"][1:]
    if "attn" in r_targets:
        sh["R_attn"] = acc_r.split_half("attn")
    if acc_r_hess is not None:
        for ht in r_hess_layers:
            sh[f"HR_{ht}_out"] = acc_r_hess.split_half(ht, "out")
            sh[f"HR_{ht}_in"] = acc_r_hess.split_half(ht, "in")
        if not is_bar and r_layers > 1:
            sh["HR_out_out"] = sh["HR_in_out"][1:]
            sh["HR_out_in"] = sh["HR_in_in"][1:]
    if acc_s_hess is not None:
        for ht in s_hess_layers:
            sh[f"HS_{ht}_out"] = acc_s_hess.split_half(ht, "out")
            sh[f"HS_{ht}_in"] = acc_s_hess.split_half(ht, "in")

    P: torch.Tensor | None = None
    probe_scale = 1.0
    if is_probed and probes is not None:
        probe_scale = float(d) / float(probes.shape[0])
        P = probes.to(device=acc_dev, dtype=acc_dt)

    S_mid = acc_s._pop_mean("mid")
    if P is not None:
        S_mid = (S_mid @ P).mul_(probe_scale)
    S_out = acc_s._pop_mean("out")
    if P is not None:
        S_out = (S_out @ P).mul_(probe_scale)
    del acc_s

    def _pad_r(raw: torch.Tensor | None) -> torch.Tensor:
        if raw is not None and int(raw.shape[0]) == L:
            return raw
        out = torch.empty(L, d, d, device=acc_dev, dtype=acc_dt)
        n_raw = 0 if raw is None else int(raw.shape[0])
        if raw is not None and n_raw > 0:
            out[:n_raw].copy_(raw)
        if n_raw < L:
            out[n_raw:].copy_(torch.eye(d, device=acc_dev, dtype=acc_dt))
        return out

    R_mid_raw = acc_r._pop_mean("mid")
    if P is not None:
        R_mid_raw = (P.T @ R_mid_raw).mul_(probe_scale)
    R_mid = _pad_r(R_mid_raw)
    del R_mid_raw

    R_in_raw = acc_r._pop_mean("in")
    if P is not None:
        R_in_raw = (P.T @ R_in_raw).mul_(probe_scale)
    if is_bar:
        R_in = _pad_r(R_in_raw)
        R_out_raw = acc_r._pop_mean("out")
        if P is not None:
            R_out_raw = (P.T @ R_out_raw).mul_(probe_scale)
        R_out = _pad_r(R_out_raw)
        del R_out_raw
    else:
        R_out = _pad_r(R_in_raw[1:] if r_layers > 1 else None)
        R_in = R_in_raw[:1].clone()
    del R_in_raw

    R_attn: torch.Tensor | None = acc_r._pop_mean("attn") if "attn" in r_targets else None
    if R_attn is not None and P is not None:
        R_attn = (P.T @ R_attn).mul_(probe_scale)
    del acc_r

    def _pad_h(raw: torch.Tensor | None, d0: int = d, d1: int = d) -> torch.Tensor:
        if raw is not None and int(raw.shape[0]) == L:
            return raw
        out = torch.zeros(L, d0, d1, device=acc_dev, dtype=acc_dt)
        n_raw = 0 if raw is None else int(raw.shape[0])
        if raw is not None and n_raw > 0:
            out[:n_raw].copy_(raw)
        return out

    if acc_r_hess is not None and sum(acc_r_hess.weights) > 0.0:
        HR_mid_out = _pad_h(acc_r_hess._pop_mean("mid", "out"))
        HR_mid_in = _pad_h(acc_r_hess._pop_mean("mid", "in"))
        if is_bar:
            HR_out_out = _pad_h(acc_r_hess._pop_mean("out", "out"))
            HR_out_in = _pad_h(acc_r_hess._pop_mean("out", "in"))
            HR_in_out: torch.Tensor | None = _pad_h(acc_r_hess._pop_mean("in", "out"))
            HR_in_in: torch.Tensor | None = _pad_h(acc_r_hess._pop_mean("in", "in"))
            HR_attn_out: torch.Tensor | None = _pad_h(acc_r_hess._pop_mean("attn", "out"))
            HR_attn_in: torch.Tensor | None = _pad_h(acc_r_hess._pop_mean("attn", "in"))
        else:
            hr_in_o = acc_r_hess._pop_mean("in", "out")
            HR_out_out = _pad_h(hr_in_o[1:] if r_layers > 1 else None)
            HR_in_out = hr_in_o[:1].clone()
            del hr_in_o
            hr_in_i = acc_r_hess._pop_mean("in", "in")
            HR_out_in = _pad_h(hr_in_i[1:] if r_layers > 1 else None)
            HR_in_in = hr_in_i[:1].clone()
            del hr_in_i
            HR_attn_out = None
            HR_attn_in = None
    else:
        HR_mid_out = _pad_h(None)
        HR_mid_in = _pad_h(None)
        HR_out_out = _pad_h(None)
        HR_out_in = _pad_h(None)
        HR_in_out = _pad_h(None) if is_bar else torch.zeros(1, d, d, device=acc_dev, dtype=acc_dt)
        HR_in_in = _pad_h(None) if is_bar else torch.zeros(1, d, d, device=acc_dev, dtype=acc_dt)
        HR_attn_out = _pad_h(None) if is_bar else None
        HR_attn_in = _pad_h(None) if is_bar else None
    del acc_r_hess

    d_s_in_eff = d if is_probed else d_s_in
    if acc_s_hess is not None and sum(acc_s_hess.weights) > 0.0:
        HS_mid_out = _pad_h(acc_s_hess._pop_mean("mid", "out"))
        HS_mid_in = _pad_h(acc_s_hess._pop_mean("mid", "in"))
        HS_out_out = _pad_h(acc_s_hess._pop_mean("out", "out"))
        HS_out_in = _pad_h(acc_s_hess._pop_mean("out", "in"))
    else:
        HS_mid_out = _pad_h(None, d, d)
        HS_mid_in = _pad_h(None, d_s_in_eff, d_s_in_eff)
        HS_out_out = _pad_h(None, d, d)
        HS_out_in = _pad_h(None, d_s_in_eff, d_s_in_eff)
    del acc_s_hess

    cov_in = acc_cov.cov(points=("in",))["in"]
    acc_cov.sums.pop("in", None)
    acc_cov.sums.pop("in_xx", None)
    cov_mid = acc_cov.cov(points=("mid",))["mid"]
    del acc_cov

    gamma_in, gamma_mid, fnw, fn_centred = _extract_norm_gammas(
        spec, acc_dev, acc_dt, layers=offload_layers
    )

    mean_attn_rw: list[torch.Tensor | None] = []
    mean_mlp_rw: list[torch.Tensor | None] = []
    mean_readout_rw: torch.Tensor | None = None
    if rw_acc is not None:
        mean_attn_rw, mean_mlp_rw, mean_readout_rw = rw_acc.finish(acc_dev)

    return RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        HR_mid_out=HR_mid_out,
        HR_mid_in=HR_mid_in,
        HR_out_out=HR_out_out,
        HR_out_in=HR_out_in,
        HS_mid_out=HS_mid_out,
        HS_mid_in=HS_mid_in,
        HS_out_out=HS_out_out,
        HS_out_in=HS_out_in,
        R_in=R_in,
        R_attn=R_attn,
        HR_in_out=HR_in_out,
        HR_in_in=HR_in_in,
        HR_attn_out=HR_attn_out,
        HR_attn_in=HR_attn_in,
        gamma_in=gamma_in,
        gamma_mid=gamma_mid,
        basis=_safe_to(basis.detach(), acc_dev, acc_dt) if basis is not None else None,
        final_norm_weight=fnw,
        final_norm_centred=fn_centred,
        is_bar=is_bar,
        is_probed=is_probed,
        r_target_layer=r_target_layer,
        split_half=sh,
        mean_attn_rw=mean_attn_rw,
        mean_mlp_rw=mean_mlp_rw,
        mean_readout_rw=mean_readout_rw,
    )


__all__ = [
    "BAR_TARGETS",
    "DIM_BATCH",
    "SKIP_FIRST",
    "TARGETS",
    "Accumulator",
    "AsyncZeroRowsError",
    "CompileSteps",
    "DocWeighting",
    "fit_rs_lenses",
    "input_reads_doc",
    "joint_doc",
    "offload",
    "prefetch",
    "r_lens_doc",
    "resident",
    "s_lens_doc",
    "target_layers",
]
