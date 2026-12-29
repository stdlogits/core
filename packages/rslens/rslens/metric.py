"""Full-covariance SPD residual metrics, zero-tuning dual R/S polar converters, and split-half accumulators.

Every layer reads the residual through an RMSNorm ``y = gamma * x / rms(x)`` (or LayerNorm,
which centres ``x`` first). Given the full covariance ``Sigma = Cov(x / rms(x))`` at a norm's
input and the norm's scale ``gamma``, the covariance in the unit-free norm frame is
``Sigma_y = D_{|gamma|} Sigma D_{|gamma|}``. Mapping its matrix square root back to the residual
yields the SPD residual metric:

    S = D_{|gamma|}^{-1} (D_{|gamma|} Sigma D_{|gamma|})^{1/2} D_{|gamma|}^{-1}

which is strictly covariant under per-coordinate rescalings ``x -> K x, gamma -> K^{-1} gamma``
(``S -> K S K``).

For cross-handed dual lens reads (zero ``floor_frac`` constants):
- ``polar_matrix(K, gram, sigma_out)`` computes ``(K Gamma_E K^T + nu_bar_S * I)^{-1/2}``
  normalized to unit mean diagonal, where ``nu_bar_S = (alpha_E / d) * tr(sigma_out^+)``
  and ``alpha_E = tr(K Gamma_E K^T) / tr(K K^T)`` (strictly orthogonal-frame equivariant).
- ``read_metric_matrix(J, S, gram, sigma_in)`` computes ``G = L (L^T Q L + nu_bar_R * I)^{-1/2} L^T``
  where ``L L^T = S``, ``Q = J^T Gamma_U J``, ``nu_bar_R = (alpha_U / d) * tr((L^T sigma_in L)^+)``,
  and ``alpha_U = tr(L^T Q L) / tr(L^T J^T J L)`` (strictly coordinate-scale covariant,
  normalized to unit median diagonal).
"""

from __future__ import annotations

import warnings
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from relp._device import f64_device, no_tf32, promote_work_dtype
from relp.layers import CovCallback

from rslens.hessian import _eigvalsh_fast, _safe_to, condition_trace_floor

TINY: float = 1e-12
COV_FLOOR: float = 1e-4
_W_CACHE_MAX: int = 4
_GPU_STAGE_MAX_BYTES: int = 256 << 20


def _eigh_device(ref_device: torch.device, device: torch.device | str | None = None) -> torch.device:
    """Resolve FP64 eigendecomposition device: honor explicit ``device``, else ``f64_device(ref_device)``."""
    return f64_device(ref_device if device is None else device)


def _out_dtype(dtype: torch.dtype, device: torch.device) -> torch.dtype:
    """Preserve FP64 on CPU/CUDA when input is FP64; otherwise return FP32."""
    if dtype == torch.float64 and device.type != "mps":
        return torch.float64
    return torch.float32


class _SumsAsyncRing:
    """2-slot pinned host staging ring for non-blocking GPU->CPU accumulation in :class:`Sums`."""

    def __init__(self, dev: torch.device, d: int, dtype: torch.dtype) -> None:
        self.key = (dev, int(d), dtype)
        self.dev = dev
        self.dtype = dtype
        self.stream = torch.cuda.Stream(device=dev)
        self.slots: list[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, torch.cuda.Event]] = []
        self.pending: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, bool] | None
        ] = []
        with torch.inference_mode(False):
            for _ in range(2):
                pv = torch.empty(d, dtype=dtype, device="cpu", pin_memory=True)
                pxx = torch.empty(d, d, dtype=dtype, device="cpu", pin_memory=True)
                self.slots.append((pv, pxx, torch.cuda.Event(), torch.cuda.Event()))
                self.pending.append(None)
        self.next_slot = 0

    def drain_slot(self, slot: int, *, accumulate: bool = True) -> None:
        pend = self.pending[slot]
        if pend is None:
            return
        dst_v, dst_xx, _keep_v, _keep_xx, is_staged, overwrite = pend
        pv, pxx, _ready_ev, done_ev = self.slots[slot]
        done_ev.synchronize()
        self.pending[slot] = None
        if accumulate or not is_staged:
            if overwrite:
                dst_v.copy_(pv)
                dst_xx.copy_(pxx)
            else:
                dst_v.add_(pv)
                dst_xx.add_(pxx)

    def flush(self, *, accumulate: bool = True) -> None:
        n_slots = len(self.pending)
        for offset in range(n_slots):
            self.drain_slot((self.next_slot + offset) % n_slots, accumulate=accumulate)

    def enqueue(
        self,
        v_sum: torch.Tensor,
        xx: torch.Tensor,
        dst_v: torch.Tensor,
        dst_xx: torch.Tensor,
        *,
        staged: bool = False,
        overwrite: bool = False,
    ) -> None:
        slot = self.next_slot
        self.next_slot = (slot + 1) % len(self.slots)
        self.drain_slot(slot, accumulate=True)
        pv, pxx, ready_ev, done_ev = self.slots[slot]
        sv = v_sum.detach().to(dtype=self.dtype).contiguous()
        sxx = xx.detach().to(dtype=self.dtype).contiguous()
        ready_ev.record(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready_ev)
            sv.record_stream(self.stream)
            sxx.record_stream(self.stream)
            pv.copy_(sv, non_blocking=True)
            pxx.copy_(sxx, non_blocking=True)
            done_ev.record(self.stream)
        self.pending[slot] = (dst_v, dst_xx, sv, sxx, staged, overwrite)


class _DocStageSlab:
    """Persistent reusable per-document staging slab avoiding repeated allocation and zero-page faults."""

    def __init__(self, n_layers: int, d: int, device: torch.device, dtype: torch.dtype) -> None:
        self.device = device
        self.dtype = dtype
        with torch.inference_mode(False):
            self.v_in = torch.empty(n_layers + 1, d, device=device, dtype=dtype)
            self.xx_in = torch.empty(n_layers + 1, d, d, device=device, dtype=dtype)
            self.v_mid = torch.empty(n_layers, d, device=device, dtype=dtype)
            self.xx_mid = torch.empty(n_layers, d, d, device=device, dtype=dtype)
        self.active_half: int | None = None
        self.touched: set[tuple[str, int]] = set()

    def slot(self, point: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        if point == "in":
            return self.v_in[layer], self.xx_in[layer]
        if point == "mid":
            return self.v_mid[layer], self.xx_mid[layer]
        raise KeyError(f"Unknown Sums point {point!r}")

    def reset(self) -> None:
        self.touched.clear()
        self.active_half = None


class Sums:
    """Even/odd split-half accumulator of ``v = x / rms(x)`` and ``v^T v`` at ``in`` and ``mid``.

    Points:
    - ``in``: ``[L + 1, d, d]`` — layer ``l``'s input norm (``in[L]`` is the final norm's input).
    - ``mid``: ``[L, d, d]`` — layer ``l``'s MLP input norm.
    """

    def __init__(
        self,
        n_layers: int,
        d: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        dev = torch.device(device)
        if dtype == torch.float64 and dev.type == "mps":
            dtype = torch.float32
        self.n_layers = int(n_layers)
        self.d = int(d)
        self.sums: dict[str, torch.Tensor] = {
            "in": torch.zeros(2, self.n_layers + 1, self.d, device=dev, dtype=dtype),
            "in_xx": torch.zeros(2, self.n_layers + 1, self.d, self.d, device=dev, dtype=dtype),
            "mid": torch.zeros(2, self.n_layers, self.d, device=dev, dtype=dtype),
            "mid_xx": torch.zeros(2, self.n_layers, self.d, self.d, device=dev, dtype=dtype),
            "n": torch.zeros(2, device=dev, dtype=torch.float64 if dev.type != "mps" else torch.float32),
        }
        self.n_docs: list[int] = [0, 0]
        self._async_ring: _SumsAsyncRing | None = None
        self._mps_unstaged: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._mps_staged_doc: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._stage_slab: _DocStageSlab | None = None
        self._doc_staged_overflow: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._pending_counts: list[tuple[int, int, int]] = []

    def _get_stage_slab(self) -> _DocStageSlab:
        slab = getattr(self, "_stage_slab", None)
        if slab is not None:
            return slab
        dst = self.sums["in"]
        dev = dst.device
        dt = dst.dtype
        est_doc_bytes = (2 * self.n_layers + 1) * self.d * self.d * dst.element_size()
        slab_dev = dev if (dev.type == "cpu" or est_doc_bytes <= _GPU_STAGE_MAX_BYTES) else torch.device("cpu")
        slab = _DocStageSlab(self.n_layers, self.d, slab_dev, dt)
        self._stage_slab = slab
        return slab

    def _stage_write(
        self,
        point: str,
        half: int,
        layer: int,
        v_sum: torch.Tensor,
        xx: torch.Tensor,
    ) -> None:
        slab = self._get_stage_slab()
        v_t = _safe_to(v_sum, slab.device, slab.dtype)
        xx_t = _safe_to(xx, slab.device, slab.dtype)
        if slab.active_half is None or slab.active_half == half:
            slab.active_half = half
            slot_key = (point, layer)
            dst_v, dst_xx = slab.slot(point, layer)
            if slot_key not in slab.touched:
                dst_v.copy_(v_t)
                dst_xx.copy_(xx_t)
                slab.touched.add(slot_key)
            else:
                dst_v.add_(v_t)
                dst_xx.add_(xx_t)
            return
        overflow = getattr(self, "_doc_staged_overflow", None)
        if overflow is None:
            overflow = {}
            self._doc_staged_overflow = overflow
        key = (point, half, layer)
        prev = overflow.get(key)
        if prev is None:
            with torch.inference_mode(False), torch.no_grad():
                overflow[key] = (v_t.clone(), xx_t.clone())
        else:
            prev[0].add_(v_t)
            prev[1].add_(xx_t)

    def _flush_mps_bucket(
        self,
        bucket: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] | None,
        *,
        accumulate: bool,
        into_stage: bool,
    ) -> None:
        if not bucket:
            return
        if accumulate:
            keys = list(bucket.keys())
            vs_cpu = torch.stack([bucket[k][0] for k in keys], dim=0).to("cpu")
            xxs_cpu = torch.stack([bucket[k][1] for k in keys], dim=0).to("cpu")
            for i, key in enumerate(keys):
                point, half, layer = key
                dst_v = self.sums[point]
                dst_xx = self.sums[point + "_xx"]
                v_c = vs_cpu[i].to(dtype=dst_v.dtype)
                xx_c = xxs_cpu[i].to(dtype=dst_xx.dtype)
                if into_stage:
                    self._stage_write(point, half, layer, v_c, xx_c)
                else:
                    dst_v[half, layer].add_(v_c)
                    dst_xx[half, layer].add_(xx_c)
        bucket.clear()

    def flush(self, *, accumulate: bool = True) -> None:
        """Drain any pending async GPU->CPU, MPS-batched, or transactional per-doc transfers."""
        ring = getattr(self, "_async_ring", None)
        if ring is not None:
            ring.flush(accumulate=accumulate)
        if accumulate:
            self._flush_mps_bucket(getattr(self, "_mps_unstaged", None), accumulate=True, into_stage=False)
        self._flush_mps_bucket(getattr(self, "_mps_staged_doc", None), accumulate=accumulate, into_stage=False)
        slab = getattr(self, "_stage_slab", None)
        if slab is not None and slab.touched:
            if accumulate and slab.active_half is not None:
                half = slab.active_half
                for point, layer in slab.touched:
                    dst_v = self.sums[point]
                    dst_xx = self.sums[point + "_xx"]
                    v_s, xx_s = slab.slot(point, layer)
                    dst_v[half, layer].add_(_safe_to(v_s, dst_v.device, dst_v.dtype))
                    dst_xx[half, layer].add_(_safe_to(xx_s, dst_xx.device, dst_xx.dtype))
            slab.reset()
        overflow = getattr(self, "_doc_staged_overflow", None)
        if overflow:
            if accumulate:
                for (point, half, layer), (v_c, xx_c) in overflow.items():
                    dst_v = self.sums[point]
                    dst_xx = self.sums[point + "_xx"]
                    dst_v[half, layer].add_(_safe_to(v_c, dst_v.device, dst_v.dtype))
                    dst_xx[half, layer].add_(_safe_to(xx_c, dst_xx.device, dst_xx.dtype))
            overflow.clear()
        pending_counts = getattr(self, "_pending_counts", None)
        if pending_counts:
            if accumulate:
                for half, n_positions, n_docs in pending_counts:
                    self.record_count(half, n_positions, n_docs=n_docs)
            pending_counts.clear()

    def state(
        self,
        device: torch.device | str | None = None,
        *,
        clone: bool = False,
    ) -> dict[str, Any]:
        """Return a plain dict snapshot suitable for serialization.

        When ``device`` is provided (e.g. ``device="cpu"``), tensors are copied directly to that
        device without an intermediate same-device ``.clone()`` (0 bytes extra GPU VRAM).
        When ``device is None``, returns detached views unless ``clone=True``.
        """
        self.flush(accumulate=True)
        if device is not None:
            dev = torch.device(device)
            sums = {k: _safe_to(v.detach(), dev, copy=True) for k, v in self.sums.items()}
        elif clone:
            sums = {k: v.detach().clone() for k, v in self.sums.items()}
        else:
            sums = {k: v.detach() for k, v in self.sums.items()}
        return {"sums": sums, "n_docs": list(self.n_docs)}

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        device: torch.device | str | None = "cpu",
        *,
        clone: bool = False,
    ) -> Sums:
        """Restore a :class:`Sums` accumulator from :meth:`state`."""
        dev = None if device is None else torch.device(device)
        self = cls.__new__(cls)
        raw_sums: Mapping[str, torch.Tensor] = state["sums"]
        self.sums = {}
        for k, v in raw_sums.items():
            if dev is None:
                self.sums[k] = v.detach().clone() if clone else v.detach()
            elif dev.type == "mps" and v.dtype == torch.float64:
                self.sums[k] = v.detach().float().to(dev)
            else:
                self.sums[k] = v.detach().to(device=dev, copy=clone)
        self.n_docs = [int(x) for x in state["n_docs"]]
        self.n_layers = int(self.sums["mid"].shape[1])
        self.d = int(self.sums["mid"].shape[2])
        self._async_ring = None
        self._mps_unstaged = {}
        self._mps_staged_doc = {}
        self._stage_slab = None
        self._doc_staged_overflow = {}
        self._pending_counts = []
        return self

    def merge(self, other: Sums) -> Sums:
        """Merge ``other`` into ``self`` in place and return ``self``."""
        self.flush(accumulate=True)
        other.flush(accumulate=True)
        for k, v in other.sums.items():
            dst = self.sums[k]
            dst.add_(_safe_to(v, dst.device, dst.dtype))
        for h in (0, 1):
            self.n_docs[h] += other.n_docs[h]
        return self

    def record_count(self, half: int, n_positions: int, n_docs: int = 1) -> None:
        """Record ``n_positions`` valid positions (and ``n_docs`` documents) for split ``half``."""
        self.sums["n"][half] += float(n_positions)
        self.n_docs[half] += int(n_docs)

    def add(
        self,
        point: str,
        layer: int,
        x: torch.Tensor,
        half: int,
        centre: bool = False,
        *,
        staged: bool = False,
    ) -> None:
        """Accumulate normalized residual rows ``x`` ``[..., d]`` at ``(point, layer)`` into ``half``."""
        dst = self.sums[point]
        dev = dst.device
        dt = dst.dtype
        work = torch.float64 if (x.dtype == torch.float64 and x.device.type != "mps") else torch.float32
        v = x.detach().reshape(-1, self.d).to(work)
        if v.shape[0] == 0:
            return
        if centre:
            v = v - v.mean(dim=-1, keepdim=True)
        v = v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True).clamp_min(TINY))
        v_sum = v.sum(dim=0)
        with no_tf32():
            xx = v.T @ v
        key = (point, int(half), int(layer))
        if x.device.type == "mps" and dev.type == "cpu":
            attr = "_mps_staged_doc" if staged else "_mps_unstaged"
            bucket = getattr(self, attr, None)
            if bucket is None:
                bucket = {}
                setattr(self, attr, bucket)
            prev = bucket.get(key)
            if prev is None:
                if v_sum.is_inference() or xx.is_inference():
                    with torch.inference_mode(False), torch.no_grad():
                        bucket[key] = (v_sum.clone(), xx.clone())
                else:
                    bucket[key] = (v_sum, xx)
            else:
                prev[0].add_(v_sum)
                prev[1].add_(xx)
            # Bound MPS staging memory (~512 MiB); flush batched chunk if large.
            if len(bucket) * self.d * self.d * 4 >= (512 << 20):
                self._flush_mps_bucket(bucket, accumulate=True, into_stage=staged)
            return
        if staged:
            slab = self._get_stage_slab()
            if x.device.type == "cuda" and slab.device.type == "cpu":
                r_key = (x.device, self.d, dt)
                ring = getattr(self, "_async_ring", None)
                if ring is None or ring.key != r_key:
                    if ring is not None:
                        ring.flush(accumulate=True)
                    ring = _SumsAsyncRing(x.device, self.d, dt)
                    self._async_ring = ring
                ihalf = int(half)
                ilayer = int(layer)
                if slab.active_half is None or slab.active_half == ihalf:
                    slab.active_half = ihalf
                    slot_key = (point, ilayer)
                    dst_v, dst_xx = slab.slot(point, ilayer)
                    overwrite = slot_key not in slab.touched
                    slab.touched.add(slot_key)
                    ring.enqueue(v_sum, xx, dst_v, dst_xx, staged=True, overwrite=overwrite)
                    return
                overflow = getattr(self, "_doc_staged_overflow", None)
                if overflow is None:
                    overflow = {}
                    self._doc_staged_overflow = overflow
                pair = overflow.get(key)
                if pair is None:
                    with torch.inference_mode(False):
                        pair = (
                            torch.empty(self.d, device=slab.device, dtype=dt),
                            torch.empty(self.d, self.d, device=slab.device, dtype=dt),
                        )
                    overflow[key] = pair
                    overwrite = True
                else:
                    overwrite = False
                ring.enqueue(v_sum, xx, pair[0], pair[1], staged=True, overwrite=overwrite)
                return
            self._stage_write(point, int(half), int(layer), v_sum, xx)
            return
        if x.device.type == "cuda" and dev.type == "cpu":
            r_key = (x.device, self.d, dt)
            ring = getattr(self, "_async_ring", None)
            if ring is None or ring.key != r_key:
                if ring is not None:
                    ring.flush(accumulate=True)
                ring = _SumsAsyncRing(x.device, self.d, dt)
                self._async_ring = ring
            ring.enqueue(
                v_sum,
                xx,
                self.sums[point][half, layer],
                self.sums[point + "_xx"][half, layer],
                staged=False,
                overwrite=False,
            )
            return
        self.sums[point][half, layer].add_(_safe_to(v_sum, dev, dt))
        self.sums[point + "_xx"][half, layer].add_(_safe_to(xx, dev, dt))

    def cov_callback(self, half: int, *, staged: bool = False) -> CovCallback:
        """Create a :data:`relp.layers.CovCallback` fused into ``relp.linearize`` for one document.

        When ``staged=True``, sums and document/position counts are staged and only committed on
        :meth:`flush(accumulate=True)` (discarded on :meth:`flush(accumulate=False)`).
        """
        counted = False

        def _cb(point: str, layer: int, x: torch.Tensor, centre: bool) -> None:
            nonlocal counted
            if x.numel() == 0:
                return
            self.add(point, layer, x, half, centre=centre, staged=staged)
            if not counted:
                n_pos = int(x.reshape(-1, self.d).shape[0])
                if staged:
                    pending = getattr(self, "_pending_counts", None)
                    if pending is None:
                        pending = []
                        self._pending_counts = pending
                    pending.append((half, n_pos, 1))
                else:
                    self.record_count(half, n_pos, n_docs=1)
                counted = True

        return _cb

    def cov(
        self,
        halves: Sequence[int] = (0, 1),
        points: Sequence[str] = ("in", "mid"),
    ) -> dict[str, torch.Tensor]:
        """Compute centred residual covariances ``{"in": [L+1, d, d], "mid": [L, d, d]}`` layer by layer in FP64."""
        self.flush(accumulate=True)
        h_list = list(halves)
        n = float(self.sums["n"][h_list].sum().item())
        out: dict[str, torch.Tensor] = {}
        for p in points:
            src_m = self.sums[p]
            src_xx = self.sums[p + "_xx"]
            work = f64_device(src_m.device)
            out_dt = _out_dtype(src_m.dtype, src_m.device)
            L, d = int(src_m.shape[1]), int(src_m.shape[2])
            res = torch.empty(L, d, d, dtype=out_dt, device=src_m.device)
            if n <= 0.0:
                res.fill_(float("nan"))
                out[p] = res
                continue
            for l in range(L):
                m = src_m[h_list, l].to(work).double().sum(dim=0) / n
                xx = src_xx[h_list, l].to(work).double().sum(dim=0) / n
                c_mat = xx - torch.outer(m, m)
                res[l] = (0.5 * (c_mat + c_mat.T)).to(device=src_m.device, dtype=out_dt)
            out[p] = res
        return out

    def sigma(self, halves: Sequence[int] = (0, 1)) -> dict[str, torch.Tensor]:
        """Per-coordinate residual standard deviation ``{"in": [L+1, d], "mid": [L, d]}``."""
        c = self.cov(halves)
        return {p: c[p].diagonal(dim1=-2, dim2=-1).clamp_min(0.0).sqrt() for p in ("in", "mid")}

    def split_half(self, point: str) -> list[float]:
        """Per layer, ``||C_even - C_odd||_F / ||C||_F`` computed layer by layer in FP64."""
        self.flush(accumulate=True)
        n0 = float(self.sums["n"][0].item())
        n1 = float(self.sums["n"][1].item())
        src_m = self.sums[point]
        src_xx = self.sums[f"{point}_xx"]
        L = int(src_m.shape[1])
        if L == 0:
            return []
        if not (n0 > 0.0 and n1 > 0.0):
            return [float("nan")] * L
        work = f64_device(src_m.device)
        n = n0 + n1
        ratios: list[torch.Tensor] = []
        for l in range(L):
            s_m0 = _safe_to(src_m[0, l], work, torch.float64)
            s_m1 = _safe_to(src_m[1, l], work, torch.float64)
            s_xx0 = _safe_to(src_xx[0, l], work, torch.float64)
            s_xx1 = _safe_to(src_xx[1, l], work, torch.float64)
            m0 = s_m0 / n0
            m1 = s_m1 / n1
            mm = (s_m0 + s_m1) / n
            c0 = s_xx0 / n0 - torch.outer(m0, m0)
            c1 = s_xx1 / n1 - torch.outer(m1, m1)
            cm = (s_xx0 + s_xx1) / n - torch.outer(mm, mm)
            c0 = 0.5 * (c0 + c0.T)
            c1 = 0.5 * (c1 + c1.T)
            cm = 0.5 * (cm + cm.T)
            ratios.append((c0 - c1).norm() / cm.norm().clamp_min(TINY))
        return [float(x) for x in torch.stack(ratios).cpu().tolist()]


@torch.no_grad()
def from_cov(
    cov: torch.Tensor,
    gamma: torch.Tensor | None = None,
    *,
    floor_frac: float = COV_FLOOR,
    device: torch.device | str | None = None,
    out_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(S, L, L_inv)`` from full residual covariance ``cov`` ``[d, d]`` and optional norm weight ``gamma`` ``[d]``.

    Computes ``S = D_{|gamma|}^{-1} (D_{|gamma|} Sigma D_{|gamma|})^{1/2} D_{|gamma|}^{-1}``
    (reducing cleanly to ``Sigma^{1/2}`` when ``gamma is None``), with invertible factor ``L``
    (``L @ L.T == S``) and ``L_inv`` (``L_inv @ L == I``, ``L_inv.T @ L_inv == S^{-1}``).
    Eigendecomposition runs in FP64 in the unit-free norm frame.
    """
    ref_dev = cov.device if out_device is None else torch.device(out_device)
    out_dt = _out_dtype(cov.dtype, ref_dev)
    d = int(cov.shape[0])
    work = _eigh_device(cov.device, device)
    cov_d = _safe_to(cov.detach(), work, torch.float64)
    cov_d = 0.5 * (cov_d + cov_d.T)

    if gamma is None:
        gd = torch.ones(d, device=work, dtype=torch.float64)
        inv_g = gd
        sig_y = cov_d
    else:
        g_abs = _safe_to(gamma.detach(), work, torch.float64).abs()
        floor_g = (1e-6 * g_abs.median()).clamp_min(TINY)
        gd = g_abs.clamp_min(floor_g)
        inv_g = 1.0 / gd
        sig_y = gd[:, None] * cov_d * gd[None, :]
        del cov_d
        sig_y = 0.5 * (sig_y + sig_y.T)

    lam, U = torch.linalg.eigh(sig_y)
    del sig_y
    lam = lam.clamp_min(0.0)
    fl = (lam.mean() * float(floor_frac)).clamp_min(TINY)
    lam_f = lam + fl

    S = (U * lam_f.sqrt()) @ U.T
    S.mul_(inv_g[:, None]).mul_(inv_g[None, :])
    S = 0.5 * (S + S.T)
    S_out = _safe_to(S, ref_dev, out_dt)
    del S

    L = inv_g[:, None] * (U * lam_f.pow(0.25))
    L_out = _safe_to(L, ref_dev, out_dt)
    del L

    L_inv = (lam_f.pow(-0.25)[:, None] * U.T) * gd[None, :]
    del U, lam, lam_f
    L_inv_out = _safe_to(L_inv, ref_dev, out_dt)
    del L_inv
    _set_metric_pack(S_out, L_out, L_inv_out)
    return S_out, L_out, L_inv_out


def _get_metric_pack(s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    if s2.is_inference():
        return None
    pack: tuple[int, torch.Tensor, torch.Tensor] | None = getattr(s2, "_metric_pack", None)
    if pack is not None and pack[0] == int(s2._version):
        return pack[1], pack[2]
    return None


def _set_metric_pack(s2: torch.Tensor, L: torch.Tensor, L_inv: torch.Tensor) -> None:
    if s2.is_inference() or L.is_inference() or L_inv.is_inference():
        return
    setattr(s2, "_metric_pack", (int(s2._version), L, L_inv))


@torch.no_grad()
def unpack_metric(
    s2: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(L, L_inv)`` satisfying ``L @ L.T == s2`` and ``L_inv @ L == I``."""
    dev = s2.device
    out_dt = _out_dtype(s2.dtype, dev)
    pack = _get_metric_pack(s2)
    if pack is not None and pack[0].device == dev and pack[0].dtype == out_dt:
        return pack
    work = _eigh_device(dev, device)
    with torch.inference_mode(False), torch.no_grad():
        sd = _safe_to(s2.detach(), work, torch.float64)
        sd = 0.5 * (sd + sd.T)
        diag = sd.diagonal().clamp_min(TINY).sqrt()
        corr = sd / (diag[:, None] * diag[None, :])
        lam, U = torch.linalg.eigh(0.5 * (corr + corr.T))
        lam_f = lam.clamp_min(TINY)
        L = _safe_to(diag[:, None] * (U * lam_f.sqrt()), dev, out_dt)
        L_inv = _safe_to((lam_f.rsqrt()[:, None] * U.T) / diag[None, :], dev, out_dt)
    _set_metric_pack(s2, L, L_inv)
    return L, L_inv


def move_metric(s2: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Move a metric tensor ``s2`` and any cached ``(L, L_inv)`` factors to ``device``."""
    dev = torch.device(device)
    out = _safe_to(s2, dev)
    pack = _get_metric_pack(s2)
    if pack is not None and not out.is_inference():
        with torch.inference_mode(False), torch.no_grad():
            L_mv = _safe_to(pack[0], dev)
            L_inv_mv = _safe_to(pack[1], dev)
        _set_metric_pack(out, L_mv, L_inv_mv)
    return out


def vector(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Map covectors ``[..., d]`` to vectors via ``c @ S``."""
    return c @ _safe_to(s2, c.device, c.dtype)


def covector(v: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Map vectors ``[..., d]`` to covectors via ``v @ S^{-1}``."""
    _, L_inv = unpack_metric(s2)
    li = _safe_to(L_inv, v.device, v.dtype)
    return (v @ li.T) @ li


def whiten_cov(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Whiten covectors ``[..., d]`` by ``L`` (``L @ L.T == S``)."""
    L, _ = unpack_metric(s2)
    return c @ _safe_to(L, c.device, c.dtype)


def whiten_vec(v: torch.Tensor, s2: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Whiten vectors along ``dim`` by ``L_inv`` (``L_inv.T @ L_inv == S^{-1}``)."""
    d_ax = dim if dim >= 0 else v.dim() + dim
    _, L_inv = unpack_metric(s2)
    li = _safe_to(L_inv, v.device, v.dtype)
    if d_ax == v.dim() - 1:
        return v @ li.T
    return (v.transpose(d_ax, -1) @ li.T).transpose(d_ax, -1)


def cov_norm(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[..., 1]``: covector length ``sqrt(c S c^T)``."""
    return whiten_cov(c, s2).norm(dim=-1, keepdim=True)


def vec_norm(v: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[..., 1]``: vector length ``sqrt(v S^{-1} v^T)``."""
    return whiten_vec(v, s2).norm(dim=-1, keepdim=True)


def to_vector(c: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Map covectors ``[..., d]`` to unit vectors via ``read_metric_matrix`` ``G``; zero rows stay zero."""
    v = c @ _safe_to(G, c.device, c.dtype)
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)


@torch.no_grad()
def polar_matrix(
    K: torch.Tensor,
    gram: torch.Tensor,
    sigma_out: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    out_device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[d, d]`` zero-tuning embedding-Gram polar whitener ``(K Gamma_E K^T + nu_bar_S * I)^{-1/2}``.

    ``nu_bar_S = (alpha_E / d) * tr(sigma_out^+)`` with ``alpha_E = tr(K Gamma_E K^T) / tr(K K^T)``,
    normalized to unit mean diagonal. Strictly orthogonal-frame equivariant
    (``K -> Q K, sigma_out -> Q sigma_out Q^T`` maps ``P -> Q P Q^T``).
    """
    ref_dev = K.device if out_device is None else torch.device(out_device)
    out_dt = _out_dtype(K.dtype, ref_dev)
    work = _eigh_device(K.device, device)

    kd = _safe_to(K.detach(), work, torch.float64)
    gE = _safe_to(gram.detach(), work, torch.float64)
    P = (kd @ gE) @ kd.T
    del gE
    P = 0.5 * (P + P.T)

    tr_kk_t = kd.pow(2).sum()
    del kd
    tr_p_t = P.diagonal().sum()
    sig_d = _safe_to(sigma_out.detach(), work, torch.float64)
    has_sig_t = (sig_d != 0).any().to(dtype=torch.float64)
    if work.type != "cpu":
        tr_kk, tr_p, has_sig = torch.stack((tr_kk_t, tr_p_t, has_sig_t)).cpu().tolist()
    else:
        tr_kk = float(tr_kk_t.item())
        tr_p = float(tr_p_t.item())
        has_sig = float(has_sig_t.item())
    if tr_kk > 0.0 and tr_p > 0.0 and has_sig > 0.0:
        alpha_e = tr_p / tr_kk
        nu_bar_t = _eigvalsh_fast(0.5 * (sig_d + sig_d.T)).clamp_min(0.0).mean() * alpha_e
    else:
        nu_bar_t = torch.zeros((), device=work, dtype=torch.float64)
    del sig_d

    kap, U = torch.linalg.eigh(P)
    del P
    kap = kap.clamp_min(0.0)
    max_k = kap[-1] if kap.numel() > 0 else torch.zeros((), device=work, dtype=torch.float64)
    eps = (max_k * TINY).clamp_min(1e-30)
    inv_nu = (kap + nu_bar_t).clamp_min(eps).rsqrt()
    inv_mp = torch.where(kap > eps, kap.clamp_min(eps).rsqrt(), torch.zeros_like(kap))
    inv_zero = torch.where(max_k > 1e-30, inv_mp, torch.ones_like(kap))
    inv_sqrt = torch.where(nu_bar_t > 0.0, inv_nu, inv_zero)

    M = (U * inv_sqrt.unsqueeze(0)) @ U.T
    del U, kap, inv_sqrt
    M = 0.5 * (M + M.T)
    md = M.diagonal().mean().clamp_min(1e-30)
    M.div_(md)
    return _safe_to(M, ref_dev, out_dt)


@torch.no_grad()
def readout_gram(
    W_U: torch.Tensor,
    *,
    kept: torch.Tensor | None = None,
    final_norm_weight: torch.Tensor | None = None,
    centred: bool = False,
    chunk: int = 16384,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[d, d]`` FP64 centred readout Gram ``W_bar_U^T W_bar_U`` (chunked for large vocabularies).

    Parameters
    ----------
    W_U:
        Unembedding matrix ``[V, d]``.
    kept:
        Optional boolean mask ``[V]`` or integer token-id tensor selecting kept vocabulary rows.
    final_norm_weight:
        Optional final norm scale ``[d]`` multiplied into each row before centring.
    centred:
        If ``True`` (final norm is a LayerNorm), subtract coordinate mean per row before Gram.
    """
    d = int(W_U.shape[1])
    mm_dev = W_U.device if device is None else torch.device(device)
    acc_dev = f64_device(mm_dev)
    step = max(1, int(chunk))

    if kept is not None:
        k_t = kept.detach()
        if k_t.dtype == torch.bool:
            row_idx = k_t.nonzero(as_tuple=False).squeeze(1).to(W_U.device)
        else:
            row_idx = k_t.to(device=W_U.device, dtype=torch.long).reshape(-1)
        n_rows = int(row_idx.numel())
    else:
        row_idx = None
        n_rows = int(W_U.shape[0])

    if n_rows == 0:
        return torch.zeros(d, d, dtype=torch.float64, device=acc_dev)

    use_f64_mm = mm_dev.type != "mps" and W_U.dtype == torch.float64
    mm_dt = torch.float64 if use_f64_mm else torch.float32
    g_w: torch.Tensor | None = None
    if final_norm_weight is not None:
        g_w = _safe_to(final_norm_weight.detach(), mm_dev, mm_dt)

    # Chan's parallel chunk-mean centering avoids catastrophic FP32 cancellation when W_U / W_E
    # has a non-zero shared mean, while keeping single-pass O(d^2) memory in FP64.
    gram = torch.zeros(d, d, dtype=torch.float64, device=acc_dev)
    mean_acc = torch.zeros(d, dtype=torch.float64, device=acc_dev)
    n_acc = 0
    with no_tf32():
        for s in range(0, n_rows, step):
            e = min(n_rows, s + step)
            n_c = e - s
            block = W_U[s:e] if row_idx is None else W_U.index_select(0, row_idx[s:e])
            u = _safe_to(block.detach(), mm_dev, mm_dt)
            if g_w is not None:
                u = u * g_w
            if centred:
                u = u - u.mean(dim=-1, keepdim=True)
            mu_c = u.mean(dim=0)
            if u.untyped_storage().data_ptr() != W_U.untyped_storage().data_ptr():
                u.sub_(mu_c)
                uc = u
            else:
                uc = u - mu_c
            g_c = uc.T @ uc
            g_c64 = _safe_to(g_c, acc_dev, torch.float64)
            mu_c64 = _safe_to(mu_c, acc_dev, torch.float64)
            if n_acc == 0:
                gram.copy_(g_c64)
                mean_acc.copy_(mu_c64)
                n_acc = n_c
            else:
                n_new = n_acc + n_c
                delta = mu_c64 - mean_acc
                gram.add_(g_c64)
                gram.add_(torch.outer(delta, delta), alpha=float(n_acc * n_c) / float(n_new))
                mean_acc.add_(delta, alpha=float(n_c) / float(n_new))
                n_acc = n_new

    out = gram
    if centred:
        # Explicitly zero the exact LayerNorm all-ones nullspace mode in FP64 so FP32 rounding
        # dust (~1e-7 * max_k) cannot blow up Moore-Penrose pseudoinverse square roots.
        out = out - out.mean(dim=-1, keepdim=True)
        out = out - out.mean(dim=-2, keepdim=True)
    return 0.5 * (out + out.T)


@torch.no_grad()
def embed_gram(
    W_E: torch.Tensor,
    *,
    kept: torch.Tensor | None = None,
    chunk: int = 16384,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[d, d]`` FP64 centred embedding Gram ``W_bar_E^T W_bar_E`` for :func:`polar_matrix`."""
    return readout_gram(W_E, kept=kept, final_norm_weight=None, centred=False, chunk=chunk, device=device)


@torch.no_grad()
def read_metric_matrix(
    J: torch.Tensor,
    S_metric: torch.Tensor,
    gram: torch.Tensor,
    sigma_in: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    out_device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[d, d]`` zero-tuning R-lens read metric ``G = L (L^T Q L + nu_bar_R * I)^{-1/2} L^T``.

    ``S_metric`` is the SPD residual metric ``S = L L^T`` from :func:`from_cov`.
    ``Q = J^T gram J`` is the pulled-back readout Gram, and ``nu_bar_R = (alpha_U / d) * tr((L^T sigma_in L)^+)``
    with ``alpha_U = tr(L^T Q L) / tr(L^T J^T J L)`` is the strictly coordinate-scale-invariant
    Hessian trace noise floor. Normalized to unit median diagonal.
    """
    ref_dev = J.device if out_device is None else torch.device(out_device)
    out_dt = _out_dtype(J.dtype, ref_dev)
    work = _eigh_device(J.device, device)

    pack = _get_metric_pack(S_metric)
    if pack is not None:
        L = _safe_to(pack[0].detach(), work, torch.float64)
    else:
        L = _safe_to(unpack_metric(S_metric, device=device)[0].detach(), work, torch.float64)

    JL = _safe_to(J.detach(), work, torch.float64) @ L
    Qs = (JL.T @ _safe_to(gram.detach(), work, torch.float64)) @ JL
    Qs = 0.5 * (Qs + Qs.T)

    tr_jj_wh_t = JL.pow(2).sum()
    del JL
    tr_qs_t = Qs.diagonal().sum()
    sig_d = _safe_to(sigma_in.detach(), work, torch.float64)
    has_sig_t = (sig_d != 0).any().to(dtype=torch.float64)
    if work.type != "cpu":
        tr_jj_wh, tr_qs, has_sig = torch.stack((tr_jj_wh_t, tr_qs_t, has_sig_t)).cpu().tolist()
    else:
        tr_jj_wh = float(tr_jj_wh_t.item())
        tr_qs = float(tr_qs_t.item())
        has_sig = float(has_sig_t.item())
    if tr_jj_wh > 0.0 and tr_qs > 0.0 and has_sig > 0.0:
        alpha_u = tr_qs / tr_jj_wh
        N_wh = (L.T @ sig_d) @ L
        nu_bar_t = _eigvalsh_fast(0.5 * (N_wh + N_wh.T)).clamp_min(0.0).mean() * alpha_u
        del N_wh
    else:
        nu_bar_t = torch.zeros((), device=work, dtype=torch.float64)
    del sig_d

    kap, U = torch.linalg.eigh(Qs)
    del Qs
    kap = kap.clamp_min(0.0)
    max_k = kap[-1] if kap.numel() > 0 else torch.zeros((), device=work, dtype=torch.float64)
    eps = (max_k * TINY).clamp_min(1e-30)
    inv_nu = (kap + nu_bar_t).clamp_min(eps).rsqrt()
    inv_mp = torch.where(kap > eps, kap.clamp_min(eps).rsqrt(), torch.zeros_like(kap))
    inv_zero = torch.where(max_k > 1e-30, inv_mp, torch.ones_like(kap))
    inv_sqrt = torch.where(nu_bar_t > 0.0, inv_nu, inv_zero)

    LU = L @ U
    del L, U, kap
    G = (LU * inv_sqrt.unsqueeze(0)) @ LU.T
    del LU, inv_sqrt
    G = 0.5 * (G + G.T)
    diag_g = G.diagonal()
    med = diag_g.median()
    med = torch.where(med > 1e-30, med, diag_g.mean().clamp_min(1e-30))
    G.div_(med)
    return _safe_to(G, ref_dev, out_dt)


polar = polar_matrix
read_metric = read_metric_matrix


@dataclass
class RSLenses:
    """In-memory dual S-lens (input space) and R-lens (output space) projection wrapper.

    Stores raw lenses (``S_*``, ``R_*``), residual covariances (``cov_*``), and canonical
    streaming U-statistic Hessians (``HR_*``, ``HS_*``), applying the single zero-tuning
    canonical readout law at read time:

    - Natural-handed reads (``r_write``, ``s_read``): two-sided ``trace_floor`` Hessian
      conditioning (``sides="both"``, ``power=0.5``), cached per ``(point, l)``.
    - Cross-handed reads (``r_read``, ``s_write``): raw lens + vocab-Gram polar converter
      (``read_metric`` for ``R-in``, ``polar`` for ``S-out``), floored by the Hessian's
      trace noise energy (zero ``floor_frac`` constants, no double-conditioning).

    Canonical site geometry for block ``l`` in ``0 .. L - 1``:
    - ``in[l]``: input to layer ``l``'s mixer (``S_in[0] = I`` or ``basis^T``, ``S_in[l] = S_out[l - 1]``;
      ``R_in[l]`` from ``R_in`` if present else ``R_out[l - 1]`` for ``l > 0``; ``cov_in[l]``, ``gamma_in[l]``).
    - ``mid[l]``: output of layer ``l``'s mixer / input to layer ``l``'s MLP (``S_mid[l]``, ``R_mid[l]``,
      ``cov_mid[l]``, ``gamma_mid[l]``).
    - ``out[l]``: output of layer ``l``'s MLP (``S_out[l]``, ``R_out[l]``, ``cov_in[l + 1]``, ``gamma_in[l + 1]``).
    - BAR models additionally populate ``R_attn[l]``, ``HR_attn_*[l]``, ``R_in[l]``, and ``HR_in_*[l]``.
    """

    S_mid: torch.Tensor
    S_out: torch.Tensor
    R_mid: torch.Tensor
    R_out: torch.Tensor
    cov_in: torch.Tensor
    cov_mid: torch.Tensor
    HR_mid_out: torch.Tensor
    HR_mid_in: torch.Tensor
    HR_out_out: torch.Tensor
    HR_out_in: torch.Tensor
    HS_mid_out: torch.Tensor
    HS_mid_in: torch.Tensor
    HS_out_out: torch.Tensor
    HS_out_in: torch.Tensor
    R_in: torch.Tensor | None = None
    R_attn: torch.Tensor | None = None
    HR_in_out: torch.Tensor | None = None
    HR_in_in: torch.Tensor | None = None
    HR_attn_out: torch.Tensor | None = None
    HR_attn_in: torch.Tensor | None = None
    gamma_in: torch.Tensor | None = None
    gamma_mid: torch.Tensor | None = None
    basis: torch.Tensor | None = None
    final_norm_weight: torch.Tensor | None = None
    final_norm_centred: bool = False
    is_bar: bool = False
    is_probed: bool = False
    r_target_layer: int | None = None
    split_half: dict[str, list[float]] = field(default_factory=dict)
    mean_attn_rw: list[torch.Tensor | None] = field(default_factory=list)
    mean_mlp_rw: list[torch.Tensor | None] = field(default_factory=list)
    mean_readout_rw: torch.Tensor | None = None

    _metric_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict, repr=False)
    _r_cond_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict, repr=False)
    _s_cond_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict, repr=False)
    _gram_cache: OrderedDict[
        tuple[Any, ...],
        tuple[tuple[weakref.ref[torch.Tensor], ...], torch.Tensor],
    ] = field(default_factory=OrderedDict, repr=False)
    _read_metric_cache: OrderedDict[
        tuple[Any, ...],
        tuple[tuple[weakref.ref[torch.Tensor], ...], dict[tuple[str, int], torch.Tensor]],
    ] = field(default_factory=OrderedDict, repr=False)
    _polar_cache: OrderedDict[
        tuple[Any, ...],
        tuple[tuple[weakref.ref[torch.Tensor], ...], dict[tuple[str, int], torch.Tensor]],
    ] = field(default_factory=OrderedDict, repr=False)
    _basis_gram_cache: dict[tuple[Any, ...], torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _last_sw: tuple[
        tuple[Any, ...],
        tuple[str, int],
        torch.device,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        int,
    ] | None = field(default=None, init=False, repr=False)
    _last_rr: tuple[
        tuple[Any, ...],
        tuple[str, int],
        torch.device,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        int,
    ] | None = field(default=None, init=False, repr=False)
    _last_sr: tuple[tuple[str, int], torch.device, torch.Tensor] | None = field(
        default=None, init=False, repr=False
    )
    _last_rw: tuple[tuple[str, int], torch.device, torch.Tensor] | None = field(
        default=None, init=False, repr=False
    )

    def clear_caches(self) -> None:
        """Drop all cached metrics, conditioned lenses, Grams, polars, and composed readout matrices."""
        self._metric_cache.clear()
        self._r_cond_cache.clear()
        self._s_cond_cache.clear()
        self._gram_cache.clear()
        self._read_metric_cache.clear()
        self._polar_cache.clear()
        self._basis_gram_cache.clear()
        self._last_sw = None
        self._last_rr = None
        self._last_sr = None
        self._last_rw = None

    def _check_layer(self, l: int, *, allow_end: bool = False) -> int:
        li = int(l)
        hi = self.n_layers if allow_end else (self.n_layers - 1)
        if li < 0 or li > hi:
            raise IndexError(f"Layer index {li} out of range [0, {hi}]")
        return li

    @property
    def n_layers(self) -> int:
        return int(self.S_mid.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.S_mid.shape[1])

    @property
    def d_in(self) -> int:
        return int(self.S_mid.shape[2])

    @property
    def device(self) -> torch.device:
        return self.S_mid.device

    @property
    def dtype(self) -> torch.dtype:
        return self.S_mid.dtype

    @property
    def S_attn(self) -> torch.Tensor:
        """Forward Jacobians ``[L, d, d_in]`` at each layer's mixer input (``in[0..L-1]``)."""
        s0 = self._s_at("in", 0).unsqueeze(0)
        if self.n_layers == 1:
            return s0
        return torch.cat((s0, self.S_out[:-1]), dim=0)

    @property
    def S_mlp(self) -> torch.Tensor:
        """Alias for :attr:`S_mid` (``[L, d, d_in]`` at each layer's MLP input)."""
        return self.S_mid

    @staticmethod
    def _w_cache_key(
        W: torch.Tensor,
        kept: torch.Tensor | None,
        fnw: torch.Tensor | None,
        centred: bool,
    ) -> tuple[Any, ...] | None:
        if W.is_inference() or (kept is not None and kept.is_inference()) or (fnw is not None and fnw.is_inference()):
            return None
        k_key = None if kept is None else (id(kept), int(kept.data_ptr()), int(kept._version), tuple(kept.shape))
        g_key = None if fnw is None else (id(fnw), int(fnw.data_ptr()), int(fnw._version), tuple(fnw.shape))
        return (
            id(W),
            int(W.data_ptr()),
            int(W._version),
            tuple(int(s) for s in W.shape),
            str(W.device),
            str(W.dtype),
            k_key,
            g_key,
            bool(centred),
        )

    def _s_at(self, point: str, l: int) -> torch.Tensor:
        li = self._check_layer(l)
        if point == "in":
            if li == 0:
                if self.basis is not None:
                    return _safe_to(self.basis.T, self.device, self.dtype)
                return torch.eye(self.d_model, device=self.device, dtype=self.dtype)
            return self.S_out[li - 1]
        if point == "mid":
            return self.S_mid[li]
        if point == "out":
            return self.S_out[li]
        raise ValueError(f"Unknown S-lens point {point!r}; expected 'in', 'mid', or 'out'")

    def _r_at(self, point: str, l: int) -> torch.Tensor:
        li = self._check_layer(l)
        if point == "in":
            if self.R_in is not None and li < int(self.R_in.shape[0]):
                return self.R_in[li]
            if li > 0:
                return self.R_out[li - 1]
            raise ValueError(
                "R_in is not stored on this RSLenses instance, so layer 0 'in' R-lens is unavailable"
            )
        if point == "attn":
            return self.R_attn[li] if self.R_attn is not None else self.R_mid[li]
        if point == "mid":
            return self.R_mid[li]
        if point == "out":
            return self.R_out[li]
        raise ValueError(f"Unknown R-lens point {point!r}; expected 'in', 'attn', 'mid', or 'out'")

    def _cov_gamma_at(self, point: str, l: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        if point == "in":
            li = self._check_layer(l, allow_end=True)
            g = None if self.gamma_in is None else self.gamma_in[li]
            return self.cov_in[li], g
        li = self._check_layer(l)
        if point == "mid":
            g = None if self.gamma_mid is None else self.gamma_mid[li]
            return self.cov_mid[li], g
        if point == "out":
            g = None if self.gamma_in is None else self.gamma_in[li + 1]
            return self.cov_in[li + 1], g
        raise ValueError(f"Unknown covariance point {point!r}; expected 'in', 'mid', or 'out'")

    @staticmethod
    def _resolve_read_point(site: str) -> str:
        if site in ("attn", "in"):
            return "in"
        if site in ("mlp", "mid"):
            return "mid"
        if site == "out":
            return "out"
        raise ValueError(f"Unknown read site {site!r}; expected 'attn', 'mlp', 'in', 'mid', or 'out'")

    @staticmethod
    def _resolve_s_write_point(site: str) -> str:
        if site in ("attn", "mid"):
            return "mid"
        if site in ("mlp", "out"):
            return "out"
        if site == "in":
            return "in"
        raise ValueError(f"Unknown S-write site {site!r}; expected 'attn', 'mlp', 'in', 'mid', or 'out'")

    @staticmethod
    def _resolve_r_write_point(site: str) -> str:
        if site == "attn":
            return "attn"
        if site == "mid":
            return "mid"
        if site in ("mlp", "out"):
            return "out"
        if site == "in":
            return "in"
        raise ValueError(f"Unknown R-write site {site!r}; expected 'attn', 'mlp', 'in', 'mid', or 'out'")

    def _hr_at(self, point: str, l: int) -> tuple[torch.Tensor, torch.Tensor]:
        li = self._check_layer(l)
        if point == "in":
            if self.HR_in_out is not None and self.HR_in_in is not None and li < int(self.HR_in_out.shape[0]):
                return self.HR_in_out[li], self.HR_in_in[li]
            if li > 0:
                return self.HR_out_out[li - 1], self.HR_out_in[li - 1]
            raise ValueError(
                "HR_in_out/HR_in_in are not stored on this RSLenses instance, so layer 0 'in' R-Hessian is unavailable"
            )
        if point == "attn":
            if self.HR_attn_out is not None and self.HR_attn_in is not None:
                return self.HR_attn_out[li], self.HR_attn_in[li]
            return self.HR_mid_out[li], self.HR_mid_in[li]
        if point == "mid":
            return self.HR_mid_out[li], self.HR_mid_in[li]
        if point == "out":
            return self.HR_out_out[li], self.HR_out_in[li]
        raise ValueError(f"Unknown R-Hessian point {point!r}; expected 'in', 'attn', 'mid', or 'out'")

    def _hs_at(self, point: str, l: int) -> tuple[torch.Tensor, torch.Tensor]:
        li = self._check_layer(l)
        if point == "in":
            if li == 0:
                d_out = self.d_model
                d_in = self.d_in
                return (
                    torch.zeros(d_out, d_out, device=self.device, dtype=self.dtype),
                    torch.zeros(d_in, d_in, device=self.device, dtype=self.dtype),
                )
            return self.HS_out_out[li - 1], self.HS_out_in[li - 1]
        if point == "mid":
            return self.HS_mid_out[li], self.HS_mid_in[li]
        if point == "out":
            return self.HS_out_out[li], self.HS_out_in[li]
        raise ValueError(f"Unknown S-Hessian point {point!r}; expected 'in', 'mid', or 'out'")

    def _canon_s_key(self, point: str, l: int) -> tuple[str, int]:
        li = self._check_layer(l)
        if point == "in" and li > 0:
            return ("out", li - 1)
        return (point, li)

    def _canon_r_key(self, point: str, l: int) -> tuple[str, int]:
        li = self._check_layer(l)
        if point == "in" and li > 0:
            has_own_r = self.R_in is not None and li < int(self.R_in.shape[0])
            has_own_h = self.HR_in_out is not None and li < int(self.HR_in_out.shape[0])
            if (not has_own_r) and (not has_own_h):
                return ("out", li - 1)
        if point == "attn" and self.R_attn is None and self.HR_attn_out is None:
            return ("mid", li)
        return (point, li)

    def _r_conditioned_pair(
        self,
        point: str,
        l: int,
        *,
        device: torch.device | str | None = None,
        run_dev: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(Rc_on_self_dev, Rc_on_run_dev)`` avoiding GPU->CPU->GPU round-trips."""
        key = self._canon_r_key(point, l)
        cached = self._r_cond_cache.get(key)
        if cached is not None:
            r_dev = cached.device if run_dev is None else run_dev
            return cached, self._to_run(cached, r_dev, cached.dtype)
        R = self._r_at(key[0], key[1])
        so, si = self._hr_at(key[0], key[1])
        r_dev = R.device if run_dev is None else run_dev
        with torch.inference_mode(False), torch.no_grad():
            if r_dev != R.device and device is not None and torch.device(device) == r_dev:
                Rc_run = condition_trace_floor(R, so, si, sides="both", power=0.5, device=device, out_device=r_dev)
                Rc_self = _safe_to(Rc_run, R.device, R.dtype)
                if not Rc_self.is_inference():
                    self._r_cond_cache[key] = Rc_self
                return Rc_self, Rc_run
            Rc = condition_trace_floor(R, so, si, sides="both", power=0.5, device=device)
            if not Rc.is_inference():
                self._r_cond_cache[key] = Rc
            return Rc, self._to_run(Rc, r_dev, Rc.dtype)

    def r_conditioned(self, point: str, l: int, *, device: torch.device | str | None = None) -> torch.Tensor:
        """Cached two-sided ``trace_floor`` conditioned R-lens ``[d, d]`` at canonical ``(point, l)``."""
        return self._r_conditioned_pair(point, l, device=device)[0]

    def _s_conditioned_pair(
        self,
        point: str,
        l: int,
        *,
        device: torch.device | str | None = None,
        run_dev: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(Sc_on_self_dev, Sc_on_run_dev)`` avoiding GPU->CPU->GPU round-trips."""
        key = self._canon_s_key(point, l)
        cached = self._s_cond_cache.get(key)
        if cached is not None:
            r_dev = cached.device if run_dev is None else run_dev
            return cached, self._to_run(cached, r_dev, cached.dtype)
        S = self._s_at(key[0], key[1])
        so, si = self._hs_at(key[0], key[1])
        r_dev = S.device if run_dev is None else run_dev
        with torch.inference_mode(False), torch.no_grad():
            if r_dev != S.device and device is not None and torch.device(device) == r_dev:
                Sc_run = condition_trace_floor(S, so, si, sides="both", power=0.5, device=device, out_device=r_dev)
                Sc_self = _safe_to(Sc_run, S.device, S.dtype)
                if not Sc_self.is_inference():
                    self._s_cond_cache[key] = Sc_self
                return Sc_self, Sc_run
            Sc = condition_trace_floor(S, so, si, sides="both", power=0.5, device=device)
            if not Sc.is_inference():
                self._s_cond_cache[key] = Sc
            return Sc, self._to_run(Sc, r_dev, Sc.dtype)

    def s_conditioned(self, point: str, l: int, *, device: torch.device | str | None = None) -> torch.Tensor:
        """Cached two-sided ``trace_floor`` conditioned S-lens ``[d, d_in]`` at canonical ``(point, l)``."""
        return self._s_conditioned_pair(point, l, device=device)[0]

    def _s_metric_for_work(
        self,
        point: str,
        l: int,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return metric tensor ready on ``device`` (avoiding CUDA->CPU->CUDA round-trip on first build)."""
        li = self._check_layer(l, allow_end=(point == "in"))
        key = ("in", li + 1) if point == "out" else (point, li)
        cached = self._metric_cache.get(key)
        if cached is not None:
            return cached
        cov, gamma = self._cov_gamma_at(key[0], key[1])
        with torch.inference_mode(False), torch.no_grad():
            if device is not None and torch.device(device).type == "cuda" and cov.device != torch.device(device):
                S_dev, _, _ = from_cov(cov, gamma, device=device, out_device=device)
                S_host = move_metric(S_dev, cov.device)
                if not S_host.is_inference():
                    self._metric_cache[key] = S_host
                return S_dev
            S, _, _ = from_cov(cov, gamma, device=device)
            if not S.is_inference():
                self._metric_cache[key] = S
            return S

    def s_metric(self, point: str, l: int, *, device: torch.device | str | None = None) -> torch.Tensor:
        """Cached SPD residual metric ``S`` at canonical point ``('in', 'mid', 'out')`` and layer ``l``."""
        li = self._check_layer(l, allow_end=(point == "in"))
        key = ("in", li + 1) if point == "out" else (point, li)
        cached = self._metric_cache.get(key)
        if cached is not None:
            return cached
        cov, gamma = self._cov_gamma_at(key[0], key[1])
        with torch.inference_mode(False), torch.no_grad():
            S, _, _ = from_cov(cov, gamma, device=device)
            if not S.is_inference():
                self._metric_cache[key] = S
            return S

    def _make_w_refs(
        self,
        w_key: tuple[Any, ...],
        W: torch.Tensor,
        kept: torch.Tensor | None,
        fnw: torch.Tensor | None,
    ) -> tuple[weakref.ref[torch.Tensor], ...] | None:
        self_ref = weakref.ref(self)

        def _evict(_r: weakref.ref[torch.Tensor]) -> None:
            owner = self_ref()
            if owner is not None:
                owner._gram_cache.pop(w_key, None)
                owner._read_metric_cache.pop(w_key, None)
                owner._polar_cache.pop(w_key, None)
                owner._basis_gram_cache.pop(w_key, None)
                if owner._last_sw is not None and owner._last_sw[0] == w_key:
                    owner._last_sw = None
                if owner._last_rr is not None and owner._last_rr[0] == w_key:
                    owner._last_rr = None

        refs: list[weakref.ref[torch.Tensor]] = []
        for t in (W, kept, fnw):
            if t is not None:
                try:
                    refs.append(weakref.ref(t, _evict))
                except TypeError:
                    return None
        return tuple(refs)

    @staticmethod
    def _refs_match(
        refs: tuple[weakref.ref[torch.Tensor], ...],
        W: torch.Tensor,
        kept: torch.Tensor | None,
        fnw: torch.Tensor | None,
    ) -> bool:
        expected = tuple(t for t in (W, kept, fnw) if t is not None)
        if len(refs) != len(expected):
            return False
        return all(r() is t for r, t in zip(refs, expected, strict=True))

    def _gram_for(
        self,
        W: torch.Tensor,
        kept: torch.Tensor | None,
        final_norm_weight: torch.Tensor | None,
        centred: bool,
        *,
        use_default_fnw: bool = True,
    ) -> tuple[tuple[Any, ...] | None, torch.Tensor, torch.Tensor | None]:
        fnw = (self.final_norm_weight if final_norm_weight is None else final_norm_weight) if use_default_fnw else None
        w_key = self._w_cache_key(W, kept, fnw, centred)
        if w_key is None:
            return None, readout_gram(W, kept=kept, final_norm_weight=fnw, centred=centred), fnw
        entry = self._gram_cache.get(w_key)
        if entry is not None:
            refs, gram = entry
            if self._refs_match(refs, W, kept, fnw):
                self._gram_cache.move_to_end(w_key)
                return w_key, gram, fnw
            self._gram_cache.pop(w_key, None)
            self._read_metric_cache.pop(w_key, None)
            self._polar_cache.pop(w_key, None)
            self._basis_gram_cache.pop(w_key, None)
            if self._last_sw is not None and self._last_sw[0] == w_key:
                self._last_sw = None
            if self._last_rr is not None and self._last_rr[0] == w_key:
                self._last_rr = None
        with torch.inference_mode(False), torch.no_grad():
            gram = readout_gram(W, kept=kept, final_norm_weight=fnw, centred=centred)
        refs_new = self._make_w_refs(w_key, W, kept, fnw)
        if refs_new is not None and not gram.is_inference():
            self._gram_cache[w_key] = (refs_new, gram)
            self._gram_cache.move_to_end(w_key)
            while len(self._gram_cache) > _W_CACHE_MAX:
                evicted_k, _ = self._gram_cache.popitem(last=False)
                self._read_metric_cache.pop(evicted_k, None)
                self._polar_cache.pop(evicted_k, None)
                self._basis_gram_cache.pop(evicted_k, None)
                if self._last_sw is not None and self._last_sw[0] == evicted_k:
                    self._last_sw = None
                if self._last_rr is not None and self._last_rr[0] == evicted_k:
                    self._last_rr = None
        return w_key, gram, fnw

    def _bucket_for(
        self,
        cache: OrderedDict[
            tuple[Any, ...],
            tuple[tuple[weakref.ref[torch.Tensor], ...], dict[tuple[str, int], torch.Tensor]],
        ],
        w_key: tuple[Any, ...] | None,
        W: torch.Tensor,
        kept: torch.Tensor | None,
        fnw: torch.Tensor | None,
    ) -> dict[tuple[str, int], torch.Tensor] | None:
        if w_key is None:
            return None
        entry = cache.get(w_key)
        if entry is not None:
            refs, bucket = entry
            if self._refs_match(refs, W, kept, fnw):
                cache.move_to_end(w_key)
                return bucket
            cache.pop(w_key, None)
        refs_new = self._make_w_refs(w_key, W, kept, fnw)
        if refs_new is None:
            return None
        bucket: dict[tuple[str, int], torch.Tensor] = {}
        cache[w_key] = (refs_new, bucket)
        cache.move_to_end(w_key)
        while len(cache) > _W_CACHE_MAX:
            cache.popitem(last=False)
        return bucket

    def _polar_for_run(
        self,
        point: str,
        l: int,
        W_E: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        run_dev: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute/fetch ``polar`` returning ``(P_self, P_run)`` without GPU->CPU->GPU round-trips."""
        if self.is_probed:
            warnings.warn(
                "polar() called on a rank-deficient probed RSLenses (is_probed=True); "
                "polar whitening is approximate in the unprobed complement.",
                UserWarning,
                stacklevel=3,
            )
        w_key, gram, _ = self._gram_for(W_E, kept, None, False, use_default_fnw=False)
        bucket = self._bucket_for(self._polar_cache, w_key, W_E, kept, None)
        site_key = self._canon_s_key(point, l)
        P = None if bucket is None else bucket.get(site_key)
        if P is not None:
            r_dev = P.device if run_dev is None else run_dev
            return P, self._to_run(P, r_dev, P.dtype)
        S = self._s_at(site_key[0], site_key[1])
        hs_out, _ = self._hs_at(site_key[0], site_key[1])
        gram_use = gram
        if self.basis is not None and int(gram_use.shape[0]) == self.d_model:
            cached_bg = None if w_key is None else self._basis_gram_cache.get(w_key)
            if cached_bg is None:
                with torch.inference_mode(False), torch.no_grad():
                    B = _safe_to(self.basis.detach(), gram_use.device, gram_use.dtype)
                    cached_bg = (B @ gram_use) @ B.T
                    cached_bg = 0.5 * (cached_bg + cached_bg.T)
                if w_key is not None and not cached_bg.is_inference():
                    self._basis_gram_cache[w_key] = cached_bg
            gram_use = cached_bg
        eigh_dev = W_E.device if W_E.device.type == "cuda" else None
        r_dev = S.device if run_dev is None else run_dev
        with torch.inference_mode(False), torch.no_grad():
            if r_dev != S.device and eigh_dev is not None and r_dev == eigh_dev:
                P_run = polar_matrix(S, gram_use, hs_out, device=eigh_dev, out_device=r_dev)
                P = _safe_to(P_run, S.device, _out_dtype(S.dtype, S.device))
                if bucket is not None and not P.is_inference():
                    bucket[site_key] = P
                return P, P_run
            P = polar_matrix(S, gram_use, hs_out, device=eigh_dev)
            if bucket is not None and not P.is_inference():
                bucket[site_key] = P
            return P, self._to_run(P, r_dev, P.dtype)

    def polar(
        self,
        point: str,
        l: int,
        W_E: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cached zero-tuning embedding-Gram polar whitener ``polar_matrix(S, Gamma_E, HS_out)`` at ``(point, l)``."""
        return self._polar_for_run(point, l, W_E, kept=kept)[0]

    def _read_metric_for_run(
        self,
        point: str,
        l: int,
        W_U: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
        run_dev: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute/fetch ``read_metric`` returning ``(G_self, G_run)`` without GPU->CPU->GPU round-trips."""
        use_centred = self.final_norm_centred if centred is None else centred
        w_key, gram, fnw = self._gram_for(W_U, kept, final_norm_weight, use_centred, use_default_fnw=True)
        bucket = self._bucket_for(self._read_metric_cache, w_key, W_U, kept, fnw)
        site_key = self._canon_r_key(point, l)
        G = None if bucket is None else bucket.get(site_key)
        if G is not None:
            r_dev = G.device if run_dev is None else run_dev
            return G, self._to_run(G, r_dev, G.dtype)
        R = self._r_at(site_key[0], site_key[1])
        _, hr_in = self._hr_at(site_key[0], site_key[1])
        eigh_dev = W_U.device if W_U.device.type == "cuda" else None
        metric_pt = "mid" if site_key[0] == "attn" else site_key[0]
        S_m = self._s_metric_for_work(metric_pt, site_key[1], device=eigh_dev)
        r_dev = R.device if run_dev is None else run_dev
        with torch.inference_mode(False), torch.no_grad():
            if r_dev != R.device and eigh_dev is not None and r_dev == eigh_dev:
                G_run = read_metric_matrix(R, S_m, gram, hr_in, device=eigh_dev, out_device=r_dev)
                G = _safe_to(G_run, R.device, _out_dtype(R.dtype, R.device))
                if bucket is not None and not G.is_inference():
                    bucket[site_key] = G
                return G, G_run
            G = read_metric_matrix(R, S_m, gram, hr_in, device=eigh_dev)
            if bucket is not None and not G.is_inference():
                bucket[site_key] = G
            return G, self._to_run(G, r_dev, G.dtype)

    def read_metric(
        self,
        point: str,
        l: int,
        W_U: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
    ) -> torch.Tensor:
        """Cached zero-tuning ``read_metric_matrix(R, S_metric, Gamma_U, HR_in)`` at canonical ``(point, l)``."""
        return self._read_metric_for_run(
            point, l, W_U, kept=kept, final_norm_weight=final_norm_weight, centred=centred
        )[0]

    @staticmethod
    def _batch_run_dev(W_vocab: torch.Tensor, base_dev: torch.device, n_rows: int) -> torch.device:
        if W_vocab.device == base_dev:
            return base_dev
        if W_vocab.device.type in ("cuda", "mps") and (base_dev.type != "cpu" or n_rows >= 32):
            return W_vocab.device
        return base_dev

    @staticmethod
    def _to_run(t: torch.Tensor, run_dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        eff_dt = torch.float32 if (run_dev.type == "mps" and dtype == torch.float64) else dtype
        if t.device == run_dev and t.dtype == eff_dt:
            return t
        if t.device.type == "mps" and eff_dt == torch.float64:
            return t.to(run_dev).to(eff_dt)
        if run_dev.type == "mps" and t.dtype == torch.float64:
            return t.to(eff_dt).to(run_dev)
        return t.to(device=run_dev, dtype=eff_dt)

    def _vocab_mm(self, v: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """Compute ``v @ W.T`` avoiding PyTorch's slow CPU BF16/FP16 GEMM path."""
        if W.device.type == "cpu" and W.dtype in (torch.bfloat16, torch.float16):
            vf = self._to_run(v, W.device, torch.float32)
            V = int(W.shape[0])
            out = torch.empty((*vf.shape[:-1], V), device=W.device, dtype=W.dtype)
            step = 16384
            for s in range(0, V, step):
                e = min(V, s + step)
                out[..., s:e] = (vf @ W[s:e].float().T).to(W.dtype)
            return out
        return self._to_run(v, W.device, W.dtype).contiguous() @ W.T

    def _apply_embed(self, W_E: torch.Tensor, pull: torch.Tensor) -> torch.Tensor:
        """Project pulled-back S-covector(s) ``[..., d_in]`` against ``W_E`` ``[V, d_in or d_model]``."""
        v = pull
        if self.basis is not None and int(W_E.shape[1]) == self.d_model:
            v = v @ self._to_run(self.basis, v.device, v.dtype)
        return self._vocab_mm(v, W_E)

    def _apply_unembed(
        self,
        W_U: torch.Tensor,
        vec: torch.Tensor,
        *,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
    ) -> torch.Tensor:
        """Project transported R-vector(s) ``[..., d]`` against ``W_U`` ``[V, d]``, applying final norm centring/gain."""
        use_centred = self.final_norm_centred if centred is None else centred
        fnw = self.final_norm_weight if final_norm_weight is None else final_norm_weight
        v = vec
        if use_centred:
            v = v - v.mean(dim=-1, keepdim=True)
        if fnw is not None:
            v = v * self._to_run(fnw, v.device, v.dtype)
        return self._vocab_mm(v, W_U)

    def s_read_batch(self, l: int, site: str, W_read: torch.Tensor, W_E: torch.Tensor) -> torch.Tensor:
        """Batched S-lens read projection (``S-in``): ``W_read`` ``[K, d]`` -> ``[K, V]`` via conditioned ``S``."""
        K = int(W_read.shape[0])
        if K == 0:
            return W_E.new_empty((0, int(W_E.shape[0])))
        pt = self._resolve_read_point(site)
        site_key = self._canon_s_key(pt, l)
        eigh_dev = W_E.device if W_E.device.type == "cuda" else None
        run_dev = self._batch_run_dev(W_E, self.device, K)
        last_sr = self._last_sr
        if last_sr is not None and last_sr[0] == site_key and last_sr[1] == run_dev:
            S_r = last_sr[2]
        else:
            S, S_r = self._s_conditioned_pair(site_key[0], site_key[1], device=eigh_dev, run_dev=run_dev)
            with torch.inference_mode(False), torch.no_grad():
                S_r = self._to_run(S_r, run_dev, promote_work_dtype(S.dtype))
            if run_dev != S.device and not S_r.is_inference():
                self._last_sr = (site_key, run_dev, S_r)
        pull = self._to_run(W_read, run_dev, S_r.dtype) @ S_r
        return self._apply_embed(W_E, pull)

    def s_read(self, l: int, site: str, w_read: torch.Tensor, W_E: torch.Tensor) -> torch.Tensor:
        """S-lens read projection (``S-in``): ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
        if w_read.ndim == 1:
            return self.s_read_batch(l, site, w_read.unsqueeze(0), W_E).squeeze(0)
        return self.s_read_batch(l, site, w_read, W_E)

    def s_write_batch(
        self,
        l: int,
        site: str,
        W_write: torch.Tensor,
        W_E: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batched S-lens write/residual projection (``S-out``): ``W_write`` ``[K, d]`` -> ``[K, V]`` via ``polar``."""
        K = int(W_write.shape[0])
        if K == 0:
            return W_E.new_empty((0, int(W_E.shape[0])))
        pt = self._resolve_s_write_point(site)
        site_key = self._canon_s_key(pt, l)
        w_key = self._w_cache_key(W_E, kept, None, False)
        S = self._s_at(site_key[0], site_key[1])
        run_dev = self._batch_run_dev(W_E, S.device, K)
        work_dt = promote_work_dtype(S.dtype)
        last = self._last_sw
        same_entry = w_key is not None and last is not None and last[0] == w_key and last[1] == site_key
        if same_entry and last is not None and last[3] is not None:
            if self.is_probed:
                warnings.warn(
                    "polar() called on a rank-deficient probed RSLenses (is_probed=True); "
                    "polar whitening is approximate in the unprobed complement.",
                    UserWarning,
                    stacklevel=2,
                )
            with torch.inference_mode(False), torch.no_grad():
                M_r = self._to_run(last[3], run_dev, work_dt)
            if (
                w_key is not None
                and not M_r.is_inference()
                and (M_r.device != last[3].device or M_r.dtype != last[3].dtype)
            ):
                self._last_sw = (w_key, site_key, run_dev, M_r, None, last[5] + K)
            pull = self._to_run(W_write, run_dev, M_r.dtype) @ M_r
            return self._apply_embed(W_E, pull)
        if same_entry and last is not None and last[2] == run_dev and last[4] is not None:
            if self.is_probed:
                warnings.warn(
                    "polar() called on a rank-deficient probed RSLenses (is_probed=True); "
                    "polar whitening is approximate in the unprobed complement.",
                    UserWarning,
                    stacklevel=2,
                )
            P_r, S_r = last[4]
            cum_rows = last[5] + K
            W_r = self._to_run(W_write, run_dev, S_r.dtype)
            if K > int(S_r.shape[0]) or cum_rows > int(S_r.shape[0]) or K >= 256:
                with torch.inference_mode(False), torch.no_grad():
                    M_r = P_r.T @ S_r
                pull = W_r @ M_r
                if w_key is not None and w_key in self._gram_cache and not M_r.is_inference():
                    self._last_sw = (w_key, site_key, run_dev, M_r, None, cum_rows)
            else:
                pull = (W_r @ P_r.T) @ S_r
                if (
                    w_key is not None
                    and w_key in self._gram_cache
                    and not P_r.is_inference()
                    and not S_r.is_inference()
                ):
                    self._last_sw = (w_key, site_key, run_dev, None, (P_r, S_r), cum_rows)
            return self._apply_embed(W_E, pull)
        _, P_r = self._polar_for_run(site_key[0], site_key[1], W_E, kept=kept, run_dev=run_dev)
        with torch.inference_mode(False), torch.no_grad():
            S_r = self._to_run(S, run_dev, work_dt)
            P_r = self._to_run(P_r, run_dev, S_r.dtype)
        W_r = self._to_run(W_write, run_dev, S_r.dtype)
        cum_rows = (last[5] + K) if (same_entry and last is not None) else K
        repeat_hit = same_entry and (K >= 256 or cum_rows > int(S_r.shape[0]))
        if K > int(S_r.shape[0]) or repeat_hit:
            with torch.inference_mode(False), torch.no_grad():
                M_r = P_r.T @ S_r
            pull = W_r @ M_r
            if w_key is not None and w_key in self._gram_cache and not M_r.is_inference():
                self._last_sw = (w_key, site_key, run_dev, M_r, None, cum_rows)
        else:
            pull = (W_r @ P_r.T) @ S_r
            if w_key is not None and w_key in self._gram_cache and not P_r.is_inference() and not S_r.is_inference():
                pair = (P_r, S_r) if run_dev != S.device else None
                self._last_sw = (w_key, site_key, run_dev, None, pair, cum_rows)
        return self._apply_embed(W_E, pull)

    def s_write(
        self,
        l: int,
        site: str,
        w_write: torch.Tensor,
        W_E: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """S-lens write/residual projection (``S-out``): ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
        if w_write.ndim == 1:
            return self.s_write_batch(l, site, w_write.unsqueeze(0), W_E, kept=kept).squeeze(0)
        return self.s_write_batch(l, site, w_write, W_E, kept=kept)

    def r_read_batch(
        self,
        l: int,
        site: str,
        W_read: torch.Tensor,
        W_U: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
    ) -> torch.Tensor:
        """Batched R-lens read projection (``R-in``): ``W_read`` ``[K, d]`` -> ``[K, V]`` via raw ``R`` + ``read_metric``."""
        K = int(W_read.shape[0])
        if K == 0:
            return W_U.new_empty((0, int(W_U.shape[0])))
        pt = self._resolve_read_point(site)
        site_key = self._canon_r_key(pt, l)
        use_centred = self.final_norm_centred if centred is None else centred
        fnw = self.final_norm_weight if final_norm_weight is None else final_norm_weight
        w_key = self._w_cache_key(W_U, kept, fnw, use_centred)
        R = self._r_at(site_key[0], site_key[1])
        run_dev = self._batch_run_dev(W_U, R.device, K)
        work_dt = promote_work_dtype(R.dtype)
        last = self._last_rr
        same_entry = w_key is not None and last is not None and last[0] == w_key and last[1] == site_key
        if same_entry and last is not None and last[3] is not None:
            with torch.inference_mode(False), torch.no_grad():
                M_r = self._to_run(last[3], run_dev, work_dt)
            if (
                w_key is not None
                and not M_r.is_inference()
                and (M_r.device != last[3].device or M_r.dtype != last[3].dtype)
            ):
                self._last_rr = (w_key, site_key, run_dev, M_r, None, last[5] + K)
            vec = self._to_run(W_read, run_dev, M_r.dtype) @ M_r
            return self._apply_unembed(W_U, vec, final_norm_weight=final_norm_weight, centred=centred)
        if same_entry and last is not None and last[2] == run_dev and last[4] is not None:
            G_r, R_r = last[4]
            cum_rows = last[5] + K
            W_r = self._to_run(W_read, run_dev, R_r.dtype)
            if K > int(R_r.shape[1]) or cum_rows > int(R_r.shape[1]) or K >= 256:
                with torch.inference_mode(False), torch.no_grad():
                    M_r = G_r.T @ R_r.T
                vec = W_r @ M_r
                if w_key is not None and w_key in self._gram_cache and not M_r.is_inference():
                    self._last_rr = (w_key, site_key, run_dev, M_r, None, cum_rows)
            else:
                vec = (W_r @ G_r.T) @ R_r.T
                if (
                    w_key is not None
                    and w_key in self._gram_cache
                    and not G_r.is_inference()
                    and not R_r.is_inference()
                ):
                    self._last_rr = (w_key, site_key, run_dev, None, (G_r, R_r), cum_rows)
            return self._apply_unembed(W_U, vec, final_norm_weight=final_norm_weight, centred=centred)
        _, G_r = self._read_metric_for_run(
            site_key[0],
            site_key[1],
            W_U,
            kept=kept,
            final_norm_weight=final_norm_weight,
            centred=centred,
            run_dev=run_dev,
        )
        with torch.inference_mode(False), torch.no_grad():
            R_r = self._to_run(R, run_dev, work_dt)
            G_r = self._to_run(G_r, run_dev, R_r.dtype)
        W_r = self._to_run(W_read, run_dev, R_r.dtype)
        cum_rows = (last[5] + K) if (same_entry and last is not None) else K
        repeat_hit = same_entry and (K >= 256 or cum_rows > int(R_r.shape[1]))
        if K > int(R_r.shape[1]) or repeat_hit:
            with torch.inference_mode(False), torch.no_grad():
                M_r = G_r.T @ R_r.T
            vec = W_r @ M_r
            if w_key is not None and w_key in self._gram_cache and not M_r.is_inference():
                self._last_rr = (w_key, site_key, run_dev, M_r, None, cum_rows)
        else:
            vec = (W_r @ G_r.T) @ R_r.T
            if w_key is not None and w_key in self._gram_cache and not G_r.is_inference() and not R_r.is_inference():
                pair = (G_r, R_r) if run_dev != R.device else None
                self._last_rr = (w_key, site_key, run_dev, None, pair, cum_rows)
        return self._apply_unembed(W_U, vec, final_norm_weight=final_norm_weight, centred=centred)

    def r_read(
        self,
        l: int,
        site: str,
        w_read: torch.Tensor,
        W_U: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
    ) -> torch.Tensor:
        """R-lens read projection (``R-in``): ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
        if w_read.ndim == 1:
            return self.r_read_batch(
                l, site, w_read.unsqueeze(0), W_U, kept=kept, final_norm_weight=final_norm_weight, centred=centred
            ).squeeze(0)
        return self.r_read_batch(
            l, site, w_read, W_U, kept=kept, final_norm_weight=final_norm_weight, centred=centred
        )

    def r_write_batch(
        self,
        l: int,
        site: str,
        W_write: torch.Tensor,
        W_U: torch.Tensor,
        *,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
    ) -> torch.Tensor:
        """Batched R-lens write/residual projection (``R-out``): ``W_write`` ``[K, d]`` -> ``[K, V]`` via conditioned ``R``."""
        K = int(W_write.shape[0])
        if K == 0:
            return W_U.new_empty((0, int(W_U.shape[0])))
        pt = self._resolve_r_write_point(site)
        site_key = self._canon_r_key(pt, l)
        eigh_dev = W_U.device if W_U.device.type == "cuda" else None
        run_dev = self._batch_run_dev(W_U, self.device, K)
        last_rw = self._last_rw
        if last_rw is not None and last_rw[0] == site_key and last_rw[1] == run_dev:
            R_r = last_rw[2]
        else:
            R, R_r = self._r_conditioned_pair(site_key[0], site_key[1], device=eigh_dev, run_dev=run_dev)
            with torch.inference_mode(False), torch.no_grad():
                R_r = self._to_run(R_r, run_dev, promote_work_dtype(R.dtype))
            if run_dev != R.device and not R_r.is_inference():
                self._last_rw = (site_key, run_dev, R_r)
        vec = self._to_run(W_write, run_dev, R_r.dtype) @ R_r.T
        return self._apply_unembed(W_U, vec, final_norm_weight=final_norm_weight, centred=centred)

    def r_write(
        self,
        l: int,
        site: str,
        w_write: torch.Tensor,
        W_U: torch.Tensor,
        *,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
    ) -> torch.Tensor:
        """R-lens write/residual projection (``R-out``): ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
        if w_write.ndim == 1:
            return self.r_write_batch(
                l, site, w_write.unsqueeze(0), W_U, final_norm_weight=final_norm_weight, centred=centred
            ).squeeze(0)
        return self.r_write_batch(
            l, site, w_write, W_U, final_norm_weight=final_norm_weight, centred=centred
        )

    def s_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: torch.Tensor,
        W_E: torch.Tensor,
    ) -> torch.Tensor:
        """Project a BAR router query ``[d]`` (or ``[K, d]``) into input token space via conditioned S-lens."""
        if sub == "readout" or l is None or l < 0:
            return self.s_read(self.n_layers - 1, "out", router_q, W_E)
        if sub == "attn":
            return self.s_read(l, "in", router_q, W_E)
        if sub == "mlp":
            return self.s_read(l, "mid", router_q, W_E)
        raise ValueError(f"Unknown router sublayer {sub!r}; expected 'attn', 'mlp', or 'readout'")

    def r_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: torch.Tensor,
        W_U: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        final_norm_weight: torch.Tensor | None = None,
        centred: bool | None = None,
    ) -> torch.Tensor:
        """Project a BAR router query ``[d]`` (or ``[K, d]``) into output logit space via R-lens."""
        if sub == "readout" or l is None or l < 0:
            use_centred = self.final_norm_centred if centred is None else centred
            w_key, gram, fnw = self._gram_for(W_U, kept, final_norm_weight, use_centred, use_default_fnw=True)
            bucket = self._bucket_for(self._read_metric_cache, w_key, W_U, kept, fnw)
            site_key = ("readout", -1)
            G = None if bucket is None else bucket.get(site_key)
            if G is None:
                eigh_dev = W_U.device if W_U.device.type == "cuda" else None
                with torch.inference_mode(False), torch.no_grad():
                    S_m = self.s_metric("in", self.n_layers, device=eigh_dev)
                    eye = torch.eye(self.d_model, device=self.device, dtype=self.dtype)
                    zero_h = torch.zeros(self.d_model, self.d_model, device=self.device, dtype=self.dtype)
                    G = read_metric_matrix(eye, S_m, gram, zero_h, device=eigh_dev)
                if bucket is not None and not G.is_inference():
                    bucket[site_key] = G
            is_1d = router_q.ndim == 1
            q2 = router_q.unsqueeze(0) if is_1d else router_q
            run_dev = self._batch_run_dev(W_U, G.device, int(q2.shape[0]))
            G_r = self._to_run(G, run_dev, promote_work_dtype(G.dtype))
            vec = self._to_run(q2, run_dev, G_r.dtype) @ G_r.T
            out = self._apply_unembed(W_U, vec, final_norm_weight=final_norm_weight, centred=centred)
            return out.squeeze(0) if is_1d else out
        if sub == "attn":
            return self.r_read(
                l, "in", router_q, W_U, kept=kept, final_norm_weight=final_norm_weight, centred=centred
            )
        if sub == "mlp":
            return self.r_read(
                l, "mid", router_q, W_U, kept=kept, final_norm_weight=final_norm_weight, centred=centred
            )
        raise ValueError(f"Unknown router sublayer {sub!r}; expected 'attn', 'mlp', or 'readout'")

    def to(self, device: torch.device | str) -> RSLenses:
        """Return a copy of this :class:`RSLenses` with all tensors moved to ``device``."""
        dev = torch.device(device)

        def _mv(t: torch.Tensor) -> torch.Tensor:
            if dev.type == "mps" and t.dtype == torch.float64:
                return t.float().to(dev)
            return t.to(dev)

        def _mv_opt(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else _mv(t)

        return RSLenses(
            S_mid=_mv(self.S_mid),
            S_out=_mv(self.S_out),
            R_mid=_mv(self.R_mid),
            R_out=_mv(self.R_out),
            cov_in=_mv(self.cov_in),
            cov_mid=_mv(self.cov_mid),
            HR_mid_out=_mv(self.HR_mid_out),
            HR_mid_in=_mv(self.HR_mid_in),
            HR_out_out=_mv(self.HR_out_out),
            HR_out_in=_mv(self.HR_out_in),
            HS_mid_out=_mv(self.HS_mid_out),
            HS_mid_in=_mv(self.HS_mid_in),
            HS_out_out=_mv(self.HS_out_out),
            HS_out_in=_mv(self.HS_out_in),
            R_in=_mv_opt(self.R_in),
            R_attn=_mv_opt(self.R_attn),
            HR_in_out=_mv_opt(self.HR_in_out),
            HR_in_in=_mv_opt(self.HR_in_in),
            HR_attn_out=_mv_opt(self.HR_attn_out),
            HR_attn_in=_mv_opt(self.HR_attn_in),
            gamma_in=_mv_opt(self.gamma_in),
            gamma_mid=_mv_opt(self.gamma_mid),
            basis=_mv_opt(self.basis),
            final_norm_weight=_mv_opt(self.final_norm_weight),
            final_norm_centred=self.final_norm_centred,
            is_bar=self.is_bar,
            is_probed=self.is_probed,
            r_target_layer=self.r_target_layer,
            split_half={k: list(v) for k, v in self.split_half.items()},
            mean_attn_rw=[_mv_opt(t) for t in self.mean_attn_rw],
            mean_mlp_rw=[_mv_opt(t) for t in self.mean_mlp_rw],
            mean_readout_rw=_mv_opt(self.mean_readout_rw),
        )


__all__ = [
    "COV_FLOOR",
    "TINY",
    "RSLenses",
    "Sums",
    "cov_norm",
    "covector",
    "embed_gram",
    "from_cov",
    "move_metric",
    "polar",
    "polar_matrix",
    "read_metric",
    "read_metric_matrix",
    "readout_gram",
    "to_vector",
    "unpack_metric",
    "vec_norm",
    "vector",
    "whiten_cov",
    "whiten_vec",
]
