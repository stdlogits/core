"""Full-covariance SPD residual metrics, dual R/S lens projections, and split-half accumulators.

Every layer reads the residual through an RMSNorm ``y = gamma * x / rms(x)`` (or LayerNorm,
which centres ``x`` first). Given the full covariance ``Sigma = Cov(x / rms(x))`` at a norm's
input and the norm's scale ``gamma``, the covariance in the unit-free norm frame is
``Sigma_y = D_{|gamma|} Sigma D_{|gamma|}``. Mapping its matrix square root back to the residual
yields the SPD residual metric:

    S = D_{|gamma|}^{-1} (D_{|gamma|} Sigma D_{|gamma|})^{1/2} D_{|gamma|}^{-1}

which is strictly covariant under per-coordinate rescalings ``x -> K x, gamma -> K^{-1} gamma``
(``S -> K S K``).

For dual lens reads:
- ``polar_matrix(K)`` computes ``(K K^T + floor * I)^{-1/2}`` normalized to unit mean diagonal
  (strictly invariant under orthogonal frame rotations ``K -> Q K Q^T``).
- ``read_metric_matrix(J, S, gram)`` computes ``G = S # Q^{-1} = L (L^T Q L + floor * I)^{-1/2} L^T``
  where ``L L^T = S`` and ``Q = J^T (W_bar_U^T W_bar_U) J``, floored at ``floor_frac`` of the
  mean excluding the top mode and normalized to unit median diagonal.
"""

from __future__ import annotations

import warnings
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from relp._device import f64_device, no_tf32
from relp.layers import CovCallback

TINY: float = 1e-12
COV_FLOOR: float = 1e-4
FLOOR: float = 0.1
_W_CACHE_MAX: int = 4


def _eigh_device(ref_device: torch.device, device: torch.device | str | None = None) -> torch.device:
    """Resolve FP64 eigendecomposition device: honor explicit ``device``, else ``f64_device(ref_device)``."""
    return f64_device(ref_device if device is None else device)


def _out_dtype(dtype: torch.dtype, device: torch.device) -> torch.dtype:
    """Preserve FP64 on CPU/CUDA when input is FP64; otherwise return FP32."""
    if dtype == torch.float64 and device.type != "mps":
        return torch.float64
    return torch.float32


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
        if device is not None:
            dev = torch.device(device)
            sums = {k: v.detach().to(device=dev, copy=True) for k, v in self.sums.items()}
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
                self.sums[k] = v.detach().to(dev)
        self.n_docs = [int(x) for x in state["n_docs"]]
        self.n_layers = int(self.sums["mid"].shape[1])
        self.d = int(self.sums["mid"].shape[2])
        return self

    def merge(self, other: Sums) -> Sums:
        """Merge ``other`` into ``self`` in place and return ``self``."""
        for k, v in other.sums.items():
            dst = self.sums[k]
            dst.add_(v.to(device=dst.device, dtype=dst.dtype))
        for h in (0, 1):
            self.n_docs[h] += other.n_docs[h]
        return self

    def record_count(self, half: int, n_positions: int, n_docs: int = 1) -> None:
        """Record ``n_positions`` valid positions (and ``n_docs`` documents) for split ``half``."""
        self.sums["n"][half] += float(n_positions)
        self.n_docs[half] += int(n_docs)

    def add(self, point: str, layer: int, x: torch.Tensor, half: int, centre: bool = False) -> None:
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
        self.sums[point][half, layer].add_(v.sum(dim=0).to(device=dev, dtype=dt))
        self.sums[point + "_xx"][half, layer].add_((v.T @ v).to(device=dev, dtype=dt))

    def cov_callback(self, half: int) -> CovCallback:
        """Create a :data:`relp.layers.CovCallback` fused into ``relp.linearize`` for one document."""
        counted = False

        def _cb(point: str, layer: int, x: torch.Tensor, centre: bool) -> None:
            nonlocal counted
            if x.numel() == 0:
                return
            self.add(point, layer, x, half, centre=centre)
            if not counted:
                self.record_count(half, int(x.reshape(-1, self.d).shape[0]), n_docs=1)
                counted = True

        return _cb

    def cov(
        self,
        halves: Sequence[int] = (0, 1),
        points: Sequence[str] = ("in", "mid"),
    ) -> dict[str, torch.Tensor]:
        """Compute centred residual covariances ``{"in": [L+1, d, d], "mid": [L, d, d]}`` layer by layer in FP64."""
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
        n0 = float(self.sums["n"][0].item())
        n1 = float(self.sums["n"][1].item())
        src_m = self.sums[point]
        src_xx = self.sums[f"{point}_xx"]
        L = int(src_m.shape[1])
        if not (n0 > 0.0 and n1 > 0.0):
            return [float("nan")] * L
        work = f64_device(src_m.device)
        n = n0 + n1
        out: list[float] = []
        for l in range(L):
            s_m0 = src_m[0, l].to(work).double()
            s_m1 = src_m[1, l].to(work).double()
            s_xx0 = src_xx[0, l].to(work).double()
            s_xx1 = src_xx[1, l].to(work).double()
            m0 = s_m0 / n0
            m1 = s_m1 / n1
            mm = (s_m0 + s_m1) / n
            c0 = s_xx0 / n0 - torch.outer(m0, m0)
            c1 = s_xx1 / n1 - torch.outer(m1, m1)
            cm = (s_xx0 + s_xx1) / n - torch.outer(mm, mm)
            c0 = 0.5 * (c0 + c0.T)
            c1 = 0.5 * (c1 + c1.T)
            cm = 0.5 * (cm + cm.T)
            out.append(float(((c0 - c1).norm() / cm.norm().clamp_min(TINY)).item()))
        return out


@torch.no_grad()
def from_cov(
    cov: torch.Tensor,
    gamma: torch.Tensor | None = None,
    *,
    floor_frac: float = COV_FLOOR,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(S, L, L_inv)`` from full residual covariance ``cov`` ``[d, d]`` and optional norm weight ``gamma`` ``[d]``.

    Computes ``S = D_{|gamma|}^{-1} (D_{|gamma|} Sigma D_{|gamma|})^{1/2} D_{|gamma|}^{-1}``
    (reducing cleanly to ``Sigma^{1/2}`` when ``gamma is None``), with invertible factor ``L``
    (``L @ L.T == S``) and ``L_inv`` (``L_inv @ L == I``, ``L_inv.T @ L_inv == S^{-1}``).
    Eigendecomposition runs in FP64 in the unit-free norm frame.
    """
    ref_dev = cov.device
    out_dt = _out_dtype(cov.dtype, ref_dev)
    d = int(cov.shape[0])
    work = _eigh_device(ref_dev, device)
    cov_d = cov.detach().to(work).double()
    cov_d = 0.5 * (cov_d + cov_d.T)

    if gamma is None:
        gd = torch.ones(d, device=work, dtype=torch.float64)
        inv_g = gd
        sig_y = cov_d
    else:
        g_abs = gamma.detach().to(work).double().abs()
        floor_g = (1e-6 * g_abs.median()).clamp_min(TINY)
        gd = g_abs.clamp_min(floor_g)
        inv_g = 1.0 / gd
        sig_y = gd[:, None] * cov_d * gd[None, :]
        sig_y = 0.5 * (sig_y + sig_y.T)

    lam, U = torch.linalg.eigh(sig_y)
    lam = lam.clamp_min(0.0)
    fl = max(float(floor_frac) * float(lam.mean().item()), TINY)
    lam_f = lam + fl

    S = inv_g[:, None] * ((U * lam_f.sqrt()) @ U.T) * inv_g[None, :]
    S = 0.5 * (S + S.T)
    L = inv_g[:, None] * (U * lam_f.pow(0.25))
    L_inv = (lam_f.pow(-0.25)[:, None] * U.T) * gd[None, :]

    S_out = S.to(device=ref_dev, dtype=out_dt)
    L_out = L.to(device=ref_dev, dtype=out_dt)
    L_inv_out = L_inv.to(device=ref_dev, dtype=out_dt)
    setattr(S_out, "_metric_pack", (L_out, L_inv_out))
    return S_out, L_out, L_inv_out


@torch.no_grad()
def unpack_metric(
    s2: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(L, L_inv)`` satisfying ``L @ L.T == s2`` and ``L_inv @ L == I``."""
    pack: tuple[torch.Tensor, torch.Tensor] | None = getattr(s2, "_metric_pack", None)
    if pack is not None and pack[0].device == s2.device and pack[0].dtype == s2.dtype:
        return pack
    dev = s2.device
    out_dt = _out_dtype(s2.dtype, dev)
    work = _eigh_device(dev, device)
    sd = s2.detach().to(work).double()
    sd = 0.5 * (sd + sd.T)
    diag = sd.diagonal().clamp_min(TINY).sqrt()
    corr = sd / (diag[:, None] * diag[None, :])
    lam, U = torch.linalg.eigh(0.5 * (corr + corr.T))
    lam_f = lam.clamp_min(TINY)
    L = (diag[:, None] * (U * lam_f.sqrt())).to(device=dev, dtype=out_dt)
    L_inv = ((lam_f.rsqrt()[:, None] * U.T) / diag[None, :]).to(device=dev, dtype=out_dt)
    setattr(s2, "_metric_pack", (L, L_inv))
    return L, L_inv


def move_metric(s2: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Move a metric tensor ``s2`` and any cached ``(L, L_inv)`` factors to ``device``."""
    dev = torch.device(device)
    out = s2.to(dev)
    pack: tuple[torch.Tensor, torch.Tensor] | None = getattr(s2, "_metric_pack", None)
    if pack is not None:
        setattr(out, "_metric_pack", (pack[0].to(dev), pack[1].to(dev)))
    return out


def vector(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Map covectors ``[..., d]`` to vectors via ``c @ S``."""
    return c @ s2.to(device=c.device, dtype=c.dtype)


def covector(v: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Map vectors ``[..., d]`` to covectors via ``v @ S^{-1}``."""
    _, L_inv = unpack_metric(s2)
    li = L_inv.to(device=v.device, dtype=v.dtype)
    return (v @ li.T) @ li


def whiten_cov(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Whiten covectors ``[..., d]`` by ``L`` (``L @ L.T == S``)."""
    L, _ = unpack_metric(s2)
    return c @ L.to(device=c.device, dtype=c.dtype)


def whiten_vec(v: torch.Tensor, s2: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Whiten vectors along ``dim`` by ``L_inv`` (``L_inv.T @ L_inv == S^{-1}``)."""
    d_ax = dim if dim >= 0 else v.dim() + dim
    _, L_inv = unpack_metric(s2)
    li = L_inv.to(device=v.device, dtype=v.dtype)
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
    v = c @ G.to(device=c.device, dtype=c.dtype)
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)


@torch.no_grad()
def polar_matrix(
    K: torch.Tensor,
    *,
    floor_frac: float = FLOOR,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[d, d]`` polar whitener ``(K K^T + floor * I)^{-1/2}`` normalized to unit mean diagonal.

    Strictly orthogonal-frame invariant (``K -> Q K Q^T`` maps ``P -> Q P Q^T``).
    """
    ref_dev = K.device
    out_dt = _out_dtype(K.dtype, ref_dev)
    work = _eigh_device(ref_dev, device)
    kd = K.detach().to(work).double()
    gram = kd @ kd.T
    kap, U = torch.linalg.eigh(0.5 * (gram + gram.T))
    kap = kap.clamp_min(0.0)
    fl = max(float(floor_frac) * float(kap.mean().item()), TINY)
    M = (U * (kap + fl).rsqrt().unsqueeze(0)) @ U.T
    M = 0.5 * (M + M.T)
    md = M.diagonal().mean().clamp_min(TINY)
    return (M / md).to(device=ref_dev, dtype=out_dt)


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
        g_w = final_norm_weight.detach().to(device=mm_dev, dtype=mm_dt)

    gram = torch.zeros(d, d, dtype=torch.float64, device=acc_dev)
    total = torch.zeros(d, dtype=torch.float64, device=acc_dev)
    with no_tf32():
        for s in range(0, n_rows, step):
            e = min(n_rows, s + step)
            block = W_U[s:e] if row_idx is None else W_U.index_select(0, row_idx[s:e])
            u = block.detach().to(device=mm_dev, dtype=mm_dt)
            if g_w is not None:
                u = u * g_w
            if centred:
                u = u - u.mean(dim=-1, keepdim=True)
            g_c = u.T @ u
            t_c = u.sum(dim=0)
            gram.add_(g_c.to(acc_dev).double())
            total.add_(t_c.to(acc_dev).double())

    mean = total / float(n_rows)
    out = gram - float(n_rows) * torch.outer(mean, mean)
    return 0.5 * (out + out.T)


@torch.no_grad()
def read_metric_matrix(
    J: torch.Tensor,
    S_metric: torch.Tensor,
    gram: torch.Tensor,
    *,
    floor_frac: float = FLOOR,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[d, d]`` R-lens read metric ``G = S # Q^{-1} = L (L^T Q L + floor * I)^{-1/2} L^T``.

    ``S_metric`` is the SPD residual metric ``S = D_{|gamma|}^{-1} (D_{|gamma|} Sigma D_{|gamma|})^{1/2} D_{|gamma|}^{-1}``
    from :func:`from_cov` (so ``L @ L.T == S``, with ``L = Sigma^{1/4}`` when ``gamma = 1``).
    ``Q = J^T gram J`` is the pulled-back readout Gram; eigenvalues of ``L^T Q L`` are floored at
    ``floor_frac`` of their mean excluding the top (offset) mode, and ``G`` is normalized to unit
    median diagonal.
    """
    ref_dev = J.device
    out_dt = _out_dtype(J.dtype, ref_dev)
    work = _eigh_device(ref_dev, device)

    Jd = J.detach().to(work).double()
    gram_d = gram.detach().to(work).double()
    Q = Jd.T @ gram_d @ Jd

    pack: tuple[torch.Tensor, torch.Tensor] | None = getattr(S_metric, "_metric_pack", None)
    if pack is not None:
        L = pack[0].detach().to(work).double()
    else:
        L = unpack_metric(S_metric, device=device)[0].detach().to(work).double()

    Qs = L.T @ Q @ L
    kap, U = torch.linalg.eigh(0.5 * (Qs + Qs.T))
    kap = kap.clamp_min(0.0)
    if kap.numel() > 1:
        km = float(kap[:-1].mean().item())
        base_mean = km if km > TINY else float(kap.mean().item())
    else:
        base_mean = float(kap.mean().item())
    fl = max(float(floor_frac) * base_mean, TINY)

    G = L @ ((U * (kap + fl).rsqrt().unsqueeze(0)) @ U.T) @ L.T
    G = 0.5 * (G + G.T)
    med = G.diagonal().median().clamp_min(TINY)
    return (G / med).to(device=ref_dev, dtype=out_dt)


polar = polar_matrix
read_metric = read_metric_matrix


@dataclass
class RSLenses:
    """In-memory dual S-lens (input space) and R-lens (output space) projection wrapper.

    Canonical site geometry for block ``l`` in ``0 .. L - 1``:
    - ``in[l]``: input to layer ``l``'s mixer (``S_in[0] = I`` or ``basis^T``, ``S_in[l] = S_out[l - 1]``;
      ``R_in[l]`` from ``R_in`` if present else ``R_out[l - 1]`` for ``l > 0``; ``cov_in[l]``, ``gamma_in[l]``).
    - ``mid[l]``: output of layer ``l``'s mixer / input to layer ``l``'s MLP (``S_mid[l]``, ``R_mid[l]``,
      ``cov_mid[l]``, ``gamma_mid[l]``).
    - ``out[l]``: output of layer ``l``'s MLP (``S_out[l]``, ``R_out[l]``, ``cov_in[l + 1]``, ``gamma_in[l + 1]``).
    - BAR models additionally populate ``R_attn[l]`` (reverse Jacobian from post-mixer cell accumulator)
      and ``R_in[l]`` (reverse Jacobian from mixer input).

    Sublayer shorthand in projection methods:
    - ``s_read(l, "attn", ...)`` / ``r_read(l, "attn", ...)`` read at ``in[l]`` (pairing ``R_in[l]`` with ``cov_in[l]``).
    - ``s_write(l, "attn", ...)`` / ``r_write(l, "attn", ...)`` write at ``mid[l]`` (or BAR ``R_attn[l]``).
    - ``s_read(l, "mlp", ...)`` / ``r_read(l, "mlp", ...)`` read at ``mid[l]`` (pairing ``R_mid[l]`` with ``cov_mid[l]``).
    - ``s_write(l, "mlp", ...)`` / ``r_write(l, "mlp", ...)`` write at ``out[l]`` (pairing ``R_out[l]`` with ``cov_in[l + 1]``).
    """

    S_mid: torch.Tensor
    S_out: torch.Tensor
    R_mid: torch.Tensor
    R_out: torch.Tensor
    cov_in: torch.Tensor
    cov_mid: torch.Tensor
    R_in: torch.Tensor | None = None
    R_attn: torch.Tensor | None = None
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
    _polar_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict, repr=False)
    _gram_cache: OrderedDict[
        tuple[Any, ...],
        tuple[tuple[weakref.ref[torch.Tensor], ...], torch.Tensor],
    ] = field(default_factory=OrderedDict, repr=False)
    _read_metric_cache: OrderedDict[
        tuple[Any, ...],
        tuple[tuple[weakref.ref[torch.Tensor], ...], dict[tuple[str, int], torch.Tensor]],
    ] = field(default_factory=OrderedDict, repr=False)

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
    ) -> tuple[Any, ...]:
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
        if point == "in":
            if l == 0:
                if self.basis is not None:
                    return self.basis.T.to(device=self.device, dtype=self.dtype)
                return torch.eye(self.d_model, device=self.device, dtype=self.dtype)
            return self.S_out[l - 1]
        if point == "mid":
            return self.S_mid[l]
        if point == "out":
            return self.S_out[l]
        raise ValueError(f"Unknown S-lens point {point!r}; expected 'in', 'mid', or 'out'")

    def _r_at(self, point: str, l: int) -> torch.Tensor:
        if point == "in":
            if self.R_in is not None:
                return self.R_in[l]
            if l > 0:
                return self.R_out[l - 1]
            raise ValueError(
                "R_in is not stored on this RSLenses instance, so layer 0 'in' R-lens is unavailable"
            )
        if point == "attn":
            return self.R_attn[l] if self.R_attn is not None else self.R_mid[l]
        if point == "mid":
            return self.R_mid[l]
        if point == "out":
            return self.R_out[l]
        raise ValueError(f"Unknown R-lens point {point!r}; expected 'in', 'attn', 'mid', or 'out'")

    def _cov_gamma_at(self, point: str, l: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        if point == "in":
            g = None if self.gamma_in is None else self.gamma_in[l]
            return self.cov_in[l], g
        if point == "mid":
            g = None if self.gamma_mid is None else self.gamma_mid[l]
            return self.cov_mid[l], g
        if point == "out":
            g = None if self.gamma_in is None else self.gamma_in[l + 1]
            return self.cov_in[l + 1], g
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

    def s_metric(self, point: str, l: int) -> torch.Tensor:
        """Cached SPD residual metric ``S`` at canonical point ``('in', 'mid', 'out')`` and layer ``l``."""
        key = (point, int(l))
        cached = self._metric_cache.get(key)
        if cached is not None:
            return cached
        cov, gamma = self._cov_gamma_at(point, l)
        S, _, _ = from_cov(cov, gamma)
        self._metric_cache[key] = S
        return S

    def polar(self, point: str, l: int) -> torch.Tensor:
        """Cached polar whitener ``polar_matrix(S)`` at ``(point, l)``; warns when ``self.is_probed``."""
        if self.is_probed:
            warnings.warn(
                "polar() called on a rank-deficient probed RSLenses (is_probed=True); "
                "polar whitening is approximate in the unprobed complement.",
                UserWarning,
                stacklevel=2,
            )
        key = (point, int(l))
        cached = self._polar_cache.get(key)
        if cached is not None:
            return cached
        P = polar_matrix(self._s_at(point, l))
        self._polar_cache[key] = P
        return P

    def _make_w_refs(
        self,
        w_key: tuple[Any, ...],
        W_U: torch.Tensor,
        kept: torch.Tensor | None,
        fnw: torch.Tensor | None,
    ) -> tuple[weakref.ref[torch.Tensor], ...] | None:
        self_ref = weakref.ref(self)

        def _evict(_r: weakref.ref[torch.Tensor]) -> None:
            owner = self_ref()
            if owner is not None:
                owner._gram_cache.pop(w_key, None)
                owner._read_metric_cache.pop(w_key, None)

        refs: list[weakref.ref[torch.Tensor]] = []
        for t in (W_U, kept, fnw):
            if t is not None:
                try:
                    refs.append(weakref.ref(t, _evict))
                except TypeError:
                    return None
        return tuple(refs)

    @staticmethod
    def _refs_match(
        refs: tuple[weakref.ref[torch.Tensor], ...],
        W_U: torch.Tensor,
        kept: torch.Tensor | None,
        fnw: torch.Tensor | None,
    ) -> bool:
        expected = tuple(t for t in (W_U, kept, fnw) if t is not None)
        if len(refs) != len(expected):
            return False
        return all(r() is t for r, t in zip(refs, expected, strict=True))

    def _gram_for(
        self,
        W_U: torch.Tensor,
        kept: torch.Tensor | None,
        final_norm_weight: torch.Tensor | None,
        centred: bool,
    ) -> tuple[tuple[Any, ...], torch.Tensor, torch.Tensor | None]:
        fnw = self.final_norm_weight if final_norm_weight is None else final_norm_weight
        w_key = self._w_cache_key(W_U, kept, fnw, centred)
        entry = self._gram_cache.get(w_key)
        if entry is not None:
            refs, gram = entry
            if self._refs_match(refs, W_U, kept, fnw):
                self._gram_cache.move_to_end(w_key)
                return w_key, gram, fnw
            self._gram_cache.pop(w_key, None)
            self._read_metric_cache.pop(w_key, None)
        gram = readout_gram(W_U, kept=kept, final_norm_weight=fnw, centred=centred)
        refs_new = self._make_w_refs(w_key, W_U, kept, fnw)
        if refs_new is not None:
            self._gram_cache[w_key] = (refs_new, gram)
            self._gram_cache.move_to_end(w_key)
            while len(self._gram_cache) > _W_CACHE_MAX:
                evicted_k, _ = self._gram_cache.popitem(last=False)
                self._read_metric_cache.pop(evicted_k, None)
        return w_key, gram, fnw

    def _read_metric_bucket(
        self,
        w_key: tuple[Any, ...],
        W_U: torch.Tensor,
        kept: torch.Tensor | None,
        fnw: torch.Tensor | None,
    ) -> dict[tuple[str, int], torch.Tensor] | None:
        entry = self._read_metric_cache.get(w_key)
        if entry is not None:
            refs, bucket = entry
            if self._refs_match(refs, W_U, kept, fnw):
                self._read_metric_cache.move_to_end(w_key)
                return bucket
            self._read_metric_cache.pop(w_key, None)
        refs_new = self._make_w_refs(w_key, W_U, kept, fnw)
        if refs_new is None:
            return None
        bucket = {}
        self._read_metric_cache[w_key] = (refs_new, bucket)
        self._read_metric_cache.move_to_end(w_key)
        while len(self._read_metric_cache) > _W_CACHE_MAX:
            self._read_metric_cache.popitem(last=False)
        return bucket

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
        """Cached ``read_metric_matrix(R, S_metric, gram)`` at canonical ``(point, l)``."""
        use_centred = self.final_norm_centred if centred is None else centred
        w_key, gram, fnw = self._gram_for(W_U, kept, final_norm_weight, use_centred)
        bucket = self._read_metric_bucket(w_key, W_U, kept, fnw)
        site_key = (point, int(l))
        G = None if bucket is None else bucket.get(site_key)
        if G is None:
            R = self._r_at(point, l)
            S_m = self.s_metric(point, l)
            eigh_dev = W_U.device if W_U.device.type == "cuda" else None
            G = read_metric_matrix(R, S_m, gram, device=eigh_dev)
            if bucket is not None:
                bucket[site_key] = G
        return G

    def _apply_embed(self, W_E: torch.Tensor, pull: torch.Tensor) -> torch.Tensor:
        """Project pulled-back S-covector(s) ``[..., d_in]`` against ``W_E`` ``[V, d_in or d_model]``."""
        v = pull
        if v.shape[-1] != W_E.shape[1] and self.basis is not None and W_E.shape[1] == self.d_model:
            v = v @ self.basis.to(device=v.device, dtype=v.dtype)
        return v.to(device=W_E.device, dtype=W_E.dtype) @ W_E.T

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
        v = vec.to(device=W_U.device, dtype=W_U.dtype)
        if use_centred:
            v = v - v.mean(dim=-1, keepdim=True)
        if fnw is not None:
            v = v * fnw.to(device=W_U.device, dtype=W_U.dtype)
        return v @ W_U.T

    def s_read_batch(self, l: int, site: str, W_read: torch.Tensor, W_E: torch.Tensor) -> torch.Tensor:
        """Batched S-lens read projection: ``W_read`` ``[K, d]`` -> ``[K, V]``."""
        if W_read.shape[0] == 0:
            return W_E.new_empty((0, int(W_E.shape[0])))
        pt = self._resolve_read_point(site)
        S = self._s_at(pt, l)
        pull = W_read.to(device=S.device, dtype=S.dtype) @ S
        return self._apply_embed(W_E, pull)

    def s_read(self, l: int, site: str, w_read: torch.Tensor, W_E: torch.Tensor) -> torch.Tensor:
        """S-lens read projection: ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
        if w_read.ndim == 1:
            return self.s_read_batch(l, site, w_read.unsqueeze(0), W_E).squeeze(0)
        return self.s_read_batch(l, site, w_read, W_E)

    def s_write_batch(self, l: int, site: str, W_write: torch.Tensor, W_E: torch.Tensor) -> torch.Tensor:
        """Batched S-lens write projection: ``W_write`` ``[K, d]`` -> ``[K, V]`` via ``polar(S)``."""
        if W_write.shape[0] == 0:
            return W_E.new_empty((0, int(W_E.shape[0])))
        pt = self._resolve_s_write_point(site)
        S = self._s_at(pt, l)
        P = self.polar(pt, l)
        pull = (W_write.to(device=S.device, dtype=S.dtype) @ P.to(device=S.device, dtype=S.dtype).T) @ S
        return self._apply_embed(W_E, pull)

    def s_write(self, l: int, site: str, w_write: torch.Tensor, W_E: torch.Tensor) -> torch.Tensor:
        """S-lens write projection: ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
        if w_write.ndim == 1:
            return self.s_write_batch(l, site, w_write.unsqueeze(0), W_E).squeeze(0)
        return self.s_write_batch(l, site, w_write, W_E)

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
        """Batched R-lens read projection: ``W_read`` ``[K, d]`` -> ``[K, V]`` via ``read_metric``."""
        if W_read.shape[0] == 0:
            return W_U.new_empty((0, int(W_U.shape[0])))
        pt = self._resolve_read_point(site)
        R = self._r_at(pt, l)
        G = self.read_metric(pt, l, W_U, kept=kept, final_norm_weight=final_norm_weight, centred=centred)
        vec = (W_read.to(device=R.device, dtype=R.dtype) @ G.to(device=R.device, dtype=R.dtype).T) @ R.T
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
        """R-lens read projection: ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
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
        """Batched R-lens write projection: ``W_write`` ``[K, d]`` -> ``[K, V]``."""
        if W_write.shape[0] == 0:
            return W_U.new_empty((0, int(W_U.shape[0])))
        pt = self._resolve_r_write_point(site)
        R = self._r_at(pt, l)
        vec = W_write.to(device=R.device, dtype=R.dtype) @ R.T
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
        """R-lens write projection: ``[d]`` -> ``[V]`` (or ``[K, d]`` -> ``[K, V]``)."""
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
        """Project a BAR router query ``[d]`` (or ``[K, d]``) into input token space via S-lens."""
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
            w_key, gram, fnw = self._gram_for(W_U, kept, final_norm_weight, use_centred)
            bucket = self._read_metric_bucket(w_key, W_U, kept, fnw)
            site_key = ("readout", -1)
            G = None if bucket is None else bucket.get(site_key)
            if G is None:
                cov = self.cov_in[-1]
                gamma = None if self.gamma_in is None else self.gamma_in[-1]
                S_m, _, _ = from_cov(cov, gamma)
                eye = torch.eye(self.d_model, device=self.device, dtype=self.dtype)
                eigh_dev = W_U.device if W_U.device.type == "cuda" else None
                G = read_metric_matrix(eye, S_m, gram, device=eigh_dev)
                if bucket is not None:
                    bucket[site_key] = G
            is_1d = router_q.ndim == 1
            q2 = router_q.unsqueeze(0) if is_1d else router_q
            vec = q2.to(device=G.device, dtype=G.dtype) @ G.T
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

        def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            if dev.type == "mps" and t.dtype == torch.float64:
                return t.float().to(dev)
            return t.to(dev)

        s_mid = _mv(self.S_mid)
        s_out = _mv(self.S_out)
        r_mid = _mv(self.R_mid)
        r_out = _mv(self.R_out)
        cov_in = _mv(self.cov_in)
        cov_mid = _mv(self.cov_mid)
        assert s_mid is not None and s_out is not None
        assert r_mid is not None and r_out is not None
        assert cov_in is not None and cov_mid is not None
        return RSLenses(
            S_mid=s_mid,
            S_out=s_out,
            R_mid=r_mid,
            R_out=r_out,
            cov_in=cov_in,
            cov_mid=cov_mid,
            R_in=_mv(self.R_in),
            R_attn=_mv(self.R_attn),
            gamma_in=_mv(self.gamma_in),
            gamma_mid=_mv(self.gamma_mid),
            basis=_mv(self.basis),
            final_norm_weight=_mv(self.final_norm_weight),
            final_norm_centred=self.final_norm_centred,
            is_bar=self.is_bar,
            is_probed=self.is_probed,
            r_target_layer=self.r_target_layer,
            split_half={k: list(v) for k, v in self.split_half.items()},
            mean_attn_rw=[_mv(t) for t in self.mean_attn_rw],
            mean_mlp_rw=[_mv(t) for t in self.mean_mlp_rw],
            mean_readout_rw=_mv(self.mean_readout_rw),
        )


__all__ = [
    "COV_FLOOR",
    "FLOOR",
    "TINY",
    "RSLenses",
    "Sums",
    "cov_norm",
    "covector",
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
