"""Pure-PyTorch basis-privilege, routing-geometry, and exact bGDN/bKDA unrolling diagnostics.

Provides:
- Haar-uniform orthogonal sampling (:func:`random_orthogonal`, with Mezzadri ``diag(R)`` sign fix)
- Per-unit distribution statistics (:func:`excess_kurtosis`, :func:`skewness`,
  :func:`participation_ratio`, :func:`pos_energy_frac`, :func:`unit_cleanliness`)
- QK dot-product concentration vs. orthogonal rotation control (:func:`qk_dot_concentration`)
- Bilinear routing matrix geometry (:func:`bilinear_matrix_stats`)
- Exact bTGA ``(Q_i, K_j)`` bias-variance pair credits (:func:`btga_pair_credits`)
- Exact triangular-solve bGDN unrolling (:class:`UnrolledBGDN`, :func:`unroll_bgdn`,
  :func:`bgdn_slot_to_ov_energy`)
- Exact triangular-solve bKDA unrolling (:class:`UnrolledBKDA`, :func:`unroll_bkda`,
  :func:`bkda_slot_to_ov_energy`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ._device import disable_autocast as _disable_autocast, f64_device, solve_triangular_lower_unit, work_dtype
from .gdn_ops import causal_mask, gdn_tril_mask
from .kda_ops import _KDA_SAFE_SPAN, _kda_chunk_gram_pair


def random_orthogonal(
    dim: int,
    *,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    batch_shape: tuple[int, ...] = (),
) -> torch.Tensor:
    """Sample Haar-uniform orthogonal matrix(es) of shape ``(*batch_shape, dim, dim)``.

    Uses QR factorization of i.i.d. standard normal matrices with the Mezzadri (2007)
    ``sign(diag(R))`` column sign correction so the distribution is truly Haar-uniform on ``O(dim)``.
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    target_dev = torch.device("cpu") if device is None else torch.device(device)
    if target_dev.type == "mps" and dtype == torch.float64:
        raise ValueError(
            "MPS does not support torch.float64; pass dtype=torch.float32 or device='cpu'."
        )

    shape = (*batch_shape, dim, dim)
    if generator is not None:
        sample_dev = generator.device
        sample_dtype = torch.float32 if sample_dev.type == "mps" else torch.float64
        a = torch.randn(shape, dtype=sample_dtype, device=sample_dev, generator=generator)
        qr_dev = f64_device(sample_dev)
        a_qr = a.to(device=qr_dev).to(dtype=torch.float64)
    else:
        qr_dev = f64_device(target_dev)
        a_qr = torch.randn(shape, dtype=torch.float64, device=qr_dev)

    q, r = torch.linalg.qr(a_qr)
    signs = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q_haar = q * signs.unsqueeze(-2)
    return q_haar.to(dtype=dtype).to(device=target_dev)


def excess_kurtosis(
    x: torch.Tensor,
    *,
    dim: int = 0,
    dead_tol: float = 1e-6,
) -> torch.Tensor:
    """Excess kurtosis along ``dim`` computed in FP64; dead channels (``var <= dead_tol**2``) yield NaN."""
    dev = f64_device(x.device)
    xf = x.detach().to(device=dev).to(dtype=torch.float64)
    centered = xf - xf.mean(dim=dim, keepdim=True)
    c2 = centered.square()
    var = c2.mean(dim=dim)
    m4 = c2.square().mean(dim=dim)
    dead = var <= (dead_tol**2)
    safe_var = torch.where(dead, torch.ones_like(var), var)
    return torch.where(dead, torch.full_like(var, float("nan")), m4 / safe_var.square() - 3.0)


def skewness(
    x: torch.Tensor,
    *,
    dim: int = 0,
    dead_tol: float = 1e-6,
) -> torch.Tensor:
    """Sample skewness ``m3 / std^3`` along ``dim`` in FP64; dead channels yield NaN."""
    dev = f64_device(x.device)
    xf = x.detach().to(device=dev).to(dtype=torch.float64)
    centered = xf - xf.mean(dim=dim, keepdim=True)
    c2 = centered.square()
    var = c2.mean(dim=dim)
    m3 = (c2 * centered).mean(dim=dim)
    dead = var <= (dead_tol**2)
    safe_var = torch.where(dead, torch.ones_like(var), var)
    return torch.where(dead, torch.full_like(var, float("nan")), m3 / (safe_var * safe_var.sqrt()))


def _kurtosis_and_skewness(
    xf: torch.Tensor,
    *,
    dim: int = 0,
    dead_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute excess kurtosis and sample skewness in one shared pass over FP64 ``xf``."""
    centered = xf - xf.mean(dim=dim, keepdim=True)
    c2 = centered.square()
    var = c2.mean(dim=dim)
    m3 = (c2 * centered).mean(dim=dim)
    m4 = c2.square().mean(dim=dim)
    dead = var <= (dead_tol**2)
    safe_var = torch.where(dead, torch.ones_like(var), var)
    nan_like = torch.full_like(var, float("nan"))
    kurt = torch.where(dead, nan_like, m4 / safe_var.square() - 3.0)
    skew = torch.where(dead, nan_like, m3 / (safe_var * safe_var.sqrt()))
    return kurt, skew


def participation_ratio(
    x: torch.Tensor,
    *,
    dim: int = -1,
    order: Literal["l2", "l1"] = "l2",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Participation ratio along ``dim``.

    - ``order='l2'``: ``(sum x^2)^2 / sum x^4`` (effective dimension of L2 energy)
    - ``order='l1'``: ``(sum |x|)^2 / sum x^2`` (L1/L2 effective support size)
    """
    if order not in ("l2", "l1"):
        raise ValueError(f"order must be 'l2' or 'l1', got {order!r}")
    w_dt = work_dtype(x.dtype)
    xw = x.detach().to(w_dt)
    if xw.shape[dim] == 0:
        return xw.sum(dim=dim)
    x_abs = xw.abs()
    scale = x_abs.amax(dim=dim, keepdim=True)
    nonzero = scale > 0.0
    xn = x_abs / torch.where(nonzero, scale, torch.ones_like(scale))
    if order == "l2":
        x2 = xn.square()
        res = x2.sum(dim=dim).square() / x2.square().sum(dim=dim).clamp_min(eps)
    else:
        res = xn.sum(dim=dim).square() / xn.square().sum(dim=dim).clamp_min(eps)
    return torch.where(nonzero.squeeze(dim), res, torch.zeros_like(res))


def pos_energy_frac(
    x: torch.Tensor,
    *,
    dim: int | tuple[int, ...] | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Fraction of squared energy carried by strictly positive entries."""
    w_dt = work_dtype(x.dtype)
    xw = x.detach().to(w_dt)
    if dim is None:
        if xw.numel() == 0:
            return torch.zeros((), dtype=w_dt, device=xw.device)
        scale = xw.abs().amax()
        nonzero = scale > 0.0
        xn = xw / torch.where(nonzero, scale, torch.ones_like(scale))
        res = xn.clamp_min(0.0).square().sum() / xn.square().sum().clamp_min(eps)
        return torch.where(nonzero, res, torch.zeros_like(res))
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    if (not dims and xw.numel() == 0) or any(xw.shape[d] == 0 for d in dims):
        return xw.sum(dim=dim)
    scale = xw.abs().amax(dim=dim, keepdim=True)
    nonzero = scale > 0.0
    xn = xw / torch.where(nonzero, scale, torch.ones_like(scale))
    res = xn.clamp_min(0.0).square().sum(dim=dim) / xn.square().sum(dim=dim).clamp_min(eps)
    return torch.where(nonzero.reshape(res.shape), res, torch.zeros_like(res))


def _quantiles_from_valid(values: torch.Tensor) -> tuple[float, float, float, float]:
    valid = values[~torch.isnan(values)]
    dead_frac = 1.0 - (valid.numel() / max(1, values.numel()))
    if valid.numel() == 0:
        return float("nan"), float("nan"), float("nan"), dead_frac
    qs = torch.tensor((0.5, 0.9), dtype=valid.dtype, device=valid.device)
    med, p90, mx = torch.cat((torch.quantile(valid, qs), valid.max().unsqueeze(0))).tolist()
    return float(med), float(p90), float(mx), dead_frac


def unit_cleanliness(
    acts: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    per_head: bool = False,
    dead_tol: float = 1e-6,
) -> dict[str, Any]:
    """Measure per-unit excess kurtosis, skewness, and positive energy vs. Haar rotation control.

    ``acts`` shape:
    - ``[N, C]`` when ``per_head=False``
    - ``[N, H, D_h]`` when ``per_head=True`` (rotates independently within each head)
    """
    dev = f64_device(acts.device)
    xf = acts.detach().to(device=dev).to(dtype=torch.float64)
    if per_head:
        if xf.ndim != 3:
            raise ValueError(f"per_head=True expects 3D tensor [N, H, D_h], got shape {tuple(xf.shape)}")
        n, h, d_h = xf.shape
        flat = xf.reshape(n, h * d_h)
        raw_kurt, raw_skew = _kurtosis_and_skewness(flat, dead_tol=dead_tol)
        rot_mats = random_orthogonal(
            d_h, generator=generator, dtype=torch.float64, device=dev, batch_shape=(h,)
        )
        rot_flat = torch.einsum("nhd,hde->nhe", xf, rot_mats).reshape(n, h * d_h)
        rot_kurt = excess_kurtosis(rot_flat, dead_tol=dead_tol)
    else:
        if xf.ndim != 2:
            raise ValueError(f"per_head=False expects 2D tensor [N, C], got shape {tuple(xf.shape)}")
        raw_kurt, raw_skew = _kurtosis_and_skewness(xf, dead_tol=dead_tol)
        rot_mat = random_orthogonal(
            xf.shape[-1], generator=generator, dtype=torch.float64, device=dev
        )
        rot_kurt = excess_kurtosis(xf @ rot_mat, dead_tol=dead_tol)

    k_med, k_p90, k_max, dead_frac = _quantiles_from_valid(raw_kurt)
    s_med, _, _, _ = _quantiles_from_valid(raw_skew)
    r_med, r_p90, _, _ = _quantiles_from_valid(rot_kurt)
    return {
        "kurt_med": k_med,
        "kurt_p90": k_p90,
        "kurt_max": k_max,
        "skew_med": s_med,
        "rot_kurt_med": r_med,
        "rot_kurt_p90": r_p90,
        "pos_energy_frac": float(pos_energy_frac(xf).item()),
        "dead_frac": dead_frac,
        "per_unit_kurt": [float(v) for v in raw_kurt.tolist()],
    }


def _diagonal_concentration_head(
    qh: torch.Tensor,
    kh: torch.Tensor,
    k_take: int,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked exact top-1 and top-k L1 mass fraction for one diagonal head ``[B, T, D_h]``."""
    b, t_q, d_h = qh.shape
    t_k = kh.shape[1]
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    top1_acc = torch.zeros((), dtype=torch.float64, device=qh.device)
    topk_acc = torch.zeros((), dtype=torch.float64, device=qh.device)
    if b == 0 or t_q == 0 or t_k == 0:
        return top1_acc, topk_acc
    target_elems = 8 * 1024 * 1024  # ~64 MiB in FP64
    if chunk_size is not None:
        q_chunk = min(t_q, chunk_size)
        k_chunk = min(t_k, max(1, target_elems // max(1, q_chunk * d_h)))
    else:
        k_chunk = min(t_k, max(1, target_elems // max(1, d_h)))
        q_chunk = min(t_q, max(1, target_elems // max(1, k_chunk * d_h)))
    per_seq_elems = max(1, q_chunk * k_chunk * d_h)
    b_chunk = min(b, max(1, target_elems // per_seq_elems))

    qh_abs = qh.abs()
    kh_abs = kh.abs()

    total_pairs = b * t_q * t_k
    k_eff = max(1, k_take)
    for b0 in range(0, b, b_chunk):
        qb = qh_abs[b0 : b0 + b_chunk]  # [cb, t_q, D_h]
        kb = kh_abs[b0 : b0 + b_chunk]  # [cb, t_k, D_h]
        for q0 in range(0, t_q, q_chunk):
            q_blk = qb[:, q0 : q0 + q_chunk]  # [cb, cq, D_h]
            for k0 in range(0, t_k, k_chunk):
                k_blk = kb[:, k0 : k0 + k_chunk]  # [cb, ck, D_h]
                prod = q_blk[:, :, None, :] * k_blk[:, None, :, :]  # [cb, cq, ck, D_h]
                denom = prod.sum(dim=-1).clamp_min(1e-12)
                top_vals = prod.topk(k_eff, dim=-1, sorted=False).values
                top1_acc += (top_vals.max(dim=-1).values / denom).sum()
                if k_take > 0:
                    topk_acc += (top_vals.sum(dim=-1) / denom).sum()
    norm = max(1, total_pairs)
    return top1_acc / norm, topk_acc / norm


def _bilinear_concentration_head(
    qh: torch.Tensor,
    kh: torch.Tensor,
    bh: torch.Tensor,
    k_take: int,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked exact top-1 and top-k L1 mass fraction for one bilinear head ``[B, T, D_h]``.

    Uses exact algebraic reductions:
    - Denominator ``sum_{a,b} |q_a| |B_{a,b}| |k_b| = (|q| @ |B|) @ |k|^T``.
    - Top-``k`` candidates: since ``|k_b| >= 0`` scales column ``b`` monotonically, the global
      top-``k`` over all ``D_h^2`` pairs must belong to the per-column top-``min(k, D_h)``
      entries of ``|q_a| * |B_{a,b}|``, reducing candidate width from ``D_h^2`` to ``k_col * D_h``.
    """
    b, t_q, d_h = qh.shape
    t_k = kh.shape[1]
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    top1_acc = torch.zeros((), dtype=torch.float64, device=qh.device)
    topk_acc = torch.zeros((), dtype=torch.float64, device=qh.device)
    if b == 0 or t_q == 0 or t_k == 0:
        return top1_acc, topk_acc
    k_eff = max(1, k_take)
    k_col = min(k_eff, d_h)
    cand_width = k_col * d_h
    dd = d_h * d_h
    target_elems = 8 * 1024 * 1024  # ~64 MiB in FP64
    max_q_for_mat = max(1, target_elems // max(1, dd))
    if chunk_size is not None:
        q_chunk = min(t_q, chunk_size)
        k_chunk = min(t_k, max(1, target_elems // max(1, q_chunk * cand_width)))
    else:
        k_chunk = min(t_k, max(1, target_elems // max(1, cand_width)))
        q_chunk = min(t_q, max_q_for_mat, max(1, target_elems // max(1, k_chunk * cand_width)))
    per_seq_elems = max(1, q_chunk * dd, q_chunk * k_chunk * cand_width)
    b_chunk = min(b, max(1, target_elems // per_seq_elems))

    qh_abs = qh.abs()
    kh_abs = kh.abs()
    bh_abs = bh.abs()

    total_pairs = b * t_q * t_k
    for b0 in range(0, b, b_chunk):
        qb = qh_abs[b0 : b0 + b_chunk]  # [cb, t_q, D_h]
        kb = kh_abs[b0 : b0 + b_chunk]  # [cb, t_k, D_h]
        for q0 in range(0, t_q, q_chunk):
            q_blk = qb[:, q0 : q0 + q_chunk]  # [cb, cq, D_h]
            qb_sum = q_blk @ bh_abs  # [cb, cq, D_h]
            qb_mat = q_blk[:, :, :, None] * bh_abs[None, None, :, :]  # [cb, cq, D_h, D_h]
            col_top = (
                qb_mat
                if k_col == d_h
                else qb_mat.topk(k_col, dim=2, sorted=False).values
            )  # [cb, cq, k_col, D_h]
            for k0 in range(0, t_k, k_chunk):
                k_blk = kb[:, k0 : k0 + k_chunk]  # [cb, ck, D_h]
                denom = torch.matmul(qb_sum, k_blk.transpose(-1, -2)).clamp_min(1e-12)
                cand = (col_top[:, :, None, :, :] * k_blk[:, None, :, None, :]).flatten(-2)
                top_vals = cand.topk(k_eff, dim=-1, sorted=False).values
                top1_acc += (top_vals.max(dim=-1).values / denom).sum()
                if k_take > 0:
                    topk_acc += (top_vals.sum(dim=-1) / denom).sum()
    norm = max(1, total_pairs)
    return top1_acc / norm, topk_acc / norm


def qk_dot_concentration(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    qk_bilinear: torch.Tensor | None = None,
    top_k: int | None = None,
    max_pairs: int = 1024,
    chunk_size: int | None = None,
) -> dict[str, float | int]:
    """Fraction of QK score L1 mass in top-1 and top-k terms, vs. Haar-rotated control.

    ``q``: ``[B, T, H, D_h]``, ``k``: ``[B, T, H_kv, D_h]``, optional ``qk_bilinear``: ``[H, D_h, D_h]``.

    - For diagonal TGA (``qk_bilinear=None``), terms are ``q_c * k_c`` over ``D_h`` channels and the
      control rotates both sides by a shared per-head ``R_h`` (preserving exact dot products).
    - For bilinear bTGA (``qk_bilinear`` given), terms are ``q_a * B_{h,a,b} * k_b`` over ``D_h^2``
      pairs and the control applies independent per-head ``(R_q, R_k)`` as
      ``(q R_q)(R_q^T B R_k)(k R_k)^T`` (preserving exact bilinear scores).
    """
    dev = f64_device(q.device)
    qf = q.detach().to(device=dev).to(dtype=torch.float64)
    kf = k.detach().to(device=dev).to(dtype=torch.float64)
    b, _t, h, d_h = qf.shape
    h_kv = kf.shape[2]
    if h_kv < 1 or h % h_kv != 0:
        raise ValueError(f"q heads ({h}) must be divisible by k heads ({h_kv})")
    rep = h // h_kv

    if b > max_pairs:
        qf = qf[:max_pairs]
        kf = kf[:max_pairs]

    if top_k is not None and top_k < 0:
        raise ValueError(f"top_k must be >= 0 when provided, got {top_k}")
    max_terms = d_h if qk_bilinear is None else d_h * d_h
    k_take = min(3, d_h) if top_k is None else min(top_k, max_terms)

    top1_sum = torch.zeros((), dtype=torch.float64, device=dev)
    topk_sum = torch.zeros((), dtype=torch.float64, device=dev)
    rot_top1_sum = torch.zeros((), dtype=torch.float64, device=dev)
    rot_topk_sum = torch.zeros((), dtype=torch.float64, device=dev)

    if qk_bilinear is None:
        rots = random_orthogonal(
            d_h, generator=generator, dtype=torch.float64, device=dev, batch_shape=(h,)
        )
        for hi in range(h):
            qh = qf[:, :, hi, :]
            kh = kf[:, :, hi // rep, :]
            t1, tk = _diagonal_concentration_head(qh, kh, k_take, chunk_size=chunk_size)
            top1_sum += t1
            topk_sum += tk

            r = rots[hi]
            qr = qh @ r
            kr = kh @ r
            rt1, rtk = _diagonal_concentration_head(qr, kr, k_take, chunk_size=chunk_size)
            rot_top1_sum += rt1
            rot_topk_sum += rtk
    else:
        bf = qk_bilinear.detach().to(device=dev).to(dtype=torch.float64)
        rqs = random_orthogonal(
            d_h, generator=generator, dtype=torch.float64, device=dev, batch_shape=(h,)
        )
        rks = random_orthogonal(
            d_h, generator=generator, dtype=torch.float64, device=dev, batch_shape=(h,)
        )
        for hi in range(h):
            qh = qf[:, :, hi, :]
            kh = kf[:, :, hi // rep, :]
            bh = bf[hi]
            t1, tk = _bilinear_concentration_head(qh, kh, bh, k_take, chunk_size=chunk_size)
            top1_sum += t1
            topk_sum += tk

            rq = rqs[hi]
            rk = rks[hi]
            qr = qh @ rq
            kr = kh @ rk
            br = rq.T @ bh @ rk
            rt1, rtk = _bilinear_concentration_head(qr, kr, br, k_take, chunk_size=chunk_size)
            rot_top1_sum += rt1
            rot_topk_sum += rtk

    top1, topk, rot_top1, rot_topk = (
        torch.stack((top1_sum, topk_sum, rot_top1_sum, rot_topk_sum)) / max(1, h)
    ).tolist()
    return {
        "top_k": k_take,
        "top1_dot": float(top1),
        "topk_dot": float(topk),
        "rot_top1_dot": float(rot_top1),
        "rot_topk_dot": float(rot_topk),
    }


def bilinear_matrix_stats(b_mat: torch.Tensor) -> dict[str, float]:
    """Structural geometry diagnostics for per-head bilinear routing matrices ``B_h [H, D, D]``."""
    dev = f64_device(b_mat.device)
    bf = b_mat.detach().to(device=dev).to(dtype=torch.float64)
    if bf.ndim == 2:
        bf = bf.unsqueeze(0)
    if bf.ndim != 3 or bf.shape[-1] != bf.shape[-2]:
        raise ValueError(f"Expected [H, D, D] or [D, D] matrix, got shape {tuple(b_mat.shape)}")
    _, d_h, _ = bf.shape
    keys = (
        "off_diag_frac",
        "diag_E",
        "cos_to_eye",
        "neg_frac",
        "neg_E",
        "row_top1_energy",
        "col_top1_energy",
        "row_pr",
        "col_pr",
        "sv_pr",
        "eff_rank_frac",
    )
    if bf.shape[0] == 0 or d_h < 1:
        return {k: float("nan") for k in keys}

    bf_abs = bf.abs()
    mat_scale = bf_abs.amax(dim=(-2, -1), keepdim=True)
    nonzero_mat = mat_scale > 0.0
    bf_n = bf / torch.where(nonzero_mat, mat_scale, torch.ones_like(mat_scale))
    nonzero = nonzero_mat.squeeze(-1).squeeze(-1)
    zeros = torch.zeros_like(nonzero, dtype=torch.float64)

    sq = bf_n.square()
    total = sq.sum(dim=(-2, -1)).clamp_min(1e-12)
    diag = torch.diagonal(bf_n, dim1=-2, dim2=-1)
    diag_sq = diag.square().sum(dim=-1)

    diag_e = torch.where(nonzero, diag_sq / total, zeros)
    off_diag_frac = torch.where(nonzero, 1.0 - diag_e, zeros)
    cos_to_eye = torch.where(nonzero, diag.sum(dim=-1) / (total.sqrt() * math.sqrt(d_h)), zeros)

    neg_mask = bf < 0.0
    neg_frac = neg_mask.to(torch.float64).mean(dim=(-2, -1))
    neg_e = torch.where(nonzero, (sq * neg_mask.to(torch.float64)).sum(dim=(-2, -1)) / total, zeros)

    bf_n_abs = bf_n.abs()
    row_scale = bf_n_abs.amax(dim=-1, keepdim=True)
    row_nz = row_scale > 0.0
    row_sq = (bf_n_abs / torch.where(row_nz, row_scale, torch.ones_like(row_scale))).square()
    row_e = row_sq.sum(dim=-1).clamp_min(1e-12)
    row_nz_1d = row_nz.squeeze(-1)
    row_zeros = torch.zeros_like(row_e)
    row_top1 = torch.where(row_nz_1d, row_sq.max(dim=-1).values / row_e, row_zeros).mean(dim=-1)
    row_pr = torch.where(
        row_nz_1d, row_e.square() / row_sq.square().sum(dim=-1).clamp_min(1e-12), row_zeros
    ).mean(dim=-1)

    col_scale = bf_n_abs.amax(dim=-2, keepdim=True)
    col_nz = col_scale > 0.0
    col_sq = (bf_n_abs / torch.where(col_nz, col_scale, torch.ones_like(col_scale))).square()
    col_e = col_sq.sum(dim=-2).clamp_min(1e-12)
    col_nz_1d = col_nz.squeeze(-2)
    col_zeros = torch.zeros_like(col_e)
    col_top1 = torch.where(col_nz_1d, col_sq.max(dim=-2).values / col_e, col_zeros).mean(dim=-1)
    col_pr = torch.where(
        col_nz_1d, col_e.square() / col_sq.square().sum(dim=-2).clamp_min(1e-12), col_zeros
    ).mean(dim=-1)

    sv = torch.linalg.svdvals(bf_n)
    sv_scale = sv.amax(dim=-1, keepdim=True)
    sv_nz = sv_scale > 0.0
    sv_n = sv / torch.where(sv_nz, sv_scale, torch.ones_like(sv_scale))
    sv_sq = sv_n.square()
    sv_sum = sv_sq.sum(dim=-1)
    sv_nz_1d = sv_nz.squeeze(-1)
    sv_pr = torch.where(
        sv_nz_1d, sv_sum.square() / sv_sq.square().sum(dim=-1).clamp_min(1e-12), zeros
    )
    p_sv = sv_sq / sv_sum.unsqueeze(-1).clamp_min(1e-12)
    ent = -(p_sv * p_sv.clamp_min(1e-12).log()).sum(dim=-1)
    eff_rank_frac = torch.where(nonzero, ent.exp() / d_h, zeros)

    vals = torch.stack(
        (
            off_diag_frac.mean(),
            diag_e.mean(),
            cos_to_eye.mean(),
            neg_frac.mean(),
            neg_e.mean(),
            row_top1.mean(),
            col_top1.mean(),
            row_pr.mean(),
            col_pr.mean(),
            sv_pr.mean(),
            eff_rank_frac.mean(),
        )
    ).tolist()
    return {k: float(v) for k, v in zip(keys, vals)}


@torch.no_grad()
def btga_pair_credits(
    q: torch.Tensor,
    k: torch.Tensor,
    attn_weights: torch.Tensor,
    qk_bilinear: torch.Tensor | None = None,
    *,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-``(Q_i, K_j)`` attention-neuron pair credits ``[H, D, D]`` for a bTGA layer.

    Computes both:
    - ``rms_credit[h, i, j]``: attention-weighted RMS of the uniform-centered score contribution
      ``(B_h[i, j] / sqrt(D)) * q_{t, i} * (k_{s, j} - E_unif[k_j])``, computed in ``O(B*H*T*D^2)``
      via the exact bias-variance identity
      ``E_A[(k - k_unif)^2] = (E_A[k^2] - E_A[k]^2) + (E_A[k] - k_unif)^2``.
      Identically zero for any constant key neuron, and maximal on 1-hot hard selection.
    - ``signed_credit[h, i, j]``: mean attention lift
      ``(B_h[i, j] / sqrt(D)) * E[q_{t, i} * (E_A[k_j] - E_unif[k_j])]``.
    """
    dev = attn_weights.device
    w_dt = work_dtype(q.dtype)
    B, T, H, D = q.shape
    if D == 0:
        empty = torch.zeros((H, 0, 0), dtype=w_dt, device=dev)
        return empty, empty.clone()
    with _disable_autocast(dev):
        qf = q.to(device=dev, dtype=w_dt).permute(0, 2, 1, 3)  # [B, H, T, D]
        kf = k.to(device=dev, dtype=w_dt).permute(0, 2, 1, 3)  # [B, H_kv, T, D]
        if kf.shape[1] != H:
            if kf.shape[1] < 1 or H % kf.shape[1] != 0:
                raise ValueError(f"q heads ({H}) must be divisible by k heads ({kf.shape[1]})")
            kf = kf.repeat_interleave(H // kf.shape[1], dim=1)
        Af = attn_weights.to(device=dev, dtype=w_dt)  # [B, H, T, T]

        if qk_bilinear is None:
            B_h = torch.eye(D, dtype=w_dt, device=dev).unsqueeze(0).expand(H, D, D)
        else:
            B_h = qk_bilinear.to(device=dev, dtype=w_dt)

        # Shift keys by their per-sequence mean before variance/mean computation.
        # For any constant shift c, k_s - k_unif = (k_s - c) - (k_unif - c), so this is
        # mathematically identical while eliminating catastrophic cancellation on constant
        # or large-DC-offset key neurons.
        kf_shifted = kf - kf.mean(dim=2, keepdim=True)
        if causal:
            denom = torch.arange(1, T + 1, dtype=w_dt, device=dev).view(1, 1, T, 1)
            k_unif = kf_shifted.cumsum(dim=2) / denom
        else:
            k_unif = torch.zeros_like(kf_shifted)

        k_mean = torch.matmul(Af, kf_shifted)
        k2_mean = torch.matmul(Af, kf_shifted.square())
        k_dev2 = (k2_mean - k_mean.square()).clamp_min(0.0) + (k_mean - k_unif).square()

        scale = D**-0.5
        inv_bt = 1.0 / max(1, B * T)
        qf_h = qf.permute(1, 0, 2, 3).reshape(H, B * T, D)
        kd_h = k_dev2.permute(1, 0, 2, 3).reshape(H, B * T, D)
        pair_ms = torch.bmm(qf_h.square().transpose(1, 2), kd_h) * inv_bt
        rms_credit = (B_h.abs() * scale) * pair_ms.clamp_min(0.0).sqrt()

        km_h = (k_mean - k_unif).permute(1, 0, 2, 3).reshape(H, B * T, D)
        lift = torch.bmm(qf_h.transpose(1, 2), km_h) * inv_bt
        signed_credit = (B_h * scale) * lift
    return rms_credit, signed_credit


@dataclass
class UnrolledBGDN:
    """Exact unrolled bGDN recurrence state (``o_raw = (A @ v_act).transpose(1, 2)``)."""

    A: torch.Tensor                  # [B, H, T, T] effective causal mixing matrix
    u: torch.Tensor                  # [B, H, T, D_v] pseudo-values L^{-1} diag(beta) v_act
    q_routed: torch.Tensor           # [B, H, T, D_k] L2-normalized routed queries q @ B_h
    k: torch.Tensor                  # [B, H, T, D_k] L2-normalized keys
    v_act: torch.Tensor              # [B, H, T, D_v] activated values
    alpha: torch.Tensor              # [B, H, T] exp(decay) in (0, 1]
    beta: torch.Tensor               # [B, H, T] update step in (0, 2)
    gc: torch.Tensor                 # [B, H, T] cumulative log decay
    gam: torch.Tensor                # [B, H, T, T] exp(gc_t - gc_s) for s <= t, 0 for s > t
    o_raw: torch.Tensor              # [B, T, H, D_v] pre-RMSNorm recurrence output
    inv_rms_o: torch.Tensor          # [B, T, H, 1] output RMSNorm inverse scale
    scale: float = 1.0               # query scale factor used in A and o_raw
    g_pre: torch.Tensor | None = None        # optional [B, T, H, D_v] pre-sigmoid gate logits
    output_norm: torch.Tensor | None = None  # optional [D_v] output RMSNorm gain


@torch.no_grad()
def unroll_bgdn(
    q_routed: torch.Tensor,
    k: torch.Tensor,
    v_act: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    *,
    g_pre: torch.Tensor | None = None,
    output_norm: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
) -> UnrolledBGDN:
    """Exact pure-tensor bGDN unrolling via triangular solve ``A = W L^{-1} diag(beta)``.

    Supports native GVA (``H_v % H_k == 0``) where ``q_routed`` and ``k`` have ``H_k`` heads
    while ``v_act``, ``decay``, ``beta``, and ``g_pre`` have ``H_v`` heads.

    Args:
        q_routed: Routed queries ``[B, H_k, T, D_k]`` (before ``D_k ** -0.5`` scaling).
        k: L2-normalized keys ``[B, H_k, T, D_k]``.
        v_act: Activated values ``[B, H_v, T, D_v]``.
        decay: Log-decay ``[B, H_v, T]`` (``<= 0``).
        beta: Update step ``[B, H_v, T]`` in ``(0, 2)``.
        g_pre: Optional pre-sigmoid output gate logits ``[B, T, H_v, D_v]`` or ``[B, T, H_v * D_v]``.
        output_norm: Optional per-channel output RMSNorm weight ``[D_v]``.
        scale: Query scale factor (defaults to ``D_k ** -0.5``).
        eps: RMSNorm epsilon.
    """
    dev = q_routed.device
    w_dt = work_dtype(q_routed.dtype)
    B, H_k, T, D_k = q_routed.shape
    if k.shape[1] != H_k:
        raise ValueError(
            f"q_routed and k must have the same number of heads, got {H_k} and {k.shape[1]}"
        )
    H_v = v_act.shape[1]
    if H_k < 1 or H_v < 1 or H_v % H_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({H_v}) must be a positive multiple of num_k_heads ({H_k})"
        )
    rep = H_v // H_k
    D_v = v_act.shape[-1]
    sc = (1.0 if D_k == 0 else D_k**-0.5) if scale is None else float(scale)

    with _disable_autocast(dev):
        qr = q_routed.to(device=dev, dtype=w_dt)
        kh = k.to(device=dev, dtype=w_dt)
        vh = v_act.to(device=dev, dtype=w_dt)
        g = decay.to(device=dev, dtype=w_dt)
        bt = beta.to(device=dev, dtype=w_dt)

        alpha = g.exp()
        # Clamp below underflow threshold (-105 for FP32, -750 for FP64) before cumsum so
        # hard resets never overflow to -inf and never wipe out FP32 mantissa bits.
        g_floor = -105.0 if w_dt == torch.float32 else -750.0
        g_safe = g.clamp_min(g_floor)
        gc = g_safe.cumsum(dim=-1)

        tril = gdn_tril_mask(T, dev, w_dt)
        gam64: torch.Tensor | None = None
        if T == 0 or B == 0:
            gam = g.new_empty((B, H_v, T, T))
        else:
            gc_max = gc.amax(dim=-1, keepdim=True)
            gc_min = gc.amin(dim=-1, keepdim=True)
            max_span_t = (gc_max - gc_min).amax()
            if w_dt == torch.float32:
                max_span, g_min_val, g_max_val = torch.stack(
                    (max_span_t, g.amin(), g.amax())
                ).tolist()
            else:
                max_span = float(max_span_t.item())
                g_min_val = 0.0
                g_max_val = 0.0
            if max_span <= _KDA_SAFE_SPAN and g_max_val <= 0.0:
                mid = 0.5 * (gc_max + gc_min)
                ep = (gc - mid).exp()
                en = (mid - gc).exp()
                gam = (ep.unsqueeze(-1) * en.unsqueeze(-2)) * tril
            elif w_dt == torch.float32 and (
                g_min_val <= -50.0 or g_max_val > 0.0 or max_span > 256.0
            ):
                # Hard-reset / positive-rise / huge-span regime in FP32: accumulate differences
                # in FP64 so large negative resets don't swallow small decays and positive rises
                # exceeding FP32 exp range don't turn 0 * inf into NaN before multiplying kk/qk.
                dev64 = f64_device(dev)
                gc64 = g_safe.to(device=dev64).to(dtype=torch.float64).cumsum(dim=-1)
                upper64 = causal_mask(T, dev64)
                gam64 = (
                    (gc64.unsqueeze(-1) - gc64.unsqueeze(-2))
                    .masked_fill(upper64, float("-inf"))
                    .exp()
                )
                gam = gam64.to(device=dev, dtype=w_dt)
            else:
                upper = causal_mask(T, dev)
                gam = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()

        if gam64 is not None:
            dev64 = gam64.device
            kh64 = kh.to(device=dev64).to(dtype=torch.float64)
            qr64 = (qr * sc).to(device=dev64).to(dtype=torch.float64)
            kk64 = torch.matmul(kh64, kh64.transpose(-1, -2))
            qk64 = torch.matmul(qr64, kh64.transpose(-1, -2))
            if rep > 1:
                kk64 = kk64.unsqueeze(2).expand(B, H_k, rep, T, T).reshape(B, H_v, T, T)
                qk64 = qk64.unsqueeze(2).expand(B, H_k, rep, T, T).reshape(B, H_v, T, T)
            bt64 = bt.to(device=dev64).to(dtype=torch.float64)
            L_mat = (bt64[..., None] * (kk64 * gam64)).to(device=dev, dtype=w_dt)
            W_mat = (qk64 * gam64).to(device=dev, dtype=w_dt)
        else:
            kk = torch.matmul(kh, kh.transpose(-1, -2))
            qk = torch.matmul(qr * sc, kh.transpose(-1, -2))
            if rep > 1:
                kk = kk.unsqueeze(2).expand(B, H_k, rep, T, T).reshape(B, H_v, T, T)
                qk = qk.unsqueeze(2).expand(B, H_k, rep, T, T).reshape(B, H_v, T, T)
            L_mat = bt[..., None] * (kk * gam)
            W_mat = qk * gam
        if T > 0:
            L_mat.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        if dev.type == "mps":
            eye = torch.eye(T, dtype=w_dt, device=dev)
            L_inv = solve_triangular_lower_unit(L_mat, eye.expand_as(L_mat))
            M_mat = L_inv * bt[..., None, :]
            A_gdn = torch.matmul(W_mat, M_mat)
            u_pseudo = torch.matmul(M_mat, vh)
        else:
            Y = torch.linalg.solve_triangular(
                L_mat.mT, W_mat.mT, upper=True, unitriangular=True
            )
            A_gdn = Y.mT * bt[..., None, :]
            u_pseudo = torch.linalg.solve_triangular(
                L_mat, bt[..., None] * vh, upper=False, unitriangular=True
            )

        o_raw = torch.matmul(A_gdn, vh).transpose(1, 2)  # [B, T, H_v, D_v]
        inv_rms_o = torch.rsqrt(o_raw.square().mean(dim=-1, keepdim=True) + eps)

        g_pre_4d: torch.Tensor | None = None
        if g_pre is not None:
            g_pre_4d = g_pre.to(device=dev, dtype=w_dt).reshape(B, T, H_v, D_v)
        on_w: torch.Tensor | None = (
            None if output_norm is None else output_norm.to(device=dev, dtype=w_dt)
        )

    return UnrolledBGDN(
        A=A_gdn,
        u=u_pseudo,
        q_routed=qr,
        k=kh,
        v_act=vh,
        alpha=alpha,
        beta=bt,
        gc=gc,
        gam=gam,
        o_raw=o_raw,
        inv_rms_o=inv_rms_o,
        scale=sc,
        g_pre=g_pre_4d,
        output_norm=on_w,
    )


@torch.no_grad()
def bgdn_slot_to_ov_energy(
    un: UnrolledBGDN,
    *,
    include_gate_and_norm: bool = True,
    scale: float | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact per-QK-slot -> OV-channel transport RMS matrix ``[H_v, D_k, D_v]``.

    For each value head ``h`` (with key/query head ``h // (H_v // H_k)`` under GVA), QK slot ``c``
    contributes ``(q_routed[t, c] * scale) * sum_{r <= t} gam[t, r] * k[r, c] * u[r, j]``
    to pre-norm OV channel ``j`` (summing over ``c`` reproduces ``un.o_raw`` identically).
    When ``include_gate_and_norm=True`` and ``un.g_pre`` is present, multiplies by
    ``sigmoid(g_pre) * inv_rms_o * output_norm`` before taking RMS over ``(B, T)``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    B, H_k, T, D_k = un.q_routed.shape
    H_v = un.u.shape[1]
    if H_k < 1 or H_v < 1 or H_v % H_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({H_v}) must be a positive multiple of num_k_heads ({H_k})"
        )
    rep = H_v // H_k
    D_v = un.u.shape[-1]
    sc = un.scale if scale is None else float(scale)
    w_dt = work_dtype(un.u.dtype)
    dev = un.u.device

    out = torch.zeros((H_v, D_k, D_v), dtype=w_dt, device=dev)
    if B == 0 or T == 0:
        return out

    with _disable_autocast(dev):
        gam = un.gam.to(w_dt)
        uh = un.u.to(w_dt)

        g_sc: torch.Tensor | None = None
        if include_gate_and_norm and un.g_pre is not None:
            factor = torch.sigmoid(un.g_pre.to(w_dt)) * un.inv_rms_o.to(w_dt)
            if un.output_norm is not None:
                factor = factor * un.output_norm.to(w_dt)
            g_sc = factor.permute(0, 2, 1, 3).contiguous()  # [B, H_v, T, D_v]

        t_chunk = 64
        norm = max(1, B * T)
        use_cpu_cumsum = dev.type == "cpu" and (
            w_dt == torch.float64 or float(un.gc.abs().amax().item()) <= 1e3
        )
        if use_cpu_cumsum:
            gc = un.gc.to(w_dt)
            qr_ct = (un.q_routed.to(w_dt) * sc).transpose(-1, -2).contiguous()  # [B, H_k, D_k, T]
            kh_ct = un.k.to(w_dt).transpose(-1, -2).contiguous()  # [B, H_k, D_k, T]
            for c0 in range(0, D_k, chunk_size):
                c1 = min(D_k, c0 + chunk_size)
                cc = c1 - c0
                energy_acc = torch.zeros((H_v, cc, D_v), dtype=w_dt, device=dev)
                state: torch.Tensor | None = None
                for t0 in range(0, T, t_chunk):
                    t1 = min(T, t0 + t_chunk)
                    tc = t1 - t0
                    kh_blk = kh_ct[:, :, c0:c1, t0:t1]
                    qr_blk = qr_ct[:, :, c0:c1, t0:t1]
                    if rep > 1:
                        kh_blk = (
                            kh_blk.unsqueeze(2)
                            .expand(B, H_k, rep, cc, tc)
                            .reshape(B, H_v, cc, tc)
                        )
                        qr_blk = (
                            qr_blk.unsqueeze(2)
                            .expand(B, H_k, rep, cc, tc)
                            .reshape(B, H_v, cc, tc)
                        )
                    ku = kh_blk.unsqueeze(-1) * uh[:, :, t0:t1, :].unsqueeze(2)
                    gc_blk = gc[:, :, t0:t1]
                    gc_max = gc_blk.amax(dim=-1, keepdim=True)
                    gc_min = gc_blk.amin(dim=-1, keepdim=True)
                    if tc > 1 and float((gc_max - gc_min).amax().item()) <= _KDA_SAFE_SPAN:
                        mid = 0.5 * (gc_max + gc_min)
                        e_pos = (gc_blk - mid).exp()[:, :, None, :, None]
                        e_neg = (mid - gc_blk).exp()[:, :, None, :, None]
                        local = (ku * e_neg).cumsum(dim=3)
                        local.mul_(e_pos)
                    else:
                        local = torch.matmul(
                            gam[:, :, t0:t1, t0:t1].unsqueeze(2), ku
                        )
                    if state is not None:
                        d_prev = gam[:, :, t0:t1, t0 - 1]
                        local.addcmul_(d_prev[:, :, None, :, None], state.unsqueeze(3))
                    if t1 < T:
                        state = local[:, :, :, -1, :].clone()
                    local.mul_(qr_blk.unsqueeze(-1))
                    if g_sc is not None:
                        local.mul_(g_sc[:, :, t0:t1, :].unsqueeze(2))
                    local.square_()
                    energy_acc.add_(local.sum(dim=(0, 3)))
                out[:, c0:c1, :] = (energy_acc / norm).sqrt()
        else:
            qr = un.q_routed.to(w_dt) * sc
            kh = un.k.to(w_dt)
            for c0 in range(0, D_k, chunk_size):
                c1 = min(D_k, c0 + chunk_size)
                cc = c1 - c0
                energy_acc = torch.zeros((H_v, cc, D_v), dtype=w_dt, device=dev)
                state = None
                for t0 in range(0, T, t_chunk):
                    t1 = min(T, t0 + t_chunk)
                    tc = t1 - t0
                    kh_blk = kh[:, :, t0:t1, c0:c1]
                    qr_blk = qr[:, :, t0:t1, c0:c1]
                    if rep > 1:
                        kh_blk = (
                            kh_blk.unsqueeze(2)
                            .expand(B, H_k, rep, tc, cc)
                            .reshape(B, H_v, tc, cc)
                        )
                        qr_blk = (
                            qr_blk.unsqueeze(2)
                            .expand(B, H_k, rep, tc, cc)
                            .reshape(B, H_v, tc, cc)
                        )
                    ku = (kh_blk.unsqueeze(-1) * uh[:, :, t0:t1, None, :]).reshape(
                        B, H_v, tc, cc * D_v
                    )
                    local = torch.matmul(gam[:, :, t0:t1, t0:t1], ku).view(B, H_v, tc, cc, D_v)
                    if state is not None:
                        d_prev = gam[:, :, t0:t1, t0 - 1]
                        local.addcmul_(d_prev[:, :, :, None, None], state[:, :, None, :, :])
                    if t1 < T:
                        state = local[:, :, -1, :, :].clone()
                    local.mul_(qr_blk.unsqueeze(-1))
                    if g_sc is not None:
                        local.mul_(g_sc[:, :, t0:t1, None, :])
                    local.square_()
                    energy_acc.add_(local.sum(dim=(0, 2)))
                out[:, c0:c1, :] = (energy_acc / norm).sqrt()
    return out


@dataclass
class UnrolledBKDA:
    """Exact unrolled bKDA recurrence state (``o_raw = (A @ v_act).transpose(1, 2)``)."""

    A: torch.Tensor                  # [B, H_v, T, T] effective causal mixing matrix
    u: torch.Tensor                  # [B, H_v, T, D_v] pseudo-values L^{-1} diag(beta) v_act
    q_routed: torch.Tensor           # [B, H_k, T, D_k] L2-normalized routed queries q @ B_h
    k: torch.Tensor                  # [B, H_k, T, D_k] L2-normalized keys
    v_act: torch.Tensor              # [B, H_v, T, D_v] activated values
    alpha: torch.Tensor              # [B, H_v, T, D_k] exp(decay) in (0, 1]
    beta: torch.Tensor               # [B, H_v, T] update step in (0, 2)
    gc: torch.Tensor                 # [B, H_v, T, D_k] cumulative per-channel log decay
    o_raw: torch.Tensor              # [B, T, H_v, D_v] pre-RMSNorm recurrence output
    inv_rms_o: torch.Tensor          # [B, T, H_v, 1] output RMSNorm inverse scale
    scale: float = 1.0               # query scale factor used during unrolling
    g_pre: torch.Tensor | None = None        # optional [B, T, H_v, D_v] pre-sigmoid gate logits
    output_norm: torch.Tensor | None = None  # optional [D_v] output RMSNorm gain


@torch.no_grad()
def unroll_bkda(
    q_routed: torch.Tensor,
    k: torch.Tensor,
    v_act: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    *,
    g_pre: torch.Tensor | None = None,
    output_norm: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
) -> UnrolledBKDA:
    """Exact pure-tensor bKDA unrolling via triangular solve ``A = W L^{-1} diag(beta)``.

    Supports native GVA (``H_v % H_k == 0``) where ``q_routed`` and ``k`` have ``H_k`` heads
    while ``v_act``, per-channel ``decay`` (``[B, H_v, T, D_k]``), ``beta`` (``[B, H_v, T]``),
    and ``g_pre`` have ``H_v`` heads.
    """
    dev = q_routed.device
    w_dt = work_dtype(q_routed.dtype)
    B, H_k, T, D_k = q_routed.shape
    if k.shape[1] != H_k:
        raise ValueError(
            f"q_routed and k must have the same number of heads, got {H_k} and {k.shape[1]}"
        )
    H_v = v_act.shape[1]
    if H_k < 1 or H_v < 1 or H_v % H_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({H_v}) must be a positive multiple of num_k_heads ({H_k})"
        )
    if decay.shape != (B, H_v, T, D_k):
        raise ValueError(
            f"decay must have shape {(B, H_v, T, D_k)}, got {tuple(decay.shape)}"
        )
    rep = H_v // H_k
    D_v = v_act.shape[-1]
    sc = (1.0 if D_k == 0 else D_k**-0.5) if scale is None else float(scale)

    with _disable_autocast(dev):
        qr = q_routed.to(device=dev, dtype=w_dt)
        kh = k.to(device=dev, dtype=w_dt)
        vh = v_act.to(device=dev, dtype=w_dt)
        g = decay.to(device=dev, dtype=w_dt)
        bt = beta.to(device=dev, dtype=w_dt)

        alpha = g.exp()
        g_floor = -105.0 if w_dt == torch.float32 else -750.0
        g_safe = g.clamp_min(g_floor)
        gc = g_safe.cumsum(dim=2)  # [B, H_v, T, D_k]

        BH = B * H_v
        qr_v = (qr * sc) if rep == 1 else (qr * sc).repeat_interleave(rep, dim=1)
        kh_v = kh if rep == 1 else kh.repeat_interleave(rep, dim=1)

        if B > 0 and T > 1 and D_k > 0:
            # Fuse min/max/span checks into a single host sync and forward leaf=T when safe so
            # _kda_chunk_gram_pair skips its own redundant _pick_adaptive_leaves sync on MPS.
            g_min_v, g_max_v, max_span_v = torch.stack(
                (g.amin(), g.amax(), (gc.amax(dim=2) - gc.amin(dim=2)).amax())
            ).tolist()
        else:
            g_min_v, g_max_v, max_span_v = 0.0, 0.0, 0.0

        if (
            w_dt == torch.float32
            and B > 0
            and T > 1
            and D_k > 0
            and (g_min_v <= -50.0 or g_max_v > 0.0 or max_span_v > 256.0)
        ):
            # Hard-reset / positive-rise / huge-span FP32 regime: run cumsum + Gram in FP64 so
            # large negative resets don't wipe out subsequent small-decay mantissa bits.
            dev64 = f64_device(dev)
            g64 = g_safe.to(device=dev64).to(dtype=torch.float64)
            gc64 = g64.cumsum(dim=2)
            kk64, w64 = _kda_chunk_gram_pair(
                kh_v.reshape(BH, T, D_k).to(device=dev64).to(dtype=torch.float64),
                qr_v.reshape(BH, T, D_k).to(device=dev64).to(dtype=torch.float64),
                gc64.reshape(BH, T, D_k),
                gc=g64.reshape(BH, T, D_k),
            )
            assert w64 is not None
            kk_dec = kk64.to(device=dev, dtype=w_dt).view(B, H_v, T, T)
            W_mat = w64.to(device=dev, dtype=w_dt).view(B, H_v, T, T)
        else:
            fast_leaf: int | None = T if (g_max_v <= 0.0 and max_span_v <= _KDA_SAFE_SPAN) else None
            fast_mono: bool | None = True if g_max_v <= 0.0 else None
            kk_flat, w_flat = _kda_chunk_gram_pair(
                kh_v.reshape(BH, T, D_k),
                qr_v.reshape(BH, T, D_k),
                gc.reshape(BH, T, D_k),
                gc=g_safe.reshape(BH, T, D_k),
                leaf=fast_leaf,
                monotonic=fast_mono,
            )
            assert w_flat is not None
            kk_dec = kk_flat.view(B, H_v, T, T)
            W_mat = w_flat.view(B, H_v, T, T)

        L_mat = bt[..., None] * kk_dec
        if T > 0:
            L_mat.diagonal(dim1=-2, dim2=-1).fill_(1.0)

        if dev.type == "mps":
            eye = torch.eye(T, dtype=w_dt, device=dev)
            L_inv = solve_triangular_lower_unit(L_mat, eye.expand_as(L_mat))
            M_mat = L_inv * bt[..., None, :]
            A_kda = torch.matmul(W_mat, M_mat)
            u_pseudo = torch.matmul(M_mat, vh)
        else:
            Y = torch.linalg.solve_triangular(
                L_mat.mT, W_mat.mT, upper=True, unitriangular=True
            )
            A_kda = Y.mT * bt[..., None, :]
            u_pseudo = torch.linalg.solve_triangular(
                L_mat, bt[..., None] * vh, upper=False, unitriangular=True
            )

        o_raw = torch.matmul(A_kda, vh).transpose(1, 2)  # [B, T, H_v, D_v]
        inv_rms_o = torch.rsqrt(o_raw.square().mean(dim=-1, keepdim=True) + eps)

        g_pre_4d: torch.Tensor | None = None
        if g_pre is not None:
            g_pre_4d = g_pre.to(device=dev, dtype=w_dt).reshape(B, T, H_v, D_v)
        on_w: torch.Tensor | None = (
            None if output_norm is None else output_norm.to(device=dev, dtype=w_dt)
        )

    return UnrolledBKDA(
        A=A_kda,
        u=u_pseudo,
        q_routed=qr,
        k=kh,
        v_act=vh,
        alpha=alpha,
        beta=bt,
        gc=gc,
        o_raw=o_raw,
        inv_rms_o=inv_rms_o,
        scale=sc,
        g_pre=g_pre_4d,
        output_norm=on_w,
    )


@torch.no_grad()
def bkda_slot_to_ov_energy(
    un: UnrolledBKDA,
    *,
    include_gate_and_norm: bool = True,
    scale: float | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact per-QK-slot -> OV-channel transport RMS matrix ``[H_v, D_k, D_v]`` for bKDA.

    For each value head ``h`` (key/query head ``h // (H_v // H_k)`` under GVA), QK slot ``c``
    contributes ``(q_routed[t, c] * scale) * sum_{r <= t} exp(gc[t, c] - gc[r, c]) * k[r, c] * u[r, j]``
    to pre-norm OV channel ``j`` (summing over ``c`` reproduces ``un.o_raw`` identically).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    B, H_k, T, D_k = un.q_routed.shape
    H_v = un.u.shape[1]
    if H_k < 1 or H_v < 1 or H_v % H_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({H_v}) must be a positive multiple of num_k_heads ({H_k})"
        )
    rep = H_v // H_k
    D_v = un.u.shape[-1]
    sc = un.scale if scale is None else float(scale)
    w_dt = work_dtype(un.u.dtype)
    dev = un.u.device

    out = torch.zeros((H_v, D_k, D_v), dtype=w_dt, device=dev)
    if B == 0 or T == 0:
        return out

    with _disable_autocast(dev):
        # When accumulated hard resets push FP32 un.gc past ~1e3, recompute gc in FP64 from
        # exact alpha = exp(g) so subsequent small decays retain full FP32 precision.
        if w_dt == torch.float32 and un.gc.numel() > 0 and float(un.gc.abs().amax().item()) > 1e3:
            dev64 = f64_device(dev)
            g64_re = (
                un.alpha.to(device=dev64)
                .to(dtype=torch.float64)
                .clamp_min(1e-45)
                .log()
                .clamp_min(-105.0)
            )
            gc_ct_hi = g64_re.cumsum(dim=2).transpose(-1, -2).contiguous()  # [B, H_v, D_k, T] fp64
            gc_ct = None
        else:
            gc_ct_hi = None
            # Pre-transpose slots ahead of time ([B, H, D_k, T]) so batched matmul runs over [B, H_v, cc, tc, ...].
            gc_ct = un.gc.to(w_dt).transpose(-1, -2).contiguous()  # [B, H_v, D_k, T]
        qr_ct = (un.q_routed.to(w_dt) * sc).transpose(-1, -2).contiguous()  # [B, H_k, D_k, T]
        kh_ct = un.k.to(w_dt).transpose(-1, -2).contiguous()  # [B, H_k, D_k, T]
        uh = un.u.to(w_dt)  # [B, H_v, T, D_v]

        g_sc: torch.Tensor | None = None
        if include_gate_and_norm and un.g_pre is not None:
            factor = torch.sigmoid(un.g_pre.to(w_dt)) * un.inv_rms_o.to(w_dt)
            if un.output_norm is not None:
                factor = factor * un.output_norm.to(w_dt)
            g_sc = factor.permute(0, 2, 1, 3).contiguous()  # [B, H_v, T, D_v]

        t_chunk = 64
        norm = max(1, B * T)
        # Precompute per-time-block midpoint safety in a single upfront host sync so both CPU and
        # MPS use the O(T) midpoint-cumsum path (avoiding 5D gam_local allocations and per-block syncs).
        block_midpoint_ok: list[bool] = []
        if gc_ct_hi is None and gc_ct is not None and D_k > 0:
            span_checks: list[torch.Tensor] = []
            for t0 in range(0, T, t_chunk):
                t1 = min(T, t0 + t_chunk)
                if t1 - t0 > 1:
                    gb = gc_ct[:, :, :, t0:t1]
                    span_checks.append((gb.amax(dim=-1) - gb.amin(dim=-1)).amax())
                else:
                    span_checks.append(gc_ct.new_zeros(()))
            span_vals = torch.stack(span_checks).tolist() if span_checks else []
            block_midpoint_ok = [v <= _KDA_SAFE_SPAN for v in span_vals]
        for c0 in range(0, D_k, chunk_size):
            c1 = min(D_k, c0 + chunk_size)
            cc = c1 - c0
            energy_acc = torch.zeros((H_v, cc, D_v), dtype=w_dt, device=dev)
            state: torch.Tensor | None = None
            for b_idx, t0 in enumerate(range(0, T, t_chunk)):
                t1 = min(T, t0 + t_chunk)
                tc = t1 - t0
                kh_blk = kh_ct[:, :, c0:c1, t0:t1]
                qr_blk = qr_ct[:, :, c0:c1, t0:t1]
                if rep > 1:
                    kh_blk = kh_blk.unsqueeze(2).expand(B, H_k, rep, cc, tc).reshape(
                        B, H_v, cc, tc
                    )
                    qr_blk = qr_blk.unsqueeze(2).expand(B, H_k, rep, cc, tc).reshape(
                        B, H_v, cc, tc
                    )
                ku = kh_blk.unsqueeze(-1) * uh[:, :, t0:t1, :].unsqueeze(2)  # [B, H_v, cc, tc, D_v]
                if gc_ct_hi is not None:
                    gc_blk_hi = gc_ct_hi[:, :, c0:c1, t0:t1]
                    upper64 = causal_mask(tc, gc_blk_hi.device)[None, None, None, :, :]
                    gam_local = (
                        (gc_blk_hi.unsqueeze(-1) - gc_blk_hi.unsqueeze(-2))
                        .masked_fill(upper64, float("-inf"))
                        .exp()
                        .to(device=dev, dtype=w_dt)
                    )
                    local = torch.matmul(gam_local, ku)
                    if state is not None:
                        d_prev = (
                            (gc_blk_hi - gc_ct_hi[:, :, c0:c1, t0 - 1 : t0])
                            .exp()
                            .to(device=dev, dtype=w_dt)
                        )
                        local.addcmul_(d_prev.unsqueeze(-1), state.unsqueeze(3))
                else:
                    assert gc_ct is not None
                    gc_blk = gc_ct[:, :, c0:c1, t0:t1]  # [B, H_v, cc, tc]
                    use_midpoint = tc > 1 and bool(block_midpoint_ok[b_idx])
                    if use_midpoint:
                        gc_max = gc_blk.amax(dim=-1, keepdim=True)
                        gc_min = gc_blk.amin(dim=-1, keepdim=True)
                        mid = 0.5 * (gc_max + gc_min)
                        e_pos = (gc_blk - mid).exp().unsqueeze(-1)
                        e_neg = (mid - gc_blk).exp().unsqueeze(-1)
                        local = (ku * e_neg).cumsum(dim=3)
                        local.mul_(e_pos)
                    else:
                        upper_mask = causal_mask(tc, dev)[None, None, None, :, :]
                        gam_local = (
                            (gc_blk.unsqueeze(-1) - gc_blk.unsqueeze(-2))
                            .masked_fill(upper_mask, float("-inf"))
                            .exp()
                        )  # [B, H_v, cc, tc, tc]
                        local = torch.matmul(gam_local, ku)  # [B, H_v, cc, tc, D_v]
                    if state is not None:
                        d_prev = (gc_blk - gc_ct[:, :, c0:c1, t0 - 1 : t0]).exp()  # [B, H_v, cc, tc]
                        local.addcmul_(d_prev.unsqueeze(-1), state.unsqueeze(3))
                if t1 < T:
                    state = local[:, :, :, -1, :].clone()
                local.mul_(qr_blk.unsqueeze(-1))
                if g_sc is not None:
                    local.mul_(g_sc[:, :, t0:t1, :].unsqueeze(2))
                local.square_()
                energy_acc.add_(local.sum(dim=(0, 3)))
            out[:, c0:c1, :] = (energy_acc / norm).sqrt()
    return out
