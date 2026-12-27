"""Pure-PyTorch basis-privilege, routing-geometry, and exact bGDN unrolling diagnostics.

Provides:
- Haar-uniform orthogonal sampling (:func:`random_orthogonal`, with Mezzadri ``diag(R)`` sign fix)
- Per-unit distribution statistics (:func:`excess_kurtosis`, :func:`skewness`,
  :func:`participation_ratio`, :func:`pos_energy_frac`, :func:`unit_cleanliness`)
- QK dot-product concentration vs. orthogonal rotation control (:func:`qk_dot_concentration`)
- Bilinear routing matrix geometry (:func:`bilinear_matrix_stats`)
- Exact bTGA ``(Q_i, K_j)`` bias-variance pair credits (:func:`btga_pair_credits`)
- Exact triangular-solve bGDN unrolling (:class:`UnrolledBGDN`, :func:`unroll_bgdn`,
  :func:`bgdn_slot_to_ov_energy`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ._device import f64_device, solve_triangular_lower_unit, work_dtype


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
    var = centered.square().mean(dim=dim)
    m4 = centered.pow(4).mean(dim=dim)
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
    var = centered.square().mean(dim=dim)
    m3 = centered.pow(3).mean(dim=dim)
    dead = var <= (dead_tol**2)
    safe_var = torch.where(dead, torch.ones_like(var), var)
    return torch.where(dead, torch.full_like(var, float("nan")), m3 / safe_var.pow(1.5))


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
    w_dt = work_dtype(x.dtype)
    xw = x.detach().to(w_dt)
    if order == "l2":
        x2 = xw.square()
        return x2.sum(dim=dim).square() / x2.square().sum(dim=dim).clamp_min(eps)
    if order == "l1":
        return xw.abs().sum(dim=dim).square() / xw.square().sum(dim=dim).clamp_min(eps)
    raise ValueError(f"order must be 'l2' or 'l1', got {order!r}")


def pos_energy_frac(
    x: torch.Tensor,
    *,
    dim: int | tuple[int, ...] | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Fraction of squared energy carried by strictly positive entries."""
    w_dt = work_dtype(x.dtype)
    xw = x.detach().to(w_dt)
    pos_sq = xw.clamp_min(0.0).square()
    tot_sq = xw.square()
    if dim is None:
        return pos_sq.sum() / tot_sq.sum().clamp_min(eps)
    return pos_sq.sum(dim=dim) / tot_sq.sum(dim=dim).clamp_min(eps)


def _quantiles_from_valid(values: torch.Tensor) -> tuple[float, float, float, float]:
    valid = values[~torch.isnan(values)]
    dead_frac = 1.0 - (valid.numel() / max(1, values.numel()))
    if valid.numel() == 0:
        return float("nan"), float("nan"), float("nan"), dead_frac
    med = float(torch.quantile(valid, 0.5).item())
    p90 = float(torch.quantile(valid, 0.9).item())
    mx = float(valid.max().item())
    return med, p90, mx, dead_frac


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
        raw_kurt = excess_kurtosis(flat, dead_tol=dead_tol)
        raw_skew = skewness(flat, dead_tol=dead_tol)
        rot_mats = random_orthogonal(
            d_h, generator=generator, dtype=torch.float64, device=dev, batch_shape=(h,)
        )
        rot_flat = torch.einsum("nhd,hde->nhe", xf, rot_mats).reshape(n, h * d_h)
        rot_kurt = excess_kurtosis(rot_flat, dead_tol=dead_tol)
    else:
        if xf.ndim != 2:
            raise ValueError(f"per_head=False expects 2D tensor [N, C], got shape {tuple(xf.shape)}")
        raw_kurt = excess_kurtosis(xf, dead_tol=dead_tol)
        raw_skew = skewness(xf, dead_tol=dead_tol)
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

    qh_abs = qh.abs()
    kh_abs = kh.abs()

    total_pairs = b * t_q * t_k
    for bi in range(b):
        qb = qh_abs[bi]
        kb = kh_abs[bi]
        for q0 in range(0, t_q, q_chunk):
            q_blk = qb[q0 : q0 + q_chunk]  # [cq, D_h]
            for k0 in range(0, t_k, k_chunk):
                k_blk = kb[k0 : k0 + k_chunk]  # [ck, D_h]
                prod = q_blk[:, None, :] * k_blk[None, :, :]  # [cq, ck, D_h]
                denom = prod.sum(dim=-1).clamp_min(1e-12)
                top1_acc += (prod.max(dim=-1).values / denom).sum()
                topk_acc += (prod.topk(k_take, dim=-1).values.sum(dim=-1) / denom).sum()
    norm = max(1, total_pairs)
    return top1_acc / norm, topk_acc / norm


def _bilinear_concentration_head(
    qh: torch.Tensor,
    kh: torch.Tensor,
    bh: torch.Tensor,
    k_take: int,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked exact top-1 and top-k L1 mass fraction for one bilinear head ``[B, T, D_h]``."""
    b, t_q, d_h = qh.shape
    t_k = kh.shape[1]
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    top1_acc = torch.zeros((), dtype=torch.float64, device=qh.device)
    topk_acc = torch.zeros((), dtype=torch.float64, device=qh.device)
    if b == 0 or t_q == 0 or t_k == 0:
        return top1_acc, topk_acc
    dd = d_h * d_h
    target_elems = 8 * 1024 * 1024  # ~64 MiB in FP64
    if chunk_size is not None:
        q_chunk = min(t_q, chunk_size)
        k_chunk = min(t_k, max(1, target_elems // max(1, q_chunk * dd)))
    else:
        k_chunk = min(t_k, max(1, target_elems // max(1, dd)))
        q_chunk = min(t_q, max(1, target_elems // max(1, k_chunk * dd)))

    qh_abs = qh.abs()
    kh_abs = kh.abs()
    bh_abs = bh.abs()

    total_pairs = b * t_q * t_k
    for bi in range(b):
        qb = qh_abs[bi]
        kb = kh_abs[bi]
        for q0 in range(0, t_q, q_chunk):
            q_blk = qb[q0 : q0 + q_chunk]  # [cq, D_h]
            qb_mat = q_blk[:, :, None] * bh_abs[None, :, :]  # [cq, D_h, D_h]
            for k0 in range(0, t_k, k_chunk):
                k_blk = kb[k0 : k0 + k_chunk]  # [ck, D_h]
                prod = (qb_mat[:, None, :, :] * k_blk[None, :, None, :]).flatten(-2)
                denom = prod.sum(dim=-1).clamp_min(1e-12)
                top1_acc += (prod.max(dim=-1).values / denom).sum()
                topk_acc += (prod.topk(k_take, dim=-1).values.sum(dim=-1) / denom).sum()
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
    if h_kv != h:
        if h_kv < 1 or h % h_kv != 0:
            raise ValueError(f"q heads ({h}) must be divisible by k heads ({h_kv})")
        kf = kf.repeat_interleave(h // h_kv, dim=2)

    if b > max_pairs:
        qf = qf[:max_pairs]
        kf = kf[:max_pairs]

    max_terms = d_h if qk_bilinear is None else d_h * d_h
    k_take = min(3, d_h) if top_k is None else min(top_k, max_terms)

    top1_sum = torch.zeros((), dtype=torch.float64, device=dev)
    topk_sum = torch.zeros((), dtype=torch.float64, device=dev)
    rot_top1_sum = torch.zeros((), dtype=torch.float64, device=dev)
    rot_topk_sum = torch.zeros((), dtype=torch.float64, device=dev)

    if qk_bilinear is None:
        for hi in range(h):
            qh = qf[:, :, hi, :]
            kh = kf[:, :, hi, :]
            t1, tk = _diagonal_concentration_head(qh, kh, k_take, chunk_size=chunk_size)
            top1_sum += t1
            topk_sum += tk

            r = random_orthogonal(d_h, generator=generator, dtype=torch.float64, device=dev)
            qr = qh @ r
            kr = kh @ r
            rt1, rtk = _diagonal_concentration_head(qr, kr, k_take, chunk_size=chunk_size)
            rot_top1_sum += rt1
            rot_topk_sum += rtk
    else:
        bf = qk_bilinear.detach().to(device=dev).to(dtype=torch.float64)
        for hi in range(h):
            qh = qf[:, :, hi, :]
            kh = kf[:, :, hi, :]
            bh = bf[hi]
            t1, tk = _bilinear_concentration_head(qh, kh, bh, k_take, chunk_size=chunk_size)
            top1_sum += t1
            topk_sum += tk

            rq = random_orthogonal(d_h, generator=generator, dtype=torch.float64, device=dev)
            rk = random_orthogonal(d_h, generator=generator, dtype=torch.float64, device=dev)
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

    sq = bf.square()
    total = sq.sum(dim=(-2, -1)).clamp_min(1e-12)
    diag = torch.diagonal(bf, dim1=-2, dim2=-1)
    diag_sq = diag.square().sum(dim=-1)

    diag_e = diag_sq / total
    off_diag_frac = 1.0 - diag_e
    cos_to_eye = diag.sum(dim=-1) / (total.sqrt() * math.sqrt(d_h))

    neg_mask = bf < 0.0
    neg_frac = neg_mask.to(torch.float64).mean(dim=(-2, -1))
    neg_e = (sq * neg_mask.to(torch.float64)).sum(dim=(-2, -1)) / total

    row_e = sq.sum(dim=-1).clamp_min(1e-12)
    col_e = sq.sum(dim=-2).clamp_min(1e-12)
    row_top1 = (sq.max(dim=-1).values / row_e).mean(dim=-1)
    col_top1 = (sq.max(dim=-2).values / col_e).mean(dim=-1)

    row_pr = participation_ratio(bf, dim=-1, order="l2").mean(dim=-1)
    col_pr = participation_ratio(bf, dim=-2, order="l2").mean(dim=-1)

    sv = torch.linalg.svdvals(bf)
    sv_pr = participation_ratio(sv, dim=-1, order="l2")
    p_sv = sv.square()
    p_sv = p_sv / p_sv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ent = -(p_sv * p_sv.clamp_min(1e-12).log()).sum(dim=-1)
    eff_rank_frac = ent.exp() / d_h

    return {
        "off_diag_frac": float(off_diag_frac.mean().item()),
        "diag_E": float(diag_e.mean().item()),
        "cos_to_eye": float(cos_to_eye.mean().item()),
        "neg_frac": float(neg_frac.mean().item()),
        "neg_E": float(neg_e.mean().item()),
        "row_top1_energy": float(row_top1.mean().item()),
        "col_top1_energy": float(col_top1.mean().item()),
        "row_pr": float(row_pr.mean().item()),
        "col_pr": float(col_pr.mean().item()),
        "sv_pr": float(sv_pr.mean().item()),
        "eff_rank_frac": float(eff_rank_frac.mean().item()),
    }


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
    pair_ms = torch.einsum("bhti,bhtj->hij", qf.square(), k_dev2) / max(1, B * T)
    rms_credit = (B_h.abs() * scale) * pair_ms.clamp_min(0.0).sqrt()

    lift = torch.einsum("bhti,bhtj->hij", qf, k_mean - k_unif) / max(1, B * T)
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
    sc = (D_k**-0.5) if scale is None else float(scale)

    qr = q_routed.to(device=dev, dtype=w_dt)
    kh = k.to(device=dev, dtype=w_dt)
    vh = v_act.to(device=dev, dtype=w_dt)
    g = decay.to(device=dev, dtype=w_dt)
    bt = beta.to(device=dev, dtype=w_dt)

    alpha = g.exp()
    gc = g.cumsum(dim=-1)

    idx = torch.arange(T, device=dev)
    causal = idx[:, None] >= idx[None, :]
    strict = idx[:, None] > idx[None, :]
    gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(~causal, float("-inf")).exp()

    kk = torch.matmul(kh, kh.transpose(-1, -2))
    qk = torch.matmul(qr * sc, kh.transpose(-1, -2))
    if rep > 1:
        kk = kk.unsqueeze(2).expand(B, H_k, rep, T, T).reshape(B, H_v, T, T)
        qk = qk.unsqueeze(2).expand(B, H_k, rep, T, T).reshape(B, H_v, T, T)
    eye = torch.eye(T, dtype=w_dt, device=dev)
    L_mat = eye + bt[..., None] * (kk * gam * strict.to(w_dt))
    L_inv = solve_triangular_lower_unit(L_mat, eye.expand_as(L_mat))

    M_mat = L_inv * bt[..., None, :]
    W_mat = qk * gam
    A_gdn = torch.matmul(W_mat, M_mat)
    u_pseudo = torch.matmul(M_mat, vh)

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
        g_pre=g_pre_4d,
        output_norm=on_w,
    )


@torch.no_grad()
def bgdn_slot_to_ov_energy(
    un: UnrolledBGDN,
    *,
    include_gate_and_norm: bool = True,
    scale: float | None = None,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Exact per-QK-slot -> OV-channel transport RMS matrix ``[H_v, D_k, D_v]``.

    For each value head ``h`` (with key/query head ``h // (H_v // H_k)`` under GVA), QK slot ``c``
    contributes ``(q_routed[t, c] * scale) * sum_{r <= t} gam[t, r] * k[r, c] * u[r, j]``
    to pre-norm OV channel ``j`` (summing over ``c`` reproduces ``un.o_raw`` identically).
    When ``include_gate_and_norm=True`` and ``un.g_pre`` is present, multiplies by
    ``sigmoid(g_pre) * inv_rms_o * output_norm`` before taking RMS over ``(B, T)``.
    """
    B, H_k, T, D_k = un.q_routed.shape
    H_v = un.u.shape[1]
    if H_k < 1 or H_v < 1 or H_v % H_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({H_v}) must be a positive multiple of num_k_heads ({H_k})"
        )
    rep = H_v // H_k
    D_v = un.u.shape[-1]
    sc = (D_k**-0.5) if scale is None else float(scale)
    w_dt = work_dtype(un.u.dtype)

    out = torch.zeros((H_v, D_k, D_v), dtype=w_dt, device=un.u.device)
    gam = un.gam.to(w_dt)
    qr = un.q_routed.to(w_dt) * sc
    kh = un.k.to(w_dt)
    if rep > 1:
        qr = qr.unsqueeze(2).expand(B, H_k, rep, T, D_k).reshape(B, H_v, T, D_k)
        kh = kh.unsqueeze(2).expand(B, H_k, rep, T, D_k).reshape(B, H_v, T, D_k)
    uh = un.u.to(w_dt)

    g_sc: torch.Tensor | None = None
    if include_gate_and_norm and un.g_pre is not None:
        factor = torch.sigmoid(un.g_pre.to(w_dt)) * un.inv_rms_o.to(w_dt)
        if un.output_norm is not None:
            factor = factor * un.output_norm.to(w_dt)
        g_sc = factor.permute(0, 2, 1, 3)  # [B, H_v, T, D_v]

    for c0 in range(0, D_k, chunk_size):
        c1 = min(D_k, c0 + chunk_size)
        ku = (kh[:, :, :, c0:c1, None] * uh[:, :, :, None, :]).reshape(B, H_v, T, (c1 - c0) * D_v)
        acc = torch.matmul(gam, ku).reshape(B, H_v, T, c1 - c0, D_v)
        contrib = qr[:, :, :, c0:c1, None] * acc
        if g_sc is not None:
            contrib = contrib * g_sc[:, :, :, None, :]
        out[:, c0:c1, :] = contrib.square().mean(dim=(0, 2)).sqrt()
    return out
