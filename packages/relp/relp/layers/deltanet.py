"""Gated DeltaNet / bGDN linear map, primal, chunked JVP/VJP, and unrolled mixing patterns."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.adapters import deltanet_to_spec
from relp.layers.norms import (
    CHUNK,
    DeltaNet,
    _lin,
    _lin8,
    _lin_t,
    cuda_kernels,
    mps_kernels,
)
from relp.rules import HALF_RULE_BETA, act_derivative
from relp.spec import DeltaNetSpec, NormSpec


def _l2(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)
    return x * r, r


def _decay_mask(gc1: torch.Tensor, gc: torch.Tensor, S: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``Gamma`` at valid rows ``[..., N, T]``: ``exp(gc_t - gc_s)`` for ``s <= t``, else 0."""
    N, T = gc1.shape[-1], gc.shape[-1]
    t = torch.arange(S, S + N, device=gc.device)[:, None]
    s = torch.arange(T, device=gc.device)[None]
    diff = (gc1[..., :, None] - gc[..., None, :]).masked_fill(s > t, float("-inf"))
    return diff.exp(), (s < t)


def _unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Invert batched unit lower-triangular matrices ``L`` ``[..., T, T]``."""
    if L.dtype == torch.float32:
        if cuda_kernels.available() and L.is_cuda:
            return cuda_kernels.unit_tril_inv(L)
        if L.is_mps and mps_kernels.available() and int(L.shape[-1]) > 64:
            return mps_kernels.unit_tril_inv(L)
    T = L.shape[-1]
    eye = torch.eye(T, device=L.device, dtype=L.dtype).expand_as(L)
    return torch.linalg.solve_triangular(L, eye, upper=False, unitriangular=True)


def _conv(x: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D conv on ``[b, N, C]`` with weights ``wc`` ``[C, K]``."""
    K, N = int(wc.shape[-1]), int(x.shape[1])
    if cuda_kernels.available() and x.is_cuda and 1 <= K <= 8 and x.numel() > 0:
        return cuda_kernels.apply_conv_triton(x, wc, is_transpose=False)
    if x.is_mps and x.numel() > 0:
        wc_use = wc if wc.dtype == x.dtype else wc.to(x.dtype)
        return F.conv1d(F.pad(x.transpose(1, 2), (K - 1, 0)), wc_use.unsqueeze(1), groups=wc_use.shape[0]).transpose(1, 2)
    xp = F.pad(x, (0, 0, K - 1, 0))
    out = wc[:, 0] * xp[:, :N]
    for j in range(1, K):
        out = out + wc[:, j] * xp[:, j : j + N]
    return out


def _conv_t(g: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
    """Exact transpose (anti-causal) of :func:`_conv` on ``[b, N, C]``."""
    K, N = int(wc.shape[-1]), int(g.shape[1])
    if cuda_kernels.available() and g.is_cuda and 1 <= K <= 8 and g.numel() > 0:
        return cuda_kernels.apply_conv_triton(g, wc, is_transpose=True)
    if g.is_mps and g.numel() > 0:
        wc_use = wc if wc.dtype == g.dtype else wc.to(g.dtype)
        return F.conv1d(
            F.pad(g.transpose(1, 2), (0, K - 1)), wc_use.flip(-1).unsqueeze(1), groups=wc_use.shape[0]
        ).transpose(1, 2)
    gp = F.pad(g, (0, 0, 0, K - 1))
    out = wc[:, 0] * gp[:, K - 1 : K - 1 + N]
    for j in range(1, K):
        out = out + wc[:, j] * gp[:, K - 1 - j : K - 1 - j + N]
    return out


def _conv_eager(x: torch.Tensor, wc: torch.Tensor, tail: torch.Tensor | None = None) -> torch.Tensor:
    """Causal depthwise conv ``[B, T, C]`` for eager DeltaNet patterns."""
    work = promote_work_dtype(x.dtype)
    K = int(wc.shape[-1])
    if tail is not None and int(tail.shape[1]) != K - 1:
        raise ValueError(f"_conv_eager requires tail.shape[1] == K - 1 ({K - 1}), got {int(tail.shape[1])}")
    if x.shape[0] == 0 or x.shape[1] == 0:
        return x.new_empty(x.shape, dtype=work)
    if cuda_kernels.available() and x.is_cuda and work == torch.float32:
        return cuda_kernels.causal_conv1d_ntc(x, wc.float(), tail)
    xf = x.to(work)
    wcw = wc.to(work)
    S = int(xf.shape[1])
    if tail is not None:
        D = tail.shape[0]
        if D != xf.shape[0]:
            tail = tail[:, None].expand(D, xf.shape[0] // D, K - 1, -1).reshape(xf.shape[0], K - 1, -1)
        xp: torch.Tensor | None = torch.cat((tail.to(work), xf), dim=1)
    else:
        xp = None
    if xf.is_mps:
        inp = F.pad(xf.transpose(1, 2), (K - 1, 0)) if xp is None else xp.transpose(1, 2)
        return F.conv1d(inp, wcw.unsqueeze(1), groups=wcw.shape[0]).transpose(1, 2)
    if xp is None:
        return _conv(xf, wcw)
    out = wcw[:, 0] * xp[:, :S]
    for j in range(1, K):
        out = out + wcw[:, j] * xp[:, j : j + S]
    return out


_VEC_SAFE_SPAN = 75.0


def _delta_decay(
    a_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    hv: int,
    dk: int,
    vector_decay: bool,
    lower_bound: float | None,
    work: torch.dtype,
    need_deriv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute scalar (bGDN) or vector (bKDA) log-decay ``g`` and optional ``dg/da_raw``.

    - Scalar (``vector_decay=False``): ``a_raw [..., hv] -> g [..., hv], dga [..., hv]``.
    - Vector (``vector_decay=True``): ``a_raw [..., hv * dk] -> g [..., hv, dk], dga [..., hv, dk]``.
    """
    if lower_bound is not None and not (float("-inf") < lower_bound < 0.0):
        raise ValueError(f"decay_lower_bound must be a finite negative float, got {lower_bound}")
    if vector_decay:
        a_4d = a_raw.unflatten(-1, (hv, dk))
        a_exp = A_log.to(work).reshape(hv, 1).exp()
        dt_b = dt_bias.to(work).reshape(hv, dk)
        if lower_bound is None:
            u = a_4d + dt_b
            g = -a_exp * F.softplus(u)
            dga = (-a_exp * torch.sigmoid(u)) if need_deriv else None
        else:
            u = a_exp * (a_4d + dt_b)
            s = torch.sigmoid(u)
            g = lower_bound * s
            dga = (lower_bound * a_exp * s * (1.0 - s)) if need_deriv else None
        return g, dga
    a_exp = A_log.to(work).exp()
    dt_b = dt_bias.to(work)
    if lower_bound is None:
        u = a_raw + dt_b
        g = -a_exp * F.softplus(u)
        dga = (-a_exp * torch.sigmoid(u)) if need_deriv else None
    else:
        u = a_exp * (a_raw + dt_b)
        s = torch.sigmoid(u)
        g = lower_bound * s
        dga = (lower_bound * a_exp * s * (1.0 - s)) if need_deriv else None
    return g, dga


def _decays(gc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-chunk decay factors from cumulative log decay ``gc`` ``[BHv, Tp]``."""
    hv = gc.shape[0]
    g = gc.view(hv, -1, CHUNK)
    end = g[..., -1]
    prev = F.pad(end[:, :-1], (1, 0))
    lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=gc.device).tril()
    dec = (g[..., :, None] - g[..., None, :]).masked_fill(~lower, float("-inf")).exp()
    return dec, (g - prev[..., None]).exp(), (end[..., None] - g).exp(), (end - prev).exp()


def _decays_local(gc_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-chunk decay factors from chunk-local cumulative log decay ``gc_local`` ``[BHv, Tp]``."""
    hv = gc_local.shape[0]
    g = gc_local.view(hv, -1, CHUNK)
    end = g[..., -1]
    lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=gc_local.device).tril()
    dec = (g[..., :, None] - g[..., None, :]).masked_fill(~lower, float("-inf")).exp()
    return dec, g.exp(), (end[..., None] - g).exp(), end.exp()


def _decays_vec(gc_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-chunk vector decay factors ``(qd, kd, cd)`` from chunk-local cumulative log-decay ``gc_local`` ``[BHv, Tp, dk]``."""
    hv, tp, dk = gc_local.shape
    g = gc_local.view(hv, tp // CHUNK, CHUNK, dk)
    end = g[:, :, -1, :]  # [BHv, n, dk]
    qd = g.exp()  # [BHv, n, C, dk]
    kd = (end[:, :, None, :] - g).exp()  # [BHv, n, C, dk]
    cd = end.exp()  # [BHv, n, dk]
    return qd, kd, cd


def _vec_choose_leaf(
    G: torch.Tensor,
    *,
    lower_bound: float | None = None,
    max_leaf: int = 64,
) -> int:
    """Choose the largest power-of-2 leaf block size (or ``C``) safe for midpoint ``exp`` on ``G`` ``[..., C, dk]``.

    Requires ``G`` to be monotonically non-increasing along ``-2`` (guaranteed for ``g <= 0``).
    Uses static lower-bound arithmetic (zero host sync) when ``lower_bound`` is provided,
    returns ``2`` under ``torch.compile`` when unbounded, and otherwise checks O(1) endpoint
    spans in a single batched host transfer.
    """
    C = int(G.shape[-2])
    if C <= 2 or G.numel() == 0:
        return max(C, 1)
    if G.dtype == torch.float64:
        limit = 600.0
    elif G.dtype == torch.float16:
        limit = 9.0
    else:
        limit = _VEC_SAFE_SPAN
    candidates: list[int] = []
    if C <= max_leaf:
        candidates.append(C)
    for cand in (64, 32, 16, 8, 4):
        if cand < C and cand <= max_leaf and cand not in candidates:
            candidates.append(cand)
    if lower_bound is not None:
        abs_lb = abs(float(lower_bound))
        for L in candidates:
            if (L - 1) * abs_lb <= limit:
                return L
        return 2
    if torch.compiler.is_compiling():
        return 2
    spans: list[torch.Tensor] = []
    for L in candidates:
        if L == C:
            spans.append((G[..., 0, :] - G[..., -1, :]).amax())
        else:
            q, r = divmod(C, L)
            g_full = G[..., : q * L, :].unflatten(-2, (q, L))
            s = (g_full[..., 0, :] - g_full[..., -1, :]).amax()
            if r > 1:
                s = torch.maximum(s, (G[..., q * L, :] - G[..., -1, :]).amax())
            spans.append(s)
    if not spans:
        return 2
    vals: list[float] = torch.stack(spans).tolist()
    for L, sp in zip(candidates, vals, strict=True):
        if sp <= limit:
            return L
    return 2


def _vec_gram(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    *,
    strict: bool = False,
    leaf: int | None = None,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """Lower-triangular vector-decayed Gram ``M[..., t, s] = mask[t, s] * sum_d a[t, d] exp(G[t, d] - G[s, d]) b[s, d]``."""
    C = int(G.shape[-2])
    lead = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2], G.shape[:-2])
    if C == 0:
        return a.new_zeros((*lead, 0, 0))
    if C == 1:
        if strict:
            return a.new_zeros((*lead, 1, 1))
        return (a * b).sum(dim=-1, keepdim=True).expand(*lead, 1, 1)
    w = _vec_choose_leaf(G, lower_bound=lower_bound) if leaf is None else int(leaf)
    if w >= C:
        if C == 2:
            m10 = (a[..., 1, :] * b[..., 0, :] * (G[..., 1, :] - G[..., 0, :]).exp()).sum(dim=-1)
            z = torch.zeros_like(m10)
            if strict:
                return torch.stack((torch.stack((z, z), dim=-1), torch.stack((m10, z), dim=-1)), dim=-2)
            m00 = (a[..., 0, :] * b[..., 0, :]).sum(dim=-1).expand_as(m10)
            m11 = (a[..., 1, :] * b[..., 1, :]).sum(dim=-1).expand_as(m10)
            return torch.stack((torch.stack((m00, z), dim=-1), torch.stack((m10, m11), dim=-1)), dim=-2)
        mid = 0.5 * (G[..., :1, :] + G[..., -1:, :])
        e_pos = (G - mid).exp()
        e_neg = e_pos.reciprocal()
        out = (a * e_pos) @ (b * e_neg).mT
        return out.tril(-1 if strict else 0)

    w = max(2, w)
    dk = int(G.shape[-1])
    pad = (-C) % w
    if pad:
        a_p = F.pad(a, (0, 0, 0, pad))
        b_p = F.pad(b, (0, 0, 0, pad))
        G_p = torch.cat((G, G[..., -1:, :].expand(*G.shape[:-2], pad, dk)), dim=-2)
    else:
        a_p, b_p, G_p = a, b, G

    m = (C + pad) // w
    a_blk = a_p.unflatten(-2, (m, w))
    b_blk = b_p.unflatten(-2, (m, w))
    G_blk = G_p.unflatten(-2, (m, w))
    if w == 2:
        m10 = (a_blk[..., 1, :] * b_blk[..., 0, :] * (G_blk[..., 1, :] - G_blk[..., 0, :]).exp()).sum(dim=-1)
        z = torch.zeros_like(m10)
        if strict:
            diag = torch.stack((torch.stack((z, z), dim=-1), torch.stack((m10, z), dim=-1)), dim=-2)
        else:
            m00 = (a_blk[..., 0, :] * b_blk[..., 0, :]).sum(dim=-1).expand_as(m10)
            m11 = (a_blk[..., 1, :] * b_blk[..., 1, :]).sum(dim=-1).expand_as(m10)
            diag = torch.stack((torch.stack((m00, z), dim=-1), torch.stack((m10, m11), dim=-1)), dim=-2)
    else:
        mid = 0.5 * (G_blk[..., :1, :] + G_blk[..., -1:, :])
        e_pos = (G_blk - mid).exp()
        e_neg = e_pos.reciprocal()
        diag = ((a_blk * e_pos) @ (b_blk * e_neg).mT).tril(-1 if strict else 0)

    while m > 1:
        if m & 1:
            diag = F.pad(diag, (0, 0, 0, 0, 0, 1))
            a_blk = F.pad(a_blk, (0, 0, 0, 0, 0, 1))
            b_blk = F.pad(b_blk, (0, 0, 0, 0, 0, 1))
            g_tail = G_blk[..., -1:, -1:, :].expand(*G_blk.shape[:-3], 1, w, dk)
            G_blk = torch.cat((G_blk, g_tail), dim=-3)
            m += 1
        m_next = m // 2
        diag_p = diag.unflatten(-3, (m_next, 2))
        a_pairs = a_blk.unflatten(-3, (m_next, 2))
        b_pairs = b_blk.unflatten(-3, (m_next, 2))
        G_pairs = G_blk.unflatten(-3, (m_next, 2))
        g_piv = G_pairs[..., 0, -1:, :]
        e_l = (g_piv - G_pairs[..., 0, :, :]).exp()
        e_r = (G_pairs[..., 1, :, :] - g_piv).exp()
        m_rl = (a_pairs[..., 1, :, :] * e_r) @ (b_pairs[..., 0, :, :] * e_l).mT
        zeros_ur = m_rl.new_zeros((*m_rl.shape[:-2], w, w))
        top = torch.cat((diag_p[..., 0, :, :], zeros_ur), dim=-1)
        bot = torch.cat((m_rl, diag_p[..., 1, :, :]), dim=-1)
        diag = torch.cat((top, bot), dim=-2)
        if m_next > 1:
            a_blk = a_pairs.flatten(-3, -2)
            b_blk = b_pairs.flatten(-3, -2)
            G_blk = G_pairs.flatten(-3, -2)
        w *= 2
        m = m_next
    return diag[..., 0, :C, :C]


def _vec_apply(
    P: torch.Tensor,
    x: torch.Tensor,
    G: torch.Tensor,
    *,
    strict: bool = False,
    leaf: int | None = None,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """Compute ``out[..., t, d] = sum_{s <= t (or < t)} P[..., t, s] exp(G[..., t, d] - G[..., s, d]) x[..., s, d]``."""
    C = int(G.shape[-2])
    dk = int(G.shape[-1])
    lead = torch.broadcast_shapes(P.shape[:-2], x.shape[:-2], G.shape[:-2])
    if C == 0:
        return P.new_zeros((*lead, 0, dk))
    if C == 1:
        if strict:
            return P.new_zeros((*lead, 1, dk))
        return (P[..., 0:1, 0:1] * x).expand(*lead, 1, dk)
    w = _vec_choose_leaf(G, lower_bound=lower_bound) if leaf is None else int(leaf)
    if w >= C:
        if C == 2:
            row1_from0 = P[..., 1:2, 0:1] * (G[..., 1:2, :] - G[..., 0:1, :]).exp() * x[..., 0:1, :]
            if strict:
                return torch.cat((torch.zeros_like(row1_from0), row1_from0), dim=-2)
            row0 = (P[..., 0:1, 0:1] * x[..., 0:1, :]).expand_as(row1_from0)
            row1 = row1_from0 + P[..., 1:2, 1:2] * x[..., 1:2, :]
            return torch.cat((row0, row1), dim=-2)
        mid = 0.5 * (G[..., :1, :] + G[..., -1:, :])
        e_pos = (G - mid).exp()
        e_neg = e_pos.reciprocal()
        return e_pos * (P.tril(-1 if strict else 0) @ (e_neg * x))

    w = max(2, w)
    m0 = (C + w - 1) // w
    m = 1 << (m0 - 1).bit_length()
    C_p = m * w
    pad = C_p - C
    if pad:
        P_p = F.pad(P, (0, pad, 0, pad))
        x_p = F.pad(x, (0, 0, 0, pad))
        G_p = torch.cat((G, G[..., -1:, :].expand(*G.shape[:-2], pad, dk)), dim=-2)
    else:
        P_p, x_p, G_p = P, x, G

    P_lead = P_p.shape[:-2]
    P_diag = torch.diagonal(P_p.view(*P_lead, m, w, m, w), dim1=-4, dim2=-2).movedim(-1, -3)
    x_blk = x_p.unflatten(-2, (m, w))
    G_blk = G_p.unflatten(-2, (m, w))
    if w == 2:
        r10 = P_diag[..., 1:2, 0:1] * (G_blk[..., 1:2, :] - G_blk[..., 0:1, :]).exp() * x_blk[..., 0:1, :]
        if strict:
            out_blk = torch.cat((torch.zeros_like(r10), r10), dim=-2)
        else:
            r0 = (P_diag[..., 0:1, 0:1] * x_blk[..., 0:1, :]).expand_as(r10)
            r1 = r10 + P_diag[..., 1:2, 1:2] * x_blk[..., 1:2, :]
            out_blk = torch.cat((r0, r1), dim=-2)
    else:
        mid = 0.5 * (G_blk[..., :1, :] + G_blk[..., -1:, :])
        e_pos = (G_blk - mid).exp()
        e_neg = e_pos.reciprocal()
        out_blk = e_pos * (P_diag.tril(-1 if strict else 0) @ (e_neg * x_blk))

    while m > 1:
        m_next = m // 2
        P_view = P_p.view(*P_lead, m_next, 2, w, m_next, 2, w)
        P_rl = torch.diagonal(P_view[..., 1, :, :, 0, :], dim1=-4, dim2=-2).movedim(-1, -3)
        G_pairs = G_blk.unflatten(-3, (m_next, 2))
        x_pairs = x_blk.unflatten(-3, (m_next, 2))
        out_pairs = out_blk.unflatten(-3, (m_next, 2))
        g_piv = G_pairs[..., 0, -1:, :]
        e_l = (g_piv - G_pairs[..., 0, :, :]).exp()
        e_r = (G_pairs[..., 1, :, :] - g_piv).exp()
        cross = e_r * (P_rl @ (e_l * x_pairs[..., 0, :, :]))
        out_blk = torch.cat((out_pairs[..., 0, :, :], out_pairs[..., 1, :, :] + cross), dim=-2)
        if m_next > 1:
            x_blk = x_pairs.flatten(-3, -2)
            G_blk = G_pairs.flatten(-3, -2)
        w *= 2
        m = m_next
    return out_blk[..., 0, :C, :]


def _vec_apply_t(
    P: torch.Tensor,
    y: torch.Tensor,
    G: torch.Tensor,
    *,
    strict: bool = False,
    leaf: int | None = None,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """Compute ``out[..., s, d] = sum_{t >= s (or > s)} P[..., t, s] exp(G[..., t, d] - G[..., s, d]) y[..., t, d]``."""
    C = int(G.shape[-2])
    dk = int(G.shape[-1])
    lead = torch.broadcast_shapes(P.shape[:-2], y.shape[:-2], G.shape[:-2])
    if C == 0:
        return P.new_zeros((*lead, 0, dk))
    if C == 1:
        if strict:
            return P.new_zeros((*lead, 1, dk))
        return (P[..., 0:1, 0:1] * y).expand(*lead, 1, dk)
    w = _vec_choose_leaf(G, lower_bound=lower_bound) if leaf is None else int(leaf)
    if w >= C:
        if C == 2:
            col0_from1 = P[..., 1:2, 0:1] * (G[..., 1:2, :] - G[..., 0:1, :]).exp() * y[..., 1:2, :]
            if strict:
                return torch.cat((col0_from1, torch.zeros_like(col0_from1)), dim=-2)
            col0 = P[..., 0:1, 0:1] * y[..., 0:1, :] + col0_from1
            col1 = (P[..., 1:2, 1:2] * y[..., 1:2, :]).expand_as(col0_from1)
            return torch.cat((col0, col1), dim=-2)
        mid = 0.5 * (G[..., :1, :] + G[..., -1:, :])
        e_pos = (G - mid).exp()
        e_neg = e_pos.reciprocal()
        return e_neg * (P.tril(-1 if strict else 0).mT @ (e_pos * y))

    w = max(2, w)
    m0 = (C + w - 1) // w
    m = 1 << (m0 - 1).bit_length()
    C_p = m * w
    pad = C_p - C
    if pad:
        P_p = F.pad(P, (0, pad, 0, pad))
        y_p = F.pad(y, (0, 0, 0, pad))
        G_p = torch.cat((G, G[..., -1:, :].expand(*G.shape[:-2], pad, dk)), dim=-2)
    else:
        P_p, y_p, G_p = P, y, G

    P_lead = P_p.shape[:-2]
    P_diag = torch.diagonal(P_p.view(*P_lead, m, w, m, w), dim1=-4, dim2=-2).movedim(-1, -3)
    y_blk = y_p.unflatten(-2, (m, w))
    G_blk = G_p.unflatten(-2, (m, w))
    if w == 2:
        c01 = P_diag[..., 1:2, 0:1] * (G_blk[..., 1:2, :] - G_blk[..., 0:1, :]).exp() * y_blk[..., 1:2, :]
        if strict:
            out_blk = torch.cat((c01, torch.zeros_like(c01)), dim=-2)
        else:
            c0 = P_diag[..., 0:1, 0:1] * y_blk[..., 0:1, :] + c01
            c1 = (P_diag[..., 1:2, 1:2] * y_blk[..., 1:2, :]).expand_as(c01)
            out_blk = torch.cat((c0, c1), dim=-2)
    else:
        mid = 0.5 * (G_blk[..., :1, :] + G_blk[..., -1:, :])
        e_pos = (G_blk - mid).exp()
        e_neg = e_pos.reciprocal()
        out_blk = e_neg * (P_diag.tril(-1 if strict else 0).mT @ (e_pos * y_blk))

    while m > 1:
        m_next = m // 2
        P_view = P_p.view(*P_lead, m_next, 2, w, m_next, 2, w)
        P_rl = torch.diagonal(P_view[..., 1, :, :, 0, :], dim1=-4, dim2=-2).movedim(-1, -3)
        G_pairs = G_blk.unflatten(-3, (m_next, 2))
        y_pairs = y_blk.unflatten(-3, (m_next, 2))
        out_pairs = out_blk.unflatten(-3, (m_next, 2))
        g_piv = G_pairs[..., 0, -1:, :]
        e_l = (g_piv - G_pairs[..., 0, :, :]).exp()
        e_r = (G_pairs[..., 1, :, :] - g_piv).exp()
        cross = e_l * (P_rl.mT @ (e_r * y_pairs[..., 1, :, :]))
        out_blk = torch.cat((out_pairs[..., 0, :, :] + cross, out_pairs[..., 1, :, :]), dim=-2)
        if m_next > 1:
            y_blk = y_pairs.flatten(-3, -2)
            G_blk = G_pairs.flatten(-3, -2)
        w *= 2
        m = m_next
    return out_blk[..., 0, :C, :]


def _chunks(
    gc: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    u: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-document chunk constants ``(hku, tinv, qkd, kkd, qh, kh)``."""
    hv, tp = gc.shape
    n = tp // CHUNK
    dec, qd, kd, cd = _decays(gc)
    qc, kc, uc = q.unflatten(1, (n, CHUNK)), k.unflatten(1, (n, CHUNK)), u.unflatten(1, (n, CHUNK))
    D = (kc * kd[..., None]).mT @ uc  # [BHv, n, dk, dv]
    hku_list = [torch.zeros_like(D[:, 0])]
    for c in range(n - 1):
        hku_list.append(cd[:, c, None, None] * hku_list[-1] + D[:, c])
    hku = torch.stack(hku_list, dim=1)
    kkd = ((kc @ kc.mT) * dec).tril(-1)
    eye = torch.eye(CHUNK, device=gc.device, dtype=gc.dtype)
    tinv = _unit_tril_inv(eye + beta.view(hv, n, CHUNK, 1) * kkd)
    qkd = (qc @ kc.mT) * dec
    qh = ((qc * qd[..., None]) @ hku).flatten(1, 2)
    kh = ((kc * qd[..., None]) @ hku).flatten(1, 2)
    return hku, tinv.contiguous(), qkd, kkd, qh, kh


def _delta_primal(
    spec: DeltaNetSpec,
    x: torch.Tensor,
    S: int,
    exact: bool,
    *,
    save_scores_u: bool = False,
) -> tuple[torch.Tensor, DeltaNet]:
    """Primal Gated DeltaNet / bGDN on ``x`` ``[B, T, d]``; returns ``(out [B, T, d], map)``."""
    B, T, _ = x.shape
    N = T - S
    dt = spec.w_qkv.dtype
    work = promote_work_dtype(dt)
    hk, hv, dk, dv = spec.num_k_heads, spec.num_v_heads, spec.head_k_dim, spec.head_v_dim
    rep = hv // hk

    xdt = x.to(dt)
    wc = spec.conv_w.to(work)
    mixed = _lin(xdt, spec.w_qkv).to(work)  # [B, T, C]
    c = _conv(mixed, wc)
    qkv = F.silu(c)
    q0, k0, v = qkv.split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0 = q0.view(B, T, hk, dk)
    k0 = k0.view(B, T, hk, dk)
    v = v.view(B, T, hv, dv)

    z = _lin(xdt, spec.w_z).to(work).view(B, T, hv, dv)
    b_raw = _lin(xdt, spec.w_b).to(work)
    a_raw = _lin(xdt, spec.w_a).to(work)
    sb = torch.sigmoid(b_raw)
    beta = spec.beta_scale * sb
    vec = spec.vector_decay
    g, dga_full = _delta_decay(
        a_raw,
        spec.A_log,
        spec.dt_bias,
        hv=hv,
        dk=dk,
        vector_decay=vec,
        lower_bound=spec.decay_lower_bound,
        work=work,
        need_deriv=True,
    )
    assert dga_full is not None

    (qn, rq0), (kn, rk0) = _l2(q0, spec.eps), _l2(k0, spec.eps)
    B_f = None if spec.B is None else spec.B.to(work)
    q_use = qn if B_f is None else torch.einsum("bthk,hke->bthe", qn, B_f)

    # Fold B into Hv: BHv = B * Hv
    BHv = B * hv
    qh = (q_use * (dk**-0.5)).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3).reshape(BHv, T, dk)
    kh = kn.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3).reshape(BHv, T, dk)
    vh = v.permute(0, 2, 1, 3).reshape(BHv, T, dv)
    beta_h = beta.permute(0, 2, 1).reshape(BHv, T)

    tp = -(-T // CHUNK) * CHUNK
    pad_t = tp - T
    n = tp // CHUNK
    if pad_t:
        q_pad = F.pad(qh, (0, 0, 0, pad_t)).contiguous()
        k_pad = F.pad(kh, (0, 0, 0, pad_t)).contiguous()
        v_pad = F.pad(vh, (0, 0, 0, pad_t))
        bp = F.pad(beta_h, (0, pad_t)).contiguous()
    else:
        q_pad = qh.contiguous()
        k_pad = kh.contiguous()
        v_pad = vh
        bp = beta_h.contiguous()
    qc = q_pad.unflatten(1, (n, CHUNK))
    kc = k_pad.unflatten(1, (n, CHUNK))
    vc = v_pad.unflatten(1, (n, CHUNK))
    bc = bp.unflatten(1, (n, CHUNK))
    eye = torch.eye(CHUNK, device=x.device, dtype=work)

    vec_leaf = CHUNK
    if vec:
        g_h = g.permute(0, 2, 1, 3).reshape(BHv, T, dk)
        if work == torch.float32:
            g_h = g_h.clamp_min(-105.0)
        g_pad = F.pad(g_h, (0, 0, 0, pad_t)) if pad_t else g_h
        gc_c = g_pad.unflatten(1, (n, CHUNK)).cumsum(dim=2)
        gp = gc_c.flatten(1, 2).contiguous()
        vec_leaf = _vec_choose_leaf(gc_c, lower_bound=spec.decay_lower_bound, max_leaf=CHUNK)
        qd, kd, cd = _decays_vec(gp)
        dec: torch.Tensor | None = None
        if vec_leaf >= CHUNK:
            mid = 0.5 * (gc_c[..., :1, :] + gc_c[..., -1:, :])
            e_pos = (gc_c - mid).exp()
            e_neg = e_pos.reciprocal()
            kc_neg_t = (kc * e_neg).mT
            kkd = ((kc * e_pos) @ kc_neg_t).tril(-1)
            qkd = ((qc * e_pos) @ kc_neg_t).tril(0).contiguous()
        else:
            kkd = _vec_gram(kc, kc, gc_c, strict=True, leaf=vec_leaf)
            qkd = _vec_gram(qc, kc, gc_c, strict=False, leaf=vec_leaf).contiguous()
        k_qd = kc * qd
        k_kd_t = (kc * kd).mT
        q_qd = qc * qd
    else:
        g_h = g.permute(0, 2, 1).reshape(BHv, T)
        if work == torch.float32:
            g_h = g_h.clamp_min(-105.0)
        g_pad = F.pad(g_h, (0, pad_t)) if pad_t else g_h
        gc_local = g_pad.unflatten(1, (n, CHUNK)).cumsum(dim=2).flatten(1, 2).contiguous()
        dec, qd, kd, cd = _decays_local(gc_local)
        gp = gc_local
        kkd = ((kc @ kc.mT) * dec).tril(-1).contiguous()
        qkd = ((qc @ kc.mT) * dec).contiguous()
        k_qd = kc * qd[..., None]
        k_kd_t = (kc * kd[..., None]).mT
        q_qd = qc * qd[..., None]

    L_chunk = eye + bc[..., None] * kkd
    tinv = _unit_tril_inv(L_chunk).contiguous()

    state = q_pad.new_zeros((BHv, dk, dv))
    hku_chunks: list[torch.Tensor] = []
    u_chunks: list[torch.Tensor] = []
    kh_chunks: list[torch.Tensor] = []
    for c_idx in range(n):
        hku_chunks.append(state)
        v_c, b_c = vc[:, c_idx], bc[:, c_idx]
        kh_cc = k_qd[:, c_idx] @ state
        u_c = tinv[:, c_idx] @ (b_c[..., None] * (v_c - kh_cc))
        cd_scale = cd[:, c_idx, :, None] if vec else cd[:, c_idx, None, None]
        state = cd_scale * state + k_kd_t[:, c_idx] @ u_c
        u_chunks.append(u_c)
        kh_chunks.append(kh_cc)

    hku = torch.stack(hku_chunks, dim=1).contiguous()
    uc = torch.stack(u_chunks, dim=1)
    kh_all = torch.stack(kh_chunks, dim=1)
    u_pad = uc.flatten(1, 2).contiguous()
    vmc_pad = (vc - kh_all - kkd @ uc).flatten(1, 2).contiguous()
    qh_all = q_qd @ hku
    o = (qh_all + qkd @ uc).flatten(1, 2)[:, :T]
    if vec:
        empty = q_pad.new_empty(0)
        kkd_save, qh_c, kh_c = empty, empty, empty
    else:
        kkd_save = kkd
        qh_c = qh_all.flatten(1, 2).contiguous()
        kh_c = kh_all.flatten(1, 2).contiguous()
    o_t = o.view(B, hv, T, dv).permute(0, 2, 1, 3)  # [B, T, Hv, dv]

    o_eps = spec.eps if spec.out_norm is None else spec.out_norm.eps
    o_w = None if spec.out_norm is None else spec.out_norm.effective_weight(work)
    ao = torch.rsqrt(o_t.pow(2).mean(dim=-1, keepdim=True) + o_eps)
    on = o_t * ao if o_w is None else o_w * (o_t * ao)
    w_scale: torch.Tensor | float = 1.0 if o_w is None else o_w

    gate_sig = spec.gate_act == "sigmoid"
    ao_v = ao[:, S:].reshape(B * N, hv, 1)
    on_v = on[:, S:].reshape(B * N, hv, dv)
    z_v = z[:, S:].reshape(B * N, hv, dv)
    if gate_sig:
        sz = torch.sigmoid(z)
        sz_v = sz[:, S:].reshape(B * N, hv, dv)
        y = (on * sz).reshape(B, T, -1)
        zo = (ao_v * w_scale * sz_v).contiguous()
        zg = (on_v * sz_v * (1.0 - sz_v)).contiguous()
    else:
        y = (on * F.silu(z)).reshape(B, T, -1)
        if exact:
            zo = (ao_v * w_scale * F.silu(z_v)).contiguous()
            zg = (on_v * act_derivative("silu", z_v)).contiguous()
        else:
            zo = (HALF_RULE_BETA * ao_v * w_scale * F.silu(z_v)).contiguous()
            zg = (on_v * torch.sigmoid(z_v)).contiguous()

    out = _lin(y.to(dt), spec.w_out).to(work)

    c_v = c[:, S:].reshape(B * N, -1)
    sc = (act_derivative("silu", c_v) if exact else torch.sigmoid(c_v)).contiguous()
    db_v = (spec.beta_scale * sb * (1.0 - sb))[:, S:].reshape(B * N, hv).contiguous()
    a_out_dim = hv * dk if vec else hv
    dga_v = dga_full[:, S:].reshape(B * N, a_out_dim).contiguous()
    oh_v = (o_t[:, S:] * ao[:, S:]).reshape(B * N, hv, dv).contiguous()

    can_reuse_u = save_scores_u and dt == work
    bu_pre = b_raw[:, S:].reshape(B * N, hv) if can_reuse_u else None
    au_pre = a_raw[:, S:].reshape(B * N, a_out_dim) if can_reuse_u else None
    zu_pre = z_v if (can_reuse_u and gate_sig) else None

    m = DeltaNet(
        w_qkv=spec.w_qkv,
        w_z=spec.w_z,
        w_b=spec.w_b,
        w_a=spec.w_a,
        w_out=spec.w_out,
        wc=wc,
        sc=sc,
        q0=q0[:, S:].reshape(B * N, hk, dk).contiguous(),
        rq0=rq0[:, S:].reshape(B * N, hk, 1).contiguous(),
        k0=k0[:, S:].reshape(B * N, hk, dk).contiguous(),
        rk0=rk0[:, S:].reshape(B * N, hk, 1).contiguous(),
        q=q_pad,
        k=k_pad,
        u=u_pad,
        vmc=vmc_pad,
        beta=bp,
        gc=gp,
        hku=hku,
        tinv=tinv,
        qkd=qkd,
        kkd=kkd_save,
        qh=qh_c,
        kh=kh_c,
        db=db_v,
        dga=dga_v,
        oh=oh_v,
        zo=zo,
        zg=zg,
        s0=S,
        bu=bu_pre,
        au=au_pre,
        B=B_f,
        zu=zu_pre,
        gate_sigmoid=gate_sig,
        batch_size=B,
        decays=None if x.is_cuda else ((None, qd, kd, cd) if vec else (dec, qd, kd, cd)),
        vector_decay=vec,
        vec_leaf=vec_leaf,
    )
    return out, m


def _delta_scores_norm(
    m: DeltaNet,
    norm: NormSpec,
    h: torch.Tensor,
    r: torch.Tensor,
    S: int,
    work: torch.dtype,
    *,
    reuse_pre_u: bool = False,
) -> DeltaNet:
    """Attach radial scores-norm correction for DeltaNet's ``w_a``, ``w_b``, and sigmoid ``w_z``."""
    x = h[:, S:].reshape(-1, h.shape[-1]).to(work)
    if norm.centred:
        x = x - x.mean(dim=-1, keepdim=True)
    rr = r[:, S:].reshape(-1, 1).to(work)
    rx = x * rr.square()
    if reuse_pre_u and norm.bias is None and m.bu is not None and m.au is not None:
        return m._replace(rx=rx)
    nw = norm.effective_weight(work)
    u = x * rr if nw is None else nw * x * rr
    hv = m.u.shape[0] // m.batch_size
    dv = m.u.shape[-1]
    zu = F.linear(u, m.w_z.to(work)).view(len(x), hv, dv) if m.gate_sigmoid else None
    return m._replace(
        rx=rx,
        bu=F.linear(u, m.w_b.to(work)),
        au=F.linear(u, m.w_a.to(work)),
        zu=zu,
    )


class DeltaPattern(NamedTuple):
    """Unrolled Gated DeltaNet mixing matrix ``A`` (``o_t = sum_s A_ts v_s``) and intermediates."""

    A: torch.Tensor
    c: torch.Tensor
    q0: torch.Tensor
    k0: torch.Tensor
    gate: torch.Tensor | None
    u: torch.Tensor | None = None
    gc: torch.Tensor | None = None


def delta_pattern(
    la: DeltaNetSpec | nn.Module,
    x: torch.Tensor,
    *,
    need_gate: bool = True,
    need_u: bool = False,
) -> DeltaPattern:
    """Unroll a Gated DeltaNet mixer's mixing matrix ``A = W L^{-1} diag(beta)`` over ``x`` ``[B, T, d]``."""
    spec = la if isinstance(la, DeltaNetSpec) else deltanet_to_spec(la)
    B, T = x.shape[:2]
    dt = spec.w_qkv.dtype
    work = promote_work_dtype(dt)
    hk, hv, dk, dv = spec.num_k_heads, spec.num_v_heads, spec.head_k_dim, spec.head_v_dim
    rep = hv // hk
    xdt = x.to(dt)
    wc = spec.conv_w.to(work)
    mixed = _lin(xdt, spec.w_qkv)
    c = _conv_eager(mixed, wc)
    q0, k0, v = F.silu(c).split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0, k0 = q0.view(B, T, hk, dk), k0.view(B, T, hk, dk)
    beta = (spec.beta_scale * torch.sigmoid(_lin(xdt, spec.w_b).to(work))).transpose(1, 2)
    a_raw = _lin(xdt, spec.w_a).to(work)
    g_raw, _ = _delta_decay(
        a_raw,
        spec.A_log,
        spec.dt_bias,
        hv=hv,
        dk=dk,
        vector_decay=spec.vector_decay,
        lower_bound=spec.decay_lower_bound,
        work=work,
    )
    qn = _l2(q0, spec.eps)[0]
    if spec.B is not None:
        qn = torch.einsum("bthk,hke->bthe", qn, spec.B.to(work))
    qh = (qn * (dk**-0.5)).transpose(1, 2)
    kh = _l2(k0, spec.eps)[0].transpose(1, 2)
    if spec.vector_decay:
        g_t = g_raw.transpose(1, 2)
        if work == torch.float32:
            g_t = g_t.clamp_min(-105.0)
        gc = g_t.cumsum(dim=2)  # [B, Hv, T, dk]
        qh_rep = qh.repeat_interleave(rep, 1) if rep > 1 else qh
        kh_rep = kh.repeat_interleave(rep, 1) if rep > 1 else kh
        leaf = _vec_choose_leaf(gc, lower_bound=spec.decay_lower_bound)
        kk_dec = _vec_gram(kh_rep, kh_rep, gc, strict=True, leaf=leaf)
        W = _vec_gram(qh_rep, kh_rep, gc, strict=False, leaf=leaf)
        L = torch.eye(T, device=x.device, dtype=work) + beta[..., None] * kk_dec
    else:
        g_s = g_raw.transpose(1, 2)
        if work == torch.float32:
            g_s = g_s.clamp_min(-105.0)
        gc = g_s.cumsum(dim=-1)
        qk, kk = qh @ kh.mT, kh @ kh.mT
        if work == torch.float32 and cuda_kernels.available() and x.is_cuda:
            L, W = cuda_kernels.delta_lw(qk, kk, gc, beta, w_dtype=torch.float32)
        elif work == torch.float32 and x.is_mps and mps_kernels.available():
            L, W = mps_kernels.delta_lw(qk, kk, gc, beta)
        else:
            gam, strict = _decay_mask(gc, gc, 0)
            L = torch.eye(T, device=x.device, dtype=work) + beta[..., None] * (kk.repeat_interleave(rep, 1) * gam * strict)
            W = qk.repeat_interleave(rep, 1) * gam
    M = _unit_tril_inv(L) * beta[..., None, :]
    A = W @ M
    vh = v.view(B, T, hv, dv).transpose(1, 2)
    u_val = M @ vh if need_u else None
    gc_val = gc if need_u else None
    if not need_gate:
        return DeltaPattern(A, c, q0, k0, None, u_val, gc_val)
    o = (A @ vh).transpose(1, 2)
    o_eps = spec.eps if spec.out_norm is None else spec.out_norm.eps
    o_w = None if spec.out_norm is None else spec.out_norm.effective_weight(work)
    r = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + o_eps)
    z = _lin(xdt, spec.w_z).to(work).view(B, T, hv, dv)
    g_act = torch.sigmoid(z) if spec.gate_act == "sigmoid" else F.silu(z)
    gate = (r * g_act) if o_w is None else (o_w * r * g_act)
    return DeltaPattern(A, c, q0, k0, gate, u_val, gc_val)


def _l2_jvp(dx: torch.Tensor, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return r * (dx - x * r.square() * (x * dx).sum(dim=-1, keepdim=True))


def _delta_core_jvp(
    m: DeltaNet,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
) -> torch.Tensor:
    """Chunked forward derivative of the delta rule on ``[k, N_doc, BHk|BHv, ...]``."""
    b, N, hv, dvd = dv.shape
    _, tp, dkd = m.q.shape
    n, S = tp // CHUNK, m.s0

    if m.vector_decay:
        def to_chunks_hb(x: torch.Tensor) -> torch.Tensor:
            return F.pad(x.permute(2, 0, 1, 3), (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))

        rep_k = hv // dq.shape[2]
        dq_c = to_chunks_hb(dq)  # [B*hk, b, n, C, dkd]
        dk_c = to_chunks_hb(dk)
        dv_c = to_chunks_hb(dv)
        db_c = to_chunks_hb(db[..., None])
        dg_c = to_chunks_hb(dg)  # [hv, b, n, C, dkd]
        q_c, k_c, u_c, vmc_c = (x.unflatten(1, (n, CHUNK)) for x in (m.q, m.k, m.u, m.vmc))
        beta = m.beta.view(hv, n, CHUNK, 1)
        if m.decays is None:
            qd, kd, cd = _decays_vec(m.gc)
        else:
            _, qd, kd, cd = m.decays
        gc_c = m.gc.unflatten(1, (n, CHUNK))
        leaf = m.vec_leaf
        HALF = CHUNK // 2
        k_qd = k_c * qd
        q_qd = q_c * qd
        k_kd_t = (k_c * kd).mT
        if leaf >= CHUNK:
            mid = 0.5 * (gc_c[..., :1, :] + gc_c[..., -1:, :])
            e_pos = (gc_c - mid).exp()
            e_neg = e_pos.reciprocal()
            k_neg_t = (k_c * e_neg).mT
            q_pos = q_c * e_pos
            k_pos = k_c * e_pos
            ep2 = en2 = e_l = e_r = k_en2_t = q_ep2 = k_ep2 = k_el_t = q_er = k_er = None
        elif leaf == HALF:
            gc_2 = gc_c.view(hv, n, 2, HALF, dkd)
            mid2 = 0.5 * (gc_2[..., :1, :] + gc_2[..., -1:, :])
            ep2 = (gc_2 - mid2).exp()
            en2 = ep2.reciprocal()
            g_piv = gc_2[:, :, 0, -1:, :]
            e_l = (g_piv - gc_2[:, :, 0]).exp()
            e_r = (gc_2[:, :, 1] - g_piv).exp()
            qc_2 = q_c.view(hv, n, 2, HALF, dkd)
            kc_2 = k_c.view(hv, n, 2, HALF, dkd)
            k_en2_t = (kc_2 * en2).mT
            q_ep2 = qc_2 * ep2
            k_ep2 = kc_2 * ep2
            k_el_t = (kc_2[:, :, 0] * e_l).mT
            q_er = qc_2[:, :, 1] * e_r
            k_er = kc_2[:, :, 1] * e_r
            e_pos = e_neg = k_neg_t = q_pos = k_pos = None
        else:
            e_pos = e_neg = k_neg_t = q_pos = k_pos = None
            ep2 = en2 = e_l = e_r = k_en2_t = q_ep2 = k_ep2 = k_el_t = q_er = k_er = None

        H = dv.new_zeros(hv, dkd, b * dvd)
        out_buf = dv.new_empty(hv, b, n, CHUNK, dvd)
        bC = b * CHUNK
        bdv = b * dvd
        hv2 = 2 * hv
        bH = b * HALF
        for c in range(n):
            qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
            qdc, kdc, hku = qd[:, c], kd[:, c], m.hku[:, c]
            dqc = dq_c[:, :, c].repeat_interleave(rep_k, dim=0) if rep_k > 1 else dq_c[:, :, c]
            dkc = dk_c[:, :, c].repeat_interleave(rep_k, dim=0) if rep_k > 1 else dk_c[:, :, c]
            dgc = dg_c[:, :, c]
            dqc_eff = dqc + dgc * qc[:, None]
            dkc_p = dkc + dgc * kc[:, None]
            dkc_m = dkc - dgc * kc[:, None]
            if leaf >= CHUNK:
                assert e_pos is not None and e_neg is not None
                assert k_neg_t is not None and q_pos is not None and k_pos is not None
                ep_c = e_pos[:, c, None]
                kn_t_c = k_neg_t[:, c]
                dkm_neg_t = (dkc_m * e_neg[:, c, None]).reshape(hv, bC, dkd).mT
                a0 = (
                    torch.bmm((dqc_eff * ep_c).reshape(hv, bC, dkd), kn_t_c).view(hv, b, CHUNK, CHUNK)
                    + torch.bmm(q_pos[:, c], dkm_neg_t).view(hv, CHUNK, b, CHUNK).transpose(1, 2)
                ).tril(0)
                a1 = (
                    torch.bmm((dkc_p * ep_c).reshape(hv, bC, dkd), kn_t_c).view(hv, b, CHUNK, CHUNK)
                    + torch.bmm(k_pos[:, c], dkm_neg_t).view(hv, CHUNK, b, CHUNK).transpose(1, 2)
                ).tril(-1)
                a0_u = torch.bmm(a0.reshape(hv, bC, CHUNK), uc).view(hv, b, CHUNK, dvd)
                a1_u = torch.bmm(a1.reshape(hv, bC, CHUNK), uc).view(hv, b, CHUNK, dvd)
            elif leaf == HALF:
                assert ep2 is not None and en2 is not None and e_l is not None and e_r is not None
                assert k_en2_t is not None and q_ep2 is not None and k_ep2 is not None
                assert k_el_t is not None and q_er is not None and k_er is not None
                dqc_eff_2 = dqc_eff.view(hv, b, 2, HALF, dkd).transpose(1, 2)
                dkc_p_2 = dkc_p.view(hv, b, 2, HALF, dkd).transpose(1, 2)
                dkc_m_2 = dkc_m.view(hv, b, 2, HALF, dkd).transpose(1, 2)
                ep2_c = ep2[:, c, :, None]
                k_en2_t_c = k_en2_t[:, c].reshape(hv2, dkd, HALF)
                dkm_en2_t = (dkc_m_2 * en2[:, c, :, None]).reshape(hv2, bH, dkd).mT
                a0_d = (
                    torch.bmm((dqc_eff_2 * ep2_c).reshape(hv2, bH, dkd), k_en2_t_c).view(hv, 2, b, HALF, HALF)
                    + torch.bmm(q_ep2[:, c].reshape(hv2, HALF, dkd), dkm_en2_t)
                    .view(hv, 2, HALF, b, HALF)
                    .transpose(2, 3)
                ).tril(0)
                a1_d = (
                    torch.bmm((dkc_p_2 * ep2_c).reshape(hv2, bH, dkd), k_en2_t_c).view(hv, 2, b, HALF, HALF)
                    + torch.bmm(k_ep2[:, c].reshape(hv2, HALF, dkd), dkm_en2_t)
                    .view(hv, 2, HALF, b, HALF)
                    .transpose(2, 3)
                ).tril(-1)
                dkm_el_t = (dkc_m_2[:, 0] * e_l[:, c, None]).reshape(hv, bH, dkd).mT
                er_c = e_r[:, c, None]
                a0_rl = (
                    torch.bmm((dqc_eff_2[:, 1] * er_c).reshape(hv, bH, dkd), k_el_t[:, c]).view(hv, b, HALF, HALF)
                    + torch.bmm(q_er[:, c], dkm_el_t).view(hv, HALF, b, HALF).transpose(1, 2)
                )
                a1_rl = (
                    torch.bmm((dkc_p_2[:, 1] * er_c).reshape(hv, bH, dkd), k_el_t[:, c]).view(hv, b, HALF, HALF)
                    + torch.bmm(k_er[:, c], dkm_el_t).view(hv, HALF, b, HALF).transpose(1, 2)
                )
                uc_2 = uc.reshape(hv2, HALF, dvd)
                uc_0 = uc[:, :HALF]
                a0_du = torch.bmm(a0_d.reshape(hv2, bH, HALF), uc_2).view(hv, 2, b, HALF, dvd)
                a0_u = torch.cat(
                    (a0_du[:, 0], a0_du[:, 1] + torch.bmm(a0_rl.reshape(hv, bH, HALF), uc_0).view(hv, b, HALF, dvd)),
                    dim=2,
                )
                a1_du = torch.bmm(a1_d.reshape(hv2, bH, HALF), uc_2).view(hv, 2, b, HALF, dvd)
                a1_u = torch.cat(
                    (a1_du[:, 0], a1_du[:, 1] + torch.bmm(a1_rl.reshape(hv, bH, HALF), uc_0).view(hv, b, HALF, dvd)),
                    dim=2,
                )
            else:
                gc_cc = gc_c[:, c, None]
                a0 = _vec_gram(dqc_eff, kc[:, None], gc_cc, strict=False, leaf=leaf) + _vec_gram(
                    qc[:, None], dkc_m, gc_cc, strict=False, leaf=leaf
                )
                a1 = _vec_gram(dkc_p, kc[:, None], gc_cc, strict=True, leaf=leaf) + _vec_gram(
                    kc[:, None], dkc_m, gc_cc, strict=True, leaf=leaf
                )
                a0_u = torch.bmm(a0.reshape(hv, bC, CHUNK), uc).view(hv, b, CHUNK, dvd)
                a1_u = torch.bmm(a1.reshape(hv, bC, CHUNK), uc).view(hv, b, CHUNK, dvd)
            dcu = (
                a1_u
                + torch.bmm((dkc_p * qdc[:, None]).reshape(hv, bC, dkd), hku).view(hv, b, CHUNK, dvd)
                + torch.bmm(k_qd[:, c], H).view(hv, CHUNK, b, dvd).transpose(1, 2)
            )
            rhs_x = db_c[:, :, c] * vmc_c[:, c, None] + beta[:, c, None] * (dv_c[:, :, c] - dcu)
            x_cb = torch.bmm(m.tinv[:, c], rhs_x.transpose(1, 2).reshape(hv, CHUNK, bdv))
            out_buf[:, :, c] = (
                a0_u
                + torch.bmm((dqc_eff * qdc[:, None]).reshape(hv, bC, dkd), hku).view(hv, b, CHUNK, dvd)
                + torch.bmm(q_qd[:, c], H).view(hv, CHUNK, b, dvd).transpose(1, 2)
                + torch.bmm(m.qkd[:, c], x_cb).view(hv, CHUNK, b, dvd).transpose(1, 2)
            )
            dkm_u = torch.bmm(
                (dkc_m * kdc[:, None]).permute(0, 3, 1, 2).reshape(hv, dkd * b, CHUNK), uc
            ).view(hv, dkd, bdv)
            H = cd[:, c, :, None] * H + dkm_u + torch.bmm(k_kd_t[:, c], x_cb)
        return out_buf.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3)

    def to_chunks(x: torch.Tensor) -> torch.Tensor:
        xr = x.repeat_interleave(hv // x.shape[2], dim=2) if x.shape[2] != hv else x
        return F.pad(xr.permute(2, 0, 1, 3), (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))

    dq_c = to_chunks(dq)
    dk_c = to_chunks(dk)
    dv_c = to_chunks(dv)
    db_c = to_chunks(db[..., None])
    dg_c = to_chunks(dg[..., None])
    q_c, k_c, u_c, vmc_c, qh_c, kh_c = (x.unflatten(1, (n, CHUNK)) for x in (m.q, m.k, m.u, m.vmc, m.qh, m.kh))
    beta = m.beta.view(hv, n, CHUNK, 1)
    dec, qd, kd, cd = _decays_local(m.gc) if m.decays is None else m.decays
    assert dec is not None
    k_qd = k_c * qd[..., None]
    q_qd = q_c * qd[..., None]
    k_kd_t = (k_c * kd[..., None]).mT
    H = dv.new_zeros(hv, dkd, b * dvd)
    out_buf = dv.new_empty(hv, b, n, CHUNK, dvd)
    bC = b * CHUNK
    bdv = b * dvd
    for c in range(n):
        qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
        d_c = dec[:, c]
        d_tril = d_c.tril(-1)
        qdc, kdc = qd[:, c, :, None], kd[:, c, :, None]
        dqc, dkc, dgc, hku = dq_c[:, :, c], dk_c[:, :, c], dg_c[:, :, c], m.hku[:, c]
        e = dgc - dgc.mT
        dqc_kc = torch.bmm(dqc.reshape(hv, bC, dkd), kc.mT).view(hv, b, CHUNK, CHUNK)
        dkc_qc_t = torch.bmm(dkc.reshape(hv, bC, dkd), qc.mT).view(hv, b, CHUNK, CHUNK).mT
        a0 = (dqc_kc + dkc_qc_t) * d_c[:, None] + e * m.qkd[:, c, None]
        dk_kt = torch.bmm(dkc.reshape(hv, bC, dkd), kc.mT).view(hv, b, CHUNK, CHUNK)
        a1 = (dk_kt + dk_kt.mT) * d_tril[:, None] + e * m.kkd[:, c, None]
        dcu = (
            torch.bmm(a1.reshape(hv, bC, CHUNK), uc).view(hv, b, CHUNK, dvd)
            + torch.bmm((dkc * qdc[:, None]).reshape(hv, bC, dkd), hku).view(hv, b, CHUNK, dvd)
            + dgc * kh_c[:, c, None]
            + torch.bmm(k_qd[:, c], H).view(hv, CHUNK, b, dvd).transpose(1, 2)
        )
        rhs_x = db_c[:, :, c] * vmc_c[:, c, None] + beta[:, c, None] * (dv_c[:, :, c] - dcu)
        x_cb = torch.bmm(m.tinv[:, c], rhs_x.transpose(1, 2).reshape(hv, CHUNK, bdv))
        out_buf[:, :, c] = (
            torch.bmm(a0.reshape(hv, bC, CHUNK), uc).view(hv, b, CHUNK, dvd)
            + torch.bmm((dqc * qdc[:, None]).reshape(hv, bC, dkd), hku).view(hv, b, CHUNK, dvd)
            + dgc * qh_c[:, c, None]
            + torch.bmm(q_qd[:, c], H).view(hv, CHUNK, b, dvd).transpose(1, 2)
            + torch.bmm(m.qkd[:, c], x_cb).view(hv, CHUNK, b, dvd).transpose(1, 2)
        )
        dkm_u = torch.bmm(
            ((dkc - dgc * kc[:, None]) * kdc[:, None]).permute(0, 3, 1, 2).reshape(hv, dkd * b, CHUNK), uc
        ).view(hv, dkd, bdv)
        H = cd[:, c, None, None] * H + dkm_u + torch.bmm(k_kd_t[:, c], x_cb)
    return out_buf.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3)


def _delta_core_vjp(
    m: DeltaNet,
    go: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked reverse derivative of the delta rule on ``go`` ``[k, N_doc, BHv, dv]``."""
    b, N, hv, dvd = go.shape
    _, tp, dkd = m.q.shape
    n, S = tp // CHUNK, m.s0
    valid = torch.zeros(tp, 1, device=go.device, dtype=go.dtype)
    valid[S : S + N] = 1.0
    valid = valid.view(n, CHUNK, 1)
    q_c, k_c, u_c, vmc_c = (x.unflatten(1, (n, CHUNK)) for x in (m.q, m.k, m.u, m.vmc))
    beta = m.beta.view(hv, n, CHUNK, 1)
    if m.vector_decay:
        go_c = F.pad(go.permute(2, 0, 1, 3), (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))
        if m.decays is None:
            qd, kd, cd = _decays_vec(m.gc)
        else:
            _, qd, kd, cd = m.decays
        gc_c = m.gc.unflatten(1, (n, CHUNK))
        leaf = m.vec_leaf
        HALF = CHUNK // 2
        k_kd = k_c * kd
        q_qd_t = (q_c * qd).mT
        k_qd_t = (k_c * qd).mT
        if leaf >= CHUNK:
            mid = 0.5 * (gc_c[..., :1, :] + gc_c[..., -1:, :])
            e_pos = (gc_c - mid).exp()
            e_neg = e_pos.reciprocal()
            k_neg = k_c * e_neg
            q_pos = q_c * e_pos
            k_pos = k_c * e_pos
            ep2 = en2 = e_l = e_r = k_en2 = q_ep2 = k_ep2 = k_el = q_er = k_er = None
        elif leaf == HALF:
            gc_2 = gc_c.view(hv, n, 2, HALF, dkd)
            mid2 = 0.5 * (gc_2[..., :1, :] + gc_2[..., -1:, :])
            ep2 = (gc_2 - mid2).exp()
            en2 = ep2.reciprocal()
            g_piv = gc_2[:, :, 0, -1:, :]
            e_l = (g_piv - gc_2[:, :, 0]).exp()
            e_r = (gc_2[:, :, 1] - g_piv).exp()
            qc_2 = q_c.view(hv, n, 2, HALF, dkd)
            kc_2 = k_c.view(hv, n, 2, HALF, dkd)
            k_en2 = kc_2 * en2
            q_ep2 = qc_2 * ep2
            k_ep2 = kc_2 * ep2
            k_el = kc_2[:, :, 0] * e_l
            q_er = qc_2[:, :, 1] * e_r
            k_er = kc_2[:, :, 1] * e_r
            e_pos = e_neg = k_neg = q_pos = k_pos = None
        else:
            e_pos = e_neg = k_neg = q_pos = k_pos = None
            ep2 = en2 = e_l = e_r = k_en2 = q_ep2 = k_ep2 = k_el = q_er = k_er = None

        A = go.new_zeros(hv, dkd, b * dvd)
        gq_out = go.new_empty(hv, b, n, CHUNK, dkd)
        gk_out = go.new_empty(hv, b, n, CHUNK, dkd)
        gdgc_out = go.new_empty(hv, b, n, CHUNK, dkd)
        gv_out = go.new_empty(hv, b, n, CHUNK, dvd)
        gb_out = go.new_empty(hv, b, n, CHUNK)
        bC = b * CHUNK
        bdv = b * dvd
        hv2 = 2 * hv
        bH = b * HALF
        for c in reversed(range(n)):
            qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
            qdc, kdc, hku_c = qd[:, c], kd[:, c], m.hku[:, c]
            goc = go_c[:, :, c]
            goc_cb = goc.transpose(1, 2).reshape(hv, CHUNK, bdv)
            rhs = torch.bmm(m.qkd[:, c].mT, goc_cb) + torch.bmm(k_kd[:, c], A)
            gr_cb = torch.bmm(m.tinv[:, c].mT, rhs) * valid[c]
            gr = gr_cb.view(hv, CHUNK, b, dvd).transpose(1, 2)
            gbl_cb = -beta[:, c] * gr_cb
            gbl = gbl_cb.view(hv, CHUNK, b, dvd).transpose(1, 2)
            p = torch.bmm(goc.reshape(hv, bC, dvd), uc.mT).view(hv, b, CHUNK, CHUNK)
            pb = torch.bmm(gbl.reshape(hv, bC, dvd), uc.mT).view(hv, b, CHUNK, CHUNK)
            u_a = (
                torch.bmm(uc, A.view(hv, dkd, b, dvd).permute(0, 3, 2, 1).reshape(hv, dvd, b * dkd))
                .view(hv, CHUNK, b, dkd)
                .transpose(1, 2)
            )
            if leaf >= CHUNK:
                assert e_pos is not None and e_neg is not None
                assert k_neg is not None and q_pos is not None and k_pos is not None
                ep_c = e_pos[:, c, None]
                en_c = e_neg[:, c, None]
                pm = p.tril(0)
                pbm = pb.tril(-1)
                gq = (
                    ep_c * torch.bmm(pm.reshape(hv, bC, CHUNK), k_neg[:, c]).view(hv, b, CHUNK, dkd)
                    + torch.bmm(goc.reshape(hv, bC, dvd), hku_c.mT).view(hv, b, CHUNK, dkd) * qdc[:, None]
                )
                gkh = (
                    ep_c * torch.bmm(pbm.reshape(hv, bC, CHUNK), k_neg[:, c]).view(hv, b, CHUNK, dkd)
                    + torch.bmm(gbl.reshape(hv, bC, dvd), hku_c.mT).view(hv, b, CHUNK, dkd) * qdc[:, None]
                )
                gkt = (
                    en_c
                    * (
                        torch.bmm(pm.mT.reshape(hv, bC, CHUNK), q_pos[:, c])
                        + torch.bmm(pbm.mT.reshape(hv, bC, CHUNK), k_pos[:, c])
                    ).view(hv, b, CHUNK, dkd)
                    + u_a * kdc[:, None]
                )
            elif leaf == HALF:
                assert ep2 is not None and en2 is not None and e_l is not None and e_r is not None
                assert k_en2 is not None and q_ep2 is not None and k_ep2 is not None
                assert k_el is not None and q_er is not None and k_er is not None
                pm_d = torch.stack((p[:, :, :HALF, :HALF].tril(0), p[:, :, HALF:, HALF:].tril(0)), dim=1)
                pm_10 = p[:, :, HALF:, :HALF]
                pbm_d = torch.stack((pb[:, :, :HALF, :HALF].tril(-1), pb[:, :, HALF:, HALF:].tril(-1)), dim=1)
                pbm_10 = pb[:, :, HALF:, :HALF]
                ep2_c = ep2[:, c, :, None]
                en2_c = en2[:, c, :, None]
                er_c = e_r[:, c, None]
                el_c = e_l[:, c, None]
                k_en2_c = k_en2[:, c].reshape(hv2, HALF, dkd)
                gq_d = ep2_c * torch.bmm(pm_d.reshape(hv2, bH, HALF), k_en2_c).view(hv, 2, b, HALF, dkd)
                gq_rl = er_c * torch.bmm(pm_10.reshape(hv, bH, HALF), k_el[:, c]).view(hv, b, HALF, dkd)
                gq = (
                    torch.cat((gq_d[:, 0], gq_d[:, 1] + gq_rl), dim=2)
                    + torch.bmm(goc.reshape(hv, bC, dvd), hku_c.mT).view(hv, b, CHUNK, dkd) * qdc[:, None]
                )
                gkh_d = ep2_c * torch.bmm(pbm_d.reshape(hv2, bH, HALF), k_en2_c).view(hv, 2, b, HALF, dkd)
                gkh_rl = er_c * torch.bmm(pbm_10.reshape(hv, bH, HALF), k_el[:, c]).view(hv, b, HALF, dkd)
                gkh = (
                    torch.cat((gkh_d[:, 0], gkh_d[:, 1] + gkh_rl), dim=2)
                    + torch.bmm(gbl.reshape(hv, bC, dvd), hku_c.mT).view(hv, b, CHUNK, dkd) * qdc[:, None]
                )
                gkt_d = en2_c * (
                    torch.bmm(pm_d.mT.reshape(hv2, bH, HALF), q_ep2[:, c].reshape(hv2, HALF, dkd))
                    + torch.bmm(pbm_d.mT.reshape(hv2, bH, HALF), k_ep2[:, c].reshape(hv2, HALF, dkd))
                ).view(hv, 2, b, HALF, dkd)
                gkt_rl = el_c * (
                    torch.bmm(pm_10.mT.reshape(hv, bH, HALF), q_er[:, c])
                    + torch.bmm(pbm_10.mT.reshape(hv, bH, HALF), k_er[:, c])
                ).view(hv, b, HALF, dkd)
                gkt = torch.cat((gkt_d[:, 0] + gkt_rl, gkt_d[:, 1]), dim=2) + u_a * kdc[:, None]
            else:
                gc_cc = gc_c[:, c, None]
                gq = _vec_apply(p, kc[:, None], gc_cc, strict=False, leaf=leaf) + torch.bmm(
                    goc.reshape(hv, bC, dvd), hku_c.mT
                ).view(hv, b, CHUNK, dkd) * qdc[:, None]
                gkh = _vec_apply(pb, kc[:, None], gc_cc, strict=True, leaf=leaf) + torch.bmm(
                    gbl.reshape(hv, bC, dvd), hku_c.mT
                ).view(hv, b, CHUNK, dkd) * qdc[:, None]
                gkt = (
                    _vec_apply_t(p, qc[:, None], gc_cc, strict=False, leaf=leaf)
                    + _vec_apply_t(pb, kc[:, None], gc_cc, strict=True, leaf=leaf)
                    + u_a * kdc[:, None]
                )
            gq_out[:, :, c] = gq
            gk_out[:, :, c] = gkh + gkt
            gdgc_out[:, :, c] = gq * qc[:, None] + (gkh - gkt) * kc[:, None]
            gv_out[:, :, c] = beta[:, c, None] * gr
            gb_out[:, :, c] = (gr * vmc_c[:, c, None]).sum(dim=-1)
            A = cd[:, c, :, None] * A + torch.bmm(q_qd_t[:, c], goc_cb) + torch.bmm(k_qd_t[:, c], gbl_cb)

        return (
            gq_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3),
            gk_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3),
            gv_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3),
            gb_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0),
            gdgc_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3),
        )

    go_c = F.pad(go.permute(2, 0, 1, 3), (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))
    dec, qd, kd, cd = _decays_local(m.gc) if m.decays is None else m.decays
    assert dec is not None
    k_kd = k_c * kd[..., None]
    q_qd_t = (q_c * qd[..., None]).mT
    k_qd_t = (k_c * qd[..., None]).mT
    A = go.new_zeros(hv, dkd, b * dvd)
    gq_out = go.new_empty(hv, b, n, CHUNK, dkd)
    gk_out = go.new_empty(hv, b, n, CHUNK, dkd)
    gdgc_out = go.new_empty(hv, b, n, CHUNK)
    gv_out = go.new_empty(hv, b, n, CHUNK, dvd)
    gb_out = go.new_empty(hv, b, n, CHUNK)
    bC = b * CHUNK
    bdv = b * dvd
    for c in reversed(range(n)):
        qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
        d_c = dec[:, c]
        d_tril = d_c.tril(-1)
        qdc, kdc, hku_c = qd[:, c, :, None], kd[:, c, :, None], m.hku[:, c]
        goc = go_c[:, :, c]
        goc_cb = goc.transpose(1, 2).reshape(hv, CHUNK, bdv)
        rhs = torch.bmm(m.qkd[:, c].mT, goc_cb) + torch.bmm(k_kd[:, c], A)
        gr_cb = torch.bmm(m.tinv[:, c].mT, rhs) * valid[c]
        gr = gr_cb.view(hv, CHUNK, b, dvd).transpose(1, 2)
        gbl_cb = -beta[:, c] * gr_cb
        gbl = gbl_cb.view(hv, CHUNK, b, dvd).transpose(1, 2)
        p = torch.bmm(goc.reshape(hv, bC, dvd), uc.mT).view(hv, b, CHUNK, CHUNK) * d_c[:, None]
        pb = torch.bmm(gbl.reshape(hv, bC, dvd), uc.mT).view(hv, b, CHUNK, CHUNK) * d_tril[:, None]
        u_a = (
            torch.bmm(uc, A.view(hv, dkd, b, dvd).permute(0, 3, 2, 1).reshape(hv, dvd, b * dkd))
            .view(hv, CHUNK, b, dkd)
            .transpose(1, 2)
        )
        gq = (
            torch.bmm(p.reshape(hv, bC, CHUNK), kc).view(hv, b, CHUNK, dkd)
            + torch.bmm(goc.reshape(hv, bC, dvd), hku_c.mT).view(hv, b, CHUNK, dkd) * qdc[:, None]
        )
        gkh = (
            torch.bmm(pb.reshape(hv, bC, CHUNK), kc).view(hv, b, CHUNK, dkd)
            + torch.bmm(gbl.reshape(hv, bC, dvd), hku_c.mT).view(hv, b, CHUNK, dkd) * qdc[:, None]
        )
        gkt = (
            torch.bmm(p.mT.reshape(hv, bC, CHUNK), qc) + torch.bmm(pb.mT.reshape(hv, bC, CHUNK), kc)
        ).view(hv, b, CHUNK, dkd) + u_a * kdc[:, None]
        gq_out[:, :, c] = gq
        gk_out[:, :, c] = gkh + gkt
        gdgc_out[:, :, c] = (gq * qc[:, None]).sum(dim=-1) + ((gkh - gkt) * kc[:, None]).sum(dim=-1)
        gv_out[:, :, c] = beta[:, c, None] * gr
        gb_out[:, :, c] = (gr * vmc_c[:, c, None]).sum(dim=-1)
        A = cd[:, c, None, None] * A + torch.bmm(q_qd_t[:, c], goc_cb) + torch.bmm(k_qd_t[:, c], gbl_cb)

    return (
        gq_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3),
        gk_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3),
        gv_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0, 3),
        gb_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0),
        gdgc_out.flatten(2, 3)[:, :, S : S + N].permute(1, 2, 0),
    )


def _delta_jvp(
    m: DeltaNet,
    xn: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    """Push tangents ``xn`` ``[k, B*N, d]`` through DeltaNet; returns ``[k, B*N, d]`` in ``work``."""
    dt = m.w_out.dtype
    work = promote_work_dtype(dt)
    if m.rx is not None and c is None:
        xn, c = xn[..., :-1], xn[..., -1:].to(work)
    k_dir, N_tot, _ = xn.shape
    B_doc = m.batch_size
    N_doc = N_tot // B_doc
    BHv, dv = m.u.shape[0], m.u.shape[-1]
    hv = BHv // B_doc
    hk, dk = m.q0.shape[1], m.q0.shape[2]

    z_fp8: torch.Tensor | None = None
    if fp8_w is not None:
        assert seed is not None
        x8, sx = cuda_kernels.sr_fp8_quant(xn, seed)
        mixed = _lin8(x8, sx, fp8_w["w_qkv"], dt)
        z_fp8 = _lin8(x8, sx, fp8_w["w_z"], dt)
        del x8, sx
    else:
        if m.w_qkv is not None:
            mixed = _lin(xn, m.w_qkv)
        else:
            assert m.w_qkv_parts is not None
            wq, wk, wv = m.w_qkv_parts
            mixed = torch.cat((_lin(xn, wq), _lin(xn, wk), _lin(xn, wv)), dim=-1)

    use_cuda_core = (
        (not m.vector_decay)
        and cuda_kernels.available()
        and xn.is_cuda
        and work == torch.float32
        and cuda_kernels.supports(dk, dv)
    )
    if use_cuda_core:
        dq_in, dk_in, dv_in = cuda_kernels.delta_conv_in(m, mixed)
        del mixed
        if m.B is not None:
            dq_in = torch.einsum("bndhk,hke->bndhe", dq_in.unflatten(2, (B_doc, hk)), m.B).flatten(2, 3).contiguous()
    else:
        dc = _conv(mixed.to(work).view(k_dir * B_doc, N_doc, -1), m.wc).reshape(k_dir, N_tot, -1) * m.sc
        del mixed
        dq0, dk0, dvv = dc.split([hk * dk, hk * dk, hv * dv], dim=-1)
        dq = _l2_jvp(dq0.view(k_dir, N_tot, hk, dk), m.q0, m.rq0) * (dk**-0.5)
        dkk = _l2_jvp(dk0.view(k_dir, N_tot, hk, dk), m.k0, m.rk0)
        if m.B is not None:
            dq = torch.einsum("bnhk,hke->bnhe", dq, m.B).contiguous()
        if B_doc > 1:
            dq_in = dq.view(k_dir, B_doc, N_doc, hk, dk).transpose(1, 2).reshape(k_dir, N_doc, B_doc * hk, dk).contiguous()
            dk_in = dkk.view(k_dir, B_doc, N_doc, hk, dk).transpose(1, 2).reshape(k_dir, N_doc, B_doc * hk, dk).contiguous()
            dv_in = dvv.view(k_dir, B_doc, N_doc, hv, dv).transpose(1, 2).reshape(k_dir, N_doc, BHv, dv).contiguous()
            del dq, dkk
        else:
            dq_in, dk_in, dv_in = dq, dkk, dvv.view(k_dir, N_doc, hv, dv).clone()
        del dc, dq0, dk0, dvv

    lb = _lin(xn, m.w_b).to(work)
    la = _lin(xn, m.w_a).to(work)
    if c is not None:
        assert m.bu is not None and m.au is not None
        lb = lb - c * m.bu
        la = la - c * m.au

    db = m.db * lb
    del lb
    if m.vector_decay:
        la = (la * m.dga).view(k_dir, B_doc, N_doc, hv, dk).cumsum(dim=2)
        if B_doc > 1:
            db_in = db.view(k_dir, B_doc, N_doc, hv).transpose(1, 2).reshape(k_dir, N_doc, BHv)
            dg_in = la.transpose(1, 2).reshape(k_dir, N_doc, BHv, dk)
        else:
            db_in = db
            dg_in = la.squeeze(1)
        del la, db
    else:
        dg = (m.dga * la).view(k_dir, B_doc, N_doc, hv).cumsum(dim=2).reshape(k_dir, N_tot, hv)
        del la
        if B_doc > 1:
            db_in = db.view(k_dir, B_doc, N_doc, hv).transpose(1, 2).reshape(k_dir, N_doc, BHv).contiguous()
            dg_in = dg.view(k_dir, B_doc, N_doc, hv).transpose(1, 2).reshape(k_dir, N_doc, BHv).contiguous()
            del db, dg
        else:
            db_in, dg_in = db, dg

    do_core = (cuda_kernels.delta_jvp if use_cuda_core else _delta_core_jvp)(m, dq_in, dk_in, dv_in, db_in, dg_in)
    del dq_in, dk_in, dv_in, db_in, dg_in
    if B_doc > 1:
        do = do_core.view(k_dir, N_doc, B_doc, hv, dv).transpose(1, 2).reshape(k_dir, N_tot, hv, dv)
        del do_core
    else:
        do = do_core

    z = z_fp8 if z_fp8 is not None else _lin(xn, m.w_z)
    zf = z.to(work).view(k_dir, N_tot, hv, dv)
    del z, z_fp8
    if c is not None and m.zu is not None:
        zf = zf - c[..., None] * m.zu

    do = do - (m.oh * do).mean(dim=-1, keepdim=True) * m.oh
    dy = do * m.zo + zf * m.zg
    del do, zf
    return _lin(dy.reshape(k_dir, N_tot, -1).to(dt), m.w_out, None if fp8_w is None else fp8_w["w_out"], seed).to(work)


def _delta_vjp(
    m: DeltaNet,
    G: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
    split_rx: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Pull cotangents ``G`` ``[k, B*N, d]`` back through DeltaNet."""
    dt = m.w_out.dtype
    work = promote_work_dtype(dt)
    k_dir, N_tot, _ = G.shape
    B_doc = m.batch_size
    N_doc = N_tot // B_doc
    BHv, dv = m.u.shape[0], m.u.shape[-1]
    hv = BHv // B_doc
    hk, dk = m.q0.shape[1], m.q0.shape[2]

    def w8(name: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        return None if fp8_w is None else fp8_w[name]

    gy = _lin_t(G.to(dt), m.w_out, w8("w_out_t"), seed).to(work).view(k_dir, N_tot, hv, dv)
    gz = gy * m.zg
    gx = _lin_t(gz.reshape(k_dir, N_tot, -1).to(dt), m.w_z, w8("w_z_t"), seed).to(work)
    e_z: torch.Tensor | None = (
        -(gz * m.zu).sum(dim=(-2, -1)).unsqueeze(-1)
        if (m.rx is not None and m.zu is not None)
        else None
    )
    del gz
    go = gy * m.zo
    del gy
    go = go - (m.oh * go).mean(dim=-1, keepdim=True) * m.oh

    go_in = (
        go.view(k_dir, B_doc, N_doc, hv, dv).transpose(1, 2).reshape(k_dir, N_doc, BHv, dv).contiguous()
        if B_doc > 1
        else go
    )
    del go
    use_cuda_core = (
        (not m.vector_decay)
        and cuda_kernels.available()
        and G.is_cuda
        and work == torch.float32
        and cuda_kernels.supports(dk, dv)
    )
    gdq_c, gdk_c, gdv_c, gbeta_c, gdgc_c = (cuda_kernels.delta_vjp if use_cuda_core else _delta_core_vjp)(m, go_in)
    del go_in

    if m.vector_decay:
        if B_doc > 1:
            gbeta = gbeta_c.view(k_dir, N_doc, B_doc, hv).transpose(1, 2).reshape(k_dir, N_tot, hv)
            gdgc_b = gdgc_c.view(k_dir, N_doc, B_doc, hv, dk).transpose(1, 2)
        else:
            gbeta = gbeta_c
            gdgc_b = gdgc_c.unsqueeze(1)
        del gbeta_c, gdgc_c
        gdg_flip = gdgc_b.flip(2)
        del gdgc_b
        gdg_flip = gdg_flip.cumsum(dim=2)
        gdg = gdg_flip.flip(2).reshape(k_dir, N_tot, hv * dk)
        del gdg_flip
    else:
        if B_doc > 1:
            gbeta = gbeta_c.view(k_dir, N_doc, B_doc, hv).transpose(1, 2).reshape(k_dir, N_tot, hv)
            gdgc = gdgc_c.view(k_dir, N_doc, B_doc, hv).transpose(1, 2).reshape(k_dir, N_tot, hv)
        else:
            gbeta, gdgc = gbeta_c, gdgc_c
        del gbeta_c, gdgc_c
        gdg = gdgc.view(k_dir, B_doc, N_doc, hv).flip(2).cumsum(dim=2).flip(2).reshape(k_dir, N_tot, hv)
        del gdgc
    gb, ga = gbeta * m.db, gdg * m.dga
    del gbeta, gdg
    gx = gx + _lin_t(gb.to(dt), m.w_b).to(work) + _lin_t(ga.to(dt), m.w_a).to(work)

    e: torch.Tensor | None = None
    if m.rx is not None:
        assert m.bu is not None and m.au is not None
        e_acc = -((gb * m.bu).sum(dim=-1) + (ga * m.au).sum(dim=-1)).unsqueeze(-1)
        if e_z is not None:
            e_acc = e_acc + e_z
        e = e_acc
    del gb, ga, e_z

    def _qkv_back(conv_dt: torch.Tensor) -> torch.Tensor:
        if fp8_w is not None:
            assert seed is not None
            return cuda_kernels.linear_fp8_sr(conv_dt, fp8_w["w_qkv_t"][0], fp8_w["w_qkv_t"][1], seed).to(work)
        if m.w_qkv is not None:
            return _lin_t(conv_dt, m.w_qkv).to(work)
        assert m.w_qkv_parts is not None
        wq, wk, wv = m.w_qkv_parts
        cq_t, ck_t, cv_t = conv_dt.split([int(wq.shape[0]), int(wk.shape[0]), int(wv.shape[0])], dim=-1)
        return (_lin_t(cq_t, wq) + _lin_t(ck_t, wk) + _lin_t(cv_t, wv)).to(work)

    if use_cuda_core:
        if m.B is not None:
            gdq_c = (
                torch.einsum("bndhre,hke->bndhrk", gdq_c.unflatten(2, (B_doc, hk, hv // hk)), m.B)
                .flatten(2, 4)
                .contiguous()
            )
        gx = gx + _qkv_back(cuda_kernels.delta_conv_out(m, gdq_c, gdk_c, gdv_c, dt))
    else:
        if B_doc > 1:
            gdq = gdq_c.view(k_dir, N_doc, B_doc, hv, dk).transpose(1, 2).reshape(k_dir, N_tot, hv, dk)
            gdk = gdk_c.view(k_dir, N_doc, B_doc, hv, dk).transpose(1, 2).reshape(k_dir, N_tot, hv, dk)
            gdv = gdv_c.view(k_dir, N_doc, B_doc, hv, dv).transpose(1, 2).reshape(k_dir, N_tot, hv, dv)
        else:
            gdq, gdk, gdv = gdq_c, gdk_c, gdv_c
        del gdq_c, gdk_c, gdv_c
        rep = hv // hk
        if rep == 1:
            gq_hk, gk_hk = gdq, gdk
        else:
            def _sum_rep(t: torch.Tensor) -> torch.Tensor:
                if not t.is_contiguous():
                    u = t.unflatten(2, (hk, rep))
                    acc = u[:, :, :, 0]
                    for r in range(1, rep):
                        acc = acc + u[:, :, :, r]
                    return acc
                return t.unflatten(2, (hk, rep)).sum(dim=3)

            gq_hk, gk_hk = _sum_rep(gdq), _sum_rep(gdk)
        del gdq, gdk
        if m.B is not None:
            gq_hk = torch.einsum("bnhe,hke->bnhk", gq_hk, m.B)
        gq0 = _l2_jvp(gq_hk * (dk**-0.5), m.q0, m.rq0).reshape(k_dir, N_tot, -1)
        gk0 = _l2_jvp(gk_hk, m.k0, m.rk0).reshape(k_dir, N_tot, -1)
        del gq_hk, gk_hk
        gc_all = torch.cat((gq0, gk0, gdv.reshape(k_dir, N_tot, -1)), dim=-1) * m.sc
        del gq0, gk0, gdv
        conv_back = _conv_t(gc_all.view(k_dir * B_doc, N_doc, -1), m.wc).reshape(k_dir, N_tot, -1)
        del gc_all
        gx = gx + _qkv_back(conv_back.to(dt))

    if split_rx:
        return gx, e
    return gx if e is None else torch.cat((gx, e), dim=-1)


def delta_pattern_prefix(la: DeltaNetSpec | nn.Module, x_pre: torch.Tensor) -> dict[str, Any]:
    """Precompute a DeltaNet layer's prefix state over ``D`` documents ``x_pre`` ``[D, P, d]`` for
    :func:`delta_pattern_suffix_key`: avoids recomputing the prefix for every token batch."""
    spec = la if isinstance(la, DeltaNetSpec) else deltanet_to_spec(la)
    work = promote_work_dtype(x_pre.dtype)
    D, P = int(x_pre.shape[0]), int(x_pre.shape[1])
    hk, hv, dk = spec.num_k_heads, spec.num_v_heads, spec.head_k_dim
    rep = hv // hk
    kd = hk * dk
    w_qk = spec.w_qkv[: 2 * kd].contiguous()
    wc_qk = spec.conv_w[: 2 * kd].to(work).contiguous()
    K = int(wc_qk.shape[-1])
    mixed_p = F.linear(x_pre, w_qk.to(x_pre.dtype)).to(work)  # [D, P, 2*kd]
    c_p = _conv_eager(mixed_p, wc_qk)
    k0_p = F.silu(c_p)[..., kd:].view(D, P, hk, dk)
    kh_p = _l2(k0_p, spec.eps)[0].transpose(1, 2)  # [D, Hk, P, dk]
    beta_p = (spec.beta_scale * torch.sigmoid(F.linear(x_pre, spec.w_b.to(x_pre.dtype)).to(work))).transpose(1, 2)
    g_p_raw, _ = _delta_decay(
        F.linear(x_pre, spec.w_a.to(x_pre.dtype)).to(work),
        spec.A_log,
        spec.dt_bias,
        hv=hv,
        dk=dk,
        vector_decay=spec.vector_decay,
        lower_bound=spec.decay_lower_bound,
        work=work,
    )
    if spec.vector_decay:
        g_pt = g_p_raw.transpose(1, 2)
        if work == torch.float32:
            g_pt = g_pt.clamp_min(-105.0)
        gc_p = g_pt.cumsum(dim=2)  # [D, Hv, P, dk]
        kh_p_rep = kh_p.repeat_interleave(rep, dim=1) if rep > 1 else kh_p
        leaf_p = _vec_choose_leaf(gc_p, lower_bound=spec.decay_lower_bound)
        L_pp = torch.eye(P, device=x_pre.device, dtype=work) + beta_p[..., None] * _vec_gram(
            kh_p_rep, kh_p_rep, gc_p, strict=True, leaf=leaf_p
        )
        Linv_beta_p = _unit_tril_inv(L_pp) * beta_p[..., None, :]  # [D, Hv, P, P]
        if P > 0:
            gc_ref = gc_p[:, :, -1:, :]  # [D, Hv, 1, dk]
            kp_dec = kh_p_rep * (gc_ref - gc_p).exp()  # [D, Hv, P, dk]
            K_pre_M = kp_dec.mT @ Linv_beta_p  # [D, Hv, dk, P]
        else:
            gc_ref = gc_p.new_zeros((D, hv, 1, dk))
            K_pre_M = kh_p.new_zeros((D, hv, dk, 0))
    else:
        g_ps = g_p_raw.transpose(1, 2)
        if work == torch.float32:
            g_ps = g_ps.clamp_min(-105.0)
        gc_p = g_ps.cumsum(dim=-1)
        kk_p_k = kh_p @ kh_p.mT
        if work == torch.float32 and cuda_kernels.available() and x_pre.is_cuda:
            L_pp, _ = cuda_kernels.delta_lw(kk_p_k, kk_p_k, gc_p, beta_p, w_dtype=torch.float32)
        elif work == torch.float32 and x_pre.is_mps and mps_kernels.available():
            L_pp, _ = mps_kernels.delta_lw(kk_p_k, kk_p_k, gc_p, beta_p)
        else:
            gam_p, strict_p = _decay_mask(gc_p, gc_p, 0)
            L_pp = torch.eye(P, device=x_pre.device, dtype=work) + beta_p[..., None] * (
                kk_p_k.repeat_interleave(rep, dim=1) * gam_p * strict_p
            )
        Linv_beta_p = _unit_tril_inv(L_pp) * beta_p[..., None, :]  # [D, Hv, P, P]
        if P > 0:
            gc_ref = gc_p[..., -1:]  # [D, Hv, 1]
            kp_dec = kh_p.repeat_interleave(rep, dim=1) * (gc_ref - gc_p).exp()[..., None]  # [D, Hv, P, dk]
            K_pre_M = kp_dec.mT @ Linv_beta_p  # [D, Hv, dk, P]
        else:
            gc_ref = gc_p.new_zeros((D, hv, 1))
            K_pre_M = kh_p.new_zeros((D, hv, dk, 0))
    if K > 1:
        tail_raw = mixed_p[:, -(K - 1) :]
        if int(tail_raw.shape[1]) < K - 1:
            tail_raw = F.pad(tail_raw, (0, 0, K - 1 - int(tail_raw.shape[1]), 0))
        conv_tail = tail_raw.contiguous()
    else:
        conv_tail = mixed_p[:, :0].contiguous()
    return {
        "conv_tail": conv_tail,
        "kh_p": kh_p,
        "gc_p": gc_p,
        "gc_ref": gc_ref,
        "K_pre_M": K_pre_M,
        "w_qk": w_qk,
        "wc_qk": wc_qk,
        "spec": spec,
    }


def delta_pattern_suffix_key(
    la: DeltaNetSpec | nn.Module,
    pre: dict[str, Any],
    x_suf: torch.Tensor,
) -> torch.Tensor:
    """Exact mean normalized ``|A|`` received by the token at ``P`` from the ``S - 1`` positions after it
    (``[D*B, Hv]``), given :func:`delta_pattern_prefix`'s cached prefix and suffix inputs ``x_suf`` ``[D*B, S, d]``."""
    spec: DeltaNetSpec = pre["spec"] if "spec" in pre else (la if isinstance(la, DeltaNetSpec) else deltanet_to_spec(la))
    work = promote_work_dtype(x_suf.dtype)
    D, hk, P, dk = (int(s) for s in pre["kh_p"].shape)
    DB, S = int(x_suf.shape[0]), int(x_suf.shape[1])
    B = DB // D
    hv = spec.num_v_heads
    rep = hv // hk
    kd = hk * dk
    wc_qk = pre["wc_qk"]
    mixed_s = F.linear(x_suf, pre["w_qk"].to(x_suf.dtype)).to(work)  # [DB, S, 2*kd]
    tail = pre["conv_tail"]
    c_s = _conv_eager(mixed_s, wc_qk, tail if int(tail.shape[1]) > 0 else None)
    q0_s, k0_s = F.silu(c_s).split([kd, kd], dim=-1)
    qn_s = _l2(q0_s.view(DB, S, hk, dk), spec.eps)[0]
    if spec.B is not None:
        qn_s = torch.einsum("bthk,hke->bthe", qn_s, spec.B.to(work))
    qh_s = (qn_s * (dk**-0.5)).transpose(1, 2)  # [DB, Hk, S, dk]
    kh_s = _l2(k0_s.view(DB, S, hk, dk), spec.eps)[0].transpose(1, 2)
    beta_s = (spec.beta_scale * torch.sigmoid(F.linear(x_suf, spec.w_b.to(x_suf.dtype)).to(work))).transpose(1, 2)
    g_s_raw, _ = _delta_decay(
        F.linear(x_suf, spec.w_a.to(x_suf.dtype)).to(work),
        spec.A_log,
        spec.dt_bias,
        hv=hv,
        dk=dk,
        vector_decay=spec.vector_decay,
        lower_bound=spec.decay_lower_bound,
        work=work,
    )
    qh_rep_full = qh_s.repeat_interleave(rep, dim=1) if rep > 1 else qh_s
    kh_rep = kh_s.repeat_interleave(rep, dim=1) if rep > 1 else kh_s
    if spec.vector_decay:
        g_st = g_s_raw.transpose(1, 2)
        if work == torch.float32:
            g_st = g_st.clamp_min(-105.0)
        g_s_cum = g_st.cumsum(dim=2)  # [DB, Hv, S, dk]
        leaf_s = _vec_choose_leaf(g_s_cum, lower_bound=spec.decay_lower_bound)
        L_ss = torch.eye(S, device=x_suf.device, dtype=work) + beta_s[..., None] * _vec_gram(
            kh_rep, kh_rep, g_s_cum, strict=True, leaf=leaf_s
        )
        W_ss = _vec_gram(qh_rep_full, kh_rep, g_s_cum, strict=False, leaf=leaf_s)
        W_as = W_ss[:, :, 1:]
        g_s_exp = g_s_cum.exp()  # [DB, Hv, S, dk]
    else:
        g_ss = g_s_raw.transpose(1, 2)
        if work == torch.float32:
            g_ss = g_ss.clamp_min(-105.0)
        g_s_cum = g_ss.cumsum(dim=-1)  # [DB, Hv, S]
        qk_ss = qh_s @ kh_s.mT
        kk_ss = kh_s @ kh_s.mT
        if work == torch.float32 and cuda_kernels.available() and x_suf.is_cuda:
            L_ss, W_ss = cuda_kernels.delta_lw(qk_ss, kk_ss, g_s_cum, beta_s, w_dtype=torch.float32)
            W_as = W_ss[:, :, 1:]
        elif work == torch.float32 and x_suf.is_mps and mps_kernels.available():
            L_ss, W_ss = mps_kernels.delta_lw(qk_ss, kk_ss, g_s_cum, beta_s)
            W_as = W_ss[:, :, 1:]
        else:
            gam_ss, strict_ss = _decay_mask(g_s_cum, g_s_cum, 0)
            L_ss = torch.eye(S, device=x_suf.device, dtype=work) + beta_s[..., None] * (
                kk_ss.repeat_interleave(rep, dim=1) * gam_ss * strict_ss
            )
            W_as = qk_ss[:, :, 1:].repeat_interleave(rep, dim=1) * gam_ss[:, :, 1:]
        g_s_exp = g_s_cum.exp()[..., None]  # [DB, Hv, S, 1]
    Linv_ss = _unit_tril_inv(L_ss)
    M_as = W_as @ Linv_ss
    A_as = M_as * beta_s[:, :, None, :]

    if P == 0:
        return (A_as[..., 0].abs() / A_as.abs().sum(dim=-1).clamp_min(1e-30)).mean(dim=-1)

    qh_rep = qh_rep_full[:, :, 1:]
    q_eff = qh_rep * g_s_exp[:, :, 1:] - M_as @ (kh_rep * (beta_s[..., None] * g_s_exp))  # [DB, Hv, S-1, dk]
    q_eff_d = q_eff.view(D, B, hv, S - 1, dk).transpose(1, 2).reshape(D, hv, B * (S - 1), dk)
    K_pre_M: torch.Tensor = pre["K_pre_M"]  # [D, Hv, dk, P]
    A_ap = (q_eff_d @ K_pre_M).view(D, hv, B, S - 1, P).transpose(1, 2).reshape(DB, hv, S - 1, P)
    return (A_as[..., 0].abs() / (A_ap.abs().sum(dim=-1) + A_as.abs().sum(dim=-1)).clamp_min(1e-30)).mean(dim=-1)


__all__ = [
    "DeltaPattern",
    "_chunks",
    "_conv",
    "_conv_eager",
    "_conv_t",
    "_decay_mask",
    "_decays",
    "_decays_vec",
    "_delta_core_jvp",
    "_delta_core_vjp",
    "_delta_decay",
    "_delta_jvp",
    "_delta_primal",
    "_delta_scores_norm",
    "_delta_vjp",
    "_l2",
    "_l2_jvp",
    "_unit_tril_inv",
    "_vec_apply",
    "_vec_apply_t",
    "_vec_choose_leaf",
    "_vec_gram",
    "delta_pattern",
    "delta_pattern_prefix",
    "delta_pattern_suffix_key",
]
