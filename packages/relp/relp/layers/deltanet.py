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
        if L.is_mps and mps_kernels.available():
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


def _decays_vec(gc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-chunk vector decay factors ``(qd, kd, cd)`` from ``gc`` ``[BHv, Tp, dk]``."""
    hv, tp, dk = gc.shape
    g = gc.view(hv, tp // CHUNK, CHUNK, dk)
    end = g[:, :, -1, :]  # [BHv, n, dk]
    prev = F.pad(end[:, :-1, :], (0, 0, 1, 0))  # [BHv, n, dk]
    qd = (g - prev[:, :, None, :]).exp()  # [BHv, n, C, dk]
    kd = (end[:, :, None, :] - g).exp()  # [BHv, n, C, dk]
    cd = (end - prev).exp()  # [BHv, n, dk]
    return qd, kd, cd


def _vec_span_is_safe(G: torch.Tensor) -> bool:
    """Whether ``G`` ``[..., C, dk]`` fits inside midpoint FP32/FP64 exp range without overflow."""
    if G.shape[-2] <= 2 or G.numel() == 0:
        return True
    if torch.compiler.is_compiling():
        return False
    limit = 1200.0 if G.dtype == torch.float64 else _VEC_SAFE_SPAN
    span = (G.amax(dim=-2) - G.amin(dim=-2)).amax()
    return bool(float(span.item()) <= limit)


def _vec_gram_rec(
    a: torch.Tensor, b: torch.Tensor, G: torch.Tensor, *, strict: bool
) -> torch.Tensor:
    C = int(G.shape[-2])
    if C == 0:
        lead = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2], G.shape[:-2])
        return a.new_zeros((*lead, 0, 0))
    if C == 1:
        if strict:
            lead = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2], G.shape[:-2])
            return a.new_zeros((*lead, 1, 1))
        return (a * b).sum(dim=-1, keepdim=True)
    if C == 2:
        m10 = (a[..., 1, :] * b[..., 0, :] * (G[..., 1, :] - G[..., 0, :]).exp()).sum(dim=-1)
        z = torch.zeros_like(m10)
        if strict:
            return torch.stack((torch.stack((z, z), dim=-1), torch.stack((m10, z), dim=-1)), dim=-2)
        m00 = (a[..., 0, :] * b[..., 0, :]).sum(dim=-1)
        m11 = (a[..., 1, :] * b[..., 1, :]).sum(dim=-1)
        return torch.stack((torch.stack((m00, z), dim=-1), torch.stack((m10, m11), dim=-1)), dim=-2)
    m = C // 2
    a_l, a_r = a[..., :m, :], a[..., m:, :]
    b_l, b_r = b[..., :m, :], b[..., m:, :]
    G_l, G_r = G[..., :m, :], G[..., m:, :]
    m_ll = _vec_gram_rec(a_l, b_l, G_l, strict=strict)
    m_rr = _vec_gram_rec(a_r, b_r, G_r, strict=strict)
    g_piv = G_l[..., -1:, :]
    e_l = (g_piv - G_l).exp()
    e_r = (G_r - g_piv).exp()
    m_rl = (a_r * e_r) @ (b_l * e_l).mT
    zeros_ur = m_rl.new_zeros((*m_rl.shape[:-2], m, C - m))
    return torch.cat((torch.cat((m_ll, zeros_ur), dim=-1), torch.cat((m_rl, m_rr), dim=-1)), dim=-2)


def _vec_gram(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    *,
    strict: bool = False,
    safe_span: bool | None = None,
) -> torch.Tensor:
    """Lower-triangular vector-decayed Gram ``M[..., t, s] = mask[t, s] * sum_d a[t, d] exp(G[t, d] - G[s, d]) b[s, d]``."""
    C = int(G.shape[-2])
    if C <= 2:
        return _vec_gram_rec(a, b, G, strict=strict)
    use_mid = _vec_span_is_safe(G) if safe_span is None else safe_span
    if use_mid:
        mid = 0.5 * (G.amax(dim=-2, keepdim=True) + G.amin(dim=-2, keepdim=True))
        e_pos = (G - mid).exp()
        e_neg = (mid - G).exp()
        out = (a * e_pos) @ (b * e_neg).mT
        return out.tril(-1 if strict else 0)
    return _vec_gram_rec(a, b, G, strict=strict)


def _vec_apply_rec(
    P: torch.Tensor, x: torch.Tensor, G: torch.Tensor, *, strict: bool
) -> torch.Tensor:
    C = int(G.shape[-2])
    dk = int(G.shape[-1])
    if C == 0:
        lead = torch.broadcast_shapes(P.shape[:-2], x.shape[:-2], G.shape[:-2])
        return P.new_zeros((*lead, 0, dk))
    if C == 1:
        if strict:
            lead = torch.broadcast_shapes(P.shape[:-2], x.shape[:-2], G.shape[:-2])
            return P.new_zeros((*lead, 1, dk))
        return P[..., 0:1, 0:1] * x
    if C == 2:
        row1_from0 = P[..., 1:2, 0:1] * (G[..., 1:2, :] - G[..., 0:1, :]).exp() * x[..., 0:1, :]
        if strict:
            return torch.cat((torch.zeros_like(row1_from0), row1_from0), dim=-2)
        row0 = P[..., 0:1, 0:1] * x[..., 0:1, :]
        row1 = row1_from0 + P[..., 1:2, 1:2] * x[..., 1:2, :]
        return torch.cat((row0, row1), dim=-2)
    m = C // 2
    out_l = _vec_apply_rec(P[..., :m, :m], x[..., :m, :], G[..., :m, :], strict=strict)
    out_r = _vec_apply_rec(P[..., m:, m:], x[..., m:, :], G[..., m:, :], strict=strict)
    g_piv = G[..., m - 1 : m, :]
    e_l = (g_piv - G[..., :m, :]).exp()
    e_r = (G[..., m:, :] - g_piv).exp()
    cross = e_r * (P[..., m:, :m] @ (e_l * x[..., :m, :]))
    return torch.cat((out_l, out_r + cross), dim=-2)


def _vec_apply(
    P: torch.Tensor,
    x: torch.Tensor,
    G: torch.Tensor,
    *,
    strict: bool = False,
    safe_span: bool | None = None,
) -> torch.Tensor:
    """Compute ``out[..., t, d] = sum_{s <= t (or < t)} P[..., t, s] exp(G[..., t, d] - G[..., s, d]) x[..., s, d]``."""
    C = int(G.shape[-2])
    if C <= 2:
        return _vec_apply_rec(P, x, G, strict=strict)
    use_mid = _vec_span_is_safe(G) if safe_span is None else safe_span
    if use_mid:
        mid = 0.5 * (G.amax(dim=-2, keepdim=True) + G.amin(dim=-2, keepdim=True))
        e_pos = (G - mid).exp()
        e_neg = (mid - G).exp()
        return e_pos * (P.tril(-1 if strict else 0) @ (e_neg * x))
    return _vec_apply_rec(P, x, G, strict=strict)


def _vec_apply_t_rec(
    P: torch.Tensor, y: torch.Tensor, G: torch.Tensor, *, strict: bool
) -> torch.Tensor:
    C = int(G.shape[-2])
    dk = int(G.shape[-1])
    if C == 0:
        lead = torch.broadcast_shapes(P.shape[:-2], y.shape[:-2], G.shape[:-2])
        return P.new_zeros((*lead, 0, dk))
    if C == 1:
        if strict:
            lead = torch.broadcast_shapes(P.shape[:-2], y.shape[:-2], G.shape[:-2])
            return P.new_zeros((*lead, 1, dk))
        return P[..., 0:1, 0:1] * y
    if C == 2:
        col0_from1 = P[..., 1:2, 0:1] * (G[..., 1:2, :] - G[..., 0:1, :]).exp() * y[..., 1:2, :]
        if strict:
            return torch.cat((col0_from1, torch.zeros_like(col0_from1)), dim=-2)
        col0 = P[..., 0:1, 0:1] * y[..., 0:1, :] + col0_from1
        col1 = P[..., 1:2, 1:2] * y[..., 1:2, :]
        return torch.cat((col0, col1), dim=-2)
    m = C // 2
    out_l = _vec_apply_t_rec(P[..., :m, :m], y[..., :m, :], G[..., :m, :], strict=strict)
    out_r = _vec_apply_t_rec(P[..., m:, m:], y[..., m:, :], G[..., m:, :], strict=strict)
    g_piv = G[..., m - 1 : m, :]
    e_l = (g_piv - G[..., :m, :]).exp()
    e_r = (G[..., m:, :] - g_piv).exp()
    cross = e_l * (P[..., m:, :m].mT @ (e_r * y[..., m:, :]))
    return torch.cat((out_l + cross, out_r), dim=-2)


def _vec_apply_t(
    P: torch.Tensor,
    y: torch.Tensor,
    G: torch.Tensor,
    *,
    strict: bool = False,
    safe_span: bool | None = None,
) -> torch.Tensor:
    """Compute ``out[..., s, d] = sum_{t >= s (or > s)} P[..., t, s] exp(G[..., t, d] - G[..., s, d]) y[..., t, d]``."""
    C = int(G.shape[-2])
    if C <= 2:
        return _vec_apply_t_rec(P, y, G, strict=strict)
    use_mid = _vec_span_is_safe(G) if safe_span is None else safe_span
    if use_mid:
        mid = 0.5 * (G.amax(dim=-2, keepdim=True) + G.amin(dim=-2, keepdim=True))
        e_pos = (G - mid).exp()
        e_neg = (mid - G).exp()
        return e_neg * (P.tril(-1 if strict else 0).mT @ (e_pos * y))
    return _vec_apply_t_rec(P, y, G, strict=strict)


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
    mixed = F.linear(xdt, spec.w_qkv).to(work)  # [B, T, C]
    c = _conv(mixed, wc)
    qkv = F.silu(c)
    q0, k0, v = qkv.split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0 = q0.view(B, T, hk, dk)
    k0 = k0.view(B, T, hk, dk)
    v = v.view(B, T, hv, dv)

    z = F.linear(xdt, spec.w_z).to(work).view(B, T, hv, dv)
    b_raw = F.linear(xdt, spec.w_b).to(work)
    a_raw = F.linear(xdt, spec.w_a).to(work)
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
    q_pad = F.pad(qh, (0, 0, 0, pad_t)).contiguous()
    k_pad = F.pad(kh, (0, 0, 0, pad_t)).contiguous()
    v_pad = F.pad(vh, (0, 0, 0, pad_t))
    bp = F.pad(beta_h, (0, pad_t)).contiguous()
    qc = q_pad.unflatten(1, (n, CHUNK))
    kc = k_pad.unflatten(1, (n, CHUNK))
    vc = v_pad.unflatten(1, (n, CHUNK))
    bc = bp.unflatten(1, (n, CHUNK))
    eye = torch.eye(CHUNK, device=x.device, dtype=work)

    vec_safe = True
    if vec:
        g_h = g.permute(0, 2, 1, 3).reshape(BHv, T, dk)
        gc = g_h.cumsum(dim=1)
        gp = torch.cat((gc, gc[:, -1:, :].expand(BHv, pad_t, dk)), dim=1).contiguous()
        gc_c = gp.unflatten(1, (n, CHUNK))
        vec_safe = _vec_span_is_safe(gc_c)
        qd, kd, cd = _decays_vec(gp)
        dec: torch.Tensor | None = None
        kkd = _vec_gram(kc, kc, gc_c, strict=True, safe_span=vec_safe).contiguous()
        qkd = _vec_gram(qc, kc, gc_c, strict=False, safe_span=vec_safe).contiguous()
        k_qd = kc * qd
        k_kd_t = (kc * kd).mT
        q_qd = qc * qd
    else:
        g_h = g.permute(0, 2, 1).reshape(BHv, T)
        gc = g_h.cumsum(dim=-1)
        gp = torch.cat((gc, gc[:, -1:].expand(BHv, pad_t)), dim=-1).contiguous()
        dec, qd, kd, cd = _decays(gp)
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
    qh_c = qh_all.flatten(1, 2).contiguous()
    kh_c = kh_all.flatten(1, 2).contiguous()
    o = (qh_all + qkd @ uc).flatten(1, 2)[:, :T]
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

    out = F.linear(y.to(dt), spec.w_out).to(work)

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
        kkd=kkd,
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
        decays=(None, qd, kd, cd) if vec else (None if x.is_cuda else (dec, qd, kd, cd)),
        vector_decay=vec,
        vec_midpoint_safe=vec_safe,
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
    mixed = F.linear(xdt, spec.w_qkv)
    c = _conv_eager(mixed, wc)
    q0, k0, v = F.silu(c).split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0, k0 = q0.view(B, T, hk, dk), k0.view(B, T, hk, dk)
    beta = (spec.beta_scale * torch.sigmoid(F.linear(xdt, spec.w_b).to(work))).transpose(1, 2)
    a_raw = F.linear(xdt, spec.w_a).to(work)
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
        gc = g_raw.transpose(1, 2).cumsum(dim=2)  # [B, Hv, T, dk]
        qh_rep = qh.repeat_interleave(rep, 1) if rep > 1 else qh
        kh_rep = kh.repeat_interleave(rep, 1) if rep > 1 else kh
        kk_dec = _vec_gram(kh_rep, kh_rep, gc, strict=True)
        W = _vec_gram(qh_rep, kh_rep, gc, strict=False)
        L = torch.eye(T, device=x.device, dtype=work) + beta[..., None] * kk_dec
    else:
        gc = g_raw.transpose(1, 2).cumsum(dim=-1)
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
    z = F.linear(xdt, spec.w_z).to(work).view(B, T, hv, dv)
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
    rep = hv // dq.shape[2]

    def to_chunks(x: torch.Tensor) -> torch.Tensor:
        xr = x.repeat_interleave(hv // x.shape[2], dim=2) if x.shape[2] != hv else x
        return F.pad(xr.transpose(1, 2), (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))

    dq_c = to_chunks(dq)
    dk_c = to_chunks(dk)
    dv_c = to_chunks(dv)
    db_c = to_chunks(db[..., None])
    q_c, k_c, u_c, vmc_c, qh_c, kh_c = (x.unflatten(1, (n, CHUNK)) for x in (m.q, m.k, m.u, m.vmc, m.qh, m.kh))
    beta = m.beta.view(hv, n, CHUNK, 1)
    H = dv.new_zeros(b, hv, dkd, dvd)
    out: list[torch.Tensor] = []
    _ = rep
    if m.vector_decay:
        dg_c = to_chunks(dg)  # [b, hv, n, C, dkd]
        if m.decays is None:
            qd, kd, cd = _decays_vec(m.gc)
        else:
            _, qd, kd, cd = m.decays
        gc_c = m.gc.unflatten(1, (n, CHUNK))
        safe = m.vec_midpoint_safe
        for c in range(n):
            qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
            qdc, kdc = qd[:, c], kd[:, c]
            dqc, dkc, dgc, hku = dq_c[:, :, c], dk_c[:, :, c], dg_c[:, :, c], m.hku[:, c]
            gc_cc = gc_c[:, c]
            dqc_eff = dqc + dgc * qc
            dkc_p = dkc + dgc * kc
            dkc_m = dkc - dgc * kc
            a0 = _vec_gram(dqc_eff, kc, gc_cc, strict=False, safe_span=safe) + _vec_gram(
                qc, dkc_m, gc_cc, strict=False, safe_span=safe
            )
            a1 = _vec_gram(dkc_p, kc, gc_cc, strict=True, safe_span=safe) + _vec_gram(
                kc, dkc_m, gc_cc, strict=True, safe_span=safe
            )
            dcu = (
                torch.einsum("bhce,hef->bhcf", a1, uc)
                + torch.einsum("bhcd,hdf->bhcf", dkc_p * qdc, hku)
                + torch.einsum("hcd,bhdf->bhcf", kc * qdc, H)
            )
            x_sub = torch.einsum(
                "hce,bhef->bhcf",
                m.tinv[:, c],
                db_c[:, :, c] * vmc_c[:, c] + beta[:, c] * (dv_c[:, :, c] - dcu),
            )
            out.append(
                torch.einsum("bhce,hef->bhcf", a0, uc)
                + torch.einsum("bhcd,hdf->bhcf", dqc_eff * qdc, hku)
                + torch.einsum("hcd,bhdf->bhcf", qc * qdc, H)
                + torch.einsum("hce,bhef->bhcf", m.qkd[:, c], x_sub)
            )
            H = (
                cd[:, c, :, None] * H
                + torch.einsum("bhcd,hcf->bhdf", dkc_m * kdc, uc)
                + torch.einsum("hcd,bhcf->bhdf", kc * kdc, x_sub)
            )
        return torch.stack(out, dim=2).flatten(2, 3)[:, :, S : S + N].transpose(1, 2)

    dg_c = to_chunks(dg[..., None])
    dec, qd, kd, cd = _decays(m.gc) if m.decays is None else m.decays
    assert dec is not None
    for c in range(n):
        qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
        d, qdc, kdc = dec[:, c], qd[:, c, :, None], kd[:, c, :, None]
        dqc, dkc, dgc, hku = dq_c[:, :, c], dk_c[:, :, c], dg_c[:, :, c], m.hku[:, c]
        e = dgc - dgc.mT
        a0 = (torch.einsum("bhcd,hed->bhce", dqc, kc) + torch.einsum("hcd,bhed->bhce", qc, dkc)) * d + e * m.qkd[:, c]
        dk_kt = torch.einsum("bhcd,hed->bhce", dkc, kc)
        a1 = (dk_kt + dk_kt.mT) * d.tril(-1) + e * m.kkd[:, c]
        dcu = (
            torch.einsum("bhce,hef->bhcf", a1, uc)
            + torch.einsum("bhcd,hdf->bhcf", dkc * qdc, hku)
            + dgc * kh_c[:, c]
            + torch.einsum("hcd,bhdf->bhcf", kc * qdc, H)
        )
        x_sub = torch.einsum(
            "hce,bhef->bhcf",
            m.tinv[:, c],
            db_c[:, :, c] * vmc_c[:, c] + beta[:, c] * (dv_c[:, :, c] - dcu),
        )
        out.append(
            torch.einsum("bhce,hef->bhcf", a0, uc)
            + torch.einsum("bhcd,hdf->bhcf", dqc * qdc, hku)
            + dgc * qh_c[:, c]
            + torch.einsum("hcd,bhdf->bhcf", qc * qdc, H)
            + torch.einsum("hce,bhef->bhcf", m.qkd[:, c], x_sub)
        )
        H = (
            cd[:, c, None, None] * H
            + torch.einsum("bhcd,hcf->bhdf", (dkc - dgc * kc) * kdc, uc)
            + torch.einsum("hcd,bhcf->bhdf", kc * kdc, x_sub)
        )
    return torch.stack(out, dim=2).flatten(2, 3)[:, :, S : S + N].transpose(1, 2)


def _delta_core_vjp(
    m: DeltaNet,
    go: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked reverse derivative of the delta rule on ``go`` ``[k, N_doc, BHv, dv]``."""
    b, N, hv, dvd = go.shape
    _, tp, dkd = m.q.shape
    n, S = tp // CHUNK, m.s0
    go_c = F.pad(go.transpose(1, 2), (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))
    valid = torch.zeros(tp, 1, device=go.device, dtype=go.dtype)
    valid[S : S + N] = 1.0
    valid = valid.view(n, CHUNK, 1)
    q_c, k_c, u_c, vmc_c = (x.unflatten(1, (n, CHUNK)) for x in (m.q, m.k, m.u, m.vmc))
    beta = m.beta.view(hv, n, CHUNK, 1)
    A = go.new_zeros(b, hv, dkd, dvd)
    grads: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * n
    if m.vector_decay:
        if m.decays is None:
            qd, kd, cd = _decays_vec(m.gc)
        else:
            _, qd, kd, cd = m.decays
        gc_c = m.gc.unflatten(1, (n, CHUNK))
        safe = m.vec_midpoint_safe
        for c in reversed(range(n)):
            qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
            qdc, kdc, goc = qd[:, c], kd[:, c], go_c[:, :, c]
            gc_cc = gc_c[:, c]
            rhs = torch.einsum("hts,bhtf->bhsf", m.qkd[:, c], goc) + torch.einsum("hsd,bhdf->bhsf", kc * kdc, A)
            gr = torch.einsum("hts,bhtf->bhsf", m.tinv[:, c], rhs) * valid[c]
            gbl = -beta[:, c] * gr
            p = torch.einsum("bhtf,hsf->bhts", goc, uc)
            pb = torch.einsum("bhtf,hsf->bhts", gbl, uc)
            gq = _vec_apply(p, kc, gc_cc, strict=False, safe_span=safe) + torch.einsum(
                "bhtf,hdf->bhtd", goc, m.hku[:, c]
            ) * qdc
            gkh = _vec_apply(pb, kc, gc_cc, strict=True, safe_span=safe) + torch.einsum(
                "bhtf,hdf->bhtd", gbl, m.hku[:, c]
            ) * qdc
            gkt = (
                _vec_apply_t(p, qc, gc_cc, strict=False, safe_span=safe)
                + _vec_apply_t(pb, kc, gc_cc, strict=True, safe_span=safe)
                + torch.einsum("hsf,bhdf->bhsd", uc, A) * kdc
            )
            grads[c] = (
                gq,
                gkh + gkt,
                gq * qc + (gkh - gkt) * kc,
                beta[:, c] * gr,
                (gr * vmc_c[:, c]).sum(dim=-1),
            )
            A = (
                cd[:, c, :, None] * A
                + torch.einsum("htd,bhtf->bhdf", qc * qdc, goc)
                + torch.einsum("htd,bhtf->bhdf", kc * qdc, gbl)
            )
    else:
        dec, qd, kd, cd = _decays(m.gc) if m.decays is None else m.decays
        assert dec is not None
        for c in reversed(range(n)):
            qc, kc, uc = q_c[:, c], k_c[:, c], u_c[:, c]
            d, qdc, kdc, goc = dec[:, c], qd[:, c, :, None], kd[:, c, :, None], go_c[:, :, c]
            rhs = torch.einsum("hts,bhtf->bhsf", m.qkd[:, c], goc) + torch.einsum("hsd,bhdf->bhsf", kc * kdc, A)
            gr = torch.einsum("hts,bhtf->bhsf", m.tinv[:, c], rhs) * valid[c]
            gbl = -beta[:, c] * gr
            p = torch.einsum("bhtf,hsf->bhts", goc, uc) * d
            pb = torch.einsum("bhtf,hsf->bhts", gbl, uc) * d.tril(-1)
            gq = torch.einsum("bhts,hsd->bhtd", p, kc) + torch.einsum("bhtf,hdf->bhtd", goc * qdc, m.hku[:, c])
            gkh = torch.einsum("bhts,hsd->bhtd", pb, kc) + torch.einsum("bhtf,hdf->bhtd", gbl * qdc, m.hku[:, c])
            gkt = (
                torch.einsum("bhts,htd->bhsd", p, qc)
                + torch.einsum("bhts,htd->bhsd", pb, kc)
                + torch.einsum("hsf,bhdf->bhsd", uc * kdc, A)
            )
            grads[c] = (
                gq,
                gkh + gkt,
                (gq * qc).sum(dim=-1) + ((gkh - gkt) * kc).sum(dim=-1),
                beta[:, c] * gr,
                (gr * vmc_c[:, c]).sum(dim=-1),
            )
            A = (
                cd[:, c, None, None] * A
                + torch.einsum("htd,bhtf->bhdf", qc * qdc, goc)
                + torch.einsum("htd,bhtf->bhdf", kc * qdc, gbl)
            )

    def unpack(idx: int) -> torch.Tensor:
        items = [g[idx] for g in grads if g is not None]
        return torch.stack(items, dim=2).flatten(2, 3)[:, :, S : S + N].transpose(1, 2)

    return unpack(0), unpack(1), unpack(3), unpack(4), unpack(2)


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

    if fp8_w is not None:
        assert seed is not None
        x8, sx = cuda_kernels.sr_fp8_quant(xn, seed)
        mixed = _lin8(x8, sx, fp8_w["w_qkv"], dt)
        z = _lin8(x8, sx, fp8_w["w_z"], dt)
    else:
        if m.w_qkv is not None:
            mixed = F.linear(xn, m.w_qkv)
        else:
            assert m.w_qkv_parts is not None
            wq, wk, wv = m.w_qkv_parts
            mixed = torch.cat((F.linear(xn, wq), F.linear(xn, wk), F.linear(xn, wv)), dim=-1)
        z = F.linear(xn, m.w_z)

    use_cuda_core = (
        (not m.vector_decay)
        and cuda_kernels.available()
        and xn.is_cuda
        and work == torch.float32
        and cuda_kernels.supports(dk, dv)
    )
    if use_cuda_core:
        dq_in, dk_in, dv_in = cuda_kernels.delta_conv_in(m, mixed)
        if m.B is not None:
            dq_in = torch.einsum("bndhk,hke->bndhe", dq_in.unflatten(2, (B_doc, hk)), m.B).flatten(2, 3).contiguous()
    else:
        dc = _conv(mixed.to(work).view(k_dir * B_doc, N_doc, -1), m.wc).reshape(k_dir, N_tot, -1) * m.sc
        dq0, dk0, dvv = dc.split([hk * dk, hk * dk, hv * dv], dim=-1)
        dq = _l2_jvp(dq0.view(k_dir, N_tot, hk, dk), m.q0, m.rq0) * (dk**-0.5)
        dkk = _l2_jvp(dk0.view(k_dir, N_tot, hk, dk), m.k0, m.rk0)
        if m.B is not None:
            dq = torch.einsum("bnhk,hke->bnhe", dq, m.B).contiguous()
        if B_doc > 1:
            dq_in = dq.view(k_dir, B_doc, N_doc, hk, dk).transpose(1, 2).reshape(k_dir, N_doc, B_doc * hk, dk).contiguous()
            dk_in = dkk.view(k_dir, B_doc, N_doc, hk, dk).transpose(1, 2).reshape(k_dir, N_doc, B_doc * hk, dk).contiguous()
            dv_in = dvv.view(k_dir, B_doc, N_doc, hv, dv).transpose(1, 2).reshape(k_dir, N_doc, BHv, dv).contiguous()
        else:
            dq_in, dk_in, dv_in = dq, dkk, dvv.view(k_dir, N_doc, hv, dv)

    lb = F.linear(xn, m.w_b).to(work)
    la = F.linear(xn, m.w_a).to(work)
    zf = z.to(work).view(k_dir, N_tot, hv, dv)
    if c is not None:
        assert m.bu is not None and m.au is not None
        lb = lb - c * m.bu
        la = la - c * m.au
        if m.zu is not None:
            zf = zf - c[..., None] * m.zu

    db = m.db * lb
    if m.vector_decay:
        dg_b = (m.dga * la).view(k_dir, B_doc, N_doc, hv, dk).cumsum(dim=2)
        if B_doc > 1:
            db_in = db.view(k_dir, B_doc, N_doc, hv).transpose(1, 2).reshape(k_dir, N_doc, BHv).contiguous()
            dg_in = dg_b.transpose(1, 2).reshape(k_dir, N_doc, BHv, dk).contiguous()
        else:
            db_in = db
            dg_in = dg_b.squeeze(1)
    else:
        dg = (m.dga * la).view(k_dir, B_doc, N_doc, hv).cumsum(dim=2).reshape(k_dir, N_tot, hv)
        if B_doc > 1:
            db_in = db.view(k_dir, B_doc, N_doc, hv).transpose(1, 2).reshape(k_dir, N_doc, BHv).contiguous()
            dg_in = dg.view(k_dir, B_doc, N_doc, hv).transpose(1, 2).reshape(k_dir, N_doc, BHv).contiguous()
        else:
            db_in, dg_in = db, dg

    do_core = (cuda_kernels.delta_jvp if use_cuda_core else _delta_core_jvp)(m, dq_in, dk_in, dv_in, db_in, dg_in)
    if B_doc > 1:
        do = do_core.view(k_dir, N_doc, B_doc, hv, dv).transpose(1, 2).reshape(k_dir, N_tot, hv, dv)
    else:
        do = do_core

    do = do - (m.oh * do).mean(dim=-1, keepdim=True) * m.oh
    dy = do * m.zo + zf * m.zg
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

    gy = _lin(G.to(dt), m.w_out.T, w8("w_out_t"), seed).to(work).view(k_dir, N_tot, hv, dv)
    gz = gy * m.zg
    gx = _lin(gz.reshape(k_dir, N_tot, -1).to(dt), m.w_z.T, w8("w_z_t"), seed).to(work)
    go = gy * m.zo
    go = go - (m.oh * go).mean(dim=-1, keepdim=True) * m.oh

    go_in = (
        go.view(k_dir, B_doc, N_doc, hv, dv).transpose(1, 2).reshape(k_dir, N_doc, BHv, dv).contiguous()
        if B_doc > 1
        else go
    )
    use_cuda_core = (
        (not m.vector_decay)
        and cuda_kernels.available()
        and G.is_cuda
        and work == torch.float32
        and cuda_kernels.supports(dk, dv)
    )
    gdq_c, gdk_c, gdv_c, gbeta_c, gdgc_c = (cuda_kernels.delta_vjp if use_cuda_core else _delta_core_vjp)(m, go_in)

    if m.vector_decay:
        if B_doc > 1:
            gbeta = gbeta_c.view(k_dir, N_doc, B_doc, hv).transpose(1, 2).reshape(k_dir, N_tot, hv)
            gdgc_b = gdgc_c.view(k_dir, N_doc, B_doc, hv, dk).transpose(1, 2)
        else:
            gbeta = gbeta_c
            gdgc_b = gdgc_c.unsqueeze(1)
        gdg = gdgc_b.flip(2).cumsum(dim=2).flip(2).reshape(k_dir, N_tot, hv * dk)
    else:
        if B_doc > 1:
            gbeta = gbeta_c.view(k_dir, N_doc, B_doc, hv).transpose(1, 2).reshape(k_dir, N_tot, hv)
            gdgc = gdgc_c.view(k_dir, N_doc, B_doc, hv).transpose(1, 2).reshape(k_dir, N_tot, hv)
        else:
            gbeta, gdgc = gbeta_c, gdgc_c
        gdg = gdgc.view(k_dir, B_doc, N_doc, hv).flip(2).cumsum(dim=2).flip(2).reshape(k_dir, N_tot, hv)
    gb, ga = gbeta * m.db, gdg * m.dga
    gx = gx + (gb.to(dt) @ m.w_b + ga.to(dt) @ m.w_a).to(work)

    e: torch.Tensor | None = None
    if m.rx is not None:
        assert m.bu is not None and m.au is not None
        e_acc = -((gb * m.bu).sum(dim=-1) + (ga * m.au).sum(dim=-1)).unsqueeze(-1)
        if m.zu is not None:
            e_acc = e_acc - (gz * m.zu).sum(dim=(-2, -1)).unsqueeze(-1)
        e = e_acc

    def _qkv_back(conv_dt: torch.Tensor) -> torch.Tensor:
        if fp8_w is not None:
            assert seed is not None
            return cuda_kernels.linear_fp8_sr(conv_dt, fp8_w["w_qkv_t"][0], fp8_w["w_qkv_t"][1], seed).to(work)
        if m.w_qkv is not None:
            return F.linear(conv_dt, m.w_qkv.T).to(work)
        assert m.w_qkv_parts is not None
        wq, wk, wv = m.w_qkv_parts
        cq_t, ck_t, cv_t = conv_dt.split([int(wq.shape[0]), int(wk.shape[0]), int(wv.shape[0])], dim=-1)
        return (F.linear(cq_t, wq.T) + F.linear(ck_t, wk.T) + F.linear(cv_t, wv.T)).to(work)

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
        rep = hv // hk
        if rep == 1:
            gq_hk, gk_hk = gdq, gdk
        else:
            def _sum_rep(t: torch.Tensor) -> torch.Tensor:
                if not t.is_contiguous():
                    return t.transpose(1, 2).unflatten(1, (hk, rep)).sum(dim=2).transpose(1, 2)
                return t.unflatten(2, (hk, rep)).sum(dim=3)

            gq_hk, gk_hk = _sum_rep(gdq), _sum_rep(gdk)
        if m.B is not None:
            gq_hk = torch.einsum("bnhe,hke->bnhk", gq_hk, m.B)
        gq0 = _l2_jvp(gq_hk * (dk**-0.5), m.q0, m.rq0).reshape(k_dir, N_tot, -1)
        gk0 = _l2_jvp(gk_hk, m.k0, m.rk0).reshape(k_dir, N_tot, -1)
        gc_all = torch.cat((gq0, gk0, gdv.reshape(k_dir, N_tot, -1)), dim=-1) * m.sc
        conv_back = _conv_t(gc_all.view(k_dir * B_doc, N_doc, -1), m.wc).reshape(k_dir, N_tot, -1)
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
        gc_p = g_p_raw.transpose(1, 2).cumsum(dim=2)  # [D, Hv, P, dk]
        kh_p_rep = kh_p.repeat_interleave(rep, dim=1) if rep > 1 else kh_p
        L_pp = torch.eye(P, device=x_pre.device, dtype=work) + beta_p[..., None] * _vec_gram(
            kh_p_rep, kh_p_rep, gc_p, strict=True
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
        gc_p = g_p_raw.transpose(1, 2).cumsum(dim=-1)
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
        g_s_cum = g_s_raw.transpose(1, 2).cumsum(dim=2)  # [DB, Hv, S, dk]
        L_ss = torch.eye(S, device=x_suf.device, dtype=work) + beta_s[..., None] * _vec_gram(
            kh_rep, kh_rep, g_s_cum, strict=True
        )
        W_ss = _vec_gram(qh_rep_full, kh_rep, g_s_cum, strict=False)
        W_as = W_ss[:, :, 1:]
        g_s_exp = g_s_cum.exp()  # [DB, Hv, S, dk]
    else:
        g_s_cum = g_s_raw.transpose(1, 2).cumsum(dim=-1)  # [DB, Hv, S]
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
    "_vec_gram",
    "_vec_span_is_safe",
    "delta_pattern",
    "delta_pattern_prefix",
    "delta_pattern_suffix_key",
]
