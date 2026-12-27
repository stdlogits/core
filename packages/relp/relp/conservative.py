"""Euler-conserving prompt-level RelP attribution and circuit tracing.

Explicitly separated from Jacobian/transport RelP (:mod:`relp.ops` / :mod:`relp.layers`):
- Every normalization (including Q/K/V norms, DeltaNet L2 norms, and DeltaNet ``out_norm``)
  holds its ``rsqrt`` constant (LN rule),
- DeltaNet's ``norm(o) * silu(z)`` enforces ``beta_o = 0.5, beta_z = 0.5`` (since ``norm(o)`` is
  degree 1 under the LN rule and ``silu(z)`` is degree 1 under the identity rule),
- Sigmoid output gates and BAR router softmax weights hold their routing weights constant,
- Mixer routing is either held fixed (``mode="freeze_routing"``) or integrated along the
  homogeneous path from zero (``mode="slots"``: Gauss-Legendre ``_looks`` quadrature on softmax
  attention — supporting ``logit_softcap`` and ``pos_bias`` — and 1/3-factor ``_slots``
  decomposition on DeltaNet).

On bias-free models this makes the prompt-level surrogate exactly linear (degree 1) in the
embeddings and in every intermediate residual cut (including full active bank cuts on BAR
models), so Euler's theorem gives exact conservation (``sum(emb_relevance) == target`` and
``sum(layer_resid_relevance[l]) == target``) with zero module-global monkey-patching.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.adapters import from_module
from relp.layers.deltanet import _unit_tril_inv
from relp.ops import (
    _apply_rope,
    _causal_depthwise_conv_diff,
    _linear_work,
    _resolve_rope,
    relp_act,
    relp_half,
    relp_norm,
    relp_silu,
)
from relp.spec import (
    AttentionSpec,
    BlockSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    MoESpec,
    NormSpec,
    RouterSpec,
    StackSpec,
)

TraceMode = Literal["freeze_routing", "slots"]


@functools.cache
def _gauss_legendre_01(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact Gauss-Legendre quadrature nodes and weights on ``[0, 1]`` via Golub-Welsch (pure PyTorch)."""
    if n <= 0:
        raise ValueError(f"look_nodes must be positive, got {n}")
    if n == 1:
        return (0.5,), (1.0,)
    k = torch.arange(1, n, dtype=torch.float64)
    beta = k / torch.sqrt(4.0 * k * k - 1.0)
    J = torch.diag(beta, 1) + torch.diag(beta, -1)
    evals, evecs = torch.linalg.eigh(J)
    nodes = ((evals + 1.0) * 0.5).tolist()
    weights = (evecs[0] ** 2).tolist()
    return tuple(float(x) for x in nodes), tuple(float(w) for w in weights)


@dataclass
class TraceResult:
    """Euler-conserving prompt-level RelP trace outputs."""

    target: float
    emb_relevance: torch.Tensor
    layer_resid_relevance: torch.Tensor
    mlp_relevance: list[torch.Tensor | None]
    attn_ov_relevance: list[torch.Tensor | None]
    conservation_error: float
    emb_conservation_error: float = 0.0
    resid_conservation_error: float = 0.0
    query_relevance: dict[int, torch.Tensor] = field(default_factory=dict)
    key_relevance: dict[int, torch.Tensor] = field(default_factory=dict)
    mlp_act: list[torch.Tensor | None] = field(default_factory=list)
    mlp_grad: list[torch.Tensor | None] = field(default_factory=list)
    ov_act: list[torch.Tensor | None] = field(default_factory=list)
    ov_grad: list[torch.Tensor | None] = field(default_factory=list)
    captures: dict[str, Any] = field(default_factory=dict)


def _conservative_bar_router(
    router: RouterSpec,
    srcs: Sequence[torch.Tensor],
) -> torch.Tensor:
    """BAR router with detached softmax weights for exact degree-1 Euler conservation."""
    if len(srcs) == 1:
        return srcs[0]
    work = promote_work_dtype(srcs[0].dtype)
    vals = torch.stack(tuple(s.to(work) for s in srcs), dim=0)  # [S_n, ..., d]
    v0 = vals.detach()
    q = router.query.to(work)
    b = router.bias.to(work)
    dots = (v0 * q).sum(dim=-1)
    inv_r = torch.rsqrt(v0.square().mean(dim=-1) + router.eps)
    b_shape = (len(srcs),) + (1,) * (dots.ndim - 1)
    w = (dots * inv_r + b.view(b_shape)).softmax(dim=0).detach()
    return (w.unsqueeze(-1) * vals).sum(dim=0).to(srcs[0].dtype)


def _apply_qk_norm_ln(t: torch.Tensor, spec: NormSpec | None) -> torch.Tensor:
    """Apply Q/K/V norm under the LN rule (holding ``rsqrt`` constant for degree-1 homogeneity)."""
    if spec is None:
        return t
    B, T, H, hd = t.shape
    w = spec.weight
    if w is not None and w.ndim == 1 and H > 1 and int(w.numel()) == H * hd:
        return relp_norm(t.reshape(B, T, H * hd), spec, rules="relp").view(B, T, H, hd)
    return relp_norm(t, spec, rules="relp")


def _looks_softmax(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s_raw: torch.Tensor,
    o_actual: torch.Tensor,
    scaling: float,
    look_nodes: int,
    *,
    logit_softcap: float | None = None,
    pos_bias: torch.Tensor | None = None,
    mask_add: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gauss-Legendre path integral along ``(alpha*q, alpha*k, alpha*v)`` for softmax attention.

    Linear (degree 1) in ``(q, k, v)`` with exact handling of ``logit_softcap`` and unscaled
    ``pos_bias`` so ``o_actual`` is matched to quadrature precision.
    """
    q0, k0, v0, sr0 = q.detach(), k.detach(), v.detach(), s_raw.detach()
    s_lin = scaling * (torch.matmul(q, k0.transpose(-1, -2)) + torch.matmul(q0, k.transpose(-1, -2)))
    nodes, weights = _gauss_legendre_01(look_nodes)
    a_bar = torch.zeros_like(sr0)
    pat = torch.zeros_like(o_actual)
    for alpha, wn in zip(nodes, weights):
        a2 = alpha * alpha
        s_a = a2 * sr0
        if logit_softcap is not None:
            t = torch.tanh(s_a / logit_softcap)
            s_eff = logit_softcap * t
            ds_factor: torch.Tensor | float = 1.0 - t * t
        else:
            s_eff = s_a
            ds_factor = 1.0
        if pos_bias is not None:
            s_eff = s_eff + pos_bias
        if mask_add is not None:
            s_eff = s_eff + mask_add
        A = torch.softmax(s_eff, dim=-1)
        AS = A * (ds_factor * s_lin)
        pat = pat + (wn * a2) * (torch.matmul(AS, v0) - AS.sum(dim=-1, keepdim=True) * torch.matmul(A, v0))
        a_bar = a_bar + wn * A
    lin = torch.matmul(a_bar, v) + pat
    return o_actual.detach() + (lin - lin.detach())


def _conservative_attention(
    x: torch.Tensor,
    spec: AttentionSpec,
    *,
    mode: TraceMode,
    look_nodes: int,
    mask: torch.Tensor | None,
    capture_internals: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
    """Conservative softmax attention returning ``(out, ov_pre, q_live, k_live, info)``."""
    B, T, _ = x.shape
    work = promote_work_dtype(x.dtype)
    Hq, Hk, hd = spec.n_heads, spec.n_kv_heads, spec.head_dim
    g = spec.group_size
    gate: torch.Tensor | None = None

    if spec.wqkv is not None:
        qkv = _linear_work(x, spec.wqkv, spec.bqkv, work)
        if spec.wqkv_layout == "chunked":
            q_all, k_all, v_all = qkv.chunk(3, dim=-1)
            q, k, v = q_all.view(B, T, Hq, hd), k_all.view(B, T, Hk, hd), v_all.view(B, T, Hk, hd)
        else:
            q, k, v = qkv.view(B, T, Hq, 3, hd).unbind(dim=3)
    else:
        assert spec.wq is not None and spec.wk is not None
        if spec.gate_in_q:
            qg = _linear_work(x, spec.wq, spec.bq, work).view(B, T, Hq, 2 * hd)
            q = qg[..., :hd]
            gate = qg[..., hd:].reshape(B, T, Hq * hd)
        else:
            q = _linear_work(x, spec.wq, spec.bq, work).view(B, T, Hq, hd)
            if spec.w_gate is not None:
                gate = _linear_work(x, spec.w_gate, spec.b_gate, work)
        k = _linear_work(x, spec.wk, spec.bk, work).view(B, T, Hk, hd)
        v = k if spec.wv is None else _linear_work(x, spec.wv, spec.bv, work).view(B, T, Hk, hd)

    if spec.key_shift_dims > 0:
        ks = spec.key_shift_dims
        k = torch.cat((F.pad(k[:, :-1, :, :ks], (0, 0, 0, 0, 1, 0)), k[:, :, :, ks:]), dim=-1)

    if spec.qk_silu:
        q = relp_silu(q, rules="relp")
        k = relp_silu(k, rules="relp")

    q = _apply_qk_norm_ln(q, spec.q_norm)
    k = _apply_qk_norm_ln(k, spec.k_norm)
    v = _apply_qk_norm_ln(v, spec.v_norm)

    if spec.B is not None:
        q = torch.einsum("bthk,hke->bthe", q, spec.B.to(work))

    cos, sin = _resolve_rope(spec, x, T, None, None, work)
    q_rope = _apply_rope(q, cos, sin)  # [B, T, Hq, hd]
    k_rope = _apply_rope(k, cos, sin)  # [B, T, Hk, hd]

    q_live: torch.Tensor | None = q_rope if mode == "slots" else None
    k_live: torch.Tensor | None = k_rope if mode == "slots" else None

    qh = q_rope.transpose(1, 2)  # [B, Hq, T, hd]
    kh = k_rope.transpose(1, 2)  # [B, Hk, T, hd]
    vh = v.transpose(1, 2)

    if g > 1:
        k_exp = kh.repeat_interleave(g, dim=1)
        v_exp = vh.repeat_interleave(g, dim=1)
    else:
        k_exp, v_exp = kh, vh

    s_raw = torch.matmul(qh, k_exp.transpose(-1, -2)) * spec.scaling
    scores = s_raw
    if spec.logit_softcap is not None:
        cap = spec.logit_softcap
        scores = cap * torch.tanh(scores / cap)

    pb_add: torch.Tensor | None = None
    if spec.pos_bias is not None:
        pb = spec.pos_bias.to(work).detach()
        if pb.ndim == 3:
            pb = pb.unsqueeze(0)
        pb_add = pb[:, :, :T, :T]
        scores = scores + pb_add

    mask_add: torch.Tensor | None = None
    if mask is not None:
        if mask.dtype == torch.bool:
            mask_add = torch.zeros((1, 1, T, T), device=x.device, dtype=work).masked_fill(~mask, float("-inf"))
        else:
            mask_add = mask.to(work).detach()
        scores = scores + mask_add
    elif spec.causal or spec.sliding_window is not None:
        t_idx = torch.arange(T, device=x.device)[:, None]
        s_idx = torch.arange(T, device=x.device)[None, :]
        blocked = torch.zeros((T, T), device=x.device, dtype=torch.bool)
        if spec.causal:
            blocked = blocked | (s_idx > t_idx)
        if spec.sliding_window is not None:
            blocked = blocked | (s_idx <= t_idx - spec.sliding_window)
        mask_add = torch.zeros((1, 1, T, T), device=x.device, dtype=work).masked_fill(blocked, float("-inf"))
        scores = scores + mask_add

    probs = torch.softmax(scores, dim=-1)
    o_actual = torch.matmul(probs.detach(), v_exp)
    if mode == "slots":
        o = _looks_softmax(
            qh,
            k_exp,
            v_exp,
            s_raw,
            o_actual,
            spec.scaling,
            look_nodes,
            logit_softcap=spec.logit_softcap,
            pos_bias=pb_add,
            mask_add=mask_add,
        )
    else:
        o = o_actual

    o_flat = o.transpose(1, 2).reshape(B, T, Hq * hd)
    sg: torch.Tensor | None = None
    if gate is not None:
        sg = torch.sigmoid(gate).detach()
        ov = o_flat * sg
    else:
        ov = o_flat
    out = _linear_work(ov, spec.wo, spec.bo, work)

    info: dict[str, torch.Tensor] = {}
    if capture_internals:
        info["A"] = probs.detach()
        info["o"] = o_flat.detach()
        if sg is not None:
            info["sg"] = sg
    return out, ov, q_live, k_live, info


def _conservative_deltanet(
    x: torch.Tensor,
    spec: DeltaNetSpec,
    *,
    mode: TraceMode,
    capture_internals: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
    """Conservative Gated DeltaNet returning ``(out, ov_pre, qh_live, kh_live, info)``.

    Enforces LN-rule on ``out_norm`` and ``beta_o = 0.5, beta_z = 0.5`` on ``norm(o) * silu(z)``
    (or detached ``sigmoid(z)`` for sigmoid gates) for exact Euler conservation.
    """
    B, T, _ = x.shape
    work = promote_work_dtype(x.dtype)
    hk, hv, dk, dv = spec.num_k_heads, spec.num_v_heads, spec.head_k_dim, spec.head_v_dim
    rep = hv // hk

    mixed = F.linear(x.to(work), spec.w_qkv.to(work))
    conv_out = _causal_depthwise_conv_diff(mixed, spec.conv_w.to(work))
    cq, ck, cv = conv_out.split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)

    v = relp_silu(cv, rules="relp").view(B, T, hv, dv)
    z = F.linear(x.to(work), spec.w_z.to(work)).view(B, T, hv, dv)
    beta = (spec.beta_scale * torch.sigmoid(F.linear(x.to(work), spec.w_b.to(work)))).detach()
    g = (-spec.A_log.to(work).exp() * F.softplus(F.linear(x.to(work), spec.w_a.to(work)) + spec.dt_bias.to(work))).detach()

    # Exact unit-L2 keys & scaled queries (with LN-rule scale held constant in slots mode).
    q_act0 = F.silu(cq.detach()).view(B, T, hk, dk)
    k_act0 = F.silu(ck.detach()).view(B, T, hk, dk)
    rq0 = torch.rsqrt(q_act0.pow(2).sum(dim=-1, keepdim=True) + spec.eps).detach()
    rk0 = torch.rsqrt(k_act0.pow(2).sum(dim=-1, keepdim=True) + spec.eps).detach()

    qh_live: torch.Tensor | None = None
    kh_live: torch.Tensor | None = None
    if mode == "slots":
        qh_raw = relp_silu(cq, rules="relp").view(B, T, hk, dk) * rq0 * (dk**-0.5)
        kh_raw = relp_silu(ck, rules="relp").view(B, T, hk, dk) * rk0
        qh_live, kh_live = qh_raw, kh_raw
        q_use = torch.einsum("bthk,hke->bthe", qh_raw, spec.B.to(work)) if spec.B is not None else qh_raw
        k_use = kh_raw
    else:
        q_unit0 = q_act0 * rq0
        if spec.B is not None:
            q_unit0 = torch.einsum("bthk,hke->bthe", q_unit0, spec.B.to(work))
        q_use = (q_unit0 * (dk**-0.5)).detach()
        k_use = (k_act0 * rk0).detach()

    Q = q_use.transpose(1, 2).repeat_interleave(rep, dim=1)  # [B, Hv, T, dk]
    K = k_use.transpose(1, 2).repeat_interleave(rep, dim=1)
    V = v.transpose(1, 2)  # [B, Hv, T, dv]
    Q0, K0 = Q.detach(), K.detach()

    gc = g.transpose(1, 2).cumsum(dim=-1)  # [B, Hv, T]
    ar = torch.arange(T, device=x.device)
    gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(ar[None, :] > ar[:, None], float("-inf")).exp()
    bt = beta.transpose(1, 2)
    eye = torch.eye(T, device=x.device, dtype=work)
    Lm = eye + bt[..., None] * torch.matmul(K0, K0.transpose(-1, -2)) * gam * (ar[None, :] < ar[:, None])
    M = _unit_tril_inv(Lm) * bt[..., None, :]
    U = torch.matmul(M, V)  # [B, Hv, T, dv], strictly linear in v
    W0 = torch.matmul(Q0, K0.transpose(-1, -2)) * gam
    o_actual = torch.matmul(W0, U).transpose(1, 2)  # [B, T, Hv, dv]

    if mode == "slots":
        U0 = U.detach()
        o_lin = (
            torch.matmul(torch.matmul(Q, K0.transpose(-1, -2)) * gam, U0)
            + torch.matmul(torch.matmul(Q0, K.transpose(-1, -2)) * gam, U0)
            + torch.matmul(W0, U)
        ) / 3.0
        o_lin = o_lin.transpose(1, 2)
        o = o_actual.detach() + (o_lin - o_lin.detach())
    else:
        o = o_actual

    # LN-rule on out_norm (rsqrt held constant so `on` is degree 1 in `o`).
    o_eps = spec.eps if spec.out_norm is None else spec.out_norm.eps
    o_w = None if spec.out_norm is None else spec.out_norm.weight
    r0 = torch.rsqrt(o.detach().pow(2).mean(dim=-1, keepdim=True) + o_eps).detach()
    on = o * r0 if o_w is None else o_w.to(work) * o * r0

    sg: torch.Tensor | None = None
    if spec.gate_act == "sigmoid":
        sg = torch.sigmoid(z).detach()
        y = on * sg
    else:
        sz = relp_silu(z, rules="relp")
        y = relp_half(on, sz, beta_a=0.5, beta_b=0.5, rules="relp")

    ov = y.reshape(B, T, -1)
    out = F.linear(ov, spec.w_out.to(work))

    info: dict[str, torch.Tensor] = {}
    if capture_internals:
        C_mat = torch.matmul(W0, M).detach()
        info["A"] = C_mat
        info["C"] = C_mat
        info["o"] = o.detach().reshape(B, T, -1)
        info["phi"] = torch.sigmoid(cv.detach())
        info["r"] = r0.squeeze(-1)
        if sg is not None:
            info["sg"] = sg.reshape(B, T, -1)
    return out, ov, qh_live, kh_live, info


def _conservative_mlp(
    x: torch.Tensor,
    spec: DenseMLPSpec | MoESpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Conservative dense or sparse MoE MLP returning ``(out [B, T, d], hidden_act, moe_idx)``.

    For sparse MoE layers, ``hidden_act`` stores only the active routed slots
    ``[B, T, top_k * I (+ shared_dim)]`` rather than a dense ``[B, T, E * I]`` allocation.
    """
    work = promote_work_dtype(x.dtype)
    if isinstance(spec, DenseMLPSpec):
        g = _linear_work(x, spec.wg, spec.bg, work)
        a = relp_act(g, spec.act_name, rules="relp")
        if spec.wu is None:
            h = a
        else:
            u = _linear_work(x, spec.wu, spec.bu, work)
            h = relp_half(a, u, beta=0.5, rules="relp")
        return _linear_work(h, spec.wd, spec.bd, work), h, None

    B, T, D = x.shape
    BT = B * T
    xf = x.reshape(BT, D).to(work)
    logits = F.linear(xf.detach(), spec.router_w.to(work), None if spec.router_b is None else spec.router_b.to(work))
    probs = torch.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, k=spec.top_k, dim=-1)
    if spec.norm_topk_prob:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    top_w = top_w.detach()

    gu_all = spec.gate_up_proj.to(work)
    dn_all = spec.down_proj.to(work)
    k = spec.top_k
    I = spec.intermediate_dim

    active_experts: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    h_slots = xf.new_zeros((BT, k, I))
    for e in top_idx.unique().tolist():
        tok, slot = torch.where(top_idx == e)
        gate, up = F.linear(xf[tok], gu_all[e]).chunk(2, dim=-1)
        a = relp_act(gate, spec.act_name, rules="relp")
        h_e = relp_half(a, up, beta=0.5, rules="relp") * top_w[tok, slot, None]
        h_slots = h_slots.index_put((tok, slot), h_e, accumulate=False)
        active_experts.append((int(e), tok, slot))

    sh_h: torch.Tensor | None = None
    if spec.shared_expert is not None:
        sh_spec = spec.shared_expert
        g_sh = _linear_work(xf, sh_spec.wg, sh_spec.bg, work)
        a_sh = relp_act(g_sh, sh_spec.act_name, rules="relp")
        if sh_spec.wu is None:
            sh_h = a_sh
        else:
            u_sh = _linear_work(xf, sh_spec.wu, sh_spec.bu, work)
            sh_h = relp_half(a_sh, u_sh, beta=0.5, rules="relp")
        if spec.shared_expert_gate_w is not None:
            sg = torch.sigmoid(F.linear(xf.detach(), spec.shared_expert_gate_w.to(work))).detach()
            sh_h = sh_h * sg
        h_active_2d = torch.cat((h_slots.reshape(BT, k * I), sh_h), dim=-1)
    else:
        h_active_2d = h_slots.reshape(BT, k * I)

    # View as [B, T, -1] BEFORE down_proj so retaining grad on the returned tensor captures exact active relevances.
    h_active_3d = h_active_2d.view(B, T, -1)
    h_active_flat = h_active_3d.reshape(BT, -1)
    h_routed_view = h_active_flat[:, : k * I].view(BT, k, I)
    out = xf.new_zeros(xf.shape)
    for e, tok, slot in active_experts:
        out = out.index_add(0, tok, F.linear(h_routed_view[tok, slot], dn_all[e]))
    if spec.shared_expert is not None:
        out = out + _linear_work(h_active_flat[:, k * I :], spec.shared_expert.wd, spec.shared_expert.bd, work)

    return out.view(B, T, D), h_active_3d, top_idx.view(B, T, k).detach()


def _unbatch_opt(t: torch.Tensor | None, unbatched: bool) -> torch.Tensor | None:
    if t is None:
        return None
    return t[0] if unbatched else t


def _unbatch_captures(raw: dict[str, Any], unbatched: bool) -> dict[str, Any]:
    if not unbatched:
        return dict(raw)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            out[k] = {idx: (val[0] if isinstance(val, torch.Tensor) and val.ndim > 0 else val) for idx, val in v.items()}
        elif isinstance(v, torch.Tensor) and v.ndim > 0:
            out[k] = v[0]
        else:
            out[k] = v
    return out


class TraceSession:
    """Reusable conservative RelP forward pass for multi-target backward sweeps (candidate logits, node roots)."""

    def __init__(
        self,
        *,
        spec: StackSpec,
        work: torch.dtype,
        unbatched: bool,
        capture_internals: bool,
        emb: torch.Tensor,
        hf: torch.Tensor,
        h_pre_final: torch.Tensor,
        resid_cuts: list[list[torch.Tensor]],
        mlp_caps: list[torch.Tensor | None],
        ov_caps: list[torch.Tensor | None],
        qh_caps: dict[int, torch.Tensor],
        kh_caps: dict[int, torch.Tensor],
        captures: dict[str, Any],
    ) -> None:
        self.spec = spec
        self.work = work
        self.unbatched = unbatched
        self.capture_internals = capture_internals
        self.emb = emb
        self.hf = hf
        self.h_pre_final = h_pre_final
        self.resid_cuts = resid_cuts
        self.mlp_caps = mlp_caps
        self.ov_caps = ov_caps
        self.qh_caps = qh_caps
        self.kh_caps = kh_caps
        self._captures = captures

    def _zero_grads(self) -> None:
        self.emb.grad = None
        self.hf.grad = None
        self.h_pre_final.grad = None
        for cut in self.resid_cuts:
            for t in cut:
                t.grad = None
        for m in self.mlp_caps:
            if m is not None:
                m.grad = None
        for o in self.ov_caps:
            if o is not None:
                o.grad = None
        for q in self.qh_caps.values():
            q.grad = None
        for k in self.kh_caps.values():
            k.grad = None

    def backward(
        self,
        target: torch.Tensor,
        *,
        retain_graph: bool = True,
        cov_pos: int | torch.Tensor | None = None,
    ) -> TraceResult:
        """Backpropagate from any scalar ``target`` tensor in this session's graph."""
        self._zero_grads()
        target.backward(retain_graph=retain_graph)

        with torch.no_grad():
            target_val = float(target.detach().item())
            emb_grad = self.emb.grad
            if emb_grad is not None:
                emb_rel = (self.emb.detach() * emb_grad).sum(dim=-1)
            else:
                emb_rel = self.emb.new_zeros(self.emb.shape[:-1])

            resid_rows: list[torch.Tensor] = []
            active_cut_mask: list[bool] = []
            for cut in self.resid_cuts:
                acc: torch.Tensor | None = None
                for r in cut:
                    if r.grad is not None:
                        term = (r.detach() * r.grad).sum(dim=-1)
                        acc = term if acc is None else (acc + term)
                if acc is not None:
                    resid_rows.append(acc)
                    active_cut_mask.append(True)
                else:
                    resid_rows.append(torch.zeros_like(emb_rel))
                    active_cut_mask.append(False)

            resid_rel = torch.stack(resid_rows, dim=0)
            mlp_rel = [None if m is None or m.grad is None else (m.detach() * m.grad) for m in self.mlp_caps]
            ov_rel = [None if o is None or o.grad is None else (o.detach() * o.grad) for o in self.ov_caps]
            q_rel = {l: (q.detach() * q.grad) for l, q in self.qh_caps.items() if q.grad is not None}
            k_rel = {l: (k.detach() * k.grad) for l, k in self.kh_caps.items() if k.grad is not None}

            emb_err = abs(float(emb_rel.sum().item()) - target_val)
            active_indices = [idx for idx, ok in enumerate(active_cut_mask) if ok]
            if active_indices:
                active_resid = resid_rel[active_indices]
                resid_sums = active_resid.sum(dim=tuple(range(1, active_resid.ndim)))
                resid_err = float((resid_sums - target_val).abs().max().item())
            else:
                resid_err = 0.0
            cons_err = max(emb_err, resid_err)

            mlp_act: list[torch.Tensor | None] = []
            mlp_grad: list[torch.Tensor | None] = []
            ov_act: list[torch.Tensor | None] = []
            ov_grad: list[torch.Tensor | None] = []
            captures: dict[str, Any] = {}
            if self.capture_internals:
                mlp_act = [_unbatch_opt(None if m is None else m.detach(), self.unbatched) for m in self.mlp_caps]
                mlp_grad = [
                    _unbatch_opt(None if m is None or m.grad is None else m.grad.detach(), self.unbatched)
                    for m in self.mlp_caps
                ]
                ov_act = [_unbatch_opt(None if o is None else o.detach(), self.unbatched) for o in self.ov_caps]
                ov_grad = [
                    _unbatch_opt(None if o is None or o.grad is None else o.grad.detach(), self.unbatched)
                    for o in self.ov_caps
                ]
                captures = _unbatch_captures(self._captures, self.unbatched)
                if self.h_pre_final.grad is not None:
                    cov_full = self.h_pre_final.grad.detach()
                    if isinstance(cov_pos, int):
                        cov_t = cov_full[:, cov_pos, :]
                    elif isinstance(cov_pos, torch.Tensor):
                        if cov_pos.ndim == 0:
                            cov_t = cov_full[:, int(cov_pos.item()), :]
                        else:
                            rows_idx = torch.arange(cov_full.shape[0], device=cov_full.device)
                            cov_t = cov_full[rows_idx, cov_pos.to(device=cov_full.device, dtype=torch.long)]
                    else:
                        cov_t = cov_full
                    captures["cov_T"] = cov_t[0] if self.unbatched else cov_t

            if self.unbatched:
                emb_rel = emb_rel[0]
                resid_rel = resid_rel[:, 0]
                mlp_rel = [None if m is None else m[0] for m in mlp_rel]
                ov_rel = [None if o is None else o[0] for o in ov_rel]
                q_rel = {l: t[0] for l, t in q_rel.items()}
                k_rel = {l: t[0] for l, t in k_rel.items()}

        return TraceResult(
            target=target_val,
            emb_relevance=emb_rel,
            layer_resid_relevance=resid_rel,
            mlp_relevance=mlp_rel,
            attn_ov_relevance=ov_rel,
            conservation_error=cons_err,
            emb_conservation_error=emb_err,
            resid_conservation_error=resid_err,
            query_relevance=q_rel,
            key_relevance=k_rel,
            mlp_act=mlp_act,
            mlp_grad=mlp_grad,
            ov_act=ov_act,
            ov_grad=ov_grad,
            captures=captures,
        )

    def backward_target(
        self,
        *,
        target_vec: torch.Tensor | None = None,
        target_tokens: tuple[int, int] | None = None,
        target_token: int | None = None,
        target_pos: int | torch.Tensor = -1,
        retain_graph: bool = True,
    ) -> TraceResult:
        """Compute a linear readout target at ``target_pos`` and run :meth:`backward`."""
        if target_vec is None:
            if self.spec.unembed_weight is None:
                raise ValueError("Provide target_vec or a StackSpec with unembed_weight")
            if target_tokens is not None:
                plus_id, minus_id = target_tokens
                dvec = self.spec.unembed_weight[plus_id] - self.spec.unembed_weight[minus_id]
            elif target_token is not None:
                dvec = self.spec.unembed_weight[target_token]
            else:
                raise ValueError("One of target_vec, target_tokens, or target_token must be provided")
        else:
            dvec = target_vec

        dvec_w = dvec.detach().to(device=self.hf.device, dtype=self.work)
        if isinstance(target_pos, int):
            hf_sel = self.hf[:, target_pos, :]
        elif target_pos.ndim == 0:
            hf_sel = self.hf[:, int(target_pos.item()), :]
        else:
            rows_idx = torch.arange(self.hf.shape[0], device=self.hf.device)
            hf_sel = self.hf[rows_idx, target_pos.to(device=self.hf.device, dtype=torch.long)]
        T_tensor = (hf_sel * dvec_w).sum()
        return self.backward(T_tensor, retain_graph=retain_graph, cov_pos=target_pos)


def _det(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else t.detach()


def _detach_norm(n: NormSpec | None) -> NormSpec | None:
    if n is None:
        return None
    return replace(n, weight=_det(n.weight))


def _detach_router(r: RouterSpec | None) -> RouterSpec | None:
    if r is None:
        return None
    return replace(r, query=r.query.detach(), bias=r.bias.detach())


def _detach_dense_mlp(m: DenseMLPSpec) -> DenseMLPSpec:
    return replace(
        m,
        wg=m.wg.detach(),
        wu=_det(m.wu),
        wd=m.wd.detach(),
        bg=_det(m.bg),
        bu=_det(m.bu),
        bd=_det(m.bd),
    )


def _detach_spec(spec: StackSpec) -> StackSpec:
    """Return a zero-copy shallow copy of ``spec`` with all tensor views detached from model parameters."""
    new_blocks: list[BlockSpec] = []
    for blk in spec.blocks:
        mixer: AttentionSpec | DeltaNetSpec | None = blk.mixer
        if isinstance(mixer, AttentionSpec):
            rope_t = (
                None
                if mixer.rope_tables is None
                else (mixer.rope_tables[0].detach(), mixer.rope_tables[1].detach())
            )
            mixer = replace(
                mixer,
                wq=_det(mixer.wq),
                wk=_det(mixer.wk),
                wv=_det(mixer.wv),
                wo=mixer.wo.detach(),
                wqkv=_det(mixer.wqkv),
                w_gate=_det(mixer.w_gate),
                bq=_det(mixer.bq),
                bk=_det(mixer.bk),
                bv=_det(mixer.bv),
                bo=_det(mixer.bo),
                bqkv=_det(mixer.bqkv),
                b_gate=_det(mixer.b_gate),
                q_norm=_detach_norm(mixer.q_norm),
                k_norm=_detach_norm(mixer.k_norm),
                v_norm=_detach_norm(mixer.v_norm),
                B=_det(mixer.B),
                pos_bias=_det(mixer.pos_bias),
                rope_tables=rope_t,
            )
        elif isinstance(mixer, DeltaNetSpec):
            mixer = replace(
                mixer,
                w_qkv=mixer.w_qkv.detach(),
                w_z=mixer.w_z.detach(),
                w_a=mixer.w_a.detach(),
                w_b=mixer.w_b.detach(),
                w_out=mixer.w_out.detach(),
                conv_w=mixer.conv_w.detach(),
                A_log=mixer.A_log.detach(),
                dt_bias=mixer.dt_bias.detach(),
                out_norm=_detach_norm(mixer.out_norm),
                B=_det(mixer.B),
            )

        mlp: DenseMLPSpec | MoESpec | None = blk.mlp
        if isinstance(mlp, DenseMLPSpec):
            mlp = _detach_dense_mlp(mlp)
        elif isinstance(mlp, MoESpec):
            mlp = replace(
                mlp,
                router_w=mlp.router_w.detach(),
                gate_up_proj=mlp.gate_up_proj.detach(),
                down_proj=mlp.down_proj.detach(),
                shared_expert=None if mlp.shared_expert is None else _detach_dense_mlp(mlp.shared_expert),
                shared_expert_gate_w=_det(mlp.shared_expert_gate_w),
            )

        new_blocks.append(
            replace(
                blk,
                mixer=mixer,
                mlp=mlp,
                n1=_detach_norm(blk.n1),
                post1=_detach_norm(blk.post1),
                n2=_detach_norm(blk.n2),
                post2=_detach_norm(blk.post2),
                scalar=blk.scalar.detach() if isinstance(blk.scalar, torch.Tensor) else blk.scalar,
                attn_router=_detach_router(blk.attn_router),
                mlp_router=_detach_router(blk.mlp_router),
            )
        )

    return replace(
        spec,
        blocks=tuple(new_blocks),
        embed_weight=_det(spec.embed_weight),
        embed_pos_weight=_det(spec.embed_pos_weight),
        embed_norm=_detach_norm(spec.embed_norm),
        final_norm=_detach_norm(spec.final_norm),
        unembed_weight=_det(spec.unembed_weight),
        readout_router=_detach_router(spec.readout_router),
    )


def begin_trace(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    *,
    target_layer: int | None = None,
    mode: TraceMode = "freeze_routing",
    look_nodes: int = 48,
    apply_final_norm: bool = True,
    is_embeds: bool = False,
    capture_internals: bool = False,
) -> TraceSession:
    """Build a reusable :class:`TraceSession` with one conservative RelP forward pass."""
    if mode not in ("freeze_routing", "slots"):
        raise ValueError(f"mode must be 'freeze_routing' or 'slots', got {mode!r}")
    raw_spec = model_or_spec if isinstance(model_or_spec, StackSpec) else from_module(model_or_spec)
    spec = _detach_spec(raw_spec)

    n_layers = spec.n_layers
    if target_layer is not None:
        if target_layer < 0 or target_layer >= n_layers:
            raise ValueError(f"target_layer {target_layer} out of range [0, {n_layers})")
        n_run = target_layer + 1
    else:
        n_run = n_layers

    embeds_in = is_embeds or inputs.is_floating_point()
    with torch.enable_grad():
        if embeds_in:
            unbatched = inputs.ndim == 2
            emb0 = (inputs.unsqueeze(0) if unbatched else inputs).detach()
        else:
            if spec.embed_weight is None:
                raise ValueError("StackSpec.embed_weight is required when passing token IDs")
            unbatched = inputs.ndim == 1
            ids = inputs.unsqueeze(0) if unbatched else inputs
            emb0 = F.embedding(ids, spec.embed_weight).detach()
            if spec.embed_pos_weight is not None:
                emb0 = emb0 + spec.embed_pos_weight[: ids.shape[1]].unsqueeze(0).to(emb0.dtype).detach()
            if spec.embed_scale != 1.0:
                emb0 = emb0 * spec.embed_scale

        work = promote_work_dtype(emb0.dtype)
        emb = emb0.to(work).requires_grad_(True)
        h = relp_norm(emb, spec.embed_norm, rules="relp") if (not embeds_in and spec.embed_norm is not None) else emb

        is_bar = spec.readout_router is not None or any(
            b.attn_router is not None or b.mlp_router is not None for b in spec.blocks
        )
        bank: list[torch.Tensor] = [h] if is_bar else []
        partial: torch.Tensor | None = None

        resid_cuts: list[list[torch.Tensor]] = []
        mlp_caps: list[torch.Tensor | None] = []
        ov_caps: list[torch.Tensor | None] = []
        qh_caps: dict[int, torch.Tensor] = {}
        kh_caps: dict[int, torch.Tensor] = {}
        captures: dict[str, Any] = (
            {"A": {}, "C": {}, "sg": {}, "o": {}, "phi": {}, "r": {}, "moe_idx": {}}
            if capture_internals
            else {}
        )

        for blk in spec.blocks[:n_run]:
            if is_bar:
                # Clone active bank (+ partial) into an isolated Euler cut node for layer `blk.layer_idx`.
                new_bank: list[torch.Tensor] = []
                cut_nodes: list[torch.Tensor] = []
                for s in bank:
                    s_cut = s.clone()
                    s_cut.retain_grad()
                    new_bank.append(s_cut)
                    cut_nodes.append(s_cut)
                bank = new_bank
                if not blk.opens_cell and partial is not None:
                    p_cut = partial.clone()
                    p_cut.retain_grad()
                    partial = p_cut
                    cut_nodes.append(p_cut)
                resid_cuts.append(cut_nodes)
                attn_srcs = bank if (blk.opens_cell or partial is None) else [*bank, partial]
                h_a = (
                    _conservative_bar_router(blk.attn_router, attn_srcs)
                    if blk.attn_router is not None
                    else attn_srcs[-1]
                )
            else:
                h_a = h
                h_a.retain_grad()
                resid_cuts.append([h_a])

            if blk.mixer is not None:
                x1 = relp_norm(h_a, blk.n1, rules="relp")
                if isinstance(blk.mixer, DeltaNetSpec):
                    a, ov, qh, kh, info = _conservative_deltanet(
                        x1,
                        blk.mixer,
                        mode=mode,
                        capture_internals=capture_internals,
                    )
                else:
                    a, ov, qh, kh, info = _conservative_attention(
                        x1,
                        blk.mixer,
                        mode=mode,
                        look_nodes=look_nodes,
                        mask=None,
                        capture_internals=capture_internals,
                    )
                if qh is not None and kh is not None:
                    qh.retain_grad()
                    kh.retain_grad()
                    qh_caps[blk.layer_idx] = qh
                    kh_caps[blk.layer_idx] = kh
                if capture_internals:
                    for key in ("A", "C", "sg", "o", "phi", "r"):
                        if key in info:
                            captures[key][blk.layer_idx] = info[key]
                ov.retain_grad()
                ov_caps.append(ov)
                if blk.post1 is not None:
                    a = relp_norm(a, blk.post1, rules="relp")
                if blk.attn_gain != 1.0:
                    a = a * blk.attn_gain
            else:
                a = torch.zeros_like(h_a)
                ov_caps.append(None)

            if is_bar:
                partial = a if (blk.opens_cell or partial is None) else (partial + a)
                mlp_srcs = [*bank, partial]
                h_mid = (
                    _conservative_bar_router(blk.mlp_router, mlp_srcs)
                    if blk.mlp_router is not None
                    else mlp_srcs[-1]
                )
            else:
                h_mid = h if blk.parallel else (h + a)

            if blk.mlp is not None:
                x2 = relp_norm(h_mid, blk.n2, rules="relp")
                z, h_mlp, moe_idx = _conservative_mlp(x2, blk.mlp)
                h_mlp.retain_grad()
                mlp_caps.append(h_mlp)
                if capture_internals and moe_idx is not None:
                    captures["moe_idx"][blk.layer_idx] = moe_idx
                if blk.post2 is not None:
                    z = relp_norm(z, blk.post2, rules="relp")
                if blk.mlp_gain != 1.0:
                    z = z * blk.mlp_gain
            else:
                z = torch.zeros_like(h_mid)
                mlp_caps.append(None)

            if is_bar:
                assert partial is not None
                partial = partial + z
                if blk.closes_cell:
                    bank.append(partial)
                    partial = None
                h = bank[-1] if partial is None else partial
            else:
                h_out = h_mid + z
                if blk.parallel:
                    h_out = h_out + a
                if blk.scalar is not None:
                    sc = blk.scalar.to(work) if isinstance(blk.scalar, torch.Tensor) else float(blk.scalar)
                    h_out = h_out * sc
                h = h_out

        if is_bar and n_run == n_layers:
            final_srcs = bank if partial is None else [*bank, partial]
            h = (
                _conservative_bar_router(spec.readout_router, final_srcs)
                if spec.readout_router is not None
                else final_srcs[-1]
            )

        h.retain_grad()
        resid_cuts.append([h])

        do_final_norm = apply_final_norm and target_layer is None and spec.final_norm is not None
        hf = relp_norm(h, spec.final_norm, rules="relp") if do_final_norm else h
        if hf is not h:
            hf.retain_grad()

    return TraceSession(
        spec=spec,
        work=work,
        unbatched=unbatched,
        capture_internals=capture_internals,
        emb=emb,
        hf=hf,
        h_pre_final=h,
        resid_cuts=resid_cuts,
        mlp_caps=mlp_caps,
        ov_caps=ov_caps,
        qh_caps=qh_caps,
        kh_caps=kh_caps,
        captures=captures,
    )


def trace(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    *,
    target_vec: torch.Tensor | None = None,
    target_tokens: tuple[int, int] | None = None,
    target_token: int | None = None,
    target_pos: int | torch.Tensor = -1,
    target_layer: int | None = None,
    mode: TraceMode = "freeze_routing",
    look_nodes: int = 48,
    apply_final_norm: bool = True,
    is_embeds: bool = False,
    capture_internals: bool = False,
) -> TraceResult:
    """Run an Euler-conserving prompt-level RelP trace on ``model_or_spec``.

    Specify the linear target at ``target_pos`` (int or per-batch ``[B]`` index tensor) via one of:
    - ``target_vec``: covector ``[d]`` applied to the target residual (after ``final_norm`` under
      LN-rule if ``apply_final_norm=True`` and ``target_layer is None``),
    - ``target_tokens=(plus_id, minus_id)``: logit margin ``W_U[plus_id] - W_U[minus_id]``,
    - ``target_token=tok_id``: single logit ``W_U[tok_id]``.
    """
    session = begin_trace(
        model_or_spec,
        inputs,
        target_layer=target_layer,
        mode=mode,
        look_nodes=look_nodes,
        apply_final_norm=apply_final_norm,
        is_embeds=is_embeds,
        capture_internals=capture_internals,
    )
    return session.backward_target(
        target_vec=target_vec,
        target_tokens=target_tokens,
        target_token=target_token,
        target_pos=target_pos,
        retain_graph=False,
    )


__all__ = ["TraceMode", "TraceResult", "TraceSession", "begin_trace", "trace"]
