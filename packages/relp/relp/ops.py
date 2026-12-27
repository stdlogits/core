"""Differentiable functional RelP & standard-derivative ops on pure-tensor specs.

Every op supports both ``rules="relp"`` and ``rules="standard"`` at ``promote_work_dtype(x.dtype)``
precision (FP32 for bf16/fp16/fp32, FP64 for fp64), serving both as a clean differentiable API and
as the exact autograd reference for :mod:`relp.layers`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.rules import HALF_RULE_BETA, RULES, Rules, act_factor, apply_act
from relp.spec import (
    AttentionSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    MoESpec,
    NormSpec,
    RouterSpec,
    StackSpec,
)


def _check_rules(rules: Rules) -> None:
    if rules not in RULES:
        raise ValueError(f"rules must be one of {RULES}, got {rules!r}")


def relp_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    rules: Rules = "relp",
) -> torch.Tensor:
    """RMSNorm with optional RelP LN-rule (holding ``rsqrt`` constant when ``rules='relp'``)."""
    _check_rules(rules)
    work = promote_work_dtype(x.dtype)
    xf = x.to(work)
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    r_use = r.detach() if rules == "relp" else r
    y = xf * r_use if weight is None else xf * r_use * weight.to(work)
    return y.to(x.dtype)


def relp_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    rules: Rules = "relp",
) -> torch.Tensor:
    """LayerNorm over the last dimension with optional RelP LN-rule (centring remains linear)."""
    _check_rules(rules)
    work = promote_work_dtype(x.dtype)
    xf = x.to(work)
    xc = xf - xf.mean(dim=-1, keepdim=True)
    r = torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
    r_use = r.detach() if rules == "relp" else r
    y = xc * r_use if weight is None else xc * r_use * weight.to(work)
    if bias is not None:
        y = y + bias.to(work)
    return y.to(x.dtype)


def relp_norm(
    x: torch.Tensor,
    spec: NormSpec | None,
    *,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Apply a :class:`NormSpec` (RMSNorm or LayerNorm) under ``rules``; ``None`` is identity."""
    _check_rules(rules)
    if spec is None:
        return x
    if spec.centred:
        return relp_layer_norm(x, spec.weight, spec.bias, spec.eps, rules=rules)
    return relp_rms_norm(x, spec.weight, spec.eps, rules=rules)


def relp_act(
    x: torch.Tensor,
    act: str | nn.Module,
    *,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Apply ``act(x)`` with RelP identity rule (``x * phi(x).detach()``) when ``rules='relp'``."""
    _check_rules(rules)
    work = promote_work_dtype(x.dtype)
    xf = x.to(work)
    if rules == "standard":
        return apply_act(act, xf).to(x.dtype)
    y_val = apply_act(act, xf)
    y_lin = xf * act_factor(act, xf).detach()
    return (y_val.detach() + (y_lin - y_lin.detach())).to(x.dtype)


def relp_silu(x: torch.Tensor, *, rules: Rules = "relp") -> torch.Tensor:
    """SiLU with RelP identity rule (``sigmoid(x).detach()``) when ``rules='relp'``."""
    return relp_act(x, "silu", rules=rules)


def relp_half(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    beta: float = HALF_RULE_BETA,
    beta_a: float | None = None,
    beta_b: float | None = None,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Elementwise product ``a * b`` with RelP half rule when ``rules='relp'``."""
    _check_rules(rules)
    if rules == "standard":
        return a * b
    ba = beta if beta_a is None else beta_a
    bb = beta if beta_b is None else beta_b
    da = a - a.detach()
    db = b - b.detach()
    return (a * b).detach() + ba * (da * b.detach()) + bb * (a.detach() * db)


def relp_bar_router(
    router: RouterSpec,
    srcs: Sequence[torch.Tensor],
    *,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Block Attention Residual (BAR) router over ``srcs`` (exact derivative under both rule sets)."""
    _check_rules(rules)
    if len(srcs) == 1:
        return srcs[0]
    work = promote_work_dtype(srcs[0].dtype)
    vals = torch.stack(tuple(s.to(work) for s in srcs), dim=0)  # [S_n, ..., d]
    q = router.query.to(work)
    b = router.bias.to(work)
    dots = (vals * q).sum(dim=-1)
    inv_r = torch.rsqrt(vals.square().mean(dim=-1) + router.eps)
    b_shape = (len(srcs),) + (1,) * (dots.ndim - 1)
    w = (dots * inv_r + b.view(b_shape)).softmax(dim=0)
    out = (w.unsqueeze(-1) * vals).sum(dim=0)
    return out.to(srcs[0].dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rd = int(cos.shape[-1])
    if rd == 0:
        return x
    if rd == x.shape[-1]:
        return x * cos + _rotate_half(x) * sin
    return torch.cat((x[..., :rd] * cos + _rotate_half(x[..., :rd]) * sin, x[..., rd:]), dim=-1)


def _linear_work(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    work: torch.dtype,
) -> torch.Tensor:
    return F.linear(x.to(work), w.to(work), None if b is None else b.to(work))


def _resolve_rope(
    spec: AttentionSpec,
    x_ref: torch.Tensor,
    T: int,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    work: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos is not None and sin is not None:
        c, s = cos.to(work), sin.to(work)
    elif spec.rope_tables is not None:
        c, s = spec.rope_tables[0][:T].to(work), spec.rope_tables[1][:T].to(work)
    elif spec.rotary_fn is not None:
        pos = torch.arange(T, device=x_ref.device).unsqueeze(0)
        c_raw, s_raw = spec.rotary_fn(x_ref[:1], pos)
        c, s = c_raw[0].to(work), s_raw[0].to(work)
    else:
        empty = x_ref.new_ones((1, T, 1, 0), dtype=work)
        return empty, empty

    # Canonicalize to [1, T, 1, rd] for broadcasting against [B, T, H, hd].
    if c.ndim == 2:
        c, s = c.unsqueeze(0).unsqueeze(2), s.unsqueeze(0).unsqueeze(2)
    elif c.ndim == 3:
        if c.shape[0] == T:
            c, s = c.unsqueeze(0), s.unsqueeze(0)
        else:
            c, s = c.unsqueeze(2), s.unsqueeze(2)
    return c[:, :T], s[:, :T]


def _apply_qk_norm(t: torch.Tensor, spec: NormSpec | None) -> torch.Tensor:
    """Apply per-head or whole-projection Q/K/V norm with true derivative."""
    if spec is None:
        return t
    B, T, H, hd = t.shape
    w = spec.weight
    if w is not None and w.ndim == 1 and H > 1 and int(w.numel()) == H * hd:
        return relp_norm(t.reshape(B, T, H * hd), spec, rules="standard").view(B, T, H, hd)
    return relp_norm(t, spec, rules="standard")


def relp_attention(
    x: torch.Tensor,
    spec: AttentionSpec,
    *,
    scores_x: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Differentiable softmax attention on :class:`AttentionSpec` (``[B, T, d]`` or ``[T, d]``)."""
    _check_rules(rules)
    unbatched = x.ndim == 2
    xb = x.unsqueeze(0) if unbatched else x
    sxb = xb if scores_x is None else (scores_x.unsqueeze(0) if scores_x.ndim == 2 else scores_x)
    B, T, _ = xb.shape
    work = promote_work_dtype(xb.dtype)
    Hq, Hk, hd = spec.n_heads, spec.n_kv_heads, spec.head_dim
    g = spec.group_size

    q_in = sxb if (spec.q_norm is None and rules == "relp") else xb
    k_in = sxb if (spec.k_norm is None and rules == "relp") else xb
    gate: torch.Tensor | None = None

    if spec.wqkv is not None:
        if spec.wqkv_layout == "chunked":
            q_all, _, _ = _linear_work(q_in, spec.wqkv, spec.bqkv, work).chunk(3, dim=-1)
            _, k_all, _ = _linear_work(k_in, spec.wqkv, spec.bqkv, work).chunk(3, dim=-1)
            _, _, v_all = _linear_work(xb, spec.wqkv, spec.bqkv, work).chunk(3, dim=-1)
            q = q_all.view(B, T, Hq, hd)
            k = k_all.view(B, T, Hk, hd)
            v = v_all.view(B, T, Hk, hd)
        else:
            q_all = _linear_work(q_in, spec.wqkv, spec.bqkv, work).view(B, T, Hq, 3, hd)
            k_all = _linear_work(k_in, spec.wqkv, spec.bqkv, work).view(B, T, Hk, 3, hd)
            v_all = _linear_work(xb, spec.wqkv, spec.bqkv, work).view(B, T, Hk, 3, hd)
            q, k, v = q_all[:, :, :, 0], k_all[:, :, :, 1], v_all[:, :, :, 2]
    else:
        assert spec.wq is not None and spec.wk is not None
        if spec.gate_in_q:
            q_raw = _linear_work(q_in, spec.wq, spec.bq, work).view(B, T, Hq, 2 * hd)
            q = q_raw[..., :hd]
            g_in = sxb if rules == "relp" else xb
            gate = _linear_work(g_in, spec.wq, spec.bq, work).view(B, T, Hq, 2 * hd)[..., hd:].reshape(B, T, Hq * hd)
        else:
            q = _linear_work(q_in, spec.wq, spec.bq, work).view(B, T, Hq, hd)
            if spec.w_gate is not None:
                g_in = sxb if rules == "relp" else xb
                gate = _linear_work(g_in, spec.w_gate, spec.b_gate, work)
        k = _linear_work(k_in, spec.wk, spec.bk, work).view(B, T, Hk, hd)
        if spec.wv is None:
            v = _linear_work(xb, spec.wk, spec.bk, work).view(B, T, Hk, hd)
        else:
            v = _linear_work(xb, spec.wv, spec.bv, work).view(B, T, Hk, hd)

    if spec.key_shift_dims > 0:
        ks = spec.key_shift_dims
        k = torch.cat((F.pad(k[:, :-1, :, :ks], (0, 0, 0, 0, 1, 0)), k[:, :, :, ks:]), dim=-1)

    if spec.qk_silu:
        q = relp_silu(q, rules=rules)
        k = relp_silu(k, rules=rules)

    q = _apply_qk_norm(q, spec.q_norm)
    k = _apply_qk_norm(k, spec.k_norm)
    v = _apply_qk_norm(v, spec.v_norm)

    if spec.B is not None:
        q = torch.einsum("bthk,hke->bthe", q, spec.B.to(work))

    c_tab, s_tab = _resolve_rope(spec, xb, T, cos, sin, work)
    q = _apply_rope(q, c_tab, s_tab).transpose(1, 2)  # [B, Hq, T, hd]
    k = _apply_rope(k, c_tab, s_tab).transpose(1, 2)  # [B, Hk, T, hd]
    v = v.transpose(1, 2)  # [B, Hk, T, hd]

    if g > 1:
        k_exp = k.repeat_interleave(g, dim=1)
        v_exp = v.repeat_interleave(g, dim=1)
    else:
        k_exp, v_exp = k, v

    scores = torch.matmul(q, k_exp.transpose(-1, -2)) * spec.scaling
    if spec.logit_softcap is not None:
        cap = spec.logit_softcap
        scores = cap * torch.tanh(scores / cap)
    if spec.pos_bias is not None:
        pb = spec.pos_bias.to(work)
        if pb.ndim == 3:
            pb = pb.unsqueeze(0)
        scores = scores + pb[:, :, :T, :T]

    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, float("-inf"))
        else:
            scores = scores + mask.to(work)
    else:
        t_idx = torch.arange(T, device=xb.device)[:, None]
        s_idx = torch.arange(T, device=xb.device)[None, :]
        if spec.causal:
            scores = scores.masked_fill(s_idx > t_idx, float("-inf"))
        if spec.sliding_window is not None:
            scores = scores.masked_fill(s_idx <= t_idx - spec.sliding_window, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    o = torch.matmul(probs, v_exp).transpose(1, 2).reshape(B, T, Hq * hd)
    if gate is not None:
        o = o * torch.sigmoid(gate)
    out = _linear_work(o, spec.wo, spec.bo, work).to(xb.dtype)
    return out[0] if unbatched else out


def _causal_depthwise_conv_diff(x: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Differentiable causal depthwise 1D conv on ``x`` ``[B, T, C]`` with ``conv_w`` ``[C, K]``."""
    K = int(conv_w.shape[-1])
    T = int(x.shape[1])
    xp = F.pad(x, (0, 0, K - 1, 0))
    out = conv_w[:, 0] * xp[:, :T]
    for j in range(1, K):
        out = out + conv_w[:, j] * xp[:, j : j + T]
    return out


def relp_deltanet(
    x: torch.Tensor,
    spec: DeltaNetSpec,
    *,
    scores_x: torch.Tensor | None = None,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Differentiable Gated DeltaNet / bGDN on :class:`DeltaNetSpec` (``[B, T, d]`` or ``[T, d]``)."""
    _check_rules(rules)
    unbatched = x.ndim == 2
    xb = x.unsqueeze(0) if unbatched else x
    sxb = xb if scores_x is None else (scores_x.unsqueeze(0) if scores_x.ndim == 2 else scores_x)
    B, T, _ = xb.shape
    work = promote_work_dtype(xb.dtype)
    hk, hv, dk, dv = spec.num_k_heads, spec.num_v_heads, spec.head_k_dim, spec.head_v_dim
    rep = hv // hk

    mixed = F.linear(xb.to(work), spec.w_qkv.to(work))
    conv_out = _causal_depthwise_conv_diff(mixed, spec.conv_w.to(work))
    qkv = relp_silu(conv_out, rules=rules)
    q0, k0, v = qkv.split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0 = q0.view(B, T, hk, dk)
    k0 = k0.view(B, T, hk, dk)
    v = v.view(B, T, hv, dv)

    ctrl_in = sxb.to(work) if rules == "relp" else xb.to(work)
    z_in = ctrl_in if spec.gate_act == "sigmoid" else xb.to(work)
    z = F.linear(z_in, spec.w_z.to(work)).view(B, T, hv, dv)
    beta = spec.beta_scale * torch.sigmoid(F.linear(ctrl_in, spec.w_b.to(work)))
    g = -spec.A_log.to(work).exp() * F.softplus(F.linear(ctrl_in, spec.w_a.to(work)) + spec.dt_bias.to(work))

    qn = q0 * torch.rsqrt(q0.pow(2).sum(dim=-1, keepdim=True) + spec.eps)
    kn = k0 * torch.rsqrt(k0.pow(2).sum(dim=-1, keepdim=True) + spec.eps)
    if spec.B is not None:
        qn = torch.einsum("bthk,hke->bthe", qn, spec.B.to(work))
    q_rep = qn.repeat_interleave(rep, dim=2) * (dk**-0.5)
    k_rep = kn.repeat_interleave(rep, dim=2)

    state = q_rep.new_zeros(B, hv, dk, dv)
    outs: list[torch.Tensor] = []
    for t in range(T):
        state = state * g[:, t].exp()[:, :, None, None]
        k_t, v_t, q_t = k_rep[:, t], v[:, t], q_rep[:, t]
        res = v_t - torch.einsum("bhkv,bhk->bhv", state, k_t)
        state = state + torch.einsum("bhk,bhv->bhkv", beta[:, t, :, None] * k_t, res)
        outs.append(torch.einsum("bhk,bhkv->bhv", q_t, state))
    o = torch.stack(outs, dim=1)

    o_eps = spec.eps if spec.out_norm is None else spec.out_norm.eps
    o_w = None if spec.out_norm is None else spec.out_norm.weight
    r = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + o_eps)
    on = o * r if o_w is None else o_w.to(work) * o * r

    if spec.gate_act == "sigmoid":
        y = on * torch.sigmoid(z)
    else:
        sz = relp_silu(z, rules=rules)
        y = relp_half(on, sz, beta_a=HALF_RULE_BETA, beta_b=1.0, rules=rules)

    out = F.linear(y.reshape(B, T, -1), spec.w_out.to(work)).to(xb.dtype)
    return out[0] if unbatched else out


def relp_swiglu(
    x: torch.Tensor,
    spec: DenseMLPSpec,
    *,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Differentiable dense MLP (gated SwiGLU/GeGLU or ungated) on :class:`DenseMLPSpec`."""
    _check_rules(rules)
    work = promote_work_dtype(x.dtype)
    g = _linear_work(x, spec.wg, spec.bg, work)
    a = relp_act(g, spec.act_name, rules=rules)
    if spec.wu is None:
        h = a
    else:
        u = _linear_work(x, spec.wu, spec.bu, work)
        h = relp_half(a, u, rules=rules)
    return _linear_work(h, spec.wd, spec.bd, work).to(x.dtype)


def relp_moe(
    x: torch.Tensor,
    spec: MoESpec,
    *,
    scores_x: torch.Tensor | None = None,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Differentiable sparse MoE MLP on :class:`MoESpec` (``[B, T, d]`` or ``[T, d]``)."""
    _check_rules(rules)
    unbatched = x.ndim == 2
    xb = x.unsqueeze(0) if unbatched else x
    sxb = xb if scores_x is None else (scores_x.unsqueeze(0) if scores_x.ndim == 2 else scores_x)
    B, T, D = xb.shape
    work = promote_work_dtype(xb.dtype)
    xf = xb.reshape(-1, D).to(work)
    sxf = (sxb if rules == "relp" else xb).reshape(-1, D).to(work)

    logits = F.linear(sxf, spec.router_w.to(work), None if spec.router_b is None else spec.router_b.to(work))
    probs = torch.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, k=spec.top_k, dim=-1)
    if spec.norm_topk_prob:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    out = xf.new_zeros(xf.shape)
    gu_all = spec.gate_up_proj.to(work)
    dn_all = spec.down_proj.to(work)
    for e in top_idx.unique().tolist():
        tok, slot = torch.where(top_idx == e)
        gate, up = F.linear(xf[tok], gu_all[e]).chunk(2, dim=-1)
        a = relp_act(gate, spec.act_name, rules=rules)
        h = relp_half(a, up, rules=rules)
        eo = F.linear(h, dn_all[e])
        out = out.index_add(0, tok, eo * top_w[tok, slot, None])

    if spec.shared_expert is not None:
        sh = relp_swiglu(xf, spec.shared_expert, rules=rules)
        if spec.shared_expert_gate_w is not None:
            sh = torch.sigmoid(F.linear(sxf, spec.shared_expert_gate_w.to(work))) * sh
        out = out + sh

    out_t = out.view(B, T, D).to(xb.dtype)
    return out_t[0] if unbatched else out_t


def _align_inject(inj: torch.Tensor, B: int, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    t = inj.detach().to(device=device, dtype=dtype)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.shape[1] > T:
        t = t[:, :T]
    if t.shape[0] == 1 and B > 1:
        t = t.expand(B, -1, -1)
    return t


def relp_forward_spec(
    spec: StackSpec,
    inputs: torch.Tensor,
    *,
    rules: Rules = "relp",
    is_embeds: bool = False,
    block: torch.Tensor | None = None,
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    return_logits: bool = False,
) -> torch.Tensor:
    """End-to-end differentiable forward pass over a :class:`StackSpec` under ``rules``.

    Accepts token IDs (``[T]`` or ``[B, T]``) or embeddings (``[T, d]`` or ``[B, T, d]`` when
    ``is_embeds=True`` or ``inputs.is_floating_point()``). Returns the final residual before
    ``final_norm`` (matching :func:`relp.layers.linearize`), or logits when ``return_logits=True``.
    """
    _check_rules(rules)
    embeds_in = is_embeds or inputs.is_floating_point()
    if embeds_in:
        unbatched = inputs.ndim == 2
        h = inputs.unsqueeze(0) if unbatched else inputs
    else:
        if spec.embed_weight is None:
            raise ValueError("StackSpec.embed_weight is required when passing token IDs")
        unbatched = inputs.ndim == 1
        ids = inputs.unsqueeze(0) if unbatched else inputs
        h = F.embedding(ids, spec.embed_weight)
        if spec.embed_pos_weight is not None:
            h = h + spec.embed_pos_weight[: ids.shape[1]].unsqueeze(0).to(h.dtype)
        if spec.embed_scale != 1.0:
            h = h * spec.embed_scale
        if spec.embed_norm is not None:
            h = relp_norm(h, spec.embed_norm, rules=rules)

    B, T, _ = h.shape
    work = promote_work_dtype(h.dtype)
    h = h.to(work)

    is_bar = spec.readout_router is not None or any(
        b.attn_router is not None or b.mlp_router is not None for b in spec.blocks
    )
    bank: list[torch.Tensor] = [h] if is_bar else []
    partial: torch.Tensor | None = None

    both_mask: torch.Tensor | None = None
    if block is not None:
        blk = block.unsqueeze(0) if block.ndim == 1 else block
        blk = blk[:, :T].to(device=h.device, dtype=torch.bool)
        both_mask = blk[:, None, :, None] & blk[:, None, None, :]  # [B, 1, T, T]

    t_idx = torch.arange(T, device=h.device)[:, None]
    s_idx = torch.arange(T, device=h.device)[None, :]
    causal_base = s_idx <= t_idx

    for blk_spec in spec.blocks:
        i = blk_spec.layer_idx
        if is_bar:
            attn_srcs = bank if (blk_spec.opens_cell or partial is None) else [*bank, partial]
            h_a = (
                relp_bar_router(blk_spec.attn_router, attn_srcs, rules=rules)
                if blk_spec.attn_router is not None
                else attn_srcs[-1]
            )
        else:
            h_a = h

        if blk_spec.mixer is not None:
            x1 = relp_norm(h_a, blk_spec.n1, rules=rules)
            scores_x1 = relp_norm(h_a, blk_spec.n1, rules="standard") if (rules == "relp" and blk_spec.n1 is not None) else x1
            if isinstance(blk_spec.mixer, DeltaNetSpec):
                a = relp_deltanet(x1, blk_spec.mixer, scores_x=scores_x1, rules=rules)
            else:
                at = blk_spec.mixer
                mask: torch.Tensor | None = None
                if at.causal or at.sliding_window is not None or both_mask is not None:
                    vis = causal_base.unsqueeze(0).unsqueeze(0).expand(B, 1, T, T).clone() if at.causal else torch.ones(
                        (B, 1, T, T), device=h.device, dtype=torch.bool
                    )
                    if at.sliding_window is not None:
                        if both_mask is not None:
                            vis = vis | both_mask
                        vis = vis & (s_idx > t_idx - at.sliding_window)
                    mask = vis
                a = relp_attention(x1, at, scores_x=scores_x1, mask=mask, rules=rules)
            if blk_spec.post1 is not None:
                a = relp_norm(a, blk_spec.post1, rules=rules)
            if blk_spec.attn_gain != 1.0:
                a = a * blk_spec.attn_gain
        else:
            a = torch.zeros_like(h_a)

        if inject_resid is not None and (i, "attn") in inject_resid:
            a = a + _align_inject(inject_resid[(i, "attn")], B, T, h.device, work)

        if is_bar:
            partial = a if (blk_spec.opens_cell or partial is None) else (partial + a)
            mlp_srcs = [*bank, partial]
            h_mid = (
                relp_bar_router(blk_spec.mlp_router, mlp_srcs, rules=rules)
                if blk_spec.mlp_router is not None
                else mlp_srcs[-1]
            )
        else:
            h_mid = h if blk_spec.parallel else (h + a)

        if blk_spec.mlp is not None:
            x2 = relp_norm(h_mid, blk_spec.n2, rules=rules)
            if isinstance(blk_spec.mlp, MoESpec):
                scores_x2 = (
                    relp_norm(h_mid, blk_spec.n2, rules="standard")
                    if (rules == "relp" and blk_spec.n2 is not None)
                    else x2
                )
                z = relp_moe(x2, blk_spec.mlp, scores_x=scores_x2, rules=rules)
            else:
                z = relp_swiglu(x2, blk_spec.mlp, rules=rules)
            if blk_spec.post2 is not None:
                z = relp_norm(z, blk_spec.post2, rules=rules)
            if blk_spec.mlp_gain != 1.0:
                z = z * blk_spec.mlp_gain
        else:
            z = torch.zeros_like(h_mid)

        if inject_resid is not None and (i, "mlp") in inject_resid:
            z = z + _align_inject(inject_resid[(i, "mlp")], B, T, h.device, work)

        if is_bar:
            assert partial is not None
            partial = partial + z
            if blk_spec.closes_cell:
                bank.append(partial)
                partial = None
            h = h_mid
        else:
            h_out = h_mid + z
            if blk_spec.parallel:
                h_out = h_out + a
            if blk_spec.scalar is not None:
                sc = blk_spec.scalar.to(work) if isinstance(blk_spec.scalar, torch.Tensor) else float(blk_spec.scalar)
                h_out = h_out * sc
            h = h_out

    if is_bar:
        final_srcs = bank if partial is None else [*bank, partial]
        h = (
            relp_bar_router(spec.readout_router, final_srcs, rules=rules)
            if spec.readout_router is not None
            else final_srcs[-1]
        )

    if return_logits:
        if spec.unembed_weight is None:
            raise ValueError("StackSpec.unembed_weight is required for return_logits=True")
        hf = relp_norm(h, spec.final_norm, rules=rules)
        logits = F.linear(hf, spec.unembed_weight.to(work))
        if spec.final_logit_softcap is not None:
            cap = spec.final_logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits[0] if unbatched else logits

    return h[0] if unbatched else h


__all__ = [
    "relp_act",
    "relp_attention",
    "relp_bar_router",
    "relp_deltanet",
    "relp_forward_spec",
    "relp_half",
    "relp_layer_norm",
    "relp_moe",
    "relp_norm",
    "relp_rms_norm",
    "relp_silu",
    "relp_swiglu",
]
