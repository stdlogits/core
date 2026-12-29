"""Differentiable functional RelP & standard-derivative ops on pure-tensor specs.

Every op supports both ``rules="relp"`` and ``rules="standard"`` at ``promote_work_dtype(x.dtype)``
precision (FP32 for bf16/fp16/fp32, FP64 for fp64), serving both as a clean differentiable API and
as the exact autograd reference for :mod:`relp.layers`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import _cuda_sm_major, promote_work_dtype
from relp.layers.deltanet import (
    _decays_local,
    _decays_vec,
    _delta_decay,
    _unit_tril_inv,
    _vec_apply,
    _vec_apply_t,
    _vec_choose_leaf,
    _vec_gram,
)
from relp.layers.norms import CHUNK
from relp.rules import HALF_RULE_BETA, RULES, Rules, _is_forward_ad_active, act_factor, apply_act, infer_act_name
from relp.spec import (
    AttentionSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    MoESpec,
    NormSpec,
    RouterSpec,
    StackSpec,
)

_DELTA_CHUNK_THRESHOLD: int = 16


def _unbroadcast(grad: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    if grad.shape == shape:
        return grad
    ndim_diff = grad.ndim - len(shape)
    reduce_dims = list(range(ndim_diff))
    for i, (gs, ts) in enumerate(zip(grad.shape[ndim_diff:], shape)):
        if ts == 1 and gs != 1:
            reduce_dims.append(ndim_diff + i)
    if reduce_dims:
        grad = grad.sum(dim=reduce_dims, keepdim=True)
    return grad.reshape(shape)


def _act_and_factor(act: str | nn.Module | Any, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(act(g), phi(g))`` in one pass without computing transcendental functions twice."""
    kind = infer_act_name(act)
    if kind == "relu":
        mask = g > 0
        phi = mask.to(g.dtype)
        return F.relu(g), phi
    phi = act_factor(kind, g)
    return g * phi, phi


class _GroupedLinearWorkFn(torch.autograd.Function):
    """Differentiable grouped GEMM ``x_e @ w_e.T`` via ``F.grouped_mm`` saving native-dtype 3D weights."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        work: torch.dtype | tuple[torch.dtype, torch.dtype],
    ) -> torch.Tensor:
        if isinstance(work, tuple):
            out_dt, gemm_dt = work
        else:
            out_dt = work
            gemm_dt = out_dt if (w.device.type == "cpu" and w.dtype in (torch.bfloat16, torch.float16)) else w.dtype
        x_g = x.contiguous() if x.dtype == gemm_dt else x.to(gemm_dt).contiguous()
        w_save = w.contiguous()
        w_g = w_save if w_save.dtype == gemm_dt else w_save.to(gemm_dt)
        offs_c = offs.to(dtype=torch.int32).contiguous()
        out = F.grouped_mm(x_g, w_g.transpose(1, 2), offs=offs_c)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        ctx.gemm_dt = gemm_dt
        ctx.w_needs_grad = w.requires_grad
        if w.requires_grad:
            ctx.save_for_backward(w_save, offs_c, x_g)
        else:
            ctx.save_for_backward(w_save, offs_c)
        return out if out.dtype == out_dt else out.to(out_dt)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "_GroupedLinearWorkFn does not support higher-order differentiation (create_graph=True)"
            )
        gemm_dt: torch.dtype = ctx.gemm_dt
        if ctx.w_needs_grad:
            w_save, offs_c, x_g = ctx.saved_tensors
        else:
            w_save, offs_c = ctx.saved_tensors
            x_g = None
        w_g = w_save if w_save.dtype == gemm_dt else w_save.to(gemm_dt)
        go_g = grad_out.contiguous() if grad_out.dtype == gemm_dt else grad_out.to(gemm_dt).contiguous()
        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            gx = F.grouped_mm(go_g, w_g, offs=offs_c)
            grad_x = gx if gx.dtype == ctx.x_dtype else gx.to(ctx.x_dtype)
        grad_w: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            assert x_g is not None
            gw = F.grouped_mm(go_g.transpose(0, 1), x_g, offs=offs_c)
            grad_w = gw if gw.dtype == ctx.w_dtype else gw.to(ctx.w_dtype)
        return grad_x, grad_w, None, None


def _grouped_mm_compatible(x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor) -> bool:
    """Whether ``F.grouped_mm`` is supported on this device for this MoE layer's shapes and dtypes."""
    if not hasattr(F, "grouped_mm"):
        return False
    if not (x.device == w_gu.device == w_dn.device):
        return False
    if w_gu.dtype != w_dn.dtype:
        return False
    if x.is_cuda:
        if w_gu.dtype != torch.bfloat16:
            return False
        dev_idx = 0 if x.device.index is None else int(x.device.index)
        if _cuda_sm_major(dev_idx) < 8:
            return False
    elif x.is_mps or x.device.type == "cpu":
        if w_gu.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return False
    else:
        return False
    elem = w_gu.element_size()
    return (
        (int(w_gu.shape[1]) * elem) % 16 == 0
        and (int(w_gu.shape[2]) * elem) % 16 == 0
        and (int(w_dn.shape[1]) * elem) % 16 == 0
        and (int(w_dn.shape[2]) * elem) % 16 == 0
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
    work = promote_work_dtype(x.dtype)
    w = spec.effective_weight(work)
    if spec.centred:
        return relp_layer_norm(x, w, spec.bias, spec.eps, rules=rules)
    return relp_rms_norm(x, w, spec.eps, rules=rules)


class _RelpActFn(torch.autograd.Function):
    """Lean RelP identity-rule activation saving only ``phi(x)`` (1 pass, 1 saved tensor)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, act: str | nn.Module | Any) -> torch.Tensor:
        work = promote_work_dtype(x.dtype)
        xf = x.detach() if x.dtype == work else x.detach().to(work)
        out, phi = _act_and_factor(act, xf)
        ctx.x_dtype = x.dtype
        ctx.work = work
        ctx.save_for_backward(phi)
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None
        (phi,) = ctx.saved_tensors
        work: torch.dtype = ctx.work
        go = grad_out if grad_out.dtype == work else grad_out.to(work)
        gx = go * phi
        return (gx if gx.dtype == ctx.x_dtype else gx.to(ctx.x_dtype)), None


class _RelpHalfFn(torch.autograd.Function):
    """Lean RelP half-rule elementwise product saving only ``(a.detach(), b.detach())``."""

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor, ba: float, bb: float) -> torch.Tensor:
        ad, bd = a.detach(), b.detach()
        ctx.ba = float(ba)
        ctx.bb = float(bb)
        ctx.a_shape = tuple(ad.shape)
        ctx.b_shape = tuple(bd.shape)
        ctx.a_dtype = ad.dtype
        ctx.b_dtype = bd.dtype
        ctx.save_for_backward(ad, bd)
        return ad * bd

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        a, b = ctx.saved_tensors
        ga: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            ga_raw = (ctx.ba * grad_out) * b
            ga = _unbroadcast(ga_raw, ctx.a_shape)
            if ga.dtype != ctx.a_dtype:
                ga = ga.to(ctx.a_dtype)
        gb: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            gb_raw = (ctx.bb * grad_out) * a
            gb = _unbroadcast(gb_raw, ctx.b_shape)
            if gb.dtype != ctx.b_dtype:
                gb = gb.to(ctx.b_dtype)
        return ga, gb, None, None


class _RelpGatedHalfFn(torch.autograd.Function):
    """Fused ``relp_act(g, act_name) * u`` under RelP identity + half rules.

    Saves only ``(cg, cu) = (0.5 * phi(g) * u, 0.5 * act(g))`` cast to ``save_dtype`` (BF16 when
    model weights are BF16 in conservative mode, else ``work``), cutting saved state from 4 FP32
    tensors to 2 ``save_dtype`` tensors.
    """

    @staticmethod
    def forward(
        ctx: Any,
        g: torch.Tensor,
        u: torch.Tensor,
        act_name: str,
        save_dtype: torch.dtype,
    ) -> torch.Tensor:
        work = promote_work_dtype(g.dtype)
        gw = g.detach() if g.dtype == work else g.detach().to(work)
        uw = u.detach() if u.dtype == work else u.detach().to(work)
        a, phi = _act_and_factor(act_name, gw)
        out = a * uw
        cg = (0.5 * phi * uw).to(save_dtype)
        cu = (0.5 * a).to(save_dtype)
        ctx.g_dtype = g.dtype
        ctx.u_dtype = u.dtype
        ctx.g_shape = tuple(g.shape)
        ctx.u_shape = tuple(u.shape)
        ctx.work = work
        ctx.save_for_backward(cg, cu)
        return out if out.dtype == g.dtype else out.to(g.dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        cg, cu = ctx.saved_tensors
        work: torch.dtype = ctx.work
        go = grad_out if grad_out.dtype == work else grad_out.to(work)
        grad_g: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            gg = _unbroadcast(go * (cg if cg.dtype == work else cg.to(work)), ctx.g_shape)
            grad_g = gg if gg.dtype == ctx.g_dtype else gg.to(ctx.g_dtype)
        grad_u: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            gu = _unbroadcast(go * (cu if cu.dtype == work else cu.to(work)), ctx.u_shape)
            grad_u = gu if gu.dtype == ctx.u_dtype else gu.to(ctx.u_dtype)
        return grad_g, grad_u, None, None


def relp_act(
    x: torch.Tensor,
    act: str | nn.Module,
    *,
    rules: Rules = "relp",
) -> torch.Tensor:
    """Apply ``act(x)`` with RelP identity rule (``x * phi(x).detach()``) when ``rules='relp'``."""
    _check_rules(rules)
    if rules == "relp":
        if _is_forward_ad_active(x):
            work = promote_work_dtype(x.dtype)
            xf = x.to(work)
            y_val, phi = _act_and_factor(act, xf)
            y_lin = xf * phi.detach()
            return (y_val.detach() + (y_lin - y_lin.detach())).to(x.dtype)
        if torch.is_grad_enabled() and x.requires_grad:
            return cast(torch.Tensor, _RelpActFn.apply(x, act))
    work = promote_work_dtype(x.dtype)
    return apply_act(act, x.to(work)).to(x.dtype)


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
    if _is_forward_ad_active(a, b):
        da = a - a.detach()
        db = b - b.detach()
        return (a * b).detach() + ba * (da * b.detach()) + bb * (a.detach() * db)
    if not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad)):
        return a * b
    return cast(torch.Tensor, _RelpHalfFn.apply(a, b, ba, bb))


def _relp_gated_half(
    g: torch.Tensor,
    u: torch.Tensor,
    act_name: str,
    work: torch.dtype,
    rules: Rules,
) -> torch.Tensor:
    if rules != "relp":
        return apply_act(act_name, g) * u
    if _is_forward_ad_active(g, u):
        return relp_half(relp_act(g, act_name, rules="relp"), u, rules="relp")
    if torch.is_grad_enabled() and (g.requires_grad or u.requires_grad):
        return cast(torch.Tensor, _RelpGatedHalfFn.apply(g, u, act_name, work))
    return apply_act(act_name, g) * u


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


class _LinearWorkFn(torch.autograd.Function):
    """Differentiable ``F.linear`` in ``work`` precision saving only native-dtype weights (0 fp32 copies)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        work: torch.dtype,
    ) -> torch.Tensor:
        x_w = x if x.dtype == work else x.to(work)
        ctx.work = work
        ctx.x_dtype = x.dtype
        ctx.has_bias = b is not None
        ctx.b_dtype = None if b is None else b.dtype
        ctx.w_needs_grad = w.requires_grad
        if w.requires_grad:
            ctx.save_for_backward(w, x_w)
        else:
            ctx.save_for_backward(w)
        w_w = w if w.dtype == work else w.to(work)
        b_w = None if b is None else (b if b.dtype == work else b.to(work))
        return F.linear(x_w, w_w, b_w)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        work: torch.dtype = ctx.work
        go = grad_out if grad_out.dtype == work else grad_out.to(work)
        if ctx.w_needs_grad:
            w, x_w = ctx.saved_tensors
        else:
            (w,) = ctx.saved_tensors
            x_w = None

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_w = w if w.dtype == work else w.to(work)
            gx = torch.matmul(go, w_w)
            grad_x = gx if gx.dtype == ctx.x_dtype else gx.to(ctx.x_dtype)

        grad_w: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            assert x_w is not None
            go_2d = go.reshape(-1, go.shape[-1])
            x_2d = x_w.reshape(-1, x_w.shape[-1])
            gw = torch.matmul(go_2d.mT, x_2d)
            grad_w = gw if gw.dtype == w.dtype else gw.to(w.dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            reduce_dims = tuple(range(go.ndim - 1))
            gb = go.sum(dim=reduce_dims) if reduce_dims else go
            grad_b = gb if gb.dtype == ctx.b_dtype else gb.to(ctx.b_dtype)

        return grad_x, grad_w, grad_b, None


def _linear_work(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    work: torch.dtype,
) -> torch.Tensor:
    if (
        torch.is_grad_enabled()
        and (x.requires_grad or w.requires_grad or (b is not None and b.requires_grad))
        and not _is_forward_ad_active(x, w, b)
    ):
        return cast(torch.Tensor, _LinearWorkFn.apply(x, w, b, work))
    x_w = x if x.dtype == work else x.to(work)
    w_w = w if w.dtype == work else w.to(work)
    b_w = None if b is None else (b if b.dtype == work else b.to(work))
    return F.linear(x_w, w_w, b_w)


def _resolve_rope(
    spec: AttentionSpec,
    x_ref: torch.Tensor,
    T: int,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    work: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    from_table = False
    if cos is not None and sin is not None:
        c, s = cos.to(work), sin.to(work)
    elif spec.rope_tables is not None:
        from_table = True
        c, s = spec.rope_tables[0].to(device=x_ref.device, dtype=work), spec.rope_tables[1].to(device=x_ref.device, dtype=work)
    elif spec.rotary_fn is not None:
        pos = torch.arange(T, device=x_ref.device).unsqueeze(0)
        c_raw, s_raw = spec.rotary_fn(x_ref[:1], pos)
        c, s = c_raw[0].to(work), s_raw[0].to(work)
    else:
        empty = x_ref.new_ones((1, T, 1, 0), dtype=work)
        return empty, empty

    B = int(x_ref.shape[0])
    # Canonicalize to [B|1, T, H|1, rd] for broadcasting against [B, T, H, hd].
    if c.ndim == 2:
        c, s = c.unsqueeze(0).unsqueeze(2), s.unsqueeze(0).unsqueeze(2)
    elif c.ndim == 3:
        if from_table:
            if c.shape[0] >= T and c.shape[1] in (1, spec.n_heads, spec.n_kv_heads):
                c, s = c.unsqueeze(0), s.unsqueeze(0)
            elif c.shape[0] in (1, B) and c.shape[1] >= T:
                c, s = c.unsqueeze(2), s.unsqueeze(2)
            else:
                c, s = c.unsqueeze(0), s.unsqueeze(0)
        elif (
            c.shape[1] in (1, spec.n_heads, spec.n_kv_heads)
            and c.shape[0] >= T
            and not (c.shape[0] == B and c.shape[1] == T and T > 1)
        ):
            c, s = c.unsqueeze(0), s.unsqueeze(0)
        elif c.shape[0] in (1, B) and c.shape[1] >= T:
            c, s = c.unsqueeze(2), s.unsqueeze(2)
        else:
            c, s = c.unsqueeze(0), s.unsqueeze(0)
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
        qkv_cache: dict[int, torch.Tensor] = {}

        def _proj_wqkv(inp: torch.Tensor) -> torch.Tensor:
            key = id(inp)
            cached = qkv_cache.get(key)
            if cached is None:
                assert spec.wqkv is not None
                cached = _linear_work(inp, spec.wqkv, spec.bqkv, work)
                qkv_cache[key] = cached
            return cached

        if spec.wqkv_layout == "chunked":
            qkv_splits = [Hq * hd, Hk * hd, Hk * hd]
            q_all, _, _ = _proj_wqkv(q_in).split(qkv_splits, dim=-1)
            _, k_all, _ = _proj_wqkv(k_in).split(qkv_splits, dim=-1)
            _, _, v_all = _proj_wqkv(xb).split(qkv_splits, dim=-1)
            q = q_all.view(B, T, Hq, hd)
            k = k_all.view(B, T, Hk, hd)
            v = v_all.view(B, T, Hk, hd)
        else:
            q_all = _proj_wqkv(q_in).view(B, T, Hq, 3, hd)
            k_all = _proj_wqkv(k_in).view(B, T, Hk, 3, hd)
            v_all = _proj_wqkv(xb).view(B, T, Hk, 3, hd)
            q, k, v = q_all[:, :, :, 0], k_all[:, :, :, 1], v_all[:, :, :, 2]
    else:
        assert spec.wq is not None and spec.wk is not None
        if spec.gate_in_q:
            q_raw = _linear_work(q_in, spec.wq, spec.bq, work).view(B, T, Hq, 2 * hd)
            q = q_raw[..., :hd]
            g_in = sxb if rules == "relp" else xb
            g_raw = q_raw if g_in is q_in else _linear_work(g_in, spec.wq, spec.bq, work).view(B, T, Hq, 2 * hd)
            gate = g_raw[..., hd:].reshape(B, T, Hq * hd)
        else:
            q = _linear_work(q_in, spec.wq, spec.bq, work).view(B, T, Hq, hd)
            if spec.w_gate is not None:
                g_in = sxb if rules == "relp" else xb
                gate = _linear_work(g_in, spec.w_gate, spec.b_gate, work)
        k = _linear_work(k_in, spec.wk, spec.bk, work).view(B, T, Hk, hd)
        if spec.wv is None:
            v = k if k_in is xb else _linear_work(xb, spec.wk, spec.bk, work).view(B, T, Hk, hd)
        else:
            v = _linear_work(xb, spec.wv, spec.bv, work).view(B, T, Hk, hd)

    if spec.key_shift_dims > 0 and T > 0:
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

    use_sdpa = (
        spec.logit_softcap is None
        and spec.pos_bias is None
        and spec.sliding_window is None
        and mask is None
        and T > 0
        and not _is_forward_ad_active(q, k, v)
    )
    if use_sdpa:
        o = (
            F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=spec.causal,
                scale=spec.scaling,
                enable_gqa=(g > 1),
            )
            .transpose(1, 2)
            .reshape(B, T, Hq * hd)
        )
    else:
        if g > 1:
            qg = q.view(B, Hk, g, T, hd)
            scores = torch.matmul(qg, k.unsqueeze(2).transpose(-1, -2)) * spec.scaling  # [B, Hk, g, T, T]
        else:
            scores = torch.matmul(q, k.transpose(-1, -2)) * spec.scaling  # [B, Hq, T, T]
        if spec.logit_softcap is not None:
            cap = spec.logit_softcap
            scores = cap * torch.tanh(scores / cap)
        if spec.pos_bias is not None:
            pb = spec.pos_bias.to(work)
            if pb.ndim == 3:
                pb = pb.unsqueeze(0)
            pb = pb[:, :, :T, :T]
            if g > 1:
                pb = pb.unsqueeze(2) if pb.shape[1] == 1 else pb.view(pb.shape[0], Hk, g, T, T)
            scores = scores + pb

        if mask is not None:
            m_use = mask
            if g > 1:
                if m_use.ndim == 4:
                    m_use = m_use.unsqueeze(2) if m_use.shape[1] == 1 else m_use.view(m_use.shape[0], Hk, g, T, T)
                elif m_use.ndim == 3:
                    m_use = m_use[:, None, None]
            elif m_use.ndim == 3:
                m_use = m_use[:, None]
            if m_use.dtype == torch.bool:
                scores = scores.masked_fill(~m_use, float("-inf"))
            else:
                scores = scores + m_use.to(work)
        else:
            t_idx = torch.arange(T, device=xb.device)[:, None]
            s_idx = torch.arange(T, device=xb.device)[None, :]
            if spec.causal:
                scores = scores.masked_fill(s_idx > t_idx, float("-inf"))
            if spec.sliding_window is not None:
                scores = scores.masked_fill(s_idx <= t_idx - spec.sliding_window, float("-inf"))

        probs = torch.softmax(scores, dim=-1)
        if g > 1:
            o = torch.matmul(probs, v.unsqueeze(2)).reshape(B, Hq, T, hd).transpose(1, 2).reshape(B, T, Hq * hd)
        else:
            o = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, Hq * hd)
    if gate is not None:
        o = o * torch.sigmoid(gate)
    out = _linear_work(o, spec.wo, spec.bo, work).to(xb.dtype)
    return out[0] if unbatched else out


def _causal_depthwise_conv_diff(x: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Differentiable causal depthwise 1D conv on ``x`` ``[B, T, C]`` with ``conv_w`` ``[C, K]``."""
    if x.shape[1] == 0:
        return x
    K = int(conv_w.shape[-1])
    C = int(conv_w.shape[0])
    return F.conv1d(
        F.pad(x.transpose(1, 2), (K - 1, 0)),
        conv_w.unsqueeze(1),
        groups=C,
    ).transpose(1, 2)


class _ChunkedDeltaRuleFn(torch.autograd.Function):
    """Exact chunked (C=32) forward/backward Gated DeltaNet recurrence without T-deep graphs or [T, T] matrices."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        lower_bound: float | None = None,
    ) -> torch.Tensor:
        # q, k: [B, Hv, T, dk]; v: [B, Hv, T, dv]; g: [B, Hv, T] or [B, Hv, T, dk]; beta: [B, Hv, T]
        B, hv, T, dk = q.shape
        dv = int(v.shape[-1])
        vec = g.ndim == 4
        ctx.T = T
        ctx.B = B
        ctx.hv = hv
        ctx.dk = dk
        ctx.dv = dv
        ctx.vec = vec
        if T == 0:
            ctx.save_for_backward()
            return v.new_zeros((B, hv, 0, dv))

        BH = B * hv
        tp = ((T + CHUNK - 1) // CHUNK) * CHUNK
        n = tp // CHUNK
        pad_t = tp - T

        qf_raw = q.detach().reshape(BH, T, dk)
        kf_raw = k.detach().reshape(BH, T, dk)
        vf_raw = v.detach().reshape(BH, T, dv)
        bf_raw = beta.detach().reshape(BH, T)
        if pad_t:
            qf = F.pad(qf_raw, (0, 0, 0, pad_t))
            kf = F.pad(kf_raw, (0, 0, 0, pad_t))
            vf = F.pad(vf_raw, (0, 0, 0, pad_t))
            bf = F.pad(bf_raw, (0, pad_t))
        else:
            qf, kf, vf, bf = qf_raw, kf_raw, vf_raw, bf_raw
        qc = qf.unflatten(1, (n, CHUNK))
        kc = kf.unflatten(1, (n, CHUNK))
        vc = vf.unflatten(1, (n, CHUNK))
        bc = bf.unflatten(1, (n, CHUNK))
        eye = torch.eye(CHUNK, device=q.device, dtype=q.dtype)

        if vec:
            gf_raw = g.detach().reshape(BH, T, dk)
            if gf_raw.dtype == torch.float32:
                gf_raw = gf_raw.clamp_min(-105.0)
            gf = F.pad(gf_raw, (0, 0, 0, pad_t)) if pad_t else gf_raw
            gc_c = gf.unflatten(1, (n, CHUNK)).cumsum(dim=2)
            gc = gc_c.flatten(1, 2)
            leaf = _vec_choose_leaf(gc_c, lower_bound=lower_bound, max_leaf=CHUNK)
            ctx.vec_leaf = leaf
            qd, kd, cd = _decays_vec(gc)
            if leaf >= CHUNK:
                mid = 0.5 * (gc_c[..., :1, :] + gc_c[..., -1:, :])
                e_pos = (gc_c - mid).exp()
                e_neg = e_pos.reciprocal()
                kc_neg_t = (kc * e_neg).mT
                kkd = ((kc * e_pos) @ kc_neg_t).tril(-1)
                qkd = ((qc * e_pos) @ kc_neg_t).tril(0)
            else:
                kkd = _vec_gram(kc, kc, gc_c, strict=True, leaf=leaf)
                qkd = _vec_gram(qc, kc, gc_c, strict=False, leaf=leaf)
            k_qd = kc * qd
            q_qd = qc * qd
            k_kd_t = (kc * kd).mT
        else:
            gf_raw = g.detach().reshape(BH, T)
            if gf_raw.dtype == torch.float32:
                gf_raw = gf_raw.clamp_min(-105.0)
            gf = F.pad(gf_raw, (0, pad_t)) if pad_t else gf_raw
            gc = gf.unflatten(1, (n, CHUNK)).cumsum(dim=2).flatten(1, 2)
            ctx.vec_leaf = CHUNK
            dec, qd, kd, cd = _decays_local(gc)
            kkd = ((kc @ kc.mT) * dec).tril(-1)
            qkd = (qc @ kc.mT) * dec
            k_qd = kc * qd[..., None]
            q_qd = qc * qd[..., None]
            k_kd_t = (kc * kd[..., None]).mT

        tinv = _unit_tril_inv(eye + bc[..., None] * kkd)

        S = qf.new_zeros((BH, dk, dv))
        u_chunks: list[torch.Tensor] = []
        kh_chunks: list[torch.Tensor] = []
        qh_chunks: list[torch.Tensor] = []
        for c in range(n):
            v_c, b_c = vc[:, c], bc[:, c]
            kh_c = k_qd[:, c] @ S
            qh_c = q_qd[:, c] @ S
            u_c = tinv[:, c] @ (b_c[..., None] * (v_c - kh_c))
            cd_scale = cd[:, c, :, None] if vec else cd[:, c, None, None]
            S = cd_scale * S + k_kd_t[:, c] @ u_c
            u_chunks.append(u_c)
            kh_chunks.append(kh_c)
            qh_chunks.append(qh_c)

        uc = torch.stack(u_chunks, dim=1)
        kh_all = torch.stack(kh_chunks, dim=1)
        qh_all = torch.stack(qh_chunks, dim=1)
        u_pad = uc.flatten(1, 2)
        vmc_pad = (vc - kh_all - kkd @ uc).flatten(1, 2)
        o_out = (qh_all + qkd @ uc).flatten(1, 2)[:, :T].view(B, hv, T, dv)

        ctx.save_for_backward(qf, kf, u_pad, vmc_pad, bf, gc, tinv, qkd)
        return o_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
    ]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "_ChunkedDeltaRuleFn does not support higher-order differentiation (create_graph=True); "
                "use torch.autograd.forward_ad / torch.func.jvp for forward-mode derivatives"
            )
        T: int = ctx.T
        B: int = ctx.B
        hv: int = ctx.hv
        vec: bool = ctx.vec
        if T == 0:
            dk: int = ctx.dk
            dv: int = ctx.dv
            g_shape = (B, hv, 0, dk) if vec else (B, hv, 0)
            return (
                grad_out.new_zeros((B, hv, 0, dk)) if ctx.needs_input_grad[0] else None,
                grad_out.new_zeros((B, hv, 0, dk)) if ctx.needs_input_grad[1] else None,
                grad_out.new_zeros((B, hv, 0, dv)) if ctx.needs_input_grad[2] else None,
                grad_out.new_zeros(g_shape) if ctx.needs_input_grad[3] else None,
                grad_out.new_zeros((B, hv, 0)) if ctx.needs_input_grad[4] else None,
                None,
            )
        qf, kf, u_pad, vmc_pad, bf, gc, tinv, qkd = ctx.saved_tensors
        BH, tp, dk = qf.shape
        dv = int(u_pad.shape[-1])
        n = tp // CHUNK
        pad_t = tp - T

        with torch.no_grad():
            go_raw = grad_out.reshape(BH, T, dv)
            go_pad = F.pad(go_raw, (0, 0, 0, pad_t)) if pad_t else go_raw
            qc = qf.unflatten(1, (n, CHUNK))
            kc = kf.unflatten(1, (n, CHUNK))
            uc = u_pad.unflatten(1, (n, CHUNK))
            vmc_c = vmc_pad.unflatten(1, (n, CHUNK))
            bc = bf.unflatten(1, (n, CHUNK))
            goc = go_pad.unflatten(1, (n, CHUNK))

            A = qf.new_zeros((BH, dk, dv))
            gq_list: list[torch.Tensor | None] = [None] * n
            gk_list: list[torch.Tensor | None] = [None] * n
            gv_list: list[torch.Tensor | None] = [None] * n
            gb_list: list[torch.Tensor | None] = [None] * n
            gdgc_list: list[torch.Tensor | None] = [None] * n

            if vec:
                leaf: int = ctx.vec_leaf
                HALF = CHUNK // 2
                gc_c = gc.unflatten(1, (n, CHUNK))
                qd, kd, cd = _decays_vec(gc)
                k_qd = kc * qd
                k_kd = kc * kd
                q_qd = qc * qd
                hku_list = [qf.new_zeros((BH, dk, dv))]
                for c in range(n - 1):
                    hku_list.append(cd[:, c, :, None] * hku_list[-1] + k_kd[:, c].mT @ uc[:, c])

                p_all = goc @ uc.mT
                qkd_t_go = qkd.mT @ goc
                q_qd_t_go = q_qd.mT @ goc
                if leaf >= CHUNK:
                    mid = 0.5 * (gc_c[..., :1, :] + gc_c[..., -1:, :])
                    e_pos = (gc_c - mid).exp()
                    e_neg = e_pos.reciprocal()
                    k_neg = kc * e_neg
                    q_pos = qc * e_pos
                    k_pos = kc * e_pos
                    p_tril = p_all.tril(0)
                    p_k = e_pos * (p_tril @ k_neg)
                    p_t_q = e_neg * (p_tril.mT @ q_pos)
                    ep2 = en2 = e_l = e_r = k_en2 = k_ep2 = k_el = k_er = None
                elif leaf == HALF:
                    gc_2 = gc_c.view(BH, n, 2, HALF, dk)
                    mid2 = 0.5 * (gc_2[..., :1, :] + gc_2[..., -1:, :])
                    ep2 = (gc_2 - mid2).exp()
                    en2 = ep2.reciprocal()
                    g_piv = gc_2[:, :, 0, -1:, :]
                    e_l = (g_piv - gc_2[:, :, 0]).exp()
                    e_r = (gc_2[:, :, 1] - g_piv).exp()
                    qc_2 = qc.view(BH, n, 2, HALF, dk)
                    kc_2 = kc.view(BH, n, 2, HALF, dk)
                    k_en2 = kc_2 * en2
                    k_ep2 = kc_2 * ep2
                    q_ep2 = qc_2 * ep2
                    k_el = kc_2[:, :, 0] * e_l
                    k_er = kc_2[:, :, 1] * e_r
                    q_er = qc_2[:, :, 1] * e_r
                    p_d = torch.stack((p_all[:, :, :HALF, :HALF].tril(0), p_all[:, :, HALF:, HALF:].tril(0)), dim=2)
                    p_10 = p_all[:, :, HALF:, :HALF]
                    pk_d = ep2 * (p_d @ k_en2)
                    pk_rl = e_r * (p_10 @ k_el)
                    p_k = torch.cat((pk_d[:, :, 0], pk_d[:, :, 1] + pk_rl), dim=2)
                    ptq_d = en2 * (p_d.mT @ q_ep2)
                    ptq_rl = e_l * (p_10.mT @ q_er)
                    p_t_q = torch.cat((ptq_d[:, :, 0] + ptq_rl, ptq_d[:, :, 1]), dim=2)
                    e_pos = e_neg = k_neg = k_pos = None
                else:
                    e_pos = e_neg = k_neg = k_pos = None
                    ep2 = en2 = e_l = e_r = k_en2 = k_ep2 = k_el = k_er = None
                    p_k = _vec_apply(p_all, kc, gc_c, strict=False, leaf=leaf)
                    p_t_q = _vec_apply_t(p_all, qc, gc_c, strict=False, leaf=leaf)

                for c in reversed(range(n)):
                    q_c, k_c, u_c, b_c = qc[:, c], kc[:, c], uc[:, c], bc[:, c]
                    qd_c, kd_c = qd[:, c], kd[:, c]
                    hku_c = hku_list[c]

                    rhs = qkd_t_go[:, c] + k_kd[:, c] @ A
                    gr = tinv[:, c].mT @ rhs
                    gbl = -b_c[..., None] * gr
                    pb_c = gbl @ u_c.mT
                    gq_c = p_k[:, c] + (goc[:, c] @ hku_c.mT) * qd_c
                    if leaf >= CHUNK:
                        assert e_pos is not None and e_neg is not None
                        assert k_neg is not None and k_pos is not None
                        pb_m = pb_c.tril(-1)
                        gkh_c = e_pos[:, c] * (pb_m @ k_neg[:, c]) + (gbl @ hku_c.mT) * qd_c
                        gkt_c = p_t_q[:, c] + e_neg[:, c] * (pb_m.mT @ k_pos[:, c]) + (u_c @ A.mT) * kd_c
                    elif leaf == HALF:
                        assert ep2 is not None and en2 is not None and e_l is not None and e_r is not None
                        assert k_en2 is not None and k_ep2 is not None and k_el is not None and k_er is not None
                        pb_d = torch.stack((pb_c[:, :HALF, :HALF].tril(-1), pb_c[:, HALF:, HALF:].tril(-1)), dim=1)
                        pb_10 = pb_c[:, HALF:, :HALF]
                        gkh_d = ep2[:, c] * (pb_d @ k_en2[:, c])
                        gkh_rl = e_r[:, c] * (pb_10 @ k_el[:, c])
                        gkh_c = torch.cat((gkh_d[:, 0], gkh_d[:, 1] + gkh_rl), dim=1) + (gbl @ hku_c.mT) * qd_c
                        gkt_d = en2[:, c] * (pb_d.mT @ k_ep2[:, c])
                        gkt_rl = e_l[:, c] * (pb_10.mT @ k_er[:, c])
                        gkt_c = p_t_q[:, c] + torch.cat((gkt_d[:, 0] + gkt_rl, gkt_d[:, 1]), dim=1) + (u_c @ A.mT) * kd_c
                    else:
                        gc_cc = gc_c[:, c]
                        gkh_c = _vec_apply(pb_c, k_c, gc_cc, strict=True, leaf=leaf) + (gbl @ hku_c.mT) * qd_c
                        gkt_c = (
                            p_t_q[:, c]
                            + _vec_apply_t(pb_c, k_c, gc_cc, strict=True, leaf=leaf)
                            + (u_c @ A.mT) * kd_c
                        )
                    gk_c = gkh_c + gkt_c
                    gdgc_c = gq_c * q_c + (gkh_c - gkt_c) * k_c
                    gv_c = b_c[..., None] * gr
                    gb_c = (gr * vmc_c[:, c]).sum(dim=-1)

                    gq_list[c] = gq_c
                    gk_list[c] = gk_c
                    gv_list[c] = gv_c
                    gb_list[c] = gb_c
                    gdgc_list[c] = gdgc_c

                    A = cd[:, c, :, None] * A + q_qd_t_go[:, c] + k_qd[:, c].mT @ gbl

                gdgc = torch.stack(cast(list[torch.Tensor], gdgc_list), dim=1).flatten(1, 2)[:, :T]
                gg = gdgc.flip(1).cumsum(dim=1).flip(1).view(B, hv, T, dk)
            else:
                dec, qd, kd, cd = _decays_local(gc)
                # Recompute chunk-start states hku transiently without allocating full [BH, n, dk, dv] D_chunk.
                k_qd = kc * qd[..., None]
                k_kd = kc * kd[..., None]
                q_qd = qc * qd[..., None]
                hku_list = [qf.new_zeros((BH, dk, dv))]
                for c in range(n - 1):
                    hku_list.append(cd[:, c, None, None] * hku_list[-1] + k_kd[:, c].mT @ uc[:, c])

                p_all = (goc @ uc.mT) * dec
                p_k = p_all @ kc
                p_t_q = p_all.mT @ qc
                qkd_t_go = qkd.mT @ goc
                q_qd_t_go = q_qd.mT @ goc
                go_qd = goc * qd[..., None]
                u_kd = uc * kd[..., None]
                dec_tril = dec.tril(-1)

                for c in reversed(range(n)):
                    q_c, k_c, u_c, b_c = qc[:, c], kc[:, c], uc[:, c], bc[:, c]
                    qd_c = qd[:, c, :, None]
                    hku_c = hku_list[c]

                    rhs = qkd_t_go[:, c] + k_kd[:, c] @ A
                    gr = tinv[:, c].mT @ rhs
                    gbl = -b_c[..., None] * gr
                    pb = (gbl @ u_c.mT) * dec_tril[:, c]
                    gq_c = p_k[:, c] + go_qd[:, c] @ hku_c.mT
                    gkh_c = pb @ k_c + (gbl * qd_c) @ hku_c.mT
                    gkt_c = p_t_q[:, c] + pb.mT @ k_c + u_kd[:, c] @ A.mT
                    gk_c = gkh_c + gkt_c
                    gdgc_c = (gq_c * q_c).sum(dim=-1) + ((gkh_c - gkt_c) * k_c).sum(dim=-1)
                    gv_c = b_c[..., None] * gr
                    gb_c = (gr * vmc_c[:, c]).sum(dim=-1)

                    gq_list[c] = gq_c
                    gk_list[c] = gk_c
                    gv_list[c] = gv_c
                    gb_list[c] = gb_c
                    gdgc_list[c] = gdgc_c

                    A = cd[:, c, None, None] * A + q_qd_t_go[:, c] + k_qd[:, c].mT @ gbl

                gdgc = torch.stack(cast(list[torch.Tensor], gdgc_list), dim=1).flatten(1, 2)[:, :T]
                gg = gdgc.flip(-1).cumsum(dim=-1).flip(-1).view(B, hv, T)

            gq = torch.stack(cast(list[torch.Tensor], gq_list), dim=1).flatten(1, 2)[:, :T].view(B, hv, T, dk)
            gk = torch.stack(cast(list[torch.Tensor], gk_list), dim=1).flatten(1, 2)[:, :T].view(B, hv, T, dk)
            gv = torch.stack(cast(list[torch.Tensor], gv_list), dim=1).flatten(1, 2)[:, :T].view(B, hv, T, dv)
            gb = torch.stack(cast(list[torch.Tensor], gb_list), dim=1).flatten(1, 2)[:, :T].view(B, hv, T)

        return (
            gq if ctx.needs_input_grad[0] else None,
            gk if ctx.needs_input_grad[1] else None,
            gv if ctx.needs_input_grad[2] else None,
            gg if ctx.needs_input_grad[3] else None,
            gb if ctx.needs_input_grad[4] else None,
            None,
        )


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

    mixed = _linear_work(xb, spec.w_qkv, None, work)
    conv_out = _causal_depthwise_conv_diff(mixed, spec.conv_w.to(work))
    qkv = relp_silu(conv_out, rules=rules)
    q0, k0, v = qkv.split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0 = q0.view(B, T, hk, dk)
    k0 = k0.view(B, T, hk, dk)
    v = v.view(B, T, hv, dv)

    ctrl_in = sxb if rules == "relp" else xb
    z_in = ctrl_in if spec.gate_act == "sigmoid" else xb
    z = _linear_work(z_in, spec.w_z, None, work).view(B, T, hv, dv)
    beta = spec.beta_scale * torch.sigmoid(_linear_work(ctrl_in, spec.w_b, None, work))
    g, _ = _delta_decay(
        _linear_work(ctrl_in, spec.w_a, None, work),
        spec.A_log,
        spec.dt_bias,
        hv=hv,
        dk=dk,
        vector_decay=spec.vector_decay,
        lower_bound=spec.decay_lower_bound,
        work=work,
    )

    qn = q0 * torch.rsqrt(q0.pow(2).sum(dim=-1, keepdim=True) + spec.eps)
    kn = k0 * torch.rsqrt(k0.pow(2).sum(dim=-1, keepdim=True) + spec.eps)
    if spec.B is not None:
        qn = torch.einsum("bthk,hke->bthe", qn, spec.B.to(work))
    q_rep = qn.repeat_interleave(rep, dim=2) * (dk**-0.5)
    k_rep = kn.repeat_interleave(rep, dim=2)

    if T == 0:
        o = v.new_zeros((B, 0, hv, dv))
    elif T > _DELTA_CHUNK_THRESHOLD and not _is_forward_ad_active(q_rep, k_rep, v, g, beta):
        o_h = cast(
            torch.Tensor,
            _ChunkedDeltaRuleFn.apply(
                q_rep.transpose(1, 2),
                k_rep.transpose(1, 2),
                v.transpose(1, 2),
                g.transpose(1, 2),
                beta.transpose(1, 2),
                spec.decay_lower_bound,
            ),
        )
        o = o_h.transpose(1, 2)
    else:
        state = q_rep.new_zeros(B, hv, dk, dv)
        outs: list[torch.Tensor] = []
        for t in range(T):
            decay_t = g[:, t].exp()[..., None] if spec.vector_decay else g[:, t].exp()[:, :, None, None]
            state = state * decay_t
            k_t, v_t, q_t = k_rep[:, t], v[:, t], q_rep[:, t]
            res = v_t - torch.einsum("bhkv,bhk->bhv", state, k_t)
            state = state + torch.einsum("bhk,bhv->bhkv", beta[:, t, :, None] * k_t, res)
            outs.append(torch.einsum("bhk,bhkv->bhv", q_t, state))
        o = torch.stack(outs, dim=1)

    o_eps = spec.eps if spec.out_norm is None else spec.out_norm.eps
    o_w = None if spec.out_norm is None else spec.out_norm.effective_weight(work)
    r = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + o_eps)
    on = o * r if o_w is None else o_w * o * r

    if spec.gate_act == "sigmoid":
        y = on * torch.sigmoid(z)
    else:
        sz = relp_silu(z, rules=rules)
        y = relp_half(on, sz, beta_a=HALF_RULE_BETA, beta_b=1.0, rules=rules)

    out = _linear_work(y.reshape(B, T, hv * dv), spec.w_out, None, work).to(xb.dtype)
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
    if spec.wu is None:
        h = relp_act(g, spec.act_name, rules=rules)
    else:
        u = _linear_work(x, spec.wu, spec.bu, work)
        h = _relp_gated_half(g, u, spec.act_name, work, rules)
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
    BT = B * T
    work = promote_work_dtype(xb.dtype)
    xf = xb.reshape(BT, D).to(work)
    sxf = (sxb if rules == "relp" else xb).reshape(BT, D).to(work)

    logits = _linear_work(sxf, spec.router_w, spec.router_b, work)
    probs = torch.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, k=spec.top_k, dim=-1)
    if spec.norm_topk_prob:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    if BT == 0:
        out = xf.sum(dim=-1, keepdim=True).expand(0, D)
    else:
        E = spec.num_experts
        k = spec.top_k
        flat_idx = top_idx.reshape(-1)
        order = torch.argsort(flat_idx, stable=True)
        pos_ord = order // k
        x_ord = xf.index_select(0, pos_ord)
        w_ord = top_w.reshape(-1).index_select(0, order)
        fw_ad = _is_forward_ad_active(x_ord, w_ord, spec.gate_up_proj, spec.down_proj)
        can_promote_gmm = (
            not fw_ad
            and not xf.is_cuda
            and spec.gate_up_proj.dtype in (torch.bfloat16, torch.float16)
            and spec.gate_up_proj.dtype == spec.down_proj.dtype
            and (spec.gate_up_proj.numel() + spec.down_proj.numel()) <= 64_000_000
            and _grouped_mm_compatible(xf, spec.gate_up_proj, spec.down_proj)
        )
        use_gmm_native = (
            not fw_ad
            and spec.gate_up_proj.dtype == work
            and spec.down_proj.dtype == work
            and _grouped_mm_compatible(xf, spec.gate_up_proj, spec.down_proj)
        )
        if use_gmm_native or can_promote_gmm:
            gmm_work: torch.dtype | tuple[torch.dtype, torch.dtype] = work if use_gmm_native else (work, work)
            counts_t = torch.zeros(E, device=flat_idx.device, dtype=torch.int32)
            counts_t.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))
            offs = counts_t.cumsum(0, dtype=torch.int32)
            gu = cast(torch.Tensor, _GroupedLinearWorkFn.apply(x_ord, spec.gate_up_proj, offs, gmm_work))
            gate, up = gu.chunk(2, dim=-1)
            h = _relp_gated_half(gate, up, spec.act_name, work, rules)
            eo = cast(torch.Tensor, _GroupedLinearWorkFn.apply(h, spec.down_proj, offs, gmm_work))
            out = eo.new_zeros((BT, D)).index_add(0, pos_ord, eo * w_ord[:, None])
        else:
            counts_t = torch.zeros(E, device=flat_idx.device, dtype=torch.int32)
            counts_t.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))
            counts: list[int] = counts_t.tolist()
            active: list[tuple[int, int, int]] = []
            gu_parts: list[torch.Tensor] = []
            start = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                end = start + cnt
                gu_parts.append(_linear_work(x_ord[start:end], spec.gate_up_proj[e], None, work))
                active.append((e, start, end))
                start = end
            gu = torch.cat(gu_parts, dim=0)
            gate, up = gu.chunk(2, dim=-1)
            h = _relp_gated_half(gate, up, spec.act_name, work, rules)
            eo_parts = [_linear_work(h[s:e_end], spec.down_proj[e], None, work) for e, s, e_end in active]
            eo_all = torch.cat(eo_parts, dim=0)
            out = eo_all.new_zeros((BT, D)).index_add(0, pos_ord, eo_all * w_ord[:, None])

    if spec.shared_expert is not None:
        sh = relp_swiglu(xf, spec.shared_expert, rules=rules)
        if spec.shared_expert_gate_w is not None:
            sh = torch.sigmoid(_linear_work(sxf, spec.shared_expert_gate_w, None, work)) * sh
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
    spec_dev: torch.device | None = None
    if spec.embed_weight is not None:
        spec_dev = spec.embed_weight.device
    else:
        for blk in spec.blocks:
            if isinstance(blk.mixer, AttentionSpec):
                spec_dev = blk.mixer.wo.device
                break
            if isinstance(blk.mixer, DeltaNetSpec):
                spec_dev = blk.mixer.w_qkv.device
                break
            if isinstance(blk.mlp, DenseMLPSpec):
                spec_dev = blk.mlp.wd.device
                break
            if isinstance(blk.mlp, MoESpec):
                spec_dev = blk.mlp.gate_up_proj.device
                break

    embeds_in = is_embeds or inputs.is_floating_point()
    if embeds_in:
        unbatched = inputs.ndim == 2
        h = inputs.unsqueeze(0) if unbatched else inputs
        if spec_dev is not None and h.device != spec_dev:
            h = h.to(device=spec_dev)
    else:
        if spec.embed_weight is None:
            raise ValueError("StackSpec.embed_weight is required when passing token IDs")
        unbatched = inputs.ndim == 1
        ids = (inputs.unsqueeze(0) if unbatched else inputs).to(device=spec.embed_weight.device, dtype=torch.long)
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

    is_bar = (
        spec.routing_block_size > 0
        or spec.readout_router is not None
        or any(
            b.opens_cell or b.closes_cell or b.attn_router is not None or b.mlp_router is not None
            for b in spec.blocks
        )
    )
    bank: list[torch.Tensor] = [h] if is_bar else []
    partial: torch.Tensor | None = None

    both_mask: torch.Tensor | None = None
    if block is not None:
        blk = block.unsqueeze(0) if block.ndim == 1 else block
        blk = blk[:, :T].to(device=h.device, dtype=torch.bool)
        both_mask = blk[:, None, :, None] & blk[:, None, None, :]  # [B, 1, T, T]

    t_idx: torch.Tensor | None = None
    s_idx: torch.Tensor | None = None
    causal_base: torch.Tensor | None = None
    mask_cache: dict[tuple[bool, int | None], torch.Tensor] = {}
    rope_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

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
            if isinstance(blk_spec.mixer, DeltaNetSpec):
                scores_x1 = (
                    relp_norm(h_a, blk_spec.n1, rules="standard") if (rules == "relp" and blk_spec.n1 is not None) else x1
                )
                a = relp_deltanet(x1, blk_spec.mixer, scores_x=scores_x1, rules=rules)
            else:
                at = blk_spec.mixer
                need_scores_x1 = (
                    rules == "relp"
                    and blk_spec.n1 is not None
                    and (at.q_norm is None or at.k_norm is None or at.is_gated)
                )
                scores_x1 = relp_norm(h_a, blk_spec.n1, rules="standard") if need_scores_x1 else x1
                mask: torch.Tensor | None = None
                if at.sliding_window is not None or both_mask is not None:
                    mkey = (at.causal, at.sliding_window)
                    mask = mask_cache.get(mkey)
                    if mask is None:
                        if t_idx is None or s_idx is None or causal_base is None:
                            t_idx = torch.arange(T, device=h.device)[:, None]
                            s_idx = torch.arange(T, device=h.device)[None, :]
                            causal_base = s_idx <= t_idx
                        if both_mask is not None:
                            vis = (
                                causal_base.unsqueeze(0).unsqueeze(0).expand(B, 1, T, T)
                                if at.causal
                                else torch.ones((B, 1, T, T), device=h.device, dtype=torch.bool)
                            )
                            vis = vis | both_mask
                        else:
                            vis = (
                                causal_base.unsqueeze(0).unsqueeze(0)
                                if at.causal
                                else torch.ones((1, 1, T, T), device=h.device, dtype=torch.bool)
                            )
                        if at.sliding_window is not None:
                            vis = vis & (s_idx > t_idx - at.sliding_window)
                        mask_cache[mkey] = vis
                        mask = vis
                cos_at: torch.Tensor | None = None
                sin_at: torch.Tensor | None = None
                if at.rope_tables is None and at.rotary_fn is not None:
                    rkey = (id(at.rotary_fn), at.head_dim)
                    cached_rope = rope_cache.get(rkey)
                    if cached_rope is None:
                        cached_rope = _resolve_rope(at, x1, T, None, None, work)
                        rope_cache[rkey] = cached_rope
                    cos_at, sin_at = cached_rope
                a = relp_attention(x1, at, scores_x=scores_x1, cos=cos_at, sin=sin_at, mask=mask, rules=rules)
            if blk_spec.post1 is not None:
                a = relp_norm(a, blk_spec.post1, rules=rules)
            if isinstance(blk_spec.attn_gain, torch.Tensor):
                a = a * blk_spec.attn_gain.to(device=a.device, dtype=a.dtype)
            elif blk_spec.attn_gain != 1.0:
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
            if isinstance(blk_spec.mlp_gain, torch.Tensor):
                z = z * blk_spec.mlp_gain.to(device=z.device, dtype=z.dtype)
            elif blk_spec.mlp_gain != 1.0:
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
        logits = _linear_work(hf, spec.unembed_weight, None, work)
        if spec.unembed_scale != 1.0:
            logits = logits * spec.unembed_scale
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
