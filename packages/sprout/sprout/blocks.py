"""Canonical building blocks for bTGA, bGDN, bKDA, Block Attention Residuals (BAR), and SwiGLU.

Provides ``RMSNorm``, ``HeadRMSNorm``, ``BlockRouter``, ``BTGAAttention``, ``BGDNMixer``,
``BKDAMixer``, and ``SwiGLUMLP``. Per-head bilinear QK routing matrices ``qk_bilinear`` are
stored as a single 3D ``nn.Parameter`` of shape ``[n_heads, head_dim, head_dim]`` (initialized
to per-head identity) so both Hugging Face checkpoints and ``NorMuonH`` per-head Hyperball
spheres work without stack/unstack overhead.
"""

from __future__ import annotations

import functools
import math
import types
from typing import Any, Literal, cast, overload

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as _nn_module

from ._device import (
    clone_if_inference as _clone_if_inference,
    disable_autocast as _disable_autocast,
    is_functorch_or_forward_ad as _is_functorch_or_forward_ad,
    work_dtype,
)
from .gdn_ops import (
    causal_depthwise_conv,
    causal_mask,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    l2norm,
    should_use_fla_gdn,
)
from .kda_ops import (
    _validate_lower_bound,
    kda_decay,
    kda_recurrence,
    should_use_fla_kda,
)

DECAY_STEP_RANGE: tuple[float, float] = (1e-3, 1e-1)
_FUSE_LINEAR_MAX_DIM: int = 128
_STACKED_ROUTER_MAX_ELEMENTS: int = 512 * 1024
_STACKED_ROUTER_MPS_MAX_ELEMENTS: int = 2 * 1024 * 1024


def _has_global_hooks() -> bool:
    return bool(
        _nn_module._global_forward_hooks
        or _nn_module._global_forward_pre_hooks
        or _nn_module._global_backward_hooks
        or _nn_module._global_backward_pre_hooks
    )


def _has_pre_hooks(mod: nn.Module) -> bool:
    return bool(mod._forward_pre_hooks or _nn_module._global_forward_pre_hooks)


def _module_has_hooks(mod: nn.Module) -> bool:
    return _has_global_hooks() or bool(
        mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or mod._backward_pre_hooks
    )


def _can_fuse_linears(*mods: nn.Module) -> bool:
    if _has_global_hooks():
        return False
    for mod in mods:
        if (
            type(mod) is not nn.Linear
            or mod.bias is not None
            or mod._forward_hooks
            or mod._forward_pre_hooks
            or mod._backward_hooks
            or mod._backward_pre_hooks
        ):
            return False
    return True


def _can_fuse_conv1d(*mods: nn.Module) -> bool:
    if _has_global_hooks():
        return False
    for mod in mods:
        if (
            type(mod) is not nn.Conv1d
            or mod.bias is not None
            or mod._forward_hooks
            or mod._forward_pre_hooks
            or mod._backward_hooks
            or mod._backward_pre_hooks
        ):
            return False
    return True


@torch.no_grad()
def init_gdn_decay_parameters(
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    decay_step_range: tuple[float, float] = DECAY_STEP_RANGE,
) -> None:
    """Initialize GDN decay parameters ``A_log`` and ``dt_bias`` in-place.

    Samples ``A = exp(A_log) ~ Uniform(1, 16)`` and ``softplus(dt_bias) ~ LogUniform(low, high)``.
    """
    if A_log.is_meta or dt_bias.is_meta:
        return
    A_log.copy_(torch.empty_like(A_log).uniform_(1.0, 16.0).log())
    low, high = decay_step_range
    dt = torch.empty_like(dt_bias).uniform_(math.log(low), math.log(high)).exp()
    dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))


@torch.no_grad()
def init_kda_decay_parameters(
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    decay_step_range: tuple[float, float] = DECAY_STEP_RANGE,
    safe_gate: bool = False,
) -> None:
    """Initialize KDA decay parameters ``A_log`` (``[H_v]``) and ``dt_bias`` (``[H_v * D_k]``).

    When ``safe_gate=False`` (default), uses the standard GDN/KDA initialization
    (``exp(A_log) ~ Uniform(1, 16)``, ``softplus(dt_bias) ~ LogUniform(low, high)``).
    When ``safe_gate=True``, zeroes ``A_log`` to match FLA's lower-bounded KDA gate.
    """
    if A_log.is_meta or dt_bias.is_meta:
        return
    if safe_gate:
        A_log.zero_()
    else:
        A_log.copy_(torch.empty_like(A_log).uniform_(1.0, 16.0).log())
    low, high = decay_step_range
    dt = torch.empty_like(dt_bias).uniform_(math.log(low), math.log(high)).exp()
    dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))


class RMSNorm(nn.Module):
    """RMS normalization computed in at least FP32 with optional learned gain."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight: nn.Parameter | None = (
            nn.Parameter(torch.ones(dim)) if elementwise_affine else None
        )

    @property
    def variance_epsilon(self) -> float:
        return self.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is None:
            return F.rms_norm(x, (self.dim,), None, self.eps)
        if self.weight.dtype == x.dtype:
            if x.device.type == "mps" and _is_functorch_or_forward_ad(x, self.weight):
                return F.rms_norm(x, (self.dim,), None, self.eps) * self.weight
            return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        w_dt = work_dtype(x.dtype)
        if x.device.type == "mps" and _is_functorch_or_forward_ad(x, self.weight):
            return (F.rms_norm(x.to(w_dt), (self.dim,), None, self.eps) * self.weight.to(w_dt)).to(
                x.dtype
            )
        return F.rms_norm(x.to(w_dt), (self.dim,), self.weight.to(w_dt), self.eps).to(x.dtype)


class HeadRMSNorm(nn.Module):
    """Per-head learned RMSNorm with weight ``[num_heads, head_dim]`` on ``[..., num_heads, head_dim]``."""

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))

    @property
    def variance_epsilon(self) -> float:
        return self.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.dtype == x.dtype:
            return F.rms_norm(x, (self.head_dim,), None, self.eps) * self.weight
        w_dt = work_dtype(x.dtype)
        y = F.rms_norm(x.to(w_dt), (self.head_dim,), None, self.eps)
        return (y * self.weight.to(w_dt)).to(x.dtype)


def compute_router_inv_rms(s: torch.Tensor, eps: float) -> torch.Tensor:
    """Precompute detached work-dtype inverse RMS ``[...,]`` for BAR bank caching."""
    w_dt = work_dtype(s.dtype)
    sw = s.detach()
    if sw.dtype != w_dt:
        sw = sw.to(w_dt)
    return torch.rsqrt(sw.square().mean(dim=-1) + eps)


def should_cache_router_inv_rms(x: torch.Tensor, max_sources: int) -> bool:
    """Whether precomputing per-bank ``inv_rms`` avoids redundant norms in :class:`BlockRouter`."""
    if _is_functorch_or_forward_ad(x):
        return False
    if x.ndim >= 2 and x.shape[-2] == 1:
        return False
    if x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        return False
    if (
        torch.is_grad_enabled()
        and x.dtype == work_dtype(x.dtype)
        and x.numel() * max_sources <= _STACKED_ROUTER_MAX_ELEMENTS
    ):
        return False
    return True


def _route_impl_stacked(
    qw: torch.Tensor,
    bw: torch.Tensor,
    eps: float,
    sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
    source_inv_rms: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = sources[0].dtype
    w_dt = qw.dtype
    with _disable_autocast(sources[0].device):
        s_stack = torch.stack(sources, dim=0)
        sw = s_stack if s_stack.dtype == w_dt else s_stack.to(w_dt)
        dots = torch.matmul(sw, qw)
        if source_inv_rms is not None and all(r is not None for r in source_inv_rms):
            inv_rms = torch.stack(cast(list[torch.Tensor], list(source_inv_rms)), dim=0)
        else:
            inv_rms = torch.rsqrt(sw.square().mean(dim=-1) + eps)
        if len(sources) == 2:
            w1 = torch.sigmoid(dots[1] * inv_rms[1] - dots[0] * inv_rms[0] + (bw[1] - bw[0]))
            routed = (
                sources[0].to(w_dt) + w1.unsqueeze(-1) * (sources[1].to(w_dt) - sources[0].to(w_dt))
            ).to(dt)
            weights = torch.stack((1.0 - w1, w1), dim=0)
            return routed, weights
        lead_ndim = s_stack.ndim - 2
        logits = dots * inv_rms + bw.view((len(sources),) + (1,) * lead_ndim)
        weights = logits.softmax(dim=0)
        routed = (weights.unsqueeze(-1) * sw).sum(dim=0).to(dt)
        return routed, weights


def _route_impl_cached(
    qw: torch.Tensor,
    bw: torch.Tensor,
    eps: float,
    sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
    source_inv_rms: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = sources[0].dtype
    w_dt = qw.dtype
    with _disable_autocast(sources[0].device):
        if len(sources) == 2:
            s0, s1 = sources[0], sources[1]
            s0_w = s0 if s0.dtype == w_dt else s0.to(w_dt)
            s1_w = s1 if s1.dtype == w_dt else s1.to(w_dt)
            r0 = source_inv_rms[0]
            r1 = source_inv_rms[1]
            inv0 = torch.rsqrt(s0_w.square().mean(dim=-1) + eps) if r0 is None else r0
            inv1 = torch.rsqrt(s1_w.square().mean(dim=-1) + eps) if r1 is None else r1
            l0 = torch.matmul(s0_w, qw) * inv0
            l1 = torch.matmul(s1_w, qw) * inv1
            w1 = torch.sigmoid(l1 - l0 + (bw[1] - bw[0]))
            routed = s0 + w1.to(dt).unsqueeze(-1) * (s1 - s0)
            weights = torch.stack((1.0 - w1, w1), dim=0)
            return routed, weights

        logits: list[torch.Tensor] = []
        for i, s in enumerate(sources):
            sw = s if s.dtype == w_dt else s.to(w_dt)
            dots = torch.matmul(sw, qw)
            ri = source_inv_rms[i]
            inv_rms = torch.rsqrt(sw.square().mean(dim=-1) + eps) if ri is None else ri
            logits.append(dots * inv_rms + bw[i])
        weights = torch.stack(logits, dim=0).softmax(dim=0)
        routed = weights[0].to(dt).unsqueeze(-1) * sources[0]
        for i in range(1, len(sources)):
            routed = routed + weights[i].to(dt).unsqueeze(-1) * sources[i]
        return routed, weights


def _route_impl(
    qw: torch.Tensor,
    bw: torch.Tensor,
    eps: float,
    *sources: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = sources[0].dtype
    w_dt = qw.dtype
    with _disable_autocast(sources[0].device):
        if len(sources) == 2:
            s0, s1 = sources[0], sources[1]
            s0_w = s0 if s0.dtype == w_dt else s0.to(w_dt)
            s1_w = s1 if s1.dtype == w_dt else s1.to(w_dt)
            l0 = torch.matmul(s0_w, qw) * torch.rsqrt(s0_w.square().mean(dim=-1) + eps)
            l1 = torch.matmul(s1_w, qw) * torch.rsqrt(s1_w.square().mean(dim=-1) + eps)
            w1 = torch.sigmoid(l1 - l0 + (bw[1] - bw[0]))
            routed = s0 + w1.to(dt).unsqueeze(-1) * (s1 - s0)
            weights = torch.stack((1.0 - w1, w1), dim=0)
            return routed, weights

        logits: list[torch.Tensor] = []
        for i, s in enumerate(sources):
            sw = s if s.dtype == w_dt else s.to(w_dt)
            dots = torch.matmul(sw, qw)
            inv_rms = torch.rsqrt(sw.square().mean(dim=-1) + eps)
            logits.append(dots * inv_rms + bw[i])
        weights = torch.stack(logits, dim=0).softmax(dim=0)
        routed = weights[0].to(dt).unsqueeze(-1) * sources[0]
        for i in range(1, len(sources)):
            routed = routed + weights[i].to(dt).unsqueeze(-1) * sources[i]
        return routed, weights


@functools.cache
def _route_cuda_for(n_sources: int) -> Any:
    # Distinct __code__ object per arity so Dynamo gives each source count its own frame cache.
    code = _route_impl.__code__.replace(co_name=f"_route_{n_sources}")
    fn = types.FunctionType(code, _route_impl.__globals__, f"_route_{n_sources}")
    return torch.compile(fn, dynamic=True)


def _block_router_fwd_core(
    ctx: Any,
    query: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
    sources: tuple[torch.Tensor, ...],
    cached_inv_rms: tuple[torch.Tensor | None, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_sources = len(sources)
    dt = sources[0].dtype
    dev = sources[0].device
    lead_shape = sources[0].shape[:-1]
    w_dt = work_dtype(dt)
    with _disable_autocast(dev):
        qw = query if query.dtype == w_dt else query.to(w_dt)
        bw = None if bias is None else (bias if bias.dtype == w_dt else bias.to(w_dt))

        dots = torch.empty((n_sources, *lead_shape), dtype=w_dt, device=dev)
        inv_rms = torch.empty((n_sources, *lead_shape), dtype=w_dt, device=dev)
        for i, s in enumerate(sources):
            sw = s if s.dtype == w_dt else s.to(w_dt)
            dots[i] = torch.matmul(sw, qw)
            ri = None if cached_inv_rms is None else cached_inv_rms[i]
            inv_rms[i] = torch.rsqrt(sw.square().mean(dim=-1) + eps) if ri is None else ri

        if n_sources == 2:
            diff = dots[1] * inv_rms[1] - dots[0] * inv_rms[0]
            if bw is not None:
                diff = diff + (bw[1] - bw[0])
            w1 = torch.sigmoid(diff)
            weights = torch.stack((1.0 - w1, w1), dim=0)
            routed = sources[0] + w1.to(dt).unsqueeze(-1) * (sources[1] - sources[0])
        else:
            logits = dots * inv_rms
            if bw is not None:
                logits = logits + bw.view((n_sources,) + (1,) * len(lead_shape))
            weights = logits.softmax(dim=0)
            routed = weights[0].to(dt).unsqueeze(-1) * sources[0]
            for i in range(1, n_sources):
                routed.addcmul_(weights[i].to(dt).unsqueeze(-1), sources[i])

    ctx.work_dtype = w_dt
    ctx.eps = eps
    ctx.has_bias = bias is not None
    ctx.bias_dtype = None if bias is None else bias.dtype
    bias_save = query.new_empty(0) if bias is None else _clone_if_inference(bias)
    ctx.save_for_backward(
        _clone_if_inference(query),
        bias_save,
        dots,
        inv_rms,
        weights,
        *(_clone_if_inference(s) for s in sources),
    )
    return routed, weights


def _block_router_bwd_core(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_weights: torch.Tensor | None,
    src_offset: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor | None]]:
    saved: tuple[torch.Tensor, ...] = ctx.saved_tensors
    query, bias_saved, dots, inv_rms, weights = (
        saved[0],
        saved[1],
        saved[2],
        saved[3],
        saved[4],
    )
    bias = bias_saved if ctx.has_bias else None
    sources = saved[5:]
    n_sources = len(sources)
    if grad_out is None and grad_weights is None:
        return None, None, [None] * n_sources

    w_dt: torch.dtype = ctx.work_dtype
    dev = sources[0].device

    if torch.is_grad_enabled():
        with _disable_autocast(dev):
            qw = query if query.dtype == w_dt else query.to(w_dt)
            bw = (
                torch.zeros(n_sources, dtype=w_dt, device=dev)
                if bias is None
                else (bias if bias.dtype == w_dt else bias.to(w_dt))
            )
            r_re, w_re = _route_impl(qw, bw, ctx.eps, *sources)
        outs: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        if grad_out is not None:
            outs.append(r_re)
            grads.append(grad_out)
        if grad_weights is not None:
            outs.append(w_re)
            grads.append(grad_weights)
        all_inputs: list[torch.Tensor | None] = [query, bias, *sources]
        need_flags = [
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            *(ctx.needs_input_grad[src_offset + i] for i in range(n_sources)),
        ]
        req_inputs: list[torch.Tensor] = []
        req_slots: list[int] = []
        for idx_in, (t_in, need_flag) in enumerate(zip(all_inputs, need_flags)):
            if t_in is not None and need_flag:
                req_inputs.append(t_in)
                req_slots.append(idx_in)
        res_grads: list[torch.Tensor | None] = [None] * (2 + n_sources)
        if req_inputs and outs:
            computed = torch.autograd.grad(
                outs, req_inputs, grads, create_graph=True, allow_unused=True
            )
            for slot, g_val in zip(req_slots, computed):
                res_grads[slot] = g_val
        return res_grads[0], res_grads[1], res_grads[2:]

    with _disable_autocast(dev):
        d_model = sources[0].shape[-1]
        qw = query if query.dtype == w_dt else query.to(w_dt)
        g_rw = (
            None
            if grad_out is None
            else (grad_out if grad_out.dtype == w_dt else grad_out.to(w_dt))
        )
        g_ww = (
            None
            if grad_weights is None
            else (grad_weights if grad_weights.dtype == w_dt else grad_weights.to(w_dt))
        )

        if g_rw is not None:
            dw = torch.empty_like(weights)
            for i, s in enumerate(sources):
                sw = s if s.dtype == w_dt else s.to(w_dt)
                dw[i] = (g_rw * sw).sum(dim=-1)
            if g_ww is not None:
                dw.add_(g_ww)
        else:
            assert g_ww is not None
            dw = g_ww

        dot_w_dw = (weights * dw).sum(dim=0, keepdim=True)
        d_logits = weights * (dw - dot_w_dw)

        bias_dtype: torch.dtype | None = ctx.bias_dtype
        d_bias: torch.Tensor | None
        if bias_dtype is not None and ctx.needs_input_grad[1]:
            reduce_dims = tuple(range(1, d_logits.ndim))
            d_bias_w = d_logits.sum(dim=reduce_dims) if reduce_dims else d_logits
            d_bias = d_bias_w if d_bias_w.dtype == bias_dtype else d_bias_w.to(bias_dtype)
        else:
            d_bias = None

        need_dq: bool = ctx.needs_input_grad[0]
        d_query_w = torch.zeros_like(qw) if need_dq else None
        d_sources: list[torch.Tensor | None] = []
        inv_d = 1.0 / d_model
        for i, s in enumerate(sources):
            need_ds: bool = ctx.needs_input_grad[src_offset + i]
            if not need_dq and not need_ds:
                d_sources.append(None)
                continue
            sw = s if s.dtype == w_dt else s.to(w_dt)
            inv_rms_i = inv_rms[i]
            c_i = d_logits[i] * inv_rms_i
            if d_query_w is not None:
                d_query_w.add_(torch.matmul(c_i.reshape(-1), sw.reshape(-1, d_model)))
            if need_ds:
                alpha_i = -(c_i * dots[i] * (inv_rms_i * inv_rms_i) * inv_d)
                ds_w = sw * alpha_i.unsqueeze(-1)
                ds_w.addcmul_(c_i.unsqueeze(-1), qw)
                if g_rw is not None:
                    ds_w.addcmul_(weights[i].unsqueeze(-1), g_rw)
                d_sources.append(ds_w if ds_w.dtype == s.dtype else ds_w.to(s.dtype))
            else:
                d_sources.append(None)

        d_query: torch.Tensor | None
        if d_query_w is not None:
            d_query = d_query_w if d_query_w.dtype == query.dtype else d_query_w.to(query.dtype)
        else:
            d_query = None
    return d_query, d_bias, d_sources


class _BlockRouterFn(torch.autograd.Function):
    """Memory-efficient autograd path for :class:`BlockRouter`.

    Saves only the original native-dtype ``sources`` (zero extra ``[B, T, d]`` bytes since the
    BAR bank already holds them), ``query``, and ``[n_sources, ...]`` work-dtype
    ``(dots, inv_rms, weights)`` instead of retaining ``n_sources`` FP32 ``[B, T, d]`` copies.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        query: torch.Tensor,
        bias: torch.Tensor | None,
        eps: float,
        *sources: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _block_router_fwd_core(ctx, query, bias, eps, sources, None)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor | None,
        grad_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        d_query, d_bias, d_sources = _block_router_bwd_core(ctx, grad_out, grad_weights, 3)
        return (d_query, d_bias, None, *d_sources)


class _BlockRouterCachedFn(torch.autograd.Function):
    """Variant of :class:`_BlockRouterFn` accepting detached precomputed bank ``inv_rms``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        query: torch.Tensor,
        bias: torch.Tensor | None,
        eps: float,
        n_sources: int,
        *sources_and_inv_rms: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sources = cast(tuple[torch.Tensor, ...], sources_and_inv_rms[:n_sources])
        cached_inv_rms = sources_and_inv_rms[n_sources:]
        ctx.n_sources = n_sources
        return _block_router_fwd_core(ctx, query, bias, eps, sources, cached_inv_rms)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor | None,
        grad_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        d_query, d_bias, d_sources = _block_router_bwd_core(ctx, grad_out, grad_weights, 4)
        return (d_query, d_bias, None, None, *d_sources, *((None,) * ctx.n_sources))


class BlockRouter(nn.Module):
    """Single-head Block Attention Residuals (BAR) router.

    Scores RMS-normalized bank sources with a learned query vector and static per-source bias,
    then mixes the unnormalized sources with the resulting softmax weights. Uses a fused sigmoid
    fast path when ``n_sources == 2`` and an arity-keyed compiled CUDA inference path without
    materializing ``[N, B, T, d]`` stacked tensors.
    """

    def __init__(
        self,
        d_model: int,
        n_sources: int,
        *,
        eps: float = 1e-6,
        default_return_weights: bool = False,
    ) -> None:
        super().__init__()
        if n_sources < 2:
            raise ValueError(f"BlockRouter needs at least 2 sources, got {n_sources}")
        self.d_model = d_model
        self.n_sources = n_sources
        self.eps = eps
        self.default_return_weights = default_return_weights
        self.query = nn.Parameter(torch.zeros(d_model))
        self.bias = nn.Parameter(torch.zeros(n_sources))

    @overload
    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: Literal[False],
        source_inv_rms: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: Literal[True],
        source_inv_rms: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: None = None,
        source_inv_rms: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
    ) -> Any: ...

    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: bool | None = None,
        source_inv_rms: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if len(sources) != self.n_sources:
            raise ValueError(f"BlockRouter expected {self.n_sources} sources, got {len(sources)}")
        if source_inv_rms is not None and len(source_inv_rms) != self.n_sources:
            raise ValueError(
                f"BlockRouter expected {self.n_sources} source_inv_rms entries, got {len(source_inv_rms)}"
            )
        if source_inv_rms is not None and _has_pre_hooks(self):
            source_inv_rms = None
        want_weights = self.default_return_weights if return_weights is None else return_weights
        s0 = sources[0]
        if _is_functorch_or_forward_ad(self.query, self.bias, *sources):
            w_dt = work_dtype(s0.dtype)
            qw = self.query if self.query.dtype == w_dt else self.query.to(w_dt)
            bw = self.bias if self.bias.dtype == w_dt else self.bias.to(w_dt)
            out, weights = _route_impl(qw, bw, self.eps, *sources)
        elif (
            s0.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            w_dt = work_dtype(s0.dtype)
            qw = self.query if self.query.dtype == w_dt else self.query.to(w_dt)
            bw = self.bias if self.bias.dtype == w_dt else self.bias.to(w_dt)
            out, weights = _route_cuda_for(self.n_sources)(qw, bw, self.eps, *sources)
        elif torch.is_grad_enabled():
            w_dt = work_dtype(s0.dtype)
            total_els = s0.numel() * self.n_sources
            if (s0.dtype == w_dt and total_els <= _STACKED_ROUTER_MAX_ELEMENTS) or (
                s0.device.type == "mps" and total_els <= _STACKED_ROUTER_MPS_MAX_ELEMENTS
            ):
                qw = self.query if self.query.dtype == w_dt else self.query.to(w_dt)
                bw = self.bias if self.bias.dtype == w_dt else self.bias.to(w_dt)
                out, weights = _route_impl_stacked(qw, bw, self.eps, sources, None)
            elif source_inv_rms is not None:
                out, weights = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    _BlockRouterCachedFn.apply(
                        self.query,
                        self.bias,
                        self.eps,
                        self.n_sources,
                        *sources,
                        *source_inv_rms,
                    ),
                )
            else:
                out, weights = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    _BlockRouterFn.apply(self.query, self.bias, self.eps, *sources),
                )
        else:
            w_dt = work_dtype(s0.dtype)
            qw = self.query if self.query.dtype == w_dt else self.query.to(w_dt)
            bw = self.bias if self.bias.dtype == w_dt else self.bias.to(w_dt)
            lead_numel = s0.numel() // max(1, s0.shape[-1])
            total_els = s0.numel() * self.n_sources
            if (s0.ndim >= 2 and s0.shape[-2] == 1 and lead_numel <= 64) or (
                s0.device.type == "mps" and total_els <= _STACKED_ROUTER_MPS_MAX_ELEMENTS
            ):
                out, weights = _route_impl_stacked(qw, bw, self.eps, sources, source_inv_rms)
            elif source_inv_rms is not None:
                out, weights = _route_impl_cached(qw, bw, self.eps, sources, source_inv_rms)
            else:
                out, weights = _route_impl(qw, bw, self.eps, *sources)
        if not want_weights:
            return out
        return out, weights


class BTGAAttention(nn.Module):
    """Bilinear Triply Gated Attention (bTGA).

    Queries and keys pass through SiLU (optional) and per-head RMSNorm (with learned per-head gain
    on Q and weightless RMSNorm on K). An optional per-head bilinear routing matrix
    ``qk_bilinear`` of shape ``[n_heads, head_dim, head_dim]`` right-multiplies normalized queries
    (``q_h @ B_h``) before scaled dot-product attention, and a per-channel sigmoid output gate
    multiplies the attention output before ``o_proj``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        *,
        head_dim: int | None = None,
        causal: bool = False,
        qk_silu: bool = True,
        use_bilinear: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        if n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {n_heads}")
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            head_dim = d_model // n_heads
        self.head_dim = head_dim
        self.q_dim = n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.kv_repeat = self.n_heads // self.n_kv_heads
        self.causal = causal
        self.qk_silu = qk_silu
        self.use_bilinear = use_bilinear
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, self.q_dim, bias=False)
        self.q_norm = HeadRMSNorm(n_heads, self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps, elementwise_affine=False)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_dim).unsqueeze(0).expand(n_heads, -1, -1).clone()
            )
            if use_bilinear
            else None
        )

    def _route_q(self, q: torch.Tensor) -> torch.Tensor:
        """Apply per-head bilinear routing ``q_h @ B_h`` on ``[B, T_q, H, D_h]``."""
        if self.qk_bilinear is None:
            return q
        w_dt = work_dtype(q.dtype)
        b_mat = self.qk_bilinear.to(w_dt)
        return torch.matmul(q.to(w_dt).transpose(1, 2), b_mat).transpose(1, 2).to(q.dtype)

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[False] = False, last_only: bool = False
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[True], last_only: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: bool = False,
        last_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if last_only and return_cache:
            raise ValueError("last_only=True is not supported together with return_cache=True")
        B, T, _ = x.shape
        H, H_kv, D_h = self.n_heads, self.n_kv_heads, self.head_dim
        kv_dim = self.kv_dim
        w_dt = work_dtype(x.dtype)

        if T == 0:
            empty_out = x.new_empty((B, 0, self.d_model))
            if not return_cache:
                return empty_out
            return empty_out, {
                "q_pre": x.new_empty((B, 0, H, D_h)),
                "q": x.new_empty((B, 0, H, D_h)),
                "q_routed": x.new_empty((B, 0, H, D_h)),
                "k_pre": x.new_empty((B, 0, H_kv, D_h)),
                "k": x.new_empty((B, 0, H_kv, D_h)),
                "v": x.new_empty((B, 0, H_kv, D_h)),
                "attn_weights": x.new_empty((B, H, 0, 0)),
                "attn_gate": x.new_empty((B, 0, self.q_dim)),
                "ov_units": x.new_empty((B, 0, self.q_dim)),
            }

        fuse_projs = self.d_model <= _FUSE_LINEAR_MAX_DIM and _can_fuse_linears(
            self.q_proj, self.k_proj, self.v_proj, self.gate_proj
        )

        # On MPS with autograd enabled and T > 1, running full-T attention and slicing the last
        # token avoids M=1 matmul shapes that evict MPS's 15-entry MPSGraph cache in hybrid stacks.
        eff_last_only = last_only and not (
            x.device.type == "mps" and torch.is_grad_enabled() and T > 1
        )
        if eff_last_only:
            if fuse_projs:
                kv = F.linear(x, torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0))
                k_pre, v = kv.split((kv_dim, kv_dim), dim=-1)
            else:
                k_pre = self.k_proj(x)
                v = self.v_proj(x)
            k_pre = k_pre.view(B, T, H_kv, D_h)
            v = v.view(B, T, H_kv, D_h)

            x_last = x[:, -1:]
            if fuse_projs:
                qg = F.linear(
                    x_last, torch.cat((self.q_proj.weight, self.gate_proj.weight), dim=0)
                )
                q_pre, g_pre = qg.split((self.q_dim, self.q_dim), dim=-1)
            else:
                q_pre = self.q_proj(x_last)
                g_pre = self.gate_proj(x_last)
            q_pre = q_pre.view(B, 1, H, D_h)

            with _disable_autocast(x.device):
                q_act = F.silu(q_pre.to(w_dt)) if self.qk_silu else q_pre.to(w_dt)
                k_act = F.silu(k_pre.to(w_dt)) if self.qk_silu else k_pre.to(w_dt)
                q = self.q_norm(q_act)
                q_scaled = q.transpose(1, 2) * (D_h**-0.5)
                if self.qk_bilinear is not None:
                    q_h = torch.matmul(q_scaled, self.qk_bilinear.to(w_dt))
                else:
                    q_h = q_scaled
                k = self.k_norm(k_act)

                k_h = k.transpose(1, 2)
                v_h = v.transpose(1, 2).to(w_dt)
                if self.kv_repeat > 1:
                    q_g = q_h.view(B, H_kv, self.kv_repeat, 1, D_h)
                    scores = torch.matmul(q_g, k_h.unsqueeze(2).transpose(-2, -1))
                    attn_out = (
                        torch.matmul(F.softmax(scores, dim=-1), v_h.unsqueeze(2))
                        .reshape(B, H, 1, D_h)
                        .transpose(1, 2)
                        .reshape(B, 1, self.q_dim)
                        .to(v.dtype)
                    )
                else:
                    scores = torch.matmul(q_h, k_h.transpose(-2, -1))
                    attn_out = (
                        torch.matmul(F.softmax(scores, dim=-1), v_h)
                        .transpose(1, 2)
                        .reshape(B, 1, self.q_dim)
                        .to(v.dtype)
                    )
                attn_gate = torch.sigmoid(g_pre.to(w_dt)).to(v.dtype)
            return self.o_proj(attn_gate * attn_out)

        if fuse_projs:
            qkvg = F.linear(
                x,
                torch.cat(
                    (
                        self.q_proj.weight,
                        self.k_proj.weight,
                        self.v_proj.weight,
                        self.gate_proj.weight,
                    ),
                    dim=0,
                ),
            )
            q_pre_f, k_pre_f, v_f, g_pre = qkvg.split(
                (self.q_dim, kv_dim, kv_dim, self.q_dim), dim=-1
            )
        else:
            q_pre_f = self.q_proj(x)
            k_pre_f = self.k_proj(x)
            v_f = self.v_proj(x)
            g_pre = self.gate_proj(x)

        if not return_cache:
            attn_dt = v_f.dtype
            with _disable_autocast(x.device):
                q_act = F.silu(q_pre_f.to(w_dt)) if self.qk_silu else q_pre_f.to(w_dt)
                k_act = F.silu(k_pre_f.to(w_dt)) if self.qk_silu else k_pre_f.to(w_dt)
                q = self.q_norm(q_act.view(B, T, H, D_h))
                k = self.k_norm(k_act.view(B, T, H_kv, D_h))
                if self.qk_bilinear is not None:
                    q_h_w = torch.matmul(q.transpose(1, 2), self.qk_bilinear.to(w_dt))
                else:
                    q_h_w = q.transpose(1, 2)
                k_h_w = k.transpose(1, 2)
            v_h = v_f.view(B, T, H_kv, D_h).transpose(1, 2)
            attn_gate = torch.sigmoid(g_pre.to(w_dt)).to(attn_dt)

            use_eager_attn = (x.device.type == "mps" and T <= 32) or _is_functorch_or_forward_ad(
                q_h_w, k_h_w, v_h
            )
            if use_eager_attn:
                with _disable_autocast(x.device):
                    q_h_s = q_h_w * (D_h**-0.5)
                    v_h_w = v_h.to(w_dt)
                    if self.kv_repeat > 1:
                        q_g = q_h_s.view(B, H_kv, self.kv_repeat, T, D_h)
                        scores = torch.matmul(q_g, k_h_w.unsqueeze(2).transpose(-2, -1))
                        if self.causal:
                            scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
                        attn_out = (
                            torch.matmul(F.softmax(scores, dim=-1), v_h_w.unsqueeze(2))
                            .reshape(B, H, T, D_h)
                            .transpose(1, 2)
                            .reshape(B, T, self.q_dim)
                            .to(attn_dt)
                        )
                    else:
                        bh = B * H
                        scores = torch.bmm(
                            q_h_s.reshape(bh, T, D_h),
                            k_h_w.reshape(bh, T, D_h).transpose(-2, -1),
                        )
                        if self.causal:
                            scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
                        attn_out = (
                            torch.bmm(F.softmax(scores, dim=-1), v_h_w.reshape(bh, T, D_h))
                            .view(B, H, T, D_h)
                            .transpose(1, 2)
                            .reshape(B, T, self.q_dim)
                            .to(attn_dt)
                        )
            else:
                q_h = q_h_w.to(attn_dt)
                k_h = k_h_w.to(attn_dt)
                attn_out = (
                    F.scaled_dot_product_attention(
                        q_h,
                        k_h,
                        v_h,
                        is_causal=self.causal,
                        enable_gqa=(self.kv_repeat > 1),
                    )
                    .transpose(1, 2)
                    .reshape(B, T, self.q_dim)
                    .to(attn_dt)
                )
            ov = attn_gate * attn_out
            if last_only and not eff_last_only:
                ov = ov[:, -1:]
            return self.o_proj(ov)

        q_pre = q_pre_f.view(B, T, H, D_h)
        k_pre = k_pre_f.view(B, T, H_kv, D_h)
        v = v_f.view(B, T, H_kv, D_h)

        q_act = F.silu(q_pre.to(w_dt)) if self.qk_silu else q_pre.to(w_dt)
        q = self.q_norm(q_act).to(x.dtype)
        q_routed = self._route_q(q)
        k_act = F.silu(k_pre.to(w_dt)) if self.qk_silu else k_pre.to(w_dt)
        k = self.k_norm(k_act).to(x.dtype)
        attn_gate = torch.sigmoid(g_pre.to(w_dt)).to(x.dtype)

        if self.kv_repeat > 1:
            k_attn = k.repeat_interleave(self.kv_repeat, dim=2)
            v_attn = v.repeat_interleave(self.kv_repeat, dim=2)
        else:
            k_attn = k
            v_attn = v

        q_h = q_routed.transpose(1, 2).to(w_dt)
        k_h = k_attn.transpose(1, 2).to(w_dt)
        v_h = v_attn.transpose(1, 2).to(w_dt)

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * (1.0 / math.sqrt(D_h))
        if self.causal:
            scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = (
            torch.matmul(attn_weights, v_h).transpose(1, 2).reshape(B, T, self.q_dim).to(x.dtype)
        )

        ov_units = attn_gate * attn_out
        out = self.o_proj(ov_units)
        return out, {
            "q_pre": q_pre,
            "q": q,
            "q_routed": q_routed,
            "k_pre": k_pre,
            "k": k,
            "v": v,
            "attn_weights": attn_weights.to(x.dtype),
            "attn_gate": attn_gate,
            "ov_units": ov_units,
        }


class BGDNMixer(nn.Module):
    """Bilinear Gated DeltaNet (bGDN) mixer with negative eigenvalues and per-head ``B_h``.

    Computes scalar per-head decay ``alpha = exp(-exp(A_log) * softplus(a_proj(x) + dt_bias))``,
    update step ``beta = 2 * sigmoid(b_proj(x)) in (0, 2)``, optional per-head bilinear routing
    ``q_routed = q @ B_h`` on L2-normalized queries, and a full-rank sigmoid output gate after
    per-head output RMSNorm.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        head_dim: int | None = None,
        n_v_heads: int | None = None,
        v_head_dim: int | None = None,
        conv_size: int = 4,
        use_bilinear: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        if n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {n_heads}")
        self.n_heads = n_heads
        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            head_dim = d_model // n_heads
        if head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {head_dim}")
        self.head_dim = head_dim
        self.n_v_heads = n_heads if n_v_heads is None else n_v_heads
        if self.n_v_heads < 1 or self.n_v_heads % self.n_heads != 0:
            raise ValueError(
                f"n_v_heads ({self.n_v_heads}) must be divisible by n_heads ({self.n_heads})"
            )
        self.v_head_dim = self.head_dim if v_head_dim is None else v_head_dim
        if self.v_head_dim < 1:
            raise ValueError(f"v_head_dim must be >= 1, got {self.v_head_dim}")
        self.v_repeat = self.n_v_heads // self.n_heads
        self.key_dim = self.n_heads * self.head_dim
        self.value_dim = self.n_v_heads * self.v_head_dim
        self.projection_size = self.value_dim
        self.conv_size = conv_size
        self.use_bilinear = use_bilinear
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.value_dim, bias=False)

        self.q_conv = nn.Conv1d(self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False)
        self.k_conv = nn.Conv1d(self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False)
        self.v_conv = nn.Conv1d(self.value_dim, self.value_dim, conv_size, groups=self.value_dim, bias=False)

        self.a_proj = nn.Linear(d_model, self.n_v_heads, bias=False)
        self.b_proj = nn.Linear(d_model, self.n_v_heads, bias=False)
        self.g_proj = nn.Linear(d_model, self.value_dim, bias=False)

        self.A_log = nn.Parameter(torch.empty(self.n_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.n_v_heads, dtype=torch.float32))

        self.output_norm = RMSNorm(self.v_head_dim, eps=eps)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_dim).unsqueeze(0).expand(self.n_heads, -1, -1).clone()
            )
            if use_bilinear
            else None
        )
        self.o_proj = nn.Linear(self.value_dim, d_model, bias=False)

        self.reset_recurrence_parameters()

    @torch.no_grad()
    def reset_recurrence_parameters(self) -> None:
        init_gdn_decay_parameters(self.A_log, self.dt_bias)

    def _causal_conv_via_modules(self, qkv: torch.Tensor) -> torch.Tensor:
        if qkv.shape[1] == 0:
            return qkv
        qkv_t = qkv.transpose(1, 2)
        if self.conv_size > 1:
            qkv_t = F.pad(qkv_t, (self.conv_size - 1, 0))
        q_t, k_t, v_t = qkv_t.split((self.key_dim, self.key_dim, self.value_dim), dim=1)
        return torch.cat(
            (self.q_conv(q_t), self.k_conv(k_t), self.v_conv(v_t)), dim=1
        ).transpose(1, 2)

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        if not _can_fuse_conv1d(self.q_conv, self.k_conv, self.v_conv):
            return self._causal_conv_via_modules(qkv)
        w_cat = torch.cat(
            (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0
        ).squeeze(1)
        return causal_depthwise_conv(qkv, w_cat)

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: Literal[False] = False,
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: Literal[True],
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]: ...

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: bool = False,
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        if last_only and return_cache:
            raise ValueError("last_only=True is not supported together with return_cache=True")
        B, T, _ = x.shape
        H_k, D_k = self.n_heads, self.head_dim
        H_v, D_v = self.n_v_heads, self.v_head_dim
        k_dim, v_dim = self.key_dim, self.value_dim
        qkv_dim = 2 * k_dim + v_dim
        w_dt = work_dtype(x.dtype)
        fast_last = last_only

        fuse_projs = self.d_model <= _FUSE_LINEAR_MAX_DIM and _can_fuse_linears(
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.a_proj,
            self.b_proj,
            self.g_proj,
        )

        if fast_last:
            if fuse_projs:
                qkvab = F.linear(
                    x,
                    torch.cat(
                        (
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.v_proj.weight,
                            self.a_proj.weight,
                            self.b_proj.weight,
                        ),
                        dim=0,
                    ),
                )
                qkv, raw_decay, b_logits = qkvab.split((qkv_dim, H_v, H_v), dim=-1)
            else:
                qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
                raw_decay = self.a_proj(x)
                b_logits = self.b_proj(x)
            gate_logits = self.g_proj(x[:, -1:])
        else:
            if fuse_projs:
                qkvabg = F.linear(
                    x,
                    torch.cat(
                        (
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.v_proj.weight,
                            self.a_proj.weight,
                            self.b_proj.weight,
                            self.g_proj.weight,
                        ),
                        dim=0,
                    ),
                )
                qkv, raw_decay, b_logits, gate_logits = qkvabg.split(
                    (qkv_dim, H_v, H_v, v_dim), dim=-1
                )
            else:
                qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
                raw_decay = self.a_proj(x)
                b_logits = self.b_proj(x)
                gate_logits = self.g_proj(x)

        if not return_cache and _can_fuse_conv1d(self.q_conv, self.k_conv, self.v_conv):
            w_qkv = torch.cat(
                (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0
            ).squeeze(1)
            q_f_unit, k_f, v_act = fused_qkv_conv_silu_l2norm(
                qkv,
                w_qkv,
                n_heads=H_k,
                head_dim=D_k,
                n_v_heads=H_v,
                v_head_dim=D_v,
                eps=self.eps,
            )
            qkv_pre: torch.Tensor | None = None
        else:
            qkv_pre = self._fused_causal_conv(qkv)
            qkv_act = F.silu(qkv_pre.to(w_dt))
            qk_act, v_act_flat = qkv_act.split((2 * k_dim, v_dim), dim=-1)
            qk_norm = l2norm(qk_act.view(B, T, 2 * H_k, D_k), self.eps)
            q_f_unit, k_f = qk_norm.to(x.dtype).split((H_k, H_k), dim=2)
            v_act = v_act_flat.view(B, T, H_v, D_v).to(x.dtype)

        rec_dt = work_dtype(q_f_unit.dtype)
        defer_gates_to_fla = (
            not return_cache
            and not fast_last
            and q_f_unit.dtype != torch.float64
            and should_use_fla_gdn(q_f_unit.device, T, D_k)
        )
        decay: torch.Tensor | None
        beta: torch.Tensor | None
        if defer_gates_to_fla:
            decay = None
            beta = None
        else:
            decay = gdn_decay(raw_decay, self.A_log, self.dt_bias)
            beta = 2.0 * torch.sigmoid(b_logits.to(rec_dt))

        # On MPS with autograd enabled and T > 1, running the full recurrence and slicing the last
        # token reuses the same bmm shapes as non-last layers, avoiding MPS's 15-entry bmm cache cliff.
        rec_last_only = fast_last and not (
            x.device.type == "mps" and torch.is_grad_enabled() and T > 1
        )
        q_in = q_f_unit[:, -1:] if rec_last_only else q_f_unit
        if self.qk_bilinear is not None:
            with _disable_autocast(q_in.device):
                if defer_gates_to_fla:
                    q_routed_h = (
                        torch.matmul(q_in.to(rec_dt).transpose(1, 2), self.qk_bilinear.to(rec_dt))
                        .transpose(1, 2)
                        .to(dtype=q_f_unit.dtype, memory_format=torch.contiguous_format)
                        .transpose(1, 2)
                    )
                else:
                    q_routed_h = torch.matmul(
                        q_in.to(rec_dt).transpose(1, 2), self.qk_bilinear.to(rec_dt)
                    ).to(q_f_unit.dtype)
        else:
            q_routed_h = q_in.transpose(1, 2)

        output, state = gdn_recurrence(
            q_routed_h,
            k_f.transpose(1, 2),
            v_act.transpose(1, 2),
            None,
            None if beta is None else beta.transpose(1, 2),
            scale=D_k**-0.5,
            decay_h=None if decay is None else decay.transpose(1, 2),
            b_logits=b_logits,
            raw_decay=raw_decay,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            last_only=rec_last_only,
            output_final_state=return_cache,
            allow_fla=not return_cache,
            return_bhtd=False,
        )
        if fast_last and not rec_last_only and T > 0:
            output = output[:, -1:]

        out_t = 0 if T == 0 else (1 if fast_last else T)
        gate_logits = gate_logits.view(B, out_t, H_v, D_v)
        normalized = self.output_norm(output).to(x.dtype)
        attn_gate = torch.sigmoid(gate_logits.to(w_dt)).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(B, out_t, v_dim)
        out = self.o_proj(ov_units)

        if not return_cache:
            return out
        assert qkv_pre is not None and decay is not None and beta is not None
        q_pre, k_pre, _v_pre = qkv_pre.split((k_dim, k_dim, v_dim), dim=-1)
        return out, {
            "q_pre": q_pre.view(B, T, H_k, D_k),
            "q": q_f_unit.to(x.dtype),
            "q_routed": q_routed_h.transpose(1, 2).to(x.dtype),
            "k_pre": k_pre.view(B, T, H_k, D_k),
            "k": k_f.to(x.dtype),
            "v": v_act.to(x.dtype),
            "attn_weights": None,
            "attn_gate": attn_gate.reshape(B, T, v_dim),
            "ov_units": ov_units,
            "gdn_alpha": decay.exp().to(x.dtype),
            "gdn_beta": beta.to(x.dtype),
            "gdn_final_state": state,
        }


class BKDAMixer(nn.Module):
    """Bilinear Kimi Delta Attention (bKDA) mixer with full-rank ``f_proj`` and per-head ``B_h``.

    Extends :class:`BGDNMixer` from scalar per-head decay to per-key-channel diagonal decay
    ``alpha = exp(kda_decay(f_proj(x), A_log, dt_bias))`` (shape ``[B, T, H_v, D_k]``) via a
    full-rank bias-free ``f_proj: d_model -> H_v * D_k``, while keeping negative eigenvalues
    ``beta = 2 * sigmoid(b_proj(x)) in (0, 2)``, optional per-head bilinear routing
    ``q_routed = q @ B_h`` on L2-normalized queries, and a full-rank bias-free sigmoid output gate.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        head_dim: int | None = None,
        n_v_heads: int | None = None,
        v_head_dim: int | None = None,
        conv_size: int = 4,
        use_bilinear: bool = True,
        decay_lower_bound: float | None = None,
        safe_gate: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        if n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {n_heads}")
        self.n_heads = n_heads
        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            head_dim = d_model // n_heads
        if head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {head_dim}")
        self.head_dim = head_dim
        self.n_v_heads = n_heads if n_v_heads is None else n_v_heads
        if self.n_v_heads < 1 or self.n_v_heads % self.n_heads != 0:
            raise ValueError(
                f"n_v_heads ({self.n_v_heads}) must be divisible by n_heads ({self.n_heads})"
            )
        self.v_head_dim = self.head_dim if v_head_dim is None else v_head_dim
        if self.v_head_dim < 1:
            raise ValueError(f"v_head_dim must be >= 1, got {self.v_head_dim}")
        _validate_lower_bound(
            decay_lower_bound, safe_gate=safe_gate, name="decay_lower_bound"
        )
        self.v_repeat = self.n_v_heads // self.n_heads
        self.key_dim = self.n_heads * self.head_dim
        self.value_dim = self.n_v_heads * self.v_head_dim
        self.gate_dim = self.n_v_heads * self.head_dim
        self.projection_size = self.value_dim
        self.conv_size = conv_size
        self.use_bilinear = use_bilinear
        self.decay_lower_bound = decay_lower_bound
        self.safe_gate = bool(safe_gate and decay_lower_bound is not None)
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.value_dim, bias=False)

        self.q_conv = nn.Conv1d(
            self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False
        )
        self.k_conv = nn.Conv1d(
            self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False
        )
        self.v_conv = nn.Conv1d(
            self.value_dim, self.value_dim, conv_size, groups=self.value_dim, bias=False
        )

        self.f_proj = nn.Linear(d_model, self.gate_dim, bias=False)
        self.b_proj = nn.Linear(d_model, self.n_v_heads, bias=False)
        self.g_proj = nn.Linear(d_model, self.value_dim, bias=False)

        self.A_log = nn.Parameter(torch.empty(self.n_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.gate_dim, dtype=torch.float32))

        self.output_norm = RMSNorm(self.v_head_dim, eps=eps)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_dim).unsqueeze(0).expand(self.n_heads, -1, -1).clone()
            )
            if use_bilinear
            else None
        )
        self.o_proj = nn.Linear(self.value_dim, d_model, bias=False)

        self.reset_recurrence_parameters()

    @torch.no_grad()
    def reset_recurrence_parameters(self) -> None:
        init_kda_decay_parameters(self.A_log, self.dt_bias, safe_gate=self.safe_gate)

    def _causal_conv_via_modules(self, qkv: torch.Tensor) -> torch.Tensor:
        if qkv.shape[1] == 0:
            return qkv
        qkv_t = qkv.transpose(1, 2)
        if self.conv_size > 1:
            qkv_t = F.pad(qkv_t, (self.conv_size - 1, 0))
        q_t, k_t, v_t = qkv_t.split((self.key_dim, self.key_dim, self.value_dim), dim=1)
        return torch.cat(
            (self.q_conv(q_t), self.k_conv(k_t), self.v_conv(v_t)), dim=1
        ).transpose(1, 2)

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        if not _can_fuse_conv1d(self.q_conv, self.k_conv, self.v_conv):
            return self._causal_conv_via_modules(qkv)
        w_cat = torch.cat(
            (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0
        ).squeeze(1)
        return causal_depthwise_conv(qkv, w_cat)

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: Literal[False] = False,
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: Literal[True],
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]: ...

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: bool = False,
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        if last_only and return_cache:
            raise ValueError("last_only=True is not supported together with return_cache=True")
        B, T, _ = x.shape
        H_k, D_k = self.n_heads, self.head_dim
        H_v, D_v = self.n_v_heads, self.v_head_dim
        k_dim, v_dim, g_dim = self.key_dim, self.value_dim, self.gate_dim
        qkv_dim = 2 * k_dim + v_dim
        w_dt = work_dtype(x.dtype)
        fast_last = last_only

        fuse_projs = self.d_model <= _FUSE_LINEAR_MAX_DIM and _can_fuse_linears(
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.f_proj,
            self.b_proj,
            self.g_proj,
        )

        if fast_last:
            if fuse_projs:
                qkvfb = F.linear(
                    x,
                    torch.cat(
                        (
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.v_proj.weight,
                            self.f_proj.weight,
                            self.b_proj.weight,
                        ),
                        dim=0,
                    ),
                )
                qkv, raw_decay_flat, b_logits = qkvfb.split((qkv_dim, g_dim, H_v), dim=-1)
            else:
                qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
                raw_decay_flat = self.f_proj(x)
                b_logits = self.b_proj(x)
            gate_logits = self.g_proj(x[:, -1:])
        else:
            if fuse_projs:
                qkvfbg = F.linear(
                    x,
                    torch.cat(
                        (
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.v_proj.weight,
                            self.f_proj.weight,
                            self.b_proj.weight,
                            self.g_proj.weight,
                        ),
                        dim=0,
                    ),
                )
                qkv, raw_decay_flat, b_logits, gate_logits = qkvfbg.split(
                    (qkv_dim, g_dim, H_v, v_dim), dim=-1
                )
            else:
                qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
                raw_decay_flat = self.f_proj(x)
                b_logits = self.b_proj(x)
                gate_logits = self.g_proj(x)

        raw_decay = raw_decay_flat.view(B, T, H_v, D_k)

        if not return_cache and _can_fuse_conv1d(self.q_conv, self.k_conv, self.v_conv):
            w_qkv = torch.cat(
                (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0
            ).squeeze(1)
            q_f_unit, k_f, v_act = fused_qkv_conv_silu_l2norm(
                qkv,
                w_qkv,
                n_heads=H_k,
                head_dim=D_k,
                n_v_heads=H_v,
                v_head_dim=D_v,
                eps=self.eps,
            )
            qkv_pre: torch.Tensor | None = None
        else:
            qkv_pre = self._fused_causal_conv(qkv)
            qkv_act = F.silu(qkv_pre.to(w_dt))
            qk_act, v_act_flat = qkv_act.split((2 * k_dim, v_dim), dim=-1)
            qk_norm = l2norm(qk_act.view(B, T, 2 * H_k, D_k), self.eps)
            q_f_unit, k_f = qk_norm.to(x.dtype).split((H_k, H_k), dim=2)
            v_act = v_act_flat.view(B, T, H_v, D_v).to(x.dtype)

        rec_dt = work_dtype(q_f_unit.dtype)
        defer_gates_to_fla = (
            not return_cache
            and not fast_last
            and q_f_unit.dtype != torch.float64
            and should_use_fla_kda(q_f_unit.device, T, D_k)
        )
        decay: torch.Tensor | None
        beta: torch.Tensor | None
        if defer_gates_to_fla:
            decay = None
            beta = None
        else:
            decay = kda_decay(
                raw_decay, self.A_log, self.dt_bias, lower_bound=self.decay_lower_bound
            )
            beta = 2.0 * torch.sigmoid(b_logits.to(rec_dt))

        # On MPS with autograd enabled and T > 1, running the full recurrence and slicing the last
        # token reuses the same bmm shapes as non-last layers, avoiding MPS's 15-entry bmm cache cliff.
        rec_last_only = fast_last and not (
            x.device.type == "mps" and torch.is_grad_enabled() and T > 1
        )
        q_in = q_f_unit[:, -1:] if rec_last_only else q_f_unit
        if self.qk_bilinear is not None:
            with _disable_autocast(q_in.device):
                if defer_gates_to_fla:
                    q_routed_h = (
                        torch.matmul(q_in.to(rec_dt).transpose(1, 2), self.qk_bilinear.to(rec_dt))
                        .transpose(1, 2)
                        .to(dtype=q_f_unit.dtype, memory_format=torch.contiguous_format)
                        .transpose(1, 2)
                    )
                else:
                    q_routed_h = torch.matmul(
                        q_in.to(rec_dt).transpose(1, 2), self.qk_bilinear.to(rec_dt)
                    ).to(q_f_unit.dtype)
        else:
            q_routed_h = q_in.transpose(1, 2)

        output, state = kda_recurrence(
            q_routed_h,
            k_f.transpose(1, 2),
            v_act.transpose(1, 2),
            None,
            None if beta is None else beta.transpose(1, 2),
            scale=D_k**-0.5,
            decay_h=None if decay is None else decay.transpose(1, 2),
            b_logits=b_logits,
            raw_decay=raw_decay,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.decay_lower_bound,
            safe_gate=self.safe_gate,
            initial_state=initial_state,
            last_only=rec_last_only,
            output_final_state=return_cache,
            allow_fla=not return_cache,
            return_bhtd=False,
        )
        if fast_last and not rec_last_only and T > 0:
            output = output[:, -1:]

        out_t = 0 if T == 0 else (1 if fast_last else T)
        gate_logits = gate_logits.view(B, out_t, H_v, D_v)
        normalized = self.output_norm(output).to(x.dtype)
        attn_gate = torch.sigmoid(gate_logits.to(w_dt)).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(B, out_t, v_dim)
        out = self.o_proj(ov_units)

        if not return_cache:
            return out
        assert qkv_pre is not None and decay is not None and beta is not None
        q_pre, k_pre, _v_pre = qkv_pre.split((k_dim, k_dim, v_dim), dim=-1)
        return out, {
            "q_pre": q_pre.view(B, T, H_k, D_k),
            "q": q_f_unit.to(x.dtype),
            "q_routed": q_routed_h.transpose(1, 2).to(x.dtype),
            "k_pre": k_pre.view(B, T, H_k, D_k),
            "k": k_f.to(x.dtype),
            "v": v_act.to(x.dtype),
            "attn_weights": None,
            "attn_gate": attn_gate.reshape(B, T, v_dim),
            "ov_units": ov_units,
            "kda_alpha": decay.exp().to(x.dtype),
            "kda_beta": beta.to(x.dtype),
            "kda_final_state": state,
        }


class SwiGLUMLP(nn.Module):
    """Bias-free SwiGLU feed-forward block."""

    def __init__(self, d_model: int, mlp_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp_dim = mlp_dim
        self.gate_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.up_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, d_model, bias=False)
        self.act_fn = nn.SiLU()

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[False] = False
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[True]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.d_model <= _FUSE_LINEAR_MAX_DIM and _can_fuse_linears(
            self.gate_proj, self.up_proj
        ):
            gate, up = F.linear(
                x, torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
            ).chunk(2, dim=-1)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        units = self.act_fn(gate) * up
        out = self.down_proj(units)
        if not return_cache:
            return out
        return out, {"mlp_gate": gate, "mlp_up": up, "mlp_units": units}
