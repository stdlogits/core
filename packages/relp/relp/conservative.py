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
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import no_tf32, promote_work_dtype
from relp.adapters import from_module
from relp.kernels import cuda as cuda_kernels
from relp.kernels import mps as mps_kernels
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
from relp.ops import (
    _DELTA_CHUNK_THRESHOLD,
    _GroupedLinearWorkFn,
    _RelpGatedHalfFn,
    _apply_rope,
    _causal_depthwise_conv_diff,
    _grouped_mm_compatible,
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


def _build_attn_mask_add(
    T: int,
    device: torch.device,
    work: torch.dtype,
    *,
    causal: bool,
    sliding_window: int | None,
) -> torch.Tensor | None:
    if not causal and sliding_window is None:
        return None
    t_idx = torch.arange(T, device=device)[:, None]
    s_idx = torch.arange(T, device=device)[None, :]
    blocked = torch.zeros((T, T), device=device, dtype=torch.bool)
    if causal:
        blocked = blocked | (s_idx > t_idx)
    if sliding_window is not None:
        blocked = blocked | (s_idx <= t_idx - sliding_window)
    return torch.zeros((1, 1, T, T), device=device, dtype=work).masked_fill(blocked, float("-inf"))


_GL_TENSOR_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _gauss_legendre_01_tensors(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (n, device)
    cached = _GL_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    nodes, weights = _gauss_legendre_01(n)
    nt = torch.tensor(nodes, device=device, dtype=torch.float32)
    wt = torch.tensor(weights, device=device, dtype=torch.float32)
    _GL_TENSOR_CACHE[key] = (nt, wt)
    return nt, wt


def _attn_head_chunk(T: int, B: int = 1, Hq: int | None = None) -> int:
    """Head chunk size bounding transient ``[B, hc, T, T]`` attention buffers (~16 MB budget)."""
    if T <= 0:
        return 1
    budget = 16 * 1024 * 1024
    hc = max(1, budget // max(1, B * T * T * 4))
    cap = 16 if Hq is None else min(32, Hq)
    return min(hc, cap)


def _iter_head_chunks(Hq: int, Hk: int, hc: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(q_s, q_e, k_s, k_e)`` covering ``0..Hq`` with at most ``hc`` Q heads per chunk.

    Every chunk has ``(q_e - q_s) % (k_e - k_s) == 0`` so Q reshapes into ``[B, k_cnt, sub_g, T, hd]``
    and broadcasts directly against unexpanded K/V ``[B, k_cnt, 1, T, hd]``.
    """
    g = Hq // Hk
    if g <= hc:
        k_step = max(1, hc // g)
        for k_s in range(0, Hk, k_step):
            k_e = min(k_s + k_step, Hk)
            yield k_s * g, k_e * g, k_s, k_e
    else:
        for k_s in range(Hk):
            base = k_s * g
            for qs in range(0, g, hc):
                yield base + qs, min(base + qs + hc, base + g), k_s, k_s + 1


def _slice_head_4d(
    t: torch.Tensor | None,
    q_s: int,
    q_e: int,
    Hq: int,
    k_cnt: int,
    sub_g: int,
) -> torch.Tensor | None:
    if t is None:
        return None
    if t.ndim == 2:
        return t[None, None, None]
    if t.ndim == 3:
        if t.shape[0] == Hq and Hq > 1:
            return t[q_s:q_e].reshape(1, k_cnt, sub_g, t.shape[-2], t.shape[-1])
        return t[:, None, None]
    if t.shape[1] == 1:
        return t.unsqueeze(2)
    return t[:, q_s:q_e].reshape(t.shape[0], k_cnt, sub_g, t.shape[-2], t.shape[-1])


def _chunked_attn_forward(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    *,
    scaling: float,
    logit_softcap: float | None,
    pos_bias: torch.Tensor | None,
    mask_add: torch.Tensor | None,
    causal: bool,
    sliding_window: int | None,
    capture_probs: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute softmax attention output in head chunks without materializing ``[B, Hq, T, T]``."""
    B, Hq, T, hd = q0.shape
    Hk = int(k0.shape[1])
    dv_dim = int(v0.shape[-1])
    hc = _attn_head_chunk(T, B, Hq)
    if mask_add is None and (causal or sliding_window is not None):
        mask_add = _build_attn_mask_add(T, q0.device, q0.dtype, causal=causal, sliding_window=sliding_window)
    o = torch.empty((B, Hq, T, dv_dim), device=q0.device, dtype=q0.dtype)
    probs_out = torch.empty((B, Hq, T, T), device=q0.device, dtype=q0.dtype) if capture_probs else None
    for q_s, q_e, k_s, k_e in _iter_head_chunks(Hq, Hk, hc):
        k_cnt = k_e - k_s
        q_cnt = q_e - q_s
        sub_g = q_cnt // k_cnt
        q_c = q0[:, q_s:q_e].reshape(B, k_cnt, sub_g, T, hd)
        k_c = k0[:, k_s:k_e].unsqueeze(2)
        v_c = v0[:, k_s:k_e].unsqueeze(2)
        pb_c = _slice_head_4d(pos_bias, q_s, q_e, Hq, k_cnt, sub_g)
        mask_c = _slice_head_4d(mask_add, q_s, q_e, Hq, k_cnt, sub_g)
        scores = torch.matmul(q_c, k_c.transpose(-1, -2)) * scaling
        if logit_softcap is not None:
            scores = logit_softcap * torch.tanh(scores / logit_softcap)
        if pb_c is not None:
            scores = scores + pb_c
        if mask_c is not None:
            scores = scores + mask_c
        probs = torch.softmax(scores, dim=-1)
        if probs_out is not None:
            probs_out[:, q_s:q_e] = probs.reshape(B, q_cnt, T, T)
        o[:, q_s:q_e] = torch.matmul(probs, v_c).reshape(B, q_cnt, T, dv_dim)
    return o, probs_out


class _FreezeRoutingAttnFn(torch.autograd.Function):
    """Memory-lean freeze-routing softmax attention saving only ``(q0, k0)`` (zero ``[B, Hq, T, T]`` tensors).

    When ``probs_cap`` is already materialized (``capture_internals=True``), reuses it directly in
    ``backward()`` instead of recomputing ``q @ k^T`` and ``softmax``; otherwise recomputes
    attention probabilities in head chunks inside ``backward()``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        v: torch.Tensor,
        q0: torch.Tensor,
        k0: torch.Tensor,
        o_actual: torch.Tensor | None,
        pos_bias: torch.Tensor | None,
        mask_add: torch.Tensor | None,
        scaling: float,
        logit_softcap: float | None,
        causal: bool,
        sliding_window: int | None,
        probs_cap: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_det = q0.detach()
        k_det = k0.detach()
        pb_det = None if pos_bias is None else pos_bias.detach()
        ma_det = None if mask_add is None else mask_add.detach()
        if o_actual is None:
            with torch.no_grad():
                o_out, _ = _chunked_attn_forward(
                    q_det,
                    k_det,
                    v.detach(),
                    scaling=float(scaling),
                    logit_softcap=logit_softcap,
                    pos_bias=pb_det,
                    mask_add=ma_det,
                    causal=bool(causal),
                    sliding_window=sliding_window,
                    capture_probs=False,
                )
        else:
            o_out = o_actual.detach().clone()

        ctx.scaling = float(scaling)
        ctx.logit_softcap = logit_softcap
        ctx.causal = bool(causal)
        ctx.sliding_window = sliding_window
        ctx.v_dtype = v.dtype
        ctx.Hk = int(k_det.shape[1])
        ctx.has_probs_cap = probs_cap is not None
        ctx.has_pos_bias = pb_det is not None
        ctx.has_mask_add = ma_det is not None
        if probs_cap is not None:
            ctx.save_for_backward(probs_cap.detach())
        else:
            saved: list[torch.Tensor] = [q_det, k_det]
            if pb_det is not None:
                saved.append(pb_det)
            if ma_det is not None:
                saved.append(ma_det)
            ctx.save_for_backward(*saved)
        return o_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None, None, None, None
        if ctx.has_probs_cap:
            (probs_cap,) = ctx.saved_tensors
            with torch.no_grad():
                G = grad_out if grad_out.dtype == probs_cap.dtype else grad_out.to(probs_cap.dtype)
                B, Hq, T, _ = probs_cap.shape
                Hk: int = ctx.Hk
                if Hq == Hk:
                    dv = torch.matmul(probs_cap.transpose(-1, -2), G)
                else:
                    g = Hq // Hk
                    dv = torch.matmul(
                        probs_cap.view(B, Hk, g, T, T).transpose(-1, -2),
                        G.view(B, Hk, g, T, int(G.shape[-1])),
                    ).sum(dim=2)
                dv_out = dv if dv.dtype == ctx.v_dtype else dv.to(ctx.v_dtype)
            return dv_out, None, None, None, None, None, None, None, None, None, None

        saved = ctx.saved_tensors
        q0, k0 = saved[0], saved[1]
        idx = 2
        pos_bias: torch.Tensor | None = None
        if ctx.has_pos_bias:
            pos_bias = saved[idx]
            idx += 1
        mask_add: torch.Tensor | None = None
        if ctx.has_mask_add:
            mask_add = saved[idx]

        scaling: float = ctx.scaling
        logit_softcap: float | None = ctx.logit_softcap
        B, Hq, T, hd = q0.shape
        Hk = int(k0.shape[1])
        dv_dim = int(grad_out.shape[-1])
        hc = _attn_head_chunk(T, B, Hq)

        with torch.no_grad():
            G = grad_out if grad_out.dtype == q0.dtype else grad_out.to(q0.dtype)
            if mask_add is None and (ctx.causal or ctx.sliding_window is not None):
                mask_add = _build_attn_mask_add(
                    T,
                    q0.device,
                    q0.dtype,
                    causal=ctx.causal,
                    sliding_window=ctx.sliding_window,
                )
            dv = torch.zeros((B, Hk, T, dv_dim), device=q0.device, dtype=q0.dtype)
            for q_s, q_e, k_s, k_e in _iter_head_chunks(Hq, Hk, hc):
                k_cnt = k_e - k_s
                q_cnt = q_e - q_s
                sub_g = q_cnt // k_cnt
                q_c = q0[:, q_s:q_e].reshape(B, k_cnt, sub_g, T, hd)
                k_c = k0[:, k_s:k_e].unsqueeze(2)
                G_c = G[:, q_s:q_e].reshape(B, k_cnt, sub_g, T, dv_dim)
                pb_c = _slice_head_4d(pos_bias, q_s, q_e, Hq, k_cnt, sub_g)
                mask_c = _slice_head_4d(mask_add, q_s, q_e, Hq, k_cnt, sub_g)
                scores = torch.matmul(q_c, k_c.transpose(-1, -2)) * scaling
                if logit_softcap is not None:
                    scores = logit_softcap * torch.tanh(scores / logit_softcap)
                if pb_c is not None:
                    scores = scores + pb_c
                if mask_c is not None:
                    scores = scores + mask_c
                probs = torch.softmax(scores, dim=-1)
                dv[:, k_s:k_e].add_(torch.matmul(probs.transpose(-1, -2), G_c).sum(dim=2))

            dv_out = dv if dv.dtype == ctx.v_dtype else dv.to(ctx.v_dtype)
        return dv_out, None, None, None, None, None, None, None, None, None, None


class _LooksSoftmaxFn(torch.autograd.Function):
    """Memory-lean Gauss-Legendre path integral for softmax attention.

    Saves only ``(q0, k0, v0)`` (zero ``[B, Hq, T, T]`` tensors across the 48 quadrature nodes)
    and computes exact ``(dq, dk, dv)`` in a head-chunked ``torch.no_grad()`` loop inside ``backward``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o_actual: torch.Tensor,
        pos_bias: torch.Tensor | None,
        mask_add: torch.Tensor | None,
        scaling: float,
        look_nodes: int,
        logit_softcap: float | None,
        causal: bool,
        sliding_window: int | None,
    ) -> torch.Tensor:
        ctx.scaling = float(scaling)
        ctx.look_nodes = int(look_nodes)
        ctx.logit_softcap = logit_softcap
        ctx.causal = bool(causal)
        ctx.sliding_window = sliding_window
        ctx.has_pos_bias = pos_bias is not None
        ctx.has_mask_add = mask_add is not None
        saved: list[torch.Tensor] = [q.detach(), k.detach(), v.detach()]
        if pos_bias is not None:
            saved.append(pos_bias.detach())
        if mask_add is not None:
            saved.append(mask_add.detach())
        ctx.save_for_backward(*saved)
        return o_actual.detach().clone()

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        saved = ctx.saved_tensors
        q0, k0, v0 = saved[0], saved[1], saved[2]
        idx = 3
        pos_bias: torch.Tensor | None = None
        if ctx.has_pos_bias:
            pos_bias = saved[idx]
            idx += 1
        mask_add: torch.Tensor | None = None
        if ctx.has_mask_add:
            mask_add = saved[idx]

        scaling: float = ctx.scaling
        look_nodes: int = ctx.look_nodes
        logit_softcap: float | None = ctx.logit_softcap
        need_q = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        need_v = bool(ctx.needs_input_grad[2])
        need_qk = need_q or need_k

        with torch.no_grad():
            G = grad_out if grad_out.dtype == q0.dtype else grad_out.to(q0.dtype)
            B, Hq, T, hd = q0.shape
            Hk = int(k0.shape[1])
            hc = _attn_head_chunk(T, B, Hq)
            use_mps_quad = q0.is_mps and q0.dtype == torch.float32 and mps_kernels.available()
            use_cuda_quad = q0.is_cuda and q0.dtype == torch.float32 and cuda_kernels.available()
            use_fused_quad = use_mps_quad or use_cuda_quad
            if not use_fused_quad and mask_add is None and (ctx.causal or ctx.sliding_window is not None):
                mask_add = _build_attn_mask_add(
                    T,
                    q0.device,
                    q0.dtype,
                    causal=ctx.causal,
                    sliding_window=ctx.sliding_window,
                )
            if use_fused_quad:
                nodes_t, weights_t = _gauss_legendre_01_tensors(look_nodes, q0.device)
                nodes_py: tuple[float, ...] = ()
                weights_py: tuple[float, ...] = ()
            else:
                nodes_t = weights_t = None
                nodes_py, weights_py = _gauss_legendre_01(look_nodes)

            dq = torch.empty_like(q0) if need_q else None
            dk = torch.zeros_like(k0) if need_k else None
            dv = torch.zeros_like(v0) if need_v else None

            for q_s, q_e, k_s, k_e in _iter_head_chunks(Hq, Hk, hc):
                k_cnt = k_e - k_s
                q_cnt = q_e - q_s
                sub_g = q_cnt // k_cnt
                q_c = q0[:, q_s:q_e].reshape(B, k_cnt, sub_g, T, hd)
                k_c = k0[:, k_s:k_e].unsqueeze(2)
                v_c = v0[:, k_s:k_e].unsqueeze(2)
                G_c = G[:, q_s:q_e].reshape(B, k_cnt, sub_g, T, int(G.shape[-1]))
                pb_c = _slice_head_4d(pos_bias, q_s, q_e, Hq, k_cnt, sub_g)
                mask_c = _slice_head_4d(mask_add, q_s, q_e, Hq, k_cnt, sub_g)

                sr0 = torch.matmul(q_c, k_c.transpose(-1, -2)) * scaling
                gv0 = torch.matmul(G_c, v_c.transpose(-1, -2)) if need_qk else None

                if use_fused_quad:
                    assert nodes_t is not None and weights_t is not None
                    quad_fn = mps_kernels.looks_softmax_quad if use_mps_quad else cuda_kernels.looks_softmax_quad
                    a_bar, g_s = quad_fn(
                        sr0,
                        gv0,
                        pb_c,
                        mask_c,
                        nodes_t,
                        weights_t,
                        logit_softcap=logit_softcap,
                        causal=bool(ctx.causal) if mask_c is None else False,
                        sliding_window=ctx.sliding_window if mask_c is None else None,
                        need_v=need_v,
                        need_qk=need_qk,
                    )
                else:
                    a_bar = torch.zeros_like(sr0) if need_v else None
                    g_s = torch.zeros_like(sr0) if need_qk else None

                    for alpha, wn in zip(nodes_py, weights_py):
                        a2 = alpha * alpha
                        s_a = a2 * sr0
                        if logit_softcap is not None:
                            t = torch.tanh(s_a / logit_softcap)
                            s_eff = logit_softcap * t
                            ds_factor: torch.Tensor | float = 1.0 - t * t
                        else:
                            s_eff = s_a
                            ds_factor = 1.0
                        if pb_c is not None:
                            s_eff = s_eff + pb_c
                        if mask_c is not None:
                            s_eff = s_eff + mask_c
                        A = torch.softmax(s_eff, dim=-1)
                        if a_bar is not None:
                            a_bar.add_(A, alpha=wn)
                        if g_s is not None and gv0 is not None:
                            a_gv0 = A * gv0
                            centered = gv0 - a_gv0.sum(dim=-1, keepdim=True)
                            term = A * centered
                            if isinstance(ds_factor, torch.Tensor):
                                term = term * ds_factor
                            g_s.add_(term, alpha=wn * a2)

                if dq is not None and g_s is not None:
                    dq[:, q_s:q_e] = (torch.matmul(g_s, k_c) * scaling).reshape(B, q_cnt, T, hd)
                if dk is not None and g_s is not None:
                    dk[:, k_s:k_e].add_((torch.matmul(g_s.transpose(-1, -2), q_c) * scaling).sum(dim=2))
                if dv is not None and a_bar is not None:
                    dv[:, k_s:k_e].add_(torch.matmul(a_bar.transpose(-1, -2), G_c).sum(dim=2))

        return dq, dk, dv, None, None, None, None, None, None, None, None


def _looks_softmax(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s_raw: torch.Tensor | None,
    o_actual: torch.Tensor,
    scaling: float,
    look_nodes: int,
    *,
    logit_softcap: float | None = None,
    pos_bias: torch.Tensor | None = None,
    mask_add: torch.Tensor | None = None,
    causal: bool = False,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Gauss-Legendre path integral along ``(alpha*q, alpha*k, alpha*v)`` for softmax attention.

    Linear (degree 1) in ``(q, k, v)`` with exact handling of ``logit_softcap`` and unscaled
    ``pos_bias`` so ``o_actual`` is matched to quadrature precision, without saving ``[B, H, T, T]``
    matrices across quadrature nodes.
    """
    _ = s_raw
    return cast(
        torch.Tensor,
        _LooksSoftmaxFn.apply(
            q,
            k,
            v,
            o_actual.detach(),
            None if pos_bias is None else pos_bias.detach(),
            None if mask_add is None else mask_add.detach(),
            scaling,
            look_nodes,
            logit_softcap,
            causal,
            sliding_window,
        ),
    )


class _LinearLiveSliceWorkFn(torch.autograd.Function):
    """Forward computes full ``F.linear(x, w, b)`` and returns the live sub-slice (saving original ``w``);
    backward multiplies only the live rows of ``w`` (avoiding zero-grad GEMM FLOPs and extra weight copies)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        work: torch.dtype,
        n_groups: int,
        n_parts: int,
        live_part: int,
        part_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_w = x if x.dtype == work else x.to(work)
        w_w = w if w.dtype == work else w.to(work)
        b_w = None if b is None else (b if b.dtype == work else b.to(work))
        full = F.linear(x_w, w_w, b_w)
        full_v = full.view(*x.shape[:-1], n_groups, n_parts, part_dim)
        live = full_v[..., live_part, :].contiguous()
        ctx.work = work
        ctx.x_dtype = x.dtype
        ctx.n_groups = n_groups
        ctx.n_parts = n_parts
        ctx.live_part = live_part
        ctx.part_dim = part_dim
        ctx.save_for_backward(w)
        ctx.mark_non_differentiable(full)
        return live, full.detach()

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_live: torch.Tensor,
        _grad_full: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        (w,) = ctx.saved_tensors
        work: torch.dtype = ctx.work
        go = (grad_live if grad_live.dtype == work else grad_live.to(work)).reshape(
            *grad_live.shape[:-2], ctx.n_groups * ctx.part_dim
        )
        w_slice = w.view(ctx.n_groups, ctx.n_parts, ctx.part_dim, -1)[:, ctx.live_part]
        w_w = (w_slice if w_slice.dtype == work else w_slice.to(work)).reshape(
            ctx.n_groups * ctx.part_dim, -1
        )
        gx = torch.matmul(go, w_w)
        grad_x = gx if gx.dtype == ctx.x_dtype else gx.to(ctx.x_dtype)
        return grad_x, None, None, None, None, None, None, None


def _conservative_attention(
    x: torch.Tensor,
    spec: AttentionSpec,
    *,
    mode: TraceMode,
    look_nodes: int,
    mask: torch.Tensor | None,
    capture_internals: bool = False,
    rope_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
    """Conservative softmax attention returning ``(out, ov_pre, q_live, k_live, info)``."""
    B, T, _ = x.shape
    work = promote_work_dtype(x.dtype)
    Hq, Hk, hd = spec.n_heads, spec.n_kv_heads, spec.head_dim
    gate: torch.Tensor | None = None

    if mode == "freeze_routing":
        if spec.wqkv is not None:
            if spec.wqkv_layout == "chunked":
                v_start = Hq * hd + Hk * hd
                with torch.no_grad():
                    bqk = None if spec.bqkv is None else spec.bqkv[:v_start]
                    qk_d = _linear_work(x.detach(), spec.wqkv[:v_start], bqk, work)
                    q_all, k_all = qk_d.split([Hq * hd, Hk * hd], dim=-1)
                    q, k = q_all.view(B, T, Hq, hd), k_all.view(B, T, Hk, hd)
                bv = None if spec.bqkv is None else spec.bqkv[v_start:]
                v = _linear_work(x, spec.wqkv[v_start:], bv, work).view(B, T, Hk, hd)
            else:
                v, qkv_det = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    _LinearLiveSliceWorkFn.apply(x, spec.wqkv, spec.bqkv, work, Hq, 3, 2, hd),
                )
                q_r, k_r, _ = qkv_det.view(B, T, Hq, 3, hd).unbind(dim=3)
                q, k = q_r, k_r
        else:
            assert spec.wq is not None and spec.wk is not None
            with torch.no_grad():
                xd = x.detach()
                if spec.gate_in_q:
                    qg = _linear_work(xd, spec.wq, spec.bq, work).view(B, T, Hq, 2 * hd)
                    q = qg[..., :hd]
                    gate = qg[..., hd:].reshape(B, T, Hq * hd)
                else:
                    q = _linear_work(xd, spec.wq, spec.bq, work).view(B, T, Hq, hd)
                    if spec.w_gate is not None:
                        gate = _linear_work(xd, spec.w_gate, spec.b_gate, work)
            if spec.wv is None:
                v = _linear_work(x, spec.wk, spec.bk, work).view(B, T, Hk, hd)
                k = v.detach()
            else:
                with torch.no_grad():
                    k = _linear_work(x.detach(), spec.wk, spec.bk, work).view(B, T, Hk, hd)
                v = _linear_work(x, spec.wv, spec.bv, work).view(B, T, Hk, hd)

        with torch.no_grad():
            if spec.key_shift_dims > 0 and T > 0:
                ks = spec.key_shift_dims
                k = torch.cat((F.pad(k[:, :-1, :, :ks], (0, 0, 0, 0, 1, 0)), k[:, :, :, ks:]), dim=-1)
            if spec.qk_silu:
                q = F.silu(q)
                k = F.silu(k)
            q = _apply_qk_norm_ln(q, spec.q_norm)
            k = _apply_qk_norm_ln(k, spec.k_norm)
            if spec.B is not None:
                q = torch.einsum("bthk,hke->bthe", q, spec.B.to(work))
            if rope_cache is not None and spec.rope_tables is None and spec.rotary_fn is not None:
                rkey = (id(spec.rotary_fn), spec.head_dim)
                cached_r = rope_cache.get(rkey)
                if cached_r is None:
                    cached_r = _resolve_rope(spec, x, T, None, None, work)
                    rope_cache[rkey] = cached_r
                cos, sin = cached_r
            else:
                cos, sin = _resolve_rope(spec, x, T, None, None, work)
            q_rope = _apply_rope(q, cos, sin)
            k_rope = _apply_rope(k, cos, sin)
        v = _apply_qk_norm_ln(v, spec.v_norm)
        q_live: torch.Tensor | None = None
        k_live: torch.Tensor | None = None
    else:
        if spec.wqkv is not None:
            qkv = _linear_work(x, spec.wqkv, spec.bqkv, work)
            if spec.wqkv_layout == "chunked":
                q_all, k_all, v_all = qkv.split([Hq * hd, Hk * hd, Hk * hd], dim=-1)
                q, k, v = q_all.view(B, T, Hq, hd), k_all.view(B, T, Hk, hd), v_all.view(B, T, Hk, hd)
            else:
                q, k, v = qkv.view(B, T, Hq, 3, hd).unbind(dim=3)
        else:
            assert spec.wq is not None and spec.wk is not None
            if spec.gate_in_q:
                q, qg_det = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    _LinearLiveSliceWorkFn.apply(x, spec.wq, spec.bq, work, Hq, 2, 0, hd),
                )
                gate = qg_det.view(B, T, Hq, 2 * hd)[..., hd:].reshape(B, T, Hq * hd)
            else:
                q = _linear_work(x, spec.wq, spec.bq, work).view(B, T, Hq, hd)
                if spec.w_gate is not None:
                    with torch.no_grad():
                        gate = _linear_work(x.detach(), spec.w_gate, spec.b_gate, work)
            k = _linear_work(x, spec.wk, spec.bk, work).view(B, T, Hk, hd)
            v = k if spec.wv is None else _linear_work(x, spec.wv, spec.bv, work).view(B, T, Hk, hd)

        if spec.key_shift_dims > 0 and T > 0:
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

        if rope_cache is not None and spec.rope_tables is None and spec.rotary_fn is not None:
            rkey = (id(spec.rotary_fn), spec.head_dim)
            cached_r = rope_cache.get(rkey)
            if cached_r is None:
                cached_r = _resolve_rope(spec, x, T, None, None, work)
                rope_cache[rkey] = cached_r
            cos, sin = cached_r
        else:
            cos, sin = _resolve_rope(spec, x, T, None, None, work)
        q_rope = _apply_rope(q, cos, sin)  # [B, T, Hq, hd]
        k_rope = _apply_rope(k, cos, sin)  # [B, T, Hk, hd]
        q_live = q_rope
        k_live = k_rope

    qh = q_rope.transpose(1, 2)  # [B, Hq, T, hd]
    kh = k_rope.transpose(1, 2)  # [B, Hk, T, hd]
    vh = v.transpose(1, 2)       # [B, Hk, T, hd]

    pb_add: torch.Tensor | None = None
    explicit_mask_add: torch.Tensor | None = None
    with torch.no_grad():
        if spec.pos_bias is not None:
            pb = spec.pos_bias.to(work).detach()
            if pb.ndim == 3:
                pb = pb.unsqueeze(0)
            pb_add = pb[:, :, :T, :T]

        if mask is not None:
            m4 = mask
            if m4.ndim == 2:
                m4 = m4[None, None]
            elif m4.ndim == 3:
                m4 = m4.unsqueeze(1) if m4.shape[0] == B else m4.unsqueeze(0)
            if m4.dtype == torch.bool:
                explicit_mask_add = torch.zeros(m4.shape, device=x.device, dtype=work).masked_fill(
                    ~m4, float("-inf")
                )
            else:
                explicit_mask_add = m4.to(work).detach()

    eff_causal = spec.causal if explicit_mask_add is None else False
    eff_sw = spec.sliding_window if explicit_mask_add is None else None
    probs_cap: torch.Tensor | None = None

    sdpa_eligible = (
        spec.logit_softcap is None
        and pb_add is None
        and eff_sw is None
        and explicit_mask_add is None
        and not capture_internals
        and T > 0
    )
    if mode == "freeze_routing" and sdpa_eligible:
        o = F.scaled_dot_product_attention(
            qh.detach(),
            kh.detach(),
            vh,
            is_causal=eff_causal,
            scale=spec.scaling,
            enable_gqa=(Hq != Hk),
        )
    else:
        with torch.no_grad():
            if sdpa_eligible:
                o_actual = F.scaled_dot_product_attention(
                    qh.detach(),
                    kh.detach(),
                    vh.detach(),
                    is_causal=eff_causal,
                    scale=spec.scaling,
                    enable_gqa=(Hq != Hk),
                )
            else:
                o_actual, probs_cap = _chunked_attn_forward(
                    qh.detach(),
                    kh.detach(),
                    vh.detach(),
                    scaling=spec.scaling,
                    logit_softcap=spec.logit_softcap,
                    pos_bias=pb_add,
                    mask_add=explicit_mask_add,
                    causal=eff_causal,
                    sliding_window=eff_sw,
                    capture_probs=capture_internals,
                )

        if mode == "slots":
            o = _looks_softmax(
                qh,
                kh,
                vh,
                None,
                o_actual,
                spec.scaling,
                look_nodes,
                logit_softcap=spec.logit_softcap,
                pos_bias=pb_add,
                mask_add=explicit_mask_add,
                causal=eff_causal,
                sliding_window=eff_sw,
            )
        else:
            o = cast(
                torch.Tensor,
                _FreezeRoutingAttnFn.apply(
                    vh,
                    qh,
                    kh,
                    o_actual,
                    pb_add,
                    explicit_mask_add,
                    spec.scaling,
                    spec.logit_softcap,
                    eff_causal,
                    eff_sw,
                    probs_cap if capture_internals else None,
                ),
            )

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
        assert probs_cap is not None
        info["A"] = probs_cap.detach()
        info["o"] = o_flat.detach()
        if sg is not None:
            info["sg"] = sg
    return out, ov, q_live, k_live, info


class _ConservativeDeltaNetFn(torch.autograd.Function):
    """Chunked (C=32) Euler-conserving Gated DeltaNet recurrence without ``[B, Hv, T, T]`` tensors.

    Supports both ``freeze_routing`` (exact ``W0 @ M @ V`` linear in ``V``) and ``slots``
    (1/3-factor Euler decomposition across ``Q``, ``K``, ``V``).
    """

    @staticmethod
    def forward(
        ctx: Any,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
        slots: bool,
        lower_bound: float | None = None,
    ) -> torch.Tensor:
        # Q, K: [B, Hv, T, dk]; V: [B, Hv, T, dv]; beta: [B, Hv, T]; g: [B, Hv, T] or [B, Hv, T, dk].
        B, hv, T, dk = Q.shape
        dv = int(V.shape[-1])
        vec = g.ndim == 4
        ctx.T = T
        ctx.B = B
        ctx.hv = hv
        ctx.dk = dk
        ctx.dv = dv
        ctx.slots = bool(slots)
        ctx.vec = vec
        if T == 0:
            ctx.save_for_backward()
            return V.new_zeros((B, hv, 0, dv))

        BH = B * hv
        tp = ((T + CHUNK - 1) // CHUNK) * CHUNK
        n = tp // CHUNK
        pad_t = tp - T

        Q0_raw = Q.detach().reshape(BH, T, dk)
        K0_raw = K.detach().reshape(BH, T, dk)
        V0_raw = V.detach().reshape(BH, T, dv)
        bf_raw = beta.detach().reshape(BH, T)
        if pad_t:
            Q0 = F.pad(Q0_raw, (0, 0, 0, pad_t))
            K0 = F.pad(K0_raw, (0, 0, 0, pad_t))
            V0 = F.pad(V0_raw, (0, 0, 0, pad_t))
            bf = F.pad(bf_raw, (0, pad_t))
        else:
            Q0, K0, V0, bf = Q0_raw, K0_raw, V0_raw, bf_raw
        qc = Q0.unflatten(1, (n, CHUNK))
        kc = K0.unflatten(1, (n, CHUNK))
        vc = V0.unflatten(1, (n, CHUNK))
        bc = bf.unflatten(1, (n, CHUNK))
        eye = torch.eye(CHUNK, device=Q.device, dtype=Q.dtype)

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

        S = Q0.new_zeros((BH, dk, dv))
        u_chunks: list[torch.Tensor] = []
        qh_chunks: list[torch.Tensor] = []
        for c in range(n):
            v_c, b_c = vc[:, c], bc[:, c]
            cd_scale = cd[:, c, :, None] if vec else cd[:, c, None, None]
            kh_c = k_qd[:, c] @ S
            qh_chunks.append(q_qd[:, c] @ S)
            u_c = tinv[:, c] @ (b_c[..., None] * (v_c - kh_c))
            S = cd_scale * S + k_kd_t[:, c] @ u_c
            u_chunks.append(u_c)

        uc = torch.stack(u_chunks, dim=1)
        qh_all = torch.stack(qh_chunks, dim=1)
        o_out = (qh_all + qkd @ uc).flatten(1, 2)[:, :T].view(B, hv, T, dv)

        if slots:
            u_pad = uc.flatten(1, 2)
            ctx.save_for_backward(Q0, K0, u_pad, bf, gc, tinv, qkd)
        else:
            ctx.save_for_backward(Q0, K0, bf, gc, tinv, qkd)
        return o_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "_ConservativeDeltaNetFn does not support higher-order differentiation (create_graph=True)"
            )
        T: int = ctx.T
        B: int = ctx.B
        hv: int = ctx.hv
        slots: bool = ctx.slots
        vec: bool = ctx.vec
        need_q = slots and bool(ctx.needs_input_grad[0])
        need_k = slots and bool(ctx.needs_input_grad[1])
        need_v = bool(ctx.needs_input_grad[2])
        if T == 0:
            dk: int = ctx.dk
            dv: int = ctx.dv
            return (
                grad_out.new_zeros((B, hv, 0, dk)) if need_q else None,
                grad_out.new_zeros((B, hv, 0, dk)) if need_k else None,
                grad_out.new_zeros((B, hv, 0, dv)) if need_v else None,
                None,
                None,
                None,
                None,
            )
        if slots:
            Q0, K0, u_pad, bf, gc, tinv, qkd = ctx.saved_tensors
        else:
            Q0, K0, bf, gc, tinv, qkd = ctx.saved_tensors
            u_pad = None

        BH, tp, dk = Q0.shape
        dv = int(grad_out.shape[-1])
        n = tp // CHUNK
        pad_t = tp - T

        with torch.no_grad():
            go = grad_out if grad_out.dtype == Q0.dtype else grad_out.to(Q0.dtype)
            go_raw = go.reshape(BH, T, dv)
            go_pad = F.pad(go_raw, (0, 0, 0, pad_t)) if pad_t else go_raw
            qc = Q0.unflatten(1, (n, CHUNK))
            kc = K0.unflatten(1, (n, CHUNK))
            bc = bf.unflatten(1, (n, CHUNK))
            goc = go_pad.unflatten(1, (n, CHUNK))

            uc = u_pad.unflatten(1, (n, CHUNK)) if u_pad is not None else None

            A = Q0.new_zeros((BH, dk, dv)) if need_v else None
            B_adj = Q0.new_zeros((BH, dk, dv)) if need_k else None

            gq_list: list[torch.Tensor | None] = [None] * n
            gk_list: list[torch.Tensor | None] = [None] * n
            gv_list: list[torch.Tensor | None] = [None] * n

            inv3 = 1.0 / 3.0 if slots else 1.0
            if vec:
                leaf: int = ctx.vec_leaf
                gc_c = gc.unflatten(1, (n, CHUNK))
                qd, kd, cd = _decays_vec(gc)
                k_qd = kc * qd
                k_kd = kc * kd
                q_qd = qc * qd

                p_all = (goc @ uc.mT) if ((need_q or need_k) and uc is not None) else None
                HALF = CHUNK // 2
                if p_all is not None and leaf >= CHUNK:
                    mid = 0.5 * (gc_c[..., :1, :] + gc_c[..., -1:, :])
                    e_pos = (gc_c - mid).exp()
                    e_neg = e_pos.reciprocal()
                    p_tril = p_all.tril(0)
                    p_k = (e_pos * (p_tril @ (kc * e_neg))) if need_q else None
                    p_t_q = (e_neg * (p_tril.mT @ (qc * e_pos))) if need_k else None
                elif p_all is not None and leaf == HALF:
                    gc_2 = gc_c.view(BH, n, 2, HALF, dk)
                    mid2 = 0.5 * (gc_2[..., :1, :] + gc_2[..., -1:, :])
                    ep2 = (gc_2 - mid2).exp()
                    en2 = ep2.reciprocal()
                    g_piv = gc_2[:, :, 0, -1:, :]
                    e_l = (g_piv - gc_2[:, :, 0]).exp()
                    e_r = (gc_2[:, :, 1] - g_piv).exp()
                    p_d = torch.stack((p_all[:, :, :HALF, :HALF].tril(0), p_all[:, :, HALF:, HALF:].tril(0)), dim=2)
                    p_10 = p_all[:, :, HALF:, :HALF]
                    if need_q:
                        kc_2 = kc.view(BH, n, 2, HALF, dk)
                        pk_d = ep2 * (p_d @ (kc_2 * en2))
                        pk_rl = e_r * (p_10 @ (kc_2[:, :, 0] * e_l))
                        p_k = torch.cat((pk_d[:, :, 0], pk_d[:, :, 1] + pk_rl), dim=2)
                    else:
                        p_k = None
                    if need_k:
                        qc_2 = qc.view(BH, n, 2, HALF, dk)
                        ptq_d = en2 * (p_d.mT @ (qc_2 * ep2))
                        ptq_rl = e_l * (p_10.mT @ (qc_2[:, :, 1] * e_r))
                        p_t_q = torch.cat((ptq_d[:, :, 0] + ptq_rl, ptq_d[:, :, 1]), dim=2)
                    else:
                        p_t_q = None
                else:
                    p_k = _vec_apply(p_all, kc, gc_c, strict=False, leaf=leaf) if (need_q and p_all is not None) else None
                    p_t_q = _vec_apply_t(p_all, qc, gc_c, strict=False, leaf=leaf) if (need_k and p_all is not None) else None

                if need_q and uc is not None and p_k is not None:
                    hku = Q0.new_zeros((BH, dk, dv))
                    for c in range(n):
                        gq_list[c] = (p_k[:, c] + (goc[:, c] @ hku.mT) * qd[:, c]) * inv3
                        hku = cd[:, c, :, None] * hku + k_kd[:, c].mT @ uc[:, c]

                if need_v or need_k:
                    q_qd_t_go = q_qd.mT @ goc
                    qkd_t_go = (qkd.mT @ goc) if need_v else None
                    for c in reversed(range(n)):
                        if need_v and A is not None and qkd_t_go is not None:
                            rhs = qkd_t_go[:, c] + k_kd[:, c] @ A
                            gr = tinv[:, c].mT @ rhs
                            rv = bc[:, c, :, None] * gr
                            gv_list[c] = rv * inv3 if slots else rv
                            A = cd[:, c, :, None] * A + q_qd_t_go[:, c] - k_qd[:, c].mT @ rv

                        if need_k and uc is not None and p_t_q is not None and B_adj is not None:
                            gk_list[c] = (p_t_q[:, c] + (uc[:, c] @ B_adj.mT) * kd[:, c]) * inv3
                            B_adj = cd[:, c, :, None] * B_adj + q_qd_t_go[:, c]
            else:
                dec, qd, kd, cd = _decays_local(gc)
                k_qd = kc * qd[..., None]
                k_kd = kc * kd[..., None]
                q_qd = qc * qd[..., None]

                p_all = ((goc @ uc.mT) * dec) if ((need_q or need_k) and uc is not None) else None

                if need_q and uc is not None and p_all is not None:
                    p_k = p_all @ kc
                    go_qd = goc * qd[..., None]
                    hku = Q0.new_zeros((BH, dk, dv))
                    for c in range(n):
                        gq_list[c] = (p_k[:, c] + go_qd[:, c] @ hku.mT) * inv3
                        hku = cd[:, c, None, None] * hku + k_kd[:, c].mT @ uc[:, c]

                if need_v or need_k:
                    q_qd_t_go = q_qd.mT @ goc
                    qkd_t_go = (qkd.mT @ goc) if need_v else None
                    p_t_q = (p_all.mT @ qc) if (need_k and p_all is not None) else None
                    u_kd = (uc * kd[..., None]) if (need_k and uc is not None) else None

                    for c in reversed(range(n)):
                        if need_v and A is not None and qkd_t_go is not None:
                            rhs = qkd_t_go[:, c] + k_kd[:, c] @ A
                            gr = tinv[:, c].mT @ rhs
                            rv = bc[:, c, :, None] * gr
                            gv_list[c] = rv * inv3 if slots else rv
                            A = cd[:, c, None, None] * A + q_qd_t_go[:, c] - k_qd[:, c].mT @ rv

                        if need_k and p_t_q is not None and u_kd is not None and B_adj is not None:
                            gk_list[c] = (p_t_q[:, c] + u_kd[:, c] @ B_adj.mT) * inv3
                            B_adj = cd[:, c, None, None] * B_adj + q_qd_t_go[:, c]

            gq = (
                torch.stack(cast(list[torch.Tensor], gq_list), dim=1).flatten(1, 2)[:, :T].view(B, hv, T, dk)
                if need_q
                else None
            )
            gk = (
                torch.stack(cast(list[torch.Tensor], gk_list), dim=1).flatten(1, 2)[:, :T].view(B, hv, T, dk)
                if need_k
                else None
            )
            gv = (
                torch.stack(cast(list[torch.Tensor], gv_list), dim=1).flatten(1, 2)[:, :T].view(B, hv, T, dv)
                if need_v
                else None
            )

        return gq, gk, gv, None, None, None, None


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

    if mode == "freeze_routing":
        qk_dim = 2 * spec.key_dim
        with torch.no_grad():
            xd = x.detach()
            mixed_qk = _linear_work(xd, spec.w_qkv[:qk_dim], None, work)
            conv_qk = _causal_depthwise_conv_diff(mixed_qk, spec.conv_w[:qk_dim].to(work))
            cq, ck = conv_qk.split([spec.key_dim, spec.key_dim], dim=-1)
        mixed_v = _linear_work(x, spec.w_qkv[qk_dim:], None, work)
        cv = _causal_depthwise_conv_diff(mixed_v, spec.conv_w[qk_dim:].to(work))
    else:
        mixed = _linear_work(x, spec.w_qkv, None, work)
        conv_out = _causal_depthwise_conv_diff(mixed, spec.conv_w.to(work))
        cq, ck, cv = conv_out.split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)

    v = relp_silu(cv, rules="relp").view(B, T, hv, dv)
    if spec.gate_act == "sigmoid":
        with torch.no_grad():
            z = _linear_work(x.detach(), spec.w_z, None, work).view(B, T, hv, dv)
    else:
        z = _linear_work(x, spec.w_z, None, work).view(B, T, hv, dv)
    with torch.no_grad():
        xd = x.detach()
        beta = spec.beta_scale * torch.sigmoid(_linear_work(xd, spec.w_b, None, work))
        g, _ = _delta_decay(
            _linear_work(xd, spec.w_a, None, work),
            spec.A_log,
            spec.dt_bias,
            hv=hv,
            dk=dk,
            vector_decay=spec.vector_decay,
            lower_bound=spec.decay_lower_bound,
            work=work,
        )

    # Exact unit-L2 keys & scaled queries (with LN-rule scale held constant in slots mode).
    qh_live: torch.Tensor | None = None
    kh_live: torch.Tensor | None = None
    if mode == "slots":
        q_silu = relp_silu(cq, rules="relp").view(B, T, hk, dk)
        k_silu = relp_silu(ck, rules="relp").view(B, T, hk, dk)
        rq0 = torch.rsqrt(q_silu.detach().pow(2).sum(dim=-1, keepdim=True) + spec.eps).detach()
        rk0 = torch.rsqrt(k_silu.detach().pow(2).sum(dim=-1, keepdim=True) + spec.eps).detach()
        qh_raw = q_silu * rq0 * (dk**-0.5)
        kh_raw = k_silu * rk0
        qh_live, kh_live = qh_raw, kh_raw
        q_use = torch.einsum("bthk,hke->bthe", qh_raw, spec.B.to(work)) if spec.B is not None else qh_raw
        k_use = kh_raw
    else:
        q_act0 = F.silu(cq.detach()).view(B, T, hk, dk)
        k_act0 = F.silu(ck.detach()).view(B, T, hk, dk)
        rq0 = torch.rsqrt(q_act0.pow(2).sum(dim=-1, keepdim=True) + spec.eps).detach()
        rk0 = torch.rsqrt(k_act0.pow(2).sum(dim=-1, keepdim=True) + spec.eps).detach()
        q_unit0 = q_act0 * rq0
        if spec.B is not None:
            q_unit0 = torch.einsum("bthk,hke->bthe", q_unit0, spec.B.to(work))
        q_use = (q_unit0 * (dk**-0.5)).detach()
        k_use = (k_act0 * rk0).detach()

    Q = q_use.transpose(1, 2)
    K = k_use.transpose(1, 2)
    if rep > 1:
        Q = Q.repeat_interleave(rep, dim=1)  # [B, Hv, T, dk]
        K = K.repeat_interleave(rep, dim=1)
    V = v.transpose(1, 2)  # [B, Hv, T, dv]
    bt = beta.transpose(1, 2)
    gt = g.transpose(1, 2)

    W0: torch.Tensor | None = None
    M: torch.Tensor | None = None
    if T == 0:
        o = v.new_zeros((B, 0, hv, dv))
        if capture_internals:
            W0 = Q.new_zeros((B, hv, 0, 0))
            M = Q.new_zeros((B, hv, 0, 0))
    elif T > _DELTA_CHUNK_THRESHOLD:
        o_h = cast(
            torch.Tensor,
            _ConservativeDeltaNetFn.apply(Q, K, V, bt, gt, mode == "slots", spec.decay_lower_bound),
        )
        o = o_h.transpose(1, 2)  # [B, T, Hv, dv]
        if capture_internals:
            with torch.no_grad():
                Q0, K0 = Q.detach(), K.detach()
                eye = torch.eye(T, device=x.device, dtype=work)
                if spec.vector_decay:
                    gt_c = gt.clamp_min(-105.0) if work == torch.float32 else gt
                    gc = gt_c.cumsum(dim=2)
                    leaf_c = _vec_choose_leaf(gc, lower_bound=spec.decay_lower_bound)
                    Lm = eye + bt[..., None] * _vec_gram(K0, K0, gc, strict=True, leaf=leaf_c)
                    W0 = _vec_gram(Q0, K0, gc, strict=False, leaf=leaf_c)
                else:
                    gt_c = gt.clamp_min(-105.0) if work == torch.float32 else gt
                    gc = gt_c.cumsum(dim=-1)
                    ar = torch.arange(T, device=x.device)
                    gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(ar[None, :] > ar[:, None], float("-inf")).exp()
                    Lm = eye + bt[..., None] * torch.matmul(K0, K0.transpose(-1, -2)) * gam * (ar[None, :] < ar[:, None])
                    W0 = torch.matmul(Q0, K0.transpose(-1, -2)) * gam
                M = _unit_tril_inv(Lm) * bt[..., None, :]
    else:
        Q0, K0 = Q.detach(), K.detach()
        eye = torch.eye(T, device=x.device, dtype=work)
        if spec.vector_decay:
            gt_s = gt.clamp_min(-105.0) if work == torch.float32 else gt
            gc = gt_s.cumsum(dim=2)  # [B, Hv, T, dk]
            leaf_s = _vec_choose_leaf(gc, lower_bound=spec.decay_lower_bound)
            Lm = eye + bt[..., None] * _vec_gram(K0, K0, gc, strict=True, leaf=leaf_s)
            M = _unit_tril_inv(Lm) * bt[..., None, :]
            U = torch.matmul(M, V)  # [B, Hv, T, dv], strictly linear in v
            W0 = _vec_gram(Q0, K0, gc, strict=False, leaf=leaf_s)
            o_actual = torch.matmul(W0, U).transpose(1, 2)  # [B, T, Hv, dv]

            if mode == "slots":
                U0 = U.detach()
                o_lin = (
                    torch.matmul(_vec_gram(Q, K0, gc, strict=False, leaf=leaf_s), U0)
                    + torch.matmul(_vec_gram(Q0, K, gc, strict=False, leaf=leaf_s), U0)
                    + torch.matmul(W0, U)
                ) / 3.0
                o_lin = o_lin.transpose(1, 2)
                o = o_actual.detach() + (o_lin - o_lin.detach())
            else:
                o = o_actual
        else:
            gt_s = gt.clamp_min(-105.0) if work == torch.float32 else gt
            gc = gt_s.cumsum(dim=-1)  # [B, Hv, T]
            ar = torch.arange(T, device=x.device)
            gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(ar[None, :] > ar[:, None], float("-inf")).exp()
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
    o_w = None if spec.out_norm is None else spec.out_norm.effective_weight(work)
    r0 = torch.rsqrt(o.detach().pow(2).mean(dim=-1, keepdim=True) + o_eps).detach()
    on = o * r0 if o_w is None else o_w * o * r0

    sg: torch.Tensor | None = None
    if spec.gate_act == "sigmoid":
        sg = torch.sigmoid(z).detach()
        y = on * sg
    else:
        sz = relp_silu(z, rules="relp")
        y = relp_half(on, sz, beta_a=0.5, beta_b=0.5, rules="relp")

    ov = y.reshape(B, T, hv * dv)
    out = _linear_work(ov, spec.w_out, None, work)

    info: dict[str, torch.Tensor] = {}
    if capture_internals:
        assert W0 is not None and M is not None
        C_mat = torch.matmul(W0, M).detach()
        info["A"] = C_mat
        info["C"] = C_mat
        info["o"] = o.detach().reshape(B, T, hv * dv)
        info["phi"] = torch.sigmoid(cv.detach())
        info["r"] = r0.squeeze(-1)
        if sg is not None:
            info["sg"] = sg.reshape(B, T, hv * dv)
    return out, ov, qh_live, kh_live, info


def _make_moe_sorted_rel_hooks(
    store: list[torch.Tensor | None],
    idx: int,
    B: int,
    T: int,
    k: int,
    I: int,
    inv_order: torch.Tensor,
    h_ord_det: torch.Tensor,
    sh_det: torch.Tensor | None,
    release_flag: list[bool],
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None] | None]:
    """Compute MoE slot-ordered relevance in backward hooks without double gather/scatter in forward."""
    sh_dim = 0 if sh_det is None else int(sh_det.shape[-1])
    total_w = k * I + sh_dim
    routed_box: list[torch.Tensor | None] = [h_ord_det]
    inv_box: list[torch.Tensor | None] = [inv_order]

    def _routed_hook(grad: torch.Tensor) -> None:
        h_det = routed_box[0]
        inv_o = inv_box[0]
        if h_det is None or inv_o is None:
            return
        rel_routed = (h_det * grad)[inv_o].view(B, T, k * I)
        if release_flag[0]:
            routed_box[0] = None
            inv_box[0] = None
        prev = store[idx]
        if sh_dim == 0:
            store[idx] = rel_routed if prev is None else (prev + rel_routed)
        else:
            if prev is None:
                buf = rel_routed.new_zeros((B, T, total_w))
                buf[..., : k * I] = rel_routed
                store[idx] = buf
            else:
                prev[..., : k * I] = prev[..., : k * I] + rel_routed

    if sh_det is None:
        return _routed_hook, None

    sh_box: list[torch.Tensor | None] = [sh_det]

    def _shared_hook(grad: torch.Tensor) -> None:
        s_det = sh_box[0]
        if s_det is None:
            return
        rel_sh = (s_det * grad).view(B, T, sh_dim)
        if release_flag[0]:
            sh_box[0] = None
        prev = store[idx]
        if prev is None:
            buf = rel_sh.new_zeros((B, T, total_w))
            buf[..., k * I :] = rel_sh
            store[idx] = buf
        else:
            prev[..., k * I :] = prev[..., k * I :] + rel_sh

    return _routed_hook, _shared_hook


def _conservative_mlp(
    x: torch.Tensor,
    spec: DenseMLPSpec | MoESpec,
    *,
    hook_store: list[torch.Tensor | None] | None = None,
    hook_idx: int = 0,
    release_flag: list[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Conservative dense or sparse MoE MLP returning ``(out [B, T, d], hidden_act, moe_idx)``.

    For sparse MoE layers, ``hidden_act`` stores only the active routed slots
    ``[B, T, top_k * I (+ shared_dim)]`` rather than a dense ``[B, T, E * I]`` allocation.
    When ``hook_store`` is provided on sparse MoE, avoids the forward/backward double gather/scatter
    by keeping routed hidden states in expert-sorted order and applying ``inv_order`` in the hook.
    """
    work = promote_work_dtype(x.dtype)
    if isinstance(spec, DenseMLPSpec):
        g = _linear_work(x, spec.wg, spec.bg, work)
        if spec.wu is None:
            h = relp_act(g, spec.act_name, rules="relp")
        else:
            u = _linear_work(x, spec.wu, spec.bu, work)
            save_dtype = torch.bfloat16 if spec.wd.dtype == torch.bfloat16 else work
            h = cast(torch.Tensor, _RelpGatedHalfFn.apply(g, u, spec.act_name, save_dtype))
        return _linear_work(h, spec.wd, spec.bd, work), h, None

    B, T, D = x.shape
    BT = B * T
    xf = x.reshape(BT, D).to(work)
    with torch.no_grad():
        logits = _linear_work(xf.detach(), spec.router_w, spec.router_b, work)
        probs = torch.softmax(logits, dim=-1)
        top_w, top_idx = torch.topk(probs, k=spec.top_k, dim=-1)
        if spec.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    top_w = top_w.detach()

    k = spec.top_k
    I = spec.intermediate_dim
    E = spec.num_experts

    active: list[tuple[int, int, int]] = []
    offs: torch.Tensor | None = None
    use_gmm = BT > 0 and _grouped_mm_compatible(xf, spec.gate_up_proj, spec.down_proj)
    save_dtype = torch.bfloat16 if spec.down_proj.dtype == torch.bfloat16 else work
    keep_sorted = hook_store is not None and BT > 0

    if BT == 0:
        order = torch.empty(0, dtype=torch.long, device=x.device)
        inv_order = order
        pos_ord = order
        h_ord: torch.Tensor | None = None
        h_slots: torch.Tensor | None = xf.sum(dim=-1).reshape(0, 1, 1).expand(0, k, I)
    else:
        flat_idx = top_idx.reshape(-1)
        order = torch.argsort(flat_idx, stable=True)
        inv_order = torch.empty_like(order)
        inv_order.index_copy_(0, order, torch.arange(order.numel(), device=order.device))
        pos_ord = order // k
        x_ord = xf.index_select(0, pos_ord)
        w_ord = top_w.reshape(-1).index_select(0, order)

        counts_t = torch.zeros(E, device=flat_idx.device, dtype=torch.int32)
        counts_t.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))
        if use_gmm:
            offs = counts_t.cumsum(0, dtype=torch.int32)
            gu = cast(torch.Tensor, _GroupedLinearWorkFn.apply(x_ord, spec.gate_up_proj, offs, work))
            gate, up = gu.chunk(2, dim=-1)
            h_ord = cast(torch.Tensor, _RelpGatedHalfFn.apply(gate, up, spec.act_name, save_dtype)) * w_ord[:, None]
        else:
            counts: list[int] = counts_t.tolist()
            gu_parts: list[torch.Tensor] = []
            start = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                end = start + cnt
                gu_parts.append(_linear_work(x_ord[start:end], spec.gate_up_proj[e], None, work))
                active.append((e, start, end))
                start = end
            gate, up = torch.cat(gu_parts, dim=0).chunk(2, dim=-1)
            h_ord = cast(torch.Tensor, _RelpGatedHalfFn.apply(gate, up, spec.act_name, save_dtype)) * w_ord[:, None]
        h_slots = None if keep_sorted else h_ord.index_select(0, inv_order).view(BT, k, I)

    sh_h: torch.Tensor | None = None
    if spec.shared_expert is not None:
        sh_spec = spec.shared_expert
        g_sh = _linear_work(xf, sh_spec.wg, sh_spec.bg, work)
        if sh_spec.wu is None:
            sh_h = relp_act(g_sh, sh_spec.act_name, rules="relp")
        else:
            u_sh = _linear_work(xf, sh_spec.wu, sh_spec.bu, work)
            sh_save_dt = torch.bfloat16 if sh_spec.wd.dtype == torch.bfloat16 else work
            sh_h = cast(torch.Tensor, _RelpGatedHalfFn.apply(g_sh, u_sh, sh_spec.act_name, sh_save_dt))
        if spec.shared_expert_gate_w is not None:
            with torch.no_grad():
                sg = torch.sigmoid(_linear_work(xf.detach(), spec.shared_expert_gate_w, None, work))
            sh_h = sh_h * sg

    if keep_sorted:
        assert h_ord is not None and hook_store is not None
        r_hook, s_hook = _make_moe_sorted_rel_hooks(
            hook_store,
            hook_idx,
            B,
            T,
            k,
            I,
            inv_order,
            h_ord.detach(),
            None if sh_h is None else sh_h.detach(),
            [False] if release_flag is None else release_flag,
        )
        if h_ord.requires_grad:
            h_ord.register_hook(r_hook)
        if sh_h is not None and s_hook is not None and sh_h.requires_grad:
            sh_h.register_hook(s_hook)
        if use_gmm:
            assert offs is not None
            eo = cast(torch.Tensor, _GroupedLinearWorkFn.apply(h_ord, spec.down_proj, offs, work))
            out = eo.new_zeros((BT, D)).index_add(0, pos_ord, eo)
        else:
            eo_parts = [
                _linear_work(h_ord[s:e_end], spec.down_proj[e], None, work)
                for e, s, e_end in active
            ]
            eo_all = torch.cat(eo_parts, dim=0)
            out = eo_all.new_zeros((BT, D)).index_add(0, pos_ord, eo_all)
        if spec.shared_expert is not None:
            assert sh_h is not None
            out = out + _linear_work(sh_h, spec.shared_expert.wd, spec.shared_expert.bd, work)
        return out.view(B, T, D), h_ord, top_idx.view(B, T, k).detach()

    assert h_slots is not None
    if sh_h is not None:
        h_active_2d = torch.cat((h_slots.reshape(BT, k * I), sh_h), dim=-1)
    else:
        h_active_2d = h_slots.reshape(BT, k * I)

    # View as [B, T, w_act] BEFORE down_proj so retaining grad / registering hook captures exact active relevances.
    w_act = h_active_2d.shape[-1]
    h_active_3d = h_active_2d.view(B, T, w_act)
    if hook_store is not None:
        if h_active_3d.requires_grad:
            h_active_3d.register_hook(
                _make_rel_hook(
                    hook_store,
                    hook_idx,
                    h_active_3d.detach(),
                    [False] if release_flag is None else release_flag,
                )
            )
        elif BT == 0:
            hook_store[hook_idx] = h_active_3d.detach().new_zeros((B, T, w_act))
    h_active_flat = h_active_3d.reshape(BT, w_act)
    if BT == 0:
        out = h_active_flat[:, : k * I].sum(dim=-1, keepdim=True).expand(0, D)
    elif use_gmm:
        assert offs is not None
        h_routed_ord = h_active_flat[:, : k * I].reshape(BT * k, I).index_select(0, order)
        eo = cast(torch.Tensor, _GroupedLinearWorkFn.apply(h_routed_ord, spec.down_proj, offs, work))
        out = eo.new_zeros((BT, D)).index_add(0, pos_ord, eo)
    else:
        h_routed_ord = h_active_flat[:, : k * I].reshape(BT * k, I).index_select(0, order)
        eo_parts = [
            _linear_work(h_routed_ord[s:e_end], spec.down_proj[e], None, work)
            for e, s, e_end in active
        ]
        eo_all = torch.cat(eo_parts, dim=0)
        out = eo_all.new_zeros((BT, D)).index_add(0, pos_ord, eo_all)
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


def _make_rel_hook(
    store: list[torch.Tensor | None],
    idx: int,
    act_det: torch.Tensor,
    release_flag: list[bool],
) -> Callable[[torch.Tensor], None]:
    """Compute ``act * grad`` on-the-fly during backward without pinning ``.grad`` via ``retain_grad()``."""
    act_box: list[torch.Tensor | None] = [act_det]

    def _hook(grad: torch.Tensor) -> None:
        act = act_box[0]
        if act is None:
            return
        term = act * grad
        if release_flag[0]:
            act_box[0] = None
        prev = store[idx]
        store[idx] = term if prev is None else (prev + term)

    return _hook


class _ResidCutFn(torch.autograd.Function):
    """Zero-copy identity pass-through isolating a residual cut node for hook-based relevance capture."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return grad_out


def _make_resid_rel_hook(
    store: list[torch.Tensor | None],
    idx: int,
    act_det: torch.Tensor,
    release_flag: list[bool],
) -> Callable[[torch.Tensor], None]:
    """Accumulate ``(act * grad).sum(dim=-1)`` on-the-fly without pinning ``[B, T, d]`` gradients."""
    act_box: list[torch.Tensor | None] = [act_det]

    def _hook(grad: torch.Tensor) -> None:
        act = act_box[0]
        if act is None:
            return
        term = (act * grad).sum(dim=-1)
        if release_flag[0]:
            act_box[0] = None
        prev = store[idx]
        store[idx] = term if prev is None else (prev + term)

    return _hook


def _make_dict_rel_hook(
    store: dict[int, torch.Tensor | None],
    key: int,
    act_det: torch.Tensor,
    release_flag: list[bool],
) -> Callable[[torch.Tensor], None]:
    """Accumulate ``act * grad`` into a layer-keyed dict without calling ``retain_grad()``."""
    act_box: list[torch.Tensor | None] = [act_det]

    def _hook(grad: torch.Tensor) -> None:
        act = act_box[0]
        if act is None:
            return
        term = act * grad
        if release_flag[0]:
            act_box[0] = None
        prev = store.get(key)
        store[key] = term if prev is None else (prev + term)

    return _hook


class TraceSession:
    """Reusable conservative RelP forward pass for multi-target backward sweeps (candidate logits, node roots)."""

    def __init__(
        self,
        *,
        spec: StackSpec,
        work: torch.dtype,
        unbatched: bool,
        capture_internals: bool,
        capture_grads: bool = False,
        emb: torch.Tensor,
        hf: torch.Tensor,
        h_pre_final: torch.Tensor,
        resid_cuts: list[list[torch.Tensor]],
        mlp_caps: list[torch.Tensor | None],
        ov_caps: list[torch.Tensor | None],
        qh_caps: dict[int, torch.Tensor],
        kh_caps: dict[int, torch.Tensor],
        captures: dict[str, Any],
        mlp_hook_rels: list[torch.Tensor | None] | None = None,
        ov_hook_rels: list[torch.Tensor | None] | None = None,
        resid_hook_rels: list[torch.Tensor | None] | None = None,
        qh_hook_rels: dict[int, torch.Tensor | None] | None = None,
        kh_hook_rels: dict[int, torch.Tensor | None] | None = None,
        release_hooks: list[bool] | None = None,
    ) -> None:
        self.spec = spec
        self.work = work
        self.unbatched = unbatched
        self.capture_internals = capture_internals
        self.capture_grads = capture_grads or capture_internals
        self.emb = emb
        self.hf = hf
        self.h_pre_final = h_pre_final
        self.resid_cuts = resid_cuts
        self.mlp_caps = mlp_caps
        self.ov_caps = ov_caps
        self.qh_caps = qh_caps
        self.kh_caps = kh_caps
        self._captures = captures
        self._mlp_hook_rels = mlp_hook_rels
        self._ov_hook_rels = ov_hook_rels
        self._resid_hook_rels = resid_hook_rels
        self._qh_hook_rels = qh_hook_rels
        self._kh_hook_rels = kh_hook_rels
        self._release_hooks = [False] if release_hooks is None else release_hooks

    def _zero_grads(self) -> None:
        self.emb.grad = None
        if self.hf.retains_grad or self.hf.is_leaf:
            self.hf.grad = None
        if self.h_pre_final.retains_grad or self.h_pre_final.is_leaf:
            self.h_pre_final.grad = None
        if self._resid_hook_rels is not None:
            for i in range(len(self._resid_hook_rels)):
                self._resid_hook_rels[i] = None
        for cut in self.resid_cuts:
            for t in cut:
                if t.retains_grad or t.is_leaf:
                    t.grad = None
        if self.capture_grads:
            for m in self.mlp_caps:
                if m is not None and (m.retains_grad or m.is_leaf):
                    m.grad = None
            for o in self.ov_caps:
                if o is not None and (o.retains_grad or o.is_leaf):
                    o.grad = None
        else:
            if self._mlp_hook_rels is not None:
                for i in range(len(self._mlp_hook_rels)):
                    self._mlp_hook_rels[i] = None
            if self._ov_hook_rels is not None:
                for i in range(len(self._ov_hook_rels)):
                    self._ov_hook_rels[i] = None
        if self._qh_hook_rels is not None:
            self._qh_hook_rels.clear()
        if self._kh_hook_rels is not None:
            self._kh_hook_rels.clear()
        for q in self.qh_caps.values():
            if q.retains_grad or q.is_leaf:
                q.grad = None
        for k in self.kh_caps.values():
            if k.retains_grad or k.is_leaf:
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
        self._release_hooks[0] = not retain_graph
        with torch.inference_mode(False), torch.enable_grad(), no_tf32():
            target.backward(retain_graph=retain_graph)

        with torch.no_grad():
            emb_grad = self.emb.grad
            if emb_grad is not None:
                emb_rel = (self.emb.detach() * emb_grad).sum(dim=-1)
            else:
                emb_rel = self.emb.new_zeros(self.emb.shape[:-1])

            resid_rows: list[torch.Tensor] = []
            active_cut_mask: list[bool] = []
            if self._resid_hook_rels is not None:
                for i, acc in enumerate(self._resid_hook_rels):
                    if acc is not None:
                        resid_rows.append(acc)
                        active_cut_mask.append(True)
                    else:
                        resid_rows.append(torch.zeros_like(emb_rel))
                        active_cut_mask.append(False)
                    self._resid_hook_rels[i] = None
            else:
                for cut in self.resid_cuts:
                    acc = None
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
            if self.capture_grads or self._mlp_hook_rels is None or self._ov_hook_rels is None:
                mlp_rel = [None if m is None or m.grad is None else (m.detach() * m.grad) for m in self.mlp_caps]
                ov_rel = [None if o is None or o.grad is None else (o.detach() * o.grad) for o in self.ov_caps]
            else:
                mlp_rel = list(self._mlp_hook_rels)
                ov_rel = list(self._ov_hook_rels)
                for i in range(len(self._mlp_hook_rels)):
                    self._mlp_hook_rels[i] = None
                for i in range(len(self._ov_hook_rels)):
                    self._ov_hook_rels[i] = None
            if self._qh_hook_rels is not None and self._kh_hook_rels is not None and not self.capture_grads:
                q_rel = {l: t for l, t in self._qh_hook_rels.items() if t is not None}
                k_rel = {l: t for l, t in self._kh_hook_rels.items() if t is not None}
                self._qh_hook_rels.clear()
                self._kh_hook_rels.clear()
            else:
                q_rel = {l: (q.detach() * q.grad) for l, q in self.qh_caps.items() if q.grad is not None}
                k_rel = {l: (k.detach() * k.grad) for l, k in self.kh_caps.items() if k.grad is not None}

            target_t = target.detach().to(device=emb_rel.device, dtype=emb_rel.dtype).reshape(())
            emb_sum_t = emb_rel.sum().reshape(())
            active_indices = [idx for idx, ok in enumerate(active_cut_mask) if ok]
            if active_indices:
                active_resid = resid_rel[active_indices]
                resid_sums = active_resid.sum(dim=tuple(range(1, active_resid.ndim)))
                resid_err_t = (resid_sums - target_t).abs().max().reshape(())
            else:
                resid_err_t = target_t.new_zeros(())
            target_val, emb_sum_val, resid_err = (
                float(v) for v in torch.stack((target_t, emb_sum_t, resid_err_t)).tolist()
            )
            emb_err = abs(emb_sum_val - target_val)
            cons_err = max(emb_err, resid_err)

            mlp_act: list[torch.Tensor | None] = []
            mlp_grad: list[torch.Tensor | None] = []
            ov_act: list[torch.Tensor | None] = []
            ov_grad: list[torch.Tensor | None] = []
            captures: dict[str, Any] = {}
            if self.capture_grads:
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
            if self.capture_internals:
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
        with torch.inference_mode(False), torch.enable_grad(), no_tf32():
            if target_vec is None:
                if self.spec.unembed_weight is None:
                    raise ValueError("Provide target_vec or a StackSpec with unembed_weight")
                if target_tokens is not None:
                    plus_id, minus_id = target_tokens
                    dvec_w = (
                        self.spec.unembed_weight[plus_id].detach().to(device=self.hf.device, dtype=self.work)
                        - self.spec.unembed_weight[minus_id].detach().to(device=self.hf.device, dtype=self.work)
                    )
                elif target_token is not None:
                    dvec_w = self.spec.unembed_weight[target_token].detach().to(device=self.hf.device, dtype=self.work)
                else:
                    raise ValueError("One of target_vec, target_tokens, or target_token must be provided")
                if self.spec.unembed_scale != 1.0:
                    dvec_w = dvec_w * self.spec.unembed_scale
            else:
                dvec_w = target_vec.detach().to(device=self.hf.device, dtype=self.work)
            if dvec_w.is_inference():
                dvec_w = dvec_w.clone()
            if isinstance(target_pos, int):
                hf_sel = self.hf[:, target_pos, :]
            elif target_pos.ndim == 0:
                hf_sel = self.hf[:, int(target_pos.item()), :]
            else:
                rows_idx = torch.arange(self.hf.shape[0], device=self.hf.device)
                pos_idx = target_pos.to(device=self.hf.device, dtype=torch.long)
                if pos_idx.is_inference():
                    pos_idx = pos_idx.clone()
                hf_sel = self.hf[rows_idx, pos_idx]
            T_tensor = (hf_sel * dvec_w).sum()
        return self.backward(T_tensor, retain_graph=retain_graph, cov_pos=target_pos)


def _det(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else t.detach()


def _detach_norm(n: NormSpec | None) -> NormSpec | None:
    if n is None:
        return None
    return replace(n, weight=_det(n.weight), bias=_det(n.bias))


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
                router_b=_det(mlp.router_b),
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
                attn_gain=blk.attn_gain.detach() if isinstance(blk.attn_gain, torch.Tensor) else blk.attn_gain,
                mlp_gain=blk.mlp_gain.detach() if isinstance(blk.mlp_gain, torch.Tensor) else blk.mlp_gain,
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
    capture_grads: bool = False,
) -> TraceSession:
    """Build a reusable :class:`TraceSession` with one conservative RelP forward pass."""
    if mode not in ("freeze_routing", "slots"):
        raise ValueError(f"mode must be 'freeze_routing' or 'slots', got {mode!r}")
    if getattr(model_or_spec, "_offload", None) is not None:
        raise ValueError(
            "begin_trace/trace does not support host-offloaded models (model._offload is set); "
            "pass a resident model or StackSpec"
        )
    raw_spec = model_or_spec if isinstance(model_or_spec, StackSpec) else from_module(model_or_spec)
    spec = _detach_spec(raw_spec)

    n_layers = spec.n_layers
    if target_layer is not None:
        if target_layer < 0 or target_layer >= n_layers:
            raise ValueError(f"target_layer {target_layer} out of range [0, {n_layers})")
        n_run = target_layer + 1
    else:
        n_run = n_layers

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
    with torch.inference_mode(False), no_tf32(), torch.enable_grad():
        if embeds_in:
            unbatched = inputs.ndim == 2
            emb0 = (inputs.unsqueeze(0) if unbatched else inputs).detach()
            if spec_dev is not None and emb0.device != spec_dev:
                emb0 = emb0.to(device=spec_dev)
        else:
            if spec.embed_weight is None:
                raise ValueError("StackSpec.embed_weight is required when passing token IDs")
            unbatched = inputs.ndim == 1
            ids = (inputs.unsqueeze(0) if unbatched else inputs).to(device=spec.embed_weight.device, dtype=torch.long)
            if ids.is_inference():
                ids = ids.clone()
            emb0 = F.embedding(ids, spec.embed_weight).detach()
            if spec.embed_pos_weight is not None:
                emb0 = emb0 + spec.embed_pos_weight[: ids.shape[1]].unsqueeze(0).to(emb0.dtype).detach()
            if spec.embed_scale != 1.0:
                emb0 = emb0 * spec.embed_scale

        work = promote_work_dtype(emb0.dtype)
        emb_w = emb0.to(work)
        if emb_w.is_inference():
            emb_w = emb_w.clone()
        emb = emb_w.requires_grad_(True)
        h = relp_norm(emb, spec.embed_norm, rules="relp") if (not embeds_in and spec.embed_norm is not None) else emb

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

        need_grads = capture_grads or capture_internals
        release_hooks: list[bool] = [False]
        resid_cuts: list[list[torch.Tensor]] = []
        resid_hook_rels: list[torch.Tensor | None] | None = None if need_grads else []
        mlp_caps: list[torch.Tensor | None] = []
        ov_caps: list[torch.Tensor | None] = []
        mlp_hook_rels: list[torch.Tensor | None] | None = None if need_grads else []
        ov_hook_rels: list[torch.Tensor | None] | None = None if need_grads else []
        qh_caps: dict[int, torch.Tensor] = {}
        kh_caps: dict[int, torch.Tensor] = {}
        qh_hook_rels: dict[int, torch.Tensor | None] | None = None if need_grads else {}
        kh_hook_rels: dict[int, torch.Tensor | None] | None = None if need_grads else {}
        captures: dict[str, Any] = (
            {"A": {}, "C": {}, "sg": {}, "o": {}, "phi": {}, "r": {}, "moe_idx": {}}
            if capture_internals
            else {}
        )

        rope_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

        for blk in spec.blocks[:n_run]:
            cut_idx = -1
            if resid_hook_rels is not None:
                cut_idx = len(resid_hook_rels)
                resid_hook_rels.append(None)
            if is_bar:
                # Zero-copy pass-through isolates each active bank (+ partial) node for layer `blk.layer_idx`.
                new_bank: list[torch.Tensor] = []
                cut_nodes: list[torch.Tensor] = []
                for s in bank:
                    s_cut = cast(torch.Tensor, _ResidCutFn.apply(s))
                    if need_grads:
                        if s_cut.requires_grad:
                            s_cut.retain_grad()
                        cut_nodes.append(s_cut)
                    else:
                        assert resid_hook_rels is not None
                        if s_cut.requires_grad:
                            s_cut.register_hook(
                                _make_resid_rel_hook(resid_hook_rels, cut_idx, s_cut.detach(), release_hooks)
                            )
                    new_bank.append(s_cut)
                bank = new_bank
                if not blk.opens_cell and partial is not None:
                    p_cut = cast(torch.Tensor, _ResidCutFn.apply(partial))
                    if need_grads:
                        if p_cut.requires_grad:
                            p_cut.retain_grad()
                        cut_nodes.append(p_cut)
                    else:
                        assert resid_hook_rels is not None
                        if p_cut.requires_grad:
                            p_cut.register_hook(
                                _make_resid_rel_hook(resid_hook_rels, cut_idx, p_cut.detach(), release_hooks)
                            )
                    partial = p_cut
                if need_grads:
                    resid_cuts.append(cut_nodes)
                attn_srcs = bank if (blk.opens_cell or partial is None) else [*bank, partial]
                h_a = (
                    _conservative_bar_router(blk.attn_router, attn_srcs)
                    if blk.attn_router is not None
                    else attn_srcs[-1]
                )
            else:
                h_a = cast(torch.Tensor, _ResidCutFn.apply(h))
                if need_grads:
                    if h_a.requires_grad:
                        h_a.retain_grad()
                    resid_cuts.append([h_a])
                else:
                    assert resid_hook_rels is not None
                    if h_a.requires_grad:
                        h_a.register_hook(_make_resid_rel_hook(resid_hook_rels, cut_idx, h_a.detach(), release_hooks))
                h = h_a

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
                        rope_cache=rope_cache,
                    )
                if qh is not None and kh is not None:
                    if need_grads:
                        qh.retain_grad()
                        kh.retain_grad()
                        qh_caps[blk.layer_idx] = qh
                        kh_caps[blk.layer_idx] = kh
                    else:
                        assert qh_hook_rels is not None and kh_hook_rels is not None
                        if qh.requires_grad:
                            qh.register_hook(_make_dict_rel_hook(qh_hook_rels, blk.layer_idx, qh.detach(), release_hooks))
                        if kh.requires_grad:
                            kh.register_hook(_make_dict_rel_hook(kh_hook_rels, blk.layer_idx, kh.detach(), release_hooks))
                if capture_internals:
                    for key in ("A", "C", "sg", "o", "phi", "r"):
                        if key in info:
                            captures[key][blk.layer_idx] = info[key]
                if need_grads:
                    ov.retain_grad()
                    ov_caps.append(ov)
                else:
                    assert ov_hook_rels is not None
                    ov_idx = len(ov_hook_rels)
                    ov_hook_rels.append(None)
                    if ov.requires_grad:
                        ov.register_hook(_make_rel_hook(ov_hook_rels, ov_idx, ov.detach(), release_hooks))
                if blk.post1 is not None:
                    a = relp_norm(a, blk.post1, rules="relp")
                if isinstance(blk.attn_gain, torch.Tensor):
                    a = a * blk.attn_gain.to(device=a.device, dtype=a.dtype)
                elif blk.attn_gain != 1.0:
                    a = a * blk.attn_gain
            else:
                a = torch.zeros_like(h_a)
                if need_grads:
                    ov_caps.append(None)
                if ov_hook_rels is not None:
                    ov_hook_rels.append(None)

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
                if not need_grads and isinstance(blk.mlp, MoESpec):
                    assert mlp_hook_rels is not None
                    mlp_idx = len(mlp_hook_rels)
                    mlp_hook_rels.append(None)
                    z, h_mlp, moe_idx = _conservative_mlp(
                        x2,
                        blk.mlp,
                        hook_store=mlp_hook_rels,
                        hook_idx=mlp_idx,
                        release_flag=release_hooks,
                    )
                else:
                    z, h_mlp, moe_idx = _conservative_mlp(x2, blk.mlp)
                    if need_grads:
                        h_mlp.retain_grad()
                        mlp_caps.append(h_mlp)
                    else:
                        assert mlp_hook_rels is not None
                        mlp_idx = len(mlp_hook_rels)
                        mlp_hook_rels.append(None)
                        if h_mlp.requires_grad:
                            h_mlp.register_hook(_make_rel_hook(mlp_hook_rels, mlp_idx, h_mlp.detach(), release_hooks))
                if capture_internals and moe_idx is not None:
                    captures["moe_idx"][blk.layer_idx] = moe_idx
                if blk.post2 is not None:
                    z = relp_norm(z, blk.post2, rules="relp")
                if isinstance(blk.mlp_gain, torch.Tensor):
                    z = z * blk.mlp_gain.to(device=z.device, dtype=z.dtype)
                elif blk.mlp_gain != 1.0:
                    z = z * blk.mlp_gain
            else:
                z = torch.zeros_like(h_mid)
                if need_grads:
                    mlp_caps.append(None)
                if mlp_hook_rels is not None:
                    mlp_hook_rels.append(None)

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

        h_final_cut = cast(torch.Tensor, _ResidCutFn.apply(h))
        if need_grads:
            if h_final_cut.requires_grad:
                h_final_cut.retain_grad()
            resid_cuts.append([h_final_cut])
        else:
            assert resid_hook_rels is not None
            final_cut_idx = len(resid_hook_rels)
            resid_hook_rels.append(None)
            if h_final_cut.requires_grad:
                h_final_cut.register_hook(
                    _make_resid_rel_hook(resid_hook_rels, final_cut_idx, h_final_cut.detach(), release_hooks)
                )
        h = h_final_cut

        do_final_norm = apply_final_norm and target_layer is None and spec.final_norm is not None
        hf = relp_norm(h, spec.final_norm, rules="relp") if do_final_norm else h
        if need_grads and hf is not h and hf.requires_grad:
            hf.retain_grad()

    return TraceSession(
        spec=spec,
        work=work,
        unbatched=unbatched,
        capture_internals=capture_internals,
        capture_grads=capture_grads,
        emb=emb,
        hf=hf,
        h_pre_final=h,
        resid_cuts=resid_cuts,
        mlp_caps=mlp_caps,
        ov_caps=ov_caps,
        qh_caps=qh_caps,
        kh_caps=kh_caps,
        captures=captures,
        mlp_hook_rels=mlp_hook_rels,
        ov_hook_rels=ov_hook_rels,
        resid_hook_rels=resid_hook_rels,
        qh_hook_rels=qh_hook_rels,
        kh_hook_rels=kh_hook_rels,
        release_hooks=release_hooks,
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
    capture_grads: bool = False,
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
        capture_grads=capture_grads,
    )
    return session.backward_target(
        target_vec=target_vec,
        target_tokens=target_tokens,
        target_token=target_token,
        target_pos=target_pos,
        retain_graph=False,
    )


__all__ = ["TraceMode", "TraceResult", "TraceSession", "begin_trace", "trace"]
