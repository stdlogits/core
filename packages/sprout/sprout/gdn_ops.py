"""Shared Bilinear Gated DeltaNet (bGDN) kernels, normalization, and attention masks.

Pure-PyTorch implementation of gain-free RMS normalization, MPS-safe L2 normalization,
causal depthwise 1D convolution (stateless and stateful for cached decoding), fused QKV
conv+SiLU+L2Norm, decay gate, exact parallel chunked WY recurrence, sequential reference
recurrence, and signature-probed optional CUDA ``fla`` dispatch.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, cast

import torch
import torch.nn.functional as F

from ._device import is_functorch_or_forward_ad, solve_triangular_lower_unit, work_dtype

GDN_WY_CHUNK_SIZE = 64

# --- Optional CUDA FLA kernel discovery (lazy so `import sprout` stays pure-PyTorch) -------------

_FLA_LOADED: bool = False
_fla_chunk_gdn: Any = None
_fla_rec_gdn: Any = None
_fla_fused_gdn_gate: Any = None
_fla_causal_conv1d: Any = None
_FLA_GDN_HAS_NEG_EIG: bool = False
_FLA_GDN_HAS_GATE_IN_KERNEL: bool = False
_FLA_GDN_HAS_INITIAL_STATE: bool = False
_FLA_GDN_HAS_STATE_V_FIRST: bool = False
_FLA_GDN_HAS_DISABLE_RECOMPUTE: bool = False
_FLA_CONV_HAS_FUSED_L2NORM: bool = False


@functools.cache
def _fn_params(fn: Any) -> frozenset[str]:
    if fn is None:
        return frozenset()
    try:
        return frozenset(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return frozenset()


def _has_params(fn: Any, names: tuple[str, ...]) -> bool:
    params = _fn_params(fn)
    return all(name in params for name in names)


@functools.cache
def _fn_has_gate_in_kernel(fn: Any) -> bool:
    """Whether a FLA GDN kernel accepts ``use_gate_in_kernel`` / ``A_log`` / ``dt_bias``.

    Handles both direct parameters (``fused_recurrent_gated_delta_rule``) and ``**kwargs``
    wrappers (``chunk_gated_delta_rule`` in custom FLA forks, which forward those kwargs into
    ``ChunkGatedDeltaRuleFunction.forward`` / ``chunk_gated_delta_rule_fwd``), without false
    positives on upstream FLA builds whose underlying forward functions lack them.
    """
    if fn is None:
        return False
    gate_params = ("A_log", "dt_bias", "use_gate_in_kernel")
    if _has_params(fn, gate_params):
        return True
    try:
        raw = inspect.unwrap(fn)
        sig = inspect.signature(raw)
    except (TypeError, ValueError):
        return False
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return False
    globs = getattr(raw, "__globals__", None)
    if isinstance(globs, dict):
        fn_cls = globs.get("ChunkGatedDeltaRuleFunction")
        fwd = getattr(fn_cls, "forward", None) if fn_cls is not None else None
        if fwd is not None and _has_params(fwd, gate_params):
            return True
        fwd_fn = globs.get("chunk_gated_delta_rule_fwd")
        if fwd_fn is not None and _has_params(fwd_fn, gate_params):
            return True
    return False


def _ensure_fla_loaded() -> None:
    """Lazily import optional CUDA FLA kernels on first CUDA dispatch or availability check."""
    global _FLA_LOADED
    global _fla_chunk_gdn, _fla_rec_gdn, _fla_fused_gdn_gate, _fla_causal_conv1d
    global _FLA_GDN_HAS_NEG_EIG, _FLA_GDN_HAS_GATE_IN_KERNEL, _FLA_GDN_HAS_INITIAL_STATE
    global _FLA_GDN_HAS_STATE_V_FIRST, _FLA_GDN_HAS_DISABLE_RECOMPUTE, _FLA_CONV_HAS_FUSED_L2NORM
    if _FLA_LOADED:
        return
    _FLA_LOADED = True
    if _fla_chunk_gdn is None:
        try:
            from fla.ops.gated_delta_rule import (  # type: ignore[import-not-found]
                chunk_gated_delta_rule as _chunk,
            )

            _fla_chunk_gdn = _chunk
        except (ImportError, OSError):
            pass
    if _fla_rec_gdn is None:
        try:
            from fla.ops.gated_delta_rule import (  # type: ignore[import-not-found]
                fused_recurrent_gated_delta_rule as _rec,
            )

            _fla_rec_gdn = _rec
        except (ImportError, OSError):
            pass
    if _fla_fused_gdn_gate is None:
        try:
            from fla.ops.gated_delta_rule import (  # type: ignore[import-not-found]
                fused_gdn_gate as _gate,
            )

            _fla_fused_gdn_gate = _gate
        except (ImportError, OSError):
            pass
    if _fla_causal_conv1d is None:
        try:
            from fla.modules.causal_conv1d import (  # type: ignore[import-not-found]
                causal_conv1d as _conv,
            )

            _fla_causal_conv1d = _conv
        except (ImportError, OSError):
            pass

    _FLA_GDN_HAS_NEG_EIG = _has_params(
        _fla_chunk_gdn, ("allow_neg_eigval", "use_beta_sigmoid_in_kernel")
    )
    _FLA_GDN_HAS_GATE_IN_KERNEL = _fn_has_gate_in_kernel(_fla_chunk_gdn)
    _FLA_GDN_HAS_INITIAL_STATE = _has_params(_fla_chunk_gdn, ("initial_state", "output_final_state"))
    _FLA_GDN_HAS_STATE_V_FIRST = _has_params(_fla_chunk_gdn, ("state_v_first",))
    _FLA_GDN_HAS_DISABLE_RECOMPUTE = _has_params(_fla_chunk_gdn, ("disable_recompute",))
    _FLA_CONV_HAS_FUSED_L2NORM = _has_params(
        _fla_causal_conv1d, ("l2norm_head_dim", "l2norm_channels", "split_outputs")
    )


def fla_gdn_available() -> bool:
    """Whether optional CUDA FLA gated delta rule kernels are available."""
    _ensure_fla_loaded()
    return _fla_chunk_gdn is not None


def fla_conv_available() -> bool:
    """Whether optional CUDA FLA causal_conv1d kernels are available."""
    _ensure_fla_loaded()
    return _fla_causal_conv1d is not None


def should_use_fla_gdn(device: torch.device, seq_len: int, head_dim: int) -> bool:
    """Dispatch to FLA on CUDA at shapes (T >= 32 or head_dim >= 32) where it beats WY."""
    return (
        device.type == "cuda"
        and (seq_len >= 32 or head_dim >= 32)
        and fla_gdn_available()
    )


def should_use_fla_conv(
    device: torch.device,
    seq_len: int,
    conv_size: int,
    head_dim: int,
    *,
    fused_l2norm: bool = False,
) -> bool:
    """Dispatch to FLA Triton causal_conv1d on CUDA when shape fits kernel constraints."""
    if device.type != "cuda":
        return False
    _ensure_fla_loaded()
    if _fla_causal_conv1d is None:
        return False
    if conv_size not in (2, 3, 4) or seq_len < 4:
        return False
    if fused_l2norm:
        return (
            _FLA_CONV_HAS_FUSED_L2NORM
            and head_dim >= 4
            and (head_dim & (head_dim - 1)) == 0
            and (seq_len >= 16 or head_dim >= 32)
        )
    return seq_len >= 16 or head_dim >= 32


# --- Cached masks & normalization ----------------------------------------------------------------

_GDN_TRIL_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_CAUSAL_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def gdn_tril_mask(
    size: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Cached lower-triangular mask ``[size, size]`` for WY GDN chunks."""
    key = (device, dtype)
    cached = _GDN_TRIL_CACHE.get(key)
    if cached is None or cached.shape[0] < size:
        with torch.inference_mode(False), torch.no_grad():
            cached = torch.tril(
                torch.ones((size, size), dtype=dtype, device=device), diagonal=0
            )
        _GDN_TRIL_CACHE[key] = cached
    return cached if cached.shape[0] == size else cached[:size, :size]


def causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """Cached strict upper-triangular boolean causal mask ``[size, size]``."""
    cached = _CAUSAL_MASK_CACHE.get(device)
    if cached is None or cached.shape[0] < size:
        with torch.inference_mode(False), torch.no_grad():
            cached = torch.triu(
                torch.ones((size, size), dtype=torch.bool, device=device), diagonal=1
            )
        _CAUSAL_MASK_CACHE[device] = cached
    return cached if cached.shape[0] == size else cached[:size, :size]


def rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Gain-free RMS normalization (FP32 internal accumulation via native ``F.rms_norm``)."""
    return F.rms_norm(x, (x.shape[-1],), None, eps)


class _L2NormFn(torch.autograd.Function):
    """Exact analytical backward for ``x * rsqrt(sum(x^2) + eps)`` (MPS-safe for any eps >= 0)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, eps: float) -> torch.Tensor:
        inv = torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)
        y = x * inv
        ctx.save_for_backward(y, inv)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override]
        dy = grad_outputs[0]
        y, inv = ctx.saved_tensors
        dx = inv * (dy - y * (dy * y).sum(dim=-1, keepdim=True))
        return dx, None


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-head L2 normalization along the last axis (computed in at least FP32)."""
    w_dt = work_dtype(x.dtype)
    xw = x.to(w_dt) if x.dtype != w_dt else x
    if (
        xw.requires_grad
        and torch.is_grad_enabled()
        and xw.device.type == "mps"
        and not is_functorch_or_forward_ad(xw)
    ):
        out = cast(torch.Tensor, _L2NormFn.apply(xw, eps))
    else:
        out = xw * torch.rsqrt(xw.square().sum(dim=-1, keepdim=True) + eps)
    return out.to(x.dtype) if out.dtype != x.dtype else out


# --- Depthwise causal conv & fused QKV conv+SiLU+L2Norm ------------------------------------------


@torch.compiler.disable()
def _fla_conv_call(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    activation: str | None = None,
    l2norm_head_dim: int | None = None,
    l2norm_channels: int | None = None,
    l2norm_eps: float = 1e-6,
    split_outputs: tuple[int, ...] | None = None,
) -> Any:
    assert _fla_causal_conv1d is not None
    kwargs: dict[str, Any] = {
        "x": x.contiguous(),
        "weight": w.contiguous(),
        "activation": activation,
        "backend": "triton",
    }
    if l2norm_head_dim is not None:
        kwargs["l2norm_head_dim"] = l2norm_head_dim
        kwargs["l2norm_channels"] = l2norm_channels
        kwargs["l2norm_eps"] = l2norm_eps
        if split_outputs is not None:
            kwargs["split_outputs"] = split_outputs
    out, _ = _fla_causal_conv1d(**kwargs)
    return out


def causal_depthwise_conv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact causal depthwise conv1d on ``x [B, T, C]`` with weights ``w [C, K]`` (oldest tap to lag 0)."""
    w2 = w.squeeze(1) if w.ndim == 3 else w
    T = x.shape[1]
    K = w2.shape[1]
    if T == 0 or K == 1:
        return x * w2[:, K - 1].to(x.dtype)
    if (
        x.device.type == "cuda"
        and x.dtype != torch.float64
        and not is_functorch_or_forward_ad(x, w2)
        and should_use_fla_conv(x.device, T, K, head_dim=x.shape[-1], fused_l2norm=False)
    ):
        return cast(torch.Tensor, _fla_conv_call(x, w2.to(x.dtype)))
    if x.device.type == "cuda" or (
        x.device.type == "mps"
        and not (
            K <= 4
            and torch.is_grad_enabled()
            and (x.requires_grad or w2.requires_grad)
        )
    ):
        return F.conv1d(
            x.transpose(1, 2),
            w2.to(x.dtype).unsqueeze(1),
            padding=K - 1,
            groups=x.shape[-1],
        )[:, :, :T].transpose(1, 2)
    w_t = w2.to(x.dtype)
    if (
        not (torch.is_grad_enabled() and (x.requires_grad or w2.requires_grad))
        and not is_functorch_or_forward_ad(x, w2)
    ):
        out = x * w_t[:, K - 1]
        for lag in range(1, min(K, T)):
            out[:, lag:].addcmul_(x[:, : T - lag], w_t[:, K - 1 - lag])
        return out
    xp = F.pad(x, (0, 0, K - 1, 0))
    out = xp[:, K - 1 :] * w_t[:, K - 1]
    for lag in range(1, K):
        out = out + xp[:, K - 1 - lag : T + K - 1 - lag] * w_t[:, K - 1 - lag]
    return out


def causal_depthwise_conv_stateful(
    x: torch.Tensor,
    w: torch.Tensor,
    conv_state: torch.Tensor | None = None,
    *,
    update_state: bool = False,
    contiguous: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal depthwise conv1d supporting a rolling ``conv_state [B, C, K]`` for cached decoding."""
    w2 = w.squeeze(1) if w.ndim == 3 else w
    K = w2.shape[-1]
    _, T, C = x.shape

    if T == 0:
        out = x.new_empty((x.shape[0], 0, C))
        new_state: torch.Tensor | None = None
        if update_state:
            if conv_state is not None:
                new_state = conv_state.to(device=x.device, dtype=x.dtype).clone()
            else:
                new_state = x.new_zeros((x.shape[0], C, K))
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        return out, new_state

    if T == 1:
        xt = x.transpose(1, 2)  # [B, C, 1]
        if K > 1:
            if conv_state is not None:
                hist = conv_state[:, :, -(K - 1) :].to(xt.dtype)
                combined = torch.cat((hist, xt), dim=-1)
            else:
                combined = F.pad(xt, (K - 1, 0))
        else:
            combined = xt
        w_dt = work_dtype(x.dtype)
        out = (combined.to(w_dt) * w2.to(w_dt)).sum(dim=-1).to(x.dtype).unsqueeze(1)
        new_state: torch.Tensor | None = None
        if update_state:
            if combined.shape[-1] >= K:
                new_state = combined[:, :, -K:]
            else:
                new_state = F.pad(combined, (K - combined.shape[-1], 0))
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        return out, new_state

    use_lag_sum = x.device.type == "cpu" or (
        x.device.type == "mps"
        and K <= 4
        and torch.is_grad_enabled()
        and (
            x.requires_grad
            or w2.requires_grad
            or (conv_state is not None and conv_state.requires_grad)
        )
    )
    if use_lag_sum:
        w_dt = work_dtype(x.dtype) if x.device.type == "cpu" else x.dtype
        if K == 1:
            out_w = (x if x.dtype == w_dt else x.to(w_dt)) * w2[:, 0].to(w_dt)
            out = (out_w if out_w.dtype == x.dtype else out_w.to(x.dtype)).contiguous()
            new_state = None
            if update_state:
                if T >= 1:
                    new_state = x[:, -1:, :].transpose(1, 2).contiguous()
                else:
                    new_state = x.new_zeros((x.shape[0], C, 1))
                if not torch.is_grad_enabled():
                    new_state = new_state.detach()
            return out, new_state
        if conv_state is not None:
            hist_t = conv_state[:, :, -(K - 1) :].transpose(1, 2).to(x.dtype)
            xp = torch.cat((hist_t, x), dim=1)
        else:
            xp = F.pad(x, (0, 0, K - 1, 0))
        xp_w = xp if xp.dtype == w_dt else xp.to(w_dt)
        w_t = w2.to(w_dt)
        need_grad = (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or w2.requires_grad
                or (conv_state is not None and conv_state.requires_grad)
            )
        ) or is_functorch_or_forward_ad(x, w2, conv_state)
        if not need_grad:
            out_w = xp_w[:, K - 1 :] * w_t[:, K - 1]
            for lag in range(1, K):
                out_w.addcmul_(xp_w[:, K - 1 - lag : T + K - 1 - lag], w_t[:, K - 1 - lag])
        else:
            out_w = xp_w[:, K - 1 :] * w_t[:, K - 1]
            for lag in range(1, K):
                out_w = out_w + xp_w[:, K - 1 - lag : T + K - 1 - lag] * w_t[:, K - 1 - lag]
        out = (out_w if out_w.dtype == x.dtype else out_w.to(x.dtype)).contiguous()
        new_state = None
        if update_state:
            if xp.shape[1] >= K:
                new_state = xp[:, -K:, :].transpose(1, 2).contiguous()
            else:
                new_state = F.pad(xp.transpose(1, 2), (K - xp.shape[1], 0)).contiguous()
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        return out, new_state

    w3 = w.unsqueeze(1) if w.ndim == 2 else w
    xt = x.transpose(1, 2)  # [B, C, T]
    if K > 1:
        if conv_state is not None:
            hist = conv_state[:, :, -(K - 1) :].to(xt.dtype)
            combined = torch.cat((hist, xt), dim=-1)
        else:
            combined = F.pad(xt, (K - 1, 0))
    else:
        combined = xt
    out = F.conv1d(combined, w3.to(xt.dtype), bias=None, groups=C).transpose(1, 2)
    if contiguous:
        out = out.contiguous()
    new_state = None
    if update_state:
        if combined.shape[-1] >= K:
            new_state = combined[:, :, -K:]
        else:
            new_state = F.pad(combined, (K - combined.shape[-1], 0))
        if not torch.is_grad_enabled():
            new_state = new_state.detach()
    return out, new_state


def fused_qkv_conv_silu_l2norm(
    qkv: torch.Tensor,
    w_qkv: torch.Tensor,
    *,
    n_heads: int,
    head_dim: int,
    n_v_heads: int | None = None,
    v_head_dim: int | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal depthwise conv + SiLU + per-head L2-norm on Q & K, returning ``(q, k, v)``.

    Uses FLA's fused Triton ``causal_conv1d`` on CUDA when supported, otherwise executes the
    exact pure-PyTorch equivalent.
    """
    B, T, _ = qkv.shape
    hv = n_heads if n_v_heads is None else n_v_heads
    dv = head_dim if v_head_dim is None else v_head_dim
    if n_heads < 1 or hv < 1 or hv % n_heads != 0:
        raise ValueError(
            f"n_v_heads ({hv}) must be a positive multiple of n_heads ({n_heads})"
        )
    if head_dim < 1 or dv < 1:
        raise ValueError(f"head_dim ({head_dim}) and v_head_dim ({dv}) must be >= 1")
    d_k = n_heads * head_dim
    d_v = hv * dv
    w2 = w_qkv.squeeze(1) if w_qkv.ndim == 3 else w_qkv
    K = w2.shape[1]

    if (
        d_v % head_dim == 0
        and qkv.device.type == "cuda"
        and qkv.dtype != torch.float64
        and not is_functorch_or_forward_ad(qkv, w2)
        and should_use_fla_conv(qkv.device, T, K, head_dim, fused_l2norm=True)
    ):
        q_f, k_f, v_f = _fla_conv_call(
            qkv,
            w2.to(qkv.dtype),
            activation="silu",
            l2norm_head_dim=head_dim,
            l2norm_channels=2 * d_k,
            l2norm_eps=eps,
            split_outputs=(d_k, d_k, d_v),
        )
        return (
            q_f.view(B, T, n_heads, head_dim),
            k_f.view(B, T, n_heads, head_dim),
            v_f.view(B, T, hv, dv),
        )

    qkv_pre = causal_depthwise_conv(qkv, w2)
    w_dt = work_dtype(qkv_pre.dtype)
    qkv_act = F.silu(qkv_pre.to(w_dt))
    qk_act, v_act = qkv_act.split((2 * d_k, d_v), dim=-1)
    qk_norm = l2norm(qk_act.view(B, T, 2 * n_heads, head_dim), eps)
    q_unit, k_unit = qk_norm.split((n_heads, n_heads), dim=2)
    out_dt = qkv.dtype
    return q_unit.to(out_dt), k_unit.to(out_dt), v_act.view(B, T, hv, dv).to(out_dt)


# --- Decay gate & recurrences --------------------------------------------------------------------


@torch.compiler.disable()
def _fla_gate_call(
    raw_a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, output_dtype: torch.dtype
) -> torch.Tensor:
    assert _fla_fused_gdn_gate is not None
    return cast(
        torch.Tensor,
        _fla_fused_gdn_gate(raw_a.contiguous(), A_log, dt_bias, output_dtype=output_dtype),
    )


def gdn_decay(raw_a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    """Compute log-decay ``g = -exp(A_log) * softplus(raw_a + dt_bias)`` (``[B, T, H]``, ``<= 0``)."""
    if (
        raw_a.device.type == "cuda"
        and raw_a.dtype != torch.float64
        and raw_a.ndim == 3
        and not torch.compiler.is_compiling()
        and not is_functorch_or_forward_ad(raw_a, A_log, dt_bias)
    ):
        _ensure_fla_loaded()
        if _fla_fused_gdn_gate is not None:
            return _fla_gate_call(raw_a, A_log.float(), dt_bias.float(), torch.float32)
    w_dt = work_dtype(raw_a.dtype)
    a_w = raw_a.to(w_dt)
    al_w = A_log.to(w_dt)
    dt_w = dt_bias.to(w_dt)
    return -torch.exp(al_w)[None, None, :] * F.softplus(a_w + dt_w[None, None, :])


def _resolve_gva_heads(
    q_h: torch.Tensor, k_h: torch.Tensor, v_h: torch.Tensor
) -> tuple[int, int, int]:
    """Validate and return ``(H_k, H_v, rep)`` for ``[B, H, T, D]`` GDN inputs (``H_v % H_k == 0``)."""
    h_q, h_k, h_v = q_h.shape[1], k_h.shape[1], v_h.shape[1]
    if h_q != h_k:
        raise ValueError(
            f"q_h and k_h must have the same number of heads, got {h_q} and {h_k}"
        )
    if h_k < 1 or h_v < 1 or h_v % h_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({h_v}) must be a positive multiple of num_k_heads ({h_k})"
        )
    return h_k, h_v, h_v // h_k


@torch.compiler.disable()
def fla_gdn_recurrence(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    beta: torch.Tensor | None = None,
    b_logits: torch.Tensor | None = None,
    decay: torch.Tensor | None = None,
    raw_decay: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run FLA's gated delta rule on CUDA with signature-probed fast-path kwargs and clean fallback.

    Accepts ``[B, T, H_k, D_k]`` layout for ``q, k``, ``[B, T, H_v, D_v]`` for ``v`` (native GVA
    when ``H_v > H_k`` and ``H_v % H_k == 0``), and ``[B, T, H_v]`` for ``beta``/``b_logits`` and
    ``decay``/``raw_decay``.
    """
    if _fla_chunk_gdn is None and _fla_rec_gdn is None:
        _ensure_fla_loaded()
    assert _fla_chunk_gdn is not None or _fla_rec_gdn is not None
    if q.shape[2] != k.shape[2]:
        raise ValueError(
            f"q and k must have the same number of heads, got {q.shape[2]} and {k.shape[2]}"
        )
    if v.shape[2] % q.shape[2] != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({v.shape[2]}) must be divisible by num_k_heads ({q.shape[2]})"
        )
    T = q.shape[1]
    compute_dtype = (
        q.dtype if q.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
    )

    prefer_rec = (
        _fla_rec_gdn is not None
        and not torch.is_grad_enabled()
        and (T <= 16 or ((output_final_state or initial_state is not None) and T <= 64))
    )
    rec_params = _fn_params(_fla_rec_gdn) if prefer_rec else frozenset()
    rec_ok = (
        prefer_rec
        and {"q", "k", "v", "g", "beta", "scale"}.issubset(rec_params)
        and (initial_state is None or "initial_state" in rec_params)
        and (not output_final_state or "output_final_state" in rec_params)
    )
    fn = _fla_rec_gdn if rec_ok else _fla_chunk_gdn
    assert fn is not None
    fn_params = rec_params if rec_ok else _fn_params(fn)

    has_neg_eig = "allow_neg_eigval" in fn_params and "use_beta_sigmoid_in_kernel" in fn_params
    has_gate_in_kernel = _fn_has_gate_in_kernel(fn)

    kwargs: dict[str, Any] = {
        "q": q.to(compute_dtype).contiguous(),
        "k": k.to(compute_dtype).contiguous(),
        "v": v.to(compute_dtype).contiguous(),
        "scale": scale,
    }
    if initial_state is not None:
        if "initial_state" not in fn_params:
            raise ValueError("Selected FLA GDN kernel does not support initial_state")
        st_in = initial_state.contiguous()
        if st_in.is_inference() and not torch.is_inference_mode_enabled():
            st_in = st_in.clone()
        kwargs["initial_state"] = st_in
    elif "initial_state" in fn_params:
        kwargs["initial_state"] = None
    if output_final_state:
        if "output_final_state" not in fn_params:
            raise ValueError("Selected FLA GDN kernel does not support output_final_state")
        kwargs["output_final_state"] = True
    elif "output_final_state" in fn_params:
        kwargs["output_final_state"] = False
    if "use_qk_l2norm_in_kernel" in fn_params:
        kwargs["use_qk_l2norm_in_kernel"] = False
    if "state_v_first" in fn_params:
        kwargs["state_v_first"] = False
    if "disable_recompute" in fn_params:
        kwargs["disable_recompute"] = False

    if has_neg_eig and b_logits is not None:
        kwargs["beta"] = b_logits.float().contiguous()
        kwargs["use_beta_sigmoid_in_kernel"] = True
        kwargs["allow_neg_eigval"] = True
    else:
        if beta is None:
            assert b_logits is not None
            beta = 2.0 * torch.sigmoid(b_logits.float())
        kwargs["beta"] = beta.float().contiguous()
        if "use_beta_sigmoid_in_kernel" in fn_params:
            kwargs["use_beta_sigmoid_in_kernel"] = False
        if "allow_neg_eigval" in fn_params:
            kwargs["allow_neg_eigval"] = False

    if has_gate_in_kernel and raw_decay is not None and A_log is not None and dt_bias is not None:
        kwargs["g"] = raw_decay.contiguous()
        kwargs["A_log"] = A_log.float()
        kwargs["dt_bias"] = dt_bias.float()
        kwargs["use_gate_in_kernel"] = True
    else:
        if decay is None:
            assert raw_decay is not None and A_log is not None and dt_bias is not None
            decay = gdn_decay(raw_decay, A_log, dt_bias)
        kwargs["g"] = decay.float().contiguous()
        if has_gate_in_kernel:
            kwargs["use_gate_in_kernel"] = False

    out, st = fn(**kwargs)
    return cast(torch.Tensor, out), cast(torch.Tensor | None, st)


def gdn_recurrence_sequential(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    output_final_state: bool = False,
    return_bhtd: bool = False,
    inplace_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact sequential delta-rule recurrence (``[B, H_k/H_v, T, D_k/D_v]`` -> ``[B, Tq, H_v, D_v]``).

    Supports native GVA (``H_v % H_k == 0``), non-square head dimensions (``D_k != D_v``), and
    recurrent state continuation via ``initial_state`` / ``output_final_state`` (shape
    ``[B, H_v, D_k, D_v]``).
    """
    H_k, H_v, rep = _resolve_gva_heads(q_h, k_h, v_h)
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    w_dt = work_dtype(k_h.dtype)
    q_w = q_h.to(w_dt)
    if scale != 1.0:
        q_w = q_w * scale
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    a_w = alpha_h.to(w_dt)
    b_w = beta_h.to(w_dt)

    if T == 1:
        BH = B * H_v
        if rep == 1:
            q1 = q_w.reshape(BH, 1, D_k)
            k1 = k_w.reshape(BH, 1, D_k)
            v1 = v_w.reshape(BH, 1, D_v)
            a1 = a_w.reshape(BH, 1, 1)
            bk1 = (b_w.reshape(BH, 1, 1) * k1).transpose(1, 2)  # [BH, D_k, 1]
            if initial_state is None:
                state = torch.bmm(bk1, v1)
            elif not torch.is_grad_enabled():
                if (
                    inplace_state
                    and initial_state.device == k_w.device
                    and initial_state.dtype == w_dt
                    and initial_state.is_contiguous()
                    and not initial_state.requires_grad
                    and (not initial_state.is_inference() or torch.is_inference_mode_enabled())
                ):
                    state = initial_state.view(BH, D_k, D_v)
                else:
                    state = (
                        initial_state.to(device=k_w.device, dtype=w_dt)
                        .reshape(BH, D_k, D_v)
                        .clone(memory_format=torch.contiguous_format)
                    )
                state.mul_(a1)
                res = v1 - torch.bmm(k1, state)
                state.baddbmm_(bk1, res)
            else:
                st_in = initial_state.to(device=k_w.device, dtype=w_dt)
                if st_in.is_inference() and not torch.is_inference_mode_enabled():
                    st_in = st_in.clone()
                state = st_in.reshape(BH, D_k, D_v) * a1
                res = v1 - torch.bmm(k1, state)
                state = state + torch.bmm(bk1, res)
            out = torch.bmm(q1, state).view(B, H_v, 1, D_v)
            if not return_bhtd:
                out = out.transpose(1, 2)
            final_state = state.view(B, H_v, D_k, D_v) if output_final_state else None
            return out.to(q_h.dtype), final_state

        q1_g = q_w.unsqueeze(2)  # [B, H_k, 1, 1, D_k]
        k1_g = k_w.unsqueeze(2)  # [B, H_k, 1, 1, D_k]
        v1_g = v_w.reshape(B, H_k, rep, 1, D_v)
        a1_g = a_w.reshape(B, H_k, rep, 1, 1)
        b1_g = b_w.reshape(B, H_k, rep, 1, 1)
        bk1_g = (b1_g * k1_g).transpose(-2, -1)  # [B, H_k, rep, D_k, 1]
        if initial_state is None:
            state_g = torch.matmul(bk1_g, v1_g)
        elif not torch.is_grad_enabled():
            if (
                inplace_state
                and initial_state.device == k_w.device
                and initial_state.dtype == w_dt
                and initial_state.is_contiguous()
                and not initial_state.requires_grad
                and (not initial_state.is_inference() or torch.is_inference_mode_enabled())
            ):
                state_g = initial_state.view(B, H_k, rep, D_k, D_v)
            else:
                state_g = (
                    initial_state.to(device=k_w.device, dtype=w_dt)
                    .reshape(B, H_k, rep, D_k, D_v)
                    .clone(memory_format=torch.contiguous_format)
                )
            state_g.mul_(a1_g)
            res_g = v1_g - torch.matmul(k1_g, state_g)
            state_g.view(BH, D_k, D_v).baddbmm_(
                bk1_g.reshape(BH, D_k, 1), res_g.reshape(BH, 1, D_v)
            )
        else:
            st_in = initial_state.to(device=k_w.device, dtype=w_dt)
            if st_in.is_inference() and not torch.is_inference_mode_enabled():
                st_in = st_in.clone()
            state_g = st_in.reshape(B, H_k, rep, D_k, D_v) * a1_g
            res_g = v1_g - torch.matmul(k1_g, state_g)
            state_g = state_g + torch.matmul(bk1_g, res_g)
        out = torch.matmul(q1_g, state_g).reshape(B, H_v, 1, D_v)
        if not return_bhtd:
            out = out.transpose(1, 2)
        final_state = state_g.reshape(B, H_v, D_k, D_v) if output_final_state else None
        return out.to(q_h.dtype), final_state

    if rep == 1:
        BH = B * H_v
        ks = k_w.reshape(BH, T, D_k).unbind(1)
        bks = (b_w.unsqueeze(-1) * k_w).reshape(BH, T, D_k).unbind(1)
        vs = v_w.reshape(BH, T, D_v).unbind(1)
        alphas = a_w.reshape(BH, T, 1, 1).unbind(1)

        if initial_state is not None:
            state = initial_state.to(device=k_w.device, dtype=w_dt).reshape(BH, D_k, D_v).clone()
        else:
            state = k_w.new_zeros(BH, D_k, D_v)

        if last_only:
            for t in range(T):
                state = state * alphas[t]
                res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
                state = state + torch.bmm(bks[t].unsqueeze(2), res)
            q_last = q_w[:, :, -1:].reshape(BH, 1, D_k)
            out = torch.bmm(q_last, state).view(B, H_v, 1, D_v)
            if not return_bhtd:
                out = out.transpose(1, 2)
            final_state = state.view(B, H_v, D_k, D_v) if output_final_state else None
            return out.to(q_h.dtype), final_state

        qs = q_w.reshape(BH, T, D_k).unbind(1)
        outputs: list[torch.Tensor] = []
        for t in range(T):
            state = state * alphas[t]
            res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
            state = state + torch.bmm(bks[t].unsqueeze(2), res)
            outputs.append(torch.bmm(qs[t].unsqueeze(1), state).squeeze(1))
        out = torch.stack(outputs, dim=1).view(B, H_v, T, D_v)
        if not return_bhtd:
            out = out.transpose(1, 2)
        final_state = state.view(B, H_v, D_k, D_v) if output_final_state else None
        return out.to(q_h.dtype), final_state

    ks_g = k_w.unsqueeze(2).unbind(3)  # each [B, H_k, 1, D_k]
    vs_g = v_w.reshape(B, H_k, rep, T, D_v).unbind(3)  # each [B, H_k, rep, D_v]
    alphas_g = a_w.reshape(B, H_k, rep, T, 1, 1).unbind(3)
    betas_g = b_w.reshape(B, H_k, rep, T, 1, 1).unbind(3)

    if initial_state is not None:
        state_g = (
            initial_state.to(device=k_w.device, dtype=w_dt).reshape(B, H_k, rep, D_k, D_v).clone()
        )
    else:
        state_g = k_w.new_zeros(B, H_k, rep, D_k, D_v)

    if last_only:
        for t in range(T):
            kt = ks_g[t].unsqueeze(-2)  # [B, H_k, 1, 1, D_k]
            state_g = state_g * alphas_g[t]
            res = vs_g[t].unsqueeze(-2) - torch.matmul(kt, state_g)
            state_g = state_g + torch.matmul((betas_g[t] * kt).transpose(-2, -1), res)
        q_last = q_w[:, :, -1:].unsqueeze(2)  # [B, H_k, 1, 1, D_k]
        out = torch.matmul(q_last, state_g).reshape(B, H_v, 1, D_v)
        if not return_bhtd:
            out = out.transpose(1, 2)
        final_state = state_g.reshape(B, H_v, D_k, D_v) if output_final_state else None
        return out.to(q_h.dtype), final_state

    qs_g = q_w.unsqueeze(2).unbind(3)  # each [B, H_k, 1, D_k]
    outputs_g: list[torch.Tensor] = []
    for t in range(T):
        kt = ks_g[t].unsqueeze(-2)
        state_g = state_g * alphas_g[t]
        res = vs_g[t].unsqueeze(-2) - torch.matmul(kt, state_g)
        state_g = state_g + torch.matmul((betas_g[t] * kt).transpose(-2, -1), res)
        outputs_g.append(torch.matmul(qs_g[t].unsqueeze(-2), state_g).squeeze(-2))
    out = torch.stack(outputs_g, dim=3).reshape(B, H_v, T, D_v)
    if not return_bhtd:
        out = out.transpose(1, 2)
    final_state = state_g.reshape(B, H_v, D_k, D_v) if output_final_state else None
    return out.to(q_h.dtype), final_state


def gdn_wy_precompute(
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    chunk_size: int = GDN_WY_CHUNK_SIZE,
) -> list[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]
]:
    """Precompute query-independent WY chunk factors for repeated ``q_h`` / ``B_h`` evaluation.

    Supports native GVA (``k_h: [B, H_k, T, D_k]``, ``v_h: [B, H_v, T, D_v]``, ``H_v % H_k == 0``).
    """
    B, H_k, T, D_k = k_h.shape
    H_v = v_h.shape[1]
    D_v = v_h.shape[-1]
    if H_k < 1 or H_v < 1 or H_v % H_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({H_v}) must be a positive multiple of num_k_heads ({H_k})"
        )
    rep = H_v // H_k
    w_dt = work_dtype(k_h.dtype)
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    g_w = decay_h.to(w_dt)
    b_w = beta_h.to(w_dt)

    state: torch.Tensor | None = (
        initial_state.to(device=k_w.device, dtype=w_dt) if initial_state is not None else None
    )
    if state is not None and state.is_inference() and not torch.is_inference_mode_enabled():
        state = state.clone()
    chunks: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
    ] = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        is_last = end == T
        tril = gdn_tril_mask(C, k_w.device, w_dt)

        kc = k_w[:, :, start:end]
        vc = v_w[:, :, start:end]
        gc = g_w[:, :, start:end]
        bc = b_w[:, :, start:end]

        G = gc.cumsum(dim=-1)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        decay_causal = (diff * tril).exp() * tril

        kk = torch.matmul(kc, kc.transpose(-2, -1))
        state_in = state
        if rep == 1:
            M = (bc.unsqueeze(-1) * decay_causal) * kk
            if state_in is None:
                rhs = bc.unsqueeze(-1) * vc
                e_in = None
            else:
                e_in = G.exp().unsqueeze(-1)
                rhs = bc.unsqueeze(-1) * (vc - torch.matmul(e_in * kc, state_in))
            U = solve_triangular_lower_unit(M, rhs)
            if not last_only or is_last:
                chunks.append((kc, decay_causal, U, G, state_in, e_in))
            if not is_last:
                G_end = G[:, :, -1:]
                end_decay = (G_end - G).exp().unsqueeze(-1)
                state_write = torch.matmul(kc.transpose(-2, -1), end_decay * U)
                state = (
                    state_write
                    if state_in is None
                    else G_end.exp().unsqueeze(-1) * state_in + state_write
                )
        else:
            kc5 = kc.unsqueeze(2)
            vc5 = vc.reshape(B, H_k, rep, C, D_v)
            bc5 = bc.reshape(B, H_k, rep, C)
            dc5 = decay_causal.reshape(B, H_k, rep, C, C)
            M5 = (bc5.unsqueeze(-1) * dc5) * kk.unsqueeze(2)
            if state_in is None:
                rhs5 = bc5.unsqueeze(-1) * vc5
                e_in = None
            else:
                e_in = G.exp().unsqueeze(-1)
                e_in5 = e_in.reshape(B, H_k, rep, C, 1)
                rhs5 = bc5.unsqueeze(-1) * (
                    vc5 - torch.matmul(e_in5 * kc5, state_in.reshape(B, H_k, rep, D_k, D_v))
                )
            U = solve_triangular_lower_unit(
                M5.reshape(B * H_v, C, C), rhs5.reshape(B * H_v, C, D_v)
            ).view(B, H_v, C, D_v)
            if not last_only or is_last:
                chunks.append((kc, decay_causal, U, G, state_in, e_in))
            if not is_last:
                G_end = G[:, :, -1:]
                end_decay5 = (G_end - G).exp().reshape(B, H_k, rep, C, 1)
                U5 = U.reshape(B, H_k, rep, C, D_v)
                state_write = torch.matmul(kc5.transpose(-2, -1), end_decay5 * U5).reshape(
                    B, H_v, D_k, D_v
                )
                state = (
                    state_write
                    if state_in is None
                    else G_end.exp().unsqueeze(-1) * state_in + state_write
                )

    return chunks


def gdn_wy_query(
    q_h: torch.Tensor,
    cache: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
    ],
    *,
    last_only: bool = False,
) -> torch.Tensor:
    """Evaluate exact bGDN output ``[B, Tq, H_v, D_v]`` for ``q_h`` using ``gdn_wy_precompute``."""
    w_dt = cache[0][0].dtype
    q_w = q_h.to(w_dt)
    B, H_k = q_w.shape[0], q_w.shape[1]
    H_v = cache[0][2].shape[1]
    if H_v % H_k != 0:
        raise ValueError(
            f"For GVA, cached num_v_heads ({H_v}) must be divisible by q_h num_k_heads ({H_k})"
        )
    rep = H_v // H_k
    if last_only:
        kc, decay_causal, U, G, state_in, _ = cache[-1]
        qc_last = q_w[:, :, -1:]
        if rep == 1:
            a_last = decay_causal[:, :, -1:, :] * torch.matmul(qc_last, kc.transpose(-2, -1))
            oc = torch.matmul(a_last, U)
            if state_in is not None:
                e_last = G[:, :, -1:].exp().unsqueeze(-1)
                oc = oc + torch.matmul(e_last * qc_last, state_in)
            return oc.transpose(1, 2).to(q_h.dtype)
        C = kc.shape[2]
        D_v = U.shape[-1]
        D_k = kc.shape[-1]
        qk_last = torch.matmul(qc_last, kc.transpose(-2, -1)).unsqueeze(2)
        a_last = decay_causal[:, :, -1:, :].view(B, H_k, rep, 1, C) * qk_last
        oc5 = torch.matmul(a_last, U.view(B, H_k, rep, C, D_v))
        if state_in is not None:
            e_last5 = G[:, :, -1:].exp().view(B, H_k, rep, 1, 1)
            oc5 = oc5 + torch.matmul(
                e_last5 * qc_last.unsqueeze(2), state_in.view(B, H_k, rep, D_k, D_v)
            )
        return oc5.reshape(B, H_v, 1, D_v).transpose(1, 2).to(q_h.dtype)

    chunks_out: list[torch.Tensor] = []
    pos = 0
    for kc, decay_causal, U, _G, state_in, e_in in cache:
        C = kc.shape[2]
        qc = q_w[:, :, pos : pos + C]
        pos += C
        if rep == 1:
            a = decay_causal * torch.matmul(qc, kc.transpose(-2, -1))
            oc = torch.matmul(a, U)
            if state_in is not None and e_in is not None:
                oc = oc + torch.matmul(e_in * qc, state_in)
            chunks_out.append(oc)
        else:
            D_v = U.shape[-1]
            D_k = kc.shape[-1]
            qk = torch.matmul(qc, kc.transpose(-2, -1)).unsqueeze(2)
            a = decay_causal.view(B, H_k, rep, C, C) * qk
            oc5 = torch.matmul(a, U.view(B, H_k, rep, C, D_v))
            if state_in is not None and e_in is not None:
                e_in5 = e_in.view(B, H_k, rep, C, 1)
                oc5 = oc5 + torch.matmul(
                    e_in5 * qc.unsqueeze(2), state_in.view(B, H_k, rep, D_k, D_v)
                )
            chunks_out.append(oc5.reshape(B, H_v, C, D_v))
    out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
    return out_h.transpose(1, 2).to(q_h.dtype)


def gdn_recurrence_wy(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    output_final_state: bool = False,
    return_bhtd: bool = False,
    chunk_size: int = GDN_WY_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact parallel chunked WY delta-rule recurrence (differentiable, GPU & CPU fast path).

    Supports native GVA (``q_h, k_h: [B, H_k, T, D_k]``, ``v_h: [B, H_v, T, D_v]``, ``H_v % H_k == 0``)
    without repeating ``q_h`` or ``k_h`` (``kk`` and ``qk`` are computed once at ``H_k``).
    """
    H_k, H_v, rep = _resolve_gva_heads(q_h, k_h, v_h)
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    w_dt = work_dtype(k_h.dtype)
    q_w = q_h.to(w_dt)
    if scale != 1.0:
        q_w = q_w * scale
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    g_w = decay_h.to(w_dt)
    b_w = beta_h.to(w_dt)

    if T <= chunk_size and not output_final_state and initial_state is None:
        tril = gdn_tril_mask(T, k_w.device, w_dt)
        if rep == 1:
            BH = B * H_v
            k3 = k_w.reshape(BH, T, D_k)
            v3 = v_w.reshape(BH, T, D_v)
            g3 = g_w.reshape(BH, T)
            b3 = b_w.reshape(BH, T)

            G = g3.cumsum(dim=-1)
            decay_causal = ((G.unsqueeze(-1) - G.unsqueeze(-2)) * tril).exp() * tril
            M = (b3.unsqueeze(-1) * decay_causal) * torch.bmm(k3, k3.transpose(-2, -1))
            U = solve_triangular_lower_unit(M, b3.unsqueeze(-1) * v3)

            if last_only:
                q3 = q_w[:, :, -1:].reshape(BH, 1, D_k)
                a_last = decay_causal[:, -1:, :] * torch.bmm(q3, k3.transpose(-2, -1))
                out_h = torch.bmm(a_last, U).view(B, H_v, 1, D_v)
            else:
                q3 = q_w.reshape(BH, T, D_k)
                a = decay_causal * torch.bmm(q3, k3.transpose(-2, -1))
                out_h = torch.bmm(a, U).view(B, H_v, T, D_v)
        else:
            kk = torch.matmul(k_w, k_w.transpose(-2, -1)).unsqueeze(2)  # [B, H_k, 1, T, T]
            g5 = g_w.reshape(B, H_k, rep, T)
            b5 = b_w.reshape(B, H_k, rep, T)
            v5 = v_w.reshape(B, H_k, rep, T, D_v)

            G = g5.cumsum(dim=-1)
            decay_causal = ((G.unsqueeze(-1) - G.unsqueeze(-2)) * tril).exp() * tril
            M = ((b5.unsqueeze(-1) * decay_causal) * kk).reshape(B * H_v, T, T)
            rhs = (b5.unsqueeze(-1) * v5).reshape(B * H_v, T, D_v)
            U5 = solve_triangular_lower_unit(M, rhs).view(B, H_k, rep, T, D_v)

            if last_only:
                qk_last = torch.matmul(q_w[:, :, -1:], k_w.transpose(-2, -1)).unsqueeze(2)
                a_last = decay_causal[..., -1:, :] * qk_last
                out_h = torch.matmul(a_last, U5).reshape(B, H_v, 1, D_v)
            else:
                qk = torch.matmul(q_w, k_w.transpose(-2, -1)).unsqueeze(2)
                a = decay_causal * qk
                out_h = torch.matmul(a, U5).reshape(B, H_v, T, D_v)
        if not return_bhtd:
            out_h = out_h.transpose(1, 2)
        return out_h.to(q_h.dtype), None

    BH = B * H_v
    state: torch.Tensor | None = (
        initial_state.to(device=k_w.device, dtype=w_dt) if initial_state is not None else None
    )
    if state is not None and state.is_inference() and not torch.is_inference_mode_enabled():
        state = state.clone()
    if state is not None:
        state = state.reshape(BH, D_k, D_v) if rep == 1 else state.reshape(B, H_k, rep, D_k, D_v)
    chunks_out: list[torch.Tensor] = []

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        is_last = end == T
        tril = gdn_tril_mask(C, k_w.device, w_dt)

        kc = k_w[:, :, start:end]
        vc = v_w[:, :, start:end]
        gc = g_w[:, :, start:end]
        bc = b_w[:, :, start:end]

        if rep == 1:
            kc3 = kc.reshape(BH, C, D_k)
            vc3 = vc.reshape(BH, C, D_v)
            gc3 = gc.reshape(BH, C)
            bc3 = bc.reshape(BH, C)

            G3 = gc3.cumsum(dim=-1)
            decay_causal3 = ((G3.unsqueeze(-1) - G3.unsqueeze(-2)) * tril).exp() * tril

            M3 = (bc3.unsqueeze(-1) * decay_causal3) * torch.bmm(kc3, kc3.transpose(-2, -1))
            e_c3: torch.Tensor | None = None
            if state is None:
                rhs3 = bc3.unsqueeze(-1) * vc3
            else:
                e_c3 = G3.exp().unsqueeze(-1)
                rhs3 = bc3.unsqueeze(-1) * (vc3 - torch.bmm(e_c3 * kc3, state))

            U3 = solve_triangular_lower_unit(M3, rhs3)

            if not last_only or is_last:
                if last_only:
                    qc_last3 = q_w[:, :, -1:].reshape(BH, 1, D_k)
                    a_last3 = decay_causal3[:, -1:, :] * torch.bmm(qc_last3, kc3.transpose(-2, -1))
                    oc3 = torch.bmm(a_last3, U3)
                    if state is not None:
                        assert e_c3 is not None
                        oc3 = oc3 + torch.bmm(e_c3[:, -1:, :] * qc_last3, state)
                    chunks_out.append(oc3.view(B, H_v, 1, D_v))
                else:
                    qc3 = q_w[:, :, start:end].reshape(BH, C, D_k)
                    a3 = decay_causal3 * torch.bmm(qc3, kc3.transpose(-2, -1))
                    oc3 = torch.bmm(a3, U3)
                    if state is not None:
                        assert e_c3 is not None
                        oc3 = oc3 + torch.bmm(e_c3 * qc3, state)
                    chunks_out.append(oc3.view(B, H_v, C, D_v))

            if not is_last or output_final_state:
                G_end3 = G3[:, -1:]
                end_decay3 = (G_end3 - G3).exp().unsqueeze(-1)
                state_write3 = torch.bmm(kc3.transpose(-2, -1), end_decay3 * U3)
                if state is None:
                    state = state_write3
                else:
                    assert e_c3 is not None
                    state = e_c3[:, -1:, :] * state + state_write3
        else:
            kc5 = kc.unsqueeze(2)
            vc5 = vc.reshape(B, H_k, rep, C, D_v)
            gc5 = gc.reshape(B, H_k, rep, C)
            bc5 = bc.reshape(B, H_k, rep, C)

            G5 = gc5.cumsum(dim=-1)
            decay_causal5 = ((G5.unsqueeze(-1) - G5.unsqueeze(-2)) * tril).exp() * tril

            kk = torch.matmul(kc, kc.transpose(-2, -1)).unsqueeze(2)
            M5 = (bc5.unsqueeze(-1) * decay_causal5) * kk
            e_c5: torch.Tensor | None = None
            if state is None:
                rhs5 = bc5.unsqueeze(-1) * vc5
            else:
                e_c5 = G5.exp().unsqueeze(-1)
                rhs5 = bc5.unsqueeze(-1) * (vc5 - torch.matmul(e_c5 * kc5, state))

            U5 = solve_triangular_lower_unit(
                M5.reshape(BH, C, C), rhs5.reshape(BH, C, D_v)
            ).view(B, H_k, rep, C, D_v)

            if not last_only or is_last:
                if last_only:
                    qc_last = q_w[:, :, -1:]
                    qk_last = torch.matmul(qc_last, kc.transpose(-2, -1)).unsqueeze(2)
                    a_last5 = decay_causal5[..., -1:, :] * qk_last
                    oc5 = torch.matmul(a_last5, U5)
                    if state is not None:
                        assert e_c5 is not None
                        oc5 = oc5 + torch.matmul(e_c5[..., -1:, :] * qc_last.unsqueeze(2), state)
                    chunks_out.append(oc5.reshape(B, H_v, 1, D_v))
                else:
                    qc = q_w[:, :, start:end]
                    qk = torch.matmul(qc, kc.transpose(-2, -1)).unsqueeze(2)
                    a5 = decay_causal5 * qk
                    oc5 = torch.matmul(a5, U5)
                    if state is not None:
                        assert e_c5 is not None
                        oc5 = oc5 + torch.matmul(e_c5 * qc.unsqueeze(2), state)
                    chunks_out.append(oc5.reshape(B, H_v, C, D_v))

            if not is_last or output_final_state:
                G_end5 = G5[..., -1:]
                end_decay5 = (G_end5 - G5).exp().unsqueeze(-1)
                state_write5 = torch.matmul(kc5.transpose(-2, -1), end_decay5 * U5)
                if state is None:
                    state = state_write5
                else:
                    assert e_c5 is not None
                    state = e_c5[..., -1:, :] * state + state_write5

    out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
    if not return_bhtd:
        out_h = out_h.transpose(1, 2)
    final_state = (
        state.reshape(B, H_v, D_k, D_v) if (output_final_state and state is not None) else None
    )
    return out_h.to(q_h.dtype), final_state


def gdn_recurrence(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor | None,
    beta_h: torch.Tensor | None,
    *,
    scale: float = 1.0,
    decay_h: torch.Tensor | None = None,
    b_logits: torch.Tensor | None = None,
    raw_decay: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    output_final_state: bool = False,
    allow_fla: bool = True,
    return_bhtd: bool = False,
    inplace_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unified exact bGDN recurrence dispatcher (FLA on CUDA -> WY -> sequential fallback).

    Inputs use ``[B, H_k, T, D_k]`` for ``q_h`` / ``k_h`` and ``[B, H_v, T, D_v]`` for ``v_h``
    (native GVA when ``H_v % H_k == 0``; pass ``scale=D_k**-0.5`` or pre-scale ``q_h``);
    returns ``(output [B, Tq, H_v, D_v] or [B, H_v, Tq, D_v] if return_bhtd,
    final_state | None)``.
    """
    _resolve_gva_heads(q_h, k_h, v_h)
    T, D = k_h.shape[2], k_h.shape[3]
    can_use_fla = (
        allow_fla
        and not last_only
        and k_h.dtype != torch.float64
        and not is_functorch_or_forward_ad(q_h, k_h, v_h, alpha_h, beta_h, decay_h, b_logits, raw_decay, initial_state)
        and should_use_fla_gdn(k_h.device, T, D)
        and (
            decay_h is not None
            or (raw_decay is not None and A_log is not None and dt_bias is not None)
        )
        and (beta_h is not None or b_logits is not None)
    )
    if can_use_fla:
        need_state_params = (
            (("initial_state",) if initial_state is not None else ())
            + (("output_final_state",) if output_final_state else ())
        )
        if need_state_params:
            will_use_rec = (
                _fla_rec_gdn is not None
                and not torch.is_grad_enabled()
                and (T <= 16 or ((output_final_state or initial_state is not None) and T <= 64))
                and _has_params(_fla_rec_gdn, ("q", "k", "v", "g", "beta", "scale") + need_state_params)
            )
            can_use_fla = will_use_rec or _has_params(_fla_chunk_gdn, need_state_params)
    if can_use_fla:
        out, st = fla_gdn_recurrence(
            q=q_h.transpose(1, 2),
            k=k_h.transpose(1, 2),
            v=v_h.transpose(1, 2),
            scale=scale,
            beta=None if beta_h is None else beta_h.transpose(1, 2),
            b_logits=b_logits,
            decay=None if decay_h is None else decay_h.transpose(1, 2),
            raw_decay=raw_decay,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        out = out.transpose(1, 2) if return_bhtd else out
        return out.to(q_h.dtype), st

    w_dt = work_dtype(k_h.dtype)
    if beta_h is None:
        if b_logits is None:
            raise ValueError("Either beta_h or b_logits must be provided to gdn_recurrence")
        beta_eff = (2.0 * torch.sigmoid(b_logits.to(w_dt))).transpose(1, 2)
    else:
        beta_eff = beta_h

    decay_eff = decay_h
    if decay_eff is None and alpha_h is None:
        if raw_decay is None or A_log is None or dt_bias is None:
            raise ValueError(
                "Either decay_h, alpha_h, or (raw_decay, A_log, dt_bias) must be provided"
            )
        decay_eff = gdn_decay(raw_decay, A_log, dt_bias).transpose(1, 2)

    if decay_eff is not None and T > 1 and (k_h.device.type != "cpu" or D > 8 or T >= 4):
        return gdn_recurrence_wy(
            q_h,
            k_h,
            v_h,
            decay_eff,
            beta_eff,
            scale=scale,
            initial_state=initial_state,
            last_only=last_only,
            output_final_state=output_final_state,
            return_bhtd=return_bhtd,
        )

    if alpha_h is None:
        assert decay_eff is not None
        alpha_eff = decay_eff.exp()
    else:
        alpha_eff = alpha_h
    return gdn_recurrence_sequential(
        q_h,
        k_h,
        v_h,
        alpha_eff,
        beta_eff,
        scale=scale,
        initial_state=initial_state,
        last_only=last_only,
        output_final_state=output_final_state,
        return_bhtd=return_bhtd,
        inplace_state=inplace_state,
    )
