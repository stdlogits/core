"""Shared Bilinear Gated DeltaNet (bGDN) kernels, normalization, and attention masks.

Pure-PyTorch implementation of gain-free RMS normalization, MPS-safe L2 normalization,
causal depthwise 1D convolution (stateless and stateful for cached decoding), fused QKV
conv+SiLU+L2Norm, decay gate, exact parallel chunked WY recurrence, sequential reference
recurrence, and signature-probed optional CUDA ``fla`` dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import inspect
from typing import Any, cast

import torch
import torch.nn.functional as F

from ._device import (
    clone_if_inference,
    disable_autocast,
    is_functorch_or_forward_ad,
    solve_triangular_lower_unit,
    work_dtype,
)

_GDN_FLA_MAX_HEAD_DIM = 256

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


def should_use_fla_gdn(
    device: torch.device,
    seq_len: int,
    head_dim: int,
    *,
    v_head_dim: int | None = None,
) -> bool:
    """Dispatch to FLA on CUDA at shapes (1 <= T, K/V <= 256, T >= 32 or K >= 32) where it beats WY."""
    return (
        device.type == "cuda"
        and seq_len >= 1
        and head_dim <= _GDN_FLA_MAX_HEAD_DIM
        and (v_head_dim is None or v_head_dim <= _GDN_FLA_MAX_HEAD_DIM)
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
    if torch.compiler.is_compiling():
        return torch.tril(torch.ones((size, size), dtype=dtype, device=device), diagonal=0)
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
    if torch.compiler.is_compiling():
        return torch.triu(torch.ones((size, size), dtype=torch.bool, device=device), diagonal=1)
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
    """Exact analytical backward for ``x * rsqrt(sum(x^2) + eps)`` (supports 2nd-order grads)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, eps: float) -> torch.Tensor:
        inv = torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)
        y = x * inv
        ctx.eps = eps
        ctx.save_for_backward(x, y, inv)
        return y

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override]
        dy = grad_outputs[0]
        x, y, inv = ctx.saved_tensors
        if torch.is_grad_enabled():
            inv = torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + ctx.eps)
            y = x * inv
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
    if (
        x.device.type == "cuda"
        or (x.device.type == "cpu" and K > 4)
        or (
            x.device.type == "mps"
            and not (
                K <= 4
                and (
                    (torch.is_grad_enabled() and (x.requires_grad or w2.requires_grad))
                    or x.dtype == torch.bfloat16
                )
            )
        )
    ):
        return F.conv1d(
            x.transpose(1, 2),
            w2.to(x.dtype).unsqueeze(1),
            padding=K - 1,
            groups=x.shape[-1],
        )[:, :, :T].transpose(1, 2).to(x.dtype)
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
                new_state = combined[:, :, -K:].contiguous()
            else:
                new_state = F.pad(combined, (K - combined.shape[-1], 0)).contiguous()
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        return out, new_state

    use_lag_sum = (x.device.type == "cpu" and K <= 4) or (
        x.device.type == "mps"
        and K <= 4
        and (
            (
                torch.is_grad_enabled()
                and (
                    x.requires_grad
                    or w2.requires_grad
                    or (conv_state is not None and conv_state.requires_grad)
                )
            )
            or x.dtype == torch.bfloat16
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
    out = F.conv1d(combined, w3.to(xt.dtype), bias=None, groups=C).transpose(1, 2).to(x.dtype)
    if contiguous:
        out = out.contiguous()
    new_state = None
    if update_state:
        if combined.shape[-1] >= K:
            new_state = combined[:, :, -K:].contiguous()
        else:
            new_state = F.pad(combined, (K - combined.shape[-1], 0)).contiguous()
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
        and raw_a.numel() > 0
        and raw_a.dtype != torch.float64
        and raw_a.ndim == 3
        and not torch.compiler.is_compiling()
        and not is_functorch_or_forward_ad(raw_a, A_log, dt_bias)
    ):
        _ensure_fla_loaded()
        if _fla_fused_gdn_gate is not None:
            return _fla_gate_call(
                raw_a,
                A_log.reshape(-1).float().contiguous(),
                dt_bias.reshape(-1).float().contiguous(),
                torch.float32,
            )
    w_dt = work_dtype(raw_a.dtype)
    with disable_autocast(raw_a.device):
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
    B, T, _, D_k = k.shape
    H_v, D_v = v.shape[2], v.shape[3]
    if T == 0 or B == 0:
        out = q.new_empty((B, T, H_v, D_v))
        final_state: torch.Tensor | None = None
        if output_final_state:
            if initial_state is not None:
                final_state = (
                    initial_state.to(device=q.device, dtype=torch.float32)
                    .reshape(B, H_v, D_k, D_v)
                    .clone()
                )
            else:
                final_state = q.new_zeros((B, H_v, D_k, D_v), dtype=torch.float32)
        return out, final_state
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
        st_in = initial_state.to(device=q.device, dtype=torch.float32).contiguous()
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

    if beta is None and has_neg_eig and b_logits is not None:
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

    if (
        decay is None
        and has_gate_in_kernel
        and raw_decay is not None
        and A_log is not None
        and dt_bias is not None
    ):
        kwargs["g"] = raw_decay.to(compute_dtype).contiguous()
        kwargs["A_log"] = A_log.reshape(H_v).float().contiguous()
        kwargs["dt_bias"] = dt_bias.reshape(H_v).float().contiguous()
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


def _empty_gdn_recurrence_result(
    q_h: torch.Tensor,
    H_v: int,
    D_k: int,
    D_v: int,
    *,
    w_dt: torch.dtype,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    return_bhtd: bool,
    T: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B = q_h.shape[0]
    out_shape = (B, H_v, T, D_v) if return_bhtd else (B, T, H_v, D_v)
    out = q_h.new_empty(out_shape)
    final_state: torch.Tensor | None = None
    if output_final_state:
        if initial_state is not None:
            final_state = (
                initial_state.to(device=q_h.device, dtype=w_dt)
                .reshape(B, H_v, D_k, D_v)
                .clone()
            )
        else:
            final_state = q_h.new_zeros((B, H_v, D_k, D_v), dtype=w_dt)
    return out, final_state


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
    if T == 0 or B == 0:
        return _empty_gdn_recurrence_result(
            q_h,
            H_v,
            D_k,
            D_v,
            w_dt=w_dt,
            initial_state=initial_state,
            output_final_state=output_final_state,
            return_bhtd=return_bhtd,
            T=0 if T == 0 else (1 if last_only else T),
        )

    with disable_autocast(q_h.device):
        return _gdn_recurrence_sequential_impl(
            q_h,
            k_h,
            v_h,
            alpha_h,
            beta_h,
            H_k=H_k,
            H_v=H_v,
            rep=rep,
            w_dt=w_dt,
            scale=scale,
            initial_state=initial_state,
            last_only=last_only,
            output_final_state=output_final_state,
            return_bhtd=return_bhtd,
            inplace_state=inplace_state,
        )


def _gdn_recurrence_sequential_impl(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    H_k: int,
    H_v: int,
    rep: int,
    w_dt: torch.dtype,
    scale: float,
    initial_state: torch.Tensor | None,
    last_only: bool,
    output_final_state: bool,
    return_bhtd: bool,
    inplace_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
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
        else:
            q1 = q_w.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
            k1 = k_w.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
        v1 = v_w.reshape(BH, 1, D_v)
        a1 = a_w.reshape(BH, 1, 1)
        bk1 = (b_w.reshape(BH, 1, 1) * k1).transpose(1, 2)  # [BH, D_k, 1]
        allow_inplace = (
            not torch.is_grad_enabled()
            and not is_functorch_or_forward_ad(q_h, k_h, v_h, alpha_h, beta_h, initial_state)
        )
        if initial_state is None:
            state = torch.bmm(bk1, v1)
        elif allow_inplace:
            if (
                inplace_state
                and initial_state.device == k_w.device
                and initial_state.dtype == w_dt
                and initial_state.is_contiguous()
                and not initial_state.requires_grad
                and (
                    torch.compiler.is_compiling()
                    or not initial_state.is_inference()
                    or torch.is_inference_mode_enabled()
                )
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
            st_in = clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt))
            state = st_in.reshape(BH, D_k, D_v) * a1
            res = v1 - torch.bmm(k1, state)
            state = state + torch.bmm(bk1, res)
        out = torch.bmm(q1, state).view(B, H_v, 1, D_v)
        if not return_bhtd:
            out = out.transpose(1, 2)
        final_state = state.view(B, H_v, D_k, D_v) if output_final_state else None
        return out.to(q_h.dtype), final_state

    if rep == 1 or k_w.device.type == "cpu":
        BH = B * H_v
        k_v = k_w if rep == 1 else k_w.unsqueeze(2).expand(B, H_k, rep, T, D_k).reshape(B, H_v, T, D_k)
        ks = k_v.reshape(BH, T, D_k).unbind(1)
        bks = (b_w.unsqueeze(-1) * k_v).reshape(BH, T, D_k).unbind(1)
        vs = v_w.reshape(BH, T, D_v).unbind(1)
        alphas = a_w.reshape(BH, T, 1, 1).unbind(1)

        if initial_state is not None:
            state = (
                clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt))
                .reshape(BH, D_k, D_v)
                .clone()
            )
        else:
            state = k_w.new_zeros(BH, D_k, D_v)

        if last_only:
            for t in range(T):
                state = state * alphas[t]
                res = vs[t].unsqueeze(1) - torch.bmm(ks[t].unsqueeze(1), state)
                state = state + torch.bmm(bks[t].unsqueeze(2), res)
            q_last_raw = q_w[:, :, -1:]
            q_last = (
                q_last_raw.reshape(BH, 1, D_k)
                if rep == 1
                else q_last_raw.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
            )
            out = torch.bmm(q_last, state).view(B, H_v, 1, D_v)
            if not return_bhtd:
                out = out.transpose(1, 2)
            final_state = state.view(B, H_v, D_k, D_v) if output_final_state else None
            return out.to(q_h.dtype), final_state

        q_v = q_w if rep == 1 else q_w.unsqueeze(2).expand(B, H_k, rep, T, D_k).reshape(B, H_v, T, D_k)
        qs = q_v.reshape(BH, T, D_k).unbind(1)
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
            clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt))
            .reshape(B, H_k, rep, D_k, D_v)
            .clone()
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


@dataclass
class _GDNWYChunk:
    k_c_t: torch.Tensor            # [N_k, D_k, C] (N_k = B * H_k * nc for full, B * H_k for tail)
    decay_causal: torch.Tensor     # [N_v, C, C]
    U_c: torch.Tensor              # [N_v, C, D_v]
    G_c: torch.Tensor              # [N_v, C]
    state_in: torch.Tensor | None  # [N_v, D_k, D_v]
    e_in: torch.Tensor | None      # [N_v, C, 1]


@dataclass
class GDNWYCache:
    """Precomputed query-independent GDN WY state for repeated ``q_h`` / ``B_h`` evaluation."""

    B: int
    H_k: int
    H_v: int
    T: int
    D_k: int
    D_v: int
    dtype: torch.dtype
    last_only: bool
    final_state: torch.Tensor | None  # [BH, D_k, D_v] when last_only=True
    full_chunks: _GDNWYChunk | None = None
    n_full: int = 0
    chunk_size: int = GDN_WY_CHUNK_SIZE
    tail_chunk: _GDNWYChunk | None = None


def gdn_wy_precompute(
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    chunk_size: int = GDN_WY_CHUNK_SIZE,
) -> GDNWYCache:
    """Precompute query-independent WY chunk factors for repeated ``q_h`` / ``B_h`` evaluation.

    Supports native GVA (``k_h: [B, H_k, T, D_k]``, ``v_h: [B, H_v, T, D_v]``, ``H_v % H_k == 0``).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    B, H_k, T, D_k = k_h.shape
    H_v = v_h.shape[1]
    D_v = v_h.shape[-1]
    if H_k < 1 or H_v < 1 or H_v % H_k != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({H_v}) must be a positive multiple of num_k_heads ({H_k})"
        )
    if decay_h.shape != (B, H_v, T):
        raise ValueError(f"decay_h must have shape {(B, H_v, T)}, got {tuple(decay_h.shape)}")
    rep = H_v // H_k
    BH = B * H_v
    w_dt = work_dtype(k_h.dtype)

    if T == 0 or B == 0:
        fin = (
            clone_if_inference(initial_state.to(device=k_h.device, dtype=w_dt))
            .reshape(BH, D_k, D_v)
            .clone()
            if initial_state is not None
            else k_h.new_zeros((BH, D_k, D_v), dtype=w_dt)
        )
        return GDNWYCache(
            B=B,
            H_k=H_k,
            H_v=H_v,
            T=T,
            D_k=D_k,
            D_v=D_v,
            dtype=w_dt,
            last_only=last_only,
            final_state=fin if last_only else None,
            chunk_size=chunk_size,
        )

    with disable_autocast(k_h.device):
        return _gdn_wy_precompute_impl(
            k_h,
            v_h,
            decay_h,
            beta_h,
            B=B,
            H_k=H_k,
            H_v=H_v,
            T=T,
            D_k=D_k,
            D_v=D_v,
            rep=rep,
            BH=BH,
            w_dt=w_dt,
            initial_state=initial_state,
            last_only=last_only,
            chunk_size=chunk_size,
        )


def _gdn_wy_precompute_impl(
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    B: int,
    H_k: int,
    H_v: int,
    T: int,
    D_k: int,
    D_v: int,
    rep: int,
    BH: int,
    w_dt: torch.dtype,
    initial_state: torch.Tensor | None,
    last_only: bool,
    chunk_size: int,
) -> GDNWYCache:
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    g_w = decay_h.to(w_dt).clamp_min(-105.0 if w_dt == torch.float32 else -750.0)
    b_w = beta_h.to(w_dt)

    state: torch.Tensor | None = (
        clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt)).reshape(BH, D_k, D_v)
        if initial_state is not None
        else None
    )

    # Single-chunk fast path (T <= chunk_size): skip W_k solve when initial_state is None.
    if T <= chunk_size:
        tril = gdn_tril_mask(T, k_w.device, w_dt)
        kc_k = k_w.reshape(B * H_k, T, D_k)
        kc_k_t = kc_k.transpose(-2, -1)
        vc_s = v_w.reshape(BH, T, D_v)
        gc_s = g_w.reshape(BH, T)
        bc_s = b_w.reshape(BH, T)

        G_s = gc_s.cumsum(dim=-1)
        dc_s = ((G_s.unsqueeze(-1) - G_s.unsqueeze(-2)) * tril).exp() * tril
        kk_k = torch.bmm(kc_k, kc_k_t)
        kk_v = (
            kk_k
            if rep == 1
            else kk_k.view(B, H_k, 1, T, T).expand(B, H_k, rep, T, T).reshape(BH, T, T)
        )
        kc_v = (
            kc_k
            if rep == 1
            else kc_k.view(B, H_k, 1, T, D_k).expand(B, H_k, rep, T, D_k).reshape(BH, T, D_k)
        )
        M_s = (bc_s.unsqueeze(-1) * dc_s) * kk_v
        if state is None:
            e_in_s: torch.Tensor | None = None
            rhs_s = bc_s.unsqueeze(-1) * vc_s
        else:
            e_in_s = G_s.exp().unsqueeze(-1)
            rhs_s = bc_s.unsqueeze(-1) * (vc_s - torch.bmm(e_in_s * kc_v, state))
        U_s = solve_triangular_lower_unit(M_s, rhs_s)

        if last_only:
            end_decay_s = (G_s[:, -1:] - G_s).exp().unsqueeze(-1)
            sw_s = torch.bmm(kc_v.transpose(-2, -1), end_decay_s * U_s)
            if state is None:
                fin_s = sw_s
            else:
                assert e_in_s is not None
                fin_s = e_in_s[:, -1:, :] * state + sw_s
            return GDNWYCache(
                B=B,
                H_k=H_k,
                H_v=H_v,
                T=T,
                D_k=D_k,
                D_v=D_v,
                dtype=w_dt,
                last_only=True,
                final_state=fin_s,
                chunk_size=chunk_size,
            )

        chunk_s = _GDNWYChunk(
            k_c_t=kc_k_t,
            decay_causal=dc_s,
            U_c=U_s,
            G_c=G_s,
            state_in=state,
            e_in=e_in_s,
        )
        return GDNWYCache(
            B=B,
            H_k=H_k,
            H_v=H_v,
            T=T,
            D_k=D_k,
            D_v=D_v,
            dtype=w_dt,
            last_only=False,
            final_state=None,
            full_chunks=None,
            n_full=0,
            chunk_size=chunk_size,
            tail_chunk=chunk_s,
        )

    # On MPS, zero-pad remainder chunks (T % chunk_size != 0) to a multiple of chunk_size so
    # precompute and query avoid distinct rem-sized bmm shapes on MPS's 15-entry bmm cache.
    T_orig = T
    if k_h.device.type == "mps" and T % chunk_size != 0:
        pad = chunk_size - (T % chunk_size)
        k_w = F.pad(k_w, (0, 0, 0, pad))
        v_w = F.pad(v_w, (0, 0, 0, pad))
        g_w = F.pad(g_w, (0, pad))
        b_w = F.pad(b_w, (0, pad))
        T = T + pad

    nc = T // chunk_size
    rem = T - nc * chunk_size
    t_full = nc * chunk_size
    tril_f = gdn_tril_mask(chunk_size, k_w.device, w_dt)

    kc_f_k = k_w[:, :, :t_full].reshape(B * H_k * nc, chunk_size, D_k)
    kc_f_k_t = kc_f_k.transpose(-2, -1)
    vc_f = v_w[:, :, :t_full].reshape(BH * nc, chunk_size, D_v)
    gc_f = g_w[:, :, :t_full].reshape(BH * nc, chunk_size)
    bc_f = b_w[:, :, :t_full].reshape(BH * nc, chunk_size)

    G_f = gc_f.cumsum(dim=-1)
    dc_f = ((G_f.unsqueeze(-1) - G_f.unsqueeze(-2)) * tril_f).exp() * tril_f
    kk_f_k = torch.bmm(kc_f_k, kc_f_k_t)
    kk_f = (
        kk_f_k
        if rep == 1
        else kk_f_k.view(B, H_k, 1, nc, chunk_size, chunk_size)
        .expand(B, H_k, rep, nc, chunk_size, chunk_size)
        .reshape(BH * nc, chunk_size, chunk_size)
    )
    kc_f_v = (
        kc_f_k
        if rep == 1
        else kc_f_k.view(B, H_k, 1, nc, chunk_size, D_k)
        .expand(B, H_k, rep, nc, chunk_size, D_k)
        .reshape(BH * nc, chunk_size, D_k)
    )

    M_f = (bc_f.unsqueeze(-1) * dc_f) * kk_f
    e_c_f = G_f.exp().unsqueeze(-1)
    rhs_cat = torch.cat((bc_f.unsqueeze(-1) * (e_c_f * kc_f_v), bc_f.unsqueeze(-1) * vc_f), dim=-1)
    WU = solve_triangular_lower_unit(M_f, rhs_cat)
    W_k_f, U_v_f = WU.split((D_k, D_v), dim=-1)

    W_k_steps = W_k_f.view(BH, nc, chunk_size, D_k).unbind(1)
    U_v_steps = U_v_f.view(BH, nc, chunk_size, D_v).unbind(1)
    end_decay_f = (G_f[:, -1:] - G_f).exp().unsqueeze(-1)
    k_end_t_steps = (
        (end_decay_f * kc_f_v).transpose(-2, -1).view(BH, nc, D_k, chunk_size).unbind(1)
    )
    e_end_steps = e_c_f[:, -1:, :].view(BH, nc, 1, 1).unbind(1)

    u_list: list[torch.Tensor] = []
    st_list: list[torch.Tensor] = []
    zero_st = k_w.new_zeros((BH, D_k, D_v))
    for i in range(nc):
        st_in = state
        u_i = U_v_steps[i] if st_in is None else (U_v_steps[i] - torch.bmm(W_k_steps[i], st_in))
        if not last_only:
            u_list.append(u_i)
            st_list.append(zero_st if st_in is None else st_in)
        sw = torch.bmm(k_end_t_steps[i], u_i)
        state = sw if st_in is None else (e_end_steps[i] * st_in + sw)

    full_chunk_obj: _GDNWYChunk | None = None
    if not last_only:
        full_chunk_obj = _GDNWYChunk(
            k_c_t=kc_f_k_t,
            decay_causal=dc_f,
            U_c=torch.stack(u_list, dim=1).reshape(BH * nc, chunk_size, D_v),
            G_c=G_f,
            state_in=torch.stack(st_list, dim=1).reshape(BH * nc, D_k, D_v),
            e_in=e_c_f,
        )

    tail_chunk_obj: _GDNWYChunk | None = None
    if rem > 0:
        assert state is not None
        tril_r = gdn_tril_mask(rem, k_w.device, w_dt)
        kc_r_k = k_w[:, :, t_full:].reshape(B * H_k, rem, D_k)
        kc_r_k_t = kc_r_k.transpose(-2, -1)
        vc_r = v_w[:, :, t_full:].reshape(BH, rem, D_v)
        gc_r = g_w[:, :, t_full:].reshape(BH, rem)
        bc_r = b_w[:, :, t_full:].reshape(BH, rem)

        G_r = gc_r.cumsum(dim=-1)
        dc_r = ((G_r.unsqueeze(-1) - G_r.unsqueeze(-2)) * tril_r).exp() * tril_r
        kk_r_k = torch.bmm(kc_r_k, kc_r_k_t)
        kk_r = (
            kk_r_k
            if rep == 1
            else kk_r_k.view(B, H_k, 1, rem, rem).expand(B, H_k, rep, rem, rem).reshape(BH, rem, rem)
        )
        kc_r_v = (
            kc_r_k
            if rep == 1
            else kc_r_k.view(B, H_k, 1, rem, D_k).expand(B, H_k, rep, rem, D_k).reshape(BH, rem, D_k)
        )

        M_r = (bc_r.unsqueeze(-1) * dc_r) * kk_r
        e_in_r = G_r.exp().unsqueeze(-1)
        rhs_r = bc_r.unsqueeze(-1) * (vc_r - torch.bmm(e_in_r * kc_r_v, state))
        U_r = solve_triangular_lower_unit(M_r, rhs_r)

        if last_only:
            end_decay_r = (G_r[:, -1:] - G_r).exp().unsqueeze(-1)
            sw_r = torch.bmm(kc_r_v.transpose(-2, -1), end_decay_r * U_r)
            state = e_in_r[:, -1:, :] * state + sw_r
        else:
            tail_chunk_obj = _GDNWYChunk(
                k_c_t=kc_r_k_t,
                decay_causal=dc_r,
                U_c=U_r,
                G_c=G_r,
                state_in=state,
                e_in=e_in_r,
            )

    return GDNWYCache(
        B=B,
        H_k=H_k,
        H_v=H_v,
        T=T_orig,
        D_k=D_k,
        D_v=D_v,
        dtype=w_dt,
        last_only=last_only,
        final_state=state if last_only else None,
        full_chunks=full_chunk_obj,
        n_full=nc,
        chunk_size=chunk_size,
        tail_chunk=tail_chunk_obj,
    )


def _eval_gdn_wy_chunk_query(
    qc_k: torch.Tensor,
    chunk: _GDNWYChunk,
    *,
    B: int,
    H_k: int,
    rep: int,
    nc: int,
    need_grad: bool = False,
) -> torch.Tensor:
    C = qc_k.shape[1]
    D_k = qc_k.shape[2]
    k_c_t = clone_if_inference(chunk.k_c_t) if need_grad else chunk.k_c_t
    dc = clone_if_inference(chunk.decay_causal) if need_grad else chunk.decay_causal
    u_c = clone_if_inference(chunk.U_c) if need_grad else chunk.U_c

    qk_k = torch.bmm(qc_k, k_c_t)
    if rep == 1:
        a = dc * qk_k
        qc_v = qc_k
    else:
        a = dc * qk_k.view(B, H_k, 1, nc, C, C).expand(B, H_k, rep, nc, C, C).reshape(
            B * H_k * rep * nc, C, C
        )
        qc_v = qc_k.view(B, H_k, 1, nc, C, D_k).expand(B, H_k, rep, nc, C, D_k).reshape(
            B * H_k * rep * nc, C, D_k
        )
    oc = torch.bmm(a, u_c)
    if chunk.state_in is not None and chunk.e_in is not None:
        e_in = clone_if_inference(chunk.e_in) if need_grad else chunk.e_in
        st_in = clone_if_inference(chunk.state_in) if need_grad else chunk.state_in
        oc = oc + torch.bmm(e_in * qc_v, st_in)
    return oc


def gdn_wy_query(
    q_h: torch.Tensor,
    cache: GDNWYCache,
    *,
    last_only: bool = False,
) -> torch.Tensor:
    """Evaluate exact bGDN output ``[B, Tq, H_v, D_v]`` for ``q_h`` using ``gdn_wy_precompute``."""
    B, H_k, T_q, D_k = q_h.shape
    if B != cache.B or H_k != cache.H_k or D_k != cache.D_k:
        raise ValueError(
            f"q_h shape {(B, H_k, T_q, D_k)} incompatible with cache "
            f"(B={cache.B}, H_k={cache.H_k}, D_k={cache.D_k})"
        )
    if not last_only:
        if cache.last_only:
            raise ValueError(
                "gdn_wy_query(last_only=False) cannot evaluate a cache built with last_only=True"
            )
        if T_q != cache.T:
            raise ValueError(f"q_h length ({T_q}) must match cached sequence length ({cache.T})")
    elif cache.T > 0 and T_q < 1:
        raise ValueError("last_only=True requires q_h with at least 1 token")
    if cache.T == 0 or B == 0:
        out_t = 0 if cache.T == 0 else (1 if last_only else T_q)
        return q_h.new_empty((B, out_t, cache.H_v, cache.D_v))

    with disable_autocast(q_h.device):
        return _gdn_wy_query_impl(q_h, cache, last_only=last_only)


def _gdn_wy_query_impl(
    q_h: torch.Tensor,
    cache: GDNWYCache,
    *,
    last_only: bool,
) -> torch.Tensor:
    B, H_k, T_q, D_k = q_h.shape
    rep = cache.H_v // H_k
    BH = B * cache.H_v
    q_w = q_h.to(cache.dtype)
    need_grad = (
        torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and q_h.requires_grad
    )

    if last_only:
        qc_last = q_w[:, :, -1:]
        qc_last3 = (
            qc_last.reshape(BH, 1, D_k)
            if rep == 1
            else qc_last.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
        )
        if cache.last_only:
            assert cache.final_state is not None
            fin = clone_if_inference(cache.final_state) if need_grad else cache.final_state
            oc = torch.bmm(qc_last3, fin)
            return oc.view(B, cache.H_v, 1, cache.D_v).transpose(1, 2).to(q_h.dtype)

        last_chunk = cache.tail_chunk if cache.tail_chunk is not None else cache.full_chunks
        assert last_chunk is not None
        if cache.tail_chunk is None:
            nc = cache.n_full
            C = cache.chunk_size
            kc_t = last_chunk.k_c_t.view(B * H_k, nc, D_k, C)[:, -1]
            dc_last = last_chunk.decay_causal.view(BH, nc, C, C)[:, -1, -1:, :]
            U3 = last_chunk.U_c.view(BH, nc, C, cache.D_v)[:, -1]
            G3 = last_chunk.G_c.view(BH, nc, C)[:, -1]
            st_in = (
                None
                if last_chunk.state_in is None
                else last_chunk.state_in.view(BH, nc, D_k, cache.D_v)[:, -1]
            )
        else:
            C = last_chunk.k_c_t.shape[-1]
            kc_t = last_chunk.k_c_t
            dc_last = last_chunk.decay_causal[:, -1:, :]
            U3 = last_chunk.U_c
            G3 = last_chunk.G_c
            st_in = last_chunk.state_in
        if need_grad:
            kc_t = clone_if_inference(kc_t)
            dc_last = clone_if_inference(dc_last)
            U3 = clone_if_inference(U3)
            G3 = clone_if_inference(G3)
            if st_in is not None:
                st_in = clone_if_inference(st_in)
        qk_last = torch.bmm(qc_last.reshape(B * H_k, 1, D_k), kc_t)
        if rep > 1:
            qk_last = qk_last.view(B, H_k, 1, 1, C).expand(B, H_k, rep, 1, C).reshape(BH, 1, C)
        oc = torch.bmm(dc_last * qk_last, U3)
        if st_in is not None:
            e_last = G3[:, -1:].exp().unsqueeze(-1)
            oc = oc + torch.bmm(e_last * qc_last3, st_in)
        return oc.view(B, cache.H_v, 1, cache.D_v).transpose(1, 2).to(q_h.dtype)

    parts: list[torch.Tensor] = []
    t_full = cache.n_full * cache.chunk_size
    if cache.full_chunks is not None:
        if t_full > T_q:
            q_pad = F.pad(q_w, (0, 0, 0, t_full - T_q))
            qc_full_k = q_pad.reshape(B * H_k * cache.n_full, cache.chunk_size, D_k)
            oc_full = _eval_gdn_wy_chunk_query(
                qc_full_k,
                cache.full_chunks,
                B=B,
                H_k=H_k,
                rep=rep,
                nc=cache.n_full,
                need_grad=need_grad,
            )
            parts.append(oc_full.view(B, cache.H_v, t_full, cache.D_v)[:, :, :T_q])
        else:
            qc_full_k = q_w[:, :, :t_full].reshape(B * H_k * cache.n_full, cache.chunk_size, D_k)
            oc_full = _eval_gdn_wy_chunk_query(
                qc_full_k,
                cache.full_chunks,
                B=B,
                H_k=H_k,
                rep=rep,
                nc=cache.n_full,
                need_grad=need_grad,
            )
            parts.append(oc_full.view(B, cache.H_v, t_full, cache.D_v))
    if cache.tail_chunk is not None:
        rem = T_q - t_full
        qc_tail_k = q_w[:, :, t_full:].reshape(B * H_k, rem, D_k)
        oc_tail = _eval_gdn_wy_chunk_query(
            qc_tail_k,
            cache.tail_chunk,
            B=B,
            H_k=H_k,
            rep=rep,
            nc=1,
            need_grad=need_grad,
        )
        parts.append(oc_tail.view(B, cache.H_v, rem, cache.D_v))
    out_h = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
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
    """Exact chunk-parallel WY delta-rule recurrence (differentiable, GPU & CPU fast path).

    Supports native GVA (``q_h, k_h: [B, H_k, T, D_k]``, ``v_h: [B, H_v, T, D_v]``, ``H_v % H_k == 0``)
    without repeating ``q_h`` or ``k_h`` for Gram products (``kk`` and ``qk`` run once at ``H_k``).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    H_k, H_v, rep = _resolve_gva_heads(q_h, k_h, v_h)
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    if decay_h.shape != (B, H_v, T):
        raise ValueError(f"decay_h must have shape {(B, H_v, T)}, got {tuple(decay_h.shape)}")
    w_dt = work_dtype(k_h.dtype)
    if T == 0 or B == 0:
        return _empty_gdn_recurrence_result(
            q_h,
            H_v,
            D_k,
            D_v,
            w_dt=w_dt,
            initial_state=initial_state,
            output_final_state=output_final_state,
            return_bhtd=return_bhtd,
            T=0 if T == 0 else (1 if last_only else T),
        )

    with disable_autocast(q_h.device):
        return _gdn_recurrence_wy_impl(
            q_h,
            k_h,
            v_h,
            decay_h,
            beta_h,
            H_k=H_k,
            H_v=H_v,
            rep=rep,
            w_dt=w_dt,
            scale=scale,
            initial_state=initial_state,
            last_only=last_only,
            output_final_state=output_final_state,
            return_bhtd=return_bhtd,
            chunk_size=chunk_size,
        )


def _gdn_recurrence_wy_impl(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    H_k: int,
    H_v: int,
    rep: int,
    w_dt: torch.dtype,
    scale: float,
    initial_state: torch.Tensor | None,
    last_only: bool,
    output_final_state: bool,
    return_bhtd: bool,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    BH = B * H_v

    # On MPS with autograd enabled and full-length q_h, avoid extra M=1 last_only bmm shapes
    # (which evict MPS's 15-entry bmm MPSGraph cache) by slicing the last token at the end.
    slice_last = (
        last_only
        and q_h.device.type == "mps"
        and torch.is_grad_enabled()
        and q_h.shape[2] == T
        and T > 1
    )
    eff_last_only = last_only and not slice_last

    q_w = q_h.to(w_dt)
    if scale != 1.0:
        q_w = q_w * scale
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    g_w = decay_h.to(w_dt).clamp_min(-105.0 if w_dt == torch.float32 else -750.0)
    b_w = beta_h.to(w_dt)

    # Single-chunk fast path (T <= chunk_size): zero chunking loop overhead.
    if T <= chunk_size:
        tril = gdn_tril_mask(T, k_w.device, w_dt)
        kc_k = k_w.reshape(B * H_k, T, D_k)
        kc_k_t = kc_k.transpose(-2, -1)
        vc3 = v_w.reshape(BH, T, D_v)
        gc3 = g_w.reshape(BH, T)
        bc3 = b_w.reshape(BH, T)

        G3 = gc3.cumsum(dim=-1)
        dc3 = ((G3.unsqueeze(-1) - G3.unsqueeze(-2)) * tril).exp() * tril
        kk_k = torch.bmm(kc_k, kc_k_t)
        kk3 = (
            kk_k
            if rep == 1
            else kk_k.view(B, H_k, 1, T, T).expand(B, H_k, rep, T, T).reshape(BH, T, T)
        )
        kc3 = (
            kc_k
            if rep == 1
            else kc_k.view(B, H_k, 1, T, D_k).expand(B, H_k, rep, T, D_k).reshape(BH, T, D_k)
        )
        M3 = (bc3.unsqueeze(-1) * dc3) * kk3
        state_in: torch.Tensor | None = None
        e_c3: torch.Tensor | None = None
        if initial_state is None:
            rhs3 = bc3.unsqueeze(-1) * vc3
        else:
            st_in = clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt))
            state_in = st_in.reshape(BH, D_k, D_v)
            e_c3 = G3.exp().unsqueeze(-1)
            rhs3 = bc3.unsqueeze(-1) * (vc3 - torch.bmm(e_c3 * kc3, state_in))

        U3 = solve_triangular_lower_unit(M3, rhs3)

        if eff_last_only:
            qc_last_k = q_w[:, :, -1:].reshape(B * H_k, 1, D_k)
            qk_last = torch.bmm(qc_last_k, kc_k_t)
            if rep > 1:
                qk_last = qk_last.view(B, H_k, 1, 1, T).expand(B, H_k, rep, 1, T).reshape(BH, 1, T)
            oc3 = torch.bmm(dc3[:, -1:, :] * qk_last, U3)
            if state_in is not None:
                assert e_c3 is not None
                qc_last3 = (
                    qc_last_k
                    if rep == 1
                    else qc_last_k.view(B, H_k, 1, 1, D_k)
                    .expand(B, H_k, rep, 1, D_k)
                    .reshape(BH, 1, D_k)
                )
                oc3 = oc3 + torch.bmm(e_c3[:, -1:, :] * qc_last3, state_in)
            out_h = oc3.view(B, H_v, 1, D_v)
        else:
            qc_k = q_w.reshape(B * H_k, T, D_k)
            qk_k = torch.bmm(qc_k, kc_k_t)
            qk3 = (
                qk_k
                if rep == 1
                else qk_k.view(B, H_k, 1, T, T).expand(B, H_k, rep, T, T).reshape(BH, T, T)
            )
            oc3 = torch.bmm(dc3 * qk3, U3)
            if state_in is not None:
                assert e_c3 is not None
                qc3 = (
                    qc_k
                    if rep == 1
                    else qc_k.view(B, H_k, 1, T, D_k)
                    .expand(B, H_k, rep, T, D_k)
                    .reshape(BH, T, D_k)
                )
                oc3 = oc3 + torch.bmm(e_c3 * qc3, state_in)
            out_h = oc3.view(B, H_v, T, D_v)
            if slice_last:
                out_h = out_h[:, :, -1:]

        final_state: torch.Tensor | None = None
        if output_final_state:
            end_decay3 = (G3[:, -1:] - G3).exp().unsqueeze(-1)
            sw3 = torch.bmm(kc3.transpose(-2, -1), end_decay3 * U3)
            if state_in is None:
                final_state = sw3.view(B, H_v, D_k, D_v)
            else:
                assert e_c3 is not None
                final_state = (e_c3[:, -1:, :] * state_in + sw3).view(B, H_v, D_k, D_v)

        if not return_bhtd:
            out_h = out_h.transpose(1, 2)
        return out_h.to(q_h.dtype), final_state

    # Multi-chunk UT/WY path: batch all full chunks' Gram + triangular solves + output matmuls,
    # keeping only the tiny inter-chunk state loop with .unbind(1) (O(nc) backward).
    # On MPS, zero-pad remainder chunks (T % chunk_size != 0) to a multiple of chunk_size so
    # the tail never introduces distinct rem-sized bmm shapes that evict MPS's 15-entry bmm cache
    # (which causes 2-12x slowdowns). Padded tokens have decay=0 (exp=1), beta=0, k=0, v=0, so
    # both out[:, :, :T_orig] and final_state (and all gradients) are mathematically identical.
    T_orig = T
    padded_rem = False
    q_last_override: torch.Tensor | None = None
    if q_h.device.type == "mps" and T % chunk_size != 0:
        pad = chunk_size - (T % chunk_size)
        if eff_last_only:
            q_last_override = q_w[:, :, -1:]
        else:
            q_w = F.pad(q_w, (0, 0, 0, pad))
        k_w = F.pad(k_w, (0, 0, 0, pad))
        v_w = F.pad(v_w, (0, 0, 0, pad))
        g_w = F.pad(g_w, (0, pad))
        b_w = F.pad(b_w, (0, pad))
        T = T + pad
        padded_rem = True

    state: torch.Tensor | None = (
        clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt)).reshape(BH, D_k, D_v)
        if initial_state is not None
        else None
    )

    nc = T // chunk_size
    rem = T - nc * chunk_size
    t_full = nc * chunk_size
    tril_f = gdn_tril_mask(chunk_size, k_w.device, w_dt)

    kc_f_k = k_w[:, :, :t_full].reshape(B * H_k * nc, chunk_size, D_k)
    kc_f_k_t = kc_f_k.transpose(-2, -1)
    vc_f = v_w[:, :, :t_full].reshape(BH * nc, chunk_size, D_v)
    gc_f = g_w[:, :, :t_full].reshape(BH * nc, chunk_size)
    bc_f = b_w[:, :, :t_full].reshape(BH * nc, chunk_size)

    G_f = gc_f.cumsum(dim=-1)
    dc_f = ((G_f.unsqueeze(-1) - G_f.unsqueeze(-2)) * tril_f).exp() * tril_f
    kk_f_k = torch.bmm(kc_f_k, kc_f_k_t)
    kk_f = (
        kk_f_k
        if rep == 1
        else kk_f_k.view(B, H_k, 1, nc, chunk_size, chunk_size)
        .expand(B, H_k, rep, nc, chunk_size, chunk_size)
        .reshape(BH * nc, chunk_size, chunk_size)
    )
    kc_f_v = (
        kc_f_k
        if rep == 1
        else kc_f_k.view(B, H_k, 1, nc, chunk_size, D_k)
        .expand(B, H_k, rep, nc, chunk_size, D_k)
        .reshape(BH * nc, chunk_size, D_k)
    )

    M_f = (bc_f.unsqueeze(-1) * dc_f) * kk_f
    e_c_f = G_f.exp().unsqueeze(-1)
    rhs_cat = torch.cat((bc_f.unsqueeze(-1) * (e_c_f * kc_f_v), bc_f.unsqueeze(-1) * vc_f), dim=-1)
    WU = solve_triangular_lower_unit(M_f, rhs_cat)
    W_k_f, U_v_f = WU.split((D_k, D_v), dim=-1)

    W_k_steps = W_k_f.view(BH, nc, chunk_size, D_k).unbind(1)
    U_v_steps = U_v_f.view(BH, nc, chunk_size, D_v).unbind(1)
    end_decay_f = (G_f[:, -1:] - G_f).exp().unsqueeze(-1)
    k_end_t_steps = (
        (end_decay_f * kc_f_v).transpose(-2, -1).view(BH, nc, D_k, chunk_size).unbind(1)
    )
    e_end_steps = e_c_f[:, -1:, :].view(BH, nc, 1, 1).unbind(1)

    chunks_out: list[torch.Tensor] = []
    if not eff_last_only:
        qc_f_k = q_w[:, :, :t_full].reshape(B * H_k * nc, chunk_size, D_k)
        qk_f_k = torch.bmm(qc_f_k, kc_f_k_t)
        qk_f = (
            qk_f_k
            if rep == 1
            else qk_f_k.view(B, H_k, 1, nc, chunk_size, chunk_size)
            .expand(B, H_k, rep, nc, chunk_size, chunk_size)
            .reshape(BH * nc, chunk_size, chunk_size)
        )
        a_f = dc_f * qk_f
        qc_f_v = (
            qc_f_k
            if rep == 1
            else qc_f_k.view(B, H_k, 1, nc, chunk_size, D_k)
            .expand(B, H_k, rep, nc, chunk_size, D_k)
            .reshape(BH * nc, chunk_size, D_k)
        )

        # On MPS with <= 16 chunks, compute per-chunk o_state inside the state loop so it reuses
        # W_k @ state's [BH, C, D_k] @ [BH, D_k, D_v] bmm graph cache entry.
        loop_o_state = k_w.device.type == "mps" and nc <= 16
        u_steps: list[torch.Tensor] = []
        st_steps: list[torch.Tensor] = []
        o_state_steps: list[torch.Tensor] = []
        q_e_steps = (
            (e_c_f * qc_f_v).view(BH, nc, chunk_size, D_k).unbind(1) if loop_o_state else ()
        )
        had_init = state is not None
        for i in range(nc):
            st_in = state
            u_i = U_v_steps[i] if st_in is None else (U_v_steps[i] - torch.bmm(W_k_steps[i], st_in))
            u_steps.append(u_i)
            if st_in is not None:
                if loop_o_state:
                    o_state_steps.append(torch.bmm(q_e_steps[i], st_in))
                else:
                    st_steps.append(st_in)
            if i < nc - 1 or rem > 0 or output_final_state:
                sw = torch.bmm(k_end_t_steps[i], u_i)
                state = sw if st_in is None else (e_end_steps[i] * st_in + sw)

        u_all = torch.stack(u_steps, dim=1).reshape(BH * nc, chunk_size, D_v)
        o_full = torch.bmm(a_f, u_all).view(BH, nc, chunk_size, D_v)
        if loop_o_state:
            if o_state_steps:
                o_st = torch.stack(o_state_steps, dim=1)
                if had_init:
                    o_full = o_full + o_st
                else:
                    o_full = torch.cat((o_full[:, :1], o_full[:, 1:] + o_st), dim=1)
        elif st_steps:
            q_e_all = (e_c_f * qc_f_v).view(BH, nc, chunk_size, D_k)
            if had_init:
                st_all = torch.stack(st_steps, dim=1).reshape(BH * nc, D_k, D_v)
                o_full = o_full + torch.bmm(
                    q_e_all.reshape(BH * nc, chunk_size, D_k), st_all
                ).view(BH, nc, chunk_size, D_v)
            else:
                st_all = torch.stack(st_steps, dim=1).reshape(BH * (nc - 1), D_k, D_v)
                q_e_tail = q_e_all[:, 1:].reshape(BH * (nc - 1), chunk_size, D_k)
                o_state = torch.bmm(q_e_tail, st_all).view(BH, nc - 1, chunk_size, D_v)
                o_full = torch.cat((o_full[:, :1], o_full[:, 1:] + o_state), dim=1)
        chunks_out.append(o_full.reshape(B, H_v, t_full, D_v))
    else:
        for i in range(nc):
            st_in = state
            u_i = U_v_steps[i] if st_in is None else (U_v_steps[i] - torch.bmm(W_k_steps[i], st_in))
            if rem == 0 and i == nc - 1:
                qc_last = q_last_override if q_last_override is not None else q_w[:, :, -1:]
                qc_last3 = (
                    qc_last.reshape(BH, 1, D_k)
                    if rep == 1
                    else qc_last.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
                )
                a_last3 = torch.bmm(qc_last3, k_end_t_steps[i])
                o_last = torch.bmm(a_last3, u_i)
                if st_in is not None:
                    o_last = o_last + torch.bmm(e_end_steps[i] * qc_last3, st_in)
                chunks_out.append(o_last.view(B, H_v, 1, D_v))
            if i < nc - 1 or rem > 0 or output_final_state:
                sw = torch.bmm(k_end_t_steps[i], u_i)
                state = sw if st_in is None else (e_end_steps[i] * st_in + sw)

    if rem > 0:
        assert state is not None
        tril_r = gdn_tril_mask(rem, k_w.device, w_dt)
        kc_r_k = k_w[:, :, t_full:].reshape(B * H_k, rem, D_k)
        kc_r_k_t = kc_r_k.transpose(-2, -1)
        vc_r = v_w[:, :, t_full:].reshape(BH, rem, D_v)
        gc_r = g_w[:, :, t_full:].reshape(BH, rem)
        bc_r = b_w[:, :, t_full:].reshape(BH, rem)

        G_r = gc_r.cumsum(dim=-1)
        dc_r = ((G_r.unsqueeze(-1) - G_r.unsqueeze(-2)) * tril_r).exp() * tril_r
        kk_r_k = torch.bmm(kc_r_k, kc_r_k_t)
        kk_r = (
            kk_r_k
            if rep == 1
            else kk_r_k.view(B, H_k, 1, rem, rem).expand(B, H_k, rep, rem, rem).reshape(BH, rem, rem)
        )
        kc_r_v = (
            kc_r_k
            if rep == 1
            else kc_r_k.view(B, H_k, 1, rem, D_k).expand(B, H_k, rep, rem, D_k).reshape(BH, rem, D_k)
        )

        M_r = (bc_r.unsqueeze(-1) * dc_r) * kk_r
        e_c_r = G_r.exp().unsqueeze(-1)
        rhs_r = bc_r.unsqueeze(-1) * (vc_r - torch.bmm(e_c_r * kc_r_v, state))
        U_r = solve_triangular_lower_unit(M_r, rhs_r)

        if eff_last_only:
            qc_last_k = q_w[:, :, -1:].reshape(B * H_k, 1, D_k)
            qk_last_r = torch.bmm(qc_last_k, kc_r_k_t)
            if rep > 1:
                qk_last_r = (
                    qk_last_r.view(B, H_k, 1, 1, rem).expand(B, H_k, rep, 1, rem).reshape(BH, 1, rem)
                )
            qc_last3 = (
                qc_last_k
                if rep == 1
                else qc_last_k.view(B, H_k, 1, 1, D_k)
                .expand(B, H_k, rep, 1, D_k)
                .reshape(BH, 1, D_k)
            )
            o_r = torch.bmm(dc_r[:, -1:, :] * qk_last_r, U_r) + torch.bmm(
                e_c_r[:, -1:, :] * qc_last3, state
            )
            chunks_out.append(o_r.view(B, H_v, 1, D_v))
        else:
            qc_r_k = q_w[:, :, t_full:].reshape(B * H_k, rem, D_k)
            qk_r_k = torch.bmm(qc_r_k, kc_r_k_t)
            qk_r = (
                qk_r_k
                if rep == 1
                else qk_r_k.view(B, H_k, 1, rem, rem)
                .expand(B, H_k, rep, rem, rem)
                .reshape(BH, rem, rem)
            )
            qc_r_v = (
                qc_r_k
                if rep == 1
                else qc_r_k.view(B, H_k, 1, rem, D_k)
                .expand(B, H_k, rep, rem, D_k)
                .reshape(BH, rem, D_k)
            )
            o_r = torch.bmm(dc_r * qk_r, U_r) + torch.bmm(e_c_r * qc_r_v, state)
            chunks_out.append(o_r.view(B, H_v, rem, D_v))

        if output_final_state:
            end_decay_r = (G_r[:, -1:] - G_r).exp().unsqueeze(-1)
            sw_r = torch.bmm(kc_r_v.transpose(-2, -1), end_decay_r * U_r)
            state = e_c_r[:, -1:, :] * state + sw_r

    out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
    if slice_last:
        out_h = out_h[:, :, T_orig - 1 : T_orig] if padded_rem else out_h[:, :, -1:]
    elif padded_rem and not eff_last_only:
        out_h = out_h[:, :, :T_orig]
    if not return_bhtd:
        out_h = out_h.transpose(1, 2)
    final_state_out = (
        state.reshape(B, H_v, D_k, D_v) if (output_final_state and state is not None) else None
    )
    return out_h.to(q_h.dtype), final_state_out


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
    _, H_v, _ = _resolve_gva_heads(q_h, k_h, v_h)
    B, T, D = q_h.shape[0], k_h.shape[2], k_h.shape[3]
    D_v = v_h.shape[-1]
    if T == 0 or B == 0:
        return _empty_gdn_recurrence_result(
            q_h,
            H_v,
            D,
            D_v,
            w_dt=work_dtype(k_h.dtype),
            initial_state=initial_state,
            output_final_state=output_final_state,
            return_bhtd=return_bhtd,
            T=0 if T == 0 else (1 if last_only else T),
        )
    can_use_fla = (
        allow_fla
        and not last_only
        and k_h.dtype != torch.float64
        and not is_functorch_or_forward_ad(
            q_h,
            k_h,
            v_h,
            alpha_h,
            beta_h,
            decay_h,
            b_logits,
            raw_decay,
            A_log,
            dt_bias,
            initial_state,
        )
        and D_v <= _GDN_FLA_MAX_HEAD_DIM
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
