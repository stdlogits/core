"""Shared Bilinear Kimi Delta Attention (bKDA) kernels, decay gate, and exact WY recurrence.

Pure-PyTorch implementation of per-channel KDA decay (standard softplus or optional
lower-bounded sigmoid), exact sequential recurrence, exact chunk-parallel WY recurrence
(adaptive midpoint-factored ``bmm`` tree with 4D-free ``leaf=2`` hierarchical fallback),
query-independent WY precompute/query helpers, and signature-probed optional CUDA ``fla``
dispatch (``chunk_kda``, ``fused_recurrent_kda``, ``fused_kda_gate``).
"""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from ._device import (
    clone_if_inference as _clone_if_inference,
    disable_autocast as _disable_autocast,
    is_functorch_or_forward_ad,
    solve_triangular_lower_unit,
    work_dtype,
)
from .gdn_ops import _fn_params, _has_params, _resolve_gva_heads, gdn_tril_mask

KDA_WY_CHUNK_SIZE = 64
_KDA_SAFE_SPAN = 75.0  # exp(+-37.5) ~ 1.9e16; exp(75) ~ 3.7e32 << FP32 max (3.4e38).
_KDA_FLA_MAX_HEAD_DIM = 256
_KDA_SAFE_GATE_MIN_LOWER_BOUND = -5.0
_KDA_RECOMPUTE_GRAM_MIN_NUMEL = 32768

# --- Optional CUDA FLA KDA kernel discovery (lazy so `import sprout` stays pure-PyTorch) --------

_FLA_KDA_LOADED: bool = False
_fla_chunk_kda: Any = None
_fla_rec_kda: Any = None
_fla_fused_kda_gate: Any = None


def _validate_lower_bound(
    lower_bound: float | None,
    *,
    safe_gate: bool = False,
    name: str = "lower_bound",
) -> None:
    if lower_bound is None:
        return
    if not (float("-inf") < lower_bound < 0.0):
        raise ValueError(f"{name} must be a finite number < 0 when provided, got {lower_bound}")
    if safe_gate and lower_bound < _KDA_SAFE_GATE_MIN_LOWER_BOUND:
        raise ValueError(
            f"safe_gate=True requires {name} in [{_KDA_SAFE_GATE_MIN_LOWER_BOUND}, 0), "
            f"got {lower_bound}"
        )


@functools.cache
def _kda_fn_has_gate_in_kernel(fn: Any) -> bool:
    """Whether a FLA KDA kernel accepts ``use_gate_in_kernel`` / ``A_log`` / ``dt_bias``."""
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
        fn_cls = globs.get("ChunkKDAFunction")
        fwd = getattr(fn_cls, "forward", None) if fn_cls is not None else None
        if fwd is not None and _has_params(fwd, gate_params):
            return True
        fwd_fn = globs.get("chunk_kda_fwd")
        if fwd_fn is not None and _has_params(fwd_fn, gate_params):
            return True
    return False


def _ensure_fla_kda_loaded() -> None:
    """Lazily import optional CUDA FLA KDA kernels on first CUDA dispatch or availability check."""
    global _FLA_KDA_LOADED, _fla_chunk_kda, _fla_rec_kda, _fla_fused_kda_gate
    if _FLA_KDA_LOADED:
        return
    _FLA_KDA_LOADED = True
    if _fla_chunk_kda is None:
        try:
            from fla.ops.kda import chunk_kda as _chunk  # type: ignore[import-not-found]

            _fla_chunk_kda = _chunk
        except (ImportError, OSError):
            pass
    if _fla_rec_kda is None:
        try:
            from fla.ops.kda import (  # type: ignore[import-not-found]
                fused_recurrent_kda as _rec,
            )

            _fla_rec_kda = _rec
        except (ImportError, OSError):
            pass
    if _fla_fused_kda_gate is None:
        try:
            from fla.ops.kda import fused_kda_gate as _gate  # type: ignore[import-not-found]

            _fla_fused_kda_gate = _gate
        except (ImportError, OSError):
            pass


def fla_kda_available() -> bool:
    """Whether optional CUDA FLA Kimi Delta Attention kernels are available."""
    _ensure_fla_kda_loaded()
    return _fla_chunk_kda is not None


def should_use_fla_kda(
    device: torch.device,
    seq_len: int,
    head_dim: int,
    *,
    v_head_dim: int | None = None,
) -> bool:
    """Dispatch to FLA KDA on CUDA at supported shapes where it beats pure PyTorch."""
    return (
        device.type == "cuda"
        and seq_len >= 1
        and head_dim <= _KDA_FLA_MAX_HEAD_DIM
        and (v_head_dim is None or v_head_dim <= _KDA_FLA_MAX_HEAD_DIM)
        and (seq_len >= 16 or head_dim >= 32)
        and fla_kda_available()
    )


# --- Decay gate ---------------------------------------------------------------------------------


@torch.compiler.disable()
def _fla_kda_gate_call(
    raw_f: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None = None,
) -> torch.Tensor:
    assert _fla_fused_kda_gate is not None
    kwargs: dict[str, Any] = {
        "g": raw_f.contiguous(),
        "A_log": A_log,
        "dt_bias": dt_bias,
    }
    params = _fn_params(_fla_fused_kda_gate)
    if "output_dtype" in params:
        kwargs["output_dtype"] = torch.float32
    if lower_bound is not None:
        kwargs["lower_bound"] = lower_bound
    return cast(torch.Tensor, _fla_fused_kda_gate(**kwargs))


def kda_decay(
    raw_f: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """Compute per-channel KDA log-decay ``[B, T, H_v, D_k]`` (``<= 0``).

    - Default (``lower_bound=None``):
      ``g = -exp(A_log)[None, None, :, None] * softplus(raw_f + dt_bias)``
    - Lower-bounded (``lower_bound < 0``, e.g. ``-5.0``):
      ``g = lower_bound * sigmoid(exp(A_log)[None, None, :, None] * (raw_f + dt_bias))``

    Accepts ``dt_bias`` of shape ``[H_v * D_k]`` or ``[H_v, D_k]`` and ``A_log`` of shape ``[H_v]``.
    """
    if raw_f.ndim != 4:
        raise ValueError(f"raw_f must have shape [B, T, H_v, D_k], got {tuple(raw_f.shape)}")
    H_v, D_k = raw_f.shape[-2], raw_f.shape[-1]
    _validate_lower_bound(lower_bound, name="lower_bound")
    if A_log.numel() != H_v:
        raise ValueError(f"A_log must have {H_v} elements, got {A_log.numel()}")
    if dt_bias.numel() != H_v * D_k:
        raise ValueError(f"dt_bias must have {H_v * D_k} elements, got {dt_bias.numel()}")

    if (
        raw_f.device.type == "cuda"
        and raw_f.numel() > 0
        and raw_f.dtype != torch.float64
        and not torch.compiler.is_compiling()
        and not is_functorch_or_forward_ad(raw_f, A_log, dt_bias)
    ):
        _ensure_fla_kda_loaded()
        if _fla_fused_kda_gate is not None and (
            lower_bound is None or "lower_bound" in _fn_params(_fla_fused_kda_gate)
        ):
            return _fla_kda_gate_call(
                raw_f,
                A_log.reshape(H_v).float().contiguous(),
                dt_bias.reshape(-1).float().contiguous(),
                lower_bound=lower_bound,
            )

    w_dt = work_dtype(raw_f.dtype)
    with _disable_autocast(raw_f.device):
        f_w = raw_f.to(w_dt)
        al_w = A_log.to(w_dt).reshape(1, 1, H_v, 1)
        dt_w = dt_bias.to(w_dt).reshape(1, 1, H_v, D_k)
        shifted = f_w + dt_w
        a_exp = torch.exp(al_w)
        if lower_bound is not None:
            if not torch.is_grad_enabled() and not is_functorch_or_forward_ad(
                raw_f, A_log, dt_bias
            ):
                shifted.mul_(a_exp).sigmoid_().mul_(float(lower_bound))
                return shifted
            return float(lower_bound) * torch.sigmoid(a_exp * shifted)
        return -a_exp * F.softplus(shifted)


# --- Optional CUDA FLA dispatch -----------------------------------------------------------------


@torch.compiler.disable()
def fla_kda_recurrence(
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
    lower_bound: float | None = None,
    safe_gate: bool = False,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run FLA's KDA recurrence on CUDA with signature-probed fast-path kwargs and clean fallback.

    Accepts ``[B, T, H_k, D_k]`` for ``q, k``, ``[B, T, H_v, D_v]`` for ``v`` (native GVA when
    ``H_v % H_k == 0``), ``[B, T, H_v, D_k]`` for ``decay``/``raw_decay``, and ``[B, T, H_v]``
    for ``beta``/``b_logits``. Explicit ``decay`` / ``beta`` take precedence over raw logits.
    """
    if _fla_chunk_kda is None and _fla_rec_kda is None:
        _ensure_fla_kda_loaded()
    assert _fla_chunk_kda is not None or _fla_rec_kda is not None
    if q.shape[2] != k.shape[2]:
        raise ValueError(
            f"q and k must have the same number of heads, got {q.shape[2]} and {k.shape[2]}"
        )
    if v.shape[2] % q.shape[2] != 0:
        raise ValueError(
            f"For GVA, num_v_heads ({v.shape[2]}) must be divisible by num_k_heads ({q.shape[2]})"
        )
    _validate_lower_bound(lower_bound, name="lower_bound")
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
        _fla_rec_kda is not None
        and not torch.is_grad_enabled()
        and (T <= 16 or ((output_final_state or initial_state is not None) and T <= 64))
    )
    rec_params = _fn_params(_fla_rec_kda) if prefer_rec else frozenset()
    rec_ok = (
        prefer_rec
        and {"q", "k", "v", "g", "beta", "scale"}.issubset(rec_params)
        and (initial_state is None or "initial_state" in rec_params)
        and (not output_final_state or "output_final_state" in rec_params)
    )
    fn = _fla_rec_kda if rec_ok else _fla_chunk_kda
    assert fn is not None
    fn_params = rec_params if rec_ok else _fn_params(fn)

    has_neg_eig = "allow_neg_eigval" in fn_params and "use_beta_sigmoid_in_kernel" in fn_params
    has_gate_in_kernel = _kda_fn_has_gate_in_kernel(fn)
    has_lower_bound = "lower_bound" in fn_params
    can_fuse_gate = (
        decay is None
        and has_gate_in_kernel
        and raw_decay is not None
        and A_log is not None
        and dt_bias is not None
        and (lower_bound is None or has_lower_bound)
    )
    eff_safe_gate = bool(
        safe_gate
        and lower_bound is not None
        and _KDA_SAFE_GATE_MIN_LOWER_BOUND <= lower_bound < 0.0
    )

    kwargs: dict[str, Any] = {
        "q": q.to(compute_dtype).contiguous(),
        "k": k.to(compute_dtype).contiguous(),
        "v": v.to(compute_dtype).contiguous(),
        "scale": scale,
    }
    if initial_state is not None:
        if "initial_state" not in fn_params:
            raise ValueError("Selected FLA KDA kernel does not support initial_state")
        # Upstream FLA chunk_kda enforces float32 initial_state.
        st_in = initial_state.to(device=q.device, dtype=torch.float32).contiguous()
        if st_in.is_inference() and not torch.is_inference_mode_enabled():
            st_in = st_in.clone()
        kwargs["initial_state"] = st_in
    elif "initial_state" in fn_params:
        kwargs["initial_state"] = None
    if output_final_state:
        if "output_final_state" not in fn_params:
            raise ValueError("Selected FLA KDA kernel does not support output_final_state")
        kwargs["output_final_state"] = True
    elif "output_final_state" in fn_params:
        kwargs["output_final_state"] = False
    if "use_qk_l2norm_in_kernel" in fn_params:
        kwargs["use_qk_l2norm_in_kernel"] = False
    if "state_v_first" in fn_params:
        kwargs["state_v_first"] = False
    if "disable_recompute" in fn_params:
        kwargs["disable_recompute"] = False
    if "safe_gate" in fn_params:
        kwargs["safe_gate"] = eff_safe_gate
    if has_lower_bound:
        kwargs["lower_bound"] = lower_bound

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

    if can_fuse_gate:
        assert raw_decay is not None and A_log is not None and dt_bias is not None
        H_v, D_k = v.shape[2], k.shape[3]
        if A_log.numel() != H_v:
            raise ValueError(f"A_log must have {H_v} elements, got {A_log.numel()}")
        if dt_bias.numel() != H_v * D_k:
            raise ValueError(f"dt_bias must have {H_v * D_k} elements, got {dt_bias.numel()}")
        kwargs["g"] = raw_decay.to(compute_dtype).contiguous()
        kwargs["A_log"] = A_log.reshape(H_v).float().contiguous()
        kwargs["dt_bias"] = dt_bias.reshape(-1).float().contiguous()
        kwargs["use_gate_in_kernel"] = True
    else:
        if decay is None:
            assert raw_decay is not None and A_log is not None and dt_bias is not None
            decay = kda_decay(raw_decay, A_log, dt_bias, lower_bound=lower_bound)
        kwargs["g"] = decay.float().contiguous()
        if has_gate_in_kernel:
            kwargs["use_gate_in_kernel"] = False

    out, st = fn(**kwargs)
    return cast(torch.Tensor, out), cast(torch.Tensor | None, st)


# --- 4D-free adaptive midpoint & hierarchical lower-triangular bmm Gram helpers -----------------


def _kda_gram_leaf2(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """4D-free exact lower-triangular Gram for ``C in (1, 2)`` (all exponents <= 0)."""
    C = a.shape[1]
    if C == 1:
        ab = (a * b).sum(dim=-1, keepdim=True)
        qb = (q * b).sum(dim=-1, keepdim=True) if q is not None else None
        return ab, qb
    a0, a1 = a[:, 0], a[:, 1]
    b0, b1 = b[:, 0], b[:, 1]
    d00 = (a0 * b0).sum(dim=-1)
    d11 = (a1 * b1).sum(dim=-1)
    b0_e = b0 * (G[:, 1] - G[:, 0]).exp()
    d10 = (a1 * b0_e).sum(dim=-1)
    zero = torch.zeros_like(d00)
    ab = torch.stack((torch.stack((d00, zero), dim=-1), torch.stack((d10, d11), dim=-1)), dim=-2)
    if q is None:
        return ab, None
    q0, q1 = q[:, 0], q[:, 1]
    q00 = (q0 * b0).sum(dim=-1)
    q11 = (q1 * b1).sum(dim=-1)
    q10 = (q1 * b0_e).sum(dim=-1)
    qb = torch.stack((torch.stack((q00, zero), dim=-1), torch.stack((q10, q11), dim=-1)), dim=-2)
    return ab, qb


_KDA_MPS_BLK_MASK_CACHE: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}
_KDA_MPS_LEAF2_IDX_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_KDA_MPS_MERGE_IDX_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _kda_mps_blk_mask(C: int, leaf: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.compiler.is_compiling():
        idx = torch.arange(C, device=device)
        row = idx[:, None]
        col = idx[None, :]
        return ((row // leaf == col // leaf) & (row >= col)).to(dtype)
    key = (C, leaf, device, dtype)
    mask = _KDA_MPS_BLK_MASK_CACHE.get(key)
    if mask is None:
        with torch.inference_mode(False), torch.no_grad():
            idx = torch.arange(C, device=device)
            row = idx[:, None]
            col = idx[None, :]
            mask = ((row // leaf == col // leaf) & (row >= col)).to(dtype)
        _KDA_MPS_BLK_MASK_CACHE[key] = mask
    return mask


def _kda_mps_leaf2_idx(C: int, device: torch.device) -> torch.Tensor:
    if torch.compiler.is_compiling():
        k = torch.arange(C // 2, device=device, dtype=torch.long) * 2
        off = torch.tensor((0, 1), device=device, dtype=torch.long)
        rows = k[:, None, None] + off[None, :, None]
        cols = k[:, None, None] + off[None, None, :]
        return (rows * C + cols).reshape(-1)
    key = (C, device)
    idx = _KDA_MPS_LEAF2_IDX_CACHE.get(key)
    if idx is None:
        with torch.inference_mode(False), torch.no_grad():
            k = torch.arange(C // 2, device=device, dtype=torch.long) * 2
            off = torch.tensor((0, 1), device=device, dtype=torch.long)
            rows = k[:, None, None] + off[None, :, None]
            cols = k[:, None, None] + off[None, None, :]
            idx = (rows * C + cols).reshape(-1)
        _KDA_MPS_LEAF2_IDX_CACHE[key] = idx
    return idx


def _kda_mps_merge_idx(C: int, s: int, device: torch.device) -> torch.Tensor:
    if torch.compiler.is_compiling():
        nb = C // (2 * s)
        k = torch.arange(nb, device=device, dtype=torch.long)
        off = torch.arange(s, device=device, dtype=torch.long)
        rows = (2 * k + 1)[:, None, None] * s + off[None, :, None]
        cols = (2 * k)[:, None, None] * s + off[None, None, :]
        return (rows * C + cols).reshape(-1)
    key = (C, s, device)
    idx = _KDA_MPS_MERGE_IDX_CACHE.get(key)
    if idx is None:
        with torch.inference_mode(False), torch.no_grad():
            nb = C // (2 * s)
            k = torch.arange(nb, device=device, dtype=torch.long)
            off = torch.arange(s, device=device, dtype=torch.long)
            rows = (2 * k + 1)[:, None, None] * s + off[None, :, None]
            cols = (2 * k)[:, None, None] * s + off[None, None, :]
            idx = (rows * C + cols).reshape(-1)
        _KDA_MPS_MERGE_IDX_CACHE[key] = idx
    return idx


def _compute_midpoint(G: torch.Tensor, block_size: int, monotonic: bool) -> torch.Tensor:
    N, C, D = G.shape
    if block_size <= 0 or block_size >= C:
        if monotonic:
            return 0.5 * (G[:, :1, :] + G[:, -1:, :])
        return 0.5 * (G.amax(dim=1, keepdim=True) + G.amin(dim=1, keepdim=True))
    nb = C // block_size
    G_blk = G.view(N, nb, block_size, D)
    if monotonic:
        mid_blk = 0.5 * (G_blk[:, :, :1, :] + G_blk[:, :, -1:, :])
    else:
        mid_blk = 0.5 * (G_blk.amax(dim=2, keepdim=True) + G_blk.amin(dim=2, keepdim=True))
    return mid_blk


def _expand_midpoint(mid: torch.Tensor, N: int, C: int, D: int, block_size: int) -> torch.Tensor:
    if block_size <= 0 or block_size >= C:
        return mid
    nb = C // block_size
    return mid.expand(N, nb, block_size, D).reshape(N, C, D)


class _MidpointGramFn(torch.autograd.Function):
    """Memory-lean midpoint-factored lower-triangular Gram(s) (saves G + mid, zero extra [N,C,D]).

    Accepts ``b=None`` to alias ``b = a`` without passing duplicate tensor inputs (required by
    TorchDynamo ``fullgraph=True`` tracing of ``autograd.Function.apply``).
    """

    @staticmethod
    def forward(
        ctx: Any,
        a: torch.Tensor,
        b: torch.Tensor | None,
        G: torch.Tensor,
        q: torch.Tensor | None,
        block_size: int,
        monotonic: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        N, C, D = G.shape
        b_eff = a if b is None else b
        with _disable_autocast(G.device):
            mask = (
                gdn_tril_mask(C, G.device, G.dtype)
                if (block_size <= 0 or block_size >= C)
                else _kda_mps_blk_mask(C, block_size, G.device, G.dtype)
            )
            mid = _compute_midpoint(G, block_size, monotonic)
            mid_full = _expand_midpoint(mid, N, C, D, block_size)
            e_pos = (G - mid_full).exp()
            e_neg = e_pos.reciprocal()
            b_neg_t = (b_eff * e_neg).transpose(-2, -1)
            ab = torch.bmm(a * e_pos, b_neg_t) * mask
            qb = (torch.bmm(q * e_pos, b_neg_t) * mask) if q is not None else None
        ctx.same_ab = b is None
        ctx.has_q = q is not None
        ctx.block_size = block_size
        empty = a.new_empty(0)
        ctx.save_for_backward(
            _clone_if_inference(a),
            _clone_if_inference(G),
            _clone_if_inference(mid),
            empty if b is None else _clone_if_inference(b),
            empty if q is None else _clone_if_inference(q),
        )
        return ab, qb

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_ab: torch.Tensor | None,
        grad_qb: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
    ]:
        a, G, mid, b_saved, q_saved = ctx.saved_tensors
        b = a if ctx.same_ab else b_saved
        q = q_saved if ctx.has_q else None
        block_size: int = ctx.block_size
        N, C, D = G.shape
        with _disable_autocast(G.device):
            mask = (
                gdn_tril_mask(C, G.device, G.dtype)
                if (block_size <= 0 or block_size >= C)
                else _kda_mps_blk_mask(C, block_size, G.device, G.dtype)
            )
            mid_full = _expand_midpoint(mid, N, C, D, block_size)
            e_pos = (G - mid_full).exp()
            # Use (mid - G).exp() when creating a higher-order graph so 2nd-order backward
            # never squares e_neg through ReciprocalBackward0; reciprocal saves an exp in 1st-order.
            e_neg = (mid_full - G).exp() if torch.is_grad_enabled() else e_pos.reciprocal()
            a_pos = a * e_pos
            b_neg = b * e_neg

            g_a_pos: torch.Tensor | None = None
            g_b_neg: torch.Tensor | None = None
            if grad_ab is not None:
                g_ab = grad_ab * mask
                g_a_pos = torch.bmm(g_ab, b_neg)
                g_b_neg = torch.bmm(g_ab.transpose(-2, -1), a_pos)

            g_q_pos: torch.Tensor | None = None
            q_pos: torch.Tensor | None = None
            if q is not None and grad_qb is not None:
                q_pos_t = q * e_pos
                q_pos = q_pos_t
                g_qb = grad_qb * mask
                g_q_pos = torch.bmm(g_qb, b_neg)
                g_b_neg_q = torch.bmm(g_qb.transpose(-2, -1), q_pos_t)
                g_b_neg = g_b_neg_q if g_b_neg is None else (g_b_neg + g_b_neg_q)

            g_a = (
                (g_a_pos * e_pos)
                if (ctx.needs_input_grad[0] and g_a_pos is not None)
                else None
            )
            if ctx.same_ab:
                if ctx.needs_input_grad[0] and g_b_neg is not None:
                    g_b_term = g_b_neg * e_neg
                    g_a = g_b_term if g_a is None else (g_a + g_b_term)
                g_b = None
            else:
                g_b = (
                    (g_b_neg * e_neg)
                    if (ctx.needs_input_grad[1] and g_b_neg is not None)
                    else None
                )
            g_q = (
                (g_q_pos * e_pos)
                if (q is not None and ctx.needs_input_grad[3] and g_q_pos is not None)
                else None
            )

            g_G: torch.Tensor | None = None
            if ctx.needs_input_grad[2]:
                if g_a_pos is not None:
                    g_G = g_a_pos * a_pos
                if g_q_pos is not None and q_pos is not None:
                    term = g_q_pos * q_pos
                    g_G = term if g_G is None else (g_G + term)
                if g_b_neg is not None:
                    term = g_b_neg * b_neg
                    g_G = (-term) if g_G is None else (g_G - term)

        return g_a, g_b, g_G, g_q, None, None


def _kda_gram_midpoint(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor | None = None,
    *,
    monotonic: bool = True,
    block_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fast midpoint-factored ``bmm`` Gram(s) (exact & overflow-free when span <= _KDA_SAFE_SPAN)."""
    if (
        torch.is_grad_enabled()
        and (
            a.requires_grad
            or b.requires_grad
            or G.requires_grad
            or (q is not None and q.requires_grad)
        )
        and not is_functorch_or_forward_ad(a, b, G, q)
        and not (torch.compiler.is_compiling() and (q is a or q is b))
    ):
        b_arg = None if b is a else b
        return cast(
            tuple[torch.Tensor, torch.Tensor | None],
            _MidpointGramFn.apply(a, b_arg, G, q, block_size, monotonic),
        )
    N, C, D = G.shape
    with _disable_autocast(G.device):
        mask = (
            gdn_tril_mask(C, G.device, G.dtype)
            if (block_size <= 0 or block_size >= C)
            else _kda_mps_blk_mask(C, block_size, G.device, G.dtype)
        )
        mid = _compute_midpoint(G, block_size, monotonic).detach()
        mid_full = _expand_midpoint(mid, N, C, D, block_size)
        e_pos = (G - mid_full).exp()
        e_neg = (mid_full - G).exp()
        b_neg_t = (b * e_neg).transpose(-2, -1)
        ab = torch.bmm(a * e_pos, b_neg_t) * mask
        qb = (torch.bmm(q * e_pos, b_neg_t) * mask) if q is not None else None
    return ab, qb


def _kda_gram_hier_pow2_mps(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor | None,
    *,
    eff_leaf: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unified ``[N, C, D] @ [N, D, C]`` MPS hierarchical Gram avoiding 15-entry bmm cache cliffs."""
    N, C, D = a.shape
    half = C // 2
    if eff_leaf == 2:
        n_leaves = half
        ab_l2, qb_l2 = _kda_gram_leaf2(
            a.reshape(N * n_leaves, 2, D),
            b.reshape(N * n_leaves, 2, D),
            G.reshape(N * n_leaves, 2, D),
            None if q is None else q.reshape(N * n_leaves, 2, D),
        )
        leaf2_idx = _kda_mps_leaf2_idx(C, a.device).expand(N, -1)
        ab = a.new_zeros((N, C * C)).scatter(1, leaf2_idx, ab_l2.reshape(N, -1)).view(N, C, C)
        if q is not None:
            assert qb_l2 is not None
            qb: torch.Tensor | None = (
                a.new_zeros((N, C * C)).scatter(1, leaf2_idx, qb_l2.reshape(N, -1)).view(N, C, C)
            )
        else:
            qb = None
    else:
        ab, qb = _kda_gram_midpoint(a, b, G, q, monotonic=True, block_size=eff_leaf)

    zeros_half = a.new_zeros((N, half, D))
    s = eff_leaf
    while s < C:
        nb = C // (2 * s)
        g_pair = G.view(N, nb, 2, s, D)
        g_l = g_pair[:, :, 0]
        g_r = g_pair[:, :, 1]
        g_piv = g_l[:, :, -1:, :].detach()
        e_l = (g_piv - g_l).exp()
        e_r = (g_r - g_piv).exp()

        b_l = (b.view(N, nb, 2, s, D)[:, :, 0] * e_l).reshape(N, half, D)
        a_r = (a.view(N, nb, 2, s, D)[:, :, 1] * e_r).reshape(N, half, D)
        rhs = torch.cat((b_l, zeros_half), dim=1).transpose(-2, -1)
        if q is not None:
            assert qb is not None
            q_r = (q.view(N, nb, 2, s, D)[:, :, 1] * e_r).reshape(N, half, D)
            lhs = torch.cat((a_r, q_r), dim=1)
        else:
            lhs = torch.cat((a_r, zeros_half), dim=1)

        prod = torch.bmm(lhs, rhs)
        if s == half:
            ab_rl = prod[:, :s, :s]
            ab = torch.cat((ab[:, :s], torch.cat((ab_rl, ab[:, s:, s:]), dim=-1)), dim=-2)
            if q is not None:
                assert qb is not None
                qb_rl = prod[:, s:, :s]
                qb = torch.cat((qb[:, :s], torch.cat((qb_rl, qb[:, s:, s:]), dim=-1)), dim=-2)
        else:
            merge_idx = _kda_mps_merge_idx(C, s, a.device).expand(N, -1)
            ab_rl_blk = (
                prod[:, :half, :half]
                .view(N, nb, s, nb, s)
                .diagonal(dim1=1, dim2=3)
                .permute(0, 3, 1, 2)
                .reshape(N, -1)
            )
            ab = ab.reshape(N, C * C).scatter(1, merge_idx, ab_rl_blk).view(N, C, C)
            if q is not None:
                assert qb is not None
                qb_rl_blk = (
                    prod[:, half:, :half]
                    .view(N, nb, s, nb, s)
                    .diagonal(dim1=1, dim2=3)
                    .permute(0, 3, 1, 2)
                    .reshape(N, -1)
                )
                qb = qb.reshape(N, C * C).scatter(1, merge_idx, qb_rl_blk).view(N, C, C)
        s *= 2

    return ab, qb


def _kda_gram_hier_pow2(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor | None = None,
    *,
    leaf: int = 2,
    monotonic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Bottom-up hierarchical lower-triangular ``bmm`` for power-of-two ``C``.

    - ``leaf >= C`` runs a single midpoint ``bmm`` (0 merges).
    - ``2 < leaf < C`` runs midpoint ``bmm`` on ``C // leaf`` subchunks followed by
      ``log2(C // leaf)`` overflow-free merge levels.
    - ``leaf == 2`` uses the 4D-free exact ``C=2`` base case (unconditionally safe for any ``g <= 0``).
    """
    N, C, D = a.shape
    if C <= 2:
        return _kda_gram_leaf2(a, b, G, q)
    if leaf >= C:
        return _kda_gram_midpoint(a, b, G, q, monotonic=monotonic)

    eff_leaf = max(2, leaf)
    if a.device.type == "mps" and monotonic:
        return _kda_gram_hier_pow2_mps(a, b, G, q, eff_leaf=eff_leaf)

    n_leaves = C // eff_leaf
    if eff_leaf == 2:
        ab, qb = _kda_gram_leaf2(
            a.reshape(N * n_leaves, 2, D),
            b.reshape(N * n_leaves, 2, D),
            G.reshape(N * n_leaves, 2, D),
            None if q is None else q.reshape(N * n_leaves, 2, D),
        )
    else:
        ab, qb = _kda_gram_midpoint(
            a.reshape(N * n_leaves, eff_leaf, D),
            b.reshape(N * n_leaves, eff_leaf, D),
            G.reshape(N * n_leaves, eff_leaf, D),
            None if q is None else q.reshape(N * n_leaves, eff_leaf, D),
            monotonic=monotonic,
        )

    s = eff_leaf
    while s < C:
        nb = C // (2 * s)
        N2 = N * nb
        g_pair = G.reshape(N2, 2, s, D)
        g_l = g_pair[:, 0]
        g_r = g_pair[:, 1]
        g_piv = g_l[:, -1:, :].detach()
        # Both (g_piv - g_l) <= 0 and (g_r - g_piv) <= 0: exp in (0, 1], unconditionally overflow-free.
        e_l = (g_piv - g_l).exp()
        e_r = (g_r - g_piv).exp()

        b_l_t = (b.reshape(N2, 2, s, D)[:, 0] * e_l).transpose(-2, -1)
        a_r = a.reshape(N2, 2, s, D)[:, 1] * e_r

        if q is not None:
            assert qb is not None
            q_r = q.reshape(N2, 2, s, D)[:, 1] * e_r
            # Batch-fuse (a_r, q_r) along dim=0 so batch=2*N2 matches the prior level's bmm shape
            # (halving merge launches and keeping MPS's 15-entry bmm MPSGraph cache unthrashed).
            aq_rl = torch.bmm(
                torch.cat((a_r, q_r), dim=0),
                torch.cat((b_l_t, b_l_t), dim=0),
            )
            ab_rl, qb_rl = aq_rl.chunk(2, dim=0)
            zeros = ab_rl.new_zeros((N2, s, s))
            ab_pair = ab.reshape(N2, 2, s, s)
            ab = torch.cat(
                (
                    torch.cat((ab_pair[:, 0], zeros), dim=-1),
                    torch.cat((ab_rl, ab_pair[:, 1]), dim=-1),
                ),
                dim=-2,
            )
            qb_pair = qb.reshape(N2, 2, s, s)
            qb = torch.cat(
                (
                    torch.cat((qb_pair[:, 0], zeros), dim=-1),
                    torch.cat((qb_rl, qb_pair[:, 1]), dim=-1),
                ),
                dim=-2,
            )
        else:
            ab_rl = torch.bmm(a_r, b_l_t)
            ab_pair = ab.reshape(N2, 2, s, s)
            zeros = ab_rl.new_zeros((N2, s, s))
            ab = torch.cat(
                (
                    torch.cat((ab_pair[:, 0], zeros), dim=-1),
                    torch.cat((ab_rl, ab_pair[:, 1]), dim=-1),
                ),
                dim=-2,
            )

        s *= 2

    return ab, qb


def _kda_gram_hier(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor | None = None,
    *,
    leaf: int = 2,
    monotonic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unconditionally stable 4D-free lower-triangular Gram(s) for arbitrary ``C`` (zero host sync)."""
    C = a.shape[1]
    if C == 0:
        empty = a.new_empty((a.shape[0], 0, 0))
        return empty, (empty if q is not None else None)
    if C <= 2:
        return _kda_gram_leaf2(a, b, G, q)
    if leaf >= C:
        return _kda_gram_midpoint(a, b, G, q, monotonic=monotonic)
    if (C & (C - 1)) == 0:
        return _kda_gram_hier_pow2(a, b, G, q, leaf=leaf, monotonic=monotonic)

    C_pad = 1 << (C - 1).bit_length()
    if monotonic and (a.device.type == "mps" or (C >= 30 and 4 * C >= 3 * C_pad)):
        # Pad non-pow2 C up to the next power of two so MPS routes through the single-shape
        # `_kda_gram_hier_pow2_mps` kernel (avoiding 15-entry bmm cache cliffs) and high-fill
        # CPU lengths (e.g. C=31/48/63) avoid deep popcount(C) recursive bit-splits.
        pad = C_pad - C
        a_p = F.pad(a, (0, 0, 0, pad))
        b_p = a_p if b is a else F.pad(b, (0, 0, 0, pad))
        q_p = None if q is None else F.pad(q, (0, 0, 0, pad))
        G_p = torch.cat((G, G[:, -1:].detach().expand(-1, pad, -1)), dim=1)
        eff_leaf = 1 << (max(2, leaf).bit_length() - 1)
        ab_p, qb_p = _kda_gram_hier_pow2(a_p, b_p, G_p, q_p, leaf=eff_leaf, monotonic=True)
        return ab_p[:, :C, :C], (None if qb_p is None else qb_p[:, :C, :C])

    # Split at largest power-of-2 < C so the left half hits the batched power-of-2 path directly.
    m = 1 << (C - 1).bit_length() - 1
    ab_l, qb_l = _kda_gram_hier_pow2(
        a[:, :m],
        b[:, :m],
        G[:, :m],
        None if q is None else q[:, :m],
        leaf=min(leaf, m),
        monotonic=monotonic,
    )
    ab_r, qb_r = _kda_gram_hier(
        a[:, m:],
        b[:, m:],
        G[:, m:],
        None if q is None else q[:, m:],
        leaf=leaf,
        monotonic=monotonic,
    )

    g_l = G[:, :m]
    g_r = G[:, m:]
    g_piv = g_l[:, -1:, :].detach()
    e_l = (g_piv - g_l).exp()
    e_r = (g_r - g_piv).exp()

    b_l_t = (b[:, :m] * e_l).transpose(-2, -1)
    ab_rl = torch.bmm(a[:, m:] * e_r, b_l_t)
    zeros = ab_rl.new_zeros((a.shape[0], m, C - m))
    ab = torch.cat((torch.cat((ab_l, zeros), dim=-1), torch.cat((ab_rl, ab_r), dim=-1)), dim=-2)

    if q is None:
        return ab, None
    assert qb_l is not None and qb_r is not None
    qb_rl = torch.bmm(q[:, m:] * e_r, b_l_t)
    qb = torch.cat((torch.cat((qb_l, zeros), dim=-1), torch.cat((qb_rl, qb_r), dim=-1)), dim=-2)
    return ab, qb


def _candidate_midpoint_leaves(C: int) -> tuple[int, ...]:
    """Candidate midpoint subchunk sizes in descending order for chunk length ``C``."""
    if C <= 2:
        return (C,)
    if (C & (C - 1)) == 0:
        out: list[int] = []
        s = C
        while s >= 4:
            out.append(s)
            s //= 2
        return tuple(out)
    # Non-power-of-2: check full C (direct midpoint) first, then power-of-2 subchunks of left half.
    m = 1 << (C - 1).bit_length() - 1
    out = [C]
    s = m
    while s >= 4:
        out.append(s)
        s //= 2
    return tuple(out)


def _static_safe_leaf(C: int, lower_bound: float | None) -> int | None:
    """Return statically guaranteed midpoint leaf size from ``lower_bound`` (zero host sync), or None."""
    if C <= 2:
        return C
    if lower_bound is None:
        return None
    ab_lb = abs(lower_bound)
    for s in _candidate_midpoint_leaves(C):
        if ab_lb * (s - 1) <= _KDA_SAFE_SPAN:
            return s
    return None


def _pick_adaptive_leaves(
    G_list: tuple[torch.Tensor, ...],
    *,
    gc_list: tuple[torch.Tensor, ...] | None = None,
    lower_bound: float | None = None,
    prefer_full_leaf: bool = False,
) -> tuple[tuple[int, ...], tuple[bool, ...]]:
    """Choose ``(leaves, monotonic_flags)`` for each ``G`` using at most ONE host sync.

    - When ``lower_bound`` statically guarantees ``leaf >= C`` (0 merges), short-circuits with
      zero host sync. Under ``torch.compile`` / functorch, uses the static lower-bound leaf (or
      ``2``) with zero host sync.
    - In eager mode, even when ``lower_bound`` guarantees a smaller floor leaf (e.g. ``-5.0 -> 8``
      at ``C=64``), probes larger candidate leaves ``s > floor_leaf`` so normal training runs hit
      the 0-merge ``leaf=C`` fast path while keeping ``floor_leaf`` as a guaranteed floor.
    - When ``gc_list`` is provided and all entries are ``<= 0`` (always true for ``kda_decay``),
      uses monotonic endpoint differences ``g_sub[:, 0] - g_sub[:, -1]`` and marks ``monotonic=True``;
      if any entry is positive, falls back to full ``amax - amin`` with ``monotonic=False``.
    """
    results: list[int | None] = [None] * len(G_list)
    monos: list[bool] = [True] * len(G_list)
    compiling_or_ft = torch.compiler.is_compiling() or is_functorch_or_forward_ad(*G_list)

    pending: list[tuple[int, tuple[int, ...], int]] = []
    span_tensors: list[torch.Tensor] = []
    use_mono = gc_list is not None

    for idx, G in enumerate(G_list):
        C = G.shape[1]
        if C <= 2 or G.numel() == 0:
            results[idx] = C
            monos[idx] = True
            continue
        static = _static_safe_leaf(C, lower_bound)
        if static is not None and (
            static >= C
            or (
                not prefer_full_leaf
                and G.device.type == "mps"
                and (C & (C - 1)) == 0
                and (static >= C // 2 or (not torch.is_grad_enabled() and static >= 8))
            )
        ):
            results[idx] = static
            monos[idx] = True
            continue
        if compiling_or_ft:
            results[idx] = static if static is not None else 2
            monos[idx] = True
            continue
        floor_leaf = static if static is not None else 2
        cands = tuple(s for s in _candidate_midpoint_leaves(C) if s > floor_leaf)
        if not cands:
            results[idx] = floor_leaf
            monos[idx] = True
            continue
        Gd = G.detach()
        N, _, D = Gd.shape
        pending.append((idx, cands, floor_leaf))
        if use_mono:
            assert gc_list is not None
            span_tensors.append(gc_list[idx].detach().amax())
            for s in cands:
                if s == C:
                    span_tensors.append((Gd[:, 0, :] - Gd[:, -1, :]).amax())
                else:
                    nb = C // s
                    g_sub = Gd[:, : nb * s].reshape(N * nb, s, D)
                    sp = (g_sub[:, 0, :] - g_sub[:, -1, :]).amax()
                    rem = C - nb * s
                    if rem > 1:
                        g_tail = Gd[:, nb * s :]
                        sp = torch.maximum(sp, (g_tail[:, 0, :] - g_tail[:, -1, :]).amax())
                    span_tensors.append(sp)
        else:
            monos[idx] = False
            for s in cands:
                if s == C:
                    span = Gd.amax(dim=1) - Gd.amin(dim=1)
                    span_tensors.append(span.amax())
                else:
                    nb = C // s
                    g_sub = Gd[:, : nb * s].reshape(N * nb, s, D)
                    sp = (g_sub.amax(dim=1) - g_sub.amin(dim=1)).amax()
                    rem = C - nb * s
                    if rem > 1:
                        g_tail = Gd[:, nb * s :]
                        sp = torch.maximum(sp, (g_tail.amax(dim=1) - g_tail.amin(dim=1)).amax())
                    span_tensors.append(sp)

    if span_tensors:
        # One single host transfer across all G tensors and candidate levels.
        vals = torch.stack(span_tensors).tolist()
        cursor = 0
        non_mono_indices: list[int] = []
        for idx, cands, floor_leaf in pending:
            if use_mono:
                max_gc = vals[cursor]
                cursor += 1
                if max_gc > 0.0:
                    cursor += len(cands)
                    non_mono_indices.append(idx)
                    continue
            chosen = floor_leaf
            for j, s in enumerate(cands):
                if vals[cursor + j] <= _KDA_SAFE_SPAN:
                    chosen = s
                    break
            cursor += len(cands)
            results[idx] = chosen

        if non_mono_indices:
            fb_leaves, fb_monos = _pick_adaptive_leaves(
                tuple(G_list[i] for i in non_mono_indices),
                gc_list=None,
                lower_bound=None,
            )
            for i, leaf_val, mono_val in zip(non_mono_indices, fb_leaves, fb_monos):
                results[i] = leaf_val
                monos[i] = mono_val

    return tuple(2 if r is None else r for r in results), tuple(monos)


def _eval_gram_with_leaf(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor | None,
    leaf: int,
    *,
    monotonic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    C = a.shape[1]
    if C == 0:
        empty = a.new_empty((a.shape[0], 0, 0))
        return empty, (empty if q is not None else None)
    if C <= 2:
        return _kda_gram_leaf2(a, b, G, q)
    if leaf >= C:
        return _kda_gram_midpoint(a, b, G, q, monotonic=monotonic)
    return _kda_gram_hier(a, b, G, q, leaf=leaf, monotonic=monotonic)


def _kda_chunk_gram(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    tril: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``M[n, t, r] = tril[t, r] * sum_d a[n, t, d] * exp(G[n, t, d] - G[n, r, d]) * b[n, r, d]``."""
    del tril
    if a.shape[1] == 0:
        return a.new_empty((a.shape[0], 0, 0))
    with _disable_autocast(G.device):
        (leaf,), (mono,) = _pick_adaptive_leaves((G,))
        ab, _ = _eval_gram_with_leaf(a, b, G, None, leaf, monotonic=mono)
        return ab


def _kda_chunk_gram_pair(
    k: torch.Tensor,
    q: torch.Tensor | None,
    G: torch.Tensor,
    *,
    gc: torch.Tensor | None = None,
    lower_bound: float | None = None,
    force_hier: bool = False,
    leaf: int | None = None,
    monotonic: bool | None = None,
    recompute_bwd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``(kk_dec, qk_dec)`` in one shared pass (adaptive midpoint tree or 4D-free ``hier``)."""
    C = k.shape[1]
    if C == 0:
        empty = k.new_empty((k.shape[0], 0, 0))
        return empty, (empty if q is not None else None)
    with _disable_autocast(G.device):
        if force_hier:
            eff_leaf = 2
            eff_mono = True if monotonic is None else monotonic
        elif leaf is None:
            (eff_leaf,), (picked_mono,) = _pick_adaptive_leaves(
                (G,),
                gc_list=None if gc is None else (gc,),
                lower_bound=lower_bound,
            )
            eff_mono = picked_mono if monotonic is None else monotonic
        else:
            eff_leaf = leaf
            eff_mono = True if monotonic is None else monotonic
        # Only checkpoint Gram recomputation when the merge tree has >= 3 levels (eff_leaf <= C // 8),
        # where intermediate merge tensors actually consume significant activation memory.
        if (
            recompute_bwd
            and eff_leaf <= C // 8
            and k.numel() >= _KDA_RECOMPUTE_GRAM_MIN_NUMEL
            and torch.is_grad_enabled()
            and (k.requires_grad or G.requires_grad or (q is not None and q.requires_grad))
            and not torch.compiler.is_compiling()
            and not is_functorch_or_forward_ad(k, q, G)
        ):
            if q is None:
                kk_out = cast(
                    torch.Tensor,
                    _grad_checkpoint(
                        lambda k_, G_: _eval_gram_with_leaf(
                            k_, k_, G_, None, eff_leaf, monotonic=eff_mono
                        )[0],
                        k,
                        G,
                        use_reentrant=False,
                    ),
                )
                return kk_out, None
            kk_out, qk_out = cast(
                tuple[torch.Tensor, torch.Tensor],
                _grad_checkpoint(
                    lambda k_, q_, G_: _eval_gram_with_leaf(
                        k_, k_, G_, q_, eff_leaf, monotonic=eff_mono
                    ),
                    k,
                    q,
                    G,
                    use_reentrant=False,
                ),
            )
            return kk_out, qk_out
        return _eval_gram_with_leaf(k, k, G, q, eff_leaf, monotonic=eff_mono)


# --- Exact sequential & chunk-parallel WY recurrences -------------------------------------------


def _empty_recurrence_result(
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


def kda_recurrence_sequential(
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
    """Exact sequential KDA recurrence (``[B, H_k/H_v, T, D_k/D_v]`` -> ``[B, Tq, H_v, D_v]``).

    ``alpha_h`` has per-key-channel shape ``[B, H_v, T, D_k]`` and ``beta_h`` has shape
    ``[B, H_v, T]``. Supports native GVA (``H_v % H_k == 0``), non-square head dimensions
    (``D_k != D_v``), and recurrent state continuation (``[B, H_v, D_k, D_v]``).
    """
    H_k, H_v, rep = _resolve_gva_heads(q_h, k_h, v_h)
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    if alpha_h.shape != (B, H_v, T, D_k):
        raise ValueError(
            f"alpha_h must have shape {(B, H_v, T, D_k)}, got {tuple(alpha_h.shape)}"
        )
    w_dt = work_dtype(k_h.dtype)
    if T == 0 or B == 0:
        return _empty_recurrence_result(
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

    with _disable_autocast(q_h.device):
        return _kda_recurrence_sequential_impl(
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


def _kda_recurrence_sequential_impl(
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
        a1 = a_w.reshape(BH, D_k, 1)
        bk1 = (b_w.reshape(BH, 1, 1) * k1).transpose(1, 2)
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
            st_in = _clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt))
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
        alphas = a_w.reshape(BH, T, D_k, 1).unbind(1)

        if initial_state is not None:
            st_in = _clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt))
            state = st_in.reshape(BH, D_k, D_v).clone()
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
    vs_g = v_w.reshape(B, H_k, rep, T, D_v).unbind(3)
    alphas_g = a_w.reshape(B, H_k, rep, T, D_k, 1).unbind(3)
    betas_g = b_w.reshape(B, H_k, rep, T, 1, 1).unbind(3)

    if initial_state is not None:
        state_g = (
            initial_state.to(device=k_w.device, dtype=w_dt).reshape(B, H_k, rep, D_k, D_v).clone()
        )
    else:
        state_g = k_w.new_zeros(B, H_k, rep, D_k, D_v)

    if last_only:
        for t in range(T):
            kt = ks_g[t].unsqueeze(-2)
            state_g = state_g * alphas_g[t]
            res = vs_g[t].unsqueeze(-2) - torch.matmul(kt, state_g)
            state_g = state_g + torch.matmul((betas_g[t] * kt).transpose(-2, -1), res)
        q_last = q_w[:, :, -1:].unsqueeze(2)
        out = torch.matmul(q_last, state_g).reshape(B, H_v, 1, D_v)
        if not return_bhtd:
            out = out.transpose(1, 2)
        final_state = state_g.reshape(B, H_v, D_k, D_v) if output_final_state else None
        return out.to(q_h.dtype), final_state

    qs_g = q_w.unsqueeze(2).unbind(3)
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
class _KDAWYChunk:
    k_c: torch.Tensor              # [N, C, D_k]
    U_c: torch.Tensor              # [N, C, D_v]
    G_c: torch.Tensor              # [N, C, D_k]
    leaf: int                      # preselected safe midpoint leaf size
    state_in: torch.Tensor | None  # [N, D_k, D_v]
    e_in: torch.Tensor | None      # [N, C, D_k]
    e_pos: torch.Tensor | None     # [N, C, D_k] (direct midpoint fast path when leaf >= C)
    k_neg_t: torch.Tensor | None   # [N, D_k, C] (direct midpoint fast path when leaf >= C)
    monotonic: bool = True


@dataclass
class KDAWYCache:
    """Precomputed query-independent KDA WY state for repeated ``q_h`` / ``B_h`` evaluation."""

    B: int
    H_k: int
    H_v: int
    T: int
    D_k: int
    D_v: int
    dtype: torch.dtype
    last_only: bool
    final_state: torch.Tensor | None  # [BH, D_k, D_v] when last_only=True
    full_chunks: _KDAWYChunk | None = None
    n_full: int = 0
    chunk_size: int = KDA_WY_CHUNK_SIZE
    tail_chunk: _KDAWYChunk | None = None


def _build_wy_chunk_gram_k(
    kc: torch.Tensor,
    G: torch.Tensor,
    leaf: int,
    *,
    monotonic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    C = kc.shape[1]
    if C > 2 and leaf >= C:
        tril = gdn_tril_mask(C, G.device, G.dtype)
        if monotonic:
            mid = (0.5 * (G[:, :1, :] + G[:, -1:, :])).detach()
        else:
            mid = (0.5 * (G.amax(dim=1, keepdim=True) + G.amin(dim=1, keepdim=True))).detach()
        e_pos = (G - mid).exp()
        e_neg = (mid - G).exp()
        k_neg_t = (kc * e_neg).transpose(-2, -1)
        kk = torch.bmm(kc * e_pos, k_neg_t) * tril
        return kk, e_pos, k_neg_t
    kk, _ = _eval_gram_with_leaf(kc, kc, G, None, leaf, monotonic=monotonic)
    return kk, None, None


def kda_wy_precompute(
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    chunk_size: int = KDA_WY_CHUNK_SIZE,
    lower_bound: float | None = None,
) -> KDAWYCache:
    """Precompute query-independent WY chunk factors for repeated ``q_h`` / ``B_h`` evaluation.

    Supports native GVA (``k_h: [B, H_k, T, D_k]``, ``v_h: [B, H_v, T, D_v]``, ``H_v % H_k == 0``)
    and per-channel ``decay_h: [B, H_v, T, D_k]``.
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
    if decay_h.shape != (B, H_v, T, D_k):
        raise ValueError(
            f"decay_h must have shape {(B, H_v, T, D_k)}, got {tuple(decay_h.shape)}"
        )
    _validate_lower_bound(lower_bound, name="lower_bound")
    rep = H_v // H_k
    BH = B * H_v
    w_dt = work_dtype(k_h.dtype)

    if T == 0 or B == 0:
        fin = (
            initial_state.to(device=k_h.device, dtype=w_dt).reshape(BH, D_k, D_v).clone()
            if initial_state is not None
            else k_h.new_zeros((BH, D_k, D_v), dtype=w_dt)
        )
        return KDAWYCache(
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

    with _disable_autocast(k_h.device):
        return _kda_wy_precompute_impl(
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
            lower_bound=lower_bound,
        )


def _kda_wy_precompute_impl(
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
    lower_bound: float | None,
) -> KDAWYCache:
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    g_w = decay_h.to(w_dt).clamp_min(-105.0 if w_dt == torch.float32 else -750.0)
    b_w = beta_h.to(w_dt)
    k_v = k_w if rep == 1 else k_w.unsqueeze(2).expand(B, H_k, rep, T, D_k).reshape(B, H_v, T, D_k)

    state: torch.Tensor | None = (
        _clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt)).reshape(BH, D_k, D_v)
        if initial_state is not None
        else None
    )

    # Single-chunk fast path (T <= chunk_size): skip W_k solve and zero state_in when initial_state is None.
    if T <= chunk_size:
        kc_s = k_v.reshape(BH, T, D_k)
        vc_s = v_w.reshape(BH, T, D_v)
        gc_s = g_w.reshape(BH, T, D_k)
        bc_s = b_w.reshape(BH, T)
        G_s = gc_s.cumsum(dim=1)
        (leaf_s,), (mono_s,) = _pick_adaptive_leaves(
            (G_s,), gc_list=(gc_s,), lower_bound=lower_bound, prefer_full_leaf=True
        )
        kk_s, e_pos_s, k_neg_t_s = _build_wy_chunk_gram_k(kc_s, G_s, leaf_s, monotonic=mono_s)
        M_s = bc_s.unsqueeze(-1) * kk_s
        if state is None:
            e_in_s: torch.Tensor | None = None
            rhs_s = bc_s.unsqueeze(-1) * vc_s
        else:
            e_in_s = G_s.exp()
            rhs_s = bc_s.unsqueeze(-1) * (vc_s - torch.bmm(e_in_s * kc_s, state))
        U_s = solve_triangular_lower_unit(M_s, rhs_s)

        if last_only:
            end_decay_s = (G_s[:, -1:, :] - G_s).exp()
            sw_s = torch.bmm((end_decay_s * kc_s).transpose(-2, -1), U_s)
            if state is None:
                fin_s = sw_s
            else:
                assert e_in_s is not None
                fin_s = e_in_s[:, -1:, :].transpose(-2, -1) * state + sw_s
            return KDAWYCache(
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

        chunk_s = _KDAWYChunk(
            k_c=kc_s,
            U_c=U_s,
            G_c=G_s,
            leaf=leaf_s,
            state_in=state,
            e_in=e_in_s,
            e_pos=e_pos_s,
            k_neg_t=k_neg_t_s,
            monotonic=mono_s,
        )
        return KDAWYCache(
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
        k_v = F.pad(k_v, (0, 0, 0, pad))
        v_w = F.pad(v_w, (0, 0, 0, pad))
        g_w = F.pad(g_w, (0, 0, 0, pad))
        b_w = F.pad(b_w, (0, pad))
        T = T + pad

    nc = T // chunk_size
    rem = T - nc * chunk_size
    t_full = nc * chunk_size

    kc = k_v[:, :, :t_full].reshape(BH * nc, chunk_size, D_k)
    vc = v_w[:, :, :t_full].reshape(BH * nc, chunk_size, D_v)
    gc = g_w[:, :, :t_full].reshape(BH * nc, chunk_size, D_k)
    bc = b_w[:, :, :t_full].reshape(BH * nc, chunk_size)
    G = gc.cumsum(dim=1)

    if rem > 0:
        kc_r = k_v[:, :, t_full:].reshape(BH, rem, D_k)
        vc_r = v_w[:, :, t_full:].reshape(BH, rem, D_v)
        gc_r = g_w[:, :, t_full:].reshape(BH, rem, D_k)
        bc_r = b_w[:, :, t_full:].reshape(BH, rem)
        G_r = gc_r.cumsum(dim=1)
        (leaf_f, leaf_r), (mono_f, mono_r) = _pick_adaptive_leaves(
            (G, G_r), gc_list=(gc, gc_r), lower_bound=lower_bound, prefer_full_leaf=True
        )
    else:
        kc_r = vc_r = bc_r = G_r = None
        leaf_r = 2
        mono_r = True
        (leaf_f,), (mono_f,) = _pick_adaptive_leaves(
            (G,), gc_list=(gc,), lower_bound=lower_bound, prefer_full_leaf=True
        )

    kk, e_pos, k_neg_t = _build_wy_chunk_gram_k(kc, G, leaf_f, monotonic=mono_f)
    M = bc.unsqueeze(-1) * kk
    e_c = G.exp()
    rhs_cat = torch.cat((bc.unsqueeze(-1) * (e_c * kc), bc.unsqueeze(-1) * vc), dim=-1)
    WU = solve_triangular_lower_unit(M, rhs_cat)
    W_k, U_v = WU.split((D_k, D_v), dim=-1)

    W_k_steps = W_k.view(BH, nc, chunk_size, D_k).unbind(1)
    U_v_steps = U_v.view(BH, nc, chunk_size, D_v).unbind(1)
    end_decay = (G[:, -1:, :] - G).exp()
    k_end_t_steps = (end_decay * kc).transpose(-2, -1).view(BH, nc, D_k, chunk_size).unbind(1)
    e_end_steps = e_c[:, -1:, :].transpose(-2, -1).view(BH, nc, D_k, 1).unbind(1)

    u_list: list[torch.Tensor] = []
    st_list: list[torch.Tensor] = []
    zero_st = k_w.new_zeros((BH, D_k, D_v))
    for i in range(nc):
        st_in = state
        u_i = U_v_steps[i] if st_in is None else (U_v_steps[i] - torch.bmm(W_k_steps[i], st_in))
        if not last_only:
            u_list.append(u_i)
            st_list.append(zero_st if st_in is None else st_in)
        state_write = torch.bmm(k_end_t_steps[i], u_i)
        state = state_write if st_in is None else (e_end_steps[i] * st_in + state_write)

    full_chunk_obj: _KDAWYChunk | None = None
    if not last_only:
        full_chunk_obj = _KDAWYChunk(
            k_c=kc,
            U_c=torch.stack(u_list, dim=1).reshape(BH * nc, chunk_size, D_v),
            G_c=G,
            leaf=leaf_f,
            state_in=torch.stack(st_list, dim=1).reshape(BH * nc, D_k, D_v),
            e_in=e_c,
            e_pos=e_pos,
            k_neg_t=k_neg_t,
            monotonic=mono_f,
        )

    tail_chunk_obj: _KDAWYChunk | None = None
    if rem > 0:
        assert kc_r is not None and vc_r is not None and bc_r is not None and G_r is not None
        kk_r, e_pos_r, k_neg_t_r = _build_wy_chunk_gram_k(kc_r, G_r, leaf_r, monotonic=mono_r)
        M_r = bc_r.unsqueeze(-1) * kk_r
        state_in_r = state
        assert state_in_r is not None
        e_in_r = G_r.exp()
        rhs_r = bc_r.unsqueeze(-1) * (vc_r - torch.bmm(e_in_r * kc_r, state_in_r))
        U_r = solve_triangular_lower_unit(M_r, rhs_r)

        if last_only:
            end_decay_r = (G_r[:, -1:, :] - G_r).exp()
            state_write_r = torch.bmm((end_decay_r * kc_r).transpose(-2, -1), U_r)
            state = e_in_r[:, -1:, :].transpose(-2, -1) * state_in_r + state_write_r
        else:
            tail_chunk_obj = _KDAWYChunk(
                k_c=kc_r,
                U_c=U_r,
                G_c=G_r,
                leaf=leaf_r,
                state_in=state_in_r,
                e_in=e_in_r,
                e_pos=e_pos_r,
                k_neg_t=k_neg_t_r,
                monotonic=mono_r,
            )

    return KDAWYCache(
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


def _eval_wy_chunk_query(
    qc: torch.Tensor,
    chunk: _KDAWYChunk,
    *,
    need_grad: bool = False,
) -> torch.Tensor:
    C = qc.shape[1]
    u_c = _clone_if_inference(chunk.U_c) if need_grad else chunk.U_c
    if chunk.e_pos is not None and chunk.k_neg_t is not None:
        tril = gdn_tril_mask(C, qc.device, qc.dtype)
        e_pos = _clone_if_inference(chunk.e_pos) if need_grad else chunk.e_pos
        k_neg_t = _clone_if_inference(chunk.k_neg_t) if need_grad else chunk.k_neg_t
        a = torch.bmm(qc * e_pos, k_neg_t) * tril
    else:
        k_c = _clone_if_inference(chunk.k_c) if need_grad else chunk.k_c
        G_c = _clone_if_inference(chunk.G_c) if need_grad else chunk.G_c
        a, _ = _eval_gram_with_leaf(qc, k_c, G_c, None, chunk.leaf, monotonic=chunk.monotonic)
    oc = torch.bmm(a, u_c)
    if chunk.state_in is not None and chunk.e_in is not None:
        e_in = _clone_if_inference(chunk.e_in) if need_grad else chunk.e_in
        st_in = _clone_if_inference(chunk.state_in) if need_grad else chunk.state_in
        oc = oc + torch.bmm(e_in * qc, st_in)
    return oc


def kda_wy_query(
    q_h: torch.Tensor,
    cache: KDAWYCache,
    *,
    last_only: bool = False,
) -> torch.Tensor:
    """Evaluate exact bKDA output ``[B, Tq, H_v, D_v]`` for ``q_h`` using ``kda_wy_precompute``."""
    B, H_k, T_q, D_k = q_h.shape
    if B != cache.B or H_k != cache.H_k or D_k != cache.D_k:
        raise ValueError(
            f"q_h shape {(B, H_k, T_q, D_k)} incompatible with cache "
            f"(B={cache.B}, H_k={cache.H_k}, D_k={cache.D_k})"
        )
    if not last_only:
        if cache.last_only:
            raise ValueError(
                "kda_wy_query(last_only=False) cannot evaluate a cache built with last_only=True"
            )
        if T_q != cache.T:
            raise ValueError(f"q_h length ({T_q}) must match cached sequence length ({cache.T})")
    elif cache.T > 0 and T_q < 1:
        raise ValueError("last_only=True requires q_h with at least 1 token")
    if cache.T == 0 or B == 0:
        out_t = 0 if cache.T == 0 else (1 if last_only else T_q)
        return q_h.new_empty((B, out_t, cache.H_v, cache.D_v))

    with _disable_autocast(q_h.device):
        return _kda_wy_query_impl(q_h, cache, last_only=last_only)


def _kda_wy_query_impl(
    q_h: torch.Tensor,
    cache: KDAWYCache,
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
        if T_q < 1:
            raise ValueError("last_only=True requires q_h with at least 1 token")
        qc_last = q_w[:, :, -1:]
        qc_last3 = (
            qc_last.reshape(BH, 1, D_k)
            if rep == 1
            else qc_last.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
        )
        if cache.last_only:
            assert cache.final_state is not None
            fin = _clone_if_inference(cache.final_state) if need_grad else cache.final_state
            oc = torch.bmm(qc_last3, fin)
            return oc.view(B, cache.H_v, 1, cache.D_v).transpose(1, 2).to(q_h.dtype)

        last_chunk = cache.tail_chunk if cache.tail_chunk is not None else cache.full_chunks
        assert last_chunk is not None
        if cache.tail_chunk is None:
            nc = cache.n_full
            C = cache.chunk_size
            kc3 = last_chunk.k_c.view(BH, nc, C, D_k)[:, -1]
            U3 = last_chunk.U_c.view(BH, nc, C, cache.D_v)[:, -1]
            G3 = last_chunk.G_c.view(BH, nc, C, D_k)[:, -1]
            st_in = (
                None
                if last_chunk.state_in is None
                else last_chunk.state_in.view(BH, nc, D_k, cache.D_v)[:, -1]
            )
        else:
            kc3 = last_chunk.k_c
            U3 = last_chunk.U_c
            G3 = last_chunk.G_c
            st_in = last_chunk.state_in
        if need_grad:
            kc3 = _clone_if_inference(kc3)
            U3 = _clone_if_inference(U3)
            G3 = _clone_if_inference(G3)
            if st_in is not None:
                st_in = _clone_if_inference(st_in)
        dec_last = (G3[:, -1:, :] - G3).exp()
        a_last = torch.bmm(qc_last3, (dec_last * kc3).transpose(-2, -1))
        oc = torch.bmm(a_last, U3)
        if st_in is not None:
            oc = oc + torch.bmm(G3[:, -1:, :].exp() * qc_last3, st_in)
        return oc.view(B, cache.H_v, 1, cache.D_v).transpose(1, 2).to(q_h.dtype)

    q_v = (
        q_w
        if rep == 1
        else q_w.unsqueeze(2).expand(B, H_k, rep, T_q, D_k).reshape(B, cache.H_v, T_q, D_k)
    )
    parts: list[torch.Tensor] = []
    t_full = cache.n_full * cache.chunk_size
    if cache.full_chunks is not None:
        if t_full > T_q:
            q_pad = F.pad(q_v, (0, 0, 0, t_full - T_q))
            qc_full = q_pad.reshape(BH * cache.n_full, cache.chunk_size, D_k)
            oc_full = _eval_wy_chunk_query(qc_full, cache.full_chunks, need_grad=need_grad)
            parts.append(oc_full.view(B, cache.H_v, t_full, cache.D_v)[:, :, :T_q])
        else:
            qc_full = q_v[:, :, :t_full].reshape(BH * cache.n_full, cache.chunk_size, D_k)
            oc_full = _eval_wy_chunk_query(qc_full, cache.full_chunks, need_grad=need_grad)
            parts.append(oc_full.view(B, cache.H_v, t_full, cache.D_v))
    if cache.tail_chunk is not None:
        rem = T_q - t_full
        qc_tail = q_v[:, :, t_full:].reshape(BH, rem, D_k)
        oc_tail = _eval_wy_chunk_query(qc_tail, cache.tail_chunk, need_grad=need_grad)
        parts.append(oc_tail.view(B, cache.H_v, rem, cache.D_v))
    out_h = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
    return out_h.transpose(1, 2).to(q_h.dtype)


def kda_recurrence_wy(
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
    chunk_size: int = KDA_WY_CHUNK_SIZE,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact chunk-parallel WY KDA recurrence (differentiable, numerically safe).

    Inputs use ``[B, H_k, T, D_k]`` for ``q_h`` / ``k_h``, ``[B, H_v, T, D_v]`` for ``v_h``,
    ``[B, H_v, T, D_k]`` for per-channel ``decay_h``, and ``[B, H_v, T]`` for ``beta_h``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    H_k, H_v, rep = _resolve_gva_heads(q_h, k_h, v_h)
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    if decay_h.shape != (B, H_v, T, D_k):
        raise ValueError(
            f"decay_h must have shape {(B, H_v, T, D_k)}, got {tuple(decay_h.shape)}"
        )
    _validate_lower_bound(lower_bound, name="lower_bound")
    w_dt = work_dtype(k_h.dtype)
    if T == 0 or B == 0:
        return _empty_recurrence_result(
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

    with _disable_autocast(q_h.device):
        return _kda_recurrence_wy_impl(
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
            lower_bound=lower_bound,
        )


def _kda_recurrence_wy_impl(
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
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    # On MPS with autograd enabled and full-length q_h, avoid the extra M=1 and half-batch
    # last_only bmm shapes (which evict MPS's 15-entry bmm MPSGraph cache) by slicing at the end.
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
    BH = B * H_v

    k_v = k_w if rep == 1 else k_w.unsqueeze(2).expand(B, H_k, rep, T, D_k).reshape(B, H_v, T, D_k)

    # Single-chunk fast path (T <= chunk_size): zero chunking loop overhead.
    if T <= chunk_size:
        kc3 = k_v.reshape(BH, T, D_k)
        vc3 = v_w.reshape(BH, T, D_v)
        gc3 = g_w.reshape(BH, T, D_k)
        bc3 = b_w.reshape(BH, T)

        G3 = gc3.cumsum(dim=1)
        (leaf3,), (mono3,) = _pick_adaptive_leaves(
            (G3,), gc_list=(gc3,), lower_bound=lower_bound
        )
        if not mono3:
            return _kda_recurrence_sequential_impl(
                q_h,
                k_h,
                v_h,
                decay_h.to(w_dt).exp(),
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
                inplace_state=False,
            )
        qc3: torch.Tensor | None = None
        if eff_last_only:
            kk3, _ = _kda_chunk_gram_pair(
                kc3, None, G3, leaf=leaf3, monotonic=mono3, recompute_bwd=True
            )
            qk3 = None
        elif q_h is k_h and scale == 1.0:
            qc3 = kc3
            kk3, _ = _kda_chunk_gram_pair(
                kc3, None, G3, leaf=leaf3, monotonic=mono3, recompute_bwd=True
            )
            qk3 = kk3
        else:
            q_v = (
                q_w
                if rep == 1
                else q_w.unsqueeze(2).expand(B, H_k, rep, T, D_k).reshape(B, H_v, T, D_k)
            )
            qc3 = q_v.reshape(BH, T, D_k)
            kk3, qk3 = _kda_chunk_gram_pair(
                kc3, qc3, G3, leaf=leaf3, monotonic=mono3, recompute_bwd=True
            )

        M3 = bc3.unsqueeze(-1) * kk3
        state_in: torch.Tensor | None = None
        e_c3: torch.Tensor | None = None
        if initial_state is None:
            rhs3 = bc3.unsqueeze(-1) * vc3
        else:
            st_in = _clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt))
            state_in = st_in.reshape(BH, D_k, D_v)
            e_c3 = G3.exp()
            rhs3 = bc3.unsqueeze(-1) * (vc3 - torch.bmm(e_c3 * kc3, state_in))

        U3 = solve_triangular_lower_unit(M3, rhs3)
        end_decay3: torch.Tensor | None = None

        if eff_last_only:
            qc_last = q_w[:, :, -1:]
            qc_last3 = (
                qc_last.reshape(BH, 1, D_k)
                if rep == 1
                else qc_last.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
            )
            end_decay3 = (G3[:, -1:, :] - G3).exp()
            a_last3 = torch.bmm(qc_last3, (end_decay3 * kc3).transpose(-2, -1))
            oc3 = torch.bmm(a_last3, U3)
            if state_in is not None:
                assert e_c3 is not None
                oc3 = oc3 + torch.bmm(e_c3[:, -1:, :] * qc_last3, state_in)
            out_h = oc3.view(B, H_v, 1, D_v)
        else:
            assert qk3 is not None and qc3 is not None
            oc3 = torch.bmm(qk3, U3)
            if state_in is not None:
                assert e_c3 is not None
                oc3 = oc3 + torch.bmm(e_c3 * qc3, state_in)
            out_h = oc3.view(B, H_v, T, D_v)
            if slice_last:
                out_h = out_h[:, :, -1:]

        final_state: torch.Tensor | None = None
        if output_final_state:
            if end_decay3 is None:
                end_decay3 = (G3[:, -1:, :] - G3).exp()
            state_write3 = torch.bmm((end_decay3 * kc3).transpose(-2, -1), U3)
            if state_in is None:
                final_state = state_write3.view(B, H_v, D_k, D_v)
            else:
                assert e_c3 is not None
                final_state = (
                    e_c3[:, -1:, :].transpose(-2, -1) * state_in + state_write3
                ).view(B, H_v, D_k, D_v)

        if not return_bhtd:
            out_h = out_h.transpose(1, 2)
        return out_h.to(q_h.dtype), final_state

    # Multi-chunk path: fuse span checks into a single host sync, batch all full chunks'
    # Gram + WY solves, use .unbind(1) in the state loop (O(nc) backward, avoiding O(nc^2)
    # SelectBackward0), and batch full-chunk output matmuls across all chunks.
    # On MPS, zero-pad remainder chunks (T % chunk_size != 0) to a multiple of chunk_size so
    # the tail never introduces distinct rem-sized bmm shapes that evict MPS's 15-entry bmm cache.
    T_orig = T
    padded_rem = False
    q_last_override: torch.Tensor | None = None
    if q_h.device.type == "mps" and T % chunk_size != 0:
        pad = chunk_size - (T % chunk_size)
        if eff_last_only:
            q_last_override = q_w[:, :, -1:]
        else:
            q_w = F.pad(q_w, (0, 0, 0, pad))
        k_v = F.pad(k_v, (0, 0, 0, pad))
        v_w = F.pad(v_w, (0, 0, 0, pad))
        g_w = F.pad(g_w, (0, 0, 0, pad))
        b_w = F.pad(b_w, (0, pad))
        T = T + pad
        padded_rem = True

    state: torch.Tensor | None = (
        _clone_if_inference(initial_state.to(device=k_w.device, dtype=w_dt)).reshape(BH, D_k, D_v)
        if initial_state is not None
        else None
    )

    nc = T // chunk_size
    rem = T - nc * chunk_size
    t_full = nc * chunk_size

    kc_f = k_v[:, :, :t_full].reshape(BH * nc, chunk_size, D_k)
    vc_f = v_w[:, :, :t_full].reshape(BH * nc, chunk_size, D_v)
    gc_f = g_w[:, :, :t_full].reshape(BH * nc, chunk_size, D_k)
    bc_f = b_w[:, :, :t_full].reshape(BH * nc, chunk_size)
    G_f = gc_f.cumsum(dim=1)

    if rem > 0:
        kc_r = k_v[:, :, t_full:].reshape(BH, rem, D_k)
        vc_r = v_w[:, :, t_full:].reshape(BH, rem, D_v)
        gc_r = g_w[:, :, t_full:].reshape(BH, rem, D_k)
        bc_r = b_w[:, :, t_full:].reshape(BH, rem)
        G_r = gc_r.cumsum(dim=1)
        (leaf_f, leaf_r), (mono_f, mono_r) = _pick_adaptive_leaves(
            (G_f, G_r), gc_list=(gc_f, gc_r), lower_bound=lower_bound
        )
    else:
        kc_r = vc_r = bc_r = G_r = None
        leaf_r = 2
        mono_r = True
        (leaf_f,), (mono_f,) = _pick_adaptive_leaves(
            (G_f,), gc_list=(gc_f,), lower_bound=lower_bound
        )

    if not mono_f or not mono_r:
        return _kda_recurrence_sequential_impl(
            q_h,
            k_h,
            v_h,
            decay_h.to(w_dt).exp(),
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
            inplace_state=False,
        )

    if eff_last_only:
        kk_f, _ = _kda_chunk_gram_pair(
            kc_f, None, G_f, leaf=leaf_f, monotonic=mono_f, recompute_bwd=True
        )
        qc_f = None
        qk_f = None
    elif q_h is k_h and scale == 1.0:
        qc_f = kc_f
        kk_f, _ = _kda_chunk_gram_pair(
            kc_f, None, G_f, leaf=leaf_f, monotonic=mono_f, recompute_bwd=True
        )
        qk_f = kk_f
    else:
        q_v_f = (
            q_w[:, :, :t_full]
            if rep == 1
            else q_w[:, :, :t_full]
            .unsqueeze(2)
            .expand(B, H_k, rep, t_full, D_k)
            .reshape(B, H_v, t_full, D_k)
        )
        qc_f = q_v_f.reshape(BH * nc, chunk_size, D_k)
        kk_f, qk_f = _kda_chunk_gram_pair(
            kc_f, qc_f, G_f, leaf=leaf_f, monotonic=mono_f, recompute_bwd=True
        )

    M_f = bc_f.unsqueeze(-1) * kk_f
    e_c_f = G_f.exp()
    rhs_cat = torch.cat((bc_f.unsqueeze(-1) * (e_c_f * kc_f), bc_f.unsqueeze(-1) * vc_f), dim=-1)
    WU = solve_triangular_lower_unit(M_f, rhs_cat)
    W_k_f, U_v_f = WU.split((D_k, D_v), dim=-1)

    W_k_steps = W_k_f.view(BH, nc, chunk_size, D_k).unbind(1)
    U_v_steps = U_v_f.view(BH, nc, chunk_size, D_v).unbind(1)
    end_decay_f = (G_f[:, -1:, :] - G_f).exp()
    k_end_t_steps = (end_decay_f * kc_f).transpose(-2, -1).view(BH, nc, D_k, chunk_size).unbind(1)
    e_end_steps = e_c_f[:, -1:, :].transpose(-2, -1).view(BH, nc, D_k, 1).unbind(1)

    chunks_out: list[torch.Tensor] = []
    if not eff_last_only:
        assert qc_f is not None and qk_f is not None
        # On MPS with <= 16 chunks or deeper hierarchies, compute per-chunk o_state inside the
        # state loop so it reuses W_k @ state's [BH, C, D_k] @ [BH, D_k, D_v] bmm graph cache entry.
        loop_o_state = k_w.device.type == "mps" and (leaf_f <= 16 or nc <= 16)
        u_steps: list[torch.Tensor] = []
        st_steps: list[torch.Tensor] = []
        o_state_steps: list[torch.Tensor] = []
        q_e_steps = (
            (e_c_f * qc_f).view(BH, nc, chunk_size, D_k).unbind(1) if loop_o_state else ()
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
        o_full = torch.bmm(qk_f, u_all).view(BH, nc, chunk_size, D_v)
        if loop_o_state:
            if o_state_steps:
                o_st = torch.stack(o_state_steps, dim=1)
                if had_init:
                    o_full = o_full + o_st
                else:
                    o_full = torch.cat((o_full[:, :1], o_full[:, 1:] + o_st), dim=1)
        elif st_steps:
            q_e_all = (e_c_f * qc_f).view(BH, nc, chunk_size, D_k)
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
                    e_last3 = e_end_steps[i].transpose(-2, -1)
                    o_last = o_last + torch.bmm(e_last3 * qc_last3, st_in)
                chunks_out.append(o_last.view(B, H_v, 1, D_v))
            if i < nc - 1 or rem > 0 or output_final_state:
                sw = torch.bmm(k_end_t_steps[i], u_i)
                state = sw if st_in is None else (e_end_steps[i] * st_in + sw)

    if rem > 0:
        assert kc_r is not None and vc_r is not None and bc_r is not None and G_r is not None
        assert state is not None
        if eff_last_only:
            kk_r, _ = _kda_chunk_gram_pair(
                kc_r, None, G_r, leaf=leaf_r, monotonic=mono_r, recompute_bwd=True
            )
            qc_r = None
            qk_r = None
        else:
            q_v_r = (
                q_w[:, :, t_full:]
                if rep == 1
                else q_w[:, :, t_full:]
                .unsqueeze(2)
                .expand(B, H_k, rep, rem, D_k)
                .reshape(B, H_v, rem, D_k)
            )
            qc_r = q_v_r.reshape(BH, rem, D_k)
            kk_r, qk_r = _kda_chunk_gram_pair(
                kc_r, qc_r, G_r, leaf=leaf_r, monotonic=mono_r, recompute_bwd=True
            )

        M_r = bc_r.unsqueeze(-1) * kk_r
        e_c_r = G_r.exp()
        rhs_r = bc_r.unsqueeze(-1) * (vc_r - torch.bmm(e_c_r * kc_r, state))
        U_r = solve_triangular_lower_unit(M_r, rhs_r)

        end_decay_r: torch.Tensor | None = None
        if eff_last_only:
            qc_last = q_w[:, :, -1:]
            qc_last3 = (
                qc_last.reshape(BH, 1, D_k)
                if rep == 1
                else qc_last.unsqueeze(2).expand(B, H_k, rep, 1, D_k).reshape(BH, 1, D_k)
            )
            end_decay_r = (G_r[:, -1:, :] - G_r).exp()
            a_last_r = torch.bmm(qc_last3, (end_decay_r * kc_r).transpose(-2, -1))
            o_r = torch.bmm(a_last_r, U_r) + torch.bmm(e_c_r[:, -1:, :] * qc_last3, state)
            chunks_out.append(o_r.view(B, H_v, 1, D_v))
        else:
            assert qc_r is not None and qk_r is not None
            o_r = torch.bmm(qk_r, U_r) + torch.bmm(e_c_r * qc_r, state)
            chunks_out.append(o_r.view(B, H_v, rem, D_v))

        if output_final_state:
            if end_decay_r is None:
                end_decay_r = (G_r[:, -1:, :] - G_r).exp()
            sw_r = torch.bmm((end_decay_r * kc_r).transpose(-2, -1), U_r)
            state = e_c_r[:, -1:, :].transpose(-2, -1) * state + sw_r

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


def kda_recurrence(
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
    lower_bound: float | None = None,
    safe_gate: bool = False,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    output_final_state: bool = False,
    allow_fla: bool = True,
    return_bhtd: bool = False,
    inplace_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unified exact bKDA recurrence dispatcher (FLA on CUDA -> WY -> sequential fallback).

    Inputs use ``[B, H_k, T, D_k]`` for ``q_h`` / ``k_h``, ``[B, H_v, T, D_v]`` for ``v_h``
    (native GVA when ``H_v % H_k == 0``), ``[B, H_v, T, D_k]`` for ``decay_h`` / ``alpha_h``,
    and ``[B, H_v, T]`` for ``beta_h``.
    """
    _, H_v, _ = _resolve_gva_heads(q_h, k_h, v_h)
    B, T, D = q_h.shape[0], k_h.shape[2], k_h.shape[3]
    D_v = v_h.shape[-1]
    _validate_lower_bound(lower_bound, name="lower_bound")
    if T == 0 or B == 0:
        return _empty_recurrence_result(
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
        and D_v <= _KDA_FLA_MAX_HEAD_DIM
        and should_use_fla_kda(k_h.device, T, D)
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
                _fla_rec_kda is not None
                and not torch.is_grad_enabled()
                and (T <= 16 or ((output_final_state or initial_state is not None) and T <= 64))
                and _has_params(
                    _fla_rec_kda, ("q", "k", "v", "g", "beta", "scale") + need_state_params
                )
            )
            can_use_fla = will_use_rec or _has_params(_fla_chunk_kda, need_state_params)
    if can_use_fla:
        out, st = fla_kda_recurrence(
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
            lower_bound=lower_bound,
            safe_gate=safe_gate,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        out = out.transpose(1, 2) if return_bhtd else out
        return out.to(q_h.dtype), st

    w_dt = work_dtype(k_h.dtype)
    if beta_h is None:
        if b_logits is None:
            raise ValueError("Either beta_h or b_logits must be provided to kda_recurrence")
        beta_eff = (2.0 * torch.sigmoid(b_logits.to(w_dt))).transpose(1, 2)
    else:
        beta_eff = beta_h

    decay_eff = decay_h
    if decay_eff is None and alpha_h is None:
        if raw_decay is None or A_log is None or dt_bias is None:
            raise ValueError(
                "Either decay_h, alpha_h, or (raw_decay, A_log, dt_bias) must be provided"
            )
        decay_eff = kda_decay(
            raw_decay, A_log, dt_bias, lower_bound=lower_bound
        ).transpose(1, 2)

    if decay_eff is not None and T > 1 and (k_h.device.type != "cpu" or D > 8 or T >= 4):
        return kda_recurrence_wy(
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
            chunk_size=KDA_WY_CHUNK_SIZE,
            lower_bound=lower_bound,
        )

    if alpha_h is None:
        assert decay_eff is not None
        alpha_eff = decay_eff.exp()
    else:
        alpha_eff = alpha_h
    return kda_recurrence_sequential(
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
