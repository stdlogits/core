"""Shared Bilinear Kimi Delta Attention (bKDA) kernels, decay gate, and exact WY recurrence.

Pure-PyTorch implementation of per-channel KDA decay (standard softplus or optional
lower-bounded sigmoid), exact sequential recurrence, exact parallel chunked WY recurrence,
query-independent WY precompute/query helpers, and signature-probed optional CUDA ``fla``
dispatch (``chunk_kda``, ``fused_recurrent_kda``, ``fused_kda_gate``).
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, cast

import torch
import torch.nn.functional as F

from ._device import is_functorch_or_forward_ad, solve_triangular_lower_unit, work_dtype
from .gdn_ops import _fn_params, _has_params, _resolve_gva_heads, gdn_tril_mask

KDA_WY_CHUNK_SIZE = 32
_KDA_GRAM_MAX_ELEMENTS = 8 * 1024 * 1024  # ~32 MiB in FP32

# --- Optional CUDA FLA KDA kernel discovery (lazy so `import sprout` stays pure-PyTorch) --------

_FLA_KDA_LOADED: bool = False
_fla_chunk_kda: Any = None
_fla_rec_kda: Any = None
_fla_fused_kda_gate: Any = None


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


def should_use_fla_kda(device: torch.device, seq_len: int, head_dim: int) -> bool:
    """Dispatch to FLA KDA on CUDA at shapes (T >= 16 or head_dim >= 32) where it beats pure PyTorch."""
    return (
        device.type == "cuda"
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
    if lower_bound is not None and lower_bound >= 0.0:
        raise ValueError(f"lower_bound must be < 0 when provided, got {lower_bound}")

    if (
        raw_f.device.type == "cuda"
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
                A_log.float(),
                dt_bias.reshape(-1).float(),
                lower_bound=lower_bound,
            )

    w_dt = work_dtype(raw_f.dtype)
    f_w = raw_f.to(w_dt)
    al_w = A_log.to(w_dt).view(1, 1, H_v, 1)
    dt_w = dt_bias.to(w_dt).view(1, 1, H_v, D_k)
    shifted = f_w + dt_w
    a_exp = torch.exp(al_w)
    if lower_bound is not None:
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
    for ``beta``/``b_logits``.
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
    T = q.shape[1]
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
        has_gate_in_kernel
        and raw_decay is not None
        and A_log is not None
        and dt_bias is not None
        and (lower_bound is None or has_lower_bound)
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
        st_in = initial_state.contiguous()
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
        kwargs["safe_gate"] = bool(safe_gate and lower_bound is not None)
    if has_lower_bound:
        kwargs["lower_bound"] = lower_bound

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

    if can_fuse_gate:
        assert raw_decay is not None and A_log is not None and dt_bias is not None
        kwargs["g"] = raw_decay.contiguous()
        kwargs["A_log"] = A_log.float()
        kwargs["dt_bias"] = dt_bias.reshape(-1).float()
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


# --- Exact sequential & parallel chunked WY recurrences -----------------------------------------


def _kda_chunk_gram(
    a: torch.Tensor,
    b: torch.Tensor,
    G: torch.Tensor,
    tril: torch.Tensor,
) -> torch.Tensor:
    """Compute ``M[n, t, r] = tril[t, r] * sum_d a[n, t, d] * exp(G[n, t, d] - G[n, r, d]) * b[n, r, d]``."""
    N, C, D = a.shape
    if N * C * C * D <= _KDA_GRAM_MAX_ELEMENTS:
        tril4 = tril[None, :, :, None]
        dec = ((G.unsqueeze(2) - G.unsqueeze(1)) * tril4).exp() * tril4
        return ((a.unsqueeze(2) * dec) * b.unsqueeze(1)).sum(dim=-1)

    t_blk = max(1, _KDA_GRAM_MAX_ELEMENTS // max(1, N * C * D))
    d_blk = max(1, _KDA_GRAM_MAX_ELEMENTS // max(1, N * t_blk * C))
    row_blocks: list[torch.Tensor] = []
    for t0 in range(0, C, t_blk):
        t1 = min(C, t0 + t_blk)
        tril_blk = tril[t0:t1, :][None, :, :, None]
        acc: torch.Tensor | None = None
        for d0 in range(0, D, d_blk):
            d1 = min(D, d0 + d_blk)
            gt = G[:, t0:t1, d0:d1].unsqueeze(2)
            gr = G[:, :, d0:d1].unsqueeze(1)
            dec = ((gt - gr) * tril_blk).exp() * tril_blk
            part = (
                (a[:, t0:t1, d0:d1].unsqueeze(2) * dec) * b[:, :, d0:d1].unsqueeze(1)
            ).sum(dim=-1)
            acc = part if acc is None else (acc + part)
        assert acc is not None
        row_blocks.append(acc)
    return row_blocks[0] if len(row_blocks) == 1 else torch.cat(row_blocks, dim=1)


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
            a1 = a_w.reshape(BH, D_k, 1)
            bk1 = (b_w.reshape(BH, 1, 1) * k1).transpose(1, 2)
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
        a1_g = a_w.reshape(B, H_k, rep, D_k, 1)
        b1_g = b_w.reshape(B, H_k, rep, 1, 1)
        bk1_g = (b1_g * k1_g).transpose(-2, -1)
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
        alphas = a_w.reshape(BH, T, D_k, 1).unbind(1)

        if initial_state is not None:
            st_in = initial_state.to(device=k_w.device, dtype=w_dt)
            state = st_in.reshape(BH, D_k, D_v).clone()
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
            kt = ks_g[t].unsqueeze(-2)  # [B, H_k, 1, 1, D_k]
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


def kda_wy_precompute(
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    decay_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    last_only: bool = False,
    chunk_size: int = KDA_WY_CHUNK_SIZE,
) -> list[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]
]:
    """Precompute query-independent WY chunk factors for repeated ``q_h`` / ``B_h`` evaluation.

    Supports native GVA (``k_h: [B, H_k, T, D_k]``, ``v_h: [B, H_v, T, D_v]``, ``H_v % H_k == 0``)
    and per-channel ``decay_h: [B, H_v, T, D_k]``.
    """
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
    rep = H_v // H_k
    BH = B * H_v
    w_dt = work_dtype(k_h.dtype)
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    g_w = decay_h.to(w_dt)
    b_w = beta_h.to(w_dt)

    state: torch.Tensor | None = (
        initial_state.to(device=k_w.device, dtype=w_dt).reshape(BH, D_k, D_v)
        if initial_state is not None
        else None
    )
    if state is not None and state.is_inference() and not torch.is_inference_mode_enabled():
        state = state.clone()

    chunks: list[
        tuple[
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
        kc_v = kc if rep == 1 else kc.repeat_interleave(rep, dim=1)
        kc3 = kc_v.reshape(BH, C, D_k)
        vc3 = v_w[:, :, start:end].reshape(BH, C, D_v)
        gc3 = g_w[:, :, start:end].reshape(BH, C, D_k)
        bc3 = b_w[:, :, start:end].reshape(BH, C)

        G3 = gc3.cumsum(dim=1)
        M3 = bc3.unsqueeze(-1) * _kda_chunk_gram(kc3, kc3, G3, tril)
        state_in = state
        if state_in is None:
            rhs3 = bc3.unsqueeze(-1) * vc3
            e_in: torch.Tensor | None = None
        else:
            e_in = G3.exp()
            rhs3 = bc3.unsqueeze(-1) * (vc3 - torch.bmm(e_in * kc3, state_in))

        U3 = solve_triangular_lower_unit(M3, rhs3)
        if not last_only or is_last:
            chunks.append(
                (
                    kc3.view(B, H_v, C, D_k),
                    U3.view(B, H_v, C, D_v),
                    G3.view(B, H_v, C, D_k),
                    None if state_in is None else state_in.view(B, H_v, D_k, D_v),
                    None if e_in is None else e_in.view(B, H_v, C, D_k),
                )
            )
        if not is_last:
            G_end3 = G3[:, -1:, :]
            end_decay3 = (G_end3 - G3).exp()
            state_write = torch.bmm((end_decay3 * kc3).transpose(-2, -1), U3)
            if state_in is None:
                state = state_write
            else:
                assert e_in is not None
                state = e_in[:, -1:, :].transpose(-2, -1) * state_in + state_write

    return chunks


def kda_wy_query(
    q_h: torch.Tensor,
    cache: list[
        tuple[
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
    """Evaluate exact bKDA output ``[B, Tq, H_v, D_v]`` for ``q_h`` using ``kda_wy_precompute``."""
    w_dt = cache[0][0].dtype
    q_w = q_h.to(w_dt)
    B, H_k = q_w.shape[0], q_w.shape[1]
    H_v = cache[0][1].shape[1]
    D_k = cache[0][0].shape[-1]
    D_v = cache[0][1].shape[-1]
    if H_v % H_k != 0:
        raise ValueError(
            f"For GVA, cached num_v_heads ({H_v}) must be divisible by q_h num_k_heads ({H_k})"
        )
    rep = H_v // H_k
    BH = B * H_v

    if last_only:
        kc, U, G, state_in, _ = cache[-1]
        C = kc.shape[2]
        qc_last = q_w[:, :, -1:]
        qc_v = qc_last if rep == 1 else qc_last.repeat_interleave(rep, dim=1)
        qc_last3 = qc_v.reshape(BH, 1, D_k)
        kc3 = kc.reshape(BH, C, D_k)
        U3 = U.reshape(BH, C, D_v)
        G3 = G.reshape(BH, C, D_k)
        dec_last = (G3[:, -1:, :] - G3).exp()  # [BH, C, D_k]
        a_last = torch.bmm(qc_last3, (dec_last * kc3).transpose(-2, -1))
        oc = torch.bmm(a_last, U3)
        if state_in is not None:
            e_last = G3[:, -1:, :].exp()
            oc = oc + torch.bmm(e_last * qc_last3, state_in.reshape(BH, D_k, D_v))
        return oc.view(B, H_v, 1, D_v).transpose(1, 2).to(q_h.dtype)

    chunks_out: list[torch.Tensor] = []
    pos = 0
    for kc, U, G, state_in, e_in in cache:
        C = kc.shape[2]
        tril = gdn_tril_mask(C, q_w.device, w_dt)
        qc = q_w[:, :, pos : pos + C]
        pos += C
        qc_v = qc if rep == 1 else qc.repeat_interleave(rep, dim=1)
        qc3 = qc_v.reshape(BH, C, D_k)
        kc3 = kc.reshape(BH, C, D_k)
        U3 = U.reshape(BH, C, D_v)
        G3 = G.reshape(BH, C, D_k)
        a3 = _kda_chunk_gram(qc3, kc3, G3, tril)
        oc3 = torch.bmm(a3, U3)
        if state_in is not None and e_in is not None:
            oc3 = oc3 + torch.bmm(
                e_in.reshape(BH, C, D_k) * qc3, state_in.reshape(BH, D_k, D_v)
            )
        chunks_out.append(oc3.view(B, H_v, C, D_v))
    out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact parallel chunked WY KDA recurrence (differentiable, numerically safe).

    Inputs use ``[B, H_k, T, D_k]`` for ``q_h`` / ``k_h``, ``[B, H_v, T, D_v]`` for ``v_h``,
    ``[B, H_v, T, D_k]`` for per-channel ``decay_h``, and ``[B, H_v, T]`` for ``beta_h``.
    """
    H_k, H_v, rep = _resolve_gva_heads(q_h, k_h, v_h)
    B, _, T, D_k = k_h.shape
    D_v = v_h.shape[-1]
    if decay_h.shape != (B, H_v, T, D_k):
        raise ValueError(
            f"decay_h must have shape {(B, H_v, T, D_k)}, got {tuple(decay_h.shape)}"
        )
    w_dt = work_dtype(k_h.dtype)
    q_w = q_h.to(w_dt)
    if scale != 1.0:
        q_w = q_w * scale
    k_w = k_h.to(w_dt)
    v_w = v_h.to(w_dt)
    g_w = decay_h.to(w_dt)
    b_w = beta_h.to(w_dt)
    BH = B * H_v

    state: torch.Tensor | None = (
        initial_state.to(device=k_w.device, dtype=w_dt).reshape(BH, D_k, D_v)
        if initial_state is not None
        else None
    )
    if state is not None and state.is_inference() and not torch.is_inference_mode_enabled():
        state = state.clone()

    chunks_out: list[torch.Tensor] = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        is_last = end == T
        tril = gdn_tril_mask(C, k_w.device, w_dt)

        kc = k_w[:, :, start:end]
        kc_v = kc if rep == 1 else kc.repeat_interleave(rep, dim=1)
        kc3 = kc_v.reshape(BH, C, D_k)
        vc3 = v_w[:, :, start:end].reshape(BH, C, D_v)
        gc3 = g_w[:, :, start:end].reshape(BH, C, D_k)
        bc3 = b_w[:, :, start:end].reshape(BH, C)

        G3 = gc3.cumsum(dim=1)
        M3 = bc3.unsqueeze(-1) * _kda_chunk_gram(kc3, kc3, G3, tril)
        e_c3: torch.Tensor | None = None
        if state is None:
            rhs3 = bc3.unsqueeze(-1) * vc3
        else:
            e_c3 = G3.exp()
            rhs3 = bc3.unsqueeze(-1) * (vc3 - torch.bmm(e_c3 * kc3, state))

        U3 = solve_triangular_lower_unit(M3, rhs3)

        if not last_only or is_last:
            if last_only:
                qc_last = q_w[:, :, -1:]
                qc_last_v = qc_last if rep == 1 else qc_last.repeat_interleave(rep, dim=1)
                qc_last3 = qc_last_v.reshape(BH, 1, D_k)
                dec_last = (G3[:, -1:, :] - G3).exp()
                a_last3 = torch.bmm(qc_last3, (dec_last * kc3).transpose(-2, -1))
                oc3 = torch.bmm(a_last3, U3)
                if state is not None:
                    assert e_c3 is not None
                    oc3 = oc3 + torch.bmm(e_c3[:, -1:, :] * qc_last3, state)
                chunks_out.append(oc3.view(B, H_v, 1, D_v))
            else:
                qc = q_w[:, :, start:end]
                qc_v = qc if rep == 1 else qc.repeat_interleave(rep, dim=1)
                qc3 = qc_v.reshape(BH, C, D_k)
                a3 = _kda_chunk_gram(qc3, kc3, G3, tril)
                oc3 = torch.bmm(a3, U3)
                if state is not None:
                    assert e_c3 is not None
                    oc3 = oc3 + torch.bmm(e_c3 * qc3, state)
                chunks_out.append(oc3.view(B, H_v, C, D_v))

        if not is_last or output_final_state:
            G_end3 = G3[:, -1:, :]
            end_decay3 = (G_end3 - G3).exp()
            state_write3 = torch.bmm((end_decay3 * kc3).transpose(-2, -1), U3)
            if state is None:
                state = state_write3
            else:
                assert e_c3 is not None
                state = e_c3[:, -1:, :].transpose(-2, -1) * state + state_write3

    out_h = chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)
    if not return_bhtd:
        out_h = out_h.transpose(1, 2)
    final_state = (
        state.reshape(B, H_v, D_k, D_v) if (output_final_state and state is not None) else None
    )
    return out_h.to(q_h.dtype), final_state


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
    _resolve_gva_heads(q_h, k_h, v_h)
    T, D = k_h.shape[2], k_h.shape[3]
    can_use_fla = (
        allow_fla
        and not last_only
        and k_h.dtype != torch.float64
        and not is_functorch_or_forward_ad(
            q_h, k_h, v_h, alpha_h, beta_h, decay_h, b_logits, raw_decay, initial_state
        )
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
