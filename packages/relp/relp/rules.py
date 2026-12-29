"""RelP derivative rules, activation/norm helpers, and autograd context manager for ``nn.Module`` stacks.

RelP (arXiv:2508.21258) replaces selected local derivatives while keeping forward values exact:
- **LN rule**: residual-stream norms hold their ``rsqrt`` constant (LayerNorm keeps its linear centring).
- **Identity rule**: activations ``act(g) = g * phi(g)`` linearize as ``phi(g) * dg``.
- **Half rule**: elementwise products of two feature factors pass ``beta = 0.5`` of each factor's change
  (SwiGLU ``act(g) * up``; DeltaNet ``norm(o) * silu(z)`` uses ``beta_o = 0.5, beta_z = 1.0`` in
  Jacobian/transport mode).

Mixing weights, sigmoid output gates, routers, and per-head/score norms (``q_norm``, ``k_norm``,
``v_norm``, DeltaNet L2 and output norms) keep their true derivative. Un-normed mixing/routing
controls read their input norm's true derivative (``scores_norm``).
"""

from __future__ import annotations

import contextlib
import inspect
import math
import sys
import threading
import types
import weakref
from collections.abc import Iterator
from typing import Any, Literal, NamedTuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.adapters import (
    _cat_qkv_cached,
    _first_attr,
    _resolve_config,
    decoder_stack,
    embed_norm,
    final_norm,
    get_layers,
    infer_act_name,
    module,
    parts,
    probe_norm_kind,
    probe_norm_offset,
    proj_bias,
    proj_weight,
)
from relp.spec import NormSpec

HALF_RULE_BETA: float = 0.5
_GELU_C: float = math.sqrt(2.0 / math.pi)
_INV_SQRT2: float = 0.5**0.5
_CHECKED_NORMS: weakref.WeakKeyDictionary[nn.Module, bool] = weakref.WeakKeyDictionary()
_CHECKED_NORMS_LOCK = threading.Lock()


def _is_forward_ad_active(*tensors: torch.Tensor | None) -> bool:
    """Whether forward-mode AD (``fwAD`` dual) or a ``torch.func``/functorch transform is active."""
    if torch.compiler.is_compiling():
        return False
    ft = cast(Any, torch._C)._functorch
    if ft.peek_interpreter_stack() is not None:
        return True
    for t in tensors:
        if t is None:
            continue
        if torch.autograd.forward_ad.unpack_dual(t)[1] is not None:
            return True
        if ft.is_gradtrackingtensor(t) or ft.is_batchedtensor(t):
            return True
    return False

Rules = Literal["relp", "standard"]
RULES: tuple[Rules, ...] = ("relp", "standard")

RELP_RULES: dict[str, bool | float] = {
    "ln_rule": True,
    "identity_rule": True,
    "half_rule": True,
    "half_rule_beta": HALF_RULE_BETA,
    "include_qk_norms": False,
    "scores_norm": True,
}


def is_centred(norm: nn.Module | NormSpec) -> bool:
    """Whether ``norm`` subtracts the last-dimension mean before scaling (LayerNorm vs RMSNorm)."""
    if isinstance(norm, NormSpec):
        return norm.centred
    return probe_norm_kind(norm)[0]


def norm_eps(norm: nn.Module | NormSpec) -> float:
    """Epsilon of an ``nn.Module`` norm or :class:`NormSpec`."""
    if isinstance(norm, NormSpec):
        return norm.eps
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", None)
    if eps is None:
        w = getattr(norm, "weight", None)
        dt = promote_work_dtype(w.dtype) if isinstance(w, torch.Tensor) and w.is_floating_point() else torch.float32
        return float(torch.finfo(dt).eps)
    return float(eps)


def norm_weight(norm: nn.Module | NormSpec) -> torch.Tensor | None:
    """Offset-adjusted scale of ``norm`` (``1 + w`` for zero-centred norms), or ``None`` if weightless."""
    if isinstance(norm, NormSpec):
        if norm.weight is None or norm.offset == 0.0:
            return norm.weight
        return norm.effective_weight(promote_work_dtype(norm.weight.dtype))
    w = getattr(norm, "weight", None)
    if not isinstance(w, torch.Tensor):
        return None
    offset = probe_norm_offset(norm)
    if offset == 0.0:
        return w
    work = promote_work_dtype(w.dtype)
    return w.to(work) + offset


def apply_act(act: str | nn.Module | Any, g: torch.Tensor) -> torch.Tensor:
    """Evaluate ``act(g)`` for ``silu``, ``gelu``, ``gelu_tanh``, or ``relu``."""
    kind = infer_act_name(act)
    if kind == "silu":
        return F.silu(g)
    if kind == "gelu_tanh":
        return 0.5 * g * (1.0 + torch.tanh(_GELU_C * (g + 0.044715 * g.pow(3))))
    if kind == "gelu":
        return 0.5 * g * (1.0 + torch.erf(g * _INV_SQRT2))
    if kind == "relu":
        return F.relu(g)
    raise ValueError(f"Unsupported activation {act!r}")


def act_factor(act: str | nn.Module | Any, g: torch.Tensor) -> torch.Tensor:
    """RelP identity-rule factor ``phi(g) = act(g) / g`` without dividing by zero."""
    kind = infer_act_name(act)
    if kind == "silu":
        return torch.sigmoid(g)
    if kind == "gelu_tanh":
        return 0.5 * (1.0 + torch.tanh(_GELU_C * (g + 0.044715 * g.pow(3))))
    if kind == "gelu":
        return 0.5 * (1.0 + torch.erf(g * _INV_SQRT2))
    if kind == "relu":
        return (g > 0).to(g.dtype)
    raise ValueError(f"RelP identity rule has no factor for {act!r}")


def act_derivative(act: str | nn.Module | Any, g: torch.Tensor) -> torch.Tensor:
    """Exact first derivative ``act'(g)`` for standard (non-RelP) rules."""
    kind = infer_act_name(act)
    if kind == "silu":
        s = torch.sigmoid(g)
        return s * (1.0 + g * (1.0 - s))
    if kind == "gelu_tanh":
        inner = _GELU_C * (g + 0.044715 * g.pow(3))
        t = torch.tanh(inner)
        return 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * _GELU_C * (1.0 + 3.0 * 0.044715 * g * g)
    if kind == "gelu":
        cdf = 0.5 * (1.0 + torch.erf(g * _INV_SQRT2))
        pdf = torch.exp(-0.5 * g * g) / math.sqrt(2.0 * math.pi)
        return cdf + g * pdf
    if kind == "relu":
        return (g > 0).to(g.dtype)
    raise ValueError(f"No derivative implemented for {act!r}")


def residual_norms(layer: nn.Module) -> list[nn.Module]:
    """Residual-stream norms of ``layer`` (which take the LN rule)."""
    p = parts(layer)
    return [cast(nn.Module, module(layer, n)) for n in p.norms]


ZERO_CENTRED: tuple[str, ...] = ("Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm")


def attention_module(layer: nn.Module) -> nn.Module | None:
    """Softmax attention submodule of ``layer`` (or ``None`` if DeltaNet or mixer-less)."""
    p = parts(layer)
    if p.mixer is None or p.deltanet:
        return None
    return cast(nn.Module, module(layer, p.mixer))


attention = attention_module


def mlp_act(mlp: nn.Module) -> Any:
    """Activation module/callable of a dense MLP (defaults to ``'silu'`` for gated MLPs without ``act_fn``)."""
    act = getattr(mlp, "act_fn", getattr(mlp, "act", None))
    if act is None and hasattr(mlp, "gate_proj"):
        return "silu"
    return act


def gate_proj(at: nn.Module) -> nn.Module | None:
    """Gated attention's separate gate projection (``attn_gate``, ``g_proj``, or ``gate_proj``), or ``None``."""
    cand = getattr(at, "attn_gate", getattr(at, "g_proj", getattr(at, "gate_proj", None)))
    return cand if isinstance(cand, nn.Module) else None


def gate_in_q(at: nn.Module) -> bool:
    """Whether ``q_proj`` packs both query and gate rows per head (Qwen3.5)."""
    q_proj = getattr(at, "q_proj", None)
    if not isinstance(q_proj, nn.Module):
        return False
    out_mod = next(
        (getattr(at, p) for p in ("o_proj", "out_proj", "dense", "c_proj") if getattr(at, p, None) is not None),
        None,
    )
    if not isinstance(out_mod, nn.Module):
        return False
    return int(proj_weight(q_proj).shape[0]) == 2 * int(proj_weight(out_mod).shape[1])


def is_gated(at: nn.Module) -> bool:
    """Whether attention applies a per-channel sigmoid output gate."""
    return gate_in_q(at) or gate_proj(at) is not None


class DeltaParts(NamedTuple):
    """Unpacked projections and controls of a Gated DeltaNet / bGDN / bKDA ``nn.Module``."""

    qkv: torch.Tensor
    z: torch.Tensor
    b: torch.Tensor
    a: torch.Tensor
    out: torch.Tensor
    norm: nn.Module | torch.Tensor | None
    beta: float
    gate_act: str = "silu"
    B: torch.Tensor | None = None
    vector_decay: bool = False
    decay_lower_bound: float | None = None


def delta_parts(la: nn.Module) -> DeltaParts:
    """Extract Gated DeltaNet / bKDA weights from fused (Qwen3.5) or separate (Olmo/Sprout) modules."""
    raw_B = getattr(la, "qk_bilinear", None)
    B: torch.Tensor | None
    if isinstance(raw_B, torch.Tensor):
        B = raw_B
    elif isinstance(raw_B, nn.ParameterList):
        B = torch.stack(tuple(raw_B), dim=0)
    else:
        B = None

    ga = str(getattr(la, "gate_act", "sigmoid" if hasattr(la, "output_norm") else "silu"))
    raw_lb = getattr(la, "decay_lower_bound", None)
    decay_lower_bound = None if raw_lb is None else float(raw_lb)
    if decay_lower_bound is not None and not (float("-inf") < decay_lower_bound < 0.0):
        raise ValueError(
            f"{type(la).__name__}: decay_lower_bound must be a finite negative float, got {decay_lower_bound}"
        )
    hv = int(_first_attr(la, "num_v_heads", "n_v_heads", "n_heads"))
    dk = int(_first_attr(la, "head_k_dim", "head_dim"))
    dt_bias = cast(torch.Tensor, getattr(la, "dt_bias"))
    if hasattr(la, "in_proj_qkv"):
        w_a = proj_weight(cast(nn.Module, la.in_proj_a))
        vector_decay = (
            int(w_a.shape[0]) == hv * dk
            and dt_bias.numel() == hv * dk
            and (dk > 1 or decay_lower_bound is not None)
        )
        return DeltaParts(
            qkv=proj_weight(cast(nn.Module, la.in_proj_qkv)),
            z=proj_weight(cast(nn.Module, la.in_proj_z)),
            b=proj_weight(cast(nn.Module, la.in_proj_b)),
            a=w_a,
            out=proj_weight(cast(nn.Module, la.out_proj)),
            norm=getattr(la, "norm", None),
            beta=2.0 if getattr(la, "allow_neg_eigval", False) else 1.0,
            gate_act=ga,
            B=B,
            vector_decay=vector_decay,
            decay_lower_bound=decay_lower_bound,
        )

    qw = proj_weight(cast(nn.Module, la.q_proj))
    kw = proj_weight(cast(nn.Module, la.k_proj))
    vw = proj_weight(cast(nn.Module, la.v_proj))
    qkv = _cat_qkv_cached(la, qw, kw, vw)

    has_f_proj = hasattr(la, "f_proj") and not hasattr(la, "a_proj")
    a_mod = cast(nn.Module, la.f_proj if has_f_proj else la.a_proj)
    w_a = proj_weight(a_mod)
    out_norm = getattr(la, "o_norm", getattr(la, "output_norm", None))
    beta = 2.0 if getattr(la, "allow_neg_eigval", hasattr(la, "output_norm")) else 1.0
    vector_decay = has_f_proj or (
        int(w_a.shape[0]) == hv * dk
        and dt_bias.numel() == hv * dk
        and (dk > 1 or decay_lower_bound is not None)
    )
    return DeltaParts(
        qkv=qkv,
        z=proj_weight(cast(nn.Module, la.g_proj)),
        b=proj_weight(cast(nn.Module, la.b_proj)),
        a=w_a,
        out=proj_weight(cast(nn.Module, la.o_proj)),
        norm=out_norm,
        beta=beta,
        gate_act=ga,
        B=B,
        vector_decay=vector_decay,
        decay_lower_bound=decay_lower_bound,
    )


def _check_norm(norm: nn.Module, ref: torch.Tensor) -> None:
    with _CHECKED_NORMS_LOCK:
        if _CHECKED_NORMS.get(norm):
            return
    if isinstance(norm, nn.LayerNorm):
        if len(norm.normalized_shape) != 1:
            raise ValueError("Only 1-D LayerNorms over the last dimension are supported")
        with _CHECKED_NORMS_LOCK:
            _CHECKED_NORMS[norm] = True
        return
    raw_w = getattr(norm, "weight", None)
    src = raw_w if isinstance(raw_w, torch.Tensor) else ref
    if src.device.type == "meta":
        return
    centred = is_centred(norm)
    w = norm_weight(norm)
    b = proj_bias(norm) if centred else None
    if w is None:
        ns = getattr(norm, "normalized_shape", None)
        if isinstance(ns, (tuple, list)) and len(ns) > 0:
            shape: tuple[int, ...] = (2, *(int(s) for s in ns))
        else:
            dim = getattr(norm, "dim", getattr(norm, "hidden_size", 8))
            shape = (2, int(dim))
    else:
        shape = (2, *tuple(w.shape)) if w.ndim >= 2 else (2, int(w.shape[0]))
    x = torch.randn(*shape, device=src.device, dtype=src.dtype)
    work = promote_work_dtype(src.dtype)
    with torch.no_grad():
        y = cast(torch.Tensor, norm.forward(x)).to(work)
        xf = x.to(work)
        if centred:
            xf = xf - xf.mean(-1, keepdim=True)
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps(norm))
        lin = xf * r if w is None else w.to(work) * xf * r
        if b is not None:
            lin = lin + b.to(work)
    if not torch.allclose(lin, y, rtol=2e-2, atol=2e-2):
        raise ValueError(f"{type(norm).__name__} is not a supported RMSNorm")
    with _CHECKED_NORMS_LOCK:
        _CHECKED_NORMS[norm] = True


def check_layer(layer: nn.Module) -> None:
    """Validate that a decoder layer's norms and activations are supported by RelP rules."""
    p = parts(layer)
    mlp = module(layer, "mlp")
    if isinstance(mlp, nn.Module):
        if p.sparse:
            ex = cast(nn.Module, getattr(mlp, "experts"))
            acts: list[Any] = [getattr(ex, "act_fn")]
            shared = getattr(mlp, "shared_expert", None)
            if isinstance(shared, nn.Module):
                acts.append(mlp_act(shared))
        else:
            acts = [mlp_act(mlp)]
        probe = torch.zeros(1)
        for act in acts:
            act_factor(act, probe)

    norms: list[nn.Module] = list(residual_norms(layer))
    if p.deltanet:
        la = cast(nn.Module, module(layer, p.mixer))
        act_str = getattr(la, "activation", "silu")
        if act_str != "silu":
            raise ValueError(f"DeltaNet activation {act_str!r} has no RelP rule")
        if hasattr(la, "conv1d") and getattr(la.conv1d, "bias", None) is not None:
            raise ValueError(f"{type(la).__name__}: DeltaNet conv1d bias is not supported")
        if hasattr(la, "q_conv"):
            for cname in ("q_conv", "k_conv", "v_conv"):
                if getattr(getattr(la, cname), "bias", None) is not None:
                    raise ValueError(f"{type(la).__name__}: DeltaNet {cname} bias is not supported")
        proj_names = (
            ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
            if hasattr(la, "in_proj_qkv")
            else ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "a_proj", "f_proj", "o_proj")
        )
        for pname in proj_names:
            pm = getattr(la, pname, None)
            if isinstance(pm, nn.Module) and proj_bias(pm) is not None:
                raise ValueError(f"{type(la).__name__}: DeltaNet {pname} bias is not supported")
        raw_lb = getattr(la, "decay_lower_bound", None)
        if raw_lb is not None and not (float("-inf") < float(raw_lb) < 0.0):
            raise ValueError(
                f"{type(la).__name__}: decay_lower_bound must be a finite negative float, got {raw_lb}"
            )
    elif p.mixer is not None:
        at = cast(nn.Module, module(layer, p.mixer))
        for n in ("q_norm", "k_norm", "v_norm"):
            cand = getattr(at, n, None)
            if isinstance(cand, nn.Module):
                norms.append(cand)

    ref = next(layer.parameters(), None)
    if ref is None:
        ref = next(layer.buffers(), None)
    ref_t = ref if ref is not None else torch.empty(0)
    for norm in norms:
        _check_norm(norm, ref_t)


# --------------------------------------------------------------- module-level RelP patches

def _half_inline(a: torch.Tensor, b: torch.Tensor, beta_a: float = HALF_RULE_BETA, beta_b: float = HALF_RULE_BETA) -> torch.Tensor:
    da, db = a - a.detach(), b - b.detach()
    return (a * b).detach() + beta_a * (da * b.detach()) + beta_b * (a.detach() * db)


def _silu_id_inline(x: torch.Tensor) -> torch.Tensor:
    lin = x * torch.sigmoid(x).detach()
    return F.silu(x).detach() + (lin - lin.detach())


def _hf_helper(mod: nn.Module, name: str) -> Any:
    return getattr(sys.modules.get(type(mod).__module__), name, None)


def _norm_patch_with_primal(self: Any, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    work = promote_work_dtype(x.dtype)
    xf = x.to(work)
    if is_centred(self):
        xf = xf - xf.mean(-1, keepdim=True)
    scale = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps(self)).detach()
    w = norm_weight(self)
    lin = xf * scale if w is None else w.to(work) * xf * scale
    b = proj_bias(self)
    if b is not None:
        lin = lin + b.to(work)
    lin = lin.to(y.dtype)
    return y.detach() + (lin - lin.detach())


def _norm_patch(self: Any, x: torch.Tensor) -> torch.Tensor:
    y = cast(torch.Tensor, self._rules_orig_forward(x))
    return _norm_patch_with_primal(self, x, y)


def _scores_norm_patch(self: Any, x: torch.Tensor) -> torch.Tensor:
    y = cast(torch.Tensor, self._rules_orig_forward(x))
    self.__dict__["_scores_in"] = y
    return _norm_patch_with_primal(self, x, y)


def _qkv_scores_patch(self: Any, x: torch.Tensor) -> torch.Tensor:
    scores_in = cast(torch.Tensor, self._scores_norm._scores_in)
    q_uses = bool(getattr(self, "_q_uses_scores", True))
    k_uses = bool(getattr(self, "_k_uses_scores", True))
    w, b = proj_weight(self), proj_bias(self)
    q = F.linear(scores_in, w, b)
    v = cast(torch.Tensor, self._rules_orig_forward(x))
    if getattr(self, "_qkv_layout", "interleaved") == "chunked":
        qq_s, kk_s, _ = q.chunk(3, dim=-1)
        qq_x, kk_x, vv = v.chunk(3, dim=-1)
        return torch.cat((qq_s if q_uses else qq_x, kk_s if k_uses else kk_x, vv), dim=-1)
    shape = (*x.shape[:-1], int(self._heads), 3, -1)
    qv = q.view(shape)
    vv = v.view(shape)
    q_sl = qv[..., 0:1, :] if q_uses else vv[..., 0:1, :]
    k_sl = qv[..., 1:2, :] if k_uses else vv[..., 1:2, :]
    return torch.cat((q_sl, k_sl, vv[..., 2:3, :]), dim=-2).view(v.shape)


def _proj_scores_patch(self: Any, x: torch.Tensor) -> torch.Tensor:
    return cast(torch.Tensor, self._rules_orig_forward(self._scores_norm._scores_in))


def _dense_mlp_patch(self: Any, x: torch.Tensor) -> torch.Tensor:
    act = mlp_act(self)
    g_mod = getattr(self, "c_fc", getattr(self, "dense_h_to_4h", None))
    d_mod = getattr(self, "c_proj", getattr(self, "dense_4h_to_h", None))
    assert callable(g_mod) and callable(d_mod)
    g = cast(torch.Tensor, g_mod(x))
    work = promote_work_dtype(g.dtype)
    gf = g.to(work)
    lin = (gf * act_factor(act, gf).detach()).to(g.dtype)
    a_primal = cast(torch.Tensor, act(g)) if callable(act) else apply_act(act, gf).to(g.dtype)
    out_act = a_primal.detach() + (lin - lin.detach())
    return cast(torch.Tensor, d_mod(out_act))


def _gated_mlp_patch(self: Any, x: torch.Tensor) -> torch.Tensor:
    act = mlp_act(self)
    g = cast(torch.Tensor, self.gate_proj(x))
    u = cast(torch.Tensor, self.up_proj(x))
    work = promote_work_dtype(g.dtype)
    gf = g.to(work)
    a_val = cast(torch.Tensor, act(g)) if callable(act) else apply_act(act, gf).to(g.dtype)
    a_lin = (gf * act_factor(act, gf).detach()).to(g.dtype)
    da = a_lin - a_lin.detach()
    du = u - u.detach()
    prod = (a_val * u).detach() + HALF_RULE_BETA * (da * u.detach() + a_val.detach() * du)
    return cast(torch.Tensor, self.down_proj(prod))


def _eager_attn_inline(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    *,
    is_causal: bool = True,
    softcap: float | None = None,
    sliding_window: int | None = None,
    pos_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = promote_work_dtype(q.dtype)
    g = q.shape[1] // k.shape[1]
    if g > 1:
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
    scores = torch.matmul(q.to(work), k.to(work).transpose(2, 3)) * scaling
    T, kv_len = q.shape[2], k.shape[2]
    if softcap is not None:
        scores = softcap * torch.tanh(scores / softcap)
    if pos_bias is not None:
        pb = pos_bias.to(device=scores.device, dtype=work)
        if pb.ndim == 3:
            pb = pb.unsqueeze(0)
        scores = scores + pb[:, :, :T, :kv_len]
    if attention_mask is not None:
        m = attention_mask[:, :, :, :kv_len]
        scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m.to(work)
    elif is_causal or sliding_window is not None:
        q_pos = torch.arange(kv_len - T, kv_len, device=scores.device)[:, None]
        k_pos = torch.arange(kv_len, device=scores.device)[None]
        if is_causal and T > 1:
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        if sliding_window is not None:
            scores = scores.masked_fill(k_pos <= q_pos - sliding_window, float("-inf"))
    w = torch.softmax(scores, dim=-1)
    return torch.matmul(w, v.to(work)).to(q.dtype).transpose(1, 2).contiguous(), w


def _delta_rule_inline(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    lower_bound: float | None = None,
) -> torch.Tensor:
    work = promote_work_dtype(q.dtype)
    qf = q.to(work) * scale
    kf, vf, gf, bf = k.to(work), v.to(work), g.to(work), beta.to(work)
    B, T, Hv, dk = qf.shape
    dv = vf.shape[-1]
    if T == 0:
        return vf.new_zeros(B, 0, Hv, dv)
    if T > 16 and not _is_forward_ad_active(qf, kf, vf, gf, bf):
        from relp.ops import _ChunkedDeltaRuleFn

        o_h = cast(
            torch.Tensor,
            _ChunkedDeltaRuleFn.apply(
                qf.transpose(1, 2),
                kf.transpose(1, 2),
                vf.transpose(1, 2),
                gf.transpose(1, 2),
                bf.transpose(1, 2),
                lower_bound,
            ),
        )
        return o_h.transpose(1, 2)
    state = qf.new_zeros(B, Hv, dk, dv)
    outs: list[torch.Tensor] = []
    vec = gf.ndim == 4
    for t in range(T):
        decay_t = gf[:, t].exp()[..., None] if vec else gf[:, t].exp()[:, :, None, None]
        state = state * decay_t
        k_t, v_t, q_t = kf[:, t], vf[:, t], qf[:, t]
        res = v_t - torch.einsum("bhkv,bhk->bhv", state, k_t)
        state = state + torch.einsum("bhk,bhv->bhkv", bf[:, t, :, None] * k_t, res)
        outs.append(torch.einsum("bhk,bhkv->bhv", q_t, state))
    return torch.stack(outs, dim=1)


def _gated_attn_patch(
    self: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None] | torch.Tensor:
    apply_rope = _hf_helper(self, "apply_rotary_pos_emb")
    eager_fn = _hf_helper(self, "eager_attention_forward")
    work = promote_work_dtype(hidden_states.dtype)
    shape = hidden_states.shape[:-1]
    scores_in = cast(torch.Tensor, self._scores_norm._scores_in) if hasattr(self, "_scores_norm") else hidden_states
    qn = getattr(self, "q_norm", None)
    kn = getattr(self, "k_norm", None)
    q_in = scores_in if qn is None else hidden_states
    k_in = scores_in if kn is None else hidden_states
    hd = int(self.head_dim)
    scaling = float(getattr(self, "scaling", hd**-0.5))
    is_causal = bool(getattr(self, "is_causal", getattr(self, "causal", True)))
    gate: torch.Tensor | None = None
    if gate_in_q(self):
        q_raw = self.q_proj(q_in).view(*shape, -1, hd * 2)
        q = q_raw[..., :hd]
        g_raw = q_raw if scores_in is q_in else self.q_proj(scores_in).view(*shape, -1, hd * 2)
        gate = g_raw[..., hd:].reshape(*shape, -1)
    else:
        gp = gate_proj(self)
        q = self.q_proj(q_in)
        if gp is not None:
            gate = gp(scores_in)
    k_raw = self.k_proj(k_in)
    v_proj = getattr(self, "v_proj", None)
    if v_proj is None:
        v_raw = k_raw if k_in is hidden_states else self.k_proj(hidden_states)
    else:
        v_raw = v_proj(hidden_states)
    k = k_raw
    ks = int(getattr(self, "key_shift_dims", 0))
    if ks > 0:
        kh = k.reshape(*shape, -1, hd)
        if kh.shape[-3] > 1:
            shifted = F.pad(kh[..., :-1, :, :ks], (0, 0, 0, 0, 1, 0))
        else:
            shifted = torch.zeros_like(kh[..., :ks])
        k = torch.cat((shifted, kh[..., ks:]), dim=-1).reshape_as(k)
    if getattr(self, "qk_silu", False):
        q = _silu_id_inline(q.to(work)).to(q.dtype)
        k = _silu_id_inline(k.to(work)).to(k.dtype)
    heads = (*shape, -1, hd)

    def _apply_qk_norm(norm: nn.Module | None, t: torch.Tensor) -> torch.Tensor:
        if norm is None:
            return t.reshape(heads)
        w = getattr(norm, "weight", None)
        if w is None or w.ndim >= 2 or w.numel() == hd:
            return cast(torch.Tensor, norm(t.reshape(heads)))
        return cast(torch.Tensor, norm(t.reshape(*shape, -1))).view(heads)

    q = _apply_qk_norm(qn, q)
    k = _apply_qk_norm(kn, k)
    v = _apply_qk_norm(getattr(self, "v_norm", None), v_raw)
    raw_B = getattr(self, "qk_bilinear", None)
    B_mat = torch.stack(tuple(raw_B), dim=0) if isinstance(raw_B, nn.ParameterList) else raw_B
    if isinstance(B_mat, torch.Tensor):
        q = torch.einsum("bthd,hde->bthe", q.to(work), B_mat.to(work)).to(q.dtype)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if position_embeddings is not None:
        if apply_rope is not None:
            q, k = apply_rope(q, k, *position_embeddings)
        else:
            cos, sin = position_embeddings
            cos = cos.to(device=q.device, dtype=q.dtype)
            sin = sin.to(device=q.device, dtype=q.dtype)
            if cos.ndim == 3:
                cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            elif cos.ndim == 2:
                cos, sin = cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
            rd = int(cos.shape[-1])
            if rd > 0:
                def _rot(x: torch.Tensor) -> torch.Tensor:
                    half = x.shape[-1] // 2
                    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

                if rd == q.shape[-1]:
                    q = q * cos + _rot(q) * sin
                    k = k * cos + _rot(k) * sin
                else:
                    q = torch.cat((q[..., :rd] * cos + _rot(q[..., :rd]) * sin, q[..., rd:]), dim=-1)
                    k = torch.cat((k[..., :rd] * cos + _rot(k[..., :rd]) * sin, k[..., rd:]), dim=-1)
    cfg = getattr(self, "config", None)
    if hasattr(self, "sliding_window"):
        sw_raw = getattr(self, "sliding_window")
    elif cfg is not None and getattr(cfg, "use_sliding_window", True) is False:
        sw_raw = None
    else:
        sw_raw = getattr(cfg, "sliding_window", None) if cfg is not None else None
    sliding_window = None if sw_raw is None else int(sw_raw)
    pb_raw = getattr(self, "pos_bias", None)
    pos_bias = pb_raw if isinstance(pb_raw, torch.Tensor) else None
    sc_raw = (
        getattr(self, "attn_logit_softcapping")
        if hasattr(self, "attn_logit_softcapping")
        else getattr(cfg, "attn_logit_softcapping", None)
    )
    softcap = None if (sc_raw is None or float(sc_raw) == 0.0) else float(sc_raw)
    if (
        eager_fn is not None
        and work == torch.float32
        and pos_bias is None
        and softcap is None
        and (attention_mask is not None or (not is_causal and sliding_window is None) or q.shape[2] <= 1)
    ):
        o, _ = eager_fn(self, q, k, v, attention_mask, scaling=scaling)
    else:
        o, _ = _eager_attn_inline(
            q,
            k,
            v,
            attention_mask,
            scaling,
            is_causal=is_causal,
            softcap=softcap,
            sliding_window=sliding_window,
            pos_bias=pos_bias,
        )
    o = o.reshape(*shape, -1)
    y = o if gate is None else (o * torch.sigmoid(gate.to(work)).to(o.dtype))
    if y.dtype != hidden_states.dtype:
        y = y.to(hidden_states.dtype)
    out_proj = getattr(
        self, "o_proj", getattr(self, "out_proj", getattr(self, "dense", getattr(self, "c_proj", None)))
    )
    assert callable(out_proj)
    out = cast(torch.Tensor, out_proj(y))
    if kwargs.get("last_only", False):
        out = out[:, -1:]
    return (out, None) if getattr(self, "_returns_tuple", True) else out


def _delta_patch(
    self: Any,
    hidden_states: torch.Tensor,
    cache_params: Any = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    chunk_fn = _hf_helper(self, "torch_chunk_gated_delta_rule")
    work = promote_work_dtype(hidden_states.dtype)
    B, T, _ = hidden_states.shape
    w = delta_parts(self)
    if T == 0:
        return hidden_states.new_zeros((B, 0, int(w.out.shape[0])))
    if hasattr(self, "conv1d"):
        conv_w = cast(torch.Tensor, self.conv1d.weight)
        K = int(conv_w.shape[-1])
        conv_dim = int(conv_w.shape[0])
    else:
        conv_w = torch.cat((self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0)
        K = int(conv_w.shape[-1])
        conv_dim = int(conv_w.shape[0])

    mixed = F.linear(hidden_states, w.qkv).transpose(1, 2)
    conv_out = F.conv1d(F.pad(mixed, (K - 1, 0)), conv_w.to(mixed.dtype), groups=conv_dim)
    mixed = _silu_id_inline(conv_out.to(work)).to(hidden_states.dtype).transpose(1, 2)
    hk = int(_first_attr(self, "num_k_heads", "n_heads"))
    hv = int(_first_attr(self, "num_v_heads", "n_v_heads", "n_heads"))
    dk = int(_first_attr(self, "head_k_dim", "head_dim"))
    dv = int(_first_attr(self, "head_v_dim", "v_head_dim", "head_dim"))
    q, k, v = torch.split(mixed, [hk * dk, hk * dk, hv * dv], dim=-1)
    q, k = q.reshape(B, T, hk, dk), k.reshape(B, T, hk, dk)
    v = v.reshape(B, T, hv, dv)
    scores_in = cast(torch.Tensor, self._scores_norm._scores_in) if hasattr(self, "_scores_norm") else hidden_states
    z = F.linear(scores_in if w.gate_act == "sigmoid" else hidden_states, w.z).reshape(B, T, hv, dv)
    beta = w.beta * torch.sigmoid(F.linear(scores_in, w.b).to(work))
    a_raw = F.linear(scores_in, w.a).to(work)
    if w.vector_decay:
        a_raw_4d = a_raw.view(B, T, hv, dk)
        a_exp = self.A_log.to(work).reshape(hv, 1).exp()
        dt_b = self.dt_bias.to(work).reshape(hv, dk)
        if w.decay_lower_bound is None:
            g = -a_exp * F.softplus(a_raw_4d + dt_b)
        else:
            g = w.decay_lower_bound * torch.sigmoid(a_exp * (a_raw_4d + dt_b))
    else:
        a_exp = self.A_log.to(work).exp()
        dt_b = self.dt_bias.to(work)
        if w.decay_lower_bound is None:
            g = -a_exp * F.softplus(a_raw + dt_b)
        else:
            g = w.decay_lower_bound * torch.sigmoid(a_exp * (a_raw + dt_b))
    rep = hv // hk
    eps = float(getattr(self, "eps", getattr(getattr(self, "config", None), "rms_norm_eps", 1e-6)))
    if w.vector_decay or w.B is not None or chunk_fn is None or work == torch.float64:
        q = q.to(work) * torch.rsqrt(q.to(work).pow(2).sum(-1, keepdim=True) + eps)
        k = k.to(work) * torch.rsqrt(k.to(work).pow(2).sum(-1, keepdim=True) + eps)
        if w.B is not None:
            q = torch.einsum("bthd,hde->bthe", q, w.B.to(work))
        q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
        if not w.vector_decay and chunk_fn is not None and work == torch.float32:
            o, _ = chunk_fn(q, k, v.to(work), g=g, beta=beta, use_qk_l2norm_in_kernel=False)
        else:
            o = _delta_rule_inline(q, k, v, g, beta, dk**-0.5, lower_bound=w.decay_lower_bound)
    else:
        q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
        o, _ = chunk_fn(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    o = o.to(work)
    if isinstance(w.norm, nn.Module):
        o_eps = norm_eps(w.norm)
        o_w = norm_weight(w.norm)
    elif isinstance(w.norm, torch.Tensor):
        o_eps = eps
        o_w = w.norm
    else:
        o_eps = eps
        o_w = None
    r = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + o_eps)
    on = o * r if o_w is None else o_w.to(work) * o * r
    if w.gate_act == "sigmoid":
        y = on * torch.sigmoid(z.to(work))
    else:
        sz = _silu_id_inline(z.to(work))
        y = _half_inline(on, sz, beta_a=HALF_RULE_BETA, beta_b=1.0)
    out = F.linear(y.reshape(B, T, -1).to(hidden_states.dtype), w.out)
    return out[:, -1:] if kwargs.get("last_only", False) else out


def _moe_patch(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    B, T, D = hidden_states.shape
    BT = B * T
    x = hidden_states.reshape(BT, D)
    scores_in = cast(torch.Tensor, self._scores_norm._scores_in) if hasattr(self, "_scores_norm") else hidden_states
    xs = scores_in.reshape(BT, D)
    _, w, idx = self.gate(xs)
    ex = self.experts
    act = ex.act_fn
    work = promote_work_dtype(x.dtype)
    if BT == 0:
        out = torch.zeros_like(x)
    else:
        from relp.ops import _GroupedLinearWorkFn, _grouped_mm_compatible

        E = int(ex.gate_up_proj.shape[0])
        k = int(idx.shape[-1])
        flat_idx = idx.reshape(-1)
        order = torch.argsort(flat_idx, stable=True)
        pos_ord = order // k
        x_ord = x.index_select(0, pos_ord)
        w_ord = w.reshape(-1).index_select(0, order).to(x.dtype)
        if (
            not _is_forward_ad_active(x_ord, w_ord, ex.gate_up_proj, ex.down_proj)
            and ex.gate_up_proj.dtype == x.dtype
            and ex.down_proj.dtype == x.dtype
            and _grouped_mm_compatible(x, ex.gate_up_proj, ex.down_proj)
        ):
            offs = torch.zeros(E, device=flat_idx.device, dtype=torch.int32)
            offs.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))
            offs = offs.cumsum(0, dtype=torch.int32)
            gu = cast(torch.Tensor, _GroupedLinearWorkFn.apply(x_ord, ex.gate_up_proj, offs, work))
            gate, up = gu.chunk(2, dim=-1)
            act_lin = gate * act_factor(act, gate).detach()
            a_primal = cast(torch.Tensor, act(gate)) if callable(act) else apply_act(act, gate)
            a_val = a_primal.detach() + (act_lin - act_lin.detach())
            h = _half_inline(a_val, up)
            eo = cast(torch.Tensor, _GroupedLinearWorkFn.apply(h, ex.down_proj, offs, x.dtype))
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
                gu_parts.append(F.linear(x_ord[start:end], ex.gate_up_proj[e]))
                active.append((e, start, end))
                start = end
            gate, up = torch.cat(gu_parts, dim=0).chunk(2, dim=-1)
            gf = gate.to(work)
            act_lin = (gf * act_factor(act, gf).detach()).to(gate.dtype)
            a_primal = cast(torch.Tensor, act(gate)) if callable(act) else apply_act(act, gf).to(gate.dtype)
            a_val = a_primal.detach() + (act_lin - act_lin.detach())
            h = _half_inline(a_val, up)
            eo_parts = [F.linear(h[s:e_end], ex.down_proj[e]) for e, s, e_end in active]
            eo_all = torch.cat(eo_parts, dim=0)
            out = eo_all.new_zeros((BT, D)).index_add(0, pos_ord, eo_all * w_ord[:, None])
    shared = getattr(self, "shared_expert", None)
    if isinstance(shared, nn.Module):
        sh_out = cast(torch.Tensor, shared(x))
        sh_gate = getattr(self, "shared_expert_gate", None)
        if isinstance(sh_gate, nn.Module):
            sh_out = torch.sigmoid(cast(torch.Tensor, sh_gate(xs)).to(work)).to(sh_out.dtype) * sh_out
        out = out + sh_out
    return out.view(B, T, D)


@contextlib.contextmanager
def relp_rules(
    model: nn.Module,
    *,
    rules: Rules = "relp",
    patch_final_norm: bool = False,
) -> Iterator[None]:
    """Context manager applying ``rules`` (``"relp"`` or ``"standard"``) to a decoder stack.

    When ``patch_final_norm=True``, also applies the LN rule to the stack's ``final_norm`` and
    ``embed_norm`` (when present) for end-to-end logit RelP; defaults to ``False`` to preserve
    pre-final-norm residual parity.
    """
    if rules not in RULES:
        raise ValueError(f"rules must be one of {RULES}, got {rules!r}")
    if rules == "standard":
        yield
        return

    stack = decoder_stack(model)
    cfg = _resolve_config(model, stack)
    layers = get_layers(model)
    patched_map: dict[int, tuple[nn.Module, Any]] = {}
    staged_attrs: dict[int, tuple[nn.Module, dict[str, Any]]] = {}

    def _stage_patch(mod: nn.Module, fn: Any) -> None:
        mid = id(mod)
        prev = patched_map.get(mid)
        if prev is not None and prev[1] is _scores_norm_patch and fn is _norm_patch:
            return
        patched_map[mid] = (mod, fn)

    def _stage_attr(mod: nn.Module, name: str, value: Any) -> None:
        mid = id(mod)
        entry = staged_attrs.get(mid)
        if entry is None:
            staged_attrs[mid] = (mod, {name: value})
        else:
            entry[1][name] = value

    for layer in layers:
        check_layer(layer)
        p = parts(layer)
        for norm in residual_norms(layer):
            _stage_patch(norm, _norm_patch)
        if p.deltanet:
            la = cast(nn.Module, module(layer, p.mixer))
            n1 = cast(nn.Module | None, module(layer, p.n1))
            if n1 is not None:
                _stage_patch(n1, _scores_norm_patch)
                _stage_attr(la, "_scores_norm", n1)
            _stage_patch(la, _delta_patch)
        elif p.mixer is not None:
            at = cast(nn.Module, module(layer, p.mixer))
            use_attn_patch = (
                is_gated(at)
                or bool(getattr(at, "qk_silu", False))
                or (
                    getattr(at, "v_proj", None) is None
                    and getattr(at, "k_norm", None) is None
                    and hasattr(at, "k_proj")
                )
            )
            if use_attn_patch:
                n1 = cast(nn.Module | None, module(layer, p.n1))
                need_scores = (
                    is_gated(at)
                    or getattr(at, "q_norm", None) is None
                    or getattr(at, "k_norm", None) is None
                )
                if n1 is not None and need_scores:
                    _stage_patch(n1, _scores_norm_patch)
                    _stage_attr(at, "_scores_norm", n1)
                sig_params = inspect.signature(at.forward).parameters
                _stage_attr(at, "_returns_tuple", "attention_mask" in sig_params or "past_key_values" in sig_params)
                _stage_patch(at, _gated_attn_patch)
            elif getattr(at, "q_norm", None) is None or getattr(at, "k_norm", None) is None:
                n1 = cast(nn.Module | None, module(layer, p.n1))
                if n1 is not None:
                    _stage_patch(n1, _scores_norm_patch)
                    fused = getattr(at, "query_key_value", getattr(at, "c_attn", None))
                    if isinstance(fused, nn.Module):
                        _stage_attr(fused, "_scores_norm", n1)
                        _stage_attr(fused, "_qkv_layout", "chunked" if hasattr(at, "c_attn") else "interleaved")
                        _stage_attr(fused, "_q_uses_scores", getattr(at, "q_norm", None) is None)
                        _stage_attr(fused, "_k_uses_scores", getattr(at, "k_norm", None) is None)
                        out_mod = cast(nn.Module, module(layer, p.out))
                        hd_raw = getattr(at, "head_dim", getattr(at, "head_size", None))
                        if hd_raw is None:
                            at_cfg = getattr(at, "config", None) or cfg
                            num_heads_attr = getattr(
                                at,
                                "num_heads",
                                getattr(
                                    at,
                                    "num_attention_heads",
                                    getattr(at, "n_heads", getattr(at_cfg, "num_attention_heads", None)),
                                ),
                            )
                            if num_heads_attr is None:
                                raise ValueError(f"{type(at).__name__}: cannot infer head_dim for fused QKV scores_norm")
                            hd = int(proj_weight(out_mod).shape[1]) // int(num_heads_attr)
                        else:
                            hd = int(hd_raw)
                        _stage_attr(fused, "_heads", int(proj_weight(out_mod).shape[1]) // hd)
                        _stage_patch(fused, _qkv_scores_patch)
                    else:
                        if getattr(at, "q_norm", None) is None and hasattr(at, "q_proj"):
                            qp = cast(nn.Module, getattr(at, "q_proj"))
                            _stage_attr(qp, "_scores_norm", n1)
                            _stage_patch(qp, _proj_scores_patch)
                        if getattr(at, "k_norm", None) is None and hasattr(at, "k_proj"):
                            kp = cast(nn.Module, getattr(at, "k_proj"))
                            _stage_attr(kp, "_scores_norm", n1)
                            _stage_patch(kp, _proj_scores_patch)

        mlp = module(layer, "mlp")
        if isinstance(mlp, nn.Module):
            if p.sparse:
                n2 = cast(nn.Module | None, module(layer, p.n2))
                if n2 is not None:
                    _stage_patch(n2, _scores_norm_patch)
                    _stage_attr(mlp, "_scores_norm", n2)
                _stage_patch(mlp, _moe_patch)
                shared = getattr(mlp, "shared_expert", None)
                if isinstance(shared, nn.Module):
                    _stage_patch(shared, _gated_mlp_patch if hasattr(shared, "gate_proj") else _dense_mlp_patch)
            else:
                _stage_patch(mlp, _gated_mlp_patch if hasattr(mlp, "gate_proj") else _dense_mlp_patch)

    if patch_final_norm:
        ref = next(model.parameters(), None)
        for extra_norm in (embed_norm(stack), final_norm(stack)):
            if extra_norm is not None:
                if ref is not None:
                    _check_norm(extra_norm, ref)
                _stage_patch(extra_norm, _norm_patch)

    patched = list(patched_map.values())
    for mod, _ in patched:
        if "forward" in mod.__dict__:
            raise ValueError(f"{type(mod).__name__} already has an instance-level forward")

    applied_attrs: list[tuple[nn.Module, list[str]]] = []
    applied_forwards: list[nn.Module] = []
    try:
        for mod, attrs in staged_attrs.values():
            keys: list[str] = []
            applied_attrs.append((mod, keys))
            for k, v in attrs.items():
                mod.__dict__[k] = v
                keys.append(k)
        for mod, fn in patched:
            orig_forward = mod.forward
            applied_forwards.append(mod)
            mod.__dict__["_rules_orig_forward"] = orig_forward
            mod.__dict__["forward"] = types.MethodType(fn, mod)
        yield
    finally:
        for mod in reversed(applied_forwards):
            mod.__dict__.pop("forward", None)
            mod.__dict__.pop("_rules_orig_forward", None)
            mod.__dict__.pop("_scores_in", None)
        for mod, keys in reversed(applied_attrs):
            for k in keys:
                mod.__dict__.pop(k, None)


norm_patch = _norm_patch


__all__ = [
    "DeltaParts",
    "HALF_RULE_BETA",
    "RELP_RULES",
    "RULES",
    "Rules",
    "ZERO_CENTRED",
    "act_derivative",
    "act_factor",
    "apply_act",
    "attention",
    "attention_module",
    "check_layer",
    "delta_parts",
    "gate_in_q",
    "gate_proj",
    "is_centred",
    "is_gated",
    "mlp_act",
    "norm_eps",
    "norm_patch",
    "norm_weight",
    "relp_rules",
    "residual_norms",
]
