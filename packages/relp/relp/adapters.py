"""Structural decoder-layer anatomy and zero-copy ``from_module(model) -> StackSpec`` adapters.

Duck-typed over ``nn.Module`` trees with zero top-level ``transformers`` imports. Supports:
- pre-norm (Llama, Qwen3/3.5, Mistral, GPT-2 ``ln_1``/``ln_2``),
- sandwich (Gemma 2/3/4, Olmicro, with ``layer_scalar`` and weightless ``v_norm``),
- outputs-only (OLMo 2/3, Olmo Hybrid attention layers),
- parallel residual + LayerNorm (GPT-NeoX / Pythia),
- GPT-2 ``Conv1D`` projections and chunked ``c_attn``,
- Gemma 2 ``attn_logit_softcapping`` & zero-centred ``1 + w`` RMSNorms (detected structurally via
  cached probing, covering Gemma 2/3, Qwen3.5, and any custom ``1 + w`` norm automatically),
- Qwen3.5 / Olmo Hybrid / Sprout Gated DeltaNet & bGDN,
- sparse MoE with optional shared expert & shared sigmoid gate,
- Daughter (``key_shift_dims``, ``pos_bias``),
- Sprout (bTGA, bGDN, BAR routers / cells / gains, optional ``mixer=None`` or ``mlp=None``).
"""

from __future__ import annotations

import inspect
import math
import threading
import weakref
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn

from relp._device import promote_work_dtype
from relp.spec import (
    AttentionSpec,
    BlockSpec,
    DeltaGateAct,
    DeltaNetSpec,
    DenseMLPSpec,
    MoESpec,
    NormSpec,
    QKVLayout,
    RotaryFn,
    RouterSpec,
    StackSpec,
)

_MATCH_RTOL = 3e-2
_NORM_KIND_CACHE: weakref.WeakKeyDictionary[nn.Module, tuple[bool, float]] = weakref.WeakKeyDictionary()
_NORM_KIND_LOCK = threading.Lock()
_EMBED_SCALE_CACHE: weakref.WeakKeyDictionary[nn.Module, float] = weakref.WeakKeyDictionary()
_EMBED_SCALE_LOCK = threading.Lock()
_META_ZERO_CENTRED = frozenset({
    "GemmaRMSNorm",
    "Gemma2RMSNorm",
    "Gemma3RMSNorm",
    "Qwen3_5RMSNorm",
    "Qwen3_5MoeRMSNorm",
})
_LAYER_ATTR_PATHS: tuple[tuple[str, ...], ...] = (
    ("layers",),
    ("h",),
    ("blocks",),
    ("model", "layers"),
    ("model", "language_model", "layers"),
    ("model", "blocks"),
    ("model", "decoder", "layers"),
    ("transformer", "h"),
    ("transformer", "blocks"),
    ("gpt_neox", "layers"),
    ("decoder", "layers"),
)
_FINAL_NORM_ATTRS: tuple[str, ...] = (
    "norm",
    "final_layernorm",
    "final_layer_norm",
    "ln_f",
    "final_norm",
)


@dataclass(frozen=True)
class Parts:
    """Attribute paths for one decoder layer's subcomponents."""

    n1: str | None
    post1: str | None
    n2: str | None
    post2: str | None
    mixer: str | None
    deltanet: bool
    out: str | None
    sparse: bool
    gate: str | None
    up: str | None
    down: str | None
    scalar: str | None
    parallel: bool

    @property
    def norms(self) -> list[str]:
        return [n for n in (self.n1, self.post1, self.n2, self.post2) if n is not None]


def module(layer: Any, path: str | None) -> Any:
    """Resolve a dotted attribute ``path`` on ``layer`` (``None`` when missing or ``path is None``)."""
    if path is None:
        return None
    cur: Any = layer
    for name in path.split("."):
        cur = getattr(cur, name, None)
        if cur is None:
            return None
    return cur


def _is_conv1d_proj(mod: Any) -> bool:
    """Duck-typed detection of GPT-2 ``Conv1D`` (``x @ W + b`` with ``W`` stored ``[in, out]``)."""
    return (
        type(mod).__name__ == "Conv1D"
        and hasattr(mod, "nf")
        and isinstance(getattr(mod, "weight", None), torch.Tensor)
        and mod.weight.ndim == 2
    )


def proj_weight(mod: nn.Module) -> torch.Tensor:
    """Projection weight as ``[out, in]``: ``nn.Linear`` as-is, GPT-2 ``Conv1D`` transposed view."""
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor):
        raise ValueError(f"{type(mod).__name__} exposes no tensor weight")
    if _is_conv1d_proj(mod):
        wt = getattr(mod, "_offload_weight_t", None)
        return wt if isinstance(wt, torch.Tensor) else w.T
    return w


def proj_bias(mod: nn.Module) -> torch.Tensor | None:
    """Projection bias ``[out]`` or ``None``."""
    b = getattr(mod, "bias", None)
    return b if isinstance(b, torch.Tensor) else None


def _first_attr(obj: Any, *names: str) -> Any:
    """Return the first present non-``None`` attribute among ``names`` on ``obj``."""
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    raise AttributeError(f"{type(obj).__name__} has none of attributes {names}")


def _cat_qkv_cached(
    la: nn.Module,
    qw: torch.Tensor,
    kw: torch.Tensor,
    vw: torch.Tensor,
) -> torch.Tensor:
    """Concatenate ``(qw, kw, vw)`` with version-checked caching on ``la._qkv_cat_cache``."""
    skip_cache = (
        bool(getattr(la, "_no_qkv_cache", False))
        or qw.device.type == "meta"
        or any(w.is_inference() for w in (qw, kw, vw))
        or (torch.is_grad_enabled() and any(w.requires_grad for w in (qw, kw, vw)))
    )
    if skip_cache:
        return torch.cat((qw, kw, vw), dim=0)
    key = (
        qw.data_ptr(),
        kw.data_ptr(),
        vw.data_ptr(),
        qw._version,
        kw._version,
        vw._version,
        qw.dtype,
        qw.device,
    )
    cached = getattr(la, "_qkv_cat_cache", None)
    if cached is None or cached[0] != key:
        with torch.inference_mode(False), torch.no_grad():
            qkv = torch.cat((qw, kw, vw), dim=0)
        setattr(la, "_qkv_cat_cache", (key, qkv))
        return qkv
    return cast(torch.Tensor, cached[1])


def parts(layer: nn.Module) -> Parts:
    """Inspect a decoder layer's attribute layout."""

    def has(path: str) -> bool:
        return module(layer, path) is not None

    pre_ffn = next((n for n in ("pre_feedforward_layernorm", "ffn_layernorm") if has(n)), None)
    if pre_ffn is not None:
        norms: tuple[str | None, str | None, str | None, str | None] = (
            "input_layernorm" if has("input_layernorm") else None,
            "post_attention_layernorm" if has("post_attention_layernorm") else None,
            pre_ffn,
            "post_feedforward_layernorm" if has("post_feedforward_layernorm") else None,
        )
    elif has("pre_attn_norm") or has("pre_mlp_norm"):
        norms = (
            "pre_attn_norm" if has("pre_attn_norm") else None,
            None,
            "pre_mlp_norm" if has("pre_mlp_norm") else None,
            None,
        )
    elif has("ln_1"):
        norms = ("ln_1", None, "ln_2" if has("ln_2") else None, None)
    elif not has("input_layernorm") and (has("post_attention_layernorm") or has("post_feedforward_layernorm")):
        norms = (
            None,
            "post_attention_layernorm" if has("post_attention_layernorm") else None,
            None,
            "post_feedforward_layernorm" if has("post_feedforward_layernorm") else None,
        )
    elif has("input_layernorm"):
        norms = (
            "input_layernorm",
            None,
            "post_attention_layernorm" if has("post_attention_layernorm") else None,
            None,
        )
    else:
        norms = (None, None, None, None)

    mixer = next((m for m in ("linear_attn", "self_attn", "attention", "attn") if has(m)), None)
    mix_mod = module(layer, mixer) if mixer is not None else None
    is_deltanet = mixer == "linear_attn" or (
        mix_mod is not None and (hasattr(mix_mod, "A_log") or hasattr(mix_mod, "in_proj_qkv"))
    )
    out = (
        next((f"{mixer}.{p}" for p in ("o_proj", "out_proj", "dense", "c_proj") if has(f"{mixer}.{p}")), None)
        if mixer is not None
        else None
    )
    has_mlp = has("mlp")
    sparse = has_mlp and has("mlp.experts")

    def first_mlp(*ps: str) -> str | None:
        if not has_mlp or sparse:
            return None
        return next((f"mlp.{p}" for p in ps if has(f"mlp.{p}")), None)

    return Parts(
        n1=norms[0],
        post1=norms[1],
        n2=norms[2],
        post2=norms[3],
        mixer=mixer,
        deltanet=is_deltanet,
        out=out,
        sparse=sparse,
        gate=first_mlp("gate_proj", "dense_h_to_4h", "c_fc"),
        up=first_mlp("up_proj"),
        down=first_mlp("down_proj", "dense_4h_to_h", "c_proj"),
        scalar="layer_scalar" if has("layer_scalar") else None,
        parallel=bool(getattr(layer, "use_parallel_residual", False)),
    )


def _walk_attr(obj: Any, path: tuple[str, ...]) -> Any:
    cur = obj
    for name in path:
        cur = getattr(cur, name, None)
        if cur is None:
            return None
    return cur


def decoder_stack(model: nn.Module) -> nn.Module:
    """Return the decoder stack holding the layer list (``.layers`` / ``.h`` / ``.blocks``)."""
    root: Any = getattr(model, "_orig_mod", model)
    for path in _LAYER_ATTR_PATHS:
        layers = _walk_attr(root, path)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            owner = root if len(path) == 1 else _walk_attr(root, path[:-1])
            if isinstance(owner, nn.Module):
                return owner
    inner = getattr(root, "base_model", root)
    inner = getattr(inner, "language_model", inner)
    return cast(nn.Module, inner)


def get_layers(model: nn.Module) -> nn.ModuleList:
    """Return the ``nn.ModuleList`` of decoder layers for ``model`` or its decoder stack."""
    stack = decoder_stack(model)
    for attr in ("layers", "h", "blocks"):
        cand = getattr(stack, attr, None)
        if isinstance(cand, nn.ModuleList):
            return cand
    raise ValueError(f"{type(model).__name__}: no decoder layer ModuleList found")


def _input_embedding_module(stack: nn.Module) -> nn.Module | None:
    getter = getattr(stack, "get_input_embeddings", None)
    if callable(getter):
        emb = getter()
        if isinstance(emb, nn.Module):
            return emb
    for attr in ("embed_tokens", "wte", "embed_in", "tok_embeddings", "embeddings", "embed"):
        cand = getattr(stack, attr, None)
        if isinstance(cand, nn.Module):
            return cand
    return None


def _output_embedding_weight(model: nn.Module, stack: nn.Module) -> torch.Tensor | None:
    for obj in (model, stack):
        getter = getattr(obj, "get_output_embeddings", None)
        if callable(getter):
            out = getter()
            w = getattr(out, "weight", None)
            if isinstance(w, torch.Tensor):
                return w
        for attr in ("lm_head", "embed_out", "output", "unembed"):
            mod = getattr(obj, attr, None)
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor):
                return w
    return None


def embed_norm(stack: nn.Module) -> nn.Module | None:
    """The norm applied to token embeddings on entry into the residual (e.g. Olmicro), or ``None``."""
    s = decoder_stack(stack)
    cand = getattr(s, "embed_norm", None)
    return cand if isinstance(cand, nn.Module) else None


def residual_input(stack: nn.Module) -> nn.Module:
    """Module whose output is the first term of the residual stream."""
    norm = embed_norm(stack)
    if norm is not None:
        return norm
    s = decoder_stack(stack)
    emb = _input_embedding_module(s) or _input_embedding_module(stack)
    if emb is None:
        raise ValueError(f"{type(stack).__name__}: no input embedding module found")
    return emb


def embed(stack: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Embed token ``ids`` into the initial residual stream (applying ``embed_scale`` / ``embed_norm`` / ``wpe`` / ``pos_embed``)."""
    s = decoder_stack(stack)
    emb = _input_embedding_module(s) or _input_embedding_module(stack)
    if emb is None:
        raise ValueError(f"{type(stack).__name__}: no input embedding module found")
    x = cast(torch.Tensor, emb(ids))
    pos_mod = getattr(s, "wpe", getattr(s, "pos_embed", None))
    if isinstance(pos_mod, nn.Embedding):
        pos = torch.arange(ids.shape[-1], device=ids.device)
        x = x + pos_mod(pos)
    norm = embed_norm(stack)
    if norm is not None:
        cfg = _resolve_config(stack, s)
        scale = float(getattr(cfg, "embed_scale", 1.0)) if cfg is not None else 1.0
        return cast(torch.Tensor, norm(x * scale))
    return x


def final_norm(stack: nn.Module) -> nn.Module | None:
    """Return the final pre-unembedding normalization module on ``stack``, or ``None``."""
    s = decoder_stack(stack)
    for attr in _FINAL_NORM_ATTRS:
        cand = getattr(s, attr, None)
        if isinstance(cand, nn.Module):
            return cand
    return None


def mlp_reads(layer: nn.Module) -> nn.Module | None:
    """Module whose input is the ``mid`` residual entering the layer's MLP."""
    p = parts(layer)
    if p.n2 is not None:
        return cast(nn.Module | None, module(layer, p.n2))
    return cast(nn.Module | None, module(layer, "mlp"))


def mlp_writes(layer: nn.Module) -> tuple[nn.Module | None, Any]:
    """``(write_module, scalar)`` for a layer's MLP contribution to the residual."""
    p = parts(layer)
    writer = module(layer, p.post2) if p.post2 is not None else module(layer, "mlp")
    return cast(nn.Module | None, writer), module(layer, p.scalar)


# ------------------------------------------------------------------ structural 1+w norm probing

def _probe_tensor(shape: tuple[int, ...], *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=gen)
    return x.sign() * (0.5 + x.abs())


def _zero_weight_offset(
    norm: nn.Module,
    x: torch.Tensor,
    normalized: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> float | None:
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    try:
        pre = dict(norm._forward_pre_hooks)
        post = dict(norm._forward_hooks)
        norm._forward_pre_hooks.clear()
        norm._forward_hooks.clear()
        try:
            with torch.no_grad():
                y = cast(
                    torch.Tensor,
                    torch.func.functional_call(norm, {"weight": torch.zeros_like(weight)}, (x,)),
                ).float().cpu()
        finally:
            norm._forward_pre_hooks.update(pre)
            norm._forward_hooks.update(post)
    except Exception:
        return None
    if tuple(y.shape) != tuple(normalized.shape):
        return None
    if bias is not None:
        y = y - bias
    implied = y / normalized
    for offset in (0.0, 1.0):
        if bool(((implied - offset).abs() <= _MATCH_RTOL).all()):
            return offset
    return None


def _norm_eps_of(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", None)
    if eps is None:
        w = getattr(norm, "weight", None)
        dt = promote_work_dtype(w.dtype) if isinstance(w, torch.Tensor) and w.is_floating_point() else torch.float32
        return float(torch.finfo(dt).eps)
    return float(eps)


def probe_norm_kind(norm: nn.Module) -> tuple[bool, float]:
    """Structurally detect ``(centred, offset)`` for an ``nn.Module`` norm.

    Returns ``(True, offset)`` for LayerNorm (including custom non-``nn.LayerNorm`` implementations)
    and ``(False, offset)`` for RMSNorm, where ``offset`` is ``0.0`` (scale ``w``) or ``1.0``
    (zero-centred ``1 + w``). Cached per live module; never fires registered forward hooks.
    """
    if isinstance(norm, nn.LayerNorm):
        return True, 0.0
    if next(norm.children(), None) is not None:
        return False, 0.0

    with _NORM_KIND_LOCK:
        cached = _NORM_KIND_CACHE.get(norm)
    if cached is not None:
        return cached

    weight = getattr(norm, "weight", None)
    bias = getattr(norm, "bias", None)
    has_bias = isinstance(bias, torch.Tensor)

    if isinstance(weight, torch.Tensor):
        if weight.device.type == "meta" or not weight.is_floating_point():
            res = (has_bias, 1.0 if type(norm).__name__ in _META_ZERO_CENTRED else 0.0)
            return res
        dev = weight.device
        dt = weight.dtype
        shape = (2, *tuple(weight.shape))
    else:
        ns = getattr(norm, "normalized_shape", None)
        if isinstance(ns, (tuple, list)) and len(ns) > 0:
            shape = (2, *(int(s) for s in ns))
        else:
            dim = getattr(norm, "dim", getattr(norm, "hidden_size", 8))
            shape = (2, int(dim))
        if isinstance(bias, torch.Tensor) and bias.device.type != "meta" and bias.is_floating_point():
            dev, dt = bias.device, bias.dtype
        else:
            p = next(norm.parameters(), None)
            if p is None:
                p = next(norm.buffers(), None)
            if p is not None and p.device.type == "meta":
                return has_bias, 0.0
            dev = p.device if p is not None else torch.device("cpu")
            dt = p.dtype if (p is not None and p.is_floating_point()) else torch.float32

    eps = _norm_eps_of(norm)
    # Shift by +2.5 so mean is nonzero and centred (LN) vs uncentred (RMS) norms separate cleanly.
    x_cpu = _probe_tensor(shape) + 2.5
    x_dev = x_cpu.to(device=dev, dtype=dt)
    try:
        with torch.no_grad():
            fwd = getattr(norm, "_rules_orig_forward", norm.forward)
            y = cast(torch.Tensor, fwd(x_dev)).float().cpu()
    except Exception:
        res = (has_bias, 1.0 if type(norm).__name__ in _META_ZERO_CENTRED else 0.0)
        with _NORM_KIND_LOCK:
            _NORM_KIND_CACHE[norm] = res
        return res

    x_ref = x_cpu.to(dtype=dt).float()
    r_rms = torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + eps)
    norm_rms = x_ref * r_rms
    xc = x_ref - x_ref.mean(-1, keepdim=True)
    r_ln = torch.rsqrt(xc.pow(2).mean(-1, keepdim=True) + eps)
    norm_ln = xc * r_ln
    b_cpu = bias.detach().float().cpu() if isinstance(bias, torch.Tensor) else None

    if not isinstance(weight, torch.Tensor):
        rms_err = float(((y - norm_rms).abs() / norm_rms.abs().clamp_min(1.0)).max())
        ln_ref = norm_ln if b_cpu is None else (norm_ln + b_cpu)
        ln_err = float(((y - ln_ref).abs() / ln_ref.abs().clamp_min(1.0)).max())
        centred = ln_err <= _MATCH_RTOL and ln_err < rms_err
        res = (centred, 0.0)
        with _NORM_KIND_LOCK:
            _NORM_KIND_CACHE[norm] = res
        return res

    w = weight.detach().float().cpu()
    rms_fits: dict[float, float] = {}
    ln_fits: dict[float, float] = {}
    for cand in (0.0, 1.0):
        gain = w + cand
        if b_cpu is None:
            y_rms = gain * norm_rms
            err_rms = (y - y_rms).abs() / y_rms.abs().clamp_min(1.0)
            if bool((err_rms <= _MATCH_RTOL).all()):
                rms_fits[cand] = float(err_rms.median())
        y_ln = gain * norm_ln + (0.0 if b_cpu is None else b_cpu)
        err_ln = (y - y_ln).abs() / y_ln.abs().clamp_min(1.0)
        if bool((err_ln <= _MATCH_RTOL).all()):
            ln_fits[cand] = float(err_ln.median())

    if rms_fits and not ln_fits:
        if len(rms_fits) == 1:
            offset = next(iter(rms_fits))
        else:
            probed = _zero_weight_offset(norm, x_dev, norm_rms)
            offset = min(rms_fits, key=rms_fits.__getitem__) if probed is None else probed
        res = (False, offset)
    elif ln_fits and not rms_fits:
        if len(ln_fits) == 1:
            offset = next(iter(ln_fits))
        else:
            probed = _zero_weight_offset(norm, x_dev, norm_ln, bias=b_cpu)
            offset = min(ln_fits, key=ln_fits.__getitem__) if probed is None else probed
        res = (True, offset)
    elif rms_fits and ln_fits:
        # Both match only when gain == 0 everywhere (e.g. zero-initialized weight with offset 0).
        best_rms = min(rms_fits.values())
        best_ln = min(ln_fits.values())
        if best_ln < best_rms:
            offset = min(ln_fits, key=ln_fits.__getitem__)
            res = (True, offset)
        else:
            probed = _zero_weight_offset(norm, x_dev, norm_rms)
            offset = min(rms_fits, key=rms_fits.__getitem__) if probed is None else probed
            res = (False, offset)
    else:
        res = (has_bias, 1.0 if type(norm).__name__ in _META_ZERO_CENTRED else 0.0)

    with _NORM_KIND_LOCK:
        _NORM_KIND_CACHE[norm] = res
    return res


def probe_norm_offset(norm: nn.Module) -> float:
    """Structurally detect whether an RMSNorm multiplies by ``w`` (``0.0``) or ``1 + w`` (``1.0``).

    Cached per live module. Runs a tiny deterministic probe on ``norm``'s device/dtype (falling
    back to zero-weight ``functional_call`` if gains are so large that ``w`` and ``1 + w`` both
    fit within bf16 rounding). LayerNorms and weightless norms return ``0.0`` immediately.
    """
    return probe_norm_kind(norm)[1]


def norm_to_spec(norm: nn.Module | torch.Tensor | None, *, default_eps: float = 1e-6) -> NormSpec | None:
    """Convert an ``nn.Module`` norm (or raw weight tensor) into a pure-tensor :class:`NormSpec`."""
    if norm is None:
        return None
    if isinstance(norm, torch.Tensor):
        return NormSpec(weight=norm, eps=default_eps, centred=False)
    if isinstance(norm, nn.LayerNorm):
        return NormSpec(
            weight=norm.weight,
            eps=float(norm.eps),
            centred=True,
            bias=norm.bias,
        )
    eps = _norm_eps_of(norm)
    weight = getattr(norm, "weight", None)
    bias = proj_bias(norm)
    centred, offset = probe_norm_kind(norm)
    if not centred and bias is not None:
        raise ValueError(f"{type(norm).__name__}: RMSNorm bias is not supported")
    if not isinstance(weight, torch.Tensor):
        return NormSpec(weight=None, eps=eps, centred=centred, bias=bias if centred else None)
    return NormSpec(weight=weight, eps=eps, centred=centred, bias=bias if centred else None, offset=offset)


# ------------------------------------------------------------------ activation & component adapters

def infer_act_name(act: str | nn.Module | Any) -> str:
    """Normalize an activation name or module to ``'silu' | 'gelu' | 'gelu_tanh' | 'relu'``."""
    if isinstance(act, str):
        key = act.strip().casefold()
        if key in ("silu", "swish"):
            return "silu"
        if key in ("gelu_tanh", "gelu_pytorch_tanh", "gelu_new", "new_gelu", "gelutanh"):
            return "gelu_tanh"
        if key in ("gelu", "gelu_erf"):
            return "gelu"
        if key == "relu":
            return "relu"
        raise ValueError(f"Unsupported activation name {act!r}")

    name = type(act).__name__.casefold()
    if name in ("silu", "siluactivation"):
        return "silu"
    if name in ("gelutanh", "pytorchgelutanh", "newgeluactivation", "newgelu"):
        return "gelu_tanh"
    if name in ("gelu", "geluactivation"):
        return "gelu_tanh" if getattr(act, "approximate", "none") == "tanh" else "gelu"
    if name in ("relu", "reluactivation"):
        return "relu"
    raise ValueError(f"Unsupported activation module {type(act).__name__}")


def _extract_bilinear(mod: Any) -> torch.Tensor | None:
    b = getattr(mod, "qk_bilinear", None)
    if b is None:
        return None
    if isinstance(b, torch.Tensor):
        return b
    if isinstance(b, nn.ParameterList):
        return torch.stack(tuple(b), dim=0)
    return None


def _router_to_spec(router: Any) -> RouterSpec | None:
    if router is None:
        return None
    q = getattr(router, "query", None)
    b = getattr(router, "bias", None)
    if not (isinstance(q, torch.Tensor) and isinstance(b, torch.Tensor)):
        return None
    return RouterSpec(query=q, bias=b, eps=float(getattr(router, "eps", 1e-6)))


def _read_scale_attr(obj: Any, *names: str) -> float | None:
    for name in names:
        raw = getattr(obj, name, None)
        if isinstance(raw, torch.Tensor):
            if raw.numel() == 1 and raw.device.type != "meta":
                return float(raw.detach().reshape(()).item())
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
    return None


def _probe_embed_scale(emb: nn.Module | None, stack: nn.Module) -> float:
    if emb is None:
        return 1.0
    if embed_norm(stack) is not None:
        cfg = getattr(stack, "config", None) or getattr(stack, "cfg", None)
        if cfg is not None and hasattr(cfg, "embed_scale"):
            return float(getattr(cfg, "embed_scale"))
    if type(emb) is nn.Embedding:
        return 1.0

    with _EMBED_SCALE_LOCK:
        cached = _EMBED_SCALE_CACHE.get(emb)
    if cached is not None:
        return cached

    attr_scale = _read_scale_attr(emb, "embed_scale", "scalar_embed_scale")
    if attr_scale is not None:
        with _EMBED_SCALE_LOCK:
            _EMBED_SCALE_CACHE[emb] = attr_scale
        return attr_scale

    w = getattr(emb, "weight", None)
    if not isinstance(w, torch.Tensor) or w.device.type == "meta" or w.ndim != 2 or w.shape[0] == 0:
        return 1.0

    # Scan rows in small chunks of 64 so we exit on chunk 0 (~1 MB) and never materialize [V, d] in fp32.
    n_rows = int(w.shape[0])
    idx: int | None = None
    for start in range(0, n_rows, 64):
        chunk = w[start : start + 64].detach().float()
        norms = chunk.pow(2).sum(dim=-1)
        local_idx = int(norms.argmax().item())
        if float(norms[local_idx].item()) > 0.0:
            idx = start + local_idx
            break

    result = 1.0
    if idx is not None:
        try:
            work = promote_work_dtype(w.dtype)
            with torch.no_grad():
                y = cast(torch.Tensor, emb.forward(torch.tensor([idx], device=w.device))).to(work)[0]
            w0 = w.detach().to(work)[idx]
            ratio = float(((y * w0).sum() / (w0 * w0).sum()).item())
            if math.isfinite(ratio) and abs(ratio - 1.0) > 1e-4:
                result = ratio
        except Exception:
            pass

    with _EMBED_SCALE_LOCK:
        _EMBED_SCALE_CACHE[emb] = result
    return result


def deltanet_to_spec(la: nn.Module) -> DeltaNetSpec:
    """Convert a Gated DeltaNet / bGDN / bKDA ``nn.Module`` into a pure-tensor :class:`DeltaNetSpec`."""
    has_f_proj = hasattr(la, "f_proj") and not hasattr(la, "a_proj")
    if hasattr(la, "in_proj_qkv"):
        for pname in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
            if proj_bias(cast(nn.Module, getattr(la, pname))) is not None:
                raise ValueError(f"{type(la).__name__}: DeltaNet {pname} bias is not supported")
        w_qkv = proj_weight(cast(nn.Module, la.in_proj_qkv))
        w_z = proj_weight(cast(nn.Module, la.in_proj_z))
        w_b = proj_weight(cast(nn.Module, la.in_proj_b))
        w_a = proj_weight(cast(nn.Module, la.in_proj_a))
        w_out = proj_weight(cast(nn.Module, la.out_proj))
        out_norm_mod = getattr(la, "norm", None)
        beta_scale = 2.0 if getattr(la, "allow_neg_eigval", False) else 1.0
    elif hasattr(la, "q_proj"):
        decay_proj_name = "f_proj" if has_f_proj else "a_proj"
        for pname in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", decay_proj_name, "o_proj"):
            if proj_bias(cast(nn.Module, getattr(la, pname))) is not None:
                raise ValueError(f"{type(la).__name__}: DeltaNet {pname} bias is not supported")
        qw = proj_weight(cast(nn.Module, la.q_proj))
        kw = proj_weight(cast(nn.Module, la.k_proj))
        vw = proj_weight(cast(nn.Module, la.v_proj))
        w_qkv = _cat_qkv_cached(la, qw, kw, vw)
        w_z = proj_weight(cast(nn.Module, la.g_proj))
        w_b = proj_weight(cast(nn.Module, la.b_proj))
        w_a = proj_weight(cast(nn.Module, getattr(la, decay_proj_name)))
        w_out = proj_weight(cast(nn.Module, la.o_proj))
        out_norm_mod = getattr(la, "o_norm", getattr(la, "output_norm", None))
        beta_scale = 2.0 if getattr(la, "allow_neg_eigval", hasattr(la, "output_norm")) else 1.0
    else:
        raise ValueError(
            f"{type(la).__name__}: fused DeltaNet projections (e.g. Qwen3-Next) are not supported"
        )

    if hasattr(la, "conv1d"):
        conv_mod = cast(nn.Module, la.conv1d)
        if getattr(conv_mod, "bias", None) is not None:
            raise ValueError(f"{type(la).__name__}: DeltaNet conv1d bias is not supported")
        conv_w = cast(torch.Tensor, conv_mod.weight).squeeze(1)
    elif hasattr(la, "q_conv"):
        for cname in ("q_conv", "k_conv", "v_conv"):
            cm = cast(nn.Module, getattr(la, cname))
            if getattr(cm, "bias", None) is not None:
                raise ValueError(f"{type(la).__name__}: DeltaNet {cname} bias is not supported")
        qc = cast(torch.Tensor, cast(nn.Module, la.q_conv).weight)
        kc = cast(torch.Tensor, cast(nn.Module, la.k_conv).weight)
        vc = cast(torch.Tensor, cast(nn.Module, la.v_conv).weight)
        conv_w = torch.cat((qc, kc, vc), dim=0).squeeze(1)
    else:
        raise ValueError(f"{type(la).__name__}: no conv1d or q_conv/k_conv/v_conv found")

    num_k_heads = int(_first_attr(la, "num_k_heads", "n_heads"))
    num_v_heads = int(_first_attr(la, "num_v_heads", "n_v_heads", "n_heads"))
    head_k_dim = int(_first_attr(la, "head_k_dim", "head_dim"))
    head_v_dim = int(_first_attr(la, "head_v_dim", "v_head_dim", "head_dim"))
    eps = float(getattr(la, "eps", getattr(getattr(la, "config", None), "rms_norm_eps", 1e-6)))
    raw_gate_act = getattr(la, "gate_act", "sigmoid" if hasattr(la, "output_norm") else "silu")
    gate_act: DeltaGateAct = "sigmoid" if raw_gate_act == "sigmoid" else "silu"
    raw_lb = getattr(la, "decay_lower_bound", None)
    decay_lower_bound = None if raw_lb is None else float(raw_lb)
    if decay_lower_bound is not None and not (float("-inf") < decay_lower_bound < 0.0):
        raise ValueError(
            f"{type(la).__name__}: decay_lower_bound must be a finite negative float, got {decay_lower_bound}"
        )
    dt_bias = cast(torch.Tensor, getattr(la, "dt_bias"))
    vector_decay = has_f_proj or (
        int(w_a.shape[0]) == num_v_heads * head_k_dim
        and dt_bias.numel() == num_v_heads * head_k_dim
        and (head_k_dim > 1 or decay_lower_bound is not None)
    )

    return DeltaNetSpec(
        w_qkv=w_qkv,
        w_z=w_z,
        w_a=w_a,
        w_b=w_b,
        w_out=w_out,
        conv_w=conv_w,
        A_log=cast(torch.Tensor, getattr(la, "A_log")),
        dt_bias=dt_bias,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        out_norm=norm_to_spec(out_norm_mod, default_eps=eps),
        B=_extract_bilinear(la),
        gate_act=gate_act,
        beta_scale=float(beta_scale),
        eps=eps,
        vector_decay=vector_decay,
        decay_lower_bound=decay_lower_bound,
    )


def attention_to_spec(
    at: nn.Module,
    *,
    config: Any = None,
    rotary_fn: RotaryFn | None = None,
) -> AttentionSpec:
    """Convert a softmax attention ``nn.Module`` into a pure-tensor :class:`AttentionSpec`."""
    out_mod = cast(
        nn.Module,
        next(
            (getattr(at, p) for p in ("o_proj", "out_proj", "dense", "c_proj") if getattr(at, p, None) is not None),
            None,
        ),
    )
    if out_mod is None:
        raise ValueError(f"{type(at).__name__}: no output projection found")
    wo, bo = proj_weight(out_mod), proj_bias(out_mod)

    fused_mod = getattr(at, "query_key_value", None)
    fused_layout: QKVLayout = "interleaved"
    if fused_mod is None:
        fused_mod = getattr(at, "c_attn", None)
        if fused_mod is not None:
            fused_layout = "chunked"

    hd_raw = getattr(at, "head_dim", getattr(at, "head_size", None))
    if hd_raw is None:
        num_heads_attr = getattr(at, "num_heads", getattr(at, "n_heads", getattr(config, "num_attention_heads", None)))
        if num_heads_attr is None:
            raise ValueError(f"{type(at).__name__}: cannot infer head_dim")
        hd = int(wo.shape[1]) // int(num_heads_attr)
    else:
        hd = int(hd_raw)
    n_heads = int(wo.shape[1]) // hd

    wq = wk = wv = wqkv = w_gate = None
    bq = bk = bv = bqkv = b_gate = None
    gate_in_q = False

    if isinstance(fused_mod, nn.Module):
        wqkv = proj_weight(fused_mod)
        bqkv = proj_bias(fused_mod)
        n_kv_heads = n_heads
    else:
        q_mod = cast(nn.Module, getattr(at, "q_proj"))
        k_mod = cast(nn.Module, getattr(at, "k_proj"))
        v_mod = getattr(at, "v_proj", None)
        wq, bq = proj_weight(q_mod), proj_bias(q_mod)
        wk, bk = proj_weight(k_mod), proj_bias(k_mod)
        if isinstance(v_mod, nn.Module):
            wv, bv = proj_weight(v_mod), proj_bias(v_mod)
        n_kv_heads = int(wk.shape[0]) // hd
        gate_in_q = int(wq.shape[0]) == 2 * n_heads * hd
        if not gate_in_q:
            g_mod = getattr(at, "attn_gate", getattr(at, "g_proj", getattr(at, "gate_proj", None)))
            if isinstance(g_mod, nn.Module):
                w_gate, b_gate = proj_weight(g_mod), proj_bias(g_mod)

    scaling_raw = getattr(at, "scaling", None)
    scaling = float(scaling_raw) if isinstance(scaling_raw, (int, float)) else (hd**-0.5)

    if hasattr(at, "sliding_window"):
        sw_raw = getattr(at, "sliding_window")
    elif config is not None and getattr(config, "use_sliding_window", True) is False:
        sw_raw = None
    else:
        sw_raw = getattr(config, "sliding_window", None) if config is not None else None
    sliding_window = None if sw_raw is None else int(sw_raw)

    if hasattr(at, "attn_logit_softcapping"):
        softcap_raw = getattr(at, "attn_logit_softcapping")
    else:
        softcap_raw = getattr(config, "attn_logit_softcapping", None) if config is not None else None
    logit_softcap = None if (softcap_raw is None or float(softcap_raw) == 0.0) else float(softcap_raw)

    pos_bias_raw = getattr(at, "pos_bias", None)
    pos_bias = pos_bias_raw if isinstance(pos_bias_raw, torch.Tensor) else None

    return AttentionSpec(
        wo=wo,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=hd,
        scaling=scaling,
        wq=wq,
        wk=wk,
        wv=wv,
        wqkv=wqkv,
        wqkv_layout=fused_layout,
        bq=bq,
        bk=bk,
        bv=bv,
        bqkv=bqkv,
        bo=bo,
        w_gate=w_gate,
        b_gate=b_gate,
        gate_in_q=gate_in_q,
        q_norm=norm_to_spec(getattr(at, "q_norm", None)),
        k_norm=norm_to_spec(getattr(at, "k_norm", None)),
        v_norm=norm_to_spec(getattr(at, "v_norm", None)),
        qk_silu=bool(getattr(at, "qk_silu", False)),
        B=_extract_bilinear(at),
        causal=bool(getattr(at, "is_causal", getattr(at, "causal", True))),
        sliding_window=sliding_window,
        logit_softcap=logit_softcap,
        key_shift_dims=int(getattr(at, "key_shift_dims", 0)),
        pos_bias=pos_bias,
        rotary_fn=rotary_fn,
    )


def _dense_mlp_to_spec(mlp: nn.Module) -> DenseMLPSpec:
    if hasattr(mlp, "gate_proj"):
        g_mod = cast(nn.Module, mlp.gate_proj)
        u_mod = cast(nn.Module, mlp.up_proj)
        d_mod = cast(nn.Module, mlp.down_proj)
        act_mod = getattr(mlp, "act_fn", getattr(mlp, "act", "silu"))
        return DenseMLPSpec(
            wg=proj_weight(g_mod),
            wu=proj_weight(u_mod),
            wd=proj_weight(d_mod),
            act_name=infer_act_name(act_mod),
            bg=proj_bias(g_mod),
            bu=proj_bias(u_mod),
            bd=proj_bias(d_mod),
        )
    if hasattr(mlp, "c_fc"):
        g_mod = cast(nn.Module, mlp.c_fc)
        d_mod = cast(nn.Module, mlp.c_proj)
        act_mod = getattr(mlp, "act", getattr(mlp, "act_fn", "gelu_tanh"))
    else:
        g_mod = cast(nn.Module, mlp.dense_h_to_4h)
        d_mod = cast(nn.Module, mlp.dense_4h_to_h)
        act_mod = getattr(mlp, "act", getattr(mlp, "act_fn", "gelu"))
    return DenseMLPSpec(
        wg=proj_weight(g_mod),
        wu=None,
        wd=proj_weight(d_mod),
        act_name=infer_act_name(act_mod),
        bg=proj_bias(g_mod),
        bu=None,
        bd=proj_bias(d_mod),
    )


def mlp_to_spec(mlp: nn.Module) -> DenseMLPSpec | MoESpec:
    """Convert a dense or sparse MoE MLP ``nn.Module`` into a pure-tensor spec."""
    experts = getattr(mlp, "experts", None)
    if experts is not None:
        router = cast(nn.Module, getattr(mlp, "gate"))
        shared_mod = getattr(mlp, "shared_expert", None)
        shared_gate_mod = getattr(mlp, "shared_expert_gate", None)
        if isinstance(shared_gate_mod, nn.Module) and proj_bias(shared_gate_mod) is not None:
            raise ValueError(f"{type(mlp).__name__}: shared_expert_gate bias is not supported")
        return MoESpec(
            router_w=proj_weight(router),
            router_b=proj_bias(router),
            top_k=int(getattr(router, "top_k")),
            norm_topk_prob=bool(getattr(router, "norm_topk_prob", True)),
            gate_up_proj=cast(torch.Tensor, getattr(experts, "gate_up_proj")),
            down_proj=cast(torch.Tensor, getattr(experts, "down_proj")),
            act_name=infer_act_name(getattr(experts, "act_fn", "silu")),
            shared_expert=_dense_mlp_to_spec(shared_mod) if isinstance(shared_mod, nn.Module) else None,
            shared_expert_gate_w=proj_weight(shared_gate_mod) if isinstance(shared_gate_mod, nn.Module) else None,
        )
    return _dense_mlp_to_spec(mlp)


def _make_rotary_fn(
    rot: nn.Module | None,
    layer_type: str | None,
    *,
    by_type: bool | None = None,
) -> RotaryFn | None:
    if rot is None:
        return None
    if by_type is None:
        by_type = "layer_type" in inspect.signature(rot.forward).parameters
    if by_type:
        def _fn_typed(x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c, s = rot(x, pos, layer_type)
            return cast(torch.Tensor, c), cast(torch.Tensor, s)
        setattr(_fn_typed, "_rope_cache_key", (id(rot), layer_type))
        return _fn_typed

    def _fn(x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c, s = rot(x, pos)
        return cast(torch.Tensor, c), cast(torch.Tensor, s)
    setattr(_fn, "_rope_cache_key", (id(rot), None))
    return _fn


def _scalar_val(val: Any) -> float | torch.Tensor | None:
    if val is None:
        return None
    if callable(val):
        val = val()
    if isinstance(val, torch.Tensor):
        if val.is_meta:
            return 1.0
        return val.detach().reshape(())
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _branch_gain(layer: nn.Module, kind: str) -> float | torch.Tensor:
    """Resolve branch gain for ``kind`` (``'attn'`` or ``'mlp'``) on BAR and non-BAR blocks.

    Returns Python ``1.0`` sentinel when constant 1.0, or a detached 0-D ``torch.Tensor``
    without calling ``.item()`` (avoiding per-layer CUDA syncs).
    """
    explicit = _scalar_val(getattr(layer, f"{kind}_gain", None))
    if explicit is not None:
        return explicit
    scale_val = _scalar_val(getattr(layer, f"{kind}_scale", None))
    branch_val = _scalar_val(getattr(layer, "branch_scale", None))
    if scale_val is not None or branch_val is not None:
        if kind == "mlp" and getattr(layer, "mlp", None) is None:
            return 1.0
        if isinstance(scale_val, torch.Tensor) or isinstance(branch_val, torch.Tensor):
            s: float | torch.Tensor = 1.0 if scale_val is None else scale_val
            b: float | torch.Tensor = 1.0 if branch_val is None else branch_val
            prod = b * s
            return prod.detach().reshape(()) if isinstance(prod, torch.Tensor) else float(prod)
        return (1.0 if branch_val is None else branch_val) * (1.0 if scale_val is None else scale_val)
    return 1.0


def _check_unsupported_config(cfg: Any) -> None:
    if cfg is None:
        return
    for name, ok in (
        ("num_kv_shared_layers", 0),
        ("hidden_size_per_layer_input", 0),
        ("enable_moe_block", False),
    ):
        val = getattr(cfg, name, ok)
        if val not in (ok, None):
            raise ValueError(f"{name}={val!r} is not supported")


def block_to_spec(
    layer: nn.Module,
    layer_idx: int,
    *,
    config: Any = None,
    rotary_emb: nn.Module | None = None,
    layer_type: str | None = None,
    routing_block_size: int = 0,
    num_layers: int = 1,
    rotary_takes_layer_type: bool | None = None,
) -> BlockSpec:
    """Convert one decoder layer ``nn.Module`` into a pure-tensor :class:`BlockSpec`."""
    _check_unsupported_config(config)
    p = parts(layer)
    n1 = norm_to_spec(module(layer, p.n1))
    post1 = norm_to_spec(module(layer, p.post1))
    n2 = norm_to_spec(module(layer, p.n2))
    post2 = norm_to_spec(module(layer, p.post2))

    mixer_spec: AttentionSpec | DeltaNetSpec | None = None
    if p.mixer is not None:
        mix_mod = cast(nn.Module, module(layer, p.mixer))
        if p.deltanet:
            mixer_spec = deltanet_to_spec(mix_mod)
        else:
            if getattr(mix_mod, "is_kv_shared_layer", False):
                raise ValueError(f"Layer {layer_idx}: KV-shared attention layers are not supported")
            lt = getattr(mix_mod, "layer_type", None) or getattr(mix_mod, "attention_type", None) or layer_type
            use_rot = rotary_emb if getattr(mix_mod, "use_rope", True) else None
            mixer_spec = attention_to_spec(
                mix_mod,
                config=config,
                rotary_fn=_make_rotary_fn(use_rot, lt, by_type=rotary_takes_layer_type),
            )

    mlp_mod = module(layer, "mlp")
    mlp_spec = mlp_to_spec(cast(nn.Module, mlp_mod)) if isinstance(mlp_mod, nn.Module) else None

    scalar_raw = module(layer, p.scalar)
    scalar: torch.Tensor | float | None = (
        scalar_raw
        if isinstance(scalar_raw, torch.Tensor)
        else (float(scalar_raw) if isinstance(scalar_raw, (int, float)) else None)
    )

    is_bar = routing_block_size > 0
    opens = (layer_idx % routing_block_size == 0) if is_bar else False
    closes = ((layer_idx + 1) % routing_block_size == 0 or layer_idx == num_layers - 1) if is_bar else False

    return BlockSpec(
        layer_idx=layer_idx,
        mixer=mixer_spec,
        mlp=mlp_spec,
        n1=n1,
        post1=post1,
        n2=n2,
        post2=post2,
        scalar=scalar,
        parallel=p.parallel,
        attn_router=_router_to_spec(getattr(layer, "attn_router", None)),
        mlp_router=_router_to_spec(getattr(layer, "mlp_router", None)),
        attn_gain=_branch_gain(layer, "attn"),
        mlp_gain=_branch_gain(layer, "mlp"),
        opens_cell=opens,
        closes_cell=closes,
    )


def _resolve_config(model: nn.Module, stack: nn.Module) -> Any:
    for obj in (stack, model):
        for attr in ("config", "cfg"):
            cand = getattr(obj, attr, None)
            if cand is not None:
                return getattr(cand, "text_config", cand)
    return None


def from_module(model: nn.Module, *, skip_blocks: bool = False) -> StackSpec:
    """Convert any supported HF or custom decoder ``nn.Module`` into a pure-tensor :class:`StackSpec`.

    When ``skip_blocks=True``, builds only the stack header (embeddings, norms, unembedding,
    config checks, BAR topology) without converting individual layers — used by host-offloaded
    streaming so CPU-offloaded layers are never probed or converted before becoming GPU-resident.
    """
    stack = decoder_stack(model)
    layers = get_layers(model)
    cfg = _resolve_config(model, stack)
    _check_unsupported_config(cfg)

    emb_mod = _input_embedding_module(stack)
    embed_weight = getattr(emb_mod, "weight", None)
    if not isinstance(embed_weight, torch.Tensor):
        embed_weight = None
    embed_scale = _probe_embed_scale(emb_mod, stack)
    pos_mod = getattr(stack, "wpe", getattr(stack, "pos_embed", None))
    embed_pos_weight = pos_mod.weight if isinstance(pos_mod, nn.Embedding) else None

    rot = getattr(stack, "rotary_emb", None)
    rot_mod = rot if isinstance(rot, nn.Module) else None
    by_type = rot_mod is not None and "layer_type" in inspect.signature(rot_mod.forward).parameters
    layer_types = getattr(cfg, "layer_types", None) if cfg is not None else None

    readout_router = _router_to_spec(getattr(stack, "readout_router", None))
    is_bar = readout_router is not None or any(
        getattr(layer, "attn_router", None) is not None or getattr(layer, "mlp_router", None) is not None
        for layer in layers
    )
    rbs = 0
    if is_bar:
        if cfg is not None:
            rbs_raw = getattr(cfg, "routing_block_size", None)
            if not rbs_raw:
                rbs_raw = getattr(cfg, "layers_per_block", None)
            if rbs_raw:
                rbs = int(rbs_raw)
        if rbs <= 0:
            rbs = len(layers)

    blocks: list[BlockSpec] = []
    d_model: int | None = int(embed_weight.shape[1]) if embed_weight is not None else None
    n_layers = len(layers)

    if not skip_blocks:
        for i, layer in enumerate(layers):
            lt = layer_types[i] if isinstance(layer_types, (list, tuple)) and i < len(layer_types) else None
            blk = block_to_spec(
                layer,
                i,
                config=cfg,
                rotary_emb=rot_mod,
                layer_type=lt,
                routing_block_size=rbs,
                num_layers=n_layers,
                rotary_takes_layer_type=by_type,
            )
            if d_model is None:
                if isinstance(blk.mixer, DeltaNetSpec):
                    d_model = int(blk.mixer.w_out.shape[0])
                elif isinstance(blk.mixer, AttentionSpec):
                    d_model = int(blk.mixer.wo.shape[0])
                elif isinstance(blk.mlp, DenseMLPSpec):
                    d_model = int(blk.mlp.wd.shape[0])
                elif isinstance(blk.mlp, MoESpec):
                    d_model = int(blk.mlp.router_w.shape[1])
            blocks.append(blk)
    elif d_model is None:
        hs = getattr(cfg, "hidden_size", getattr(cfg, "d_model", None)) if cfg is not None else None
        if isinstance(hs, int) and hs > 0:
            d_model = hs
        elif n_layers > 0:
            p0 = parts(layers[0])
            for path in (p0.out, p0.down):
                mod0 = module(layers[0], path)
                if isinstance(mod0, nn.Module):
                    d_model = int(proj_weight(mod0).shape[0])
                    break

    if d_model is None:
        raise ValueError(f"{type(model).__name__}: could not determine d_model")

    softcap_raw = getattr(cfg, "final_logit_softcapping", None) if cfg is not None else None
    final_softcap = None if (softcap_raw is None or float(softcap_raw) == 0.0) else float(softcap_raw)

    unembed_weight = _output_embedding_weight(model, stack)
    unembed_scale = 1.0
    if unembed_weight is not None and cfg is not None:
        mup_ratio = getattr(cfg, "mup_ratio", 1.0)
        if isinstance(mup_ratio, (int, float)) and not isinstance(mup_ratio, bool) and float(mup_ratio) != 1.0:
            unembed_scale = float(mup_ratio)

    return StackSpec(
        blocks=tuple(blocks),
        d_model=d_model,
        embed_weight=embed_weight,
        embed_scale=embed_scale,
        embed_norm=norm_to_spec(embed_norm(stack)),
        final_norm=norm_to_spec(final_norm(stack)),
        unembed_weight=unembed_weight,
        unembed_scale=unembed_scale,
        readout_router=readout_router,
        final_logit_softcap=final_softcap,
        routing_block_size=rbs,
        embed_pos_weight=embed_pos_weight,
    )


__all__ = [
    "Parts",
    "attention_to_spec",
    "block_to_spec",
    "decoder_stack",
    "deltanet_to_spec",
    "embed",
    "embed_norm",
    "final_norm",
    "from_module",
    "get_layers",
    "infer_act_name",
    "mlp_reads",
    "mlp_to_spec",
    "mlp_writes",
    "module",
    "norm_to_spec",
    "parts",
    "probe_norm_kind",
    "probe_norm_offset",
    "proj_bias",
    "proj_weight",
    "residual_input",
]
