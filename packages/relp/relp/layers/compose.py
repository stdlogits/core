"""Whole-stack RelP linearization, host offloading, and composed JVP/VJP sweeps."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import no_tf32, promote_work_dtype
from relp.adapters import (
    _resolve_config,
    block_to_spec,
    decoder_stack,
    from_module,
    get_layers,
    module,
    parts,
)
from relp.layers.attention import _attention_primal, _attn_jvp, _attn_vjp, _scores_norm
from relp.layers.deltanet import _delta_jvp, _delta_primal, _delta_scores_norm, _delta_vjp
from relp.layers.mlp import _dense_primal, _mlp_jvp, _mlp_vjp, _moe_jvp, _moe_primal, _moe_scores_norm, _moe_vjp
from relp.layers.norms import (
    Attention,
    DeltaNet,
    DenseMLP,
    Layer,
    MoE,
    RouterMap,
    _dtype,
    _nj,
    _norm_map_spec,
    _normed_spec,
    _nt,
    _route_primal,
    _scaled,
    cuda_kernels,
    router_jvp,
    router_vjp,
)
from relp.rules import RULES, Rules
from relp.spec import AttentionSpec, DeltaNetSpec, DenseMLPSpec, MoESpec, StackSpec

CovCallback = Callable[[str, int, torch.Tensor, bool], None]


def rows(maps: Sequence[Layer]) -> tuple[int, int, torch.device]:
    """``(N_total, d, device)``: valid row count, residual width, and device of linearized ``maps``."""
    m = maps[0]
    if m.n_rows > 0 and m.d_model > 0 and m.device is not None:
        return m.n_rows, m.d_model, m.device
    for n in (m.n1, m.post1, m.n2, m.post2):
        if n is not None:
            return int(n.a.shape[0]), int(n.a.shape[1]), n.a.device
    raise ValueError("Cannot determine (N, d, device) from empty Layer map")


def _infer_spec_device_dtype(spec: StackSpec, fallback: torch.Tensor) -> tuple[torch.device, torch.dtype]:
    if spec.embed_weight is not None:
        return spec.embed_weight.device, spec.embed_weight.dtype
    for blk in spec.blocks:
        if isinstance(blk.mixer, AttentionSpec):
            return blk.mixer.wo.device, blk.mixer.wo.dtype
        if isinstance(blk.mixer, DeltaNetSpec):
            return blk.mixer.w_qkv.device, blk.mixer.w_qkv.dtype
        if isinstance(blk.mlp, DenseMLPSpec):
            return blk.mlp.wd.device, blk.mlp.wd.dtype
        if isinstance(blk.mlp, MoESpec):
            return blk.mlp.gate_up_proj.device, blk.mlp.gate_up_proj.dtype
    return fallback.device, fallback.dtype


def _align_inject(
    inj: torch.Tensor,
    B: int,
    T: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    t = inj.detach().to(device=device, dtype=dtype)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.shape[1] > T:
        t = t[:, :T]
    if t.shape[0] == 1 and B > 1:
        t = t.expand(B, -1, -1)
    return t


def _resolve_rope_tables(
    at: AttentionSpec,
    h_ref: torch.Tensor,
    T: int,
    work: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if at.rope_tables is not None:
        c, s = at.rope_tables[0][:T].to(device=h_ref.device, dtype=work), at.rope_tables[1][:T].to(device=h_ref.device, dtype=work)
    elif at.rotary_fn is not None:
        pos = torch.arange(T, device=h_ref.device).unsqueeze(0)
        c_raw, s_raw = at.rotary_fn(h_ref[:1], pos)
        c, s = c_raw[0].to(work), s_raw[0].to(work)
    else:
        empty = h_ref.new_ones((T, 1, 0), dtype=work)
        return empty, empty

    if c.ndim == 2:
        return c.unsqueeze(1), s.unsqueeze(1)
    if c.ndim == 3 and c.shape[0] == 1 and c.shape[1] == T:
        return c[0].unsqueeze(1), s[0].unsqueeze(1)
    return c[:T], s[:T]


def _run(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    *,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    skip_first: int = 16,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    cov_callback: CovCallback | None = None,
    fp8: bool = False,
    max_layer: int | None = None,
) -> tuple[list[Layer], torch.Tensor]:
    if rules not in RULES:
        raise ValueError(f"rules must be one of {RULES}, got {rules!r}")
    exact = rules == "standard"

    is_mod = isinstance(model_or_spec, nn.Module)
    has_offload = is_mod and getattr(model_or_spec, "_offload", None) is not None
    spec = from_module(model_or_spec) if is_mod else model_or_spec
    if is_mod and not fp8:
        fp8 = bool(getattr(model_or_spec, "_fp8", False))

    n_total_layers = len(spec.blocks)
    if max_layer is not None:
        if max_layer < 0 or max_layer >= n_total_layers:
            raise ValueError(f"max_layer {max_layer} out of range [0, {n_total_layers})")
        n_run = max_layer + 1
    else:
        n_run = n_total_layers

    offload_layers: nn.ModuleList | None = None
    offload_cfg: Any = None
    offload_rot_mod: nn.Module | None = None
    offload_lt: Any = None
    if has_offload and isinstance(model_or_spec, nn.Module):
        offload_stack = decoder_stack(model_or_spec)
        offload_layers = get_layers(model_or_spec)
        offload_cfg = _resolve_config(model_or_spec, offload_stack)
        rot_raw = getattr(offload_stack, "rotary_emb", None)
        offload_rot_mod = rot_raw if isinstance(rot_raw, nn.Module) else None
        offload_lt = getattr(offload_cfg, "layer_types", None) if offload_cfg is not None else None

    dev, dt = _infer_spec_device_dtype(spec, inputs if embeds is None else embeds)
    work = promote_work_dtype(dt)

    if embeds is not None:
        h_raw = embeds.to(device=dev)
        if h_raw.ndim == 2:
            h_raw = h_raw.unsqueeze(0)
        h = (h_raw[:, :-1] if drop_last else h_raw).to(work)
    elif inputs.is_floating_point():
        h_raw = inputs.to(device=dev)
        if h_raw.ndim == 2:
            h_raw = h_raw.unsqueeze(0)
        h = (h_raw[:, :-1] if drop_last else h_raw).to(work)
    else:
        if spec.embed_weight is None:
            raise ValueError("StackSpec.embed_weight is required when passing token IDs")
        ids_raw = inputs.to(device=dev, dtype=torch.long)
        if ids_raw.ndim == 1:
            ids_raw = ids_raw.unsqueeze(0)
        ids = ids_raw[:, :-1] if drop_last else ids_raw
        h_emb = F.embedding(ids, spec.embed_weight)
        if spec.embed_pos_weight is not None:
            h_emb = h_emb + spec.embed_pos_weight[: ids.shape[1]].unsqueeze(0).to(h_emb.dtype)
        if spec.embed_scale != 1.0:
            h_emb = h_emb * spec.embed_scale
        if spec.embed_norm is not None:
            h_emb, _ = _normed_spec(spec.embed_norm, h_emb, work)
        h = h_emb.to(work)

    B, T, d_model = h.shape
    S = skip_first if first is None else first
    if S < 0 or S >= T:
        raise ValueError(f"first valid position {S} outside [0, {T})")
    N_doc = T - S
    N_tot = B * N_doc
    tp = -(-T // 8) * 8

    t_idx = torch.arange(T, device=dev)[:, None]
    s_idx = torch.arange(tp, device=dev)[None, :]
    causal_mask = torch.full((T, tp), float("-inf"), device=dev, dtype=work).triu(1)
    bidir_mask = torch.zeros((T, tp), device=dev, dtype=work).masked_fill(s_idx >= T, float("-inf"))

    both: torch.Tensor | None = None
    if block is not None:
        blk_t = block.to(device=dev, dtype=torch.bool)
        if blk_t.ndim == 1:
            blk_t = blk_t.unsqueeze(0)
        blk_t = blk_t[:, :-1] if drop_last else blk_t
        if blk_t[:, :S].any():
            raise ValueError(f"bidirectional block starts before first valid position {S}")
        both = F.pad(blk_t[:, :, None] & blk_t[:, None, :], (0, tp - T))  # [B, T, Tp]

    is_bar = spec.readout_router is not None or any(
        b.attn_router is not None or b.mlp_router is not None for b in spec.blocks
    )
    bank: list[torch.Tensor] = [h] if is_bar else []
    partial: torch.Tensor | None = None
    maps: list[Layer] = []

    for i in range(n_run):
        blk_spec = spec.blocks[i]
        if has_offload and isinstance(model_or_spec, nn.Module) and offload_layers is not None:
            resident(model_or_spec, i)
            if i + 1 < n_run:
                prefetch(model_or_spec, i + 1)
            lt = offload_lt[i] if isinstance(offload_lt, (list, tuple)) and i < len(offload_lt) else None
            blk_spec = block_to_spec(
                offload_layers[i],
                i,
                config=offload_cfg,
                rotary_emb=offload_rot_mod,
                layer_type=lt,
                routing_block_size=spec.routing_block_size,
                num_layers=n_total_layers,
            )

        r_attn: RouterMap | None = None
        r_mlp: RouterMap | None = None
        opens = blk_spec.opens_cell
        closes = blk_spec.closes_cell
        if is_bar:
            attn_srcs = bank if (opens or partial is None) else [*bank, partial]
            h_a, r_attn = _route_primal(blk_spec.attn_router, attn_srcs, S, work)
        else:
            h_a = h

        if cov_callback is not None:
            cov_callback(
                "in",
                blk_spec.layer_idx,
                h_a[:, S:].reshape(N_tot, d_model),
                bool(blk_spec.n1 is not None and blk_spec.n1.centred),
            )

        x1, r1 = _normed_spec(blk_spec.n1, h_a, work)

        mix_map: Attention | DeltaNet | None = None
        rp1: torch.Tensor | None = None
        if blk_spec.mixer is not None:
            if isinstance(blk_spec.mixer, DeltaNetSpec):
                a_raw, mix_d = _delta_primal(blk_spec.mixer, x1, S, exact)
                if blk_spec.n1 is not None and r1 is not None and not exact:
                    mix_d = _delta_scores_norm(mix_d, blk_spec.n1, h_a, r1, S, work)
                mix_map = mix_d
            else:
                at = blk_spec.mixer
                cos_t, sin_t = _resolve_rope_tables(at, h_a, T, work)
                base_m = causal_mask if at.causal else bidir_mask
                if at.sliding_window is not None:
                    if both is not None:
                        mask = base_m.unsqueeze(0).expand(B, T, tp).masked_fill(both, 0.0)
                    else:
                        mask = base_m.unsqueeze(0)
                    mask = mask.masked_fill(s_idx <= t_idx - at.sliding_window, float("-inf")).unsqueeze(1)
                else:
                    mask = base_m.unsqueeze(0).unsqueeze(0)
                a_raw, mix_a = _attention_primal(at, x1, cos_t, sin_t, mask, S, exact)
                if (mix_a.wqn is None or mix_a.wkn is None or mix_a.sg is not None) and blk_spec.n1 is not None and r1 is not None and not exact:
                    mix_a = _scores_norm(mix_a, blk_spec.n1, h_a, r1, S, work)
                mix_map = mix_a
            a_in = a_raw.to(work)
            if blk_spec.post1 is not None:
                a, rp1 = _normed_spec(blk_spec.post1, a_in, work)
            else:
                a = a_in
        else:
            a_in = torch.zeros_like(h_a)
            a = a_in

        a_scaled = a * blk_spec.attn_gain if blk_spec.attn_gain != 1.0 else a
        if inject_resid is not None and (blk_spec.layer_idx, "attn") in inject_resid:
            a_scaled = a_scaled + _align_inject(inject_resid[(blk_spec.layer_idx, "attn")], B, T, dev, work)

        if is_bar:
            partial = a_scaled if (opens or partial is None) else (partial + a_scaled)
            h_mid, r_mlp = _route_primal(blk_spec.mlp_router, [*bank, partial], S, work)
        else:
            h_mid = h if blk_spec.parallel else (h + a_scaled)

        if cov_callback is not None:
            cov_callback(
                "mid",
                blk_spec.layer_idx,
                h_mid[:, S:].reshape(N_tot, d_model),
                bool(blk_spec.n2 is not None and blk_spec.n2.centred),
            )

        x2, r2 = _normed_spec(blk_spec.n2, h_mid, work)
        mlp_map: DenseMLP | MoE | None = None
        rp2: torch.Tensor | None = None
        if blk_spec.mlp is not None:
            if isinstance(blk_spec.mlp, MoESpec):
                z_raw, mlp_m = _moe_primal(blk_spec.mlp, x2, S, exact)
                if blk_spec.n2 is not None and r2 is not None and not exact:
                    mlp_m = _moe_scores_norm(mlp_m, blk_spec.n2, h_mid, r2, S, work)
                mlp_map = mlp_m
            else:
                z_raw, mlp_d = _dense_primal(blk_spec.mlp, x2, S, exact)
                mlp_map = mlp_d
            z_in = z_raw.to(work)
            if blk_spec.post2 is not None:
                z, rp2 = _normed_spec(blk_spec.post2, z_in, work)
            else:
                z = z_in
        else:
            z_in = torch.zeros_like(h_mid)
            z = z_in

        z_scaled = z * blk_spec.mlp_gain if blk_spec.mlp_gain != 1.0 else z
        if inject_resid is not None and (blk_spec.layer_idx, "mlp") in inject_resid:
            z_scaled = z_scaled + _align_inject(inject_resid[(blk_spec.layer_idx, "mlp")], B, T, dev, work)

        scalar_t: torch.Tensor | None = None
        if blk_spec.scalar is not None:
            scalar_t = (
                blk_spec.scalar.to(device=dev, dtype=work).reshape(())
                if isinstance(blk_spec.scalar, torch.Tensor)
                else torch.tensor(float(blk_spec.scalar), device=dev, dtype=work)
            )

        if is_bar:
            assert partial is not None
            partial = partial + z_scaled
            if closes:
                bank.append(partial)
                partial = None
            h_out = h_mid
        else:
            h_out = h_mid + z_scaled
            if blk_spec.parallel:
                h_out = h_out + a_scaled
            if scalar_t is not None:
                h_out = h_out * scalar_t

        maps.append(
            Layer(
                n1=_norm_map_spec(blk_spec.n1, h_a, r1, S, exact, work),
                mix=mix_map,
                post1=_norm_map_spec(blk_spec.post1, a_in, rp1, S, exact, work),
                n2=_norm_map_spec(blk_spec.n2, h_mid, r2, S, exact, work),
                mlp=mlp_map,
                post2=_norm_map_spec(blk_spec.post2, z_in, rp2, S, exact, work),
                s=scalar_t,
                parallel=blk_spec.parallel,
                fp8=fp8,
                r_attn=r_attn,
                r_mlp=r_mlp,
                opens=opens,
                closes=closes,
                attn_gain=blk_spec.attn_gain,
                mlp_gain=blk_spec.mlp_gain,
                n_rows=N_tot,
                d_model=d_model,
                device=dev,
                dtype=dt,
            )
        )
        h = h_out

    if is_bar and maps and n_run == n_total_layers:
        final_srcs = bank if partial is None else [*bank, partial]
        h, r_readout = _route_primal(spec.readout_router, final_srcs, S, work)
        maps[-1] = maps[-1]._replace(r_readout=r_readout)

    if cov_callback is not None:
        cov_callback(
            "in",
            len(maps),
            h[:, S:].reshape(N_tot, d_model),
            bool(spec.final_norm is not None and spec.final_norm.centred),
        )

    return maps, h


@torch.no_grad()
def linearize(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    *,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    skip_first: int = 16,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    cov_callback: CovCallback | None = None,
    fp8: bool = False,
    max_layer: int | None = None,
) -> list[Layer]:
    """Run the primal with TF32 disabled and return each decoder layer's linear map."""
    with no_tf32():
        return _run(
            model_or_spec,
            inputs,
            embeds=embeds,
            block=block,
            skip_first=skip_first,
            first=first,
            drop_last=drop_last,
            rules=rules,
            inject_resid=inject_resid,
            cov_callback=cov_callback,
            fp8=fp8,
            max_layer=max_layer,
        )[0]


# ------------------------------------------------------------------ host offloading

@dataclass
class _Offload:
    device: torch.device
    keep: int
    host: dict[int, list[tuple[torch.Tensor, torch.Tensor]]]
    on: int | None = None
    stream: Any = None
    prefetched: int | None = None
    prefetched_ts: list[torch.Tensor] | None = None
    ready: Any = None


def offload(model: nn.Module, device: torch.device | str, keep: int) -> nn.Module:
    """Keep layers ``0..keep-1`` on ``device`` and stream layers ``keep..`` from pinned host RAM."""
    dev = torch.device(device)
    layers = get_layers(model)
    layer_param_ids = {id(p) for layer in layers for p in layer.parameters()}
    layer_buf_ids = {id(b) for layer in layers for b in layer.buffers()}
    for p in model.parameters():
        if id(p) not in layer_param_ids:
            p.data = p.data.to(dev)
    for b in model.buffers():
        if id(b) not in layer_buf_ids:
            b.data = b.data.to(dev)
    host: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for i, layer in enumerate(layers):
        if i < keep:
            layer.to(dev)
            continue
        ts: list[torch.Tensor] = [*layer.parameters(), *layer.buffers()]
        if dev.type == "cuda":
            for t in ts:
                t.data = t.data.pin_memory()
        host[i] = [(t, t.data) for t in ts]
    stream = torch.cuda.Stream(dev) if dev.type == "cuda" else None
    setattr(model, "_offload", _Offload(dev, keep, host, stream=stream))
    return model


def prefetch(model: nn.Module, i: int) -> None:
    """Asynchronously prefetch offloaded layer ``i`` onto the GPU copy stream."""
    o: _Offload | None = getattr(model, "_offload", None)
    if o is None or o.stream is None or i < o.keep or i not in o.host or o.on == i or o.prefetched == i:
        return
    if o.prefetched is not None:
        o.prefetched = o.prefetched_ts = o.ready = None
    ev = torch.cuda.Event()
    o.stream.wait_stream(torch.cuda.current_stream(o.device))
    with torch.cuda.stream(o.stream):
        ts = [h.to(o.device, non_blocking=True) for _, h in o.host[i]]
        ev.record(o.stream)
    o.prefetched, o.prefetched_ts, o.ready = i, ts, ev


def resident(model: nn.Module, i: int) -> None:
    """Ensure offloaded layer ``i`` is resident on GPU, returning the previous streamed layer to host."""
    o: _Offload | None = getattr(model, "_offload", None)
    if o is None or i < o.keep or o.on == i:
        return
    layers = get_layers(model)
    if o.on is not None:
        prev_layer = layers[o.on]
        mix_mod = module(prev_layer, parts(prev_layer).mixer)
        if mix_mod is not None and hasattr(mix_mod, "_qkv_cat_cache"):
            delattr(mix_mod, "_qkv_cat_cache")
        for t, h in o.host[o.on]:
            t.data = h
    if o.prefetched == i and o.prefetched_ts is not None and o.ready is not None:
        cur = torch.cuda.current_stream(o.device)
        cur.wait_event(o.ready)
        for (t, _), g in zip(o.host[i], o.prefetched_ts):
            g.record_stream(cur)
            t.data = g
        o.prefetched = o.prefetched_ts = o.ready = None
    else:
        o.prefetched = o.prefetched_ts = o.ready = None
        for t, h in o.host[i]:
            t.data = h.to(o.device, non_blocking=True)
    o.on = i


# ------------------------------------------------------------------ FP8 quantization & composed maps

def _fp8_scale(w: torch.Tensor) -> torch.Tensor:
    key = (w.device, w._version)
    cached = getattr(w, "_fp8_scale_cache", None)
    if cached is None or cached[0] != key:
        s = w.abs().amax().float().clamp_min(1e-12) / 448.0
        setattr(w, "_fp8_scale_cache", (key, s))
        return s
    return cached[1]


def quantize_mix_fp8(m: Layer, seed: torch.Tensor, *, vjp: bool = False) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Quantize a layer's mixer projections to unbiased SR-FP8 once per layer and document."""
    mix = m.mix
    if mix is None:
        return {}
    if isinstance(mix, DeltaNet):
        names: tuple[str, ...] = ("w_qkv", "w_z", "w_out")
    else:
        base = ("wo",) + (
            ("wqkv",)
            if mix.wqkv is not None
            else ("wq", "wk") + (("wv",) if mix.wv is not None else ()) + (("w_gate",) if mix.w_gate is not None else ())
        )
        names = base
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for n in names:
        w = getattr(mix, n)
        sc = _fp8_scale(w)
        out[n + "_t" if vjp else n] = cuda_kernels.sr_fp8(w.T if vjp else w, seed, scale=sc)
    return out


def mix_jvp(
    m: Layer,
    X: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Push tangents ``X`` ``[k, N, d]`` through a layer's mixer (``n1``, mixer, ``post1``)."""
    dt = _dtype(m)
    work = promote_work_dtype(dt)
    if m.mix is None:
        return torch.zeros_like(X, dtype=work)
    rescale = dt == torch.float16
    xn = _nj(m.n1, X.to(work))
    c = (m.mix.rx * X.to(work)).mean(dim=-1, keepdim=True) if m.mix.rx is not None else None
    fn = _attn_jvp if isinstance(m.mix, Attention) else _delta_jvp
    if rescale:
        sc = xn.abs().amax(dim=(1, 2), keepdim=True)
        if c is not None:
            sc = torch.maximum(sc, c.abs().amax(dim=(1, 2), keepdim=True))
        sc = sc.clamp_min(1e-30)
        a = fn(m.mix, (xn / sc).to(dt), fp8_w, seed, c=None if c is None else c / sc) * sc  # type: ignore[arg-type]
    else:
        a = fn(m.mix, xn.to(dt), fp8_w, seed, c=c)  # type: ignore[arg-type]
    return a if m.post1 is None else _nj(m.post1, a)


def mix_vjp(
    m: Layer,
    G: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pull cotangents ``G`` ``[k, N, d]`` back through a layer's mixer (``post1``, mixer, ``n1``)."""
    dt = _dtype(m)
    work = promote_work_dtype(dt)
    if m.mix is None:
        return torch.zeros_like(G, dtype=work)
    rescale = dt == torch.float16
    g = G.to(work) if m.post1 is None else _nt(m.post1, G.to(work))
    fn = _attn_vjp if isinstance(m.mix, Attention) else _delta_vjp
    if rescale:
        sc = g.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
        gx, e = fn(m.mix, g / sc, fp8_w, seed, split_rx=True)  # type: ignore[arg-type]
        gx = gx * sc
        if e is not None:
            e = e * sc
    else:
        gx, e = fn(m.mix, g, fp8_w, seed, split_rx=True)  # type: ignore[arg-type]
    if e is None or m.mix.rx is None:
        return _nt(m.n1, gx)
    return _nt(m.n1, gx) + e * m.mix.rx / m.mix.rx.shape[-1]


def moe_jvp_layer(m: Layer, X: torch.Tensor) -> torch.Tensor:
    """Push tangents ``X`` ``[k, N, d]`` through an MoE layer's MLP (``n2``, MoE, ``post2``)."""
    if not isinstance(m.mlp, MoE):
        raise TypeError(f"moe_jvp_layer requires MoE layer, got {type(m.mlp).__name__}")
    dt = _dtype(m)
    work = promote_work_dtype(dt)
    rescale = dt == torch.float16
    xm = _nj(m.n2, X.to(work))
    if m.mlp.rx is not None:
        xm = torch.cat((xm, (m.mlp.rx * X.to(work)).mean(dim=-1, keepdim=True)), dim=-1)
    z = _scaled(lambda x: _moe_jvp(m.mlp, x), xm, dt, rescale=rescale)  # type: ignore[arg-type]
    return z if m.post2 is None else _nj(m.post2, z)


def moe_vjp_layer(m: Layer, G: torch.Tensor) -> torch.Tensor:
    """Pull cotangents ``G`` ``[k, N, d]`` back through an MoE layer's MLP (``post2``, MoE, ``n2``)."""
    if not isinstance(m.mlp, MoE):
        raise TypeError(f"moe_vjp_layer requires MoE layer, got {type(m.mlp).__name__}")
    dt = _dtype(m)
    work = promote_work_dtype(dt)
    rescale = dt == torch.float16
    gz = G.to(work) if m.post2 is None else _nt(m.post2, G.to(work))
    gm = _scaled(lambda x: _moe_vjp(m.mlp, x), gz, rescale=rescale)  # type: ignore[arg-type]
    if m.mlp.rx is not None:
        return _nt(m.n2, gm[..., :-1]) + gm[..., -1:] * m.mlp.rx / m.mlp.rx.shape[-1]
    return _nt(m.n2, gm)


def _mlp_layer_jvp(m: Layer, mid: torch.Tensor) -> torch.Tensor:
    dt = _dtype(m)
    work = promote_work_dtype(dt)
    if m.mlp is None:
        return torch.zeros_like(mid, dtype=work)
    if isinstance(m.mlp, MoE):
        return moe_jvp_layer(m, mid)
    rescale = dt == torch.float16
    xm = _nj(m.n2, mid.to(work))
    mlp_map = m.mlp
    z = _scaled(lambda x: _mlp_jvp(mlp_map, x), xm, dt, rescale=rescale)
    return z if m.post2 is None else _nj(m.post2, z)


def _mlp_layer_vjp(m: Layer, G: torch.Tensor) -> torch.Tensor:
    dt = _dtype(m)
    work = promote_work_dtype(dt)
    if m.mlp is None:
        return torch.zeros_like(G, dtype=work)
    if isinstance(m.mlp, MoE):
        return moe_vjp_layer(m, G)
    rescale = dt == torch.float16
    gz = G.to(work) if m.post2 is None else _nt(m.post2, G.to(work))
    mlp_map = m.mlp
    gm = _scaled(lambda x: _mlp_vjp(mlp_map, x), gz, rescale=rescale)
    return _nt(m.n2, gm)


def jvp(m: Layer, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Push tangents ``X`` ``[k, N, d]`` through one decoder layer; returns ``(out, mid)``."""
    work = promote_work_dtype(_dtype(m))
    Xw = X.to(work)
    a = mix_jvp(m, Xw)
    if m.attn_gain != 1.0:
        a = a * m.attn_gain
    mid = Xw if m.parallel else (Xw + a)
    z = _mlp_layer_jvp(m, mid)
    if m.mlp_gain != 1.0:
        z = z * m.mlp_gain
    out = mid + z
    if m.parallel:
        out = out + a
    return (out if m.s is None else out * m.s), mid


def vjp(
    m: Layer,
    G: torch.Tensor,
    mid_seed: torch.Tensor | None = None,
    row_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pull cotangents ``G`` ``[k, N, d]`` back through one decoder layer.

    Returns ``(g_in, mid_mean, in_mean)``.
    """
    work = promote_work_dtype(_dtype(m))
    Gw = G.to(work)

    def mean_rows(t: torch.Tensor) -> torch.Tensor:
        return t.mean(dim=1) if row_w is None else (t * row_w[:, None]).sum(dim=1)

    if m.s is not None:
        Gw = Gw * m.s
    gm = _mlp_layer_vjp(m, Gw * m.mlp_gain if m.mlp_gain != 1.0 else Gw)
    if m.parallel:
        ga = mix_vjp(m, Gw * m.attn_gain if m.attn_gain != 1.0 else Gw)
        Gw = Gw + gm + ga
        if mid_seed is not None:
            Gw = Gw + mid_seed.to(work)
        est = mean_rows(Gw)
        return Gw, est, est
    Gw = Gw + gm
    if mid_seed is not None:
        Gw = Gw + mid_seed.to(work)
    mid = mean_rows(Gw)
    ga = mix_vjp(m, Gw * m.attn_gain if m.attn_gain != 1.0 else Gw)
    Gw = Gw + ga
    return Gw, mid, mean_rows(Gw)


def stack_jvp(maps: Sequence[Layer], X: torch.Tensor) -> torch.Tensor:
    """Push tangents ``X`` ``[k, N, d]`` through an entire stack of linearized layers (including BAR)."""
    if not maps:
        return X
    is_bar = any(m.r_attn is not None or m.r_mlp is not None or m.r_readout is not None for m in maps)
    work = promote_work_dtype(_dtype(maps[0]))
    cur = X.to(work)
    if not is_bar:
        for m in maps:
            cur, _ = jvp(m, cur)
        return cur

    bank: list[torch.Tensor] = [cur]
    partial: torch.Tensor | None = None
    for m in maps:
        attn_srcs = bank if (m.opens or partial is None) else [*bank, partial]
        dx_a = router_jvp(m.r_attn, attn_srcs)
        da = mix_jvp(m, dx_a)
        if m.attn_gain != 1.0:
            da = da * m.attn_gain
        partial = da if (m.opens or partial is None) else (partial + da)
        dx_mid = router_jvp(m.r_mlp, [*bank, partial])
        dz = _mlp_layer_jvp(m, dx_mid)
        if m.mlp_gain != 1.0:
            dz = dz * m.mlp_gain
        partial = partial + dz
        if m.closes:
            bank.append(partial)
            partial = None
    final_srcs = bank if partial is None else [*bank, partial]
    return router_jvp(maps[-1].r_readout, final_srcs)


def stack_vjp(maps: Sequence[Layer], G: torch.Tensor) -> torch.Tensor:
    """Pull cotangents ``G`` ``[k, N, d]`` back through an entire stack of linearized layers (including BAR)."""
    if not maps:
        return G
    is_bar = any(m.r_attn is not None or m.r_mlp is not None or m.r_readout is not None for m in maps)
    work = promote_work_dtype(_dtype(maps[0]))
    cur = G.to(work)
    if not is_bar:
        for m in reversed(maps):
            cur, _, _ = vjp(m, cur)
        return cur

    # Replay cell topology to size the bank accurately.
    n_bank = 1
    has_partial = False
    for m in maps:
        has_partial = True
        if m.closes:
            n_bank += 1
            has_partial = False

    g_bank: list[torch.Tensor] = [torch.zeros_like(cur) for _ in range(n_bank)]
    g_partial: torch.Tensor | None = torch.zeros_like(cur) if has_partial else None
    final_dsts = g_bank if g_partial is None else [*g_bank, g_partial]
    router_vjp(maps[-1].r_readout, cur, final_dsts)
    if g_partial is not None:
        g_bank = final_dsts[:-1]
        g_partial = final_dsts[-1]
    else:
        g_bank = final_dsts

    for m in reversed(maps):
        if m.closes:
            g_partial = g_bank.pop()
        assert g_partial is not None
        g_dz = g_partial
        g_p1 = g_partial.clone()
        g_mid = _mlp_layer_vjp(m, g_dz * m.mlp_gain if m.mlp_gain != 1.0 else g_dz)
        mlp_dsts = [*g_bank, g_p1]
        router_vjp(m.r_mlp, g_mid, mlp_dsts)
        g_bank = mlp_dsts[:-1]
        g_p1 = mlp_dsts[-1]

        g_da = g_p1
        g_a = mix_vjp(m, g_da * m.attn_gain if m.attn_gain != 1.0 else g_da)
        if m.opens:
            router_vjp(m.r_attn, g_a, g_bank)
            g_partial = None
        else:
            attn_dsts = [*g_bank, g_p1.clone()]
            router_vjp(m.r_attn, g_a, attn_dsts)
            g_bank = attn_dsts[:-1]
            g_partial = attn_dsts[-1]

    return g_bank[0]


__all__ = [
    "CovCallback",
    "_Offload",
    "_fp8_scale",
    "_run",
    "jvp",
    "linearize",
    "mix_jvp",
    "mix_vjp",
    "moe_jvp_layer",
    "moe_vjp_layer",
    "offload",
    "prefetch",
    "quantize_mix_fp8",
    "resident",
    "rows",
    "stack_jvp",
    "stack_vjp",
    "vjp",
]
