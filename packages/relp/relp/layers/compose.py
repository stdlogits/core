"""Whole-stack RelP linearization, host offloading, and composed JVP/VJP sweeps."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from relp._device import no_tf32, promote_work_dtype
from relp.adapters import (
    _is_conv1d_proj,
    _resolve_config,
    block_to_spec,
    decoder_stack,
    from_module,
    get_layers,
    module,
    parts,
    proj_weight,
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


def _apply_gain(x: torch.Tensor, gain: float | torch.Tensor) -> torch.Tensor:
    if isinstance(gain, torch.Tensor):
        return x * gain.to(device=x.device, dtype=x.dtype)
    return x * gain if gain != 1.0 else x


def _normalize_gain(
    gain: float | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> float | torch.Tensor:
    """Keep Python ``1.0`` sentinel for unit gain; convert non-1.0 gains to 0-D tensors on ``device``."""
    if isinstance(gain, torch.Tensor):
        return gain.detach().to(device=device, dtype=dtype).reshape(())
    val = float(gain)
    if val == 1.0:
        return 1.0
    return torch.tensor(val, device=device, dtype=dtype)


def rows(maps: Sequence[Layer]) -> tuple[int, int, torch.device]:
    """``(N_total, d, device)``: valid row count, residual width, and device of linearized ``maps``."""
    m = maps[0]
    if m.n_rows > 0 and m.d_model > 0 and m.device is not None:
        return m.n_rows, m.d_model, m.device
    for n in (m.n1, m.post1, m.n2, m.post2):
        if n is not None and n.a.shape[1] > 1:
            return int(n.a.shape[0]), int(n.a.shape[1]), n.a.device
    for n in (m.n1, m.post1, m.n2, m.post2):
        if n is not None:
            d = 0
            if isinstance(m.mix, Attention):
                d = int(m.mix.wo.shape[0])
            elif isinstance(m.mix, DeltaNet):
                d = int(m.mix.w_out.shape[0])
            elif isinstance(m.mlp, DenseMLP):
                d = int(m.mlp.wd.shape[0])
            elif isinstance(m.mlp, MoE):
                d = int(m.mlp.w_r.shape[1])
            return int(n.a.shape[0]), (d if d > 0 else int(n.a.shape[1])), n.a.device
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
        c = at.rope_tables[0].to(device=h_ref.device, dtype=work)
        s = at.rope_tables[1].to(device=h_ref.device, dtype=work)
    elif at.rotary_fn is not None:
        pos = torch.arange(T, device=h_ref.device).unsqueeze(0)
        c_raw, s_raw = at.rotary_fn(h_ref[:1], pos)
        c, s = c_raw[0].to(work), s_raw[0].to(work)
    else:
        empty = h_ref.new_ones((T, 1, 0), dtype=work)
        return empty, empty

    if c.ndim == 2:
        return c[:T].unsqueeze(1), s[:T].unsqueeze(1)
    if c.ndim == 3:
        if c.shape[1] == 1 and c.shape[0] >= T:
            return c[:T], s[:T]
        if c.shape[0] == 1 and c.shape[1] >= T:
            return c[0, :T].unsqueeze(1), s[0, :T].unsqueeze(1)
        return c[:T], s[:T]
    if c.ndim == 4 and c.shape[0] == 1:
        return c[0, :T], s[0, :T]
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
    offload_state: _Offload | None = getattr(model_or_spec, "_offload", None) if is_mod else None
    has_offload = offload_state is not None
    spec = from_module(model_or_spec, skip_blocks=has_offload) if is_mod else model_or_spec
    if is_mod and not fp8:
        fp8 = bool(getattr(model_or_spec, "_fp8", False))

    offload_layers: nn.ModuleList | None = None
    offload_cfg: Any = None
    offload_rot_mod: nn.Module | None = None
    offload_by_type = False
    offload_lt: Any = None
    if has_offload and isinstance(model_or_spec, nn.Module):
        offload_stack = decoder_stack(model_or_spec)
        offload_layers = get_layers(model_or_spec)
        offload_cfg = _resolve_config(model_or_spec, offload_stack)
        rot_raw = getattr(offload_stack, "rotary_emb", None)
        offload_rot_mod = rot_raw if isinstance(rot_raw, nn.Module) else None
        offload_by_type = (
            offload_rot_mod is not None
            and "layer_type" in inspect.signature(offload_rot_mod.forward).parameters
        )
        offload_lt = getattr(offload_cfg, "layer_types", None) if offload_cfg is not None else None

    n_total_layers = len(offload_layers) if (has_offload and offload_layers is not None) else len(spec.blocks)
    if max_layer is not None:
        if max_layer < 0 or max_layer >= n_total_layers:
            raise ValueError(f"max_layer {max_layer} out of range [0, {n_total_layers})")
        n_run = max_layer + 1
    else:
        n_run = n_total_layers

    if has_offload and offload_state is not None and spec.embed_weight is None and isinstance(model_or_spec, nn.Module):
        first_p = next(model_or_spec.parameters(), None)
        dev = offload_state.device
        dt = first_p.dtype if first_p is not None else (inputs if embeds is None else embeds).dtype
    else:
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
    bidir_mask: torch.Tensor | None = None
    rope_cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}

    both: torch.Tensor | None = None
    if block is not None:
        blk_t = block.to(device=dev, dtype=torch.bool)
        if blk_t.ndim == 1:
            blk_t = blk_t.unsqueeze(0)
        blk_t = blk_t[:, :-1] if drop_last else blk_t
        if blk_t[:, :S].any():
            raise ValueError(f"bidirectional block starts before first valid position {S}")
        both = F.pad(blk_t[:, :, None] & blk_t[:, None, :], (0, tp - T))  # [B, T, Tp]

    if S > 0 and not has_offload:
        for blk_check in spec.blocks[:n_run]:
            if isinstance(blk_check.mixer, AttentionSpec) and not blk_check.mixer.causal:
                raise ValueError(f"bidirectional attention (causal=False) requires first/skip_first=0, got {S}")

    is_bar = spec.readout_router is not None or spec.routing_block_size > 0 or any(
        b.attn_router is not None or b.mlp_router is not None for b in spec.blocks
    )
    bank: list[torch.Tensor] = [h] if is_bar else []
    partial: torch.Tensor | None = None
    maps: list[Layer] = []

    for i in range(n_run):
        if has_offload and isinstance(model_or_spec, nn.Module) and offload_layers is not None:
            assert offload_state is not None
            if i >= offload_state.keep:
                resident(model_or_spec, i)
            if i + 1 < n_run and i + 1 >= offload_state.keep:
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
                rotary_takes_layer_type=offload_by_type,
            )
        else:
            blk_spec = spec.blocks[i]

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
                reuse_u = blk_spec.n1 is not None and r1 is not None and blk_spec.n1.bias is None and not exact
                a_raw, mix_d = _delta_primal(blk_spec.mixer, x1, S, exact, save_scores_u=reuse_u)
                if blk_spec.n1 is not None and r1 is not None and not exact:
                    mix_d = _delta_scores_norm(mix_d, blk_spec.n1, h_a, r1, S, work, reuse_pre_u=reuse_u)
                if (
                    has_offload
                    and offload_state is not None
                    and offload_layers is not None
                    and i >= offload_state.keep
                ):
                    mix_mod = module(offload_layers[i], parts(offload_layers[i]).mixer)
                    if mix_mod is not None and not hasattr(mix_mod, "in_proj_qkv") and hasattr(mix_mod, "q_proj"):
                        qw = proj_weight(cast(nn.Module, mix_mod.q_proj))
                        kw = proj_weight(cast(nn.Module, mix_mod.k_proj))
                        vw = proj_weight(cast(nn.Module, mix_mod.v_proj))
                        mix_d = mix_d._replace(w_qkv=None, w_qkv_parts=(qw, kw, vw))
                        if hasattr(mix_mod, "_qkv_cat_cache"):
                            delattr(mix_mod, "_qkv_cat_cache")
                mix_map = mix_d
            else:
                at = blk_spec.mixer
                if S > 0 and not at.causal:
                    raise ValueError(f"bidirectional attention (causal=False) requires first/skip_first=0, got {S}")
                if at.rope_tables is not None:
                    rope_key: Any = ("tables", id(at.rope_tables[0]), id(at.rope_tables[1]))
                elif at.rotary_fn is not None:
                    rope_key = getattr(at.rotary_fn, "_rope_cache_key", id(at.rotary_fn))
                else:
                    rope_key = None
                cached_rope = rope_cache.get(rope_key)
                if cached_rope is None:
                    cached_rope = _resolve_rope_tables(at, h_a, T, work)
                    rope_cache[rope_key] = cached_rope
                cos_t, sin_t = cached_rope
                if at.causal:
                    base_m = causal_mask
                else:
                    if bidir_mask is None:
                        bidir_mask = torch.zeros((T, tp), device=dev, dtype=work).masked_fill(s_idx >= T, float("-inf"))
                    base_m = bidir_mask
                if both is not None:
                    mask = base_m.unsqueeze(0).expand(B, T, tp).masked_fill(both, 0.0)
                else:
                    mask = base_m.unsqueeze(0)
                if at.sliding_window is not None:
                    mask = mask.masked_fill(s_idx <= t_idx - at.sliding_window, float("-inf"))
                mask = mask.unsqueeze(1)
                need_sn = (
                    (at.q_norm is None or at.k_norm is None or at.is_gated)
                    and blk_spec.n1 is not None
                    and r1 is not None
                    and not exact
                )
                reuse_u = need_sn and blk_spec.n1 is not None and blk_spec.n1.bias is None
                a_raw, mix_a = _attention_primal(at, x1, cos_t, sin_t, mask, S, exact, save_scores_u=reuse_u)
                if need_sn and blk_spec.n1 is not None and r1 is not None:
                    mix_a = _scores_norm(mix_a, blk_spec.n1, h_a, r1, S, work, reuse_pre_u=reuse_u)
                mix_map = mix_a
            a_in = a_raw.to(work)
            if blk_spec.post1 is not None:
                a, rp1 = _normed_spec(blk_spec.post1, a_in, work)
            else:
                a = a_in
        else:
            a_in = torch.zeros_like(h_a)
            a = a_in

        a_scaled = _apply_gain(a, blk_spec.attn_gain)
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
                reuse_u2 = blk_spec.n2 is not None and r2 is not None and blk_spec.n2.bias is None and not exact
                z_raw, mlp_m = _moe_primal(blk_spec.mlp, x2, S, exact, save_scores_u=reuse_u2)
                if blk_spec.n2 is not None and r2 is not None and not exact:
                    mlp_m = _moe_scores_norm(mlp_m, blk_spec.n2, h_mid, r2, S, work, reuse_pre_u=reuse_u2)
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

        z_scaled = _apply_gain(z, blk_spec.mlp_gain)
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
            h_out = bank[-1] if partial is None else partial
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
                attn_gain=_normalize_gain(blk_spec.attn_gain, dev, work),
                mlp_gain=_normalize_gain(blk_spec.mlp_gain, dev, work),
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
    conv1d_t: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = field(default_factory=dict)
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
    conv1d_t: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    for i, layer in enumerate(layers):
        if i < keep:
            layer.to(dev)
            continue
        ts: list[torch.Tensor] = [*layer.parameters(), *layer.buffers()]
        for t in ts:
            if t.data.device.type != "cpu":
                t.data = t.data.to("cpu")
            if dev.type == "cuda":
                t.data = t.data.pin_memory()
        host[i] = [(t, t.data) for t in ts]
        c_entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for sub in layer.modules():
            if _is_conv1d_proj(sub):
                w = cast(torch.Tensor, getattr(sub, "weight"))
                h_t = w.data.T
                wt = h_t.detach()
                setattr(sub, "_offload_weight_t", wt)
                c_entries.append((wt, w, h_t))
        if c_entries:
            conv1d_t[i] = c_entries
    stream = torch.cuda.Stream(dev) if dev.type == "cuda" else None
    setattr(model, "_offload", _Offload(dev, keep, host, conv1d_t=conv1d_t, stream=stream))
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
        for wt, _, h_t in o.conv1d_t.get(o.on, ()):
            wt.data = h_t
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
    for wt, t, _ in o.conv1d_t.get(i, ()):
        wt.data = t.data.T
    o.on = i


# ------------------------------------------------------------------ FP8 quantization & composed maps

def _fp8_scale(w: torch.Tensor) -> torch.Tensor:
    if w.is_inference():
        return w.abs().amax().float().clamp_min(1e-12) / 448.0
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
        if isinstance(mix, DeltaNet) and n == "w_qkv" and mix.w_qkv is None:
            assert mix.w_qkv_parts is not None
            w = torch.cat(mix.w_qkv_parts, dim=0)
        else:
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
    fn = _attn_jvp if isinstance(m.mix, Attention) else _delta_jvp
    if m.n1 is None and m.mix.rx is None and not rescale:
        a = fn(m.mix, X if X.dtype == dt else X.to(dt), fp8_w, seed, c=None)  # type: ignore[arg-type]
    else:
        Xw = X if X.dtype == work else X.to(work)
        xn = _nj(m.n1, Xw)
        c = (m.mix.rx * Xw).mean(dim=-1, keepdim=True) if m.mix.rx is not None else None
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
    fn = _attn_vjp if isinstance(m.mix, Attention) else _delta_vjp
    if m.post1 is None and not rescale:
        g = G
    else:
        Gw = G if G.dtype == work else G.to(work)
        g = Gw if m.post1 is None else _nt(m.post1, Gw)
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
    Xw = X if X.dtype == work else X.to(work)
    xm = _nj(m.n2, Xw)
    c = (m.mlp.rx * Xw).mean(dim=-1, keepdim=True) if m.mlp.rx is not None else None
    if rescale:
        sc = xm.abs().amax(dim=(1, 2), keepdim=True)
        if c is not None:
            sc = torch.maximum(sc, c.abs().amax(dim=(1, 2), keepdim=True))
        sc = sc.clamp_min(1e-30)
        z = _moe_jvp(m.mlp, (xm / sc).to(dt), c=None if c is None else c / sc) * sc
    else:
        z = _moe_jvp(m.mlp, xm if xm.dtype == dt else xm.to(dt), c=c)
    return z if m.post2 is None else _nj(m.post2, z)


def moe_vjp_layer(m: Layer, G: torch.Tensor) -> torch.Tensor:
    """Pull cotangents ``G`` ``[k, N, d]`` back through an MoE layer's MLP (``post2``, MoE, ``n2``)."""
    if not isinstance(m.mlp, MoE):
        raise TypeError(f"moe_vjp_layer requires MoE layer, got {type(m.mlp).__name__}")
    dt = _dtype(m)
    work = promote_work_dtype(dt)
    rescale = dt == torch.float16
    Gw = G if G.dtype == work else G.to(work)
    gz = Gw if m.post2 is None else _nt(m.post2, Gw)
    if rescale:
        sc = gz.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
        gm, e = cast(tuple[torch.Tensor, torch.Tensor | None], _moe_vjp(m.mlp, gz / sc, split_rx=True))
        gm = gm * sc
        if e is not None:
            e = e * sc
    else:
        gm, e = cast(tuple[torch.Tensor, torch.Tensor | None], _moe_vjp(m.mlp, gz, split_rx=True))
    if e is None or m.mlp.rx is None:
        return _nt(m.n2, gm)
    return _nt(m.n2, gm) + e * m.mlp.rx / m.mlp.rx.shape[-1]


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
    a = _apply_gain(mix_jvp(m, Xw), m.attn_gain)
    mid = Xw if m.parallel else (Xw + a)
    z = _apply_gain(_mlp_layer_jvp(m, mid), m.mlp_gain)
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
    gm = _mlp_layer_vjp(m, _apply_gain(Gw, m.mlp_gain))
    if m.parallel:
        ga = mix_vjp(m, _apply_gain(Gw, m.attn_gain))
        Gw = Gw + gm + ga
        if mid_seed is not None:
            Gw = Gw + mid_seed.to(work)
        est = mean_rows(Gw)
        return Gw, est, est
    Gw = Gw + gm
    if mid_seed is not None:
        Gw = Gw + mid_seed.to(work)
    mid = mean_rows(Gw)
    ga = mix_vjp(m, _apply_gain(Gw, m.attn_gain))
    Gw = Gw + ga
    return Gw, mid, mean_rows(Gw)


def _vjp_step(m: Layer, G: torch.Tensor) -> torch.Tensor:
    """One non-BAR layer VJP step without computing unused mean-row estimates."""
    work = promote_work_dtype(_dtype(m))
    Gw = G.to(work)
    if m.s is not None:
        Gw = Gw * m.s
    gm = _mlp_layer_vjp(m, _apply_gain(Gw, m.mlp_gain))
    if m.parallel:
        ga = mix_vjp(m, _apply_gain(Gw, m.attn_gain))
        return Gw + gm + ga
    Gw = Gw + gm
    ga = mix_vjp(m, _apply_gain(Gw, m.attn_gain))
    return Gw + ga


def stack_jvp(maps: Sequence[Layer], X: torch.Tensor) -> torch.Tensor:
    """Push tangents ``X`` ``[k, N, d]`` through an entire stack of linearized layers (including BAR)."""
    if not maps:
        return X
    is_bar = any(
        m.opens or m.closes or m.r_attn is not None or m.r_mlp is not None or m.r_readout is not None
        for m in maps
    )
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
        da = _apply_gain(mix_jvp(m, dx_a), m.attn_gain)
        partial = da if (m.opens or partial is None) else (partial + da)
        dx_mid = router_jvp(m.r_mlp, [*bank, partial])
        dz = _apply_gain(_mlp_layer_jvp(m, dx_mid), m.mlp_gain)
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
    is_bar = any(
        m.opens or m.closes or m.r_attn is not None or m.r_mlp is not None or m.r_readout is not None
        for m in maps
    )
    work = promote_work_dtype(_dtype(maps[0]))
    cur = G.to(work)
    if not is_bar:
        for m in reversed(maps):
            cur = _vjp_step(m, cur)
        return cur

    # Replay cell topology to size the bank and resolve effective opens accurately.
    n_bank = 1
    has_partial = False
    eff_opens: list[bool] = []
    for m in maps:
        eff_opens.append(m.opens or (not has_partial))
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

    for m, opens_i in zip(reversed(maps), reversed(eff_opens)):
        if m.closes:
            g_partial = g_bank.pop()
        if g_partial is None:
            g_partial = torch.zeros_like(cur)
        g_dz = g_partial
        g_p1 = g_partial
        g_mid = _mlp_layer_vjp(m, _apply_gain(g_dz, m.mlp_gain))
        mlp_dsts = [*g_bank, g_p1]
        router_vjp(m.r_mlp, g_mid, mlp_dsts)
        g_bank = mlp_dsts[:-1]
        g_p1 = mlp_dsts[-1]

        g_da = g_p1
        g_a = mix_vjp(m, _apply_gain(g_da, m.attn_gain))
        if opens_i:
            router_vjp(m.r_attn, g_a, g_bank)
            g_partial = None
        else:
            attn_dsts = [*g_bank, g_p1]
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
