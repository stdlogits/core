"""Comprehensive Phase-1 pure-PyTorch bKDA (vector-decay Kimi Delta Attention) tests for relp."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest
import torch
import torch.nn as nn
from relp.adapters import deltanet_to_spec, from_module
from relp.conservative import TraceMode, _ConservativeDeltaNetFn, trace
from relp.layers import linearize, mix_jvp, mix_vjp, stack_jvp, stack_vjp
from relp.layers.deltanet import (
    _conv_eager,
    _delta_primal,
    _vec_apply,
    _vec_apply_t,
    _vec_gram,
    delta_pattern,
    delta_pattern_prefix,
    delta_pattern_suffix_key,
)
from relp.layers.norms import DeltaNet
from relp.ops import _ChunkedDeltaRuleFn, relp_deltanet, relp_norm, relp_swiglu
from relp.rules import Rules, check_layer, relp_rules
from relp.spec import BlockSpec, DeltaNetSpec, DenseMLPSpec, NormSpec, StackSpec
from sprout.blocks import BKDAMixer
from sprout.hf import SproutConfig, SproutForCausalLM
from sprout.models import BKDATransformer, HybridTransformer, OrganismConfig

DTYPE = torch.float64


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(
    shape: tuple[int, ...],
    g: torch.Generator,
    dtype: torch.dtype = DTYPE,
    scale: float = 0.25,
) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=dtype) * scale


def _make_norm(d: int, g: torch.Generator, dtype: torch.dtype = DTYPE) -> NormSpec:
    return NormSpec(weight=1.0 + _randn((d,), g, dtype, 0.2), eps=1e-6, centred=False)


def _make_bkda_spec(
    d: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    K: int,
    g: torch.Generator,
    dtype: torch.dtype = DTYPE,
    *,
    gate_act: str = "sigmoid",
    beta_scale: float = 2.0,
    bilinear: bool = True,
    decay_lower_bound: float | None = None,
    weightless_out_norm: bool = False,
) -> DeltaNetSpec:
    C = 2 * hk * dk + hv * dv
    B_mat = (
        torch.eye(dk, dtype=dtype).unsqueeze(0).expand(hk, dk, dk).clone()
        + _randn((hk, dk, dk), g, dtype, 0.15)
        if bilinear
        else None
    )
    return DeltaNetSpec(
        w_qkv=_randn((C, d), g, dtype),
        w_z=_randn((hv * dv, d), g, dtype),
        w_a=_randn((hv * dk, d), g, dtype),
        w_b=_randn((hv, d), g, dtype),
        w_out=_randn((d, hv * dv), g, dtype),
        conv_w=_randn((C, K), g, dtype, 0.35),
        A_log=_randn((hv,), g, dtype, 0.2),
        dt_bias=_randn((hv * dk,), g, dtype, 0.2),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=None if weightless_out_norm else _make_norm(dv, g, dtype),
        B=B_mat,
        gate_act="sigmoid" if gate_act == "sigmoid" else "silu",
        beta_scale=beta_scale,
        eps=1e-6,
        vector_decay=True,
        decay_lower_bound=decay_lower_bound,
    )


def _spec_to_double(spec: DeltaNetSpec) -> DeltaNetSpec:
    out_n = (
        NormSpec(
            weight=None if spec.out_norm.weight is None else spec.out_norm.weight.double(),
            eps=spec.out_norm.eps,
            centred=spec.out_norm.centred,
            bias=None if spec.out_norm.bias is None else spec.out_norm.bias.double(),
            offset=spec.out_norm.offset,
        )
        if spec.out_norm is not None
        else None
    )
    return replace(
        spec,
        w_qkv=spec.w_qkv.double(),
        w_z=spec.w_z.double(),
        w_a=spec.w_a.double(),
        w_b=spec.w_b.double(),
        w_out=spec.w_out.double(),
        conv_w=spec.conv_w.double(),
        A_log=spec.A_log.double(),
        dt_bias=spec.dt_bias.double(),
        out_norm=out_n,
        B=None if spec.B is None else spec.B.double(),
    )


def _seq_vec_delta_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Reference O(T) sequential vector-decay delta rule on [B, Hv, T, ...] tensors."""
    B, hv, T, dk = q.shape
    dv = v.shape[-1]
    S = q.new_zeros((B, hv, dk, dv))
    outs: list[torch.Tensor] = []
    for t in range(T):
        S = S * g[:, :, t].exp().unsqueeze(-1)
        k_t = k[:, :, t]
        v_t = v[:, :, t]
        q_t = q[:, :, t]
        b_t = beta[:, :, t].unsqueeze(-1)
        res = v_t - torch.einsum("bhkv,bhk->bhv", S, k_t)
        S = S + torch.einsum("bhk,bhv->bhkv", b_t * k_t, res)
        outs.append(torch.einsum("bhk,bhkv->bhv", q_t, S))
    return torch.stack(outs, dim=2)


def _dense_vec_gram_ref(a: torch.Tensor, b: torch.Tensor, G: torch.Tensor, *, strict: bool) -> torch.Tensor:
    C = G.shape[-2]
    diff = G[..., :, None, :] - G[..., None, :, :]
    t = torch.arange(C, device=G.device)[:, None]
    s = torch.arange(C, device=G.device)[None, :]
    mask = (s < t) if strict else (s <= t)
    dec = diff.masked_fill(~mask.unsqueeze(-1), float("-inf")).exp()
    return torch.einsum("...td,...tsd,...sd->...ts", a, dec, b)


# ---------------------------------------------------------------------------
# 1. Helper primitives (_vec_gram, _vec_apply, _vec_apply_t) + hard-reset fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("C", [0, 1, 2, 5, 16, 32])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("hard_reset", [False, True])
def test_vec_gram_and_apply_exact_vs_dense(C: int, strict: bool, hard_reset: bool) -> None:
    g = _gen(100 + C + (10 if strict else 0) + (20 if hard_reset else 0))
    dtype = torch.float32 if hard_reset else torch.float64
    a = _randn((2, 3, C, 4), g, dtype, 0.5)
    b = _randn((2, 3, C, 4), g, dtype, 0.5)
    P = _randn((2, 3, C, C), g, dtype, 0.5)
    step = -torch.rand((2, 3, C, 4), generator=g, dtype=dtype) * (40.0 if hard_reset else 0.3)
    G = step.cumsum(dim=-2)

    got_gram = _vec_gram(a, b, G, strict=strict, leaf=(2 if hard_reset else None))
    ref_gram = _dense_vec_gram_ref(a, b, G, strict=strict)
    assert torch.isfinite(got_gram).all()
    atol = 1e-5 if hard_reset else 1e-12
    assert torch.allclose(got_gram, ref_gram, atol=atol, rtol=atol)

    diff = G[..., :, None, :] - G[..., None, :, :]
    t = torch.arange(C)[:, None]
    s = torch.arange(C)[None, :]
    mask = (s < t) if strict else (s <= t)
    dec = diff.masked_fill(~mask.unsqueeze(-1), float("-inf")).exp()
    P_m = P.tril(-1 if strict else 0)

    got_app = _vec_apply(P, b, G, strict=strict, leaf=(2 if hard_reset else None))
    ref_app = torch.einsum("...ts,...tsd,...sd->...td", P_m, dec, b)
    assert torch.isfinite(got_app).all()
    assert torch.allclose(got_app, ref_app, atol=atol, rtol=atol)

    got_app_t = _vec_apply_t(P, a, G, strict=strict, leaf=(2 if hard_reset else None))
    ref_app_t = torch.einsum("...ts,...tsd,...td->...sd", P_m, dec, a)
    assert torch.isfinite(got_app_t).all()
    assert torch.allclose(got_app_t, ref_app_t, atol=atol, rtol=atol)


# ---------------------------------------------------------------------------
# 2. Adapters + Primal Parity against Sprout BKDAMixer / BKDATransformer / SproutForCausalLM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
@pytest.mark.parametrize("use_bilinear", [True, False])
def test_bkda_mixer_adapter_and_primal_parity(
    decay_lower_bound: float | None,
    use_bilinear: bool,
) -> None:
    torch.manual_seed(42)
    d, B, T = 16, 2, 37  # multi-chunk, non-multiple of 32
    mixer = BKDAMixer(
        d_model=d,
        n_heads=2,
        head_dim=4,
        n_v_heads=4,
        v_head_dim=3,
        conv_size=4,
        use_bilinear=use_bilinear,
        decay_lower_bound=decay_lower_bound,
        safe_gate=(decay_lower_bound is not None),
    ).double()
    if mixer.qk_bilinear is not None:
        with torch.no_grad():
            mixer.qk_bilinear.add_(torch.randn_like(mixer.qk_bilinear) * 0.2)

    spec = deltanet_to_spec(mixer)
    assert spec.vector_decay is True
    assert spec.decay_lower_bound == decay_lower_bound
    assert spec.num_k_heads == 2 and spec.num_v_heads == 4
    assert spec.head_k_dim == 4 and spec.head_v_dim == 3

    x = torch.randn(B, T, d, dtype=DTYPE)
    with torch.no_grad():
        y_sprout = mixer(x)
        y_ops = relp_deltanet(x, spec, rules="standard")
        y_primal, _ = _delta_primal(spec, x, S=0, exact=True)

    assert torch.allclose(y_ops, y_sprout, atol=1e-11, rtol=1e-11)
    assert torch.allclose(y_primal, y_sprout, atol=1e-11, rtol=1e-11)


def test_bkda_adapter_validates_decay_lower_bound_and_bias() -> None:
    mixer = BKDAMixer(d_model=8, n_heads=2, head_dim=4)
    mixer.decay_lower_bound = 1.0
    with pytest.raises(ValueError, match="decay_lower_bound"):
        deltanet_to_spec(mixer)

    model = BKDATransformer(
        OrganismConfig(
            arch="bkda",
            vocab_size=16,
            d_model=8,
            n_layers=1,
            n_heads=2,
            mlp_dim=16,
            seq_len=16,
            use_bar=False,
        )
    )
    blk0 = model.blocks[0]
    attn0 = cast(BKDAMixer, blk0.attn)
    attn0.f_proj = nn.Linear(8, 8, bias=True)
    with pytest.raises(ValueError, match="f_proj bias"):
        deltanet_to_spec(attn0)
    with pytest.raises(ValueError, match="f_proj bias"):
        check_layer(blk0)


@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
def test_sprout_bkda_models_from_module_and_relp_rules_parity(decay_lower_bound: float | None) -> None:
    torch.manual_seed(7)
    cfg_bkda = OrganismConfig(
        arch="bkda",
        vocab_size=24,
        d_model=16,
        n_layers=2,
        n_heads=2,
        gdn_head_dim=4,
        gdn_v_heads=4,
        gdn_v_head_dim=3,
        mlp_dim=24,
        seq_len=48,
        use_bar=False,
        causal=True,
        kda_decay_lower_bound=decay_lower_bound,
        kda_safe_gate=(decay_lower_bound is not None),
    )
    cfg_hyb = OrganismConfig(
        arch="hybrid",
        linear_mixer="bkda",
        vocab_size=24,
        d_model=16,
        n_layers=2,
        n_heads=2,
        btga_head_dim=4,
        gdn_head_dim=4,
        gdn_v_heads=4,
        gdn_v_head_dim=3,
        mlp_dim=24,
        seq_len=48,
        use_bar=False,
        causal=True,
        kda_decay_lower_bound=decay_lower_bound,
        kda_safe_gate=(decay_lower_bound is not None),
    )
    hf_model = SproutForCausalLM(
        SproutConfig(
            vocab_size=24,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=4,
            intermediate_size=24,
            linear_mixer="kda",
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=4,
            linear_value_head_dim=3,
            layer_types=["linear_attention", "full_attention"],
            kda_decay_lower_bound=decay_lower_bound,
            kda_safe_gate=(decay_lower_bound is not None),
            rms_norm_eps=1e-5,
        )
    ).double()

    models: list[tuple[str, nn.Module]] = [
        ("BKDATransformer", BKDATransformer(cfg_bkda).double()),
        ("HybridTransformer_bkda", HybridTransformer(cfg_hyb).double()),
        ("SproutForCausalLM_kda", hf_model),
    ]

    ids = torch.randint(0, 24, (2, 12))
    for name, model in models:
        model.eval()
        spec = from_module(model)
        assert any(isinstance(b.mixer, DeltaNetSpec) and b.mixer.vector_decay for b in spec.blocks), name
        maps = linearize(model, ids, skip_first=2, drop_last=False, rules="relp")
        assert len(maps) == 2

        emb_w = spec.embed_weight
        assert emb_w is not None
        x_base = torch.nn.functional.embedding(ids, emb_w)
        if spec.embed_pos_weight is not None:
            x_base = x_base + spec.embed_pos_weight[: ids.shape[1]].unsqueeze(0).to(x_base.dtype)
        x_in = x_base.detach().requires_grad_(True)

        def _forward_pre_norm(h_in: torch.Tensor, _m: nn.Module = model) -> torch.Tensor:
            if isinstance(_m, SproutForCausalLM):
                captured: list[torch.Tensor] = []
                handle = _m.model.norm.register_forward_pre_hook(
                    lambda _mod, args: captured.append(cast(torch.Tensor, args[0]))
                )
                try:
                    _m.model(inputs_embeds=h_in)
                finally:
                    handle.remove()
                return captured[0]
            assert isinstance(_m, (BKDATransformer, HybridTransformer))
            h = h_in
            for blk in _m.blocks:
                h = blk([h], None, opens=True)
            return h

        with relp_rules(model, rules="relp"):
            y_patched = _forward_pre_norm(x_in)
            g_out = torch.randn_like(y_patched)
            g_out[:, :2] = 0.0
            (gx_patched,) = torch.autograd.grad(y_patched, x_in, grad_outputs=g_out)

        g_flat = g_out[:, 2:].reshape(1, -1, x_in.shape[-1])
        gx_maps = stack_vjp(maps, g_flat).reshape(2, 10, x_in.shape[-1])
        assert torch.allclose(gx_maps, gx_patched[:, 2:], atol=1e-10, rtol=1e-10), f"{name} VJP mismatch"


# ---------------------------------------------------------------------------
# 3. _ChunkedDeltaRuleFn exact forward + backward parity (FP64 & FP32 hard-reset)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [17, 32, 37])
def test_chunked_delta_rule_fn_vector_decay_fp64_parity(T: int) -> None:
    g = _gen(200 + T)
    B, hv, dk, dv = 2, 3, 4, 5
    q = _randn((B, hv, T, dk), g, DTYPE, 0.4).requires_grad_(True)
    k = _randn((B, hv, T, dk), g, DTYPE, 0.4).requires_grad_(True)
    v = _randn((B, hv, T, dv), g, DTYPE, 0.4).requires_grad_(True)
    log_g = (-torch.rand((B, hv, T, dk), generator=g, dtype=DTYPE) * 0.4).requires_grad_(True)
    beta = (torch.rand((B, hv, T), generator=g, dtype=DTYPE) * 1.8).requires_grad_(True)

    y_chunk = cast(torch.Tensor, _ChunkedDeltaRuleFn.apply(q, k, v, log_g, beta))
    go = _randn((B, hv, T, dv), g, DTYPE, 0.5)
    grads_chunk = torch.autograd.grad(y_chunk, (q, k, v, log_g, beta), grad_outputs=go)

    q2, k2, v2, g2, b2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, log_g, beta)]
    y_ref = _seq_vec_delta_ref(q2, k2, v2, g2, b2)
    grads_ref = torch.autograd.grad(y_ref, (q2, k2, v2, g2, b2), grad_outputs=go)

    assert torch.allclose(y_chunk, y_ref, atol=1e-11, rtol=1e-11)
    for name, gc, gr in zip(("q", "k", "v", "g", "beta"), grads_chunk, grads_ref, strict=True):
        assert torch.allclose(gc, gr, atol=1e-11, rtol=1e-11), f"grad {name} mismatch"


def test_chunked_delta_rule_fn_vector_decay_fp32_hard_reset_stability() -> None:
    g = _gen(299)
    B, hv, T, dk, dv = 1, 2, 37, 4, 3
    q = _randn((B, hv, T, dk), g, torch.float32, 0.4).requires_grad_(True)
    k = _randn((B, hv, T, dk), g, torch.float32, 0.4).requires_grad_(True)
    v = _randn((B, hv, T, dv), g, torch.float32, 0.4).requires_grad_(True)
    log_g = (-torch.rand((B, hv, T, dk), generator=g, dtype=torch.float32) * 10.0).requires_grad_(True)
    beta = (torch.rand((B, hv, T), generator=g, dtype=torch.float32) * 1.5).requires_grad_(True)

    y_chunk = cast(torch.Tensor, _ChunkedDeltaRuleFn.apply(q, k, v, log_g, beta))
    go = _randn((B, hv, T, dv), g, torch.float32, 0.5)
    grads_chunk = torch.autograd.grad(y_chunk, (q, k, v, log_g, beta), grad_outputs=go)

    q64, k64, v64, g64, b64 = [t.detach().double().requires_grad_(True) for t in (q, k, v, log_g, beta)]
    y_ref = _seq_vec_delta_ref(q64, k64, v64, g64, b64)
    grads_ref = torch.autograd.grad(y_ref, (q64, k64, v64, g64, b64), grad_outputs=go.double())

    assert torch.isfinite(y_chunk).all()
    assert torch.allclose(y_chunk.double(), y_ref, atol=1e-5, rtol=1e-5)
    for name, gc, gr in zip(("q", "k", "v", "g", "beta"), grads_chunk, grads_ref, strict=True):
        assert torch.isfinite(gc).all(), f"non-finite grad {name}"
        assert torch.allclose(gc.double(), gr, atol=1e-4, rtol=1e-4), f"hard-reset grad {name} mismatch"


# ---------------------------------------------------------------------------
# 4. FP64 brute-force Jacobian parity for relp.layers (JVP & VJP, relp & standard)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rules", ["relp", "standard"])
@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
@pytest.mark.parametrize("gate_act", ["sigmoid", "silu"])
@pytest.mark.parametrize("T,S,B", [(9, 0, 1), (10, 3, 2), (37, 2, 1)])
def test_bkda_layers_jvp_vjp_fp64_jacobian_parity(
    rules: Rules,
    decay_lower_bound: float | None,
    gate_act: str,
    T: int,
    S: int,
    B: int,
) -> None:
    g = _gen(300 + T + S * 7 + B * 13 + (0 if rules == "relp" else 50) + (0 if decay_lower_bound is None else 100))
    d = 8
    spec_dn = _make_bkda_spec(
        d=d,
        hk=2,
        hv=4,
        dk=3,
        dv=5,
        K=3,
        g=g,
        dtype=DTYPE,
        gate_act=gate_act,
        beta_scale=2.0,
        bilinear=True,
        decay_lower_bound=decay_lower_bound,
    )
    n1 = _make_norm(d, g, DTYPE)
    mlp = DenseMLPSpec(wg=_randn((10, d), g), wu=_randn((10, d), g), wd=_randn((d, 10), g))
    n2 = _make_norm(d, g, DTYPE)
    stack = StackSpec(blocks=(BlockSpec(0, spec_dn, mlp, n1=n1, n2=n2),), d_model=d)

    h0 = _randn((B, T, d), g, DTYPE, 0.6)
    maps = linearize(stack, h0, skip_first=S, drop_last=False, rules=rules)
    N = T - S
    N_tot = B * N

    def _mix_fn(h_valid: torch.Tensor) -> torch.Tensor:
        h_full = torch.cat((h0[:, :S], h_valid), dim=1) if S > 0 else h_valid
        x1 = relp_norm(h_full, n1, rules=rules)
        sx1 = relp_norm(h_full, n1, rules="standard")
        return relp_deltanet(x1, spec_dn, scores_x=sx1, rules=rules)[:, S:]

    def _block_fn(h_valid: torch.Tensor) -> torch.Tensor:
        h_full = torch.cat((h0[:, :S], h_valid), dim=1) if S > 0 else h_valid
        x1 = relp_norm(h_full, n1, rules=rules)
        sx1 = relp_norm(h_full, n1, rules="standard")
        h_mid = h_full + relp_deltanet(x1, spec_dn, scores_x=sx1, rules=rules)
        x2 = relp_norm(h_mid, n2, rules=rules)
        return (h_mid + relp_swiglu(x2, mlp, rules=rules))[:, S:]

    k_dir = 3
    dirs_in = _randn((k_dir, B, N, d), g, DTYPE, 0.5)
    dirs_out = _randn((k_dir, B, N, d), g, DTYPE, 0.5)

    h_val = h0[:, S:].detach()
    for i in range(k_dir):
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(h_val, dirs_in[i])
            _, ref_mix_jvp_raw = torch.autograd.forward_ad.unpack_dual(_mix_fn(dual))
        _, ref_mix_vjp_raw = torch.autograd.functional.vjp(_mix_fn, (h_val,), dirs_out[i])
        ref_mix_jvp = cast(torch.Tensor, ref_mix_jvp_raw)
        ref_mix_vjp = cast(tuple[torch.Tensor, ...], ref_mix_vjp_raw)[0]
        got_mix_jvp = mix_jvp(maps[0], dirs_in[i : i + 1].reshape(1, N_tot, d)).reshape(B, N, d)
        got_mix_vjp = mix_vjp(maps[0], dirs_out[i : i + 1].reshape(1, N_tot, d)).reshape(B, N, d)
        assert torch.allclose(got_mix_jvp, ref_mix_jvp, atol=1e-10, rtol=1e-10)
        assert torch.allclose(got_mix_vjp, ref_mix_vjp, atol=1e-10, rtol=1e-10)

    got_jvp = stack_jvp(maps, dirs_in.reshape(k_dir, N_tot, d))
    got_vjp = stack_vjp(maps, dirs_out.reshape(k_dir, N_tot, d))
    lhs = (got_jvp * dirs_out.reshape(k_dir, N_tot, d)).sum(dim=(1, 2))
    rhs = (dirs_in.reshape(k_dir, N_tot, d) * got_vjp).sum(dim=(1, 2))
    assert torch.allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(h_val, dirs_in[0])
        _, ref_blk_jvp0_raw = torch.autograd.forward_ad.unpack_dual(_block_fn(dual))
    ref_blk_jvp0 = cast(torch.Tensor, ref_blk_jvp0_raw)
    assert torch.allclose(got_jvp[0].reshape(B, N, d), ref_blk_jvp0, atol=1e-10, rtol=1e-10)


def test_bkda_layers_fp32_hard_reset_recursive_fallback_jvp_vjp() -> None:
    """Force vec_midpoint_safe=False in FP32 and verify finite, accurate JVP/VJP vs FP64."""
    g = _gen(404)
    d, T = 8, 37
    spec32 = _make_bkda_spec(d, hk=2, hv=2, dk=4, dv=4, K=3, g=g, dtype=torch.float32, decay_lower_bound=None)
    spec32 = replace(
        spec32,
        dt_bias=torch.full_like(spec32.dt_bias, 12.0),
        A_log=torch.full_like(spec32.A_log, 1.5),
    )
    spec64 = _spec_to_double(spec32)
    n1_32 = _make_norm(d, g, torch.float32)
    n1_64 = NormSpec(weight=None if n1_32.weight is None else n1_32.weight.double(), eps=n1_32.eps)
    st32 = StackSpec(blocks=(BlockSpec(0, spec32, None, n1=n1_32),), d_model=d)
    st64 = StackSpec(blocks=(BlockSpec(0, spec64, None, n1=n1_64),), d_model=d)

    h32 = _randn((1, T, d), g, torch.float32, 0.5)
    maps32 = linearize(st32, h32, skip_first=0, drop_last=False, rules="relp")
    maps64 = linearize(st64, h32.double(), skip_first=0, drop_last=False, rules="relp")
    assert isinstance(maps32[0].mix, DeltaNet)
    assert maps32[0].mix.vec_leaf == 2

    v32 = _randn((2, T, d), g, torch.float32, 0.4)
    j32 = stack_jvp(maps32, v32)
    v32_back = stack_vjp(maps32, v32)
    j64 = stack_jvp(maps64, v32.double())
    v64_back = stack_vjp(maps64, v32.double())
    assert torch.isfinite(j32).all() and torch.isfinite(v32_back).all()
    assert torch.allclose(j32.double(), j64, atol=1e-4, rtol=1e-4)
    assert torch.allclose(v32_back.double(), v64_back, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. Conservative Euler tracing (freeze_routing & slots, short & chunked T)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["freeze_routing", "slots"])
@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
@pytest.mark.parametrize("gate_act", ["sigmoid", "silu"])
@pytest.mark.parametrize("T", [8, 37])
def test_bkda_conservative_euler_conservation(
    mode: TraceMode,
    decay_lower_bound: float | None,
    gate_act: str,
    T: int,
) -> None:
    g = _gen(500 + T + (0 if mode == "freeze_routing" else 17) + (0 if decay_lower_bound is None else 31))
    d, V = 12, 24
    stack = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_bkda_spec(
                    d,
                    hk=2,
                    hv=4,
                    dk=3,
                    dv=3,
                    K=3,
                    g=g,
                    dtype=DTYPE,
                    gate_act=gate_act,
                    beta_scale=2.0,
                    bilinear=True,
                    decay_lower_bound=decay_lower_bound,
                ),
                DenseMLPSpec(wg=_randn((16, d), g), wu=_randn((16, d), g), wd=_randn((d, 16), g)),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
        ),
        d_model=d,
        embed_weight=_randn((V, d), g, DTYPE, 0.7),
        final_norm=_make_norm(d, g),
        unembed_weight=_randn((V, d), g, DTYPE, 0.5),
    )
    ids = torch.randint(0, V, (1, T), generator=g)
    tr = trace(
        stack,
        ids,
        target_pos=T - 1,
        target_token=3,
        mode=mode,
        capture_internals=(T == 8 or mode == "freeze_routing"),
    )
    err = abs(float(tr.conservation_error))
    assert err < 1e-10, f"Euler conservation error too large ({mode}, lb={decay_lower_bound}, T={T}): {err}"
    assert torch.isfinite(tr.emb_relevance).all()
    if mode == "slots":
        assert 0 in tr.query_relevance and 0 in tr.key_relevance
        assert float(tr.query_relevance[0].abs().sum().item()) > 0.0
        assert float(tr.key_relevance[0].abs().sum().item()) > 0.0


def test_bkda_conservative_chunked_matches_short_path_exactly() -> None:
    """Confirm _ConservativeDeltaNetFn produces identical forward & grads to dense path."""
    g = _gen(612)
    B, hv, T, dk, dv = 2, 3, 20, 4, 3
    for slots in (False, True):
        Q = _randn((B, hv, T, dk), g, DTYPE, 0.4).requires_grad_(True)
        K = _randn((B, hv, T, dk), g, DTYPE, 0.4).requires_grad_(True)
        V = _randn((B, hv, T, dv), g, DTYPE, 0.4).requires_grad_(True)
        beta = torch.rand((B, hv, T), generator=g, dtype=DTYPE) * 1.8
        log_g = -torch.rand((B, hv, T, dk), generator=g, dtype=DTYPE) * 0.3
        go = _randn((B, hv, T, dv), g, DTYPE, 0.5)

        out_fn = cast(torch.Tensor, _ConservativeDeltaNetFn.apply(Q, K, V, beta, log_g, slots))
        grads_fn = torch.autograd.grad(out_fn, (Q, K, V) if slots else (V,), grad_outputs=go)

        Q2 = Q.detach().clone().requires_grad_(True)
        K2 = K.detach().clone().requires_grad_(True)
        V2 = V.detach().clone().requires_grad_(True)
        gc = log_g.cumsum(dim=2)
        eye = torch.eye(T, dtype=DTYPE)
        Lm = eye + beta[..., None] * _vec_gram(K2.detach(), K2.detach(), gc, strict=True)
        M = torch.linalg.solve_triangular(Lm, eye.expand_as(Lm), upper=False, unitriangular=True) * beta[..., None, :]
        U = M @ V2
        W0 = _vec_gram(Q2.detach(), K2.detach(), gc, strict=False)
        out_ref = W0 @ U
        if slots:
            U0 = U.detach()
            o_lin = (
                _vec_gram(Q2, K2.detach(), gc, strict=False) @ U0
                + _vec_gram(Q2.detach(), K2, gc, strict=False) @ U0
                + W0 @ U
            ) / 3.0
            out_ref = out_ref.detach() + (o_lin - o_lin.detach())
        grads_ref = torch.autograd.grad(out_ref, (Q2, K2, V2) if slots else (V2,), grad_outputs=go)

        assert torch.allclose(out_fn, out_ref, atol=1e-11, rtol=1e-11)
        for gf, gr in zip(grads_fn, grads_ref, strict=True):
            assert torch.allclose(gf, gr, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# 6. delta_pattern, delta_pattern_prefix, delta_pattern_suffix_key parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
@pytest.mark.parametrize("P", [0, 5])
def test_bkda_delta_pattern_and_prefix_suffix_parity(decay_lower_bound: float | None, P: int) -> None:
    g = _gen(700 + P + (0 if decay_lower_bound is None else 11))
    d, D, B, S = 12, 2, 2, 6
    spec = _make_bkda_spec(
        d, hk=2, hv=4, dk=3, dv=4, K=3, g=g, dtype=DTYPE, bilinear=True, decay_lower_bound=decay_lower_bound
    )
    x_pre = _randn((D, P, d), g, DTYPE, 0.5)
    x_suf = _randn((D * B, S, d), g, DTYPE, 0.5)

    x_pre_rep = x_pre[:, None].expand(D, B, P, d).reshape(D * B, P, d)
    x_full = torch.cat((x_pre_rep, x_suf), dim=1)

    pat = delta_pattern(spec, x_full, need_gate=True, need_u=True)
    assert pat.A.shape == (D * B, 4, P + S, P + S)
    assert pat.gate is not None
    mixed = torch.nn.functional.linear(x_full, spec.w_qkv)
    c = _conv_eager(mixed, spec.conv_w)
    v = torch.nn.functional.silu(c)[..., 2 * spec.key_dim :].view(D * B, P + S, 4, 4)
    o = (pat.A @ v.transpose(1, 2)).transpose(1, 2)
    y_pat = torch.nn.functional.linear((o * pat.gate).reshape(D * B, P + S, -1), spec.w_out)
    y_ops = relp_deltanet(x_full, spec, rules="standard")
    assert torch.allclose(y_pat, y_ops, atol=1e-11, rtol=1e-11)

    pre = delta_pattern_prefix(spec, x_pre)
    got_key = delta_pattern_suffix_key(spec, pre, x_suf)
    A_after = pat.A[:, :, P + 1 :, :]
    ref_key = (A_after[..., P].abs() / A_after.abs().sum(dim=-1).clamp_min(1e-30)).mean(dim=-1)
    assert torch.allclose(got_key, ref_key, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# 7. Edge cases: T=0, T=1, and MPS execution parity
# ---------------------------------------------------------------------------


def test_bkda_edge_cases_t0_and_t1() -> None:
    g = _gen(800)
    d = 8
    spec = _make_bkda_spec(d, hk=2, hv=2, dk=4, dv=4, K=3, g=g, dtype=DTYPE, decay_lower_bound=-5.0)
    x0 = torch.empty((1, 0, d), dtype=DTYPE)
    assert relp_deltanet(x0, spec).shape == (1, 0, d)
    pat0 = delta_pattern(spec, x0)
    assert pat0.A.shape == (1, 2, 0, 0)

    x1 = _randn((2, 1, d), g, DTYPE, 0.5)
    y1 = relp_deltanet(x1, spec, rules="relp")
    assert y1.shape == (2, 1, d) and torch.isfinite(y1).all()
    maps1 = linearize(StackSpec(blocks=(BlockSpec(0, spec, None),), d_model=d), x1, skip_first=0, drop_last=False)
    v1 = _randn((1, 2, d), g, DTYPE, 0.5)
    assert torch.isfinite(stack_jvp(maps1, v1)).all()
    assert torch.isfinite(stack_vjp(maps1, v1)).all()


def test_bkda_head_k_dim_1_and_bf16_scores_norm() -> None:
    from sprout.blocks import BGDNMixer

    torch.manual_seed(91)
    m_kda1 = BKDAMixer(d_model=8, n_heads=2, head_dim=1, n_v_heads=4, v_head_dim=2, decay_lower_bound=-5.0).double()
    m_gdn1 = BGDNMixer(d_model=8, n_heads=2, head_dim=1, n_v_heads=4, v_head_dim=2).double()
    s_kda1 = deltanet_to_spec(m_kda1)
    s_gdn1 = deltanet_to_spec(m_gdn1)
    assert s_kda1.vector_decay is True
    assert s_gdn1.vector_decay is False
    x1 = torch.randn(2, 10, 8, dtype=DTYPE)
    assert torch.allclose(relp_deltanet(x1, s_kda1, rules="standard"), m_kda1(x1), atol=1e-11, rtol=1e-11)
    assert torch.allclose(relp_deltanet(x1, s_gdn1, rules="standard"), m_gdn1(x1), atol=1e-11, rtol=1e-11)

    # BF16 exercises dt != work and non-reused _delta_scores_norm
    cfg = OrganismConfig(
        arch="bkda",
        vocab_size=24,
        d_model=16,
        n_layers=2,
        n_heads=2,
        gdn_heads=2,
        gdn_head_dim=4,
        gdn_v_heads=4,
        gdn_v_head_dim=3,
        mlp_dim=24,
        seq_len=48,
        use_bar=False,
        causal=True,
        kda_decay_lower_bound=-5.0,
        kda_safe_gate=True,
    )
    m_bf16 = BKDATransformer(cfg).to(torch.bfloat16).eval()
    ids = torch.randint(0, 24, (2, 37))
    maps_bf = linearize(m_bf16, ids, skip_first=5, drop_last=False, rules="relp")
    v = torch.randn(2, 64, 16, dtype=torch.float32)
    jb = stack_jvp(maps_bf, v)
    vb = stack_vjp(maps_bf, v)
    assert torch.isfinite(jb).all() and torch.isfinite(vb).all()
    lhs = (jb * v).sum(dim=(1, 2))
    rhs = (v * vb).sum(dim=(1, 2))
    assert torch.allclose(lhs, rhs, atol=5e-2, rtol=5e-2)


def test_r1_fused_bkda_delta_parts_and_relp_rules() -> None:
    """M1 regression: fused in_proj_qkv / in_proj_a bKDA matches between deltanet_to_spec and relp_rules."""
    from relp.rules import delta_parts

    class _FusedBKDA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d, hk, hv, dk, dv, K = 8, 2, 4, 3, 4, 3
            C = 2 * hk * dk + hv * dv
            self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim = hk, hv, dk, dv
            self.in_proj_qkv = nn.Linear(d, C, bias=False)
            self.in_proj_z = nn.Linear(d, hv * dv, bias=False)
            self.in_proj_b = nn.Linear(d, hv, bias=False)
            self.in_proj_a = nn.Linear(d, hv * dk, bias=False)
            self.out_proj = nn.Linear(hv * dv, d, bias=False)
            self.conv1d = nn.Conv1d(C, C, K, groups=C, bias=False)
            self.A_log = nn.Parameter(torch.zeros(hv))
            self.dt_bias = nn.Parameter(torch.zeros(hv * dk))
            self.norm = nn.RMSNorm(dv)
            self.allow_neg_eigval = True
            self.gate_act = "sigmoid"
            self.decay_lower_bound = -5.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _Blk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(8)
            self.linear_attn = _FusedBKDA()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, self.linear_attn(self.input_layernorm(x)))

    class _Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Blk()])

    m = _Stack().double()
    la = cast(nn.Module, cast(nn.Module, m.layers[0]).linear_attn)
    spec = deltanet_to_spec(la)
    dp = delta_parts(la)
    assert spec.vector_decay is True
    assert dp.vector_decay is True
    assert dp.decay_lower_bound == -5.0

    from relp.adapters import norm_to_spec

    x = torch.randn(1, 6, 8, dtype=DTYPE, requires_grad=True)
    with relp_rules(m, rules="relp"):
        y_patch = cast(nn.Module, m.layers[0])(x)
    x_norm = relp_norm(
        x.detach(),
        norm_to_spec(cast(nn.RMSNorm, cast(nn.Module, m.layers[0]).input_layernorm)),
        rules="relp",
    )
    y_ops = relp_deltanet(x_norm, spec, rules="relp")
    assert torch.allclose(y_patch, y_ops, atol=1e-11, rtol=1e-11)


def test_r1_once_differentiable_rejects_double_backward() -> None:
    """M2 regression: create_graph=True on chunked bKDA must raise instead of silently dropping HVP."""
    torch.manual_seed(0)
    spec = deltanet_to_spec(
        BKDAMixer(6, 1, head_dim=3, n_v_heads=2, v_head_dim=3, conv_size=2, decay_lower_bound=-5.0).double()
    )
    x = torch.randn(1, 20, 6, dtype=DTYPE, requires_grad=True)
    y = relp_deltanet(x, spec, rules="standard")
    with pytest.raises(RuntimeError, match="higher-order differentiation|create_graph"):
        torch.autograd.grad(y.sum(), x, create_graph=True)


@pytest.mark.parametrize("C", [1, 2, 5, 16, 32])
@pytest.mark.parametrize("leaf", [2, 4, 16, 32])
def test_r1_vec_primitives_leading_dim_broadcasting(C: int, leaf: int) -> None:
    """L1 regression: leading broadcast dims on G > a/b/P/x/y match dense reference across all leaf sizes."""
    g = _gen(900 + C * 37 + leaf)
    a = _randn((1, C, 4), g, DTYPE, 0.5)
    b = _randn((1, C, 4), g, DTYPE, 0.5)
    P = _randn((1, C, C), g, DTYPE, 0.5)
    G = (-torch.rand((3, C, 4), generator=g, dtype=DTYPE) * 0.4).cumsum(dim=-2)

    for strict in (False, True):
        got_g = _vec_gram(a, b, G, strict=strict, leaf=leaf)
        ref_g = _dense_vec_gram_ref(a, b, G, strict=strict)
        assert got_g.shape == (3, C, C)
        assert torch.allclose(got_g, ref_g, atol=1e-11, rtol=1e-11)

        diff = G[..., :, None, :] - G[..., None, :, :]
        t = torch.arange(C)[:, None]
        s = torch.arange(C)[None, :]
        mask = (s < t) if strict else (s <= t)
        dec = diff.masked_fill(~mask.unsqueeze(-1), float("-inf")).exp()
        P_m = P.tril(-1 if strict else 0)

        got_a = _vec_apply(P, b, G, strict=strict, leaf=leaf)
        ref_a = torch.einsum("...ts,...tsd,...sd->...td", P_m, dec, b)
        assert got_a.shape == (3, C, 4)
        assert torch.allclose(got_a, ref_a, atol=1e-11, rtol=1e-11)

        got_at = _vec_apply_t(P, a, G, strict=strict, leaf=leaf)
        ref_at = torch.einsum("...ts,...tsd,...td->...sd", P_m, dec, a)
        assert got_at.shape == (3, C, 4)
        assert torch.allclose(got_at, ref_at, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("bad_lb", [0.0, 2.0, float("nan"), float("-inf")])
def test_r1_invalid_decay_lower_bound_rejected_everywhere(bad_lb: float) -> None:
    """L2 regression: invalid decay_lower_bound rejected in check_layer, delta_parts, and _delta_decay."""
    from relp.layers.deltanet import _delta_decay
    from relp.rules import delta_parts

    model = BKDATransformer(
        OrganismConfig(
            arch="bkda", vocab_size=16, d_model=8, n_layers=1, n_heads=2, mlp_dim=16, seq_len=16, use_bar=False
        )
    )
    blk0 = model.blocks[0]
    attn0 = cast(BKDAMixer, blk0.attn)
    attn0.decay_lower_bound = bad_lb
    with pytest.raises(ValueError, match="decay_lower_bound"):
        check_layer(blk0)
    with pytest.raises(ValueError, match="decay_lower_bound"):
        delta_parts(attn0)
    with pytest.raises(ValueError, match="decay_lower_bound"):
        _delta_decay(
            torch.zeros(1, 2, 8),
            torch.zeros(2),
            torch.zeros(8),
            hv=2,
            dk=4,
            vector_decay=True,
            lower_bound=bad_lb,
            work=torch.float32,
        )


def test_r1_adaptive_leaf_and_odd_block_merge_parity() -> None:
    """Verify static leaf=16 for lb=-5.0 (FP32) and odd-block multi-level merges (T=100)."""
    from relp.layers.deltanet import _vec_choose_leaf

    g_fp32 = torch.zeros(2, 32, 4, dtype=torch.float32)
    assert _vec_choose_leaf(g_fp32, lower_bound=-5.0, max_leaf=32) == 16
    assert _vec_choose_leaf(g_fp32, lower_bound=-2.0, max_leaf=32) == 32
    assert _vec_choose_leaf(g_fp32.double(), lower_bound=-5.0, max_leaf=32) == 32

    gen = _gen(999)
    a = _randn((2, 100, 4), gen, DTYPE, 0.4)
    b = _randn((2, 100, 4), gen, DTYPE, 0.4)
    G = (-torch.rand((2, 100, 4), generator=gen, dtype=DTYPE) * 0.5).cumsum(dim=-2)
    for strict in (False, True):
        got = _vec_gram(a, b, G, strict=strict, leaf=16)
        ref = _dense_vec_gram_ref(a, b, G, strict=strict)
        assert torch.allclose(got, ref, atol=1e-11, rtol=1e-11)


def test_r2_chunk_local_cumsum_immune_to_forget_spike() -> None:
    """R2 M1 regression: single -1e7 forget spike in FP32 must not corrupt subsequent chunks."""
    torch.manual_seed(0)
    B, hv, T, dk, dv = 1, 2, 128, 4, 4
    Q = torch.nn.functional.normalize(torch.randn(B, hv, T, dk), dim=-1)
    K = torch.nn.functional.normalize(torch.randn(B, hv, T, dk), dim=-1)
    V = torch.randn(B, hv, T, dv)
    g = torch.full((B, hv, T, dk), -0.5)
    g[:, :, 10, :] = -1e7
    beta = torch.rand(B, hv, T) * 1.5

    o_chunk = cast(torch.Tensor, _ChunkedDeltaRuleFn.apply(Q, K, V, g, beta, None))
    o_ref = _seq_vec_delta_ref(Q.double(), K.double(), V.double(), g.double(), beta.double())
    assert torch.isfinite(o_chunk).all()
    assert torch.allclose(o_chunk[:, :, 32:].double(), o_ref[:, :, 32:], atol=1e-5, rtol=1e-5)

    # Also verify _ConservativeDeltaNetFn under the same spike
    o_cons = cast(torch.Tensor, _ConservativeDeltaNetFn.apply(Q, K, V, beta, g, True, None))
    assert torch.isfinite(o_cons).all()
    assert torch.allclose(o_cons[:, :, 32:].double(), o_ref[:, :, 32:], atol=1e-5, rtol=1e-5)

    # Also verify non-chunked delta_pattern and short-T conservative trace under an unbounded forget spike
    gen = _gen(1313)
    d = 8
    spec32 = _make_bkda_spec(d, hk=1, hv=2, dk=4, dv=4, K=3, g=gen, dtype=torch.float32, decay_lower_bound=None)
    spec32 = replace(spec32, A_log=torch.full_like(spec32.A_log, 16.0), dt_bias=torch.full_like(spec32.dt_bias, -10.0))
    spec64 = _spec_to_double(spec32)
    x_sp = _randn((1, 12, d), gen, torch.float32, 0.5)
    x_sp[:, 5, :] = 100.0  # trigger a single huge forget spike
    pat32 = delta_pattern(spec32, x_sp, need_gate=False)
    pat64 = delta_pattern(spec64, x_sp.double(), need_gate=False)
    assert torch.isfinite(pat32.A).all()
    assert torch.allclose(pat32.A.double(), pat64.A, atol=1e-4, rtol=1e-4)

    st32 = StackSpec(
        blocks=(BlockSpec(0, spec32, None),),
        d_model=d,
        unembed_weight=_randn((4, d), gen, torch.float32, 0.5),
    )
    st64 = StackSpec(
        blocks=(BlockSpec(0, spec64, None),),
        d_model=d,
        unembed_weight=st32.unembed_weight.double() if st32.unembed_weight is not None else None,
    )
    tr32 = trace(st32, x_sp, target_pos=11, target_token=1, is_embeds=True, capture_internals=True)
    tr64 = trace(st64, x_sp.double(), target_pos=11, target_token=1, is_embeds=True, capture_internals=True)
    assert abs(float(tr32.target) - float(tr64.target)) < 1e-4
    assert torch.allclose(tr32.emb_relevance.double(), tr64.emb_relevance, atol=1e-4, rtol=1e-4)


def test_r2_vec_choose_leaf_fp64_autograd_and_fp16_limits() -> None:
    """R2 M2 regression: FP64 limit=600 keeps G.grad finite at span=1200; FP16 limit=9 keeps forward finite."""
    a64 = torch.randn(2, 16, 8, dtype=torch.float64, requires_grad=True)
    b64 = torch.randn(2, 16, 8, dtype=torch.float64, requires_grad=True)
    G64 = torch.linspace(0.0, -1200.0, 16, dtype=torch.float64)[None, :, None].expand(2, 16, 8).clone().requires_grad_(True)
    out64 = _vec_gram(a64, b64, G64)
    assert torch.isfinite(out64).all()
    out64.sum().backward()
    assert G64.grad is not None and torch.isfinite(G64.grad).all()

    a16 = torch.randn(2, 16, 8, dtype=torch.float16)
    b16 = torch.randn(2, 16, 8, dtype=torch.float16)
    G16 = torch.linspace(0.0, -30.0, 16, dtype=torch.float16)[None, :, None].expand(2, 16, 8).clone()
    assert torch.isfinite(_vec_gram(a16, b16, G16)).all()


def test_r2_leaf16_fast_path_fp64_exact_jvp_vjp_parity() -> None:
    """Verify the dedicated leaf=16 (CHUNK//2) path matches leaf=32 to machine precision in FP64."""
    g = _gen(1234)
    d, B, T, S = 8, 2, 37, 3
    spec = _make_bkda_spec(d, hk=2, hv=4, dk=4, dv=3, K=3, g=g, dtype=DTYPE, decay_lower_bound=-5.0)
    n1 = _make_norm(d, g, DTYPE)
    stack = StackSpec(blocks=(BlockSpec(0, spec, None, n1=n1),), d_model=d)
    h0 = _randn((B, T, d), g, DTYPE, 0.5)
    maps32 = linearize(stack, h0, skip_first=S, drop_last=False, rules="relp")
    assert isinstance(maps32[0].mix, DeltaNet)
    maps16 = [maps32[0]._replace(mix=maps32[0].mix._replace(vec_leaf=16))]

    N_tot = B * (T - S)
    v = _randn((3, N_tot, d), g, DTYPE, 0.5)
    assert torch.allclose(stack_jvp(maps16, v), stack_jvp(maps32, v), atol=1e-11, rtol=1e-11)
    assert torch.allclose(stack_vjp(maps16, v), stack_vjp(maps32, v), atol=1e-11, rtol=1e-11)

    # Also verify _ChunkedDeltaRuleFn & _ConservativeDeltaNetFn at leaf=16 (FP32 lb=-5.0) vs FP64
    q = _randn((2, 4, 37, 4), g, torch.float32, 0.4).requires_grad_(True)
    k = _randn((2, 4, 37, 4), g, torch.float32, 0.4).requires_grad_(True)
    val = _randn((2, 4, 37, 3), g, torch.float32, 0.4).requires_grad_(True)
    lg = (-torch.rand((2, 4, 37, 4), generator=g, dtype=torch.float32) * 4.5).requires_grad_(True)
    beta = (torch.rand((2, 4, 37), generator=g, dtype=torch.float32) * 1.8).requires_grad_(True)
    go = _randn((2, 4, 37, 3), g, torch.float32, 0.5)
    y32 = cast(torch.Tensor, _ChunkedDeltaRuleFn.apply(q, k, val, lg, beta, -5.0))
    gs32 = torch.autograd.grad(y32, (q, k, val, lg, beta), grad_outputs=go)
    q64, k64, v64, g64, b64 = [t.detach().double().requires_grad_(True) for t in (q, k, val, lg, beta)]
    y64 = _seq_vec_delta_ref(q64, k64, v64, g64, b64)
    gs64 = torch.autograd.grad(y64, (q64, k64, v64, g64, b64), grad_outputs=go.double())
    assert torch.allclose(y32.double(), y64, atol=1e-5, rtol=1e-5)
    for g32_i, g64_i in zip(gs32, gs64, strict=True):
        assert torch.allclose(g32_i.double(), g64_i, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_bkda_relp_mps_parity() -> None:
    torch.manual_seed(123)
    cfg = OrganismConfig(
        arch="bkda",
        vocab_size=24,
        d_model=16,
        n_layers=2,
        n_heads=2,
        gdn_head_dim=4,
        gdn_v_heads=4,
        gdn_v_head_dim=3,
        mlp_dim=24,
        seq_len=48,
        use_bar=False,
        causal=True,
        kda_decay_lower_bound=-5.0,
        kda_safe_gate=True,
    )
    model_cpu = BKDATransformer(cfg).eval()
    model_mps = BKDATransformer(cfg).eval()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")

    ids_cpu = torch.randint(0, 24, (1, 37))
    ids_mps = ids_cpu.to("mps")

    maps_cpu = linearize(model_cpu, ids_cpu, skip_first=2, drop_last=False, rules="relp")
    maps_mps = linearize(model_mps, ids_mps, skip_first=2, drop_last=False, rules="relp")
    v_cpu = torch.randn(2, 35, 16)
    j_cpu = stack_jvp(maps_cpu, v_cpu)
    j_mps = stack_jvp(maps_mps, v_cpu.to("mps")).cpu()
    g_cpu = stack_vjp(maps_cpu, v_cpu)
    g_mps = stack_vjp(maps_mps, v_cpu.to("mps")).cpu()
    assert torch.isfinite(j_mps).all() and torch.isfinite(g_mps).all()
    assert torch.allclose(j_mps, j_cpu, atol=2e-3, rtol=2e-3)
    assert torch.allclose(g_mps, g_cpu, atol=2e-3, rtol=2e-3)

    tr_mps = trace(model_mps, ids_mps, target_pos=36, target_token=1, mode="slots")
    assert abs(float(tr_mps.conservation_error)) < 1e-4
