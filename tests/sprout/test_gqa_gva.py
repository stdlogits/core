"""First-class GQA (bTGA) and GVA (bGDN) parity, gradient, cache, diagnostic, and RelP/RSLens tests."""

from __future__ import annotations

import pytest
import torch

from sprout.blocks import BGDNMixer, BTGAAttention
from sprout.diagnostics import (
    bgdn_slot_to_ov_energy,
    btga_pair_credits,
    qk_dot_concentration,
    unroll_bgdn,
)
from sprout.gdn_ops import (
    fused_qkv_conv_silu_l2norm,
    gdn_recurrence,
    gdn_recurrence_sequential,
    gdn_recurrence_wy,
    gdn_wy_precompute,
    gdn_wy_query,
)
from sprout.models import (
    BGDNTransformer,
    BTGATransformer,
    HybridTransformer,
    OrganismConfig,
)


def _sample_gva_inputs(
    *,
    B: int = 2,
    H_k: int = 2,
    H_v: int = 6,
    T: int = 18,
    D_k: int = 6,
    D_v: int = 8,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    seed: int = 11,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((B, H_k, T, D_k), generator=g, dtype=dtype)
    k = torch.randn((B, H_k, T, D_k), generator=g, dtype=dtype)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn((B, H_v, T, D_v), generator=g, dtype=dtype)
    decay = -torch.rand((B, H_v, T), generator=g, dtype=dtype) * 0.25
    beta = 2.0 * torch.sigmoid(torch.randn((B, H_v, T), generator=g, dtype=dtype) + 0.4)
    h0 = torch.randn((B, H_v, D_k, D_v), generator=g, dtype=dtype) * 0.1
    return (
        q.to(device),
        k.to(device),
        v.to(device),
        decay.to(device),
        beta.to(device),
        h0.to(device),
    )


@pytest.mark.parametrize("T,chunk_size", [(10, 64), (20, 7)])
@pytest.mark.parametrize("last_only", [False, True])
@pytest.mark.parametrize("with_init", [False, True])
def test_gdn_ops_native_gva_matches_repeated_reference(
    T: int, chunk_size: int, last_only: bool, with_init: bool
) -> None:
    B, H_k, H_v, D_k, D_v = 2, 2, 6, 5, 7
    rep = H_v // H_k
    q, k, v, decay, beta, h0 = _sample_gva_inputs(B=B, H_k=H_k, H_v=H_v, T=T, D_k=D_k, D_v=D_v)
    init = h0 if with_init else None

    q_rep = q.repeat_interleave(rep, dim=1)
    k_rep = k.repeat_interleave(rep, dim=1)

    ref_out, ref_st = gdn_recurrence_sequential(
        q_rep, k_rep, v, decay.exp(), beta,
        initial_state=init, last_only=last_only, output_final_state=True,
    )
    seq_out, seq_st = gdn_recurrence_sequential(
        q, k, v, decay.exp(), beta,
        initial_state=init, last_only=last_only, output_final_state=True,
    )
    wy_out, wy_st = gdn_recurrence_wy(
        q, k, v, decay, beta,
        initial_state=init, last_only=last_only, output_final_state=True, chunk_size=chunk_size,
    )
    disp_out, disp_st = gdn_recurrence(
        q, k, v, None, beta, decay_h=decay,
        initial_state=init, last_only=last_only, output_final_state=True,
    )
    cache = gdn_wy_precompute(
        k, v, decay, beta, initial_state=init, last_only=last_only, chunk_size=chunk_size
    )
    qry_out = gdn_wy_query(q, cache, last_only=last_only)

    assert ref_st is not None and seq_st is not None and wy_st is not None and disp_st is not None
    assert torch.allclose(seq_out, ref_out, atol=1e-11)
    assert torch.allclose(seq_st, ref_st, atol=1e-11)
    assert torch.allclose(wy_out, ref_out, atol=1e-11)
    assert torch.allclose(wy_st, ref_st, atol=1e-11)
    assert torch.allclose(disp_out, ref_out, atol=1e-11)
    assert torch.allclose(disp_st, ref_st, atol=1e-11)
    assert torch.allclose(qry_out, ref_out, atol=1e-11)


def test_gdn_ops_native_gva_single_chunk_and_gradients() -> None:
    B, H_k, H_v, T, D_k, D_v = 2, 2, 6, 12, 4, 6
    rep = H_v // H_k
    q0, k0, v0, g0, b0, _ = _sample_gva_inputs(B=B, H_k=H_k, H_v=H_v, T=T, D_k=D_k, D_v=D_v)

    q_nat = q0.clone().requires_grad_(True)
    k_nat = k0.clone().requires_grad_(True)
    v_nat = v0.clone().requires_grad_(True)
    g_nat = g0.clone().requires_grad_(True)
    b_nat = b0.clone().requires_grad_(True)

    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    v_ref = v0.clone().requires_grad_(True)
    g_ref = g0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)

    out_nat, _ = gdn_recurrence_wy(q_nat, k_nat, v_nat, g_nat, b_nat, chunk_size=64)
    out_ref, _ = gdn_recurrence_wy(
        q_ref.repeat_interleave(rep, dim=1),
        k_ref.repeat_interleave(rep, dim=1),
        v_ref,
        g_ref,
        b_ref,
        chunk_size=64,
    )
    assert torch.allclose(out_nat, out_ref, atol=1e-11)

    w = torch.randn_like(out_nat)
    (out_nat * w).sum().backward()
    (out_ref * w).sum().backward()

    for t_nat, t_ref in ((q_nat, q_ref), (k_nat, k_ref), (v_nat, v_ref), (g_nat, g_ref), (b_nat, b_ref)):
        assert t_nat.grad is not None and t_ref.grad is not None
        assert torch.allclose(t_nat.grad, t_ref.grad, atol=1e-10)

    # Non-contiguous transposed inputs across multi-chunk WY (matching BGDNMixer call layout).
    q_nc = q0.transpose(1, 2).contiguous().transpose(1, 2)
    k_nc = k0.transpose(1, 2).contiguous().transpose(1, 2)
    v_nc = v0.transpose(1, 2).contiguous().transpose(1, 2)
    g_nc = g0.transpose(1, 2).contiguous().transpose(1, 2)
    b_nc = b0.transpose(1, 2).contiguous().transpose(1, 2)
    out_nc, st_nc = gdn_recurrence_wy(
        q_nc, k_nc, v_nc, g_nc, b_nc, output_final_state=True, chunk_size=5
    )
    out_seq, st_seq = gdn_recurrence_sequential(
        q_nc, k_nc, v_nc, g_nc.exp(), b_nc, output_final_state=True
    )
    assert st_nc is not None and st_seq is not None
    assert torch.allclose(out_nc, out_seq, atol=1e-11)
    assert torch.allclose(st_nc, st_seq, atol=1e-11)


def test_gva_validation_errors() -> None:
    q = torch.randn(1, 2, 4, 4)
    k = torch.randn(1, 3, 4, 4)
    v = torch.randn(1, 4, 4, 4)
    g = -torch.rand(1, 4, 4)
    b = torch.rand(1, 4, 4)
    with pytest.raises(ValueError, match="same number of heads"):
        gdn_recurrence(q, k, v, None, b, decay_h=g)

    k2 = torch.randn(1, 2, 4, 4)
    v5 = torch.randn(1, 5, 4, 4)
    g5 = -torch.rand(1, 5, 4)
    b5 = torch.rand(1, 5, 4)
    with pytest.raises(ValueError, match="multiple"):
        gdn_recurrence(q, k2, v5, None, b5, decay_h=g5)
    with pytest.raises(ValueError, match="multiple"):
        gdn_wy_precompute(k2, v5, g5, b5)
    with pytest.raises(ValueError, match="multiple"):
        fused_qkv_conv_silu_l2norm(
            torch.randn(1, 4, 2 * 8 + 20), torch.randn(36, 4), n_heads=2, head_dim=4, n_v_heads=5
        )
    with pytest.raises(ValueError, match="divisible"):
        BTGAAttention(16, n_heads=4, n_kv_heads=0)
    with pytest.raises(ValueError, match="divisible"):
        BGDNMixer(16, n_heads=3, head_dim=4, n_v_heads=5)
    with pytest.raises(ValueError, match="multiple"):
        OrganismConfig(arch="bgdn", d_model=16, n_layers=2, n_heads=2, gdn_heads=2, gdn_v_heads=5)
    with pytest.raises(ValueError, match="divisible"):
        OrganismConfig(arch="btga", d_model=16, n_layers=2, n_heads=4, n_kv_heads=0)


@pytest.mark.parametrize("use_bar", [False, True])
@pytest.mark.parametrize("readout", ["last", "all"])
def test_organism_gqa_and_gva_forward_cache_grad_and_relp(use_bar: bool, readout: str) -> None:
    import relp
    import rslens

    torch.manual_seed(17)
    cfg = OrganismConfig(
        arch="hybrid",
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        btga_head_dim=4,
        gdn_heads=2,
        gdn_head_dim=4,
        gdn_v_heads=6,
        gdn_v_head_dim=6,
        mlp_dim=24,
        use_bar=use_bar,
        vocab_size=32,
        output_size=12,
        seq_len=10,
        readout="all" if readout == "all" else "last",
    )
    assert cfg.n_kv_heads == 2
    assert cfg.gdn_v_heads == 6 and cfg.gdn_v_head_dim == 6

    model = HybridTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size or 32, (2, 10))
    logits = model(x)
    logits_c, cache = model.forward_with_cache(x)
    assert torch.allclose(logits, logits_c, atol=1e-5)

    # Check layer 0 (GVA bGDN) and layer 1 (GQA bTGA) cache shapes.
    lc0, lc1 = cache.layers[0], cache.layers[1]
    assert lc0.q.shape == (2, 10, 2, 4)
    assert lc0.k.shape == (2, 10, 2, 4)
    assert lc0.v.shape == (2, 10, 6, 6)
    assert lc0.ov_units.shape == (2, 10, 36)
    assert lc1.q.shape == (2, 10, 4, 4)
    assert lc1.k.shape == (2, 10, 2, 4)
    assert lc1.v.shape == (2, 10, 2, 4)

    # Training backward through GVA + GQA + BAR produces finite grads everywhere.
    logits.square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    # Pure-tensor RelP conservative trace matches model target logit & conserves on GVA + GQA.
    model.eval()
    spec = relp.from_module(model)
    tr = relp.conservative.trace(spec, x[:1], target_token=0, target_pos=-1)
    with torch.no_grad():
        expected_logits = model(x[:1])
        ref_val = expected_logits[0, -1, 0] if readout == "all" else expected_logits[0, 0]
        assert abs(tr.target - float(ref_val.item())) < 1e-4
        assert tr.conservation_error < 1e-4

        # RSLens S-lens / R-lens transport runs cleanly on GVA + GQA.
        doc = x[:1]
        n_layers = len(spec.blocks)
        acc_s = rslens.Accumulator({"mid": n_layers, "out": n_layers}, spec.d_model, device=doc.device)
        acc_r = rslens.Accumulator({"mid": n_layers, "out": n_layers}, spec.d_model, device=doc.device)
        rslens.s_lens_doc(spec, doc, acc_s, half=0, skip_first=0, drop_last=False)
        rslens.r_lens_doc(spec, doc, acc_r, half=0, skip_first=0, drop_last=False)
        S = acc_s.mean("out")
        R = acc_r.mean("out")
        assert S.shape == (2, 16, 16) and torch.isfinite(S).all()
        assert R.shape == (2, 16, 16) and torch.isfinite(R).all()


def test_btga_and_bgdn_standalone_organisms_gqa_gva() -> None:
    torch.manual_seed(23)
    cfg_btga = OrganismConfig(
        arch="btga", d_model=16, n_layers=2, n_heads=4, n_kv_heads=1,
        vocab_size=24, output_size=8, seq_len=8, causal=True,
    )
    m_btga = BTGATransformer(cfg_btga).eval()
    x = torch.randint(0, 24, (2, 8))
    with torch.no_grad():
        assert torch.allclose(m_btga(x), m_btga.forward_with_cache(x)[0], atol=1e-5)

    cfg_bgdn = OrganismConfig(
        arch="bgdn", d_model=16, n_layers=2, n_heads=2,
        gdn_heads=2, gdn_head_dim=4, gdn_v_heads=4, gdn_v_head_dim=6,
        vocab_size=24, output_size=8, seq_len=8,
    )
    m_bgdn = BGDNTransformer(cfg_bgdn).eval()
    with torch.no_grad():
        assert torch.allclose(m_bgdn(x), m_bgdn.forward_with_cache(x)[0], atol=1e-5)


def test_hf_sprout_gqa_and_gva_config_cache_eager_and_relp() -> None:
    import relp
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    # Default 1:1 resolution when linear_num_value_heads / linear_value_head_dim omitted.
    assert SproutConfig().linear_num_value_heads == 16
    assert SproutConfig().linear_value_head_dim == 128
    c_auto = SproutConfig(linear_num_key_heads=6, linear_key_head_dim=32)
    assert c_auto.linear_num_value_heads == 6
    assert c_auto.linear_value_head_dim == 32

    with pytest.raises(ValueError, match="multiple"):
        SproutConfig(linear_num_key_heads=4, linear_num_value_heads=6)
    with pytest.raises(ValueError, match=">= 1"):
        SproutConfig(linear_value_head_dim=0)

    cfg = SproutConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=8,
        linear_value_head_dim=6,
        routing_block_size=2,
        dtype="float32",
    )
    torch.manual_seed(29)
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 10))

    with torch.no_grad():
        full = lm(input_ids=ids).logits
        eager = lm(input_ids=ids, output_attentions=True).logits
        assert torch.allclose(full, eager, atol=1e-5)

        # Prefill + token-by-token cached decode must match full forward exactly.
        cache = SproutCache(cfg.num_hidden_layers)
        p_out = lm(input_ids=ids[:, :6], past_key_values=cache, use_cache=True).logits
        steps = [p_out]
        for t in range(6, 10):
            steps.append(lm(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True).logits)
        decoded = torch.cat(steps, dim=1)
        assert torch.allclose(decoded, full, atol=1e-5)

        # RelP conservative trace matches HF SproutForCausalLM target logit & conserves on GQA + GVA.
        spec = relp.from_module(lm)
    tr = relp.conservative.trace(spec, ids[:1], target_token=0, target_pos=-1)
    assert abs(tr.target - float(full[0, -1, 0].item())) < 1e-4
    assert tr.conservation_error < 1e-4


def test_diagnostics_gqa_and_gva_exact() -> None:
    B, T, H_k, H_v, D_k, D_v = 2, 12, 2, 6, 4, 6
    rep = H_v // H_k
    q, k, v, decay, beta, _ = _sample_gva_inputs(B=B, H_k=H_k, H_v=H_v, T=T, D_k=D_k, D_v=D_v)
    g_pre = torch.randn((B, T, H_v, D_v), dtype=torch.float64)
    o_norm = torch.rand(D_v, dtype=torch.float64) + 0.5

    un_gva = unroll_bgdn(q, k, v, decay, beta, g_pre=g_pre, output_norm=o_norm)
    un_rep = unroll_bgdn(
        q.repeat_interleave(rep, dim=1),
        k.repeat_interleave(rep, dim=1),
        v,
        decay,
        beta,
        g_pre=g_pre,
        output_norm=o_norm,
    )
    assert torch.allclose(un_gva.o_raw, un_rep.o_raw, atol=1e-12)
    assert torch.allclose(un_gva.A, un_rep.A, atol=1e-12)

    e_gva = bgdn_slot_to_ov_energy(un_gva, include_gate_and_norm=True, chunk_size=2)
    e_rep = bgdn_slot_to_ov_energy(un_rep, include_gate_and_norm=True, chunk_size=2)
    assert e_gva.shape == (H_v, D_k, D_v)
    assert torch.allclose(e_gva, e_rep, atol=1e-12)

    # GQA diagnostics validation & parity.
    q_a = torch.randn((2, 6, 4, 4), dtype=torch.float64)
    k_a = torch.randn((2, 6, 2, 4), dtype=torch.float64)
    B_h = torch.randn((4, 4, 4), dtype=torch.float64)
    scores = torch.einsum("bthi,hij,bshj->bhts", q_a, B_h, k_a.repeat_interleave(2, dim=2)) * 0.5
    A = scores.softmax(dim=-1)
    r1, s1 = btga_pair_credits(q_a, k_a, A, B_h, causal=False)
    r2, s2 = btga_pair_credits(q_a, k_a.repeat_interleave(2, dim=2), A, B_h, causal=False)
    assert torch.allclose(r1, r2, atol=1e-12)
    assert torch.allclose(s1, s2, atol=1e-12)
    c1 = qk_dot_concentration(q_a, k_a, qk_bilinear=B_h, generator=torch.Generator().manual_seed(1))
    c2 = qk_dot_concentration(
        q_a, k_a.repeat_interleave(2, dim=2), qk_bilinear=B_h, generator=torch.Generator().manual_seed(1)
    )
    assert abs(float(c1["top1_dot"]) - float(c2["top1_dot"])) < 1e-12

    with pytest.raises(ValueError, match="divisible"):
        btga_pair_credits(q_a, torch.randn((2, 6, 3, 4), dtype=torch.float64), A, B_h)
    with pytest.raises(ValueError, match="divisible"):
        qk_dot_concentration(q_a, torch.randn((2, 6, 3, 4), dtype=torch.float64))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_gqa_and_gva_mps_parity() -> None:
    dev = torch.device("mps")
    torch.manual_seed(41)
    btga = BTGAAttention(16, n_heads=4, n_kv_heads=2, causal=True).to(dev).eval()
    x = torch.randn((2, 12, 16), device=dev)
    with torch.no_grad():
        y = btga(x)
        y_c, _ = btga(x, return_cache=True)
        y_last = btga(x, last_only=True)
        assert torch.allclose(y.cpu(), y_c.cpu(), atol=1e-4)
        assert torch.allclose(y_last.cpu(), y[:, -1:].cpu(), atol=1e-4)

    bgdn = BGDNMixer(16, n_heads=2, head_dim=4, n_v_heads=6, v_head_dim=6).to(dev).eval()
    with torch.no_grad():
        yg = bgdn(x)
        yg_c, _ = bgdn(x, return_cache=True)
        yg_last = bgdn(x, last_only=True)
        assert torch.allclose(yg.cpu(), yg_c.cpu(), atol=1e-4)
        assert torch.allclose(yg_last.cpu(), yg[:, -1:].cpu(), atol=1e-4)


def test_sprout_scales_and_variants() -> None:
    pytest.importorskip("transformers")
    from sprout.hf import SPROUT_SCALES, SPROUT_VARIANTS, SproutConfig, load_sprout_config

    expected = ("atto", "femto", "pico", "nano", "micro", "mini", "small", "medium", "large", "extra")
    assert tuple(SPROUT_SCALES) == expected
    for scale in expected:
        cfg = SproutConfig.from_scale(scale)
        assert cfg.hidden_size == SPROUT_SCALES[scale]["hidden_size"]
        assert cfg.intermediate_size == SPROUT_SCALES[scale]["intermediate_size"]
        assert cfg.num_attention_heads == SPROUT_SCALES[scale]["num_attention_heads"]
        assert cfg.linear_num_key_heads == SPROUT_SCALES[scale]["linear_num_key_heads"]

    with pytest.raises(ValueError, match="Unknown Sprout scale"):
        SproutConfig.from_scale("nonexistent")

    pico = load_sprout_config("stdlogits/sprout-1.1-btga-bgdn-pico")
    nano = load_sprout_config("stdlogits/sprout-1.1-btga-bgdn-nano")
    micro = load_sprout_config("stdlogits/sprout-1.1-btga-bgdn-micro")
    tga = load_sprout_config("stdlogits/sprout-1.1-tga-micro")
    assert (pico.hidden_size, pico.intermediate_size, pico.num_attention_heads, pico.linear_num_key_heads) == (768, 3328, 4, 8)
    assert (nano.hidden_size, nano.intermediate_size, nano.num_attention_heads, nano.linear_num_key_heads) == (1152, 4992, 6, 12)
    assert (micro.hidden_size, micro.intermediate_size, micro.num_attention_heads, micro.linear_num_key_heads) == (1536, 6656, 8, 16)
    assert tga.qk_bilinear is False and tga.gdn_qk_bilinear is False
    assert set(SPROUT_VARIANTS) == {
        "stdlogits/sprout-1.1-btga-bgdn-pico",
        "stdlogits/sprout-1.1-btga-bgdn-nano",
        "stdlogits/sprout-1.1-btga-bgdn-micro",
        "stdlogits/sprout-1.1-tga-micro",
    }
