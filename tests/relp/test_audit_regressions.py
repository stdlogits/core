"""Regression tests covering HF Qwen3.5, Sprout organisms/HF, BAR, softcap/pos_bias slots, TraceSession, and offload."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from relp.adapters import block_to_spec, from_module, get_layers
from relp.conservative import TraceSession, begin_trace, trace
from relp.layers import linearize, offload, stack_jvp, stack_vjp
from relp.layers.compose import _fp8_scale
from relp.layers.norms import _route_primal, router_jvp, router_vjp
from relp.ops import relp_forward_spec
from relp.rules import relp_rules
from relp.spec import AttentionSpec, BlockSpec, DenseMLPSpec, NormSpec, StackSpec


def _make_tiny_qwen3_5() -> Any:
    transformers = pytest.importorskip("transformers")
    Qwen3_5TextConfig = getattr(transformers, "Qwen3_5TextConfig", None)
    Qwen3_5ForCausalLM = getattr(transformers, "Qwen3_5ForCausalLM", None)
    if Qwen3_5TextConfig is None or Qwen3_5ForCausalLM is None:
        pytest.skip("transformers Qwen3_5ForCausalLM unavailable")
    torch.manual_seed(42)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=64,
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    return model


def test_qwen3_5_from_module_relp_rules_causal_parity_and_trace() -> None:
    """Proves eager getattr bug (#1) and SDPA bidirectional causal leak (#2) are dead on real HF Qwen3_5ForCausalLM."""
    model = _make_tiny_qwen3_5()
    ids = torch.tensor([[1, 5, 9, 13, 21, 7, 3, 11]], dtype=torch.long)
    ids_mut = ids.clone()
    ids_mut[0, -1] = 29  # mutate only the final token

    # 1. from_module() succeeds on real HF Qwen3_5GatedDeltaNet (no eager getattr crash)
    spec = from_module(model)
    assert spec.n_layers == 2

    # 2. Exact forward parity & strict causality under relp_rules (default SDPA passes attention_mask=None!)
    with torch.no_grad():
        logits_ref = model(input_ids=ids).logits
        logits_spec = relp_forward_spec(spec, ids, rules="standard", return_logits=True)
        with relp_rules(model, rules="relp"):
            logits_relp = model(input_ids=ids).logits
            logits_relp_mut = model(input_ids=ids_mut).logits

    assert torch.allclose(logits_ref, logits_spec, atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_ref, logits_relp, atol=1e-4, rtol=1e-4)
    # Earlier positions MUST be strictly invariant to mutating the last token (proving no bidirectional leak!)
    assert torch.allclose(logits_relp[:, :-1], logits_relp_mut[:, :-1], atol=1e-6, rtol=1e-6)

    # 3. linearize + stack_jvp/stack_vjp parity against relp_rules autograd
    emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    with relp_rules(model, rules="relp"):
        h_out = model.model(inputs_embeds=emb).last_hidden_state
    # Note: model.model applies final_norm; compare pre-final-norm via relp_forward_spec
    emb2 = emb.detach().clone().requires_grad_(True)
    h_spec = relp_forward_spec(spec, emb2, rules="relp", is_embeds=True)
    v = torch.randn_like(h_spec)
    g_auto = torch.autograd.grad((h_spec * v).sum(), emb2)[0]
    maps = linearize(model, ids, skip_first=0, drop_last=False, rules="relp")
    g_map = stack_vjp(maps, v)
    assert torch.allclose(g_map, g_auto, atol=1e-4, rtol=1e-4)
    # Adjointness <J u, v> == <u, J^T v>
    u = torch.randn_like(v)
    ju = stack_jvp(maps, u)
    assert torch.allclose((ju * v).sum(), (u * g_map).sum(), atol=1e-4, rtol=1e-4)

    # 4. patch_final_norm=True patches final_norm cleanly
    emb3 = emb.detach().clone().requires_grad_(True)
    with relp_rules(model, rules="relp", patch_final_norm=True):
        logits_fn = model(inputs_embeds=emb3).logits
    assert torch.allclose(logits_fn.detach(), logits_ref, atol=1e-4, rtol=1e-4)
    logits_fn[:, -1, 5].sum().backward()
    assert emb3.grad is not None and torch.isfinite(emb3.grad).all()

    # 5. Conservative trace in both modes conserves to < 1e-5
    for mode in ("freeze_routing", "slots"):
        res = trace(model, ids[0], target_tokens=(4, 10), mode=mode)
        assert res.conservation_error < 1e-5, f"Qwen3_5 {mode}: err={res.conservation_error}"
    assert h_out.shape == (1, 8, 32)


def test_sprout_organisms_and_hf_end_to_end() -> None:
    """Proves BTGATransformer, HybridTransformer, BGDNTransformer, and SproutForCausalLM work end-to-end."""
    sprout = pytest.importorskip("sprout")
    OrganismConfig = sprout.OrganismConfig
    BTGATransformer = sprout.BTGATransformer
    HybridTransformer = sprout.HybridTransformer
    BGDNTransformer = sprout.BGDNTransformer

    configs = [
        ("btga_bar", OrganismConfig(arch="btga", d_model=16, n_layers=2, n_heads=2, mlp_dim=24, vocab_size=32, output_size=16, seq_len=12, use_bar=True, pos_embed=True, causal=False, readout="all", mup_base_dim=8)),
        ("btga_flat", OrganismConfig(arch="btga", d_model=16, n_layers=2, n_heads=2, mlp_dim=24, vocab_size=32, output_size=16, seq_len=12, use_bar=False, pos_embed=True, causal=True, readout="all", mup_base_dim=0)),
        ("btga_bar_nomlp", OrganismConfig(arch="btga", d_model=16, n_layers=2, n_heads=2, mlp_dim=0, vocab_size=32, output_size=16, seq_len=12, use_bar=True, pos_embed=False, causal=True, readout="all", mup_base_dim=0)),
        ("hybrid_bar", OrganismConfig(arch="hybrid", d_model=16, n_layers=2, n_heads=2, mlp_dim=24, vocab_size=32, output_size=16, seq_len=12, use_bar=True, readout="all", mup_base_dim=8)),
        ("bgdn_bar", OrganismConfig(arch="bgdn", d_model=16, n_layers=2, n_heads=2, mlp_dim=24, vocab_size=32, output_size=16, seq_len=12, use_bar=True, readout="all", mup_base_dim=0)),
    ]

    ids = torch.tensor([[1, 4, 7, 2, 9, 5, 3, 6]], dtype=torch.long)

    for name, cfg in configs:
        torch.manual_seed(100)
        if cfg.arch == "btga":
            model: nn.Module = BTGATransformer(cfg).double().eval()
        elif cfg.arch == "hybrid":
            model = HybridTransformer(cfg).double().eval()
        else:
            model = BGDNTransformer(cfg).double().eval()

        # Non-trivial BAR router params so BAR paths are genuinely exercised
        with torch.no_grad():
            for p_name, p in model.named_parameters():
                if p_name.endswith(("_router.query", "_router.bias")):
                    p.normal_(0.0, 0.3)

        spec = from_module(model)
        with torch.no_grad():
            logits_mod = model(ids)
            logits_spec = relp_forward_spec(spec, ids, rules="standard", return_logits=True)
            with relp_rules(model, rules="relp"):
                logits_rules = model(ids)

        assert torch.allclose(logits_mod, logits_spec, atol=1e-10, rtol=1e-10), f"{name}: forward spec mismatch"
        assert torch.allclose(logits_mod, logits_rules, atol=1e-10, rtol=1e-10), f"{name}: relp_rules forward mismatch"

        # Linearized JVP/VJP parity against relp_forward_spec autograd
        maps = linearize(model, ids, skip_first=0, drop_last=False, rules="relp")
        emb = model._embed_inputs(ids).detach().requires_grad_(True)  # type: ignore[operator]
        h_ref = relp_forward_spec(spec, emb, rules="relp", is_embeds=True)
        v = torch.randn_like(h_ref)
        g_ref = torch.autograd.grad((h_ref * v).sum(), emb)[0]
        with torch.no_grad():
            g_map = stack_vjp(maps, v)
            assert torch.allclose(g_map, g_ref, atol=1e-10, rtol=1e-10), f"{name}: stack_vjp mismatch"
            u = torch.randn_like(v)
            assert torch.allclose((stack_jvp(maps, u) * v).sum(), (u * g_map).sum(), atol=1e-10, rtol=1e-10)

        # Conservative trace (both freeze_routing and slots) conserves to < 1e-5 on BOTH emb and resid!
        for mode in ("freeze_routing", "slots"):
            res = trace(model, ids[0], target_tokens=(1, 3), mode=mode)
            assert res.emb_conservation_error < 1e-5, f"{name} ({mode}) emb err={res.emb_conservation_error}"
            assert res.resid_conservation_error < 1e-5, f"{name} ({mode}) resid err={res.resid_conservation_error}"

    # SproutForCausalLM (HF BAR + bGDN + bTGA + SwiGLUMLP)
    pytest.importorskip("transformers")
    sprout_hf = pytest.importorskip("sprout.hf")
    torch.manual_seed(202)
    hf_cfg = sprout_hf.SproutConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        routing_block_size=2,
    )
    hf_model = sprout_hf.SproutForCausalLM(hf_cfg).eval()
    with torch.no_grad():
        for p_name, p in hf_model.named_parameters():
            if p_name.endswith(("_router.query", "_router.bias")):
                p.normal_(0.0, 0.3)

    spec_hf = from_module(hf_model)
    with torch.no_grad():
        logits_hf = hf_model(input_ids=ids).logits
        logits_hf_spec = relp_forward_spec(spec_hf, ids, rules="standard", return_logits=True)
        with relp_rules(hf_model, rules="relp"):
            logits_hf_relp = hf_model(input_ids=ids).logits
    assert torch.allclose(logits_hf, logits_hf_spec, atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_hf, logits_hf_relp, atol=1e-4, rtol=1e-4)

    maps_hf = linearize(hf_model, ids, skip_first=0, drop_last=False, rules="relp")
    emb_hf = hf_model.model.embed_tokens(ids).detach().requires_grad_(True)
    h_hf_ref = relp_forward_spec(spec_hf, emb_hf, rules="relp", is_embeds=True)
    v_hf = torch.randn_like(h_hf_ref)
    g_hf_ref = torch.autograd.grad((h_hf_ref * v_hf).sum(), emb_hf)[0]
    g_hf_map = stack_vjp(maps_hf, v_hf)
    assert torch.allclose(g_hf_map, g_hf_ref, atol=1e-4, rtol=1e-4)

    for mode in ("freeze_routing", "slots"):
        res_hf = trace(hf_model, ids[0], target_tokens=(2, 7), mode=mode)
        assert res_hf.emb_conservation_error < 1e-5, f"SproutForCausalLM {mode} emb err={res_hf.emb_conservation_error}"
        assert res_hf.resid_conservation_error < 1e-5, f"SproutForCausalLM {mode} resid err={res_hf.resid_conservation_error}"


def test_conservative_slots_softcap_pos_bias_qk_rel_and_trace_session() -> None:
    """Proves _looks_softmax conserves on logit_softcap + pos_bias, populates softmax Q/K rel, and TraceSession reuses one forward pass."""
    g = torch.Generator().manual_seed(303)
    d, Hq, Hk, hd, T, V = 12, 3, 1, 4, 8, 24

    def _r(shape: tuple[int, ...], s: float = 0.3) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32) * s

    pos_bias = _r((Hq, T, T), 0.4)
    attn_softcap = AttentionSpec(
        wo=_r((d, Hq * hd)),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=_r((Hq * hd, d)),
        wk=_r((Hk * hd, d)),
        wv=_r((Hk * hd, d)),
        q_norm=NormSpec(weight=1.0 + _r((hd,), 0.2), eps=1e-6),
        k_norm=NormSpec(weight=1.0 + _r((hd,), 0.2), eps=1e-6),
        causal=True,
        logit_softcap=10.0,
    )
    attn_posbias = AttentionSpec(
        wo=_r((d, Hq * hd)),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=_r((Hq * hd, d)),
        wk=_r((Hk * hd, d)),
        wv=_r((Hk * hd, d)),
        w_gate=_r((Hq * hd, d)),
        causal=True,
        logit_softcap=15.0,
        pos_bias=pos_bias,
    )
    mlp0 = DenseMLPSpec(wg=_r((16, d)), wu=_r((16, d)), wd=_r((d, 16)), act_name="gelu_tanh")
    mlp1 = DenseMLPSpec(wg=_r((16, d)), wu=_r((16, d)), wd=_r((d, 16)), act_name="silu")
    spec = StackSpec(
        blocks=(
            BlockSpec(0, attn_softcap, mlp0, n1=NormSpec(1.0 + _r((d,), 0.2)), n2=NormSpec(1.0 + _r((d,), 0.2))),
            BlockSpec(1, attn_posbias, mlp1, n1=NormSpec(1.0 + _r((d,), 0.2)), n2=NormSpec(1.0 + _r((d,), 0.2))),
        ),
        d_model=d,
        embed_weight=_r((V, d), 0.8),
        final_norm=NormSpec(1.0 + _r((d,), 0.2)),
        unembed_weight=_r((V, d), 0.5),
    )

    ids = torch.tensor([1, 5, 2, 9, 4, 8, 3, 6], dtype=torch.long)

    # Single-shot slots trace with capture_internals=True
    res = trace(spec, ids, target_tokens=(3, 7), mode="slots", look_nodes=48, capture_internals=True)
    assert res.emb_conservation_error < 1e-5, f"softcap+pos_bias emb err={res.emb_conservation_error}"
    assert res.resid_conservation_error < 1e-5, f"softcap+pos_bias resid err={res.resid_conservation_error}"
    # Softmax query_relevance and key_relevance MUST be populated and non-zero for both layers!
    for l in (0, 1):
        assert l in res.query_relevance and l in res.key_relevance
        assert res.query_relevance[l].shape == (T, Hq, hd)
        assert res.key_relevance[l].shape == (T, Hk, hd)
        assert float(res.query_relevance[l].abs().sum().item()) > 1e-5
        assert float(res.key_relevance[l].abs().sum().item()) > 1e-5
    # capture_internals populated
    assert len(res.mlp_act) == 2 and len(res.mlp_grad) == 2
    assert len(res.ov_act) == 2 and len(res.ov_grad) == 2
    assert 0 in res.captures["A"] and 1 in res.captures["sg"] and "cov_T" in res.captures

    # Default capture_internals=False stays lean
    res_lean = trace(spec, ids, target_tokens=(3, 7), mode="slots", look_nodes=48)
    assert res_lean.mlp_act == [] and res_lean.captures == {}

    # TraceSession multi-target reuse: linearity of candidate targets + node roots
    session = begin_trace(spec, ids, mode="slots", look_nodes=48, capture_internals=True)
    assert isinstance(session, TraceSession)
    r_plus = session.backward_target(target_token=3, retain_graph=True)
    r_minus = session.backward_target(target_token=7, retain_graph=True)
    r_diff = session.backward_target(target_tokens=(3, 7), retain_graph=True)
    assert torch.allclose(r_plus.emb_relevance - r_minus.emb_relevance, r_diff.emb_relevance, atol=1e-5, rtol=1e-5)
    assert torch.allclose(r_diff.emb_relevance, res.emb_relevance, atol=1e-5, rtol=1e-5)

    # Node root trace on an internal MLP neuron in layer 0
    m0 = session.mlp_caps[0]
    assert m0 is not None
    r_root = session.backward(m0[0, 5, 2], retain_graph=False)
    assert r_root.emb_conservation_error < 1e-5
    assert abs(float(r_root.emb_relevance.sum().item()) - float(m0[0, 5, 2].item())) < 1e-5

    # target_layer + per-batch target_pos tensor
    ids_b = torch.stack((ids, ids.flip(0)), dim=0)
    pos_b = torch.tensor([5, 7], dtype=torch.long)
    r_l0 = trace(spec, ids_b, target_vec=_r((d,), 0.5), target_layer=0, target_pos=pos_b, mode="freeze_routing")
    assert r_l0.layer_resid_relevance.shape == (2, 2, T)
    assert r_l0.conservation_error < 1e-5


def test_bar_none_router_fallback_returns_last_source() -> None:
    """Proves _route_primal(None, ...), router_jvp(None, ...), router_vjp(None, ...) use srcs[-1] (BAR mlp=None)."""
    s0 = torch.randn(1, 6, 8)
    s1 = torch.randn(1, 6, 8)
    out, rmap = _route_primal(None, [s0, s1], S=0, work=torch.float32)
    assert rmap is None
    assert torch.equal(out, s1)

    d0 = torch.randn(2, 6, 8)
    d1 = torch.randn(2, 6, 8)
    assert torch.equal(router_jvp(None, [d0, d1]), d1)

    g = torch.randn(2, 6, 8)
    dst0 = torch.zeros_like(g)
    dst1 = torch.zeros_like(g)
    dsts = [dst0, dst1]
    router_vjp(None, g, dsts)
    assert torch.equal(dsts[0], torch.zeros_like(g))
    assert torch.equal(dsts[1], g)


def test_block_to_spec_offload_max_layer_and_fp8_scale_version() -> None:
    """Proves block_to_spec matches from_module, offload works O(L), max_layer stops cleanly, and _fp8_scale tracks _version."""

    class _RMS(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class _A(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.head_dim = 4
            self.scaling = 0.5
            self.is_causal = True
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

    class _M(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, 16, bias=False)
            self.up_proj = nn.Linear(d, 16, bias=False)
            self.down_proj = nn.Linear(16, d, bias=False)
            self.act_fn = nn.SiLU()

    class _Blk(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.input_layernorm = _RMS(d)
            self.self_attn = _A(d)
            self.post_attention_layernorm = _RMS(d)
            self.mlp = _M(d)

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 8)
            self.layers = nn.ModuleList([_Blk(8) for _ in range(3)])
            self.norm = _RMS(8)
            self.lm_head = nn.Linear(8, 32, bias=False)

    torch.manual_seed(55)
    lm = _LM()
    spec = from_module(lm)
    for i, lay in enumerate(get_layers(lm)):
        b_single = block_to_spec(lay, i, num_layers=3)
        b_full = spec.blocks[i]
        assert b_single.layer_idx == b_full.layer_idx
        assert isinstance(b_single.mixer, AttentionSpec) and isinstance(b_full.mixer, AttentionSpec)
        assert b_single.mixer.wo.data_ptr() == b_full.mixer.wo.data_ptr()

    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    maps_ref = linearize(lm, ids, skip_first=0, drop_last=False, rules="relp")
    maps_partial = linearize(lm, ids, skip_first=0, drop_last=False, rules="relp", max_layer=1)
    assert len(maps_partial) == 2

    # Offload on CPU (keep=1) must produce exact JVP parity with non-offloaded linearize
    offload(lm, "cpu", keep=1)
    maps_off = linearize(lm, ids, skip_first=0, drop_last=False, rules="relp")
    u = torch.randn(2, 6, 8)
    assert torch.allclose(stack_jvp(maps_ref, u), stack_jvp(maps_off, u), atol=1e-5, rtol=1e-5)
    assert torch.allclose(stack_jvp(maps_ref[:2], u), stack_jvp(maps_partial, u), atol=1e-5, rtol=1e-5)

    # _fp8_scale must invalidate when tensor is mutated in-place
    w = torch.ones(16, 16)
    s1 = _fp8_scale(w)
    w.mul_(4.0)
    s2 = _fp8_scale(w)
    assert torch.allclose(s2, s1 * 4.0)


def test_cuda_custom_ops_registered() -> None:
    """Verify Triton wrapper custom ops are registered under torch.ops.relp for torch.compile compatibility."""
    import relp.kernels.cuda  # noqa: F401

    for name in (
        "apply_conv_triton",
        "delta_conv_in",
        "delta_conv_out",
        "delta_jvp",
        "delta_vjp",
        "moe_combine",
        "moe_up",
        "build_rows_bf16",
        "sr_fp8_quant",
        "scaled_linear_fp8",
        "linear_fp8_sr",
    ):
        assert hasattr(torch.ops.relp, name), f"missing torch.ops.relp.{name}"


def test_conservative_begin_trace_does_not_leak_parameter_grads() -> None:
    """Proves begin_trace/trace detaches model weights so zero parameter .grad buffers are allocated."""
    from sprout import BTGATransformer, OrganismConfig

    torch.manual_seed(42)
    cfg = OrganismConfig(
        arch="btga",
        vocab_size=16,
        output_size=16,
        seq_len=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        mlp_dim=32,
        causal=True,
        pos_embed=False,
    )
    model = BTGATransformer(cfg).double().eval()
    ids = torch.randint(0, 16, (1, 8))
    session = begin_trace(model, ids, mode="freeze_routing")
    res1 = session.backward_target(target_tokens=(1, 2), retain_graph=True)
    res2 = session.backward_target(target_tokens=(3, 4), retain_graph=False)
    assert res1.conservation_error < 1e-5
    assert res2.conservation_error < 1e-5
    for name, p in model.named_parameters():
        assert p.grad is None, f"Parameter {name} leaked .grad during conservative trace"
