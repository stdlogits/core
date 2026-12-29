"""End-to-end bKDA (Kimi Delta Attention) tests for rslens (units, transport, Hessians, bundles)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
from relp.adapters import from_module
from relp.layers import linearize, stack_jvp, stack_vjp
from relp.rules import Rules
from sprout.blocks import BKDAMixer
from sprout.hf import SproutConfig, SproutForCausalLM
from sprout.models import BKDATransformer, HybridTransformer, OrganismConfig

from rslens.bundle import load_rs_lenses, save_rs_lenses
from rslens.transport import fit_rs_lenses, input_reads_doc
from rslens.units import (
    head_ov_matrices,
    head_write_subspaces,
    ov_gate_read_directions,
    ov_value_read_directions,
    ov_write_directions,
    qk_key_read_directions,
    qk_query_read_directions,
)


def _make_bkda_organism(*, decay_lower_bound: float | None = None, use_bar: bool = False) -> BKDATransformer:
    torch.manual_seed(11)
    cfg = OrganismConfig(
        arch="bkda",
        vocab_size=24,
        d_model=12,
        n_layers=2,
        n_heads=2,
        gdn_heads=2,
        gdn_head_dim=3,
        gdn_v_heads=4,
        gdn_v_head_dim=4,
        mlp_dim=16,
        seq_len=32,
        use_bar=use_bar,
        layers_per_block=1 if use_bar else None,
        causal=True,
        kda_decay_lower_bound=decay_lower_bound,
        kda_safe_gate=(decay_lower_bound is not None),
    )
    model = BKDATransformer(cfg)
    with torch.no_grad():
        for blk in model.blocks:
            mixer = cast(BKDAMixer, blk.attn)
            if mixer.qk_bilinear is not None:
                mixer.qk_bilinear.add_(torch.randn_like(mixer.qk_bilinear) * 0.15)
    return model.eval()


def _make_sprout_hf_kda(*, decay_lower_bound: float | None = -5.0) -> SproutForCausalLM:
    torch.manual_seed(17)
    cfg = SproutConfig(
        vocab_size=24,
        hidden_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=3,
        intermediate_size=16,
        linear_mixer="kda",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=3,
        linear_value_head_dim=4,
        layer_types=["linear_attention", "full_attention"],
        kda_decay_lower_bound=decay_lower_bound,
        kda_safe_gate=(decay_lower_bound is not None),
        use_bar=False,
    )
    return SproutForCausalLM(cfg).eval()


def test_rslens_units_on_bkda_models() -> None:
    for model in (_make_bkda_organism(decay_lower_bound=-5.0), _make_sprout_hf_kda()):
        spec = from_module(model)
        blk = spec.blocks[0]
        d = spec.d_model
        assert ov_write_directions(blk).shape == (d, 16)
        assert ov_value_read_directions(blk).shape == (16, d)
        ov_g = ov_gate_read_directions(blk)
        assert ov_g is not None and ov_g.shape == (16, d)
        assert qk_key_read_directions(blk).shape == (6, d)
        assert qk_query_read_directions(blk, apply_bilinear=False).shape == (6, d)
        assert qk_query_read_directions(blk, apply_bilinear=True).shape == (6, d)
        assert head_write_subspaces(blk).shape == (4, d, 4)
        W_V, W_O = head_ov_matrices(blk)
        assert W_V.shape == (4, 4, d) and W_O.shape == (4, d, 4)


@pytest.mark.parametrize("rules", ["relp", "standard"])
@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
def test_rslens_transport_bkda_fp64_exact_parity(
    rules: Rules,
    decay_lower_bound: float | None,
    tmp_path: Path,
) -> None:
    model = _make_bkda_organism(decay_lower_bound=decay_lower_bound).double()
    docs = [torch.randint(0, 24, (1, 10), generator=torch.Generator().manual_seed(i + 1)) for i in range(2)]

    lenses = fit_rs_lenses(
        model,
        docs,
        skip_first=2,
        drop_last=False,
        penultimate_r=False,
        rules=rules,
        compile_steps=False,
    )
    d = 12
    assert lenses.R_out.shape == (2, d, d)
    assert lenses.R_mid.shape == (2, d, d)
    assert lenses.S_mid.shape == (2, d, d)
    assert lenses.S_out.shape == (2, d, d)
    assert torch.isfinite(lenses.HR_out_out).all()
    assert torch.isfinite(lenses.HS_out_in).all()

    # Brute-force verify R_out[0] and S_out[1] directly via relp.layers stack_jvp/stack_vjp
    eye = torch.eye(d, dtype=torch.float64)
    r_out0 = torch.zeros(d, d, dtype=torch.float64)
    s_out1 = torch.zeros(d, d, dtype=torch.float64)
    total_pos = 0
    for doc in docs:
        maps = linearize(model, doc, skip_first=2, drop_last=False, rules=rules)
        N = doc.shape[1] - 2
        total_pos += N
        X_in = eye[:, None, :].expand(d, N, d).contiguous()
        Y_r0 = stack_jvp(maps[1:], X_in)  # [d, N, d]
        r_out0 += Y_r0.sum(dim=1).T
        G_s1 = stack_vjp(maps, X_in)
        s_out1 += G_s1.sum(dim=1)

    assert torch.allclose(lenses.R_out[0], r_out0 / total_pos, atol=1e-10, rtol=1e-10)
    assert torch.allclose(lenses.S_out[1], s_out1 / total_pos, atol=1e-10, rtol=1e-10)

    # input_reads_doc works on bKDA and matches S_mid[1]
    cov = torch.randn(4, d, dtype=torch.float64)
    pulled = input_reads_doc(
        model,
        docs[0],
        cov,
        [1, 1, 0, 0],
        skip_first=2,
        drop_last=False,
        rules=rules,
        compile_steps=False,
    )
    assert pulled.shape == (4, d) and torch.isfinite(pulled).all()

    # Bundle save/load round-trip
    out_file = tmp_path / "bkda_lenses.safetensors"
    save_rs_lenses(out_file, lenses)
    loaded, _meta = load_rs_lenses(out_file)
    assert torch.allclose(loaded.R_out, lenses.R_out, atol=1e-10)
    assert torch.allclose(loaded.S_out, lenses.S_out, atol=1e-10)


def test_rslens_transport_bkda_hybrid_bar_and_hf() -> None:
    # 1. Hybrid bKDA + bTGA with Block Attention Residuals (BAR)
    torch.manual_seed(23)
    cfg = OrganismConfig(
        arch="hybrid",
        linear_mixer="bkda",
        vocab_size=24,
        d_model=12,
        n_layers=4,
        n_heads=2,
        btga_head_dim=3,
        gdn_heads=2,
        gdn_head_dim=3,
        gdn_v_heads=4,
        gdn_v_head_dim=3,
        mlp_dim=16,
        seq_len=32,
        use_bar=True,
        layers_per_block=2,
        causal=True,
        kda_decay_lower_bound=-5.0,
        kda_safe_gate=True,
    )
    hybrid = HybridTransformer(cfg).double().eval()
    docs = [torch.randint(0, 24, (1, 10), generator=torch.Generator().manual_seed(i + 10)) for i in range(2)]
    lenses_bar = fit_rs_lenses(
        hybrid,
        docs,
        skip_first=2,
        drop_last=False,
        rules="relp",
        compile_steps=False,
    )
    assert lenses_bar.R_out.shape == (4, 12, 12)
    assert lenses_bar.R_in is not None and lenses_bar.R_attn is not None
    assert torch.isfinite(lenses_bar.R_out).all()

    # 2. SproutForCausalLM(linear_mixer="kda")
    hf_model = _make_sprout_hf_kda().double()
    lenses_hf = fit_rs_lenses(
        hf_model,
        docs,
        skip_first=2,
        drop_last=False,
        rules="relp",
        compile_steps=False,
    )
    assert torch.isfinite(lenses_hf.R_out).all()
    assert torch.isfinite(lenses_hf.S_out).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_rslens_bkda_mps_parity() -> None:
    model_cpu = _make_bkda_organism(decay_lower_bound=-5.0)
    model_mps = _make_bkda_organism(decay_lower_bound=-5.0)
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")

    docs_cpu = [torch.randint(0, 24, (1, 12), generator=torch.Generator().manual_seed(i + 30)) for i in range(2)]
    docs_mps = [d.to("mps") for d in docs_cpu]

    l_cpu = fit_rs_lenses(model_cpu, docs_cpu, skip_first=2, drop_last=False, compile_steps=False)
    l_mps = fit_rs_lenses(model_mps, docs_mps, skip_first=2, drop_last=False, compile_steps=False)

    assert torch.allclose(l_mps.R_out.cpu(), l_cpu.R_out, atol=1e-4, rtol=1e-4)
    assert torch.allclose(l_mps.S_out.cpu(), l_cpu.S_out, atol=1e-4, rtol=1e-4)
