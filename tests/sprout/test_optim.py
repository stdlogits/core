"""Tests for sprout.optim (NorMuonH, NAdam, WSDSchedule, parameter grouping)."""

from __future__ import annotations

import math
from typing import Literal, cast

import pytest
import torch
from torch import nn

from sprout.models import OrganismConfig, build_organism
from sprout.optim import (
    FREE_CONTROL_GROUP,
    NAdam,
    NorMuonH,
    WSDSchedule,
    apply_schedule,
    build_optimizers,
    group_parameters,
)


def test_normuonh_hyperball_2d_and_3d_spheres_and_free_control() -> None:
    torch.manual_seed(0)
    tall = nn.Parameter(torch.randn(16, 8))
    wide = nn.Parameter(torch.randn(6, 12))
    square = nn.Parameter(torch.randn(8, 8))
    bilinear_3d = nn.Parameter(torch.eye(6).unsqueeze(0).expand(4, -1, -1).clone())
    ctrl = nn.Parameter(torch.randn(10, 8) * 0.5)

    r_tall = tall.detach().norm().item()
    r_wide = wide.detach().norm().item()
    r_sq = square.detach().norm().item()
    r_3d = bilinear_3d.detach().norm(dim=(-2, -1)).clone()
    r_ctrl_0 = ctrl.detach().norm().item()

    opt = NorMuonH(
        [
            {"params": [tall, wide, square, bilinear_3d], "lr": 0.1, "hyperball": True},
            {"params": [ctrl], "lr": 0.1, "hyperball": False},
        ]
    )

    for _ in range(5):
        opt.zero_grad()
        loss = (
            (tall * 1.3).square().sum()
            + (wide - 0.5).square().sum()
            + square.sum()
            + (bilinear_3d - 0.2).square().sum()
            + (ctrl - 3.0).square().sum()
        )
        loss.backward()
        opt.step()

    assert abs(tall.detach().norm().item() - r_tall) < 1e-5
    assert abs(wide.detach().norm().item() - r_wide) < 1e-5
    assert abs(square.detach().norm().item() - r_sq) < 1e-5
    assert torch.allclose(bilinear_3d.detach().norm(dim=(-2, -1)), r_3d, atol=1e-5)
    # Free-norm control matrix must NOT be constrained to its initial sphere.
    assert abs(ctrl.detach().norm().item() - r_ctrl_0) > 1e-2


def test_normuonh_lr_zero_preserves_weights_and_updates_moments() -> None:
    torch.manual_seed(1)
    w = nn.Parameter(torch.randn(8, 6))
    before = w.detach().clone()
    opt = NorMuonH([w], lr=0.0, hyperball=True)

    w.grad = torch.randn_like(w)
    opt.step()
    assert torch.equal(w.detach(), before)
    assert opt.state[w]["momentum"].abs().sum().item() > 0.0
    assert opt.state[w]["second_moment"].abs().sum().item() > 0.0


def test_normuonh_bf16_ns_momentum_dtype_and_materialize() -> None:
    torch.manual_seed(2)
    w2d = nn.Parameter(torch.randn(8, 12, dtype=torch.float32))
    w3d = nn.Parameter(torch.randn(3, 6, 6, dtype=torch.float32))
    r2d = w2d.detach().norm().item()
    r3d = w3d.detach().norm(dim=(-2, -1)).clone()

    opt = NorMuonH(
        [w2d, w3d],
        lr=0.05,
        hyperball=True,
        bf16_ns=True,
        momentum_dtype=torch.bfloat16,
    )
    opt.materialize()

    # Cast working parameters to BF16 after materializing FP32 masters.
    with torch.no_grad():
        w2d.data = w2d.data.to(torch.bfloat16)
        w3d.data = w3d.data.to(torch.bfloat16)

    for _ in range(4):
        w2d.grad = torch.randn_like(w2d)
        w3d.grad = torch.randn_like(w3d)
        opt.step()

    assert w2d.dtype == torch.bfloat16
    assert w3d.dtype == torch.bfloat16
    assert opt.state[w2d]["master"].dtype == torch.float32
    assert opt.state[w2d]["momentum"].dtype == torch.bfloat16
    # FP32 masters sit strictly on exact FP32 Hyperball spheres.
    assert abs(opt.state[w2d]["master"].norm().item() - r2d) < 1e-5
    assert torch.allclose(opt.state[w3d]["master"].norm(dim=(-2, -1)), r3d, atol=1e-5)
    # Working BF16 weights match cast of FP32 masters.
    assert torch.equal(w2d.detach(), opt.state[w2d]["master"].to(torch.bfloat16))
    assert torch.equal(w3d.detach(), opt.state[w3d]["master"].to(torch.bfloat16))


def test_nadam_min_val_clamp_lr_zero_and_materialize() -> None:
    torch.manual_seed(3)
    gain = nn.Parameter(torch.full((6,), 0.2, dtype=torch.float32))
    bias = nn.Parameter(torch.zeros((6,), dtype=torch.float32))

    opt = NAdam(
        [
            {"params": [gain], "lr": 0.5, "min_val": 0.05},
            {"params": [bias], "lr": 0.5, "min_val": None},
        ]
    )
    opt.materialize()

    # Cast working params to BF16.
    with torch.no_grad():
        gain.data = gain.data.to(torch.bfloat16)
        bias.data = bias.data.to(torch.bfloat16)

    # Large positive gradients push parameters downward; gain must stay >= 0.05 while bias goes negative.
    for _ in range(5):
        gain.grad = torch.full_like(gain, 10.0)
        bias.grad = torch.full_like(bias, 10.0)
        opt.step()

    assert opt.state[gain]["master"].dtype == torch.float32
    assert (opt.state[gain]["master"] >= 0.05 - 1e-7).all()
    assert (gain.detach().float() >= 0.05 - 1e-3).all()
    assert (opt.state[bias]["master"] < -0.5).all()

    # lr == 0 preserves weights.
    snap = gain.detach().clone()
    for g in opt.param_groups:
        g["lr"] = 0.0
    gain.grad = torch.ones_like(gain)
    bias.grad = torch.ones_like(bias)
    opt.step()
    assert torch.equal(gain.detach(), snap)


def test_wsd_schedule_standard_and_ref_steps() -> None:
    sched = WSDSchedule(total_steps=100, warmup_frac=0.1, cooldown_frac=0.25)
    assert sched.warmup_steps == 10
    assert sched.cooldown_steps == 25
    assert sched.stable_end == 75
    assert sched.phase(1) == "warmup"
    assert math.isclose(sched.multiplier(1), 0.1)
    assert math.isclose(sched.multiplier(10), 1.0)
    assert sched.phase(11) == "stable"
    assert math.isclose(sched.multiplier(50), 1.0)
    assert math.isclose(sched.multiplier(75), 1.0)
    assert sched.phase(76) == "cooldown"
    assert math.isclose(sched.multiplier(76), 1.0 - math.sqrt(1.0 / 25.0))
    assert math.isclose(sched.multiplier(100), 0.0, abs_tol=1e-12)

    with pytest.raises(ValueError):
        sched.multiplier(0)
    with pytest.raises(ValueError):
        sched.multiplier(101)

    # Extended-stable schedule with ref_steps < total_steps.
    ext = WSDSchedule(total_steps=200, warmup_frac=0.05, cooldown_frac=0.25, ref_steps=100)
    assert ext.warmup_steps == 5
    assert ext.flat_step == 75
    assert ext.stable_end == 150
    assert ext.phase(5) == "warmup"
    assert ext.phase(50) == "stable"
    assert math.isclose(ext.multiplier(75), 1.0)
    assert ext.phase(100) == "rsqrt"
    assert math.isclose(ext.multiplier(100), math.sqrt(75.0 / 100.0))
    assert ext.phase(160) == "cooldown"
    expected_160 = (1.0 - math.sqrt(10.0 / 50.0)) * math.sqrt(75.0 / 160.0)
    assert math.isclose(ext.multiplier(160), expected_160)
    assert math.isclose(ext.multiplier(200), 0.0, abs_tol=1e-12)


@pytest.mark.parametrize("arch", ["btga", "hybrid", "bgdn"])
def test_parameter_grouping_and_step_on_organisms(arch: Literal["btga", "hybrid", "bgdn"]) -> None:
    cfg = OrganismConfig(
        arch=arch,
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=12,
        vocab_size=6,
        output_size=4,
        seq_len=6,
    )
    model = build_organism(cfg, seed=0)
    groups = group_parameters(model)

    all_grouped = [p for plist in groups.values() for p in plist]
    all_trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(all_grouped) == len(all_trainable)
    assert {id(p) for p in all_grouped} == {id(p) for p in all_trainable}

    by_id = {id(p): gname for gname, plist in groups.items() for p in plist}
    for name, p in model.named_parameters():
        if name.endswith(".mlp.gate_proj.weight"):
            assert by_id[id(p)] == "normuonh"
        elif name.endswith(".attn.gate_proj.weight"):
            assert by_id[id(p)] == FREE_CONTROL_GROUP
        elif name.endswith((".attn.a_proj.weight", ".attn.b_proj.weight", ".attn.g_proj.weight")):
            assert by_id[id(p)] == FREE_CONTROL_GROUP
        elif name.endswith(".qk_bilinear"):
            assert by_id[id(p)] == "normuonh"
        elif name == "unembed.weight":
            assert by_id[id(p)] == "nadam"
        elif name.endswith("_router.query"):
            assert by_id[id(p)] == "nadam_router"

    opts = build_optimizers(model, lr=1e-3)
    sched = WSDSchedule(total_steps=10)
    rates = apply_schedule(opts, sched, step=5)
    assert "normuonh" in rates and "nadam" in rates

    x = torch.randint(0, 6, (2, 6))
    model(x).square().mean().backward()
    for opt in opts:
        opt.step()


def test_parameter_grouping_and_step_on_hf_sprout() -> None:
    from sprout.hf import SproutConfig, SproutForCausalLM

    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg)
    groups = group_parameters(lm)
    all_grouped = [p for plist in groups.values() for p in plist]
    all_trainable = [p for p in lm.parameters() if p.requires_grad]
    assert len(all_grouped) == len(all_trainable)
    assert {id(p) for p in all_grouped} == {id(p) for p in all_trainable}

    by_id = {id(p): gname for gname, plist in groups.items() for p in plist}
    for name, p in lm.named_parameters():
        if name.endswith(".mlp.gate_proj.weight"):
            assert by_id[id(p)] == "normuonh"
        elif name.endswith(".self_attn.attn_gate.weight"):
            assert by_id[id(p)] == FREE_CONTROL_GROUP
        elif name.endswith(
            (".linear_attn.a_proj.weight", ".linear_attn.b_proj.weight", ".linear_attn.g_proj.weight")
        ):
            assert by_id[id(p)] == FREE_CONTROL_GROUP
        elif name.endswith(".qk_bilinear"):
            assert by_id[id(p)] == "normuonh"
        elif name == "lm_head.weight":
            assert by_id[id(p)] == "nadam"
        elif name.endswith("_router.query"):
            assert by_id[id(p)] == "nadam_router"
        elif name.endswith((".A_log", ".dt_bias", ".conv1d.weight", "embed_tokens.weight")):
            assert by_id[id(p)] == "nadam_gain"

    opts = build_optimizers(lm, lr=1e-3, materialize=True)
    ids = torch.randint(0, 32, (2, 6))
    out = lm(input_ids=ids, labels=ids)
    cast(torch.Tensor, out.loss).backward()
    for opt in opts:
        opt.step()


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_normuonh_mps_step_preserves_sphere() -> None:
    dev = torch.device("mps")
    w = nn.Parameter(torch.randn(12, 8, device=dev))
    r0 = w.detach().norm().item()
    opt = NorMuonH([w], lr=0.05, hyperball=True)
    w.grad = torch.randn_like(w)
    opt.step()
    assert abs(w.detach().norm().item() - r0) < 1e-4


def test_normuonh_exact_shape_bucketing_no_padding_bloat() -> None:
    """Sprout-like multi-shape models must not pad small bilinear matrices to MLP size."""
    torch.manual_seed(11)
    # Mimic Sprout's disparate parameter shapes: 192 small square bilinear slices + wide/tall MLPs + projections.
    bilinears = [nn.Parameter(torch.eye(16).unsqueeze(0).expand(16, -1, -1).clone()) for _ in range(12)]
    mlp_up = [nn.Parameter(torch.randn(256, 64)) for _ in range(8)]
    mlp_down = [nn.Parameter(torch.randn(64, 256)) for _ in range(8)]
    attn_q = [nn.Parameter(torch.randn(64, 64)) for _ in range(8)]
    ctrl_a = [nn.Parameter(torch.randn(16, 64)) for _ in range(12)]

    all_params = bilinears + mlp_up + mlp_down + attn_q + ctrl_a
    actual_elements = sum(p.numel() for p in all_params)

    opt = NorMuonH(
        [
            {"params": bilinears + mlp_up + mlp_down + attn_q, "lr": 0.05, "hyperball": True},
            {"params": ctrl_a, "lr": 0.02, "hyperball": False},
        ]
    )
    opt.materialize()

    bucket_elements = sum(b.master.numel() for b in opt._bucket_cache.values())
    assert bucket_elements <= int(1.25 * actual_elements)
    assert bucket_elements == actual_elements

    # Canonical shapes should be exact: (16, 16), (256, 64) [shared by up+down], (64, 64), (64, 16).
    canonical_shapes = {b.canonical_shape for b in opt._bucket_cache.values()}
    assert canonical_shapes == {(16, 16), (256, 64), (64, 64), (64, 16)}

    r_bil0 = bilinears[0].detach().norm(dim=(-2, -1)).clone()
    r_up0 = mlp_up[0].detach().norm().item()
    r_down0 = mlp_down[0].detach().norm().item()
    for p in all_params:
        p.grad = torch.randn_like(p)
    opt.step()
    assert torch.allclose(bilinears[0].detach().norm(dim=(-2, -1)), r_bil0, atol=1e-5)
    assert abs(mlp_up[0].detach().norm().item() - r_up0) < 1e-5
    assert abs(mlp_down[0].detach().norm().item() - r_down0) < 1e-5


def test_normuonh_and_nadam_compile_matches_eager() -> None:
    torch.manual_seed(17)
    w_eager = nn.Parameter(torch.randn(12, 8))
    w_comp = nn.Parameter(w_eager.detach().clone())
    v_eager = nn.Parameter(torch.randn(10))
    v_comp = nn.Parameter(v_eager.detach().clone())

    opt_m_eager = NorMuonH([w_eager], lr=0.05, hyperball=True, compile=False)
    opt_m_comp = NorMuonH([w_comp], lr=0.05, hyperball=True, compile=True)
    opt_n_eager = NAdam([v_eager], lr=0.05, min_val=-0.5, compile=False)
    opt_n_comp = NAdam([v_comp], lr=0.05, min_val=-0.5, compile=True)

    for _ in range(3):
        gw = torch.randn_like(w_eager)
        gv = torch.randn_like(v_eager)
        w_eager.grad = gw.clone()
        w_comp.grad = gw.clone()
        v_eager.grad = gv.clone()
        v_comp.grad = gv.clone()
        opt_m_eager.step()
        opt_m_comp.step()
        opt_n_eager.step()
        opt_n_comp.step()

    assert torch.allclose(w_comp.detach(), w_eager.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_comp.detach(), v_eager.detach(), atol=1e-5, rtol=1e-5)
