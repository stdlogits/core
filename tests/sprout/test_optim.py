"""Tests for sprout.optim (NorMuonH, NAdam, WSDSchedule, parameter grouping)."""

from __future__ import annotations

import copy
import math
import warnings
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
    assert torch.allclose(bilinears[0].detach().norm(dim=(-2, -1)), r_bil0, atol=1e-5, rtol=1e-5)
    assert abs(mlp_up[0].detach().norm().item() - r_up0) / r_up0 < 1e-5
    assert abs(mlp_down[0].detach().norm().item() - r_down0) / r_down0 < 1e-5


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


def test_nadam_no_base_lr_vec_mixed_dtype_bucketing_and_chunked_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.optim as optim_mod

    torch.manual_seed(51)
    p_fp32 = nn.Parameter(torch.randn(16, dtype=torch.float32))
    p_bf16 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_g2 = nn.Parameter(torch.randn(16, dtype=torch.float32))

    opt = NAdam(
        [
            {"params": [p_fp32, p_bf16], "lr": 0.05},
            {"params": [p_g2], "lr": 0.01},
        ]
    )
    p_fp32.grad = torch.randn_like(p_fp32)
    p_bf16.grad = torch.randn_like(p_bf16)
    p_g2.grad = torch.randn_like(p_g2)
    opt.step()

    # No permanent base_lr_vec; separate homogeneous buckets per (group_idx, p.dtype).
    assert len(opt._bucket_cache) == 3
    for b in opt._bucket_cache.values():
        assert not hasattr(b, "base_lr_vec")
        dtypes = {p.dtype for p in b.params}
        assert len(dtypes) == 1

    # Materialize all FP32, then cast only ONE param in the group to BF16 -> re-buckets cleanly.
    q1 = nn.Parameter(torch.randn(12, dtype=torch.float32))
    q2 = nn.Parameter(torch.randn(12, dtype=torch.float32))
    q1_orig = q1.detach().clone()
    opt_mix = NAdam([q1, q2], lr=0.02)
    opt_mix.materialize()
    assert len(opt_mix._bucket_cache) == 1
    with torch.no_grad():
        q1.data = q1.data.to(torch.bfloat16)
    q1.grad = torch.randn_like(q1)
    q2.grad = torch.randn_like(q2)
    opt_mix.step()
    assert len(opt_mix._bucket_cache) == 2
    assert opt_mix.state[q1]["master"].dtype == torch.float32
    assert not torch.equal(opt_mix.state[q1]["master"], q1_orig)

    # Chunked huge-param parity (eager & compiled, lr > 0 & lr == 0).
    for use_compile in (False, True):
        big_ref = nn.Parameter(torch.randn((16, 8), dtype=torch.float32))
        big_chk = nn.Parameter(big_ref.detach().clone())
        opt_ref = NAdam([big_ref], lr=0.03, min_val=-1.0, compile=use_compile)
        opt_chk = NAdam([big_chk], lr=0.03, min_val=-1.0, compile=use_compile)
        opt_ref.materialize()
        opt_chk.materialize()
        with torch.no_grad():
            big_ref.data = big_ref.data.to(torch.bfloat16)
            big_chk.data = big_chk.data.to(torch.bfloat16)

        for step_idx in range(3):
            g = torch.randn((16, 8), dtype=torch.bfloat16)
            big_ref.grad = g.clone()
            big_chk.grad = g.clone()
            if step_idx == 2:
                opt_ref.param_groups[0]["lr"] = 0.0
                opt_chk.param_groups[0]["lr"] = 0.0
            opt_ref.step()
            with monkeypatch.context() as mp:
                mp.setattr(optim_mod, "_NADAM_CHUNK_NUMEL", 32)
                opt_chk.step()
        assert torch.allclose(
            opt_chk.state[big_chk]["master"], opt_ref.state[big_ref]["master"], atol=1e-6
        )
        assert torch.equal(big_chk.detach(), big_ref.detach())


def test_normuonh_shared_scratch_mixed_dtype_foreach_and_many_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.optim as optim_mod

    torch.manual_seed(61)
    # 10 distinct canonical shapes + one wide matrix so both zero-copy singleton and scratch paths run.
    shapes = [(8 + 2 * i, 6 + i) for i in range(10)] + [(6, 12)]
    params_eager = [nn.Parameter(torch.randn(r, c)) for r, c in shapes]
    params_comp = [nn.Parameter(p.detach().clone()) for p in params_eager]

    opt_e = NorMuonH(params_eager, lr=0.05, hyperball=True, compile=False)
    opt_c = NorMuonH(params_comp, lr=0.05, hyperball=True, compile=True)
    opt_e.materialize()
    opt_c.materialize()

    # No permanent per-bucket grad_buf or short_inv; scratch is lazily allocated on step().
    assert len(opt_e._grad_scratch) == 0
    for b in opt_e._bucket_cache.values():
        assert not hasattr(b, "grad_buf")
        assert not hasattr(b, "short_inv")

    with torch.no_grad():
        for pe, pc in zip(params_eager, params_comp):
            pe.data = pe.data.to(torch.bfloat16)
            pc.data = pc.data.to(torch.bfloat16)

    for _ in range(2):
        for pe, pc in zip(params_eager, params_comp):
            g = torch.randn_like(pe)
            pe.grad = g.clone()
            pc.grad = g.clone()
        opt_e.step()
        opt_c.step()

    # Shared scratch buffer is sized to the largest single bucket, NOT the sum of all buckets.
    max_bucket_numel = max(b.master.numel() for b in opt_e._bucket_cache.values())
    total_numel = sum(b.master.numel() for b in opt_e._bucket_cache.values())
    assert total_numel > max_bucket_numel
    assert list(opt_e._grad_scratch.keys()) == [(torch.device("cpu"), torch.float32)]
    assert opt_e._grad_scratch[(torch.device("cpu"), torch.float32)].numel() == max_bucket_numel

    # Compiled optimizer skips _grad_scratch for untransposed contiguous singletons, so its
    # native BF16 scratch is sized only to the wide (6, 12) matrix (72 elements).
    assert list(opt_c._grad_scratch.keys()) == [(torch.device("cpu"), torch.bfloat16)]
    assert opt_c._grad_scratch[(torch.device("cpu"), torch.bfloat16)].numel() == 6 * 12

    for pe, pc in zip(params_eager, params_comp):
        assert torch.allclose(
            opt_c.state[pc]["master"], opt_e.state[pe]["master"], atol=1e-5, rtol=1e-5
        )

    # Mixed-dtype bucket (FP32 tall + BF16 wide sharing canonical shape (12, 8)) uses grouped _foreach_copy_.
    w_f32 = nn.Parameter(torch.randn(12, 8, dtype=torch.float32))
    w_bf16 = nn.Parameter(torch.randn(8, 12, dtype=torch.bfloat16))
    opt_mix = NorMuonH([w_f32, w_bf16], lr=0.05, hyperball=True)
    w_f32.grad = torch.randn_like(w_f32)
    w_bf16.grad = torch.randn_like(w_bf16)

    foreach_calls: list[list[torch.dtype]] = []
    orig_foreach = optim_mod._foreach_copy_

    def spy_foreach(dst: list[torch.Tensor], src: list[torch.Tensor]) -> None:
        foreach_calls.append([t.dtype for t in dst])
        orig_foreach(dst, src)

    monkeypatch.setattr(optim_mod, "_foreach_copy_", spy_foreach)
    opt_mix.step()
    assert len(foreach_calls) == 2
    assert {tuple(c) for c in foreach_calls} == {(torch.float32,), (torch.bfloat16,)}


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_normuonh_and_nadam_evict_stale_buckets_on_device_move() -> None:
    w = nn.Parameter(torch.randn(12, 8))
    v = nn.Parameter(torch.randn(16))
    opt_m = NorMuonH([w], lr=0.05, hyperball=True)
    opt_n = NAdam([v], lr=0.05)

    w.grad = torch.randn_like(w)
    v.grad = torch.randn_like(v)
    opt_m.step()
    opt_n.step()
    assert len(opt_m._bucket_cache) == 1
    assert len(opt_n._bucket_cache) == 1

    # Move params to MPS and step: old CPU buckets and scratch must be evicted.
    with torch.no_grad():
        w.data = w.data.to("mps")
        v.data = v.data.to("mps")
    w.grad = torch.randn_like(w)
    v.grad = torch.randn_like(v)
    opt_m.step()
    opt_n.step()

    assert len(opt_m._bucket_cache) == 1
    assert len(opt_n._bucket_cache) == 1
    assert next(iter(opt_m._bucket_cache.values())).device.type == "mps"
    assert next(iter(opt_n._bucket_cache.values())).device.type == "mps"
    assert all(dev.type == "mps" for dev, _ in opt_m._grad_scratch)


def test_nadam_no_pinned_host_buffer_consecutive_steps_and_version_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.optim as optim_mod

    torch.manual_seed(71)
    p_eager = nn.Parameter(torch.randn(64, dtype=torch.float32))
    p_comp = nn.Parameter(p_eager.detach().clone())

    opt_e = NAdam([p_eager], lr=0.05, min_val=-1.5, compile=False)
    opt_c = NAdam([p_comp], lr=0.05, min_val=-1.5, compile=True)

    # Consecutive steps with varying LR must match eager exactly with zero mutable host staging buffer.
    for step_idx, lr in enumerate((0.05, 0.02, 0.08, 0.01, 0.03), start=1):
        opt_e.param_groups[0]["lr"] = lr
        opt_c.param_groups[0]["lr"] = lr
        g = torch.randn_like(p_eager)
        p_eager.grad = g.clone()
        p_comp.grad = g.clone()
        opt_e.step()
        opt_c.step()

        bucket = next(iter(opt_c._bucket_cache.values()))
        assert not hasattr(bucket, "step_coeffs_cpu")
        assert bucket.step_coeffs.device == p_comp.device
        assert all(v.device == p_comp.device and v.ndim == 0 for v in bucket.step_coeffs_views)
        assert bucket.step == step_idx
        assert torch.allclose(p_comp.detach(), p_eager.detach(), atol=1e-6, rtol=1e-6)

    # Chunked huge-param path must use p0.view(-1) so autograd _version tracking is preserved.
    big = nn.Parameter(torch.randn((16, 8), dtype=torch.float32))
    opt_big = NAdam([big], lr=0.03)
    opt_big.materialize()
    v_before = big._version
    big.grad = torch.randn_like(big)
    with monkeypatch.context() as mp:
        mp.setattr(optim_mod, "_NADAM_CHUNK_NUMEL", 32)
        opt_big.step()
    assert big._version > v_before


def test_normuonh_max_bucket_elements_partitioning_and_parity() -> None:
    torch.manual_seed(83)
    with pytest.raises(ValueError, match="max_bucket_elements"):
        NorMuonH([nn.Parameter(torch.randn(8, 6))], max_bucket_elements=0)

    # 5 tall (16x8 = 128 elems), 4 wide (8x16 = 128 elems, same canonical shape (16, 8)),
    # plus 1 oversized 3D tensor (6x16x8 = 768 elems > cap=300) sharing canonical shape (16, 8).
    def _make_params() -> list[nn.Parameter]:
        torch.manual_seed(83)
        tall = [nn.Parameter(torch.randn(16, 8)) for _ in range(5)]
        wide = [nn.Parameter(torch.randn(8, 16)) for _ in range(4)]
        oversized = [nn.Parameter(torch.randn(6, 16, 8))]
        return tall + wide + oversized

    cap = 300  # Fits at most 2 matrices of 128 elems (256 <= 300); oversized (768) gets singleton.
    for use_compile in (False, True):
        p_full = _make_params()
        p_part = _make_params()

        opt_full = NorMuonH(p_full, lr=0.05, hyperball=True, compile=use_compile, max_bucket_elements=None)
        opt_part = NorMuonH(p_part, lr=0.05, hyperball=True, compile=use_compile, max_bucket_elements=cap)
        opt_full.materialize()
        opt_part.materialize()

        assert len(opt_full._bucket_cache) == 1
        assert len(opt_part._bucket_cache) > 1
        for b in opt_part._bucket_cache.values():
            if len(b.params) > 1:
                assert b.master.numel() <= cap
            else:
                # Single matrix larger than cap is never split.
                assert b.master.numel() == b.params[0].numel()
        # Oversized 3D tensor must remain intact in its own singleton bucket.
        oversized_buckets = [
            b for b in opt_part._bucket_cache.values() if any(p is p_part[-1] for p in b.params)
        ]
        assert len(oversized_buckets) == 1 and len(oversized_buckets[0].params) == 1

        for step_idx in range(3):
            if step_idx == 2:
                opt_full.param_groups[0]["lr"] = 0.0
                opt_part.param_groups[0]["lr"] = 0.0
            for pf, pp in zip(p_full, p_part):
                g = torch.randn_like(pf)
                pf.grad = g.clone()
                pp.grad = g.clone()
            opt_full.step()
            opt_part.step()

        # Bounded shared scratch is strictly smaller than unpartitioned bucket scratch.
        scratch_full = opt_full._grad_scratch[(torch.device("cpu"), torch.float32)].numel()
        scratch_part = opt_part._grad_scratch[(torch.device("cpu"), torch.float32)].numel()
        assert scratch_part < scratch_full

        for pf, pp in zip(p_full, p_part):
            assert torch.allclose(pp.detach(), pf.detach(), atol=1e-6, rtol=1e-6)
            assert torch.allclose(opt_part.state[pp]["master"], opt_full.state[pf]["master"], atol=1e-6)
            assert torch.allclose(
                opt_part.state[pp]["momentum"], opt_full.state[pf]["momentum"], atol=1e-6
            )
            assert torch.allclose(
                opt_part.state[pp]["second_moment"], opt_full.state[pf]["second_moment"], atol=1e-6
            )


@pytest.mark.parametrize("momentum_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_fallback", [False, True])
def test_normuonh_bf16_load_state_dict_exact_zero_diff(
    momentum_dtype: torch.dtype,
    use_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5 steps -> state_dict -> fresh BF16 optimizer load_state_dict -> 5 steps gives exact 0.0 diff."""
    torch.manual_seed(101)
    w_tall = nn.Parameter(torch.randn(16, 8, dtype=torch.float32))
    w_wide = nn.Parameter(torch.randn(6, 12, dtype=torch.float32))
    w_3d = nn.Parameter(torch.eye(6, dtype=torch.float32).unsqueeze(0).expand(3, -1, -1).clone())
    w_ctrl = nn.Parameter(torch.randn(10, 8, dtype=torch.float32))

    opt = NorMuonH(
        [
            {"params": [w_tall, w_wide, w_3d], "lr": 0.05, "hyperball": True},
            {"params": [w_ctrl], "lr": 0.02, "hyperball": False},
        ],
        momentum_dtype=momentum_dtype,
    )
    opt.materialize()
    params = [w_tall, w_wide, w_3d, w_ctrl]
    with torch.no_grad():
        for p in params:
            p.data = p.data.to(torch.bfloat16)

    for _ in range(5):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()

    ckpt = copy.deepcopy(opt.state_dict())
    snap_bf16 = [p.detach().clone() for p in params]

    # Prepare 5 deterministic future gradients.
    future_grads = [[torch.randn_like(p) for p in params] for _ in range(5)]

    # Continue original optimizer for 5 more steps.
    for step_grads in future_grads:
        for p, g in zip(params, step_grads):
            p.grad = g.clone()
        opt.step()

    # Fresh BF16 params + fresh optimizer (pre-materialized to verify cache/scratch eviction too).
    params_res = [nn.Parameter(t.clone()) for t in snap_bf16]
    opt_res = NorMuonH(
        [
            {"params": params_res[:3], "lr": 0.05, "hyperball": True},
            {"params": params_res[3:], "lr": 0.02, "hyperball": False},
        ],
        momentum_dtype=momentum_dtype,
    )
    opt_res.materialize()

    with monkeypatch.context() as mp, warnings.catch_warnings():
        if use_fallback:
            warnings.simplefilter("ignore", FutureWarning)
            mp.setattr(torch.optim, "preserve_state_dtype_on_load", None, raising=False)
        opt_res.load_state_dict(ckpt)

    assert opt_res._fast_plan is None
    assert len(opt_res._bucket_cache) == 0
    assert len(opt_res._grad_scratch) == 0
    for pr in params_res:
        st = opt_res.state[pr]
        assert st["master"].dtype == torch.float32
        assert st["radius"].dtype == torch.float32
        assert st["second_moment"].dtype == torch.float32
        assert st["spectral_vector"].dtype == torch.float32
        assert st["momentum"].dtype == momentum_dtype

    for step_grads in future_grads:
        for pr, g in zip(params_res, step_grads):
            pr.grad = g.clone()
        opt_res.step()

    for p_ref, p_res in zip(params, params_res):
        assert (p_res.detach().float() - p_ref.detach().float()).abs().max().item() == 0.0
        assert (
            (opt_res.state[p_res]["master"] - opt.state[p_ref]["master"]).abs().max().item() == 0.0
        )


@pytest.mark.parametrize("use_fallback", [False, True])
def test_nadam_bf16_load_state_dict_exact_zero_diff(
    use_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5 steps -> state_dict -> fresh BF16 NAdam load_state_dict -> 5 steps gives exact 0.0 diff."""
    torch.manual_seed(102)
    p_gain = nn.Parameter(torch.full((16,), 0.3, dtype=torch.float32))
    p_emb = nn.Parameter(torch.randn(12, 8, dtype=torch.float32))

    opt = NAdam(
        [
            {"params": [p_gain], "lr": 0.05, "min_val": 0.05},
            {"params": [p_emb], "lr": 0.02, "min_val": None},
        ]
    )
    opt.materialize()
    params = [p_gain, p_emb]
    with torch.no_grad():
        for p in params:
            p.data = p.data.to(torch.bfloat16)

    for _ in range(5):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()

    ckpt = copy.deepcopy(opt.state_dict())
    snap_bf16 = [p.detach().clone() for p in params]
    future_grads = [[torch.randn_like(p) for p in params] for _ in range(5)]

    for step_grads in future_grads:
        for p, g in zip(params, step_grads):
            p.grad = g.clone()
        opt.step()

    params_res = [nn.Parameter(t.clone()) for t in snap_bf16]
    opt_res = NAdam(
        [
            {"params": [params_res[0]], "lr": 0.05, "min_val": 0.05},
            {"params": [params_res[1]], "lr": 0.02, "min_val": None},
        ]
    )
    opt_res.materialize()

    with monkeypatch.context() as mp, warnings.catch_warnings():
        if use_fallback:
            warnings.simplefilter("ignore", FutureWarning)
            mp.setattr(torch.optim, "preserve_state_dtype_on_load", None, raising=False)
        opt_res.load_state_dict(ckpt)

    assert opt_res._fast_plan is None
    assert len(opt_res._bucket_cache) == 0
    for pr in params_res:
        st = opt_res.state[pr]
        assert st["master"].dtype == torch.float32
        assert st["exp_avg"].dtype == torch.float32
        assert st["exp_avg_sq"].dtype == torch.float32

    for step_grads in future_grads:
        for pr, g in zip(params_res, step_grads):
            pr.grad = g.clone()
        opt_res.step()

    for p_ref, p_res in zip(params, params_res):
        assert (p_res.detach().float() - p_ref.detach().float()).abs().max().item() == 0.0
        assert (
            (opt_res.state[p_res]["master"] - opt.state[p_ref]["master"]).abs().max().item() == 0.0
        )


def test_normuonh_compile_bumps_dynamo_cache_size_limit() -> None:
    dynamo = getattr(torch, "_dynamo", None)
    dynamo_cfg = getattr(dynamo, "config", None)
    if dynamo_cfg is None or not hasattr(dynamo_cfg, "cache_size_limit"):
        pytest.skip("torch._dynamo.config.cache_size_limit not available")

    w = nn.Parameter(torch.randn(8, 6))
    orig_limit = int(dynamo_cfg.cache_size_limit)
    try:
        dynamo_cfg.cache_size_limit = 8
        NorMuonH([w], compile=False)
        assert int(dynamo_cfg.cache_size_limit) == 8
        NorMuonH([w], compile=True)
        assert int(dynamo_cfg.cache_size_limit) >= 32

        # Never lowers an already-higher user-configured limit.
        dynamo_cfg.cache_size_limit = 64
        NorMuonH([w], compile=True)
        assert int(dynamo_cfg.cache_size_limit) == 64

        dynamo_cfg.cache_size_limit = 8
        NAdam([w], compile=True)
        assert int(dynamo_cfg.cache_size_limit) >= 32
    finally:
        dynamo_cfg.cache_size_limit = orig_limit


def test_normuonh_and_nadam_add_param_group_hyperparam_mutations_and_closure() -> None:
    torch.manual_seed(301)
    # 1. NorMuonH: add_param_group after materialize() must update newly added parameter.
    p1 = nn.Parameter(torch.randn(8, 6))
    p2 = nn.Parameter(torch.randn(8, 6))
    p2_init = p2.detach().clone()
    opt_m = NorMuonH([{"params": [p1], "lr": 0.1, "hyperball": True}])
    opt_m.materialize()
    opt_m.add_param_group({"params": [p2], "lr": 0.1, "hyperball": True})
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    opt_m.step()
    assert not torch.equal(p2.detach(), p2_init)

    # 2. NorMuonH: mutating hyperball=True -> False after materialize/step stops sphere retraction.
    r1_before = p1.detach().norm().item()
    opt_m.param_groups[0]["hyperball"] = False
    for _ in range(3):
        p1.grad = -p1.detach().clone()  # radial outward gradient
        p2.grad = torch.randn_like(p2)
        opt_m.step()
    assert abs(p1.detach().norm().item() - r1_before) > 1e-2

    # 3. NorMuonH: standard PyTorch closure calling backward() succeeds.
    def closure_m() -> float:
        opt_m.zero_grad()
        loss = (p1.square().sum() + p2.square().sum()) * 0.5
        loss.backward()
        return float(loss.item())

    loss_m = opt_m.step(closure_m)
    assert loss_m is not None and math.isfinite(loss_m)

    # 4. NAdam: add_param_group after materialize(), min_val mutation, and closure().
    v1 = nn.Parameter(torch.full((8,), 0.2))
    v2 = nn.Parameter(torch.full((8,), 0.2))
    v2_init = v2.detach().clone()
    opt_n = NAdam([{"params": [v1], "lr": 0.5, "min_val": 0.1}])
    opt_n.materialize()
    opt_n.add_param_group({"params": [v2], "lr": 0.5, "min_val": None})
    v1.grad = torch.full_like(v1, 5.0)
    v2.grad = torch.full_like(v2, 5.0)
    opt_n.step()
    assert not torch.equal(v2.detach(), v2_init)
    assert (v1.detach() >= 0.1 - 1e-6).all()

    opt_n.param_groups[0]["min_val"] = None
    for _ in range(5):
        v1.grad = torch.full_like(v1, 10.0)
        v2.grad = torch.full_like(v2, 1.0)
        opt_n.step()
    assert (v1.detach() < 0.0).all()

    def closure_n() -> float:
        opt_n.zero_grad()
        loss = (v1.square().sum() + v2.square().sum()) * 0.5
        loss.backward()
        return float(loss.item())

    loss_n = opt_n.step(closure_n)
    assert loss_n is not None and math.isfinite(loss_n)


def test_normuonh_pure_free_norm_bucket_matches_mixed_bucket() -> None:
    torch.manual_seed(302)
    c_pure = nn.Parameter(torch.randn(10, 6))
    c_mix = nn.Parameter(c_pure.detach().clone())
    hb = nn.Parameter(torch.randn(10, 6))

    opt_pure = NorMuonH([{"params": [c_pure], "lr": 0.05, "hyperball": False}])
    opt_mix = NorMuonH(
        [
            {"params": [hb], "lr": 0.05, "hyperball": True},
            {"params": [c_mix], "lr": 0.05, "hyperball": False},
        ]
    )
    for _ in range(4):
        g = torch.randn_like(c_pure)
        c_pure.grad = g.clone()
        c_mix.grad = g.clone()
        hb.grad = torch.randn_like(hb)
        opt_pure.step()
        opt_mix.step()

    assert torch.allclose(c_pure.detach(), c_mix.detach(), atol=1e-6, rtol=1e-6)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_normuonh_mps_bf16_ns_preserves_sphere() -> None:
    dev = torch.device("mps")
    torch.manual_seed(303)
    w = nn.Parameter(torch.randn(32, 16, device=dev, dtype=torch.float32))
    r0 = w.detach().norm().item()
    opt = NorMuonH([w], lr=0.05, hyperball=True, bf16_ns=True)
    opt.materialize()
    with torch.no_grad():
        w.data = w.data.to(torch.bfloat16)
    for _ in range(5):
        w.grad = torch.randn_like(w)
        opt.step()
    assert abs(opt.state[w]["master"].norm().item() - r0) < 1e-4


def test_normuonh_hyperball_tiny_grad_no_step_and_all_hyperball_parity() -> None:
    from sprout.optim import _NORMUONH_MAX_BUCKET_ELEMENTS

    torch.manual_seed(304)
    # 1. Tiny noise gradient (eps < u_norm <= tiny) must take zero step for both Hyperball & free-norm.
    w_hb = nn.Parameter(torch.randn(8, 8))
    w_free = nn.Parameter(w_hb.detach().clone())
    w_mix_hb = nn.Parameter(w_hb.detach().clone())
    w_mix_free = nn.Parameter(w_hb.detach().clone())

    opt_hb = NorMuonH([w_hb], lr=0.1, hyperball=True)
    opt_free = NorMuonH([w_free], lr=0.1, hyperball=False)
    opt_mix = NorMuonH(
        [
            {"params": [w_mix_hb], "lr": 0.1, "hyperball": True},
            {"params": [w_mix_free], "lr": 0.1, "hyperball": False},
        ]
    )

    g_tiny = torch.randn(8, 8) * 1e-24
    snap = w_hb.detach().clone()
    for p in (w_hb, w_free, w_mix_hb, w_mix_free):
        p.grad = g_tiny.clone()
    opt_hb.step()
    opt_free.step()
    opt_mix.step()
    assert torch.equal(w_hb.detach(), snap)
    assert torch.equal(w_free.detach(), snap)
    assert torch.equal(w_mix_hb.detach(), snap)
    assert torch.equal(w_mix_free.detach(), snap)

    # 2. Pure all_hyperball bucket matches mixed Hyperball+free-norm bucket exactly.
    hb_pure = nn.Parameter(torch.randn(10, 6))
    hb_mix = nn.Parameter(hb_pure.detach().clone())
    ctrl = nn.Parameter(torch.randn(10, 6))

    opt_all_hb = NorMuonH([{"params": [hb_pure], "lr": 0.05, "hyperball": True}])
    opt_mixed = NorMuonH(
        [
            {"params": [hb_mix], "lr": 0.05, "hyperball": True},
            {"params": [ctrl], "lr": 0.05, "hyperball": False},
        ]
    )
    for _ in range(4):
        g = torch.randn_like(hb_pure)
        hb_pure.grad = g.clone()
        hb_mix.grad = g.clone()
        ctrl.grad = torch.randn_like(ctrl)
        opt_all_hb.step()
        opt_mixed.step()
    assert torch.allclose(hb_pure.detach(), hb_mix.detach(), atol=1e-6, rtol=1e-6)

    # 3. Default bucket cap accommodates multi-matrix Sprout-micro MLP buckets (6656 x 1536 = 10.22M).
    assert _NORMUONH_MAX_BUCKET_ELEMENTS >= 32 * 1024 * 1024


def test_normuonh_spectral_norm_and_baddbmm_ns_parity() -> None:
    from sprout.optim import NS_COEFFS, _newton_schulz_batched, _spectral_norm_batched

    torch.manual_seed(305)
    mat = torch.randn(4, 24, 12)
    vec = torch.randn(4, 12)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    sigma, v_out = _spectral_norm_batched(mat, vec, eps=1e-8)

    # Exact parity against explicit transposed power-iteration reference.
    row_ref = torch.linalg.vector_norm(mat, dim=-1).argmax(dim=-1)
    restart_ref = mat.gather(1, row_ref[:, None, None].expand(-1, 1, mat.shape[-1])).squeeze(1)
    restart_ref = restart_ref / restart_ref.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    warm_img = torch.bmm(mat, vec.unsqueeze(-1)).squeeze(-1)
    rest_img = torch.bmm(mat, restart_ref.unsqueeze(-1)).squeeze(-1)
    img = torch.where(
        warm_img.square().sum(dim=-1, keepdim=True) > rest_img.square().sum(dim=-1, keepdim=True),
        warm_img,
        rest_img,
    )
    cur = vec
    for it in range(3):
        if it:
            img = torch.bmm(mat, cur.unsqueeze(-1)).squeeze(-1)
        left = img / img.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cur = torch.bmm(mat.mT, left.unsqueeze(-1)).squeeze(-1)
        cur = cur / cur.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sigma_ref = torch.bmm(mat, cur.unsqueeze(-1)).squeeze(-1).norm(dim=-1, keepdim=True).unsqueeze(-1)
    assert torch.allclose(sigma, sigma_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(v_out, cur, atol=1e-6, rtol=1e-6)

    # Converges to true leading singular value with more steps.
    sigma_conv, _ = _spectral_norm_batched(mat, vec, eps=1e-8, steps=30)
    true_sigma = torch.linalg.svdvals(mat)[:, 0].view(4, 1, 1)
    assert torch.allclose(sigma_conv, true_sigma, rtol=1e-3, atol=1e-3)

    # baddbmm Newton-Schulz matches explicit polynomial formula to machine precision in FP32.
    a, b, c = NS_COEFFS
    x_ref = mat.mT
    x_ref = x_ref / (x_ref.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        g = torch.bmm(x_ref, x_ref.mT)
        x_ref = a * x_ref + torch.bmm(b * g + c * torch.bmm(g, g), x_ref)
    x_ref = x_ref.mT
    x_new = _newton_schulz_batched(mat, 5, bf16_ns=False)
    assert torch.allclose(x_new, x_ref, atol=1e-6, rtol=1e-6)

    if torch.backends.mps.is_available():
        s_mps, v_mps = _spectral_norm_batched(mat.to("mps"), vec.to("mps"), eps=1e-8)
        assert torch.allclose(s_mps.cpu(), sigma, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v_mps.cpu(), v_out, atol=1e-5, rtol=1e-5)
        x_mps = _newton_schulz_batched(mat.to("mps"), 5, bf16_ns=False)
        assert torch.allclose(x_mps.cpu(), x_new, atol=1e-5, rtol=1e-5)


def test_optim_whole_sprout_audit_r1_fixes() -> None:
    torch.manual_seed(306)
    # 1. NorMuonH & NAdam survive CPU BF16 autocast without crashing or drifting.
    w1 = nn.Parameter(torch.randn(16, 8))
    w2 = nn.Parameter(w1.detach().clone())
    v1 = nn.Parameter(torch.randn(8))
    v2 = nn.Parameter(v1.detach().clone())
    o_ref = NorMuonH([w1], lr=0.05, hyperball=True)
    o_ac = NorMuonH([w2], lr=0.05, hyperball=True)
    n_ref = NAdam([v1], lr=1e-3)
    n_ac = NAdam([v2], lr=1e-3)
    g_w = torch.randn_like(w1)
    g_v = torch.randn_like(v1)
    w1.grad, w2.grad = g_w.clone(), g_w.clone()
    v1.grad, v2.grad = g_v.clone(), g_v.clone()
    o_ref.step()
    n_ref.step()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        o_ac.step()
        n_ac.step()
    assert torch.allclose(w2.detach(), w1.detach(), atol=1e-6, rtol=1e-6)
    assert torch.allclose(v2.detach(), v1.detach(), atol=1e-6, rtol=1e-6)

    # 2. Small-norm Hyperball tangent projection and retraction (||W||_F < eps) preserve sphere radius.
    q = torch.linalg.qr(torch.randn(8, 8))[0]
    for scale_w in (1e-5, 1e-10):
        w_small = nn.Parameter(q * scale_w)
        opt_small = NorMuonH([w_small], lr=0.1, hyperball=True, eps=1e-8)
        w_small.grad = q.clone()
        opt_small.step()
        rel_move = (w_small.detach() - q * scale_w).norm().item() / (q * scale_w).norm().item()
        assert rel_move < 1e-4

    # Sub-eps Hyperball retraction at tiny LR (all_hyperball and mixed bucket) preserves exact radius.
    for mixed in (False, True):
        w_tiny = nn.Parameter(torch.randn(4, 4) * 2e-11)
        r0 = w_tiny.detach().norm().item()
        if mixed:
            w_free = nn.Parameter(torch.randn(4, 4))
            opt_tiny = NorMuonH(
                [
                    {"params": [w_tiny], "lr": 1e-11, "hyperball": True, "eps": 1e-8},
                    {"params": [w_free], "lr": 1e-11, "hyperball": False, "eps": 1e-8},
                ]
            )
            w_free.grad = torch.randn_like(w_free)
        else:
            opt_tiny = NorMuonH([w_tiny], lr=1e-11, hyperball=True, eps=1e-8)
        w_tiny.grad = torch.randn_like(w_tiny)
        opt_tiny.step()
        r1 = w_tiny.detach().norm().item()
        assert abs(r1 - r0) / r0 < 1e-5

    # 3. Popping or replacing any parameter state tensor invalidates bucket/fast-plan in NorMuonH & NAdam.
    for opt_cls in (NorMuonH, NAdam):
        p1, p2 = nn.Parameter(torch.randn(8, 8)), nn.Parameter(torch.randn(8, 8))
        opt = opt_cls([p1, p2], lr=0.05)
        p1.grad, p2.grad = torch.randn_like(p1), torch.randn_like(p2)
        opt.step()
        opt.state.pop(p2)
        p1.grad, p2.grad = torch.randn_like(p1), torch.randn_like(p2)
        opt.step()
        assert p2 in opt.state

    p_rep = nn.Parameter(torch.randn(4, 4))
    o_rep = NorMuonH([p_rep], lr=0.05)
    p_rep.grad = torch.randn_like(p_rep)
    o_rep.step()
    o_rep.state[p_rep]["radius"] = torch.tensor(2.0)
    p_rep.grad = torch.randn_like(p_rep)
    o_rep.step()
    assert abs(p_rep.detach().norm().item() - 2.0) < 1e-4

    p_rep2 = nn.Parameter(torch.randn(4, 4))
    n_rep2 = NAdam([p_rep2], lr=0.05)
    p_rep2.grad = torch.randn_like(p_rep2)
    n_rep2.step()
    n_rep2.state[p_rep2]["master"] = torch.zeros_like(p_rep2)
    p_rep2.grad = torch.zeros_like(p_rep2)
    n_rep2.step()
    assert p_rep2.detach().abs().max().item() < 0.2

    # 4. Zero-row and zero-column 2D/3D params in NorMuonH do not crash.
    for zshape in ((0, 8), (8, 0), (2, 4, 0)):
        p_empty = nn.Parameter(torch.empty(zshape))
        opt_empty = NorMuonH([p_empty], lr=0.05)
        p_empty.grad = torch.empty(zshape)
        opt_empty.step()

    # 5. WSDSchedule multiplier agrees with phase() during warmup when rsqrt_flat_frac * ref_steps < warmup_steps.
    sched = WSDSchedule(
        total_steps=100, warmup_frac=0.5, cooldown_frac=0.2, ref_steps=100, rsqrt_flat_frac=0.1
    )
    assert sched.phase(25) == "warmup"
    assert abs(sched.multiplier(25) - 0.5) < 1e-12
    assert abs(sched.multiplier(50) - 1.0) < 1e-12

    # 6. MPS multi-bucket fused padded Newton-Schulz matches CPU step and stays exact under FP16 autocast.
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        p_cpu = [nn.Parameter(torch.randn(16, 8)), nn.Parameter(torch.randn(12, 12)), nn.Parameter(torch.randn(4, 8, 8))]
        p_mps = [nn.Parameter(p.detach().to(dev)) for p in p_cpu]
        o_cpu = NorMuonH(p_cpu, lr=0.05, hyperball=True)
        o_mps = NorMuonH(p_mps, lr=0.05, hyperball=True)
        for _ in range(2):
            for pc, pm in zip(p_cpu, p_mps):
                g = torch.randn_like(pc)
                pc.grad = g
                pm.grad = g.to(dev)
            o_cpu.step()
            with torch.amp.autocast("mps", dtype=torch.float16):
                o_mps.step()
        for pc, pm in zip(p_cpu, p_mps):
            assert torch.allclose(pm.detach().cpu(), pc.detach(), atol=5e-5, rtol=5e-5)

        # 7. MPS 2D mm/addmm small-bucket NS + 2D mv spectral-norm path matches CPU step.
        import sprout.optim as optim_mod

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(optim_mod, "_NORMUONH_MPS_FUSED_NS_MAX_ELEMENTS", 1)
            mp.setattr(optim_mod, "_NORMUONH_MPS_MATVEC_MAX_ELEMENTS", 1)
            p_c2 = [nn.Parameter(torch.randn(16, 8)), nn.Parameter(torch.randn(12, 12))]
            p_m2 = [nn.Parameter(p.detach().to(dev)) for p in p_c2]
            o_c2 = NorMuonH(p_c2, lr=0.05, hyperball=True)
            o_m2 = NorMuonH(p_m2, lr=0.05, hyperball=True)
            for _ in range(2):
                for pc, pm in zip(p_c2, p_m2):
                    g = torch.randn_like(pc)
                    pc.grad = g
                    pm.grad = g.to(dev)
                o_c2.step()
                o_m2.step()
            for pc, pm in zip(p_c2, p_m2):
                assert torch.allclose(pm.detach().cpu(), pc.detach(), atol=5e-5, rtol=5e-5)
