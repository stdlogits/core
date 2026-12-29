"""Tests for Bilinear Kimi Delta Attention (bKDA): kda_ops, BKDAMixer, organisms, optim, HF, and diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

import pytest
import torch

import sprout
from sprout.blocks import BGDNMixer, BKDAMixer
from sprout.diagnostics import (
    bgdn_slot_to_ov_energy,
    bkda_slot_to_ov_energy,
    unroll_bgdn,
    unroll_bkda,
)
from sprout.kda_ops import (
    _kda_chunk_gram,
    _kda_gram_hier,
    _kda_gram_midpoint,
    kda_decay,
    kda_recurrence,
    kda_recurrence_sequential,
    kda_recurrence_wy,
    kda_wy_precompute,
    kda_wy_query,
    should_use_fla_kda,
)
from sprout.models import (
    BKDATransformer,
    HybridTransformer,
    OrganismConfig,
    build_organism,
    count_parameters,
)
from sprout.optim import FREE_CONTROL_GROUP, build_optimizers, group_parameters


def _sample_kda_inputs(
    *,
    B: int = 2,
    H_k: int = 2,
    H_v: int | None = None,
    T: int = 16,
    D_k: int = 8,
    D_v: int | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hv = H_k if H_v is None else H_v
    dv = D_k if D_v is None else D_v
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((B, H_k, T, D_k), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H_k, T, D_k), generator=gen, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    q = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * (D_k**-0.5)
    v = torch.randn((B, hv, T, dv), generator=gen, dtype=torch.float64)
    decay = -torch.rand((B, hv, T, D_k), generator=gen, dtype=torch.float64) * 0.5
    beta = 2.0 * torch.sigmoid(torch.randn((B, hv, T), generator=gen, dtype=torch.float64))
    dev = torch.device(device)
    return (
        q.to(device=dev, dtype=dtype),
        k.to(device=dev, dtype=dtype),
        v.to(device=dev, dtype=dtype),
        decay.to(device=dev, dtype=dtype),
        beta.to(device=dev, dtype=dtype),
    )


@pytest.mark.parametrize(
    "dtype,atol", [(torch.float64, 1e-11), (torch.float32, 1e-5), (torch.bfloat16, 2e-2)]
)
@pytest.mark.parametrize("T", [12, 70])
@pytest.mark.parametrize("H_k,H_v", [(2, 2), (2, 4)])
def test_kda_wy_matches_sequential_across_dtypes_chunks_and_gva(
    dtype: torch.dtype, atol: float, T: int, H_k: int, H_v: int
) -> None:
    q, k, v, decay, beta = _sample_kda_inputs(
        B=2, H_k=H_k, H_v=H_v, T=T, D_k=8, D_v=6, dtype=dtype, seed=42 + H_v
    )
    out_wy, st_wy = kda_recurrence_wy(q, k, v, decay, beta, output_final_state=True)
    out_seq, st_seq = kda_recurrence_sequential(
        q, k, v, decay.exp(), beta, output_final_state=True
    )

    assert out_wy.shape == (2, T, H_v, 6)
    assert out_wy.dtype == dtype
    assert st_wy is not None and st_seq is not None
    assert st_wy.shape == (2, H_v, 8, 6)
    assert torch.allclose(out_wy.float(), out_seq.float(), atol=atol, rtol=atol)
    assert torch.allclose(st_wy.float(), st_seq.float(), atol=atol, rtol=atol)


def test_kda_wy_last_only_and_hier_vs_midpoint_gram_parity() -> None:
    q, k, v, decay, beta = _sample_kda_inputs(
        B=2, H_k=2, H_v=4, T=72, D_k=6, D_v=10, dtype=torch.float64, seed=7
    )
    out_full, st_full = kda_recurrence_wy(q, k, v, decay, beta, output_final_state=True)
    out_last, st_last = kda_recurrence_wy(
        q, k, v, decay, beta, last_only=True, output_final_state=True
    )
    out_seq, st_seq = kda_recurrence_sequential(
        q, k, v, decay.exp(), beta, last_only=True, output_final_state=True
    )

    assert out_last.shape == (2, 1, 4, 10)
    assert st_full is not None and st_last is not None and st_seq is not None
    assert torch.allclose(out_last, out_full[:, -1:], atol=1e-11)
    assert torch.allclose(out_last, out_seq, atol=1e-11)
    assert torch.allclose(st_full, st_last, atol=1e-11)
    assert torch.allclose(st_last, st_seq, atol=1e-11)

    # Hierarchical bmm matches midpoint bmm across power-of-2 and non-power-of-2 lengths,
    # and stays exact/finite under extreme decay spikes (g = -200) where midpoint would overflow.
    for C in (5, 16, 29, 64):
        N, D = 3, 8
        a = torch.randn((N, C, D), dtype=torch.float64)
        b = torch.randn((N, C, D), dtype=torch.float64)
        q_t = torch.randn((N, C, D), dtype=torch.float64)
        G = (-torch.rand((N, C, D), dtype=torch.float64) * 0.2).cumsum(dim=1)
        ab_m, qb_m = _kda_gram_midpoint(a, b, G, q_t)
        ab_h, qb_h = _kda_gram_hier(a, b, G, q_t)
        assert qb_m is not None and qb_h is not None
        assert torch.allclose(ab_h, ab_m, atol=1e-11)
        assert torch.allclose(qb_h, qb_m, atol=1e-11)
        assert torch.allclose(_kda_chunk_gram(a, b, G), ab_h, atol=1e-11)

    # Extreme decay spike (g = -200): hierarchical path triggers automatically and matches sequential fwd+bwd.
    q_e, k_e, v_e, d_e, b_e = _sample_kda_inputs(
        B=1, H_k=2, H_v=2, T=70, D_k=6, D_v=5, dtype=torch.float64, seed=13
    )
    d_e = d_e.clone()
    d_e[:, :, 10, 0] = -200.0
    d_e[:, :, 40, 3] = -200.0
    d_e_w = d_e.clone().requires_grad_(True)
    d_e_s = d_e.clone().requires_grad_(True)
    ow, _ = kda_recurrence_wy(q_e, k_e, v_e, d_e_w, b_e)
    os_, _ = kda_recurrence_sequential(q_e, k_e, v_e, d_e_s.exp(), b_e)
    assert torch.allclose(ow, os_, atol=1e-11, rtol=1e-11)
    ow.square().sum().backward()
    os_.square().sum().backward()
    assert d_e_w.grad is not None and d_e_s.grad is not None
    assert torch.isfinite(d_e_w.grad).all()
    assert torch.allclose(d_e_w.grad, d_e_s.grad, atol=1e-10, rtol=1e-10)


def test_kda_initial_state_chunked_decode_and_inplace_state() -> None:
    T1, T2 = 17, 19
    q, k, v, decay, beta = _sample_kda_inputs(
        B=2, H_k=2, H_v=4, T=T1 + T2, D_k=8, D_v=6, dtype=torch.float64, seed=11
    )

    full_out, full_st = kda_recurrence(
        q, k, v, None, beta, decay_h=decay, output_final_state=True, allow_fla=False
    )
    assert full_st is not None

    # Split into two chunks via WY recurrence.
    o1, st1 = kda_recurrence_wy(
        q[:, :, :T1],
        k[:, :, :T1],
        v[:, :, :T1],
        decay[:, :, :T1],
        beta[:, :, :T1],
        output_final_state=True,
    )
    assert st1 is not None
    o2, st2 = kda_recurrence_wy(
        q[:, :, T1:],
        k[:, :, T1:],
        v[:, :, T1:],
        decay[:, :, T1:],
        beta[:, :, T1:],
        initial_state=st1,
        output_final_state=True,
    )
    assert st2 is not None
    assert torch.allclose(torch.cat([o1, o2], dim=1), full_out, atol=1e-11)
    assert torch.allclose(st2, full_st, atol=1e-11)

    # Token-by-token decode with inplace_state=True under no_grad.
    state: torch.Tensor | None = None
    step_outs: list[torch.Tensor] = []
    with torch.no_grad():
        for t in range(T1 + T2):
            prev_ptr = None if state is None else state.data_ptr()
            ot, state = kda_recurrence(
                q[:, :, t : t + 1],
                k[:, :, t : t + 1],
                v[:, :, t : t + 1],
                None,
                beta[:, :, t : t + 1],
                decay_h=decay[:, :, t : t + 1],
                initial_state=state,
                output_final_state=True,
                allow_fla=False,
                inplace_state=True,
            )
            assert state is not None
            if prev_ptr is not None:
                assert state.data_ptr() == prev_ptr
            step_outs.append(ot)
    assert state is not None
    assert torch.allclose(torch.cat(step_outs, dim=1), full_out, atol=1e-11)
    assert torch.allclose(state, full_st, atol=1e-11)


def test_kda_wy_precompute_and_query_equivalence() -> None:
    q, k, v, decay, beta = _sample_kda_inputs(
        B=2, H_k=2, H_v=4, T=72, D_k=8, D_v=6, dtype=torch.float64, seed=19
    )
    init = torch.randn((2, 4, 8, 6), dtype=torch.float64) * 0.2
    out_ref, _ = kda_recurrence_wy(q, k, v, decay, beta, initial_state=init)
    cache = kda_wy_precompute(k, v, decay, beta, initial_state=init)
    out_cached = kda_wy_query(q, cache)
    out_last = kda_wy_query(q, cache, last_only=True)

    assert torch.allclose(out_cached, out_ref, atol=1e-11)
    assert torch.allclose(out_last, out_ref[:, -1:], atol=1e-11)

    cache_last = kda_wy_precompute(k, v, decay, beta, initial_state=init, last_only=True)
    out_last_direct = kda_wy_query(q, cache_last, last_only=True)
    assert torch.allclose(out_last_direct, out_ref[:, -1:], atol=1e-11)
    with pytest.raises(ValueError, match="last_only=True"):
        kda_wy_query(q, cache_last, last_only=False)
    with pytest.raises(ValueError, match="length"):
        kda_wy_query(q[:, :, :10], cache, last_only=False)


@pytest.mark.parametrize("H_k,H_v", [(2, 2), (2, 4)])
def test_kda_wy_autograd_matches_sequential_fp64(H_k: int, H_v: int) -> None:
    q0, k0, v0, d0, b0 = _sample_kda_inputs(
        B=2, H_k=H_k, H_v=H_v, T=38, D_k=6, D_v=5, dtype=torch.float64, seed=51 + H_v
    )
    s0 = torch.randn((2, H_v, 6, 5), dtype=torch.float64) * 0.1
    go = torch.randn((2, 38, H_v, 5), dtype=torch.float64)
    gs = torch.randn((2, H_v, 6, 5), dtype=torch.float64)

    q_w, k_w, v_w, d_w, b_w, s_w = (t.clone().requires_grad_(True) for t in (q0, k0, v0, d0, b0, s0))
    q_s, k_s, v_s, d_s, b_s, s_s = (t.clone().requires_grad_(True) for t in (q0, k0, v0, d0, b0, s0))

    ow, stw = kda_recurrence_wy(q_w, k_w, v_w, d_w, b_w, initial_state=s_w, output_final_state=True)
    os_, sts = kda_recurrence_sequential(
        q_s, k_s, v_s, d_s.exp(), b_s, initial_state=s_s, output_final_state=True
    )
    assert stw is not None and sts is not None
    ((ow * go).sum() + (stw * gs).sum()).backward()
    ((os_ * go).sum() + (sts * gs).sum()).backward()

    for tw, ts in zip((q_w, k_w, v_w, d_w, b_w, s_w), (q_s, k_s, v_s, d_s, b_s, s_s)):
        assert tw.grad is not None and ts.grad is not None
        assert torch.allclose(tw.grad, ts.grad, atol=1e-10, rtol=1e-10)


def test_kda_decay_softplus_and_lower_bound() -> None:
    B, T, H, D = 2, 7, 3, 6
    raw_f = torch.randn((B, T, H, D), dtype=torch.float64)
    A_log = torch.randn(H, dtype=torch.float64) * 0.5
    dt_bias_1d = torch.randn(H * D, dtype=torch.float64) * 0.3
    dt_bias_2d = dt_bias_1d.view(H, D)

    g1 = kda_decay(raw_f, A_log, dt_bias_1d)
    g2 = kda_decay(raw_f, A_log, dt_bias_2d)
    assert g1.shape == (B, T, H, D)
    assert (g1 <= 0).all()
    assert torch.allclose(g1, g2, atol=1e-12)

    g_lb = kda_decay(raw_f, A_log, dt_bias_1d, lower_bound=-5.0)
    assert g_lb.shape == (B, T, H, D)
    assert (g_lb < 0).all() and (g_lb > -5.0).all()
    expected = -5.0 * torch.sigmoid(A_log.exp()[None, None, :, None] * (raw_f + dt_bias_2d))
    assert torch.allclose(g_lb, expected, atol=1e-12)


def test_fla_kda_recurrence_kwarg_probing_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sprout.kda_ops as kda_mod

    B, H, D = 2, 3, 8
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_chunk_full(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        state_v_first: bool = False,
        disable_recompute: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        calls.append(
            (
                "chunk_full",
                {
                    "A_log_dtype": None if A_log is None else A_log.dtype,
                    "dt_bias_shape": None if dt_bias is None else tuple(dt_bias.shape),
                    "use_gate_in_kernel": use_gate_in_kernel,
                    "allow_neg_eigval": allow_neg_eigval,
                    "safe_gate": safe_gate,
                    "lower_bound": lower_bound,
                    "state_v_first": state_v_first,
                },
            )
        )
        return v, initial_state

    def fake_rec(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        lower_bound: float | None = None,
        state_v_first: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        calls.append(("rec", {"use_gate_in_kernel": use_gate_in_kernel}))
        return v, initial_state

    monkeypatch.setattr(kda_mod, "_fla_chunk_kda", fake_chunk_full)
    monkeypatch.setattr(kda_mod, "_fla_rec_kda", fake_rec)

    def _call(T: int, *, lower_bound: float | None = None, safe_gate: bool = False) -> None:
        kda_mod.fla_kda_recurrence(
            q=torch.randn((B, T, H, D), dtype=torch.bfloat16),
            k=torch.randn((B, T, H, D), dtype=torch.bfloat16),
            v=torch.randn((B, T, H, D), dtype=torch.bfloat16),
            scale=D**-0.5,
            b_logits=torch.randn((B, T, H), dtype=torch.bfloat16),
            raw_decay=torch.randn((B, T, H, D), dtype=torch.bfloat16),
            A_log=torch.zeros(H, dtype=torch.bfloat16),
            dt_bias=torch.zeros((H, D), dtype=torch.bfloat16),
            lower_bound=lower_bound,
            safe_gate=safe_gate,
        )

    _call(64, lower_bound=-5.0, safe_gate=True)
    assert calls[-1][0] == "chunk_full"
    assert calls[-1][1]["A_log_dtype"] == torch.float32
    assert calls[-1][1]["dt_bias_shape"] == (H * D,)
    assert calls[-1][1]["use_gate_in_kernel"] is True
    assert calls[-1][1]["allow_neg_eigval"] is True
    assert calls[-1][1]["safe_gate"] is True
    assert calls[-1][1]["lower_bound"] == -5.0
    assert calls[-1][1]["state_v_first"] is False

    # Short sequence under no_grad uses fused_recurrent; under grad MUST use chunk.
    with torch.no_grad():
        _call(8)
    assert calls[-1][0] == "rec"
    with torch.enable_grad():
        _call(8)
    assert calls[-1][0] == "chunk_full"


def test_bkda_mixer_reduces_to_bgdn_when_decay_is_constant_across_channels() -> None:
    """When f_proj and dt_bias are constant across D_k, BKDAMixer must equal BGDNMixer exactly."""
    torch.manual_seed(77)
    B, T, d_model, H_k, H_v, D_k, D_v = 2, 18, 24, 2, 4, 6, 8
    gdn = BGDNMixer(
        d_model, H_k, head_dim=D_k, n_v_heads=H_v, v_head_dim=D_v, use_bilinear=True
    ).double()
    kda = BKDAMixer(
        d_model, H_k, head_dim=D_k, n_v_heads=H_v, v_head_dim=D_v, use_bilinear=True
    ).double()

    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "b_proj", "g_proj", "o_proj"):
            getattr(kda, name).weight.copy_(getattr(gdn, name).weight)
        for name in ("q_conv", "k_conv", "v_conv"):
            getattr(kda, name).weight.copy_(getattr(gdn, name).weight)
        assert gdn.output_norm.weight is not None and kda.output_norm.weight is not None
        kda.output_norm.weight.copy_(gdn.output_norm.weight)
        assert gdn.qk_bilinear is not None and kda.qk_bilinear is not None
        kda.qk_bilinear.copy_(gdn.qk_bilinear)
        kda.A_log.copy_(gdn.A_log)
        # Repeat scalar a_proj rows and dt_bias across D_k channels.
        kda.f_proj.weight.copy_(gdn.a_proj.weight.repeat_interleave(D_k, dim=0))
        kda.dt_bias.copy_(gdn.dt_bias.repeat_interleave(D_k, dim=0))

    x = torch.randn((B, T, d_model), dtype=torch.float64)
    y_gdn, c_gdn = gdn(x, return_cache=True)
    y_kda, c_kda = kda(x, return_cache=True)
    assert torch.allclose(y_kda, y_gdn, atol=1e-11, rtol=1e-11)
    assert c_gdn["gdn_final_state"] is not None and c_kda["kda_final_state"] is not None
    assert torch.allclose(c_kda["kda_final_state"], c_gdn["gdn_final_state"], atol=1e-11)

    # Also check wide unfused path, last_only, lower-bound gate, and hook safety.
    for d_w in (24, 160):
        m = BKDAMixer(d_w, n_heads=4, decay_lower_bound=-5.0, safe_gate=True)
        xw = torch.randn((2, 9, d_w))
        y = m(xw)
        yc, _ = m(xw, return_cache=True)
        yl = m(xw, last_only=True)
        assert torch.allclose(y, yc, atol=1e-5)
        assert torch.allclose(yl, y[:, -1:], atol=1e-5)


@pytest.mark.parametrize("arch,linear_mixer", [("bkda", "bkda"), ("hybrid", "bkda")])
@pytest.mark.parametrize("use_bar", [True, False])
@pytest.mark.parametrize("mlp_dim", [0, 12])
@pytest.mark.parametrize("readout", ["last", "all"])
def test_bkda_organisms_forward_cache_and_optim(
    arch: Literal["hybrid", "bkda"],
    linear_mixer: Literal["bgdn", "bkda"],
    use_bar: bool,
    mlp_dim: int,
    readout: Literal["last", "all"],
) -> None:
    cfg = OrganismConfig(
        arch=arch,
        linear_mixer=linear_mixer,
        d_model=16,
        n_layers=4 if arch == "hybrid" else 2,
        n_heads=2,
        mlp_dim=mlp_dim,
        n_blocks=2 if arch == "hybrid" else 1,
        use_bar=use_bar,
        input_type="discrete",
        vocab_size=9,
        output_size=5,
        seq_len=10,
        readout=readout,
    )
    model = build_organism(cfg, seed=123)
    model.eval()
    assert count_parameters(model) > 0
    if arch == "bkda":
        assert isinstance(model, BKDATransformer)
        assert cfg.layer_mixers() == ["bkda", "bkda"]
    else:
        assert isinstance(model, HybridTransformer)
        assert cfg.layer_mixers() == ["bkda", "btga", "bkda", "btga"]

    x = torch.randint(0, 9, (3, 10))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)
    expected_shape = (3, 10, 5) if readout == "all" else (3, 5)
    assert out.shape == expected_shape
    assert torch.allclose(out, out_c, atol=1e-5, rtol=1e-5)
    assert cache.layers[0].mixer == "bkda"
    assert cache.layers[0].kda_alpha is not None
    assert cache.layers[0].kda_beta is not None
    assert cache.layers[0].kda_final_state is not None

    # Config round-trip.
    assert OrganismConfig.from_dict(cfg.to_dict()) == cfg

    # Verify NorMuonH/NAdam grouping puts f_proj in FREE_CONTROL_GROUP and dt_bias in nadam_gain.
    groups = group_parameters(model)
    ctrl_ids = {id(p) for p in groups[FREE_CONTROL_GROUP]}
    gain_ids = {id(p) for p in groups["nadam_gain"]}
    hb_ids = {id(p) for p in groups["normuonh"]}
    for name, p in model.named_parameters():
        if name.endswith(".f_proj.weight"):
            assert id(p) in ctrl_ids
        elif name.endswith((".A_log", ".dt_bias")):
            assert id(p) in gain_ids
        elif name.endswith(".qk_bilinear"):
            assert id(p) in hb_ids

    # Full training step via build_optimizers.
    model.train()
    opts = build_optimizers(model, lr=1e-3)
    loss = model(x).square().mean()
    loss.backward()
    for opt in opts:
        opt.step()
        opt.zero_grad()


def test_hf_sprout_kda_cache_padding_generate_checkpoint_and_optim(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from sprout.hf import (
        SproutConfig,
        SproutForCausalLM,
        SproutKimiDeltaAttention,
        convert_state_dict,
        load_sprout_checkpoint,
    )

    torch.manual_seed(17)
    cfg = SproutConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_mixer="kda",
        routing_block_size=2,
        qk_silu=True,
        qk_bilinear=True,
        gdn_qk_bilinear=True,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    kda_layers = [m for m in lm.modules() if isinstance(m, SproutKimiDeltaAttention)]
    assert len(kda_layers) == 2
    for kda in kda_layers:
        assert kda.f_proj.weight.shape == (4 * 8, 32)
        assert kda.A_log.shape == (4,)
        assert kda.dt_bias.shape == (4 * 8,)
        assert not torch.allclose(kda.A_log, torch.zeros_like(kda.A_log))
        assert not torch.allclose(kda.dt_bias, torch.zeros_like(kda.dt_bias))
        assert kda.qk_bilinear is not None
        eye = torch.eye(8).unsqueeze(0).expand_as(kda.qk_bilinear)
        assert torch.allclose(kda.qk_bilinear, eye)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        full_out = lm(input_ids=input_ids, use_cache=False)
        assert full_out.logits is not None

        # Prefill 6 tokens + 1-token incremental decode.
        prefill = lm(input_ids=input_ids[:, :6], use_cache=True)
        cache = prefill.cache
        step_logits = [prefill.logits]
        for t in range(6, 10):
            step = lm(input_ids=input_ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = step.cache
            step_logits.append(step.logits)
        cat_logits = torch.cat([cast(torch.Tensor, s) for s in step_logits], dim=1)
        assert torch.allclose(cat_logits, full_out.logits, atol=1e-5, rtol=1e-5)

        # Prefill 4 tokens + chunked decode of 6 tokens.
        p1 = lm(input_ids=input_ids[:, :4], use_cache=True)
        p2 = lm(input_ids=input_ids[:, 4:], cache=p1.cache, use_cache=True)
        assert p1.logits is not None and p2.logits is not None
        assert torch.allclose(
            torch.cat([p1.logits, p2.logits], dim=1), full_out.logits, atol=1e-5, rtol=1e-5
        )

        # Left-padding 2D attention_mask parity against unpadded single sequence.
        unpadded = lm(input_ids=input_ids[:1, 3:], use_cache=False).logits
        padded_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        padded_out = lm(input_ids=input_ids[:1], attention_mask=padded_mask, use_cache=False).logits
        assert unpadded is not None and padded_out is not None
        assert torch.allclose(padded_out[:, 3:], unpadded, atol=1e-5, rtol=1e-5)

        # generate() cached vs uncached parity.
        lm_gen: Any = lm
        gen_cached = cast(torch.Tensor, lm_gen.generate(input_ids[:1, :4], max_new_tokens=3, do_sample=False))
        gen_uncached = cast(
            torch.Tensor,
            lm_gen.generate(input_ids[:1, :4], max_new_tokens=3, do_sample=False, use_cache=False),
        )
        assert torch.equal(gen_cached, gen_uncached)

    # Optimizer grouping & step on HF KDA model.
    groups = group_parameters(lm)
    ctrl_ids = {id(p) for p in groups[FREE_CONTROL_GROUP]}
    gain_ids = {id(p) for p in groups["nadam_gain"]}
    for kda in kda_layers:
        assert id(kda.f_proj.weight) in ctrl_ids
        assert id(kda.A_log) in gain_ids and id(kda.dt_bias) in gain_ids

    lm.train()
    opts = build_optimizers(lm, lr=1e-4)
    loss = lm(input_ids=input_ids, labels=input_ids).loss
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for opt in opts:
        opt.step()
        opt.zero_grad()

    # Checkpoint save/load round-trip (keeping A_log / dt_bias FP32 when loading in BF16).
    lm.eval()
    sf_path = tmp_path / "sprout_kda.safetensors"
    save_file({k: v.detach().cpu() for k, v in lm.state_dict().items()}, str(sf_path))
    reloaded = load_sprout_checkpoint(sf_path, config=cfg, dtype=torch.bfloat16).eval()
    for m in reloaded.modules():
        if isinstance(m, SproutKimiDeltaAttention):
            assert m.A_log.dtype == torch.float32
            assert m.dt_bias.dtype == torch.float32
            assert m.f_proj.weight.dtype == torch.bfloat16

    # Native pretrain-format convert_state_dict round-trip for KDA.
    sd = lm.state_dict()
    raw: dict[str, torch.Tensor] = {
        "embed_tokens.weight": sd["model.embed_tokens.weight"],
        "lm_head.weight": sd["lm_head.weight"],
        "final_norm.weight": sd["model.norm.weight"],
        "readout_router.query": sd["model.readout_router.query"],
        "readout_router.bias": sd["model.readout_router.bias"],
    }
    ag_idx = 0
    for l in range(cfg.num_hidden_layers):
        src = f"blocks.{l}."
        dst = f"model.layers.{l}."
        raw[src + "attn_norm.weight"] = sd[dst + "input_layernorm.weight"]
        raw[src + "mlp_norm.weight"] = sd[dst + "post_attention_layernorm.weight"]
        raw[src + "attn_scale"] = sd[dst + "attn_scale"]
        raw[src + "mlp_scale"] = sd[dst + "mlp_scale"]
        if l > 0:
            raw[src + "attn_router.query"] = sd[dst + "attn_router.query"]
            raw[src + "attn_router.bias"] = sd[dst + "attn_router.bias"]
        raw[src + "mlp_router.query"] = sd[dst + "mlp_router.query"]
        raw[src + "mlp_router.bias"] = sd[dst + "mlp_router.bias"]
        for p in ("gate_proj", "up_proj", "down_proj"):
            raw[src + f"mlp.{p}.weight"] = sd[dst + f"mlp.{p}.weight"]
        if cfg.layer_types[l] == "linear_attention":
            for p in ("q_proj", "k_proj", "v_proj", "f_proj", "b_proj", "g_proj", "o_proj"):
                raw[src + f"attn.{p}.weight"] = sd[dst + f"linear_attn.{p}.weight"]
            raw[src + "attn.A_log"] = sd[dst + "linear_attn.A_log"]
            raw[src + "attn.dt_bias"] = sd[dst + "linear_attn.dt_bias"]
            raw[src + "attn.output_norm"] = sd[dst + "linear_attn.o_norm.weight"]
            kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            qc, kc, vc = sd[dst + "linear_attn.conv1d.weight"].split((kd, kd, vd), dim=0)
            raw[src + "attn.q_conv.weight"] = qc
            raw[src + "attn.k_conv.weight"] = kc
            raw[src + "attn.v_conv.weight"] = vc
            raw[src + "attn.qk_bilinear"] = sd[dst + "linear_attn.qk_bilinear"]
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                raw[src + f"attn.{p}.weight"] = sd[dst + f"self_attn.{p}.weight"]
            raw[f"attention_gates.{ag_idx}.weight"] = sd[dst + "self_attn.attn_gate.weight"]
            ag_idx += 1
            raw[src + "attn.q_norm.weight"] = sd[dst + "self_attn.q_norm.weight"]
            raw[src + "attn.qk_bilinear"] = sd[dst + "self_attn.qk_bilinear"]
    converted = convert_state_dict(raw, cfg)
    assert set(converted.keys()) == set(sd.keys())


@pytest.mark.parametrize("H_k,H_v", [(2, 2), (2, 4)])
def test_unroll_bkda_and_slot_to_ov_energy_exactness(H_k: int, H_v: int) -> None:
    torch.manual_seed(99 + H_v)
    B, T, D_k, D_v = 2, 72, 8, 6
    q_r, k, v, decay, beta = _sample_kda_inputs(
        B=B, H_k=H_k, H_v=H_v, T=T, D_k=D_k, D_v=D_v, dtype=torch.float64, seed=61 + H_v
    )
    # unroll_bkda applies scale=D_k**-0.5 internally; undo the pre-scale from _sample_kda_inputs.
    q_unscaled = q_r * (D_k**0.5)
    g_pre = torch.randn((B, T, H_v, D_v), dtype=torch.float64)
    out_norm = torch.ones(D_v, dtype=torch.float64) + 0.1 * torch.randn(D_v, dtype=torch.float64)

    out_ref, _ = kda_recurrence_sequential(
        q_unscaled, k, v, decay.exp(), beta, scale=D_k**-0.5
    )
    un = unroll_bkda(q_unscaled, k, v, decay, beta, g_pre=g_pre, output_norm=out_norm)
    assert torch.allclose(un.o_raw, out_ref, atol=1e-11, rtol=1e-11)

    # Verify slot-to-OV energy matches explicit per-slot sum reconstruction & scalar-decay limit matches bGDN.
    energy = bkda_slot_to_ov_energy(un, include_gate_and_norm=True, chunk_size=3)
    assert energy.shape == (H_v, D_k, D_v)
    assert torch.isfinite(energy).all() and (energy >= 0).all()

    # Exact slot-sum identity without gate/norm.
    rep = H_v // H_k
    qr_v = q_unscaled.repeat_interleave(rep, dim=1) * (D_k**-0.5)
    kh_v = k.repeat_interleave(rep, dim=1)
    idx = torch.arange(T)
    causal = idx[:, None] >= idx[None, :]
    slot_contribs = torch.zeros((B, H_v, T, D_k, D_v), dtype=torch.float64)
    for c in range(D_k):
        gc_c = un.gc[:, :, :, c]
        gam_c = (gc_c[..., :, None] - gc_c[..., None, :]).masked_fill(~causal, float("-inf")).exp()
        ku_c = kh_v[:, :, :, c : c + 1] * un.u
        slot_contribs[:, :, :, c, :] = qr_v[:, :, :, c : c + 1] * torch.matmul(gam_c, ku_c)
    assert torch.allclose(slot_contribs.sum(dim=3).transpose(1, 2), un.o_raw, atol=1e-11)
    energy_raw_ref = slot_contribs.square().mean(dim=(0, 2)).sqrt()
    energy_raw = bkda_slot_to_ov_energy(un, include_gate_and_norm=False, chunk_size=3)
    assert torch.allclose(energy_raw, energy_raw_ref, atol=1e-11)

    # Scalar-decay limit must match unroll_bgdn + bgdn_slot_to_ov_energy identically.
    decay_scalar = decay[:, :, :, 0]
    decay_const = decay_scalar.unsqueeze(-1).expand_as(decay)
    un_gdn = unroll_bgdn(q_unscaled, k, v, decay_scalar, beta, g_pre=g_pre, output_norm=out_norm)
    un_kda_const = unroll_bkda(q_unscaled, k, v, decay_const, beta, g_pre=g_pre, output_norm=out_norm)
    assert torch.allclose(un_kda_const.A, un_gdn.A, atol=1e-11)
    assert torch.allclose(un_kda_const.o_raw, un_gdn.o_raw, atol=1e-11)
    e_gdn = bgdn_slot_to_ov_energy(un_gdn, include_gate_and_norm=True, chunk_size=3)
    e_kda = bkda_slot_to_ov_energy(un_kda_const, include_gate_and_norm=True, chunk_size=3)
    assert torch.allclose(e_kda, e_gdn, atol=1e-11)


def test_top_level_exports_include_bkda() -> None:
    for sym in (
        "BKDAMixer",
        "BKDATransformer",
        "UnrolledBKDA",
        "unroll_bkda",
        "bkda_slot_to_ov_energy",
        "kda_decay",
        "kda_recurrence",
        "kda_recurrence_wy",
        "kda_recurrence_sequential",
        "init_kda_decay_parameters",
    ):
        assert hasattr(sprout, sym), f"Missing top-level export: {sym}"


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_bkda_mps_parity() -> None:
    dev = torch.device("mps")
    q, k, v, decay, beta = _sample_kda_inputs(
        B=2, H_k=2, H_v=4, T=20, D_k=8, D_v=6, dtype=torch.float32, device=dev, seed=5
    )
    out_wy, st_wy = kda_recurrence_wy(q, k, v, decay, beta, output_final_state=True)
    out_seq, st_seq = kda_recurrence_sequential(
        q, k, v, decay.exp(), beta, output_final_state=True
    )
    assert st_wy is not None and st_seq is not None
    assert torch.allclose(out_wy.cpu(), out_seq.cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(st_wy.cpu(), st_seq.cpu(), atol=1e-4, rtol=1e-4)

    mixer = BKDAMixer(d_model=16, n_heads=2, n_v_heads=4, head_dim=8).to(dev)
    x = torch.randn((2, 12, 16), device=dev)
    y = mixer(x)
    yc, _ = mixer(x, return_cache=True)
    assert torch.allclose(y.cpu(), yc.cpu(), atol=1e-4, rtol=1e-4)


def test_load_sprout_config_forwards_kda_fields_and_dynamo_functorch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.hf as hf_mod
    from sprout.hf import SproutConfig, SproutForCausalLM, load_sprout_config

    monkeypatch.setitem(
        hf_mod.SPROUT_VARIANTS,
        "stdlogits/sprout-test-bkda-pico",
        {
            "repo": "stdlogits/sprout-test",
            "filename": "dummy.pt",
            "scale": "pico",
            "qk_silu": True,
            "qk_bilinear": True,
            "gdn_qk_bilinear": True,
            "linear_mixer": "kda",
            "kda_decay_lower_bound": -5.0,
            "kda_safe_gate": True,
        },
    )
    cfg = load_sprout_config("stdlogits/sprout-test-bkda-pico")
    assert cfg.linear_mixer == "kda"
    assert cfg.kda_decay_lower_bound == -5.0
    assert cfg.kda_safe_gate is True
    # Explicit caller kwargs override variant defaults cleanly.
    cfg_override = load_sprout_config("stdlogits/sprout-test-bkda-pico", linear_mixer="gdn")
    assert cfg_override.linear_mixer == "gdn"

    # BF16 SproutForCausalLM(linear_mixer="kda") traces with 0 Dynamo graph breaks and supports torch.func.grad.
    torch.manual_seed(296)
    hf_cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_mixer="kda",
        routing_block_size=2,
        dtype="bfloat16",
    )
    lm = SproutForCausalLM(hf_cfg)
    torch.nn.Module.to(lm, dtype=torch.bfloat16)
    lm.eval()
    ids = torch.randint(0, hf_cfg.vocab_size, (2, 6))
    exp_lm = torch._dynamo.explain(lm)(input_ids=ids)
    assert exp_lm.graph_break_count == 0, f"BF16 KDA graph breaks: {exp_lm.break_reasons}"

    params: dict[str, torch.Tensor] = dict(lm.named_parameters())
    grads = torch.func.grad(
        lambda p: cast(torch.Tensor, torch.func.functional_call(lm, p, (ids,), {"labels": ids}).loss)
    )(params)
    assert all(torch.isfinite(g).all() for g in grads.values())


def test_bkda_audit_round1_edge_cases_and_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    import sprout.kda_ops as kda_mod
    from sprout.hf import SproutConfig, SproutForCausalLM

    # 1. should_use_fla_kda enforces seq_len >= 1 and head_dim <= 256.
    monkeypatch.setattr(kda_mod, "fla_kda_available", lambda: True)
    cuda_dev = torch.device("cuda")
    assert should_use_fla_kda(cuda_dev, 32, 128) is True
    assert should_use_fla_kda(cuda_dev, 0, 128) is False
    assert should_use_fla_kda(cuda_dev, 32, 512) is False

    # 2. fla_kda_recurrence casts BF16 initial_state to FP32, gates safe_gate to [-5, 0),
    # and respects explicit decay/beta precedence over raw logits.
    seen: list[dict[str, Any]] = []

    def fake_chunk(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        state_v_first: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        seen.append(
            {
                "init_dtype": None if initial_state is None else initial_state.dtype,
                "safe_gate": safe_gate,
                "use_gate_in_kernel": use_gate_in_kernel,
                "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
                "g_max": float(g.abs().max().item()),
                "beta_max": float(beta.abs().max().item()),
            }
        )
        return v, initial_state

    monkeypatch.setattr(kda_mod, "_fla_chunk_kda", fake_chunk)
    monkeypatch.setattr(kda_mod, "_fla_rec_kda", None)
    B, T, H, D = 1, 16, 2, 8
    q = torch.randn((B, T, H, D), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, D), dtype=torch.bfloat16)
    v = torch.randn((B, T, H, D), dtype=torch.bfloat16)
    kda_mod.fla_kda_recurrence(
        q=q,
        k=k,
        v=v,
        scale=D**-0.5,
        beta=torch.zeros((B, T, H), dtype=torch.float32),
        b_logits=torch.full((B, T, H), 5.0, dtype=torch.bfloat16),
        decay=torch.zeros((B, T, H, D), dtype=torch.float32),
        raw_decay=torch.full((B, T, H, D), 5.0, dtype=torch.bfloat16),
        A_log=torch.zeros(H),
        dt_bias=torch.zeros(H * D),
        lower_bound=-8.0,
        safe_gate=True,
        initial_state=torch.zeros((B, H, D, D), dtype=torch.bfloat16),
        output_final_state=True,
    )
    assert seen[-1]["init_dtype"] == torch.float32
    assert seen[-1]["safe_gate"] is False
    assert seen[-1]["use_gate_in_kernel"] is False
    assert seen[-1]["use_beta_sigmoid_in_kernel"] is False
    assert seen[-1]["g_max"] == 0.0 and seen[-1]["beta_max"] == 0.0

    # 3. NaN / -inf / out-of-range lower_bound and invalid OrganismConfig combinations raise ValueError.
    for bad in (float("nan"), float("-inf"), 0.0, 1.0):
        with pytest.raises(ValueError):
            kda_decay(torch.zeros((1, 2, 2, 4)), torch.zeros(2), torch.zeros(8), lower_bound=bad)
        with pytest.raises(ValueError):
            BKDAMixer(8, 2, decay_lower_bound=bad)
        with pytest.raises(ValueError):
            OrganismConfig(arch="bkda", d_model=8, n_heads=2, kda_decay_lower_bound=bad)
        with pytest.raises(ValueError):
            SproutConfig(linear_mixer="kda", kda_decay_lower_bound=bad)

    with pytest.raises(ValueError, match="safe_gate"):
        BKDAMixer(8, 2, decay_lower_bound=-6.0, safe_gate=True)
    with pytest.raises(ValueError, match="safe_gate"):
        SproutConfig(linear_mixer="kda", kda_decay_lower_bound=-6.0, kda_safe_gate=True)
    with pytest.raises(ValueError, match="incompatible"):
        OrganismConfig(arch="bgdn", linear_mixer="bkda", d_model=8, n_heads=2)
    cfg_norm = OrganismConfig(arch="bkda", d_model=8, n_heads=2, kda_safe_gate=True)
    assert cfg_norm.kda_safe_gate is False

    # 4. Empty sequence (T=0) and empty batch (B=0) return cleanly without crashing.
    q0 = torch.empty((2, 2, 0, 4))
    k0 = torch.empty((2, 2, 0, 4))
    v0 = torch.empty((2, 4, 0, 6))
    g0 = torch.empty((2, 4, 0, 4))
    b0 = torch.empty((2, 4, 0))
    init0 = torch.randn((2, 4, 4, 6))
    for fn in (
        lambda: kda_recurrence_sequential(q0, k0, v0, g0.exp(), b0, initial_state=init0, output_final_state=True),
        lambda: kda_recurrence_wy(q0, k0, v0, g0, b0, initial_state=init0, output_final_state=True),
        lambda: kda_recurrence(q0, k0, v0, None, b0, decay_h=g0, initial_state=init0, output_final_state=True, allow_fla=False),
    ):
        o_empty, st_empty = fn()
        assert o_empty.shape == (2, 0, 4, 6)
        assert st_empty is not None and torch.allclose(st_empty, init0)

    c0 = kda_wy_precompute(k0, v0, g0, b0)
    assert kda_wy_query(q0, c0).shape == (2, 0, 4, 6)

    mixer = BKDAMixer(16, 2)
    assert mixer(torch.empty((2, 0, 16))).shape == (2, 0, 16)
    assert mixer(torch.empty((2, 0, 16)), last_only=True).shape == (2, 0, 16)
    assert mixer(torch.empty((0, 4, 16))).shape == (0, 4, 16)

    hf_cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_mixer="kda",
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(hf_cfg).eval()
    assert cast(torch.Tensor, lm(torch.empty((0, 4), dtype=torch.long)).logits).shape == (0, 4, 32)
    assert cast(torch.Tensor, lm(torch.empty((2, 0), dtype=torch.long)).logits).shape == (2, 0, 32)

    # 5. UnrolledBKDA preserves custom scale into bkda_slot_to_ov_energy.
    qu, ku, vu, du, bu = _sample_kda_inputs(B=1, H_k=2, H_v=2, T=12, D_k=4, D_v=4, seed=3)
    un_custom = unroll_bkda(qu, ku, vu, du, bu, scale=1.0)
    e_default = bkda_slot_to_ov_energy(un_custom, include_gate_and_norm=False)
    e_explicit = bkda_slot_to_ov_energy(un_custom, include_gate_and_norm=False, scale=1.0)
    assert torch.allclose(e_default, e_explicit, atol=1e-12)


def test_bkda_audit_round2_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    import sprout.kda_ops as kda_mod
    from sprout.hf import SproutConfig, SproutKimiDeltaAttention

    # 1. B == 0 never dispatches into CUDA FLA kernels (kda_recurrence and kda_decay).
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("FLA kernel must not be called on empty tensors")

    monkeypatch.setattr(kda_mod, "should_use_fla_kda", lambda _dev, _t, _d: True)
    monkeypatch.setattr(kda_mod, "_fla_chunk_kda", _boom)
    monkeypatch.setattr(kda_mod, "_fla_rec_kda", _boom)
    monkeypatch.setattr(kda_mod, "_fla_fused_kda_gate", _boom)
    out_b0, st_b0 = kda_recurrence(
        torch.empty((0, 2, 32, 8)),
        torch.empty((0, 2, 32, 8)),
        torch.empty((0, 2, 32, 8)),
        None,
        torch.empty((0, 2, 32)),
        decay_h=torch.empty((0, 2, 32, 8)),
        output_final_state=True,
        allow_fla=True,
    )
    assert out_b0.shape == (0, 32, 2, 8)
    assert st_b0 is not None and st_b0.shape == (0, 2, 8, 8)

    # 2. T == 0 with non-empty 2D attention_mask on SproutKimiDeltaAttention (no -0 slice bug).
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_mixer="kda",
        routing_block_size=2,
        dtype="float32",
    )
    kda_layer = SproutKimiDeltaAttention(cfg, layer_idx=0).eval()
    out_t0 = kda_layer(torch.empty((2, 0, 16)), attention_mask=torch.ones((2, 5), dtype=torch.long))
    assert out_t0.shape == (2, 0, 16)

    # 3. BKDAMixer with conv hook attached handles T == 0 cleanly.
    mixer = BKDAMixer(16, n_heads=2, conv_size=4)
    handle = mixer.q_conv.register_forward_hook(lambda _m, _i, _o: None)
    try:
        assert mixer(torch.empty((2, 0, 16))).shape == (2, 0, 16)
    finally:
        handle.remove()

    # 4. Non-contiguous A_log / dt_bias work in kda_decay without view errors.
    raw_f = torch.randn((2, 5, 4, 6))
    a_nc = torch.randn((4, 2))[::2, :]
    dt_nc = torch.randn((4, 12))[:, ::2]
    assert not a_nc.is_contiguous() and not dt_nc.is_contiguous()
    g_nc = kda_decay(raw_f, a_nc, dt_nc)
    g_ref = kda_decay(raw_f, a_nc.contiguous(), dt_nc.contiguous())
    assert torch.allclose(g_nc, g_ref, atol=1e-6)

    # 5. Adaptive midpoint tree matches sequential across realistic high-span decays (~100).
    q, k, v, d, b = _sample_kda_inputs(B=1, H_k=2, H_v=2, T=130, D_k=8, D_v=6, seed=73)
    d = d * 4.0  # chunk span ~ 64..130 triggers adaptive s=32 midpoint leaf + 1 merge level
    d_w = d.clone().requires_grad_(True)
    d_s = d.clone().requires_grad_(True)
    ow, stw = kda_recurrence_wy(q, k, v, d_w, b, output_final_state=True)
    os_, sts = kda_recurrence_sequential(q, k, v, d_s.exp(), b, output_final_state=True)
    assert stw is not None and sts is not None
    assert torch.allclose(ow, os_, atol=1e-10, rtol=1e-10)
    assert torch.allclose(stw, sts, atol=1e-10, rtol=1e-10)
    (ow.square().sum() + stw.square().sum()).backward()
    (os_.square().sum() + sts.square().sum()).backward()
    assert d_w.grad is not None and d_s.grad is not None
    assert torch.allclose(d_w.grad, d_s.grad, atol=1e-9, rtol=1e-9)


def test_bkda_audit_round3_edge_cases() -> None:
    from sprout.gdn_ops import causal_depthwise_conv, causal_depthwise_conv_stateful

    # 1. T == 0 in causal_depthwise_conv and causal_depthwise_conv_stateful preserves conv_state.
    for K in (1, 4):
        w = torch.randn((8, K))
        prev = torch.randn((2, 8, K))
        x0 = torch.empty((2, 0, 8))
        assert causal_depthwise_conv(x0, w).shape == (2, 0, 8)
        y0, st0 = causal_depthwise_conv_stateful(x0, w, conv_state=prev, update_state=True)
        assert y0.shape == (2, 0, 8)
        assert st0 is not None and torch.equal(st0, prev)

        if torch.backends.mps.is_available():
            dev = torch.device("mps")
            with torch.no_grad():
                assert causal_depthwise_conv(x0.to(dev), w.to(dev)).shape == (2, 0, 8)
                ym, stm = causal_depthwise_conv_stateful(
                    x0.to(dev), w.to(dev), conv_state=prev.to(dev), update_state=True
                )
                assert ym.shape == (2, 0, 8)
                assert stm is not None and torch.equal(stm.cpu(), prev)

    # 2. torch.compile(fullgraph=True) with initial_state produces 0 graph breaks.
    q, k, v, d, b = _sample_kda_inputs(B=1, H_k=2, H_v=2, T=70, D_k=8, D_v=6, dtype=torch.float32, seed=81)
    s0 = torch.randn((1, 2, 8, 6), dtype=torch.float32)
    exp_wy = torch._dynamo.explain(kda_recurrence_wy)(q, k, v, d, b, initial_state=s0, output_final_state=True)
    assert exp_wy.graph_break_count == 0, f"kda_recurrence_wy graph breaks: {exp_wy.break_reasons}"
    exp_seq = torch._dynamo.explain(kda_recurrence_sequential)(
        q[:, :, :1], k[:, :, :1], v[:, :, :1], d[:, :, :1].exp(), b[:, :, :1], initial_state=s0
    )
    assert exp_seq.graph_break_count == 0, f"kda_recurrence_sequential graph breaks: {exp_seq.break_reasons}"

    # 3. kda_wy_precompute inside inference_mode -> kda_wy_query with requires_grad backward.
    with torch.inference_mode():
        cache_inf = kda_wy_precompute(k, v, d, b, initial_state=s0)
        cache_inf_last = kda_wy_precompute(k, v, d, b, initial_state=s0, last_only=True)
    q_req = q.clone().requires_grad_(True)
    kda_wy_query(q_req, cache_inf).sum().backward()
    assert q_req.grad is not None and torch.isfinite(q_req.grad).all()
    q_req2 = q.clone().requires_grad_(True)
    kda_wy_query(q_req2, cache_inf_last, last_only=True).sum().backward()
    assert q_req2.grad is not None and torch.isfinite(q_req2.grad).all()

    # 4. kda_wy_query validates cache.last_only and length even when B == 0.
    c_b0_last = kda_wy_precompute(
        torch.empty((0, 2, 10, 4)),
        torch.empty((0, 2, 10, 4)),
        torch.empty((0, 2, 10, 4)),
        torch.empty((0, 2, 10)),
        last_only=True,
    )
    with pytest.raises(ValueError, match="last_only=True"):
        kda_wy_query(torch.empty((0, 2, 5, 4)), c_b0_last, last_only=False)

    # 5. Recomputed Gram backward matches exact sequential FP64 gradients on large numel (>= 32768).
    ql, kl, vl, dl, bl = _sample_kda_inputs(B=1, H_k=4, H_v=4, T=130, D_k=64, D_v=8, dtype=torch.float32, seed=82)
    dl = dl * 2.0  # trigger fused hierarchical merge
    ql_w, kl_w, vl_w, dl_w = (t.clone().requires_grad_(True) for t in (ql, kl, vl, dl))
    ql_s, kl_s, vl_s, dl_s = (t.clone().requires_grad_(True) for t in (ql, kl, vl, dl))
    ow, _ = kda_recurrence_wy(ql_w, kl_w, vl_w, dl_w, bl)
    os_, _ = kda_recurrence_sequential(ql_s, kl_s, vl_s, dl_s.exp(), bl)
    assert torch.allclose(ow, os_, atol=1e-4, rtol=1e-4)
    ow.square().sum().backward()
    os_.square().sum().backward()
    for tw, ts in zip((ql_w, kl_w, vl_w, dl_w), (ql_s, kl_s, vl_s, dl_s)):
        assert tw.grad is not None and ts.grad is not None
        assert torch.allclose(tw.grad, ts.grad, atol=2e-3, rtol=2e-3)


def test_bkda_audit_round4_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    import sprout.kda_ops as kda_ops

    # 1. Non-monotonic G (dipping -45 then rebounding) must stay finite & exact in FP32 bwd.
    torch.manual_seed(91)
    B, H, T, D = 1, 1, 8, 4
    q = torch.randn(B, H, T, D)
    q = q / q.norm(dim=-1, keepdim=True) * 0.5
    k = torch.randn(B, H, T, D)
    k = k / k.norm(dim=-1, keepdim=True) * 0.1
    v = torch.randn(B, H, T, D)
    b = torch.full((B, H, T), 0.5)
    for rebound, use_sq in ((45.0, False), (20.0, True)):
        g = torch.zeros(B, H, T, D)
        g[0, 0, 2, 0] = -45.0
        g[0, 0, 5, 0] = rebound
        gw = g.clone().requires_grad_(True)
        gs = g.clone().requires_grad_(True)
        ow, _ = kda_recurrence_wy(q, k, v, gw, b)
        os_, _ = kda_recurrence_sequential(q, k, v, gs.exp(), b)
        assert torch.allclose(ow, os_, atol=1e-5, rtol=1e-5)
        (ow.square().sum() if use_sq else ow.sum()).backward()
        (os_.square().sum() if use_sq else os_.sum()).backward()
        assert gw.grad is not None and gs.grad is not None
        assert torch.isfinite(gw.grad).all()
        scale_g = float(gs.grad.abs().max().item())
        assert float((gw.grad - gs.grad).abs().max().item()) <= 1e-5 * max(1.0, scale_g)

    # Also verify kda_wy_precompute/query and bkda_slot_to_ov_energy on non-monotonic G.
    cache_nm = kda_wy_precompute(k, v, g, b)
    oq_nm = kda_wy_query(q, cache_nm)
    assert torch.allclose(oq_nm, os_, atol=1e-5, rtol=1e-5)
    un_nm = unroll_bkda(q, k, v, g, b)
    en_nm = bkda_slot_to_ov_energy(un_nm)
    assert torch.isfinite(en_nm).all()

    # 2. chunk_size < 1 raises ValueError in kda_wy_precompute and kda_recurrence_wy.
    for bad_cs in (0, -4):
        with pytest.raises(ValueError, match="chunk_size"):
            kda_wy_precompute(k, v, g, b, chunk_size=bad_cs)
        with pytest.raises(ValueError, match="chunk_size"):
            kda_recurrence_wy(q, k, v, g, b, chunk_size=bad_cs)

    # 3. kda_wy_query rejects T_q == 0 with last_only=True when cache.T > 0 even if B == 0.
    c_b0 = kda_wy_precompute(
        torch.empty((0, 2, 10, 4)),
        torch.empty((0, 2, 10, 4)),
        torch.empty((0, 2, 10, 4)),
        torch.empty((0, 2, 10)),
    )
    with pytest.raises(ValueError, match="at least 1 token"):
        kda_wy_query(torch.empty((0, 2, 0, 4)), c_b0, last_only=True)

    # 4. Direct fla_kda_recurrence short-circuits B == 0 / T == 0 without calling Triton kernels.
    called = False

    def _boom(**kwargs: object) -> tuple[torch.Tensor, torch.Tensor | None]:
        nonlocal called
        called = True
        raise AssertionError("FLA kernel should not be invoked on empty tensors")

    monkeypatch.setattr(kda_ops, "_fla_chunk_kda", _boom)
    monkeypatch.setattr(kda_ops, "_fla_rec_kda", _boom)
    for b_sz, t_sz in ((0, 4), (2, 0)):
        out_e, st_e = kda_ops.fla_kda_recurrence(
            q=torch.empty((b_sz, t_sz, 2, 4)),
            k=torch.empty((b_sz, t_sz, 2, 4)),
            v=torch.empty((b_sz, t_sz, 2, 6)),
            scale=0.5,
            decay=torch.empty((b_sz, t_sz, 2, 4)),
            beta=torch.empty((b_sz, t_sz, 2)),
            output_final_state=True,
        )
        assert not called
        assert out_e.shape == (b_sz, t_sz, 2, 6)
        assert st_e is not None and st_e.shape == (b_sz, 2, 4, 6) and st_e.dtype == torch.float32

    # 5. Adaptive leaf selection with lower_bound=-5.0 selects full leaf=64 on mild decays.
    gc_mild = -0.2 * torch.rand((4, 64, 16))
    G_mild = gc_mild.cumsum(dim=1)
    (leaf_mild,), (mono_mild,) = kda_ops._pick_adaptive_leaves(
        (G_mild,), gc_list=(gc_mild,), lower_bound=-5.0
    )
    assert leaf_mild == 64 and mono_mild

    # 6. Deep-tree recomputed Gram backward (eff_leaf <= C // 4, numel >= 32768) matches sequential.
    qd, kd, vd, dd, bd = _sample_kda_inputs(B=1, H_k=4, H_v=4, T=128, D_k=64, D_v=8, dtype=torch.float32, seed=92)
    dd = -torch.full_like(dd, 5.0)  # span = 315 -> leaf = 8 <= 64 // 4 = 16 -> checkpointed bwd
    qd_w, kd_w, vd_w, dd_w = (t.clone().requires_grad_(True) for t in (qd, kd, vd, dd))
    qd_s, kd_s, vd_s, dd_s = (t.clone().requires_grad_(True) for t in (qd, kd, vd, dd))
    ow_d, _ = kda_recurrence_wy(qd_w, kd_w, vd_w, dd_w, bd)
    os_d, _ = kda_recurrence_sequential(qd_s, kd_s, vd_s, dd_s.exp(), bd)
    assert torch.allclose(ow_d, os_d, atol=1e-4, rtol=1e-4)
    ow_d.square().sum().backward()
    os_d.square().sum().backward()
    for tw, ts in zip((qd_w, kd_w, vd_w, dd_w), (qd_s, kd_s, vd_s, dd_s)):
        assert tw.grad is not None and ts.grad is not None
        assert torch.allclose(tw.grad, ts.grad, atol=2e-3, rtol=2e-3)

    # 7. BKDATransformer(readout="last") MPS autograd parity (fast_last -> full recurrence slice).
    if torch.backends.mps.is_available():
        cfg = OrganismConfig(
            arch="bkda",
            vocab_size=32,
            d_model=64,
            n_layers=2,
            n_heads=4,
            readout="last",
        )
        torch.manual_seed(93)
        m_cpu = BKDATransformer(cfg)
        m_mps = BKDATransformer(cfg).to("mps")
        m_mps.load_state_dict(m_cpu.state_dict())
        idx = torch.randint(0, 32, (2, 70))
        y_cpu = m_cpu(idx)
        y_mps = m_mps(idx.to("mps"))
        assert torch.allclose(y_mps.cpu(), y_cpu, atol=1e-4, rtol=1e-4)
        y_cpu.square().sum().backward()
        y_mps.square().sum().backward()
        for (n, p_c), (_, p_m) in zip(m_cpu.named_parameters(), m_mps.named_parameters()):
            assert p_c.grad is not None and p_m.grad is not None, f"missing grad for {n}"
            assert torch.allclose(p_m.grad.cpu(), p_c.grad, atol=2e-3, rtol=2e-3), f"grad mismatch {n}"


def test_bkda_audit_round5_amp_and_mps_unified() -> None:
    import sprout.kda_ops as kda_ops
    from sprout.hf import SproutConfig, SproutForCausalLM

    # 1. FP16 & BF16 autocast must not downcast FP32 recurrence matmuls (no FP16 NaNs, no BF16 drift).
    torch.manual_seed(101)
    m = BKDAMixer(32, n_heads=4, head_dim=8, decay_lower_bound=-5.0, safe_gate=True)
    x = torch.randn(2, 64, 32)
    with torch.no_grad():
        y_ref = m(x)
    for dt in (torch.float16, torch.bfloat16):
        x_req = x.clone().requires_grad_(True)
        m.zero_grad()
        with torch.autocast("cpu", dtype=dt):
            y_amp = m(x_req)
        assert torch.isfinite(y_amp).all(), f"Non-finite output under CPU {dt} autocast"
        assert torch.allclose(y_amp.float(), y_ref, atol=5e-2, rtol=5e-2)
        y_amp.float().square().sum().backward()
        assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=8,
        linear_num_key_heads=4,
        linear_key_head_dim=8,
        linear_mixer="kda",
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (2, 64))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        logits = lm(ids).logits
    assert torch.isfinite(logits).all()

    # Exact FP32 precision preserved inside kda_recurrence_wy, precompute/query, and unroll_bkda.
    q, k, v, d, b = _sample_kda_inputs(B=1, H_k=2, H_v=2, T=64, D_k=8, D_v=6, dtype=torch.float32, seed=102)
    d = d * 4.0  # span ~ 40 > 22.18 (would overflow FP16 if bmm were downcast)
    o_ref, st_ref = kda_recurrence_wy(q, k, v, d, b, output_final_state=True)
    assert st_ref is not None
    with torch.autocast("cpu", dtype=torch.float16):
        o_fp16, st_fp16 = kda_recurrence_wy(q, k, v, d, b, output_final_state=True)
        cache_fp16 = kda_wy_precompute(k, v, d, b)
        oq_fp16 = kda_wy_query(q, cache_fp16)
        un_fp16 = unroll_bkda(q, k, v, d, b)
        en_fp16 = bkda_slot_to_ov_energy(un_fp16)
    assert st_fp16 is not None
    assert torch.allclose(o_fp16, o_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(st_fp16, st_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(oq_fp16, o_ref, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(un_fp16.A).all() and torch.isfinite(en_fp16).all()

    # 2. _MidpointGramFn 2nd-order gradients (create_graph=True) match sequential FP64.
    q64, k64, v64, d64, b64 = _sample_kda_inputs(
        B=1, H_k=2, H_v=2, T=16, D_k=4, D_v=4, dtype=torch.float64, seed=103
    )
    qw, kw, vw, dw = (t.clone().requires_grad_(True) for t in (q64, k64, v64, d64))
    qs, ks, vs, ds = (t.clone().requires_grad_(True) for t in (q64, k64, v64, d64))
    ow, _ = kda_recurrence_wy(qw, kw, vw, dw, b64)
    os_, _ = kda_recurrence_sequential(qs, ks, vs, ds.exp(), b64)
    g1w = torch.autograd.grad(ow.square().sum(), (qw, kw, vw, dw), create_graph=True)
    g1s = torch.autograd.grad(os_.square().sum(), (qs, ks, vs, ds), create_graph=True)
    g2w = torch.autograd.grad(
        torch.stack([g.square().sum() for g in g1w]).sum(), (qw, kw, vw, dw)
    )
    g2s = torch.autograd.grad(
        torch.stack([g.square().sum() for g in g1s]).sum(), (qs, ks, vs, ds)
    )
    for gw2, gs2 in zip(g2w, g2s):
        assert torch.allclose(gw2, gs2, atol=1e-6, rtol=1e-6)

    # 3. MPS unified hierarchical Gram parity across all leaves (2, 4, 8, 16, 32, 64) + AMP on MPS.
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        torch.manual_seed(104)
        a_cpu = torch.randn(4, 64, 16)
        b_cpu = torch.randn(4, 64, 16)
        q_cpu = torch.randn(4, 64, 16)
        g_cpu = -0.05 * torch.rand(4, 64, 16)
        G_cpu = g_cpu.cumsum(dim=1)
        ab_ref, qb_ref = kda_ops._kda_gram_midpoint(a_cpu, b_cpu, G_cpu, q_cpu, monotonic=True)
        assert qb_ref is not None
        for leaf in (2, 4, 8, 16, 32, 64):
            am = a_cpu.to(dev).requires_grad_(True)
            bm = b_cpu.to(dev).requires_grad_(True)
            qm = q_cpu.to(dev).requires_grad_(True)
            Gm = G_cpu.to(dev).requires_grad_(True)
            ab_m, qb_m = kda_ops._kda_gram_hier_pow2(am, bm, Gm, qm, leaf=leaf, monotonic=True)
            assert qb_m is not None
            assert torch.allclose(ab_m.cpu(), ab_ref, atol=1e-4, rtol=1e-4), f"leaf={leaf} ab mismatch"
            assert torch.allclose(qb_m.cpu(), qb_ref, atol=1e-4, rtol=1e-4), f"leaf={leaf} qb mismatch"
            (ab_m.square().sum() + qb_m.square().sum()).backward()
            for t in (am, bm, qm, Gm):
                assert t.grad is not None and torch.isfinite(t.grad).all()
            # Also verify q=None path on MPS unified Gram.
            ab_only, qb_only = kda_ops._kda_gram_hier_pow2(
                a_cpu.to(dev), b_cpu.to(dev), G_cpu.to(dev), None, leaf=leaf, monotonic=True
            )
            assert qb_only is None
            assert torch.allclose(ab_only.cpu(), ab_ref, atol=1e-4, rtol=1e-4)

        # MPS FP16 autocast stays finite & exact.
        with torch.autocast("mps", dtype=torch.float16):
            o_mps, _ = kda_recurrence_wy(q.to(dev), k.to(dev), v.to(dev), d.to(dev), b.to(dev))
        assert torch.isfinite(o_mps).all()
        assert torch.allclose(o_mps.cpu(), o_ref, atol=1e-4, rtol=1e-4)

        # MPS static short-circuit at lower_bound=-2.0 picks leaf=32 without host sync.
        (leaf_lb2,), (mono_lb2,) = kda_ops._pick_adaptive_leaves(
            (G_cpu.to(dev),), gc_list=(g_cpu.to(dev),), lower_bound=-2.0
        )
        assert leaf_lb2 == 32 and mono_lb2


def test_bkda_audit_round6_compile_and_mps_inference_cache() -> None:
    import sprout.kda_ops as kda_ops
    from sprout.hf import SproutConfig, SproutForCausalLM

    # 1. torch.compile(fullgraph=True) training with lower_bound (duplicate k,k -> b=None alias).
    m_lb = BKDAMixer(16, n_heads=2, decay_lower_bound=-5.0, safe_gate=True)
    x_tr = torch.randn(2, 8, 16, requires_grad=True)
    exp_m = torch._dynamo.explain(m_lb)(x_tr)
    assert exp_m.graph_break_count == 0, f"BKDAMixer(lb=-5) graph breaks: {exp_m.break_reasons}"
    mc = torch.compile(m_lb, fullgraph=True)
    y_c = mc(x_tr)
    y_c.square().sum().backward()
    assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all()

    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=8,
        linear_num_key_heads=4,
        linear_key_head_dim=8,
        linear_mixer="kda",
        kda_decay_lower_bound=-5.0,
        kda_safe_gate=True,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).train()
    ids = torch.randint(0, 32, (2, 8))
    exp_lm = torch._dynamo.explain(lambda idx: lm(idx).logits)(ids)
    assert exp_lm.graph_break_count == 0, f"SproutForCausalLM(kda,lb=-5) breaks: {exp_lm.break_reasons}"

    # 2. MPS cache helpers populated inside torch.inference_mode() must not poison later training.
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        kda_ops._KDA_MPS_BLK_MASK_CACHE.clear()
        kda_ops._KDA_MPS_LEAF2_IDX_CACHE.clear()
        kda_ops._KDA_MPS_MERGE_IDX_CACHE.clear()
        q = torch.randn(2, 2, 64, 8, device=dev)
        k = torch.randn(2, 2, 64, 8, device=dev)
        v = torch.randn(2, 2, 64, 8, device=dev)
        b = torch.full((2, 2, 64), 0.5, device=dev)
        for decay_val in (-5.0, -100.0):
            g = torch.full((2, 2, 64, 8), decay_val, device=dev)
            with torch.inference_mode():
                kda_recurrence_wy(q, k, v, g, b)
            q_tr = q.clone().requires_grad_(True)
            out_tr, _ = kda_recurrence_wy(q_tr, k, v, g, b)
            out_tr.square().sum().backward()
            assert q_tr.grad is not None and torch.isfinite(q_tr.grad).all()

        # Also verify fullgraph=True training on MPS with lower_bound=-5.0 at T=64 (eff_leaf=8).
        m_mps = BKDAMixer(16, n_heads=2, decay_lower_bound=-5.0, safe_gate=True).to(dev)
        x_mps = torch.randn(2, 64, 16, device=dev, requires_grad=True)
        exp_mps = torch._dynamo.explain(m_mps)(x_mps)
        assert exp_mps.graph_break_count == 0, f"MPS BKDAMixer(lb=-5) breaks: {exp_mps.break_reasons}"
        mc_mps = torch.compile(m_mps, fullgraph=True)
        mc_mps(x_mps).square().sum().backward()
        assert x_mps.grad is not None and torch.isfinite(x_mps.grad).all()


def test_adversarial_r1_nonpow2_gram_mps_remainder_compile_cond_and_pos_decay() -> None:
    import sprout.gdn_ops as gdn_ops
    import sprout.kda_ops as kda_ops

    torch.manual_seed(911)

    # 1. Positive non-monotonic g > 0 falls back cleanly without NaN in kda_recurrence_wy.
    g_g = torch.zeros(1, 1, 64)
    g_g[:, :, 0:16] = -3.0
    g_g[:, :, 16:32] = 6.0
    g_g[:, :, 32:64] = -3.0
    g_k = g_g.unsqueeze(-1).expand(1, 1, 64, 4).clone()
    q_p = torch.randn(1, 1, 64, 4) * 0.1
    k_p = torch.randn(1, 1, 64, 4) * 0.1
    k_p[:, :, :32] = 0.0
    v_p = torch.randn(1, 1, 64, 4) * 0.1
    v_p[:, :, :32] = 0.0
    b_p = torch.ones(1, 1, 64)
    o_seq, s_seq = kda_ops.kda_recurrence_sequential(
        q_p, k_p, v_p, g_k.exp(), b_p, output_final_state=True
    )
    o_wy, s_wy = kda_ops.kda_recurrence_wy(
        q_p, k_p, v_p, g_k, b_p, chunk_size=64, output_final_state=True
    )
    assert s_seq is not None and s_wy is not None
    assert torch.allclose(o_wy, o_seq, atol=1e-5)
    assert torch.allclose(s_wy, s_seq, atol=1e-5)

    # 2. torch.compile(fullgraph=True) on default lower_bound=None (torch.cond path) works for
    # both mild and steep decay regimes with exact values and finite gradients.
    def _run_kda(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return kda_ops.kda_recurrence_wy(q, k, v, g, b)[0]

    compiled_kda = torch.compile(_run_kda, fullgraph=True)
    for scale in (0.1, 5.0):
        q_c = torch.randn(2, 2, 64, 8)
        q_c = (q_c / q_c.norm(dim=-1, keepdim=True)).requires_grad_(True)
        k_c = torch.randn(2, 2, 64, 8)
        k_c = (k_c / k_c.norm(dim=-1, keepdim=True)).requires_grad_(True)
        v_c = torch.randn(2, 2, 64, 8, requires_grad=True)
        g_c = (-torch.rand(2, 2, 64, 8) * scale).requires_grad_(True)
        b_c = (torch.rand(2, 2, 64) * 0.5).requires_grad_(True)
        y_c = compiled_kda(q_c, k_c, v_c, g_c, b_c)
        y_ref = kda_ops.kda_recurrence_wy(q_c.detach(), k_c.detach(), v_c.detach(), g_c.detach(), b_c.detach())[0]
        assert torch.allclose(y_c.detach(), y_ref, atol=1e-4, rtol=1e-4)
        y_c.square().sum().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q_c, k_c, v_c, g_c, b_c))

    # 3. MPS non-pow2 _kda_gram_hier parity + MPS remainder-chunk padding parity (GDN & KDA,
    # GVA, initial_state, output_final_state, last_only=True/False, 1st-order grads).
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        for T_np in (3, 13, 15, 31):
            a_c = torch.randn(4, T_np, 8)
            b_c = torch.randn(4, T_np, 8)
            q_c = torch.randn(4, T_np, 8)
            G_c = (-torch.rand(4, T_np, 8) * 0.3).cumsum(dim=1)
            for leaf in (2, 8, T_np):
                ab_ref, qb_ref = kda_ops._kda_gram_hier(a_c, b_c, G_c, q_c, leaf=leaf, monotonic=True)
                ab_m, qb_m = kda_ops._kda_gram_hier(
                    a_c.to(dev), b_c.to(dev), G_c.to(dev), q_c.to(dev), leaf=leaf, monotonic=True
                )
                assert qb_ref is not None and qb_m is not None
                assert torch.allclose(ab_m.cpu(), ab_ref, atol=1e-4, rtol=1e-4)
                assert torch.allclose(qb_m.cpu(), qb_ref, atol=1e-4, rtol=1e-4)

        for T_rem in (65, 77, 127):
            for last_only in (False, True):
                q0 = torch.randn(2, 2, T_rem, 8)
                q0 = q0 / q0.norm(dim=-1, keepdim=True)
                k0 = torch.randn(2, 2, T_rem, 8)
                k0 = k0 / k0.norm(dim=-1, keepdim=True)
                v0 = torch.randn(2, 4, T_rem, 12)
                g0 = -torch.rand(2, 4, T_rem) * 0.2
                gk0 = -torch.rand(2, 4, T_rem, 8) * 0.2
                b0 = torch.rand(2, 4, T_rem) * 0.6
                s0 = torch.randn(2, 4, 8, 12)

                # GDN remainder parity (values, final_state, gradients)
                og_c, sg_c = gdn_ops.gdn_recurrence_wy(
                    q0, k0, v0, g0, b0, initial_state=s0, last_only=last_only, output_final_state=True
                )
                qm = q0.to(dev).requires_grad_(True)
                km = k0.to(dev).requires_grad_(True)
                vm = v0.to(dev).requires_grad_(True)
                gm = g0.to(dev).requires_grad_(True)
                bm = b0.to(dev).requires_grad_(True)
                sm = s0.to(dev).requires_grad_(True)
                og_m, sg_m = gdn_ops.gdn_recurrence_wy(
                    qm, km, vm, gm, bm, initial_state=sm, last_only=last_only, output_final_state=True
                )
                assert sg_c is not None and sg_m is not None
                assert torch.allclose(og_m.detach().cpu(), og_c, atol=1e-4, rtol=1e-4)
                assert torch.allclose(sg_m.detach().cpu(), sg_c, atol=1e-4, rtol=1e-4)
                (og_m.square().sum() + sg_m.square().sum()).backward()
                assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (qm, km, vm, gm, bm, sm))

                # KDA remainder parity (values, final_state, gradients)
                ok_c, sk_c = kda_ops.kda_recurrence_wy(
                    q0, k0, v0, gk0, b0, initial_state=s0, last_only=last_only, output_final_state=True
                )
                qm2 = q0.to(dev).requires_grad_(True)
                km2 = k0.to(dev).requires_grad_(True)
                vm2 = v0.to(dev).requires_grad_(True)
                gkm2 = gk0.to(dev).requires_grad_(True)
                bm2 = b0.to(dev).requires_grad_(True)
                sm2 = s0.to(dev).requires_grad_(True)
                ok_m, sk_m = kda_ops.kda_recurrence_wy(
                    qm2, km2, vm2, gkm2, bm2, initial_state=sm2, last_only=last_only, output_final_state=True
                )
                assert sk_c is not None and sk_m is not None
                assert torch.allclose(ok_m.detach().cpu(), ok_c, atol=1e-4, rtol=1e-4)
                assert torch.allclose(sk_m.detach().cpu(), sk_c, atol=1e-4, rtol=1e-4)
                (ok_m.square().sum() + sk_m.square().sum()).backward()
                assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (qm2, km2, vm2, gkm2, bm2, sm2))

        # kda_wy_precompute(lower_bound=-5.0) under no_grad still caches (e_pos, k_neg_t) when span fits.
        with torch.no_grad():
            cache_lb5 = kda_ops.kda_wy_precompute(
                torch.randn(2, 2, 64, 8, device=dev),
                torch.randn(2, 2, 64, 8, device=dev),
                -torch.rand(2, 2, 64, 8, device=dev) * 0.1,
                torch.rand(2, 2, 64, device=dev) * 0.5,
                lower_bound=-5.0,
            )
            assert cache_lb5.tail_chunk is not None
            assert cache_lb5.tail_chunk.e_pos is not None
            assert cache_lb5.tail_chunk.k_neg_t is not None


def test_adversarial_r2_compile_checkpoint_alias_inference_and_padded_wy_cache() -> None:
    import sprout.kda_ops as kda_ops
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(922)

    # 1. torch.compile + gradient_checkpointing on SproutForCausalLM(linear_mixer="kda") (CPU & MPS).
    for dev_name, backend in [("cpu", "inductor"), ("mps", "aot_eager")]:
        if dev_name == "mps" and not torch.backends.mps.is_available():
            continue
        dev = torch.device(dev_name)
        cfg = SproutConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            routing_block_size=2,
            linear_mixer="kda",
        )
        lm = cast(SproutForCausalLM, cast(Any, SproutForCausalLM(cfg)).to(dev))
        lm.gradient_checkpointing_enable()
        ids = torch.randint(0, 64, (2, 13), device=dev)
        clm = torch.compile(lm, backend=backend, fullgraph=False)
        out = clm(input_ids=ids, labels=ids, use_cache=False)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()

    # 2. torch.compile when q_h aliases k_h (scale=1.0) and when BKDAMixer has non-pow2 T on MPS.
    k_al = torch.randn(2, 2, 16, 8)
    k_al = (k_al / k_al.norm(dim=-1, keepdim=True)).requires_grad_(True)
    v_al = torch.randn(2, 2, 16, 8, requires_grad=True)
    d_al = (-torch.rand(2, 2, 16, 8) * 0.2).requires_grad_(True)
    b_al = (torch.rand(2, 2, 16) * 0.5).requires_grad_(True)
    cfn_al = torch.compile(
        lambda k, v, d, b: kda_ops.kda_recurrence_wy(k, k, v, d, b, chunk_size=16)[0],
        fullgraph=True,
    )
    y_al = cfn_al(k_al, v_al, d_al, b_al)
    y_al_ref = kda_ops.kda_recurrence_wy(
        k_al.detach(), k_al.detach(), v_al.detach(), d_al.detach(), b_al.detach(), chunk_size=16
    )[0]
    assert torch.allclose(y_al.detach(), y_al_ref, atol=1e-5, rtol=1e-5)
    y_al.square().sum().backward()
    assert k_al.grad is not None and torch.isfinite(k_al.grad).all()

    # 3. _kda_gram_midpoint with inference_mode inputs and grad-enabled query.
    with torch.inference_mode():
        a_inf = torch.randn(4, 16, 8)
        G_inf = (-torch.rand(4, 16, 8) * 0.2).cumsum(dim=1)
    q_live = torch.randn(4, 16, 8, requires_grad=True)
    _, qb_live = kda_ops._kda_gram_midpoint(a_inf, a_inf, G_inf, q_live)
    assert qb_live is not None
    qb_live.square().sum().backward()
    assert q_live.grad is not None and torch.isfinite(q_live.grad).all()

    # 4. MPS non-pow2 BKDAMixer compile + padded kda_wy_precompute/kda_wy_query parity (T=77, 127).
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        m_np = BKDAMixer(32, 2, n_v_heads=4, v_head_dim=12).to(dev)
        x_np = torch.randn(2, 13, 32, device=dev, requires_grad=True)
        cm_np = torch.compile(m_np, backend="aot_eager", fullgraph=True)
        cm_np(x_np).square().sum().backward()
        assert x_np.grad is not None and torch.isfinite(x_np.grad).all()

        for T_rem in (77, 127):
            q0 = torch.randn(2, 2, T_rem, 8)
            q0 = q0 / q0.norm(dim=-1, keepdim=True)
            k0 = torch.randn(2, 2, T_rem, 8)
            k0 = k0 / k0.norm(dim=-1, keepdim=True)
            v0 = torch.randn(2, 4, T_rem, 12)
            g0 = -torch.rand(2, 4, T_rem, 8) * 0.2
            b0 = torch.rand(2, 4, T_rem) * 0.5
            for lo_cache in (False, True):
                ref_c = kda_ops.kda_wy_precompute(k0, v0, g0, b0, last_only=lo_cache)
                mps_c = kda_ops.kda_wy_precompute(
                    k0.to(dev), v0.to(dev), g0.to(dev), b0.to(dev), last_only=lo_cache
                )
                for lo_q in ((True,) if lo_cache else (False, True)):
                    y_ref = kda_ops.kda_wy_query(q0, ref_c, last_only=lo_q)
                    q_m = q0.to(dev).requires_grad_(True)
                    y_m = kda_ops.kda_wy_query(q_m, mps_c, last_only=lo_q)
                    assert torch.allclose(y_m.detach().cpu(), y_ref, atol=1e-4, rtol=1e-4)
                    y_m.square().sum().backward()
                    assert q_m.grad is not None and torch.isfinite(q_m.grad).all()

    # 5. Distinct float lower_bound values compile cleanly under fullgraph=True (SymFloat-safe).
    m_lb1 = BKDAMixer(32, 2, decay_lower_bound=-5.0)
    m_lb2 = BKDAMixer(32, 2, decay_lower_bound=-2.0)
    x_lb = torch.randn(2, 16, 32)
    torch.compile(m_lb1, backend="aot_eager", fullgraph=True)(x_lb)
    torch.compile(m_lb2, backend="aot_eager", fullgraph=True)(x_lb)

    # 6. CPU high-fill non-pow2 _kda_gram_hier (C=31, 63) + MPS padded gdn_wy_precompute/query parity.
    for C_hi in (31, 48, 63):
        a_hi = torch.randn(4, C_hi, 8)
        b_hi = torch.randn(4, C_hi, 8)
        q_hi = torch.randn(4, C_hi, 8)
        G_hi = (-torch.rand(4, C_hi, 8) * 10.0).cumsum(dim=1)
        ab_hi, qb_hi = kda_ops._kda_gram_hier(a_hi, b_hi, G_hi, q_hi, leaf=2, monotonic=True)
        ab_ref = kda_ops._kda_gram_hier(a_hi.double(), b_hi.double(), G_hi.double(), q_hi.double(), leaf=2, monotonic=True)
        assert qb_hi is not None and ab_ref[1] is not None
        assert torch.allclose(ab_hi, ab_ref[0].float(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(qb_hi, ab_ref[1].float(), atol=1e-4, rtol=1e-4)

    if torch.backends.mps.is_available():
        import sprout.gdn_ops as gdn_ops

        dev = torch.device("mps")
        for T_rem in (77, 127):
            q0 = torch.randn(2, 2, T_rem, 8)
            q0 = q0 / q0.norm(dim=-1, keepdim=True)
            k0 = torch.randn(2, 2, T_rem, 8)
            k0 = k0 / k0.norm(dim=-1, keepdim=True)
            v0 = torch.randn(2, 4, T_rem, 12)
            g0 = -torch.rand(2, 4, T_rem) * 0.2
            b0 = torch.rand(2, 4, T_rem) * 0.5
            for lo_cache in (False, True):
                ref_g = gdn_ops.gdn_wy_precompute(k0, v0, g0, b0, last_only=lo_cache)
                mps_g = gdn_ops.gdn_wy_precompute(
                    k0.to(dev), v0.to(dev), g0.to(dev), b0.to(dev), last_only=lo_cache
                )
                for lo_q in ((True,) if lo_cache else (False, True)):
                    y_ref = gdn_ops.gdn_wy_query(q0, ref_g, last_only=lo_q)
                    q_m = q0.to(dev).requires_grad_(True)
                    y_m = gdn_ops.gdn_wy_query(q_m, mps_g, last_only=lo_q)
                    assert torch.allclose(y_m.detach().cpu(), y_ref, atol=1e-4, rtol=1e-4)
                    y_m.square().sum().backward()
                    assert q_m.grad is not None and torch.isfinite(q_m.grad).all()
