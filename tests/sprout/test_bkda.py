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
    kda_decay,
    kda_recurrence,
    kda_recurrence_sequential,
    kda_recurrence_wy,
    kda_wy_precompute,
    kda_wy_query,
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


def test_kda_wy_last_only_and_tiled_gram_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import sprout.kda_ops as kda_mod

    q, k, v, decay, beta = _sample_kda_inputs(
        B=2, H_k=2, H_v=4, T=45, D_k=6, D_v=10, dtype=torch.float64, seed=7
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

    # Force tiled _kda_chunk_gram path and confirm exact bitwise-level parity.
    N, C, D = 4, 16, 8
    a = torch.randn((N, C, D), dtype=torch.float64)
    b = torch.randn((N, C, D), dtype=torch.float64)
    G = (-torch.rand((N, C, D), dtype=torch.float64) * 0.3).cumsum(dim=1)
    tril = torch.tril(torch.ones((C, C), dtype=torch.float64))
    ref_gram = _kda_chunk_gram(a, b, G, tril)
    monkeypatch.setattr(kda_mod, "_KDA_GRAM_MAX_ELEMENTS", 256)
    tiled_gram = _kda_chunk_gram(a, b, G, tril)
    assert torch.allclose(tiled_gram, ref_gram, atol=1e-12)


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
        B=2, H_k=2, H_v=4, T=40, D_k=8, D_v=6, dtype=torch.float64, seed=19
    )
    init = torch.randn((2, 4, 8, 6), dtype=torch.float64) * 0.2
    out_ref, _ = kda_recurrence_wy(q, k, v, decay, beta, initial_state=init)
    cache = kda_wy_precompute(k, v, decay, beta, initial_state=init)
    out_cached = kda_wy_query(q, cache)
    out_last = kda_wy_query(q, cache, last_only=True)

    assert torch.allclose(out_cached, out_ref, atol=1e-11)
    assert torch.allclose(out_last, out_ref[:, -1:], atol=1e-11)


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
