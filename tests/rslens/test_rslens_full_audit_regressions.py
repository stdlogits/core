"""Regression tests for full-code rslens correctness & performance audit fixes."""

from __future__ import annotations

import warnings

import pytest
import torch
from relp.spec import AttentionSpec, BlockSpec, DenseMLPSpec, NormSpec, StackSpec

from rslens.hessian import KernelBank, _eigh_fast, _eigvalsh_fast
from rslens.ica import fastica, fastica_batched, fit_heads
from rslens.kl import (
    kl_vec,
    precompute_hidden_kl_ref,
    precompute_hidden_kl_ref_from_hidden,
    precompute_lse,
    scalar_r2,
)
from rslens.metric import RSLenses
from rslens.transport import (
    Accumulator,
    AsyncZeroRowsError,
    _check_doc_mps_zeros,
    _slice_staged_kernel,
    input_reads_doc,
    s_lens_doc,
)
from rslens.units import (
    _fast_topk,
    copy_score,
    footprint_z,
    head_ov_copy_z,
    layer_logit_stats,
    layer_reads,
    own_token_z,
    qk_key_read_directions,
    qk_query_read_directions,
    s_tops,
)


def test_layer_reads_softcap_bf16_cache_accuracy() -> None:
    """layer_reads with softcap on BF16 unembed caches FP32 logits (no BF16 z-score blowup)."""
    torch.manual_seed(101)
    V, d, n = 128, 32, 16
    W_u = torch.randn(V, d, dtype=torch.bfloat16) * 0.2
    vecs = torch.randn(d, n, dtype=torch.float32)

    res_bf16 = layer_reads(vecs, W_u, softcap=30.0, k=5, kz=5)
    res_f32 = layer_reads(vecs, W_u.float(), softcap=30.0, k=5, kz=5)
    assert torch.isfinite(res_bf16["z"][1]).all()
    assert torch.allclose(res_bf16["z"][1], res_f32["z"][1], atol=2e-2, rtol=2e-2)
    assert torch.allclose(res_bf16["z"][-1], res_f32["z"][-1], atol=2e-2, rtol=2e-2)


def test_layer_reads_and_s_tops_single_chunk_and_cpu_bf16_parity() -> None:
    """Single-chunk fast paths and CPU BF16/FP16 vocab GEMM match multi-chunk FP32 tightly."""
    torch.manual_seed(102)
    V, d, n = 200, 48, 24  # n < d exercises _linear_stats n < d path too
    W_bf16 = torch.randn(V, d, dtype=torch.bfloat16) * 0.2
    vecs = torch.randn(d, n)
    cov = torch.randn(n, d)

    # _linear_stats (via layer_logit_stats) n < d vs n >= d
    m_small, s_small = layer_logit_stats(vecs, W_bf16.float())
    lg_ref = vecs / (vecs.pow(2).mean(dim=0, keepdim=True) + 1e-6).sqrt()
    lg_mat = W_bf16.float() @ lg_ref
    assert torch.allclose(m_small, lg_mat.mean(dim=1), atol=1e-5)
    assert torch.allclose(s_small, lg_mat.var(dim=1, unbiased=False).clamp_min(1e-8).sqrt(), atol=1e-5)

    # layer_reads single-chunk vs multi-chunk on CPU BF16
    r_one = layer_reads(vecs, W_bf16, k=5, kz=5, chunk=None)
    r_multi = layer_reads(vecs, W_bf16, k=5, kz=5, chunk=4)
    assert torch.allclose(r_one["z"][1], r_multi["z"][1], atol=1e-4, rtol=1e-4)
    assert torch.allclose(r_one["probs"][1], r_multi["probs"][1], atol=1e-5, rtol=1e-5)

    # s_tops single-chunk vs multi-chunk on CPU BF16
    s_one = s_tops(cov, W_bf16, k=5, chunk=None)
    s_multi = s_tops(cov, W_bf16, k=5, chunk=4)
    assert torch.allclose(s_one[("z", 1)][1], s_multi[("z", 1)][1], atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_one[("raw", 1)][1], s_multi[("raw", 1)][1], atol=1e-4, rtol=1e-4)


def test_own_token_z_and_copy_score_outlier_stability_and_parity() -> None:
    """Chan FP64 merge in own_token_z resists huge outlier token 0; copy_score matches FP64."""
    torch.manual_seed(103)
    V, H, k = 120, 4, 8
    A = torch.randn(V, H, k, dtype=torch.float32)
    B = torch.randn(V, H, k, dtype=torch.float32)
    A[0] = 1e4  # extreme outlier in chunk 0

    z32, cs32 = head_ov_copy_z(A, B, chunk=16)
    z64, cs64 = head_ov_copy_z(A.double(), B.double(), chunk=16)
    assert torch.isfinite(z32).all() and torch.isfinite(cs32).all()
    assert torch.allclose(z32, z64.float(), atol=5e-3, rtol=5e-3)
    assert torch.allclose(cs32, cs64, atol=1e-4, rtol=1e-4)
    assert torch.allclose(own_token_z(A, B, chunk=16), z32, atol=1e-6)
    assert torch.allclose(copy_score(A, B, chunk=16), cs32, atol=1e-5)


def test_footprint_z_shared_mean_full_vs_token_ids_parity() -> None:
    """footprint_z full-vocab path centers chunks before matmul, matching token_ids under +1e4 offset."""
    torch.manual_seed(104)
    V, d = 100, 16
    E = torch.randn(V, d) + 1e4
    keep = torch.ones(V, dtype=torch.bool)
    keep[0] = False
    keep[7] = False
    u = torch.randn(3, d)
    z_full = footprint_z(u, E, keep=keep, chunk=20)
    ids = torch.arange(V)
    z_ids = footprint_z(u, E, keep=keep, token_ids=ids, chunk=20)
    assert torch.isinf(z_full[:, 0]).all() and (z_full[:, 0] < 0).all()
    assert torch.allclose(z_full[:, keep], z_ids[:, keep], atol=1e-4, rtol=1e-4)


def test_units_gqa_wqkv_chunked_parity() -> None:
    """units._attn_q/_attn_k/_attn_v split GQA chunked wqkv by [Hq*hd, Hk*hd, Hk*hd]."""
    torch.manual_seed(105)
    d, Hq, Hk, hd = 16, 4, 2, 4
    wq = torch.randn(Hq * hd, d)
    wk = torch.randn(Hk * hd, d)
    wv = torch.randn(Hk * hd, d)
    wo = torch.randn(d, Hq * hd)
    ac = AttentionSpec(wqkv=torch.cat((wq, wk, wv), dim=0), wqkv_layout="chunked", wo=wo, n_heads=Hq, n_kv_heads=Hk, head_dim=hd, scaling=0.5)
    as_ = AttentionSpec(wq=wq, wk=wk, wv=wv, wo=wo, n_heads=Hq, n_kv_heads=Hk, head_dim=hd, scaling=0.5)
    bc = BlockSpec(layer_idx=0, mixer=ac, mlp=None, n1=NormSpec(weight=torch.ones(d)))
    bs = BlockSpec(layer_idx=0, mixer=as_, mlp=None, n1=NormSpec(weight=torch.ones(d)))
    assert torch.allclose(qk_query_read_directions(bc), qk_query_read_directions(bs))
    assert torch.allclose(qk_key_read_directions(bc), qk_key_read_directions(bs))


def test_kl_vocab_validation_zero_vocab_and_small_scale_r2() -> None:
    """kl.py validates vocab mismatch, handles vocab=0, and computes accurate small-scale scalar_r2."""
    torch.manual_seed(106)
    with pytest.raises(ValueError, match="vocab mismatch"):
        precompute_hidden_kl_ref(torch.randn(4, 16), torch.randn(12, 8))
    with pytest.raises(ValueError, match="vocab mismatch"):
        precompute_hidden_kl_ref_from_hidden(torch.randn(4, 8), torch.randn(16, 8), cand_reads=torch.randn(12, 8))

    # vocab == 0
    lse0 = precompute_lse(torch.empty(2, 3, 0))
    assert lse0.shape == (2, 3, 1)
    kv0 = kl_vec(torch.empty(2, 0), torch.empty(2, 0))
    assert kv0.shape == (2,)
    ent0, exp0 = precompute_hidden_kl_ref(torch.empty(2, 0), torch.empty(0, 4))
    assert ent0.shape == (2,) and exp0.shape == (2, 4)

    # Small-scale signal: ref = 1e-7 * x, pred = 3 * ref -> true R^2 = -3.0 (not 1.0!)
    x = torch.linspace(-1.0, 1.0, 20, dtype=torch.float64)
    ref = 1e-7 * x
    pred = 3.0 * ref
    assert scalar_r2(ref, pred) == pytest.approx(-3.0, abs=1e-6)


def test_ica_nonfinite_raises_and_inplace_tanh_parity() -> None:
    """fastica / fastica_batched reject non-finite inputs and preserve single/batched parity."""
    torch.manual_seed(107)
    bad = torch.randn(50, 4)
    bad[3, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        fastica(bad, seed=0)
    good = torch.randn(50, 4)
    with pytest.raises(ValueError, match="non-finite"):
        fastica_batched([good, bad], [0, 1])

    # Single vs batched parity on whitened non-Gaussian sources
    def _whitened_laplace(seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        s = torch.randn(400, 4, generator=g).pow(3)
        s = s - s.mean(dim=0, keepdim=True)
        cov = (s.T @ s) / 400.0
        ev, U = torch.linalg.eigh(cov)
        return (s @ U) * ev.rsqrt()

    Z0 = _whitened_laplace(51)
    Z1 = _whitened_laplace(52)
    r0_s, it0_s = fastica(Z0, seed=5)
    r1_s, it1_s = fastica(Z1, seed=9)
    res_b = fastica_batched([Z0, Z1], [5, 9])
    assert it0_s == res_b[0][1] and it1_s == res_b[1][1]
    assert torch.allclose(r0_s, res_b[0][0], atol=1e-5)
    assert torch.allclose(r1_s, res_b[1][0], atol=1e-5)


def test_metric_probed_warning_on_cache_hit_and_bf16_cpu_gemm() -> None:
    """s_write_batch emits is_probed warning on cache hit too; CPU BF16 vocab matmul preserves dtype."""
    torch.manual_seed(108)
    d, V = 16, 64
    eye = torch.eye(d).unsqueeze(0)
    z = torch.zeros(1, d, d)
    lenses = RSLenses(
        S_mid=eye,
        S_out=eye,
        R_mid=eye,
        R_out=eye,
        cov_in=eye,
        cov_mid=eye,
        HR_mid_out=z,
        HR_mid_in=z,
        HR_out_out=z,
        HR_out_in=z,
        HS_mid_out=z,
        HS_mid_in=z,
        HS_out_out=z,
        HS_out_in=z,
        basis=torch.eye(d),
        is_probed=True,
    )
    assert lenses.is_probed
    W_E = torch.randn(V, d, dtype=torch.bfloat16) * 0.2
    w = torch.randn(4, d)

    with warnings.catch_warnings(record=True) as w1:
        warnings.simplefilter("always")
        out1 = lenses.s_write_batch(0, "out", w, W_E)
    assert len(w1) == 1
    assert out1.dtype == torch.bfloat16

    # Second call hits _last_sw cache and MUST still emit the is_probed warning
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        out2 = lenses.s_write_batch(0, "out", w, W_E)
    assert len(w2) == 1
    assert torch.allclose(out1.float(), out2.float(), atol=1e-5)

    # _eigvalsh_fast bit-identical on d >= 512 CPU
    A = torch.randn(512, 512, dtype=torch.float64)
    M = 0.5 * (A + A.T)
    assert torch.allclose(_eigvalsh_fast(M), torch.linalg.eigvalsh(M), atol=1e-12, rtol=1e-12)


def test_hessian_n1_kernel_bank_and_transport_guards() -> None:
    """KernelBank handles N=1, _s_lens_sweep_body rejects bad source, _slice_staged_kernel keeps FP64."""
    bank = KernelBank()
    bank.put_gram(("in", 0), torch.ones(1, 1))
    bank.prepare()
    K = bank[("in", 0)]
    assert K is not None and torch.isfinite(K).all() and float(K.abs().max().item()) == 0.0

    # _slice_staged_kernel preserves float64
    W64 = torch.eye(8, dtype=torch.float64)
    W_sub = _slice_staged_kernel(W64, torch.tensor([0, 2, 4, 6]), None, 8, 4)
    assert W_sub.dtype == torch.float64

    # _check_doc_mps_zeros zero-temp check catches all-zero direction
    bad = torch.ones(2, 4, 4)
    bad[1, 2, :] = 0.0
    with pytest.raises(AsyncZeroRowsError):
        _check_doc_mps_zeros({"out": bad}, torch.device("mps"), dim_batch=4, expect_nonzero=True, sweep_dim=-1)

    # s_lens_doc rejects out-of-range source & input_reads_doc works with small dim_batch
    torch.manual_seed(109)
    d, f = 12, 16
    blk = BlockSpec(
        layer_idx=0,
        mixer=AttentionSpec(
            wo=torch.randn(d, d) * 0.2,
            wq=torch.randn(d, d) * 0.2,
            wk=torch.randn(d, d) * 0.2,
            wv=torch.randn(d, d) * 0.2,
            n_heads=3,
            n_kv_heads=3,
            head_dim=4,
            scaling=0.5,
        ),
        mlp=DenseMLPSpec(wg=torch.randn(f, d) * 0.2, wu=torch.randn(f, d) * 0.2, wd=torch.randn(d, f) * 0.2, act_name="silu"),
        n1=NormSpec(weight=torch.ones(d)),
        n2=NormSpec(weight=torch.ones(d)),
    )
    spec = StackSpec(blocks=(blk,), d_model=d, embed_weight=torch.randn(16, d))
    ids = torch.tensor([1, 2, 3, 4, 5])
    acc = Accumulator({"mid": 1, "out": 1}, d)
    with pytest.raises(ValueError, match="source layer"):
        s_lens_doc(spec, ids, acc, 0, source=1, skip_first=0, drop_last=False)
    with pytest.raises(ValueError, match="source layer"):
        s_lens_doc(spec, ids, acc, 0, source=-1, skip_first=0, drop_last=False)

    covs = torch.randn(5, d)
    r_full = input_reads_doc(spec, ids, covs, [0] * 5, dim_batch=16, skip_first=0, drop_last=False)
    r_chunk = input_reads_doc(spec, ids, covs, [0] * 5, dim_batch=2, skip_first=0, drop_last=False)
    assert torch.allclose(r_full, r_chunk, atol=1e-5, rtol=1e-5)


def test_fast_topk_exact_parity_and_batched_eigh_fast() -> None:
    """2-stage tiled _fast_topk is bit-exact across ties, +/-inf, non-divisible V; _eigh_fast matches torch.linalg.eigh."""
    torch.manual_seed(201)
    for V in (1025, 5025):
        x = torch.randn(8, V)
        x[1, :50] = 3.5  # heavy ties
        x[2, 17] = float("inf")
        x[2, 999] = float("-inf")
        for largest in (True, False):
            v_fast, i_fast = _fast_topk(x, 10, largest=largest)
            ref = x.topk(10, dim=1, largest=largest)
            assert torch.equal(v_fast, ref.values)
            assert torch.equal(x.gather(1, i_fast), ref.values)

    # Threaded batched CPU _eigh_fast & _eigvalsh_fast
    A = torch.randn(6, 64, 64, dtype=torch.float64)
    M = 0.5 * (A + A.mT)
    ev_f, U_f = _eigh_fast(M)
    ev_r, U_r = torch.linalg.eigh(M)
    assert torch.allclose(ev_f, ev_r, atol=1e-12)
    assert torch.allclose((U_f * ev_f.unsqueeze(-2)) @ U_f.mT, (U_r * ev_r.unsqueeze(-2)) @ U_r.mT, atol=1e-11)
    assert torch.allclose(_eigvalsh_fast(M), ev_r, atol=1e-12)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_mps_softcap_chan_variance_and_mps_ica_whiten() -> None:
    """MPS layer_reads(..., softcap=...) avoids FP32 variance cancellation; MPS fit_heads matches CPU."""
    torch.manual_seed(202)
    V, d, n = 64, 16, 1024
    base_v = torch.randn(d, 1)
    vecs = base_v.expand(d, n) + 1e-4 * torch.randn(d, n)
    unembed = torch.randn(V, d) * 5.0
    r_cpu = layer_reads(vecs, unembed, softcap=30.0, chunk=256)
    r_mps = layer_reads(vecs.to("mps"), unembed.to("mps"), softcap=30.0, chunk=256)
    assert torch.allclose(r_mps["z"][1], r_cpu["z"][1], atol=5e-2, rtol=5e-2)

    # MPS fit_heads (on-device Chan cov + batched whole_moments)
    N, H, hd = 400, 3, 6
    s = torch.randn(N, H, hd).pow(3)
    mix = torch.randn(H, hd, hd) * 0.5 + torch.eye(hd)
    X = torch.einsum("nhi,hij->nhj", s, mix)
    parity = torch.arange(N) % 2
    res_cpu = fit_heads(X, parity, device="cpu", max_iter=200)
    res_mps = fit_heads(X.to("mps"), parity.to("mps"), device="mps", max_iter=200)
    for g in range(H):
        assert res_cpu[g]["rank"] == res_mps[g]["rank"] == hd
        assert torch.allclose(res_mps[g]["kurtosis"], res_cpu[g]["kurtosis"], atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_mps_whiten_pca_does_not_mutate_caller_input() -> None:
    """whiten_pca and H=1 fit_heads on MPS must not mutate the caller's X tensor in place."""
    from rslens.ica import whiten_pca

    torch.manual_seed(203)
    X = (torch.randn(128, 8) + 2.5).to("mps")
    X_orig = X.clone()
    _ = whiten_pca(X)
    assert torch.equal(X, X_orig)

    X3 = (torch.randn(128, 1, 6) + 1.5).to("mps")
    X3_orig = X3.clone()
    parity = (torch.arange(128) % 2).to("mps")
    _ = fit_heads(X3, parity, device="mps", max_iter=50)
    assert torch.equal(X3, X3_orig)


def test_inference_mode_version_caches_succeed() -> None:
    """_reads_f32_cached, RSLenses._w_cache_key, _fp8_rmax, and _fp8_scale work inside torch.inference_mode()."""
    from relp.layers.compose import _fp8_scale
    from rslens.kl import hidden_lse
    from rslens.transport import _fp8_rmax

    torch.manual_seed(204)
    L, d, V = 2, 8, 16
    eye = torch.eye(d).expand(L, d, d).clone()
    eye_in = torch.eye(d).expand(L + 1, d, d).clone()
    lenses = RSLenses(
        S_mid=eye,
        S_out=eye,
        R_mid=eye,
        R_out=eye,
        cov_in=eye_in,
        cov_mid=eye,
        HR_mid_out=eye * 0.1,
        HR_mid_in=eye * 0.1,
        HR_out_out=eye * 0.1,
        HR_out_in=eye * 0.1,
        HS_mid_out=eye * 0.1,
        HS_mid_in=eye * 0.1,
        HS_out_out=eye * 0.1,
        HS_out_in=eye * 0.1,
    )
    with torch.inference_mode():
        W_E = torch.randn(V, d, dtype=torch.bfloat16)
        W_U = torch.randn(V, d, dtype=torch.bfloat16)
        h = torch.randn(4, d)
        w = torch.randn(3, d)
        lse = hidden_lse(h, W_U)
        sw = lenses.s_write_batch(0, "out", w, W_E)
        rr = lenses.r_read_batch(0, "mid", w, W_U)
        r_rtr = lenses.r_read_router(None, "readout", w, W_U)
        rm = _fp8_rmax(W_U)
        sc = _fp8_scale(W_U)
    for t in (lse, sw, rr, r_rtr, rm, sc):
        assert torch.isfinite(t).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_mps_fp16_linear_stats_no_overflow_or_underflow() -> None:
    """MPS FP16 _linear_stats stays finite and accurate on outlier/tiny norms (no FP16 G overflow/underflow)."""
    from rslens.units import _linear_stats

    torch.manual_seed(205)
    V, d = 64, 16
    W = torch.randn(V, d, dtype=torch.float16)
    for n in (8, 32):  # test both n < d and n >= d branches
        vecs_hi = torch.randn(d, n)
        vecs_hi[0] = 300.0 + torch.randn(n)
        m_cpu, s_cpu = _linear_stats(vecs_hi, W.float())
        m_mps, s_mps = _linear_stats(vecs_hi.to("mps"), W.to("mps"))
        assert torch.isfinite(m_mps).all() and torch.isfinite(s_mps).all()
        assert torch.allclose(m_mps.cpu(), m_cpu, atol=5e-2, rtol=5e-2)
        assert torch.allclose(s_mps.cpu(), s_cpu, atol=5e-2, rtol=5e-2)

        vecs_lo = torch.randn(d, n) * 1e-4
        m_lo_cpu, s_lo_cpu = _linear_stats(vecs_lo, W.float())
        m_lo_mps, s_lo_mps = _linear_stats(vecs_lo.to("mps"), W.to("mps"))
        assert torch.isfinite(m_lo_mps).all() and torch.isfinite(s_lo_mps).all()
        assert torch.allclose(m_lo_mps.cpu(), m_lo_cpu, atol=1e-5, rtol=1e-2)
        assert torch.allclose(s_lo_mps.cpu(), s_lo_cpu, atol=1e-5, rtol=1e-2)


def test_fast_topk_largest_false_preserves_minima_with_nan_in_tile() -> None:
    """_fast_topk(..., largest=False) does not drop finite minima when another element in the same tile is NaN."""
    torch.manual_seed(206)
    x = torch.randn(2, 2048)
    x[0, 10] = float("nan")
    x[0, 11] = -100.0
    v_fast, i_fast = _fast_topk(x, 5, largest=False)
    ref = x.topk(5, dim=1, largest=False)
    assert torch.equal(v_fast, ref.values)
    assert torch.equal(x.gather(1, i_fast), ref.values)


def test_bar_passthrough_opens_closes_detected_by_is_bar_maps() -> None:
    """fit_rs_lenses routes passthrough BAR StackSpecs (opens/closes with None routers) through the BAR sweep."""
    from rslens.transport import fit_rs_lenses

    torch.manual_seed(207)
    d, f, V = 8, 12, 16

    def _blk(idx: int, opens: bool, closes: bool) -> BlockSpec:
        return BlockSpec(
            layer_idx=idx,
            mixer=AttentionSpec(
                wo=torch.randn(d, d) * 0.2,
                wq=torch.randn(d, d) * 0.2,
                wk=torch.randn(d, d) * 0.2,
                wv=torch.randn(d, d) * 0.2,
                n_heads=2,
                n_kv_heads=2,
                head_dim=4,
                scaling=0.5,
            ),
            mlp=DenseMLPSpec(wg=torch.randn(f, d) * 0.2, wu=torch.randn(f, d) * 0.2, wd=torch.randn(d, f) * 0.2, act_name="silu"),
            n1=NormSpec(weight=torch.ones(d)),
            n2=NormSpec(weight=torch.ones(d)),
            opens_cell=opens,
            closes_cell=closes,
        )

    spec = StackSpec(
        blocks=(_blk(0, True, False), _blk(1, False, True)),
        d_model=d,
        embed_weight=torch.randn(V, d) * 0.3,
        routing_block_size=2,
    )
    docs = [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([2, 3, 4, 5, 6])]
    lenses = fit_rs_lenses(spec, docs, skip_first=0, drop_last=False, dim_batch=8)
    assert lenses.is_bar
    assert lenses.R_attn is not None and float(lenses.R_attn.norm().item()) > 0.0
    assert float(lenses.R_out[-1].norm().item()) > 0.0


def test_inference_mode_does_not_poison_buffers_or_rslenses_caches() -> None:
    """First use inside torch.inference_mode() must not poison Sums/staging/_fp8_seed or RSLenses autograd caches."""
    from rslens.metric import Sums
    from rslens.transport import _DocOut, _fp8_seed

    torch.manual_seed(208)
    s = Sums(2, 8, device="cpu")
    with torch.inference_mode():
        s.add("in", 0, torch.randn(4, 8), 0, staged=True)
        s.flush(accumulate=True)
        _fp8_seed(None, torch.device("cpu"))
    s.add("in", 0, torch.randn(4, 8), 0, staged=True)
    s.flush(accumulate=True)
    _fp8_seed(None, torch.device("cpu"))

    if torch.backends.mps.is_available():
        acc = Accumulator({"out": 2}, 8, device="cpu")
        with torch.inference_mode():
            d1 = _DocOut(acc, {"out"}, 0, torch.device("mps"))
            d1.add("out", 0, torch.ones(8, 8, device="mps"))
            d1.commit(1.0)
        d2 = _DocOut(acc, {"out"}, 0, torch.device("mps"))
        d2.add("out", 0, torch.ones(8, 8, device="mps"))
        d2.commit(1.0)

    # RSLenses queried inside inference_mode() must still support autograd outside inference_mode().
    L, d, V = 2, 8, 16
    eye = torch.eye(d).expand(L, d, d).clone()
    eye_in = torch.eye(d).expand(L + 1, d, d).clone()
    lenses = RSLenses(
        S_mid=eye,
        S_out=eye,
        R_mid=eye,
        R_out=eye,
        cov_in=eye_in,
        cov_mid=eye,
        HR_mid_out=eye * 0.1,
        HR_mid_in=eye * 0.1,
        HR_out_out=eye * 0.1,
        HR_out_in=eye * 0.1,
        HS_mid_out=eye * 0.1,
        HS_mid_in=eye * 0.1,
        HS_out_out=eye * 0.1,
        HS_out_in=eye * 0.1,
    )
    W_E = torch.randn(V, d)
    W_U = torch.randn(V, d)
    with torch.inference_mode():
        _ = lenses.r_write(0, "out", torch.randn(d), W_U)
        _ = lenses.r_read(0, "mid", torch.randn(d), W_U)
        _ = lenses.s_read(0, "mid", torch.randn(d), W_E)
        _ = lenses.s_write(0, "out", torch.randn(d), W_E)
    for fn in (
        lambda w: lenses.r_write(0, "out", w, W_U),
        lambda w: lenses.r_read(0, "mid", w, W_U),
        lambda w: lenses.s_read(0, "mid", w, W_E),
        lambda w: lenses.s_write(0, "out", w, W_E),
    ):
        w = torch.randn(d, requires_grad=True)
        fn(w).sum().backward()
        assert w.grad is not None and torch.isfinite(w.grad).all()


def test_kl_stats_pos_mask_chunked_parity() -> None:
    """kl_stats(..., pos_mask=...) gathers per-chunk and matches masked kl_vec bit-for-bit."""
    from rslens.kl import kl_stats, precompute_lse

    torch.manual_seed(209)
    N, V = 20, 64
    ref = torch.randn(N, V)
    cand = ref + 0.1 * torch.randn(N, V)
    mask = torch.arange(N) % 3 != 0
    lse = precompute_lse(ref)
    m_full, t_full = kl_stats(ref[mask], cand[mask], ref_lse=lse[mask], pos_chunk=4)
    m_mask, t_mask = kl_stats(ref, cand, ref_lse=lse, pos_mask=mask, pos_chunk=4)
    assert abs(m_full - m_mask) < 1e-6
    assert abs(t_full - t_mask) < 1e-6


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_mps_input_with_default_cpu_device_ica_whiten_and_fit_heads() -> None:
    """fit_heads(X_mps, par) and whiten_pca(X_mps, device='cpu') safely transfer MPS -> CPU before FP64 cast."""
    from rslens.ica import whiten_pca

    torch.manual_seed(210)
    x = torch.randn(32, 2, 8, device="mps")
    par = torch.arange(32, device="mps") % 2
    res = fit_heads(x, par, max_iter=50)
    assert len(res) == 2
    w = whiten_pca(x[:, 0], device="cpu")
    assert w.Z.device.type == "cpu" and w.rank == 8


def test_metric_pack_inference_mode_and_inplace_invalidation() -> None:
    """unpack_metric/_metric_pack avoids inference-mode poisoning and invalidates on in-place mutation."""
    from rslens.metric import from_cov, unpack_metric, whiten_cov

    s2 = torch.eye(4) * 2.0
    with torch.inference_mode():
        _ = whiten_cov(torch.randn(2, 4), s2)
    c = torch.randn(2, 4, requires_grad=True)
    whiten_cov(c, s2).sum().backward()
    assert c.grad is not None and torch.isfinite(c.grad).all()

    s3, _, _ = from_cov(torch.eye(4))
    s3.mul_(4.0)
    L, L_inv = unpack_metric(s3)
    assert torch.allclose(L @ L.T, s3, atol=1e-5)
    assert torch.allclose(L_inv @ L, torch.eye(4), atol=1e-5)


def test_sums_inference_mode_mps_and_overflow_buffers_and_f64_lobe_mps() -> None:
    """Sums MPS/overflow staging buckets avoid inference-mode poisoning; mlp_read_directions accepts FP64 lobe on MPS."""
    from rslens.metric import Sums
    from rslens.units import mlp_read_directions

    torch.manual_seed(211)
    sums_ov = Sums(2, 8, device="cpu")
    xc = torch.randn(4, 8)
    with torch.inference_mode():
        sums_ov.add("in", 0, xc, half=0, staged=True)
        sums_ov.add("in", 0, xc, half=1, staged=True)
    with torch.no_grad():
        sums_ov.add("in", 0, xc, half=1, staged=True)
        sums_ov.flush(accumulate=True)

    if torch.backends.mps.is_available():
        sums_mps = Sums(2, 8, device="cpu")
        xm1 = torch.randn(4, 8, device="mps")
        xm2 = torch.randn(4, 8, device="mps")
        with torch.inference_mode():
            sums_mps.add("in", 0, xm1, half=0, staged=False)
        with torch.no_grad():
            sums_mps.add("in", 0, xm2, half=0, staged=False)
            sums_mps.flush(accumulate=True)

        blk = BlockSpec(
            layer_idx=0,
            mixer=None,
            mlp=DenseMLPSpec(
                wg=torch.randn(16, 8, device="mps"),
                wu=torch.randn(16, 8, device="mps"),
                wd=torch.randn(8, 16, device="mps"),
            ),
            n2=NormSpec(torch.ones(8, device="mps")),
        )
        res = mlp_read_directions(blk, lobe=torch.randn(32, dtype=torch.float64))
        assert res.poles.device.type == "mps" and torch.isfinite(res.poles).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_mps_bf16_linear_stats_anisotropic_no_negative_variance() -> None:
    """MPS BF16 _linear_stats preserves FP32 G accuracy on anisotropic inputs (no BF16 G negative-variance collapse)."""
    from rslens.units import _linear_stats

    torch.manual_seed(212)
    V, d, n = 512, 64, 256
    t = torch.randn(d, n)
    t[:3] *= 200.0
    W = torch.randn(V, d, dtype=torch.bfloat16)
    W[:, :3] = 0.0
    m_cpu, s_cpu = _linear_stats(t, W.float())
    m_mps, s_mps = _linear_stats(t.to("mps"), W.to("mps"))
    assert torch.allclose(m_mps.cpu(), m_cpu, atol=1e-2, rtol=1e-2)
    assert torch.allclose(s_mps.cpu(), s_cpu, atol=1e-2, rtol=1e-2)
    assert float(s_mps.min().item()) > 0.1


def test_ica_stack_or_view_zero_copy() -> None:
    """_stack_or_view_f32 returns a zero-copy view over consecutive _whiten_heads slices."""
    from rslens.ica import _stack_or_view_f32, _whiten_heads

    torch.manual_seed(213)
    X = torch.randn(64, 4, 8)
    wh = _whiten_heads(X, 1e-6, torch.device("cpu"))
    Za = _stack_or_view_f32([w.Z for w in wh])
    assert Za.shape == (4, 64, 8)
    assert Za.untyped_storage().data_ptr() == wh[0].Z.untyped_storage().data_ptr()
    assert torch.equal(Za, torch.stack([w.Z for w in wh], dim=0))







