"""Tests for rslens.kl: full-logit vs zero-allocation hidden-state KL parity across dtypes and devices."""

from __future__ import annotations

import pytest
import torch

from rslens.kl import (
    hidden_lse,
    kl_on_off_masked,
    kl_on_off_masked_hidden,
    kl_stats,
    kl_stats_hidden,
    kl_vec,
    kl_vec_hidden,
    logsumexp_f32,
    precompute_hidden_kl_ref,
    precompute_hidden_kl_ref_from_hidden,
    precompute_lse,
    scalar_r2,
)


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float64, 1e-11),
        (torch.float32, 1e-5),
        (torch.bfloat16, 2e-2),
    ],
)
def test_hidden_kl_exact_parity_across_dtypes(dtype: torch.dtype, atol: float) -> None:
    g = torch.Generator().manual_seed(17)
    B, T, d, V = 3, 19, 12, 64
    h_ref = torch.randn(B, T, d, generator=g, dtype=torch.float64).to(dtype)
    h_cand = (h_ref.double() + 0.15 * torch.randn(B, T, d, generator=g, dtype=torch.float64)).to(dtype)
    W_U = torch.randn(V, d, generator=g, dtype=torch.float64).to(dtype)

    # Full logits computed in fp64 for fp64, else fp32 (matching hidden KL's matmul precision)
    mm_dt = torch.float64 if dtype == torch.float64 else torch.float32
    ref_logits = (h_ref.to(mm_dt) @ W_U.to(mm_dt).T).to(dtype)
    cand_logits = (h_cand.to(mm_dt) @ W_U.to(mm_dt).T).to(dtype)

    ref_lse = precompute_lse(ref_logits, chunk_size=7)
    assert ref_lse.shape == (B, T, 1)

    kv_full = kl_vec(ref_logits, cand_logits, ref_lse=ref_lse, pos_chunk=11)
    m_full, t_full = kl_stats(ref_logits, cand_logits, tail_q=0.9, ref_lse=ref_lse, pos_chunk=11)

    # Path 1: precompute_hidden_kl_ref from ref_logits
    ent1, expw1 = precompute_hidden_kl_ref(ref_logits, W_U, pos_chunk=11)
    assert ent1.shape == (B, T) and expw1.shape == (B, T, d)
    kv_h1 = kl_vec_hidden(h_cand, ent1, expw1, W_U, pos_chunk=11)
    assert torch.allclose(kv_full.float(), kv_h1.float(), atol=atol, rtol=1e-4)

    # Path 2: precompute_hidden_kl_ref_from_hidden (zero [N, V] allocation)
    ent2, expw2 = precompute_hidden_kl_ref_from_hidden(h_ref, W_U, pos_chunk=11)
    assert ent2.shape == (B, T) and expw2.shape == (B, T, d)
    c_lse = hidden_lse(h_cand, W_U, pos_chunk=11)
    m_h2, t_h2 = kl_stats_hidden(h_cand, ent2, expw2, W_U, tail_q=0.9, pos_chunk=11)
    m_h2_lse, t_h2_lse = kl_stats_hidden(h_cand, ent2, expw2, W_U, tail_q=0.9, cand_lse=c_lse)

    assert m_h2 == pytest.approx(m_full, abs=atol, rel=1e-4)
    assert t_h2 == pytest.approx(t_full, abs=atol, rel=1e-4)
    assert m_h2_lse == pytest.approx(m_h2, abs=1e-6)
    assert t_h2_lse == pytest.approx(t_h2, abs=1e-6)

    # Masked kl_stats and kl_on_off_masked parity
    mask = (torch.arange(B * T) % 3 == 0).view(B, T)
    ms_full = kl_stats(ref_logits, cand_logits, pos_mask=mask, tail_q=0.9, pos_chunk=7)
    ms_hid = kl_stats_hidden(h_cand, ent2, expw2, W_U, pos_mask=mask, tail_q=0.9, pos_chunk=7)
    assert ms_hid == pytest.approx(ms_full, abs=atol, rel=1e-4)

    oo_full = kl_on_off_masked(ref_logits, cand_logits, mask, tail_q=0.9, ref_lse=ref_lse, pos_chunk=7)
    oo_hid = kl_on_off_masked_hidden(h_cand, ent2, expw2, W_U, mask, tail_q=0.9, pos_chunk=7)
    assert oo_hid == pytest.approx(oo_full, abs=atol, rel=1e-4)


def test_hidden_kl_with_reframed_cand_reads_and_scalar_r2() -> None:
    torch.manual_seed(23)
    N, d_ref, d_cand, V = 30, 8, 6, 40
    h_ref = torch.randn(N, d_ref, dtype=torch.float64)
    W_ref = torch.randn(V, d_ref, dtype=torch.float64)
    h_cand = torch.randn(N, d_cand, dtype=torch.float64)
    W_cand = torch.randn(V, d_cand, dtype=torch.float64)

    ent, expw = precompute_hidden_kl_ref_from_hidden(h_ref, W_ref, cand_reads=W_cand, pos_chunk=8)
    assert expw.shape == (N, d_cand)
    m_h, t_h = kl_stats_hidden(h_cand, ent, expw, W_cand, tail_q=0.9, pos_chunk=8)
    m_f, t_f = kl_stats(h_ref @ W_ref.T, h_cand @ W_cand.T, tail_q=0.9, pos_chunk=8)
    assert m_h == pytest.approx(m_f, abs=1e-11)
    assert t_h == pytest.approx(t_f, abs=1e-11)

    # Zero KL on identical hidden states
    ent0, expw0 = precompute_hidden_kl_ref_from_hidden(h_ref, W_ref)
    m0, t0 = kl_stats_hidden(h_ref, ent0, expw0, W_ref)
    assert m0 == pytest.approx(0.0, abs=1e-12)
    assert t0 == pytest.approx(0.0, abs=1e-12)

    # scalar_r2 & logsumexp_f32
    y = torch.randn(50)
    assert scalar_r2(y, y) == pytest.approx(1.0, abs=1e-12)
    assert scalar_r2(y, torch.full_like(y, float(y.mean().item()))) == pytest.approx(0.0, abs=1e-6)
    mask = torch.arange(50) < 25
    assert scalar_r2(y, y, pos_mask=mask) == pytest.approx(1.0, abs=1e-12)

    lc = torch.randn(16, 32, dtype=torch.float32)
    assert torch.allclose(logsumexp_f32(lc), torch.logsumexp(lc, dim=-1), atol=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_hidden_kl_mps_parity() -> None:
    torch.manual_seed(29)
    dev = torch.device("mps")
    N, d, V = 40, 16, 64
    h_ref = torch.randn(N, d, device=dev, dtype=torch.float32)
    h_cand = h_ref + 0.1 * torch.randn(N, d, device=dev, dtype=torch.float32)
    W_U = torch.randn(V, d, device=dev, dtype=torch.float32)
    mask = torch.arange(N, device=dev) % 2 == 0

    ent, expw = precompute_hidden_kl_ref_from_hidden(h_ref, W_U, pos_chunk=16)
    oo_hid = kl_on_off_masked_hidden(h_cand, ent, expw, W_U, mask, tail_q=0.9, pos_chunk=16)
    oo_full = kl_on_off_masked(h_ref @ W_U.T, h_cand @ W_U.T, mask, tail_q=0.9, pos_chunk=16)
    assert oo_hid == pytest.approx(oo_full, abs=1e-4, rel=1e-4)
    assert scalar_r2(h_ref[:, 0], h_ref[:, 0]) == pytest.approx(1.0, abs=1e-6)


def test_all_false_pos_mask_and_empty_row_guards() -> None:
    torch.manual_seed(31)
    N, d, V = 16, 8, 32
    h_ref = torch.randn(N, d, dtype=torch.float64)
    h_cand = torch.randn(N, d, dtype=torch.float64) * 2.0
    W_U = torch.randn(V, d, dtype=torch.float64)
    ref_logits = h_ref @ W_U.T
    cand_logits = h_cand @ W_U.T
    ent, expw = precompute_hidden_kl_ref_from_hidden(h_ref, W_U)

    # Confirm unmasked metrics are strictly nontrivial so returning unmasked values would fail.
    m_unmasked, t_unmasked = kl_stats(ref_logits, cand_logits)
    assert m_unmasked > 0.1 and t_unmasked > 0.1
    y_ref = torch.randn(N, dtype=torch.float64)
    y_pred = -y_ref
    assert scalar_r2(y_ref, y_pred) < 0.0

    # All-False pos_mask MUST return (0.0, 0.0) for KL and 1.0 for scalar_r2 (NOT unmasked values!)
    false_mask = torch.zeros(N, dtype=torch.bool)
    assert kl_stats(ref_logits, cand_logits, pos_mask=false_mask) == (0.0, 0.0)
    assert kl_stats_hidden(h_cand, ent, expw, W_U, pos_mask=false_mask) == (0.0, 0.0)
    assert scalar_r2(y_ref, y_pred, pos_mask=false_mask) == 1.0

    # Empty m_rows == 0 and vocab == 0 guards
    empty_rows = torch.empty(0, V, dtype=torch.float32)
    assert logsumexp_f32(empty_rows).shape == (0,)
    empty_vocab = torch.empty(4, 0, dtype=torch.float32)
    lse_empty_v = logsumexp_f32(empty_vocab)
    assert lse_empty_v.shape == (4,) and torch.isneginf(lse_empty_v).all()
    assert kl_vec(empty_rows, empty_rows).shape == (0,)
    assert kl_vec_hidden(torch.empty(0, d), torch.empty(0), torch.empty(0, d), W_U.float()).shape == (0,)


def test_kl_nan_propagation_inf_mask_isolation_and_overflow_entropy(monkeypatch: pytest.MonkeyPatch) -> None:
    """H1 & L1 regressions: NaN must propagate, off-mask inf must not poison on-mask KL, finite diff overflow stays finite."""
    import math

    import rslens.kl as kl_mod

    # 1. NaN in cand_logits / ref_logits / cand_hidden propagates as NaN (never swallowed to 0.0)
    ref = torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.0]], dtype=torch.float32)
    cand_nan = torch.full_like(ref, float("nan"))
    m_s, t_s = kl_stats(ref, cand_nan)
    assert math.isnan(m_s) and math.isnan(t_s)

    ref_nan = torch.tensor([[float("nan"), 0.0, 1.0], [0.5, 0.5, 0.0]], dtype=torch.float32)
    kv_rnan = kl_vec(ref_nan, ref)
    assert torch.isnan(kv_rnan[0]) and torch.isfinite(kv_rnan[1])

    W_U = torch.randn(4, 3, dtype=torch.float32)
    ent_n, _ = precompute_hidden_kl_ref(torch.cat((ref_nan, torch.zeros(2, 1)), dim=-1), W_U)
    assert torch.isnan(ent_n[0]) and torch.isfinite(ent_n[1])

    h_ref = torch.randn(4, 3, dtype=torch.float32)
    ent, expw = precompute_hidden_kl_ref_from_hidden(h_ref, W_U)
    h_nan = torch.full_like(h_ref, float("nan"))
    mh, th = kl_stats_hidden(h_nan, ent, expw, W_U)
    assert math.isnan(mh) and math.isnan(th)
    oo_nan = kl_on_off_masked_hidden(h_nan, ent, expw, W_U, torch.tensor([True, True, False, False]))
    assert all(math.isnan(x) for x in oo_nan)

    # 2. Off-mask inf KL must NOT poison on-mask KL via inf * 0 = NaN
    ref2 = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    cand2 = torch.tensor([[0.0, 1.0], [0.0, float("-inf")]], dtype=torch.float32)
    mask2 = torch.tensor([True, False])
    kv2 = kl_vec(ref2, cand2)
    assert torch.isfinite(kv2[0]) and float(kv2[0].item()) > 0.4 and torch.isinf(kv2[1])
    kl_all, tail_all, kl_on, kl_off = kl_on_off_masked(ref2, cand2, mask2)
    assert math.isinf(kl_all) and math.isinf(tail_all) and math.isinf(kl_off)
    assert math.isfinite(kl_on) and kl_on == pytest.approx(float(kv2[0].item()), rel=1e-6)

    # 3. L1: Online vocab-chunked entropy when finite logits differ by > fp32 max (u = -inf)
    hc_big = torch.tensor([[2e38, 0.0]], dtype=torch.float32)
    reads_big = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    ent_c, expw_c = kl_mod._online_ref_chunk(hc_big, reads_big, None, torch.float32, v_step=2)
    assert torch.isfinite(ent_c).all() and torch.isfinite(expw_c).all()
    ent_vo, expw_vo = kl_mod._online_ref_vocab_outer(hc_big, reads_big, None, torch.float32, v_step=2, pos_step=2)
    assert torch.isfinite(ent_vo).all() and torch.isfinite(expw_vo).all()
    assert torch.allclose(ent_vo, torch.tensor([math.log(2.0)]), atol=1e-5)
    assert torch.allclose(expw_vo, torch.tensor([[1.0, 0.0]]), atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_kl_mps_cpu_fp64_cross_device_safe_to() -> None:
    """M2 regression: MPS <-> CPU FP64 cross-device calls in rslens.kl must not crash."""
    dev = torch.device("mps")
    N, d, V = 12, 8, 24
    h_mps = torch.randn(N, d, device=dev, dtype=torch.float32)
    W_cpu64 = torch.randn(V, d, dtype=torch.float64)
    W_mps = W_cpu64.float().to(dev)
    h_cpu64 = h_mps.cpu().double()

    # MPS hidden + CPU FP64 reads
    ent1, expw1 = precompute_hidden_kl_ref_from_hidden(h_mps, W_cpu64, pos_chunk=4)
    lse1 = hidden_lse(h_mps, W_cpu64, pos_chunk=4)
    kv1 = kl_vec_hidden(h_mps, ent1, expw1, W_cpu64, pos_chunk=4)
    assert torch.isfinite(ent1).all() and torch.isfinite(lse1).all() and torch.isfinite(kv1).all()

    # CPU FP64 hidden + MPS reads (and CPU FP64 ref_ent / ref_expw / cand_lse)
    ent2, expw2 = precompute_hidden_kl_ref_from_hidden(h_cpu64, W_mps, pos_chunk=4)
    lse2 = hidden_lse(h_cpu64, W_mps, pos_chunk=4)
    kv2 = kl_vec_hidden(h_cpu64, ent1, expw1, W_mps, pos_chunk=4)
    kv2_lse = kl_vec_hidden(h_cpu64, ent1, expw1, W_mps, cand_lse=lse1)
    assert torch.isfinite(ent2).all() and torch.isfinite(lse2).all() and torch.isfinite(kv2).all()
    assert torch.allclose(kv2.cpu(), kv2_lse.cpu(), atol=1e-5)

    # BF16 reads on MPS stay accurate without persistent FP32 duplication
    W_bf16 = W_mps.bfloat16()
    h_bf16 = h_mps.bfloat16()
    ent_b, expw_b = precompute_hidden_kl_ref_from_hidden(h_bf16, W_bf16)
    kv_self = kl_vec_hidden(h_bf16, ent_b, expw_b, W_bf16)
    assert float(kv_self.max().item()) <= 1e-5


def test_kl_r2_extreme_logits_online_ref_and_vocab_outer_precompute(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 M3 + Perf H4 + Perf L10 regression: finite extreme logits avoid 0*(-inf)=NaN; vocab-outer precompute_hidden_kl_ref matches exact."""
    import rslens.kl as kl_mod

    # 1. M3: finite extreme logits spanning vocab chunks where alpha underflows to 0.0 and delta*z_prev overflows to -inf
    V, d = 64, 4
    W = torch.zeros(V, d, dtype=torch.float32)
    W[:32, 0] = -1.0
    W[32:, 0] = 1.0
    W[:, 1] = torch.linspace(-1.0, 1.0, V)
    h = torch.tensor([[1e38, 1.0, 0.0, 0.0], [200.0, 0.5, 0.0, 0.0]], dtype=torch.float32)
    # Row 0: block 0 has logits ~ -1e38 (m_prev=-1e38), block 1 has +1e38 -> delta=-inf, alpha=0.0
    # Wait: keep logits finite in float32 (<= 1e37) so m_prev - safe overflows to -inf while logits are finite!
    h[0, 0] = 2e38  # 2e38 * (-1) = -2e38, 2e38 * (+1) = +2e38, difference = -4e38 -> -inf in fp32!
    ent_c, expw_c = kl_mod._online_ref_chunk(h, W, None, torch.float32, v_step=32)
    ent_vo, expw_vo = kl_mod._online_ref_vocab_outer(h, W, None, torch.float32, v_step=32, pos_step=2)
    assert torch.isfinite(ent_c).all() and torch.isfinite(expw_c).all()
    assert torch.isfinite(ent_vo).all() and torch.isfinite(expw_vo).all()
    # Exact FP64 reference on row 1 (row 0 puts all mass on v=63 since logit difference is 4e38)
    logits_ref = h.double() @ W.double().T
    ent_ref, expw_ref = precompute_hidden_kl_ref(logits_ref, W.double())
    assert torch.allclose(ent_c.double(), ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_vo.double(), ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_c.double(), expw_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_vo.double(), expw_ref, atol=1e-5, rtol=1e-5)

    # Genuine NaN in block 0 must still propagate through online_ref
    W_nan = W.clone()
    W_nan[0, 0] = float("nan")
    ent_nan, _ = kl_mod._online_ref_vocab_outer(h[1:], W_nan, None, torch.float32, v_step=32, pos_step=1)
    assert torch.isnan(ent_nan).all()

    # 2. Perf H4: precompute_hidden_kl_ref vocab-outer path matches direct path on 2D and 3D inputs (including empty)
    g = torch.Generator().manual_seed(606)
    logits_3d = torch.randn(3, 5, 40, generator=g, dtype=torch.float32)
    reads_bf16 = torch.randn(40, 8, generator=g, dtype=torch.bfloat16)
    ent_direct, expw_direct = precompute_hidden_kl_ref(logits_3d, reads_bf16, pos_chunk=4)

    monkeypatch.setattr(kl_mod, "_should_chunk_reads", lambda _r, _dt: True)
    monkeypatch.setattr(kl_mod, "_reads_vocab_chunk", lambda _d, _dt: 13)
    ent_chunked, expw_chunked = precompute_hidden_kl_ref(logits_3d, reads_bf16, pos_chunk=4)
    assert ent_chunked.shape == ent_direct.shape and expw_chunked.shape == expw_direct.shape
    assert torch.allclose(ent_chunked, ent_direct, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_chunked, expw_direct, atol=1e-5, rtol=1e-5)

    ent_empty, expw_empty = precompute_hidden_kl_ref(torch.empty(0, 40), reads_bf16)
    assert ent_empty.shape == (0,) and expw_empty.shape == (0, 8)

    # 3. MPS end-to-end extreme-logit bf16 V > 16384 check
    if torch.backends.mps.is_available():
        monkeypatch.undo()
        V_big = 20000
        W_mps_b = torch.zeros(V_big, 4, device="mps", dtype=torch.bfloat16)
        W_mps_b[:16384, 0] = -1.0
        W_mps_b[16384:, 0] = 1.0
        h_mps_b = torch.tensor([[2e38, 0.0, 0.0, 0.0]], device="mps", dtype=torch.float32)
        ent_m, expw_m = precompute_hidden_kl_ref_from_hidden(h_mps_b, W_mps_b)
        assert torch.isfinite(ent_m).all() and torch.isfinite(expw_m).all()

        # Vocab-outer precompute_hidden_kl_ref natively on MPS BF16
        lg_m = torch.randn(6, 64, device="mps", dtype=torch.float32)
        rd_m = torch.randn(64, 8, device="mps", dtype=torch.bfloat16)
        e_m, w_m = precompute_hidden_kl_ref(lg_m, rd_m, pos_chunk=2)
        e_c, w_c = precompute_hidden_kl_ref(lg_m.cpu(), rd_m.cpu().float(), pos_chunk=2)
        assert torch.allclose(e_m.cpu(), e_c, atol=1e-5, rtol=1e-5)
        assert torch.allclose(w_m.cpu(), w_c, atol=1e-5, rtol=1e-5)
