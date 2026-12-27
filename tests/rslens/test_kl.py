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
