"""Tests for sprout.diagnostics (Haar orthogonal, cleanliness, QK concentration, B_h, pair credits, bGDN unroll)."""

from __future__ import annotations

import math

import pytest
import torch

from sprout.diagnostics import (
    bgdn_slot_to_ov_energy,
    bilinear_matrix_stats,
    btga_pair_credits,
    excess_kurtosis,
    participation_ratio,
    pos_energy_frac,
    qk_dot_concentration,
    random_orthogonal,
    skewness,
    unit_cleanliness,
    unroll_bgdn,
)
from sprout.gdn_ops import gdn_recurrence_sequential, gdn_recurrence_wy


def test_random_orthogonal_haar_orthogonality_and_sign_uniformity() -> None:
    gen = torch.Generator().manual_seed(1234)
    Q = random_orthogonal(12, generator=gen, dtype=torch.float64, batch_shape=(400,))
    assert Q.shape == (400, 12, 12)
    assert Q.dtype == torch.float64

    eye = torch.eye(12, dtype=torch.float64).unsqueeze(0).expand_as(Q)
    assert torch.allclose(Q.transpose(-2, -1) @ Q, eye, atol=1e-12)
    assert torch.allclose(Q @ Q.transpose(-2, -1), eye, atol=1e-12)

    # Under true Haar O(d), det(Q) is +/-1 with probability 0.5 and E[Q_{0,0}] == 0
    # (without Mezzadri's diag(R) sign correction, E[Q_{0,0}] is strongly biased positive).
    dets = torch.linalg.det(Q)
    pos_det_frac = float((dets > 0).float().mean().item())
    assert 0.35 < pos_det_frac < 0.65
    mean_q00 = float(Q[:, 0, 0].mean().item())
    assert abs(mean_q00) < 0.1


def test_distribution_primitives_and_unit_cleanliness() -> None:
    gen = torch.Generator().manual_seed(7)
    x_norm = torch.randn((20_000, 4), generator=gen, dtype=torch.float64)
    k_norm = excess_kurtosis(x_norm)
    s_norm = skewness(x_norm)
    assert torch.allclose(k_norm, torch.zeros(4, dtype=torch.float64), atol=0.15)
    assert torch.allclose(s_norm, torch.zeros(4, dtype=torch.float64), atol=0.1)

    # Dead channel yields NaN.
    x_with_dead = x_norm.clone()
    x_with_dead[:, 1] = 3.14
    k_dead = excess_kurtosis(x_with_dead)
    assert torch.isnan(k_dead[1])
    assert not torch.isnan(k_dead[0])

    # Participation ratio L2 and L1.
    one_hot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    unif = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    assert math.isclose(float(participation_ratio(one_hot, order="l2").item()), 1.0, rel_tol=1e-9)
    assert math.isclose(float(participation_ratio(unif, order="l2").item()), 4.0, rel_tol=1e-9)
    assert math.isclose(float(participation_ratio(one_hot, order="l1").item()), 1.0, rel_tol=1e-9)
    assert math.isclose(float(participation_ratio(unif, order="l1").item()), 4.0, rel_tol=1e-9)

    # Positive energy fraction.
    assert math.isclose(float(pos_energy_frac(torch.tensor([-2.0, 2.0])).item()), 0.5, rel_tol=1e-9)
    assert math.isclose(float(pos_energy_frac(torch.tensor([1.0, 3.0])).item()), 1.0, rel_tol=1e-9)

    # Sparse axis-aligned activations have much higher kurtosis than their Haar rotation.
    sparse = torch.zeros((4000, 16), dtype=torch.float64)
    idx = torch.randint(0, 16, (4000,), generator=gen)
    sparse[torch.arange(4000), idx] = 1.0
    stats_flat = unit_cleanliness(sparse, generator=torch.Generator().manual_seed(9))
    assert stats_flat["kurt_med"] > 5.0
    assert stats_flat["kurt_med"] > stats_flat["rot_kurt_med"] * 2.0
    assert stats_flat["dead_frac"] == 0.0
    assert math.isclose(stats_flat["pos_energy_frac"], 1.0, rel_tol=1e-9)

    stats_head = unit_cleanliness(
        sparse.view(4000, 2, 8), generator=torch.Generator().manual_seed(9), per_head=True
    )
    assert stats_head["kurt_med"] > stats_head["rot_kurt_med"]


def test_qk_dot_concentration_rotation_invariance_and_basis_privilege() -> None:
    gen = torch.Generator().manual_seed(42)
    B, T, H, D = 4, 6, 2, 8

    # Construct 1-hot aligned Q and K -> top1_dot == 1.0 in natural basis, much lower after rotation.
    q = torch.zeros((B, T, H, D), dtype=torch.float64)
    k = torch.zeros((B, T, H, D), dtype=torch.float64)
    q[..., 0] = 1.0
    k[..., 0] = 1.0
    res_diag = qk_dot_concentration(q, k, generator=gen)
    assert math.isclose(float(res_diag["top1_dot"]), 1.0, rel_tol=1e-9)
    assert float(res_diag["rot_top1_dot"]) < 0.7

    # Bilinear QK: verify exact score invariance under (R_q, R_k) rotation and concentration behavior.
    b_mat = torch.zeros((H, D, D), dtype=torch.float64)
    b_mat[:, 0, 1] = 2.0
    k_shift = torch.zeros((B, T, H, D), dtype=torch.float64)
    k_shift[..., 1] = 1.0
    res_bil = qk_dot_concentration(q, k_shift, qk_bilinear=b_mat, generator=gen)
    assert math.isclose(float(res_bil["top1_dot"]), 1.0, rel_tol=1e-9)
    assert float(res_bil["rot_top1_dot"]) < 0.5

    # Direct orthogonal score invariance check for general random tensors.
    qr = torch.randn((B, T, H, D), generator=gen, dtype=torch.float64)
    kr = torch.randn((B, T, 1, D), generator=gen, dtype=torch.float64)  # GQA H_kv=1
    bm = torch.randn((H, D, D), generator=gen, dtype=torch.float64)
    rq = random_orthogonal(D, generator=gen, dtype=torch.float64, batch_shape=(H,))
    rk = random_orthogonal(D, generator=gen, dtype=torch.float64, batch_shape=(H,))
    kr_exp = kr.repeat_interleave(H, dim=2)
    s_orig = torch.einsum("bthd,hde,bshe->bhts", qr, bm, kr_exp)
    s_rot = torch.einsum(
        "bthd,hde,bshe->bhts",
        torch.einsum("bthd,hdp->bthp", qr, rq),
        torch.einsum("hdp,hde,heq->hpq", rq, bm, rk),
        torch.einsum("bshe,heq->bshq", kr_exp, rk),
    )
    assert torch.allclose(s_orig, s_rot, atol=1e-11)
    # Also ensure GQA works inside qk_dot_concentration.
    res_gqa = qk_dot_concentration(qr, kr, qk_bilinear=bm, generator=gen)
    assert 0.0 < float(res_gqa["top1_dot"]) <= float(res_gqa["topk_dot"]) <= 1.0 + 1e-9


def test_bilinear_matrix_stats_exact_cases() -> None:
    D = 8
    eye = torch.eye(D, dtype=torch.float64).unsqueeze(0).expand(3, -1, -1).clone()
    st_eye = bilinear_matrix_stats(eye)
    assert math.isclose(st_eye["diag_E"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_eye["off_diag_frac"], 0.0, abs_tol=1e-12)
    assert math.isclose(st_eye["cos_to_eye"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_eye["neg_frac"], 0.0, abs_tol=1e-12)
    assert math.isclose(st_eye["neg_E"], 0.0, abs_tol=1e-12)
    assert math.isclose(st_eye["row_top1_energy"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_eye["col_top1_energy"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_eye["row_pr"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_eye["col_pr"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_eye["sv_pr"], float(D), abs_tol=1e-9)
    assert math.isclose(st_eye["eff_rank_frac"], 1.0, abs_tol=1e-9)

    neg_eye = -eye
    st_neg = bilinear_matrix_stats(neg_eye)
    assert math.isclose(st_neg["cos_to_eye"], -1.0, abs_tol=1e-12)
    assert math.isclose(st_neg["neg_E"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_neg["neg_frac"], 1.0 / D, abs_tol=1e-12)

    # Rank-1 all-ones matrix.
    ones = torch.ones((D, D), dtype=torch.float64)
    st_r1 = bilinear_matrix_stats(ones)
    assert math.isclose(st_r1["diag_E"] + st_r1["off_diag_frac"], 1.0, abs_tol=1e-12)
    assert math.isclose(st_r1["sv_pr"], 1.0, abs_tol=1e-9)
    assert math.isclose(st_r1["eff_rank_frac"], 1.0 / D, abs_tol=1e-9)
    assert math.isclose(st_r1["row_pr"], float(D), abs_tol=1e-9)


@pytest.mark.parametrize("causal", [True, False])
def test_btga_pair_credits_constant_zero_and_exact_bias_variance(causal: bool) -> None:
    gen = torch.Generator().manual_seed(99)
    B, T, H, D = 3, 7, 2, 4
    q = torch.randn((B, T, H, D), generator=gen, dtype=torch.float64)
    k = torch.randn((B, T, H, D), generator=gen, dtype=torch.float64)
    # Make key neuron j=2 strictly constant across all tokens and batches.
    k[..., 2] = 1.75
    B_h = torch.randn((H, D, D), generator=gen, dtype=torch.float64)

    logits = torch.einsum("bthi,hij,bshj->bhts", q, B_h, k) * (D**-0.5)
    if causal:
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
        logits = logits.masked_fill(mask, float("-inf"))
    A = logits.softmax(dim=-1)

    rms, signed = btga_pair_credits(q, k, A, B_h, causal=causal)
    assert rms.shape == (H, D, D)
    assert signed.shape == (H, D, D)
    # Constant key neuron j=2 must have identically zero RMS and signed credit.
    assert torch.allclose(rms[:, :, 2], torch.zeros((H, D), dtype=torch.float64), atol=1e-12)
    assert torch.allclose(signed[:, :, 2], torch.zeros((H, D), dtype=torch.float64), atol=1e-12)

    # Brute-force reference check of exact bias-variance identity E_A[(k_s - k_unif)^2].
    qf = q.permute(0, 2, 1, 3)  # [B, H, T, D]
    kf = k.permute(0, 2, 1, 3)
    if causal:
        denom = torch.arange(1, T + 1, dtype=torch.float64).view(1, 1, T, 1)
        k_unif = kf.cumsum(dim=2) / denom
    else:
        k_unif = kf.mean(dim=2, keepdim=True).expand_as(kf)

    # diff[b, h, t, s, j] = k[b, h, s, j] - k_unif[b, h, t, j]
    diff = kf[:, :, None, :, :] - k_unif[:, :, :, None, :]
    # E_A[(k - k_unif)^2] at (b, h, t, j)
    e_dev2 = (A[..., None] * diff.square()).sum(dim=3)
    ref_rms = (B_h.abs() * (D**-0.5)) * (
        torch.einsum("bhti,bhtj->hij", qf.square(), e_dev2) / (B * T)
    ).sqrt()
    e_lift = (A[..., None] * diff).sum(dim=3)
    ref_signed = (B_h * (D**-0.5)) * (torch.einsum("bhti,bhtj->hij", qf, e_lift) / (B * T))

    assert torch.allclose(rms, ref_rms, atol=1e-12)
    assert torch.allclose(signed, ref_signed, atol=1e-12)


@pytest.mark.parametrize("D_k,D_v", [(6, 6), (5, 8)])
def test_unroll_bgdn_matches_recurrence_and_slot_energy(D_k: int, D_v: int) -> None:
    gen = torch.Generator().manual_seed(31)
    B, H, T = 2, 3, 14
    q_routed = torch.randn((B, H, T, D_k), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H, T, D_k), generator=gen, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    v_act = torch.randn((B, H, T, D_v), generator=gen, dtype=torch.float64)
    decay = -torch.rand((B, H, T), generator=gen, dtype=torch.float64) * 0.3
    # Include beta > 1 (negative transition eigenvalues).
    beta = 2.0 * torch.sigmoid(torch.randn((B, H, T), generator=gen, dtype=torch.float64) + 0.5)
    g_pre = torch.randn((B, T, H, D_v), generator=gen, dtype=torch.float64)
    o_norm = torch.rand(D_v, generator=gen, dtype=torch.float64) + 0.5

    un = unroll_bgdn(q_routed, k, v_act, decay, beta, g_pre=g_pre, output_norm=o_norm)
    out_wy, _ = gdn_recurrence_wy(q_routed * (D_k**-0.5), k, v_act, decay, beta)
    out_seq, _ = gdn_recurrence_sequential(q_routed * (D_k**-0.5), k, v_act, decay.exp(), beta)

    assert torch.allclose(un.o_raw, out_wy, atol=1e-12)
    assert torch.allclose(un.o_raw, out_seq, atol=1e-12)
    # Causal upper triangle of A must be identically zero.
    upper = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
    assert (un.A[:, :, upper] == 0.0).all()

    # Exact slot decomposition identity: summing signed per-slot contributions over c reproduces o_raw.
    scale = D_k**-0.5
    slot_contrib = torch.zeros((B, H, T, D_k, D_v), dtype=torch.float64)
    for c in range(D_k):
        ku_c = un.k[:, :, :, c : c + 1] * un.u  # [B, H, T, D_v]
        acc_c = torch.matmul(un.gam, ku_c)      # [B, H, T, D_v]
        slot_contrib[:, :, :, c, :] = (un.q_routed[:, :, :, c : c + 1] * scale) * acc_c
    summed = slot_contrib.sum(dim=3).transpose(1, 2)  # [B, T, H, D_v]
    assert torch.allclose(summed, un.o_raw, atol=1e-12)

    # Raw energy matches direct per-slot RMS.
    e_raw = bgdn_slot_to_ov_energy(un, include_gate_and_norm=False, chunk_size=2)
    ref_raw = slot_contrib.square().mean(dim=(0, 2)).sqrt()
    assert e_raw.shape == (H, D_k, D_v)
    assert torch.allclose(e_raw, ref_raw, atol=1e-12)

    # Gated + output_norm energy matches direct per-slot RMS.
    g_sc = (torch.sigmoid(g_pre) * un.inv_rms_o * o_norm).permute(0, 2, 1, 3)  # [B, H, T, D_v]
    ref_gated = (slot_contrib * g_sc[:, :, :, None, :]).square().mean(dim=(0, 2)).sqrt()
    e_gated = bgdn_slot_to_ov_energy(un, include_gate_and_norm=True, chunk_size=3)
    assert torch.allclose(e_gated, ref_gated, atol=1e-12)


def test_qk_dot_concentration_bilinear_chunking_parity() -> None:
    gen_data = torch.Generator().manual_seed(77)
    B, T, H, D = 3, 7, 2, 6
    q = torch.randn((B, T, H, D), generator=gen_data, dtype=torch.float64)
    k = torch.randn((B, T, H, D), generator=gen_data, dtype=torch.float64)
    bm = torch.randn((H, D, D), generator=gen_data, dtype=torch.float64)

    res_auto = qk_dot_concentration(
        q, k, qk_bilinear=bm, generator=torch.Generator().manual_seed(123), chunk_size=None
    )
    res_c1 = qk_dot_concentration(
        q, k, qk_bilinear=bm, generator=torch.Generator().manual_seed(123), chunk_size=1
    )
    res_c3 = qk_dot_concentration(
        q, k, qk_bilinear=bm, generator=torch.Generator().manual_seed(123), chunk_size=3
    )
    for key in ("top1_dot", "topk_dot", "rot_top1_dot", "rot_topk_dot"):
        assert math.isclose(float(res_auto[key]), float(res_c1[key]), rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(res_auto[key]), float(res_c3[key]), rel_tol=1e-12, abs_tol=1e-12)

    # Brute-force unchunked 5D reference check for top1_dot and topk_dot.
    k_take = int(res_auto["top_k"])
    t1_ref: list[float] = []
    tk_ref: list[float] = []
    for hi in range(H):
        prod = (
            q[:, :, None, hi, :, None]
            * bm[None, None, None, hi, :, :]
            * k[:, None, :, hi, None, :]
        ).abs().flatten(-2)
        denom = prod.sum(dim=-1).clamp_min(1e-12)
        t1_ref.append(float((prod.max(dim=-1).values / denom).mean().item()))
        tk_ref.append(float((prod.topk(k_take, dim=-1).values.sum(dim=-1) / denom).mean().item()))
    assert math.isclose(float(res_c1["top1_dot"]), sum(t1_ref) / H, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(res_c1["topk_dot"]), sum(tk_ref) / H, rel_tol=1e-12, abs_tol=1e-12)


def test_random_orthogonal_rejects_mps_float64() -> None:
    with pytest.raises(ValueError, match="float64"):
        random_orthogonal(4, device="mps", dtype=torch.float64)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_random_orthogonal_mps_fp32_and_mps_generator() -> None:
    dev = torch.device("mps")
    gen = torch.Generator(device=dev).manual_seed(42)
    Q = random_orthogonal(8, generator=gen, dtype=torch.float32, device=dev, batch_shape=(4,))
    assert Q.device.type == "mps"
    assert Q.dtype == torch.float32
    assert Q.shape == (4, 8, 8)
    eye = torch.eye(8, dtype=torch.float32).unsqueeze(0).expand(4, -1, -1)
    q_cpu = Q.cpu()
    assert torch.allclose(q_cpu.transpose(-2, -1) @ q_cpu, eye, atol=1e-5)
    assert torch.allclose(q_cpu @ q_cpu.transpose(-2, -1), eye, atol=1e-5)


def test_qk_dot_concentration_diagonal_chunking_parity_and_device_accum() -> None:
    from sprout.diagnostics import _bilinear_concentration_head, _diagonal_concentration_head

    gen_data = torch.Generator().manual_seed(88)
    B, T, H, D = 3, 9, 2, 6
    q = torch.randn((B, T, H, D), generator=gen_data, dtype=torch.float64)
    k = torch.randn((B, T, H, D), generator=gen_data, dtype=torch.float64)

    res_auto = qk_dot_concentration(
        q, k, qk_bilinear=None, generator=torch.Generator().manual_seed(321), top_k=4, chunk_size=None
    )
    res_c1 = qk_dot_concentration(
        q, k, qk_bilinear=None, generator=torch.Generator().manual_seed(321), top_k=4, chunk_size=1
    )
    res_c3 = qk_dot_concentration(
        q, k, qk_bilinear=None, generator=torch.Generator().manual_seed(321), top_k=4, chunk_size=3
    )
    for key in ("top1_dot", "topk_dot", "rot_top1_dot", "rot_topk_dot"):
        assert math.isclose(float(res_auto[key]), float(res_c1[key]), rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(res_auto[key]), float(res_c3[key]), rel_tol=1e-12, abs_tol=1e-12)

    # Brute-force unchunked 5D reference check.
    prod = (q.permute(0, 2, 1, 3).unsqueeze(3) * k.permute(0, 2, 1, 3).unsqueeze(2)).abs()
    denom = prod.sum(dim=-1).clamp_min(1e-12)
    ref_top1 = float((prod.max(dim=-1).values / denom).mean().item())
    ref_topk = float((prod.topk(4, dim=-1).values.sum(dim=-1) / denom).mean().item())
    assert math.isclose(float(res_c1["top1_dot"]), ref_top1, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(res_c1["topk_dot"]), ref_topk, rel_tol=1e-12, abs_tol=1e-12)

    # Head helpers return 0-D device tensors (no per-chunk .item() syncs).
    t1_d, tk_d = _diagonal_concentration_head(q[:, :, 0, :], k[:, :, 0, :], 4, chunk_size=2)
    assert isinstance(t1_d, torch.Tensor) and t1_d.ndim == 0
    assert isinstance(tk_d, torch.Tensor) and tk_d.ndim == 0
    bm = torch.randn((D, D), generator=gen_data, dtype=torch.float64)
    t1_b, tk_b = _bilinear_concentration_head(q[:, :, 0, :], k[:, :, 0, :], bm, 4, chunk_size=2)
    assert isinstance(t1_b, torch.Tensor) and t1_b.ndim == 0
    assert isinstance(tk_b, torch.Tensor) and tk_b.ndim == 0


@pytest.mark.parametrize("shape", [(2, 0, 3, 4), (0, 5, 3, 4)])
@pytest.mark.parametrize("use_bilinear", [False, True])
@pytest.mark.parametrize("chunk_size", [None, 2])
def test_qk_dot_concentration_empty_inputs_no_crash(
    shape: tuple[int, int, int, int],
    use_bilinear: bool,
    chunk_size: int | None,
) -> None:
    B, T, H, D = shape
    q = torch.empty((B, T, H, D), dtype=torch.float32)
    k = torch.empty((B, T, H, D), dtype=torch.float32)
    bm = torch.eye(D, dtype=torch.float32).unsqueeze(0).expand(H, -1, -1).clone() if use_bilinear else None

    res = qk_dot_concentration(
        q, k, qk_bilinear=bm, generator=torch.Generator().manual_seed(0), chunk_size=chunk_size
    )
    for key in ("top1_dot", "topk_dot", "rot_top1_dot", "rot_topk_dot"):
        assert res[key] == 0.0

    with pytest.raises(ValueError, match="chunk_size"):
        qk_dot_concentration(q, k, qk_bilinear=bm, chunk_size=0)


def test_bilinear_matrix_stats_zero_matrix_edge_case() -> None:
    zeros = torch.zeros((2, 8, 8), dtype=torch.float64)
    st = bilinear_matrix_stats(zeros)
    for key, val in st.items():
        assert math.isfinite(val), f"{key} was not finite: {val}"
        assert val == 0.0, f"Expected 0.0 for all-zero matrix on {key}, got {val}"

    mixed = torch.stack((torch.eye(8, dtype=torch.float64), torch.zeros((8, 8), dtype=torch.float64)))
    st_mix = bilinear_matrix_stats(mixed)
    assert math.isclose(st_mix["diag_E"], 0.5, abs_tol=1e-12)
    assert math.isclose(st_mix["off_diag_frac"], 0.0, abs_tol=1e-12)
    assert math.isclose(st_mix["eff_rank_frac"], 0.5, abs_tol=1e-9)


@pytest.mark.parametrize("top_k", [1, 3, 10])
def test_bilinear_concentration_algebraic_matches_brute_force_various_k(top_k: int) -> None:
    gen = torch.Generator().manual_seed(404 + top_k)
    B, T, H, H_kv, D = 2, 6, 4, 2, 6
    q = torch.randn((B, T, H, D), generator=gen, dtype=torch.float64)
    k = torch.randn((B, T, H_kv, D), generator=gen, dtype=torch.float64)
    bm = torch.randn((H, D, D), generator=gen, dtype=torch.float64)

    res = qk_dot_concentration(
        q, k, qk_bilinear=bm, top_k=top_k, generator=torch.Generator().manual_seed(9)
    )
    k_exp = k.repeat_interleave(H // H_kv, dim=2)
    t1_ref: list[float] = []
    tk_ref: list[float] = []
    for hi in range(H):
        prod = (
            q[:, :, None, hi, :, None]
            * bm[None, None, None, hi, :, :]
            * k_exp[:, None, :, hi, None, :]
        ).abs().flatten(-2)
        denom = prod.sum(dim=-1).clamp_min(1e-12)
        t1_ref.append(float((prod.max(dim=-1).values / denom).mean().item()))
        tk_ref.append(float((prod.topk(top_k, dim=-1).values.sum(dim=-1) / denom).mean().item()))

    assert math.isclose(float(res["top1_dot"]), sum(t1_ref) / H, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(res["topk_dot"]), sum(tk_ref) / H, rel_tol=1e-12, abs_tol=1e-12)


def test_participation_ratio_and_bilinear_matrix_stats_scale_invariance() -> None:
    # Strict scale invariance across tiny and huge magnitudes while preserving exact 0.0 on zeros.
    base = torch.ones(8, dtype=torch.float64)
    for scale in (1e-12, 1e-7, 1e-4, 1.0, 1e8):
        assert math.isclose(
            float(participation_ratio(scale * base, order="l2").item()), 8.0, rel_tol=1e-12
        )
        assert math.isclose(
            float(participation_ratio(scale * base, order="l1").item()), 8.0, rel_tol=1e-12
        )

    mixed_rows = torch.stack((torch.zeros(8, dtype=torch.float64), 1e-6 * base, base))
    pr_l2 = participation_ratio(mixed_rows, dim=-1, order="l2")
    pr_l1 = participation_ratio(mixed_rows, dim=-1, order="l1")
    assert pr_l2[0].item() == 0.0 and pr_l1[0].item() == 0.0
    assert math.isclose(pr_l2[1].item(), 8.0, rel_tol=1e-12)
    assert math.isclose(pr_l2[2].item(), 8.0, rel_tol=1e-12)
    assert math.isclose(pr_l1[1].item(), 8.0, rel_tol=1e-12)
    assert math.isclose(pr_l1[2].item(), 8.0, rel_tol=1e-12)

    # bilinear_matrix_stats is strictly scale-invariant on small matrices & mixed-magnitude rows.
    eye = torch.eye(8, dtype=torch.float64)
    st_unit = bilinear_matrix_stats(eye)
    st_small = bilinear_matrix_stats(1e-4 * eye)
    st_tiny = bilinear_matrix_stats(1e-12 * eye)
    for key, val in st_unit.items():
        assert math.isclose(st_small[key], val, rel_tol=1e-12, abs_tol=1e-12), key
        assert math.isclose(st_tiny[key], val, rel_tol=1e-12, abs_tol=1e-12), key

    # Row-wise scale invariance when one row is 1.0 and another is 1e-6.
    asym = torch.diag(torch.tensor([1.0, 1e-6, 1e-6, 1e-6], dtype=torch.float64))
    st_asym = bilinear_matrix_stats(asym)
    assert math.isclose(st_asym["row_pr"], 1.0, rel_tol=1e-12)
    assert math.isclose(st_asym["col_pr"], 1.0, rel_tol=1e-12)
    assert math.isclose(st_asym["row_top1_energy"], 1.0, rel_tol=1e-12)
    assert math.isclose(st_asym["col_top1_energy"], 1.0, rel_tol=1e-12)


def test_bgdn_slot_to_ov_energy_long_t_chunking_and_unroll_parity() -> None:
    torch.manual_seed(408)
    B, H_k, H_v, T, D_k, D_v = 2, 2, 4, 150, 8, 12
    q_routed = torch.randn((B, H_k, T, D_k), dtype=torch.float64)
    k = torch.randn((B, H_k, T, D_k), dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    v_act = torch.randn((B, H_v, T, D_v), dtype=torch.float64)
    decay = -torch.rand((B, H_v, T), dtype=torch.float64) * 0.25
    beta = torch.rand((B, H_v, T), dtype=torch.float64) * 1.4
    g_pre = torch.randn((B, T, H_v, D_v), dtype=torch.float64)
    o_norm = torch.rand((D_v,), dtype=torch.float64) + 0.5

    un = unroll_bgdn(q_routed, k, v_act, decay, beta, g_pre=g_pre, output_norm=o_norm)

    # Verify triangular-solve unroll_bgdn matches exact sequential recurrence at T = 150.
    from sprout.gdn_ops import gdn_recurrence_sequential

    o_seq, _ = gdn_recurrence_sequential(
        q_routed, k, v_act, decay.exp(), beta, scale=D_k**-0.5
    )
    assert torch.allclose(un.o_raw, o_seq, atol=1e-10, rtol=1e-10)

    # Verify T-chunked bgdn_slot_to_ov_energy matches full T x T matmul reference (ungated & gated).
    k_rep = k.repeat_interleave(H_v // H_k, dim=1)
    q_rep = (q_routed * (D_k**-0.5)).repeat_interleave(H_v // H_k, dim=1)
    g_sc = (torch.sigmoid(g_pre) * un.inv_rms_o * o_norm).permute(0, 2, 1, 3)

    for gated in (False, True):
        e_chunked = bgdn_slot_to_ov_energy(un, include_gate_and_norm=gated, chunk_size=3)
        e_ref = torch.zeros((H_v, D_k, D_v), dtype=torch.float64)
        for c in range(D_k):
            ku = k_rep[:, :, :, c, None] * un.u
            acc = torch.matmul(un.gam, ku)
            contrib = q_rep[:, :, :, c, None] * acc
            if gated:
                contrib = contrib * g_sc
            e_ref[:, c, :] = contrib.square().mean(dim=(0, 2)).sqrt()
        assert torch.allclose(e_chunked, e_ref, atol=1e-11, rtol=1e-11)


def test_qk_dot_concentration_batched_b_parity_and_topk_zero() -> None:
    torch.manual_seed(409)
    B, T, H, D = 12, 8, 2, 6
    q = torch.randn((B, T, H, D), dtype=torch.float64)
    k = torch.randn((B, T, H, D), dtype=torch.float64)
    bm = torch.randn((H, D, D), dtype=torch.float64)

    for bmat in (None, bm):
        res_batched = qk_dot_concentration(
            q, k, qk_bilinear=bmat, top_k=3, generator=torch.Generator().manual_seed(17)
        )
        t1_sum = 0.0
        tk_sum = 0.0
        for bi in range(B):
            r_bi = qk_dot_concentration(
                q[bi : bi + 1],
                k[bi : bi + 1],
                qk_bilinear=bmat,
                top_k=3,
                generator=torch.Generator().manual_seed(17),
            )
            t1_sum += float(r_bi["top1_dot"])
            tk_sum += float(r_bi["topk_dot"])
        assert math.isclose(float(res_batched["top1_dot"]), t1_sum / B, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(float(res_batched["topk_dot"]), tk_sum / B, rel_tol=1e-12, abs_tol=1e-12)

        res_k0 = qk_dot_concentration(
            q[:2], k[:2], qk_bilinear=bmat, top_k=0, generator=torch.Generator().manual_seed(17)
        )
        assert res_k0["topk_dot"] == 0.0
        assert float(res_k0["top1_dot"]) > 0.0


def test_pos_energy_frac_scale_invariance_and_edges() -> None:
    # Extreme tiny and huge FP32 magnitudes stay strictly scale-invariant (no eps underflow or inf/inf NaN).
    for scale in (1e-30, 1e-10, 1.0, 1e20):
        pos = torch.full((10,), scale, dtype=torch.float32)
        neg = torch.full((10,), -scale, dtype=torch.float32)
        mixed = torch.tensor([-1.0, 3.0], dtype=torch.float32) * scale
        assert math.isclose(float(pos_energy_frac(pos).item()), 1.0, rel_tol=1e-6)
        assert float(pos_energy_frac(neg).item()) == 0.0
        assert math.isclose(float(pos_energy_frac(mixed).item()), 0.9, rel_tol=1e-6)

    # All-zero inputs return 0.0 cleanly, both scalar and per-dim.
    zeros = torch.zeros((3, 4), dtype=torch.float32)
    assert float(pos_energy_frac(zeros).item()) == 0.0
    assert torch.equal(pos_energy_frac(zeros, dim=-1), torch.zeros(3, dtype=torch.float32))

    # Multi-axis dim tuple with mixed-magnitude rows (including an all-zero slice).
    x = torch.tensor(
        [
            [[1e-20, -1e-20], [1e-20, 1e-20]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[-1e20, 3e20], [0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    out = pos_energy_frac(x, dim=(1, 2))
    assert out.shape == (3,)
    assert torch.allclose(out, torch.tensor([0.75, 0.0, 0.9], dtype=torch.float32), atol=1e-6)

    # Empty tensors and zero-sized reduced/unreduced dims return zero tensors of matching shape.
    assert float(pos_energy_frac(torch.empty(0, dtype=torch.float32)).item()) == 0.0
    assert torch.equal(
        pos_energy_frac(torch.empty((3, 0), dtype=torch.float32), dim=-1),
        torch.zeros((3,), dtype=torch.float32),
    )
    assert pos_energy_frac(torch.empty((0, 4), dtype=torch.float32), dim=-1).shape == (0,)


def test_diagnostics_whole_sprout_audit_r1_fixes() -> None:
    from sprout import (
        bkda_slot_to_ov_energy,
        gdn_recurrence_sequential,
        kda_recurrence_sequential,
        unroll_bkda,
    )

    torch.manual_seed(404)
    # 1. Autocast safety for unroll_bgdn, bgdn_slot_to_ov_energy, and btga_pair_credits.
    q_r = torch.randn(2, 2, 40, 6)
    k = torch.randn(2, 2, 40, 6)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn(2, 4, 40, 8)
    decay = -torch.rand(2, 4, 40) * 0.2
    beta = 2.0 * torch.sigmoid(torch.randn(2, 4, 40))

    ref = unroll_bgdn(q_r, k, v, decay, beta, scale=1.0)
    en_ref = bgdn_slot_to_ov_energy(ref, include_gate_and_norm=False)
    en_exp = bgdn_slot_to_ov_energy(ref, include_gate_and_norm=False, scale=1.0)
    assert torch.allclose(en_ref, en_exp, atol=1e-6, rtol=1e-6)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ac = unroll_bgdn(q_r, k, v, decay, beta, scale=1.0)
        en_ac = bgdn_slot_to_ov_energy(ref, include_gate_and_norm=False)
    assert ac.o_raw.dtype == torch.float32
    assert torch.allclose(ac.o_raw, ref.o_raw, atol=1e-6, rtol=1e-6)
    assert torch.allclose(en_ac, en_ref, atol=1e-6, rtol=1e-6)

    q_b = torch.randn(2, 16, 2, 6)
    k_b = torch.randn(2, 16, 2, 6)
    aw = torch.softmax(torch.randn(2, 2, 16, 16), dim=-1)
    r_ref, s_ref = btga_pair_credits(q_b, k_b, aw)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        r_ac, s_ac = btga_pair_credits(q_b, k_b, aw)
    assert torch.allclose(r_ac, r_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(s_ac, s_ref, atol=1e-6, rtol=1e-6)

    # 2. Hard-reset decays (100x -1000, single -1e8, -1e37) preserve FP32 accuracy in unroll_bgdn & unroll_bkda.
    B, H, T, D = 1, 2, 160, 4
    qh = torch.randn(B, H, T, D)
    kh = torch.randn(B, H, T, D)
    kh = kh / kh.norm(dim=-1, keepdim=True)
    vh = torch.randn(B, H, T, D)
    bh = torch.full((B, H, T), 0.5)
    for g_hard in (
        torch.cat([torch.full((B, H, 100), -1000.0), torch.full((B, H, 60), -0.01)], dim=-1),
        torch.cat(
            [torch.full((B, H, 5), -0.05), torch.full((B, H, 1), -1e8), torch.full((B, H, 154), -0.05)],
            dim=-1,
        ),
        torch.cat([torch.full((B, H, 10), -1e37), torch.full((B, H, 150), -0.05)], dim=-1),
    ):
        o_seq, _ = gdn_recurrence_sequential(qh, kh, vh, g_hard.exp(), bh, scale=D**-0.5)
        un_g = unroll_bgdn(qh, kh, vh, g_hard, bh)
        assert torch.isfinite(un_g.o_raw).all()
        assert torch.allclose(un_g.o_raw, o_seq, atol=1e-4, rtol=1e-4)

        g_kda = g_hard.unsqueeze(-1).expand(B, H, T, D).clone()
        ok_seq, _ = kda_recurrence_sequential(qh, kh, vh, g_kda.exp(), bh, scale=D**-0.5)
        un_k = unroll_bkda(qh, kh, vh, g_kda, bh)
        assert torch.isfinite(un_k.o_raw).all()
        assert torch.allclose(un_k.o_raw, ok_seq, atol=1e-4, rtol=1e-4)

    # 3. Negative chunk_size / top_k raise ValueError.
    with pytest.raises(ValueError, match="chunk_size"):
        bgdn_slot_to_ov_energy(ref, chunk_size=-1)
    un_k0 = unroll_bkda(q_r, k, v, decay.unsqueeze(-1).expand(2, 4, 40, 6), beta)
    with pytest.raises(ValueError, match="chunk_size"):
        bkda_slot_to_ov_energy(un_k0, chunk_size=0)
    with pytest.raises(ValueError, match="top_k"):
        qk_dot_concentration(q_b, k_b, top_k=-2)

    # 4. Accumulated hard resets (un.gc ~ -2e5) preserve slot_to_ov_energy precision vs FP64.
    B2, H2, T2, D2 = 1, 1, 2048, 4
    q2 = torch.randn(B2, H2, T2, D2)
    q2 = q2 / q2.norm(dim=-1, keepdim=True)
    k2 = torch.randn(B2, H2, T2, D2)
    k2 = k2 / k2.norm(dim=-1, keepdim=True)
    v2 = torch.randn(B2, H2, T2, D2)
    b2 = torch.full((B2, H2, T2), 0.5)
    g2 = torch.full((B2, H2, T2), -0.005)
    g2[:, :, :1900] = -105.0
    u32 = unroll_bgdn(q2, k2, v2, g2, b2)
    u64 = unroll_bgdn(q2.double(), k2.double(), v2.double(), g2.double(), b2.double())
    assert torch.allclose(
        bgdn_slot_to_ov_energy(u32), bgdn_slot_to_ov_energy(u64).float(), atol=1e-5, rtol=1e-5
    )
    g2k = g2.unsqueeze(-1).expand_as(q2).clone()
    uk32 = unroll_bkda(q2, k2, v2, g2k, b2)
    uk64 = unroll_bkda(q2.double(), k2.double(), v2.double(), g2k.double(), b2.double())
    assert torch.allclose(
        bkda_slot_to_ov_energy(uk32), bkda_slot_to_ov_energy(uk64).float(), atol=1e-5, rtol=1e-5
    )

    # 5. MPS hard-reset FP32 regime must not raise Undefined type Double.
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        qm = torch.randn(1, 1, 16, 4, device=dev)
        km = torch.randn(1, 1, 16, 4, device=dev)
        km = km / km.norm(dim=-1, keepdim=True)
        vm = torch.randn(1, 1, 16, 4, device=dev)
        bm = torch.full((1, 1, 16), 0.5, device=dev)
        gm = torch.full((1, 1, 16), -105.0, device=dev)
        ug_m = unroll_bgdn(qm, km, vm, gm, bm)
        uk_m = unroll_bkda(qm, km, vm, gm.unsqueeze(-1).expand_as(qm), bm)
        assert torch.isfinite(ug_m.o_raw).all() and torch.isfinite(uk_m.o_raw).all()

    # 6. Empty D_k == 0 / D == 0 guards & positive non-monotonic g > 0 stability in unroll_{bgdn,bkda}.
    u0 = unroll_bkda(
        torch.empty(1, 1, 5, 0),
        torch.empty(1, 1, 5, 0),
        torch.empty(1, 1, 5, 4),
        torch.empty(1, 1, 5, 0),
        torch.ones(1, 1, 5),
        scale=1.0,
    )
    assert bkda_slot_to_ov_energy(u0).shape == (1, 0, 4)
    st0 = bilinear_matrix_stats(torch.empty(2, 0, 0))
    assert len(st0) == 11 and all(math.isnan(v) for v in st0.values())

    g_pos = torch.zeros(1, 1, 64)
    g_pos[:, :, 0:16] = -3.0
    g_pos[:, :, 16:32] = 6.0
    g_pos[:, :, 32:64] = -3.0
    qp = torch.randn(1, 1, 64, 4) * 0.1
    kp = torch.randn(1, 1, 64, 4) * 0.1
    kp[:, :, :32] = 0.0
    vp = torch.randn(1, 1, 64, 4) * 0.1
    vp[:, :, :32] = 0.0
    bp = torch.ones(1, 1, 64)
    ug_p = unroll_bgdn(qp, kp, vp, g_pos, bp, scale=1.0)
    uk_p = unroll_bkda(qp, kp, vp, g_pos.unsqueeze(-1).expand_as(qp).clone(), bp, scale=1.0)
    assert torch.isfinite(ug_p.o_raw).all() and torch.isfinite(uk_p.o_raw).all()

    # 7. Default scale=None with D == 0 / D_k == 0 does not raise ZeroDivisionError.
    rms0, sgn0 = btga_pair_credits(
        torch.empty(1, 4, 2, 0), torch.empty(1, 4, 2, 0), torch.full((1, 2, 4, 4), 0.25)
    )
    assert rms0.shape == (2, 0, 0) and sgn0.shape == (2, 0, 0)
    ug0 = unroll_bgdn(
        torch.empty(1, 1, 4, 0),
        torch.empty(1, 1, 4, 0),
        torch.randn(1, 1, 4, 4),
        -torch.rand(1, 1, 4),
        torch.rand(1, 1, 4),
    )
    uk0 = unroll_bkda(
        torch.empty(1, 1, 4, 0),
        torch.empty(1, 1, 4, 0),
        torch.randn(1, 1, 4, 4),
        -torch.rand(1, 1, 4, 0),
        torch.rand(1, 1, 4),
    )
    assert ug0.o_raw.shape == (1, 4, 1, 4) and uk0.o_raw.shape == (1, 4, 1, 4)
