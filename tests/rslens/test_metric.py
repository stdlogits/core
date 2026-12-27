"""Tests for rslens.metric: Sums, from_cov, polar_matrix, readout_gram, read_metric_matrix, and RSLenses."""

from __future__ import annotations

import warnings

import pytest
import torch

from rslens.hessian import condition_trace_floor, psd_trace_mean
from rslens.metric import (
    COV_FLOOR,
    RSLenses,
    Sums,
    cov_norm,
    covector,
    embed_gram,
    from_cov,
    polar_matrix,
    read_metric_matrix,
    readout_gram,
    to_vector,
    unpack_metric,
    vec_norm,
    vector,
    whiten_cov,
    whiten_vec,
)


def _rand_spd(d: int, seed: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=g, dtype=dtype)
    return a @ a.T / d + 0.1 * torch.eye(d, dtype=dtype)


def _rand_orth(d: int, seed: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=dtype))
    signs = torch.where(torch.diagonal(r) >= 0.0, 1.0, -1.0)
    return q * signs.unsqueeze(0)


def test_sums_split_half_merge_and_state() -> None:
    torch.manual_seed(0)
    L, d = 3, 8
    xs_in = [torch.randn(40, d, dtype=torch.float64) for _ in range(L + 1)]
    xs_mid = [torch.randn(40, d, dtype=torch.float64) for _ in range(L)]

    full = Sums(L, d, dtype=torch.float64)
    part_a = Sums(L, d, dtype=torch.float64)
    part_b = Sums(L, d, dtype=torch.float64)

    for doc_idx, (s0, s1) in enumerate(((0, 15), (15, 25), (25, 33), (33, 40))):
        half = doc_idx % 2
        target_part = part_a if doc_idx < 2 else part_b
        for l in range(L + 1):
            full.add("in", l, xs_in[l][s0:s1], half)
            target_part.add("in", l, xs_in[l][s0:s1], half)
        for l in range(L):
            full.add("mid", l, xs_mid[l][s0:s1], half, centre=True)
            target_part.add("mid", l, xs_mid[l][s0:s1], half, centre=True)
        full.record_count(half, s1 - s0)
        target_part.record_count(half, s1 - s0)

    merged = Sums.from_state(part_a.state()).merge(Sums.from_state(part_b.state()))
    cov_full = full.cov()
    cov_merged = merged.cov()
    for p in ("in", "mid"):
        assert torch.allclose(cov_full[p], cov_merged[p], atol=1e-12, rtol=1e-12)
        assert full.split_half(p) == pytest.approx(merged.split_half(p), rel=1e-12, abs=1e-12)

    # Verify exact match to manual covariance of v = x / rms(x)
    v0 = xs_in[0] * torch.rsqrt(xs_in[0].pow(2).mean(dim=-1, keepdim=True))
    v0c = v0 - v0.mean(dim=0, keepdim=True)
    expected_cov0 = (v0c.T @ v0c) / 40.0
    assert torch.allclose(cov_full["in"][0], expected_cov0, atol=1e-12)

    # Verify LayerNorm centring on mid
    vm = xs_mid[0] - xs_mid[0].mean(dim=-1, keepdim=True)
    vm = vm * torch.rsqrt(vm.pow(2).mean(dim=-1, keepdim=True))
    vmc = vm - vm.mean(dim=0, keepdim=True)
    expected_mid0 = (vmc.T @ vmc) / 40.0
    assert torch.allclose(cov_full["mid"][0], expected_mid0, atol=1e-12)

    # Verify sigma matches sqrt(diag(cov))
    sig = full.sigma()
    assert torch.allclose(sig["in"][0], expected_cov0.diagonal().sqrt(), atol=1e-12)

    # Verify cov_callback records counts once per document
    cb_acc = Sums(L, d, dtype=torch.float64)
    cb = cb_acc.cov_callback(0)
    for l in range(L + 1):
        cb("in", l, xs_in[l][:10], False)
    for l in range(L):
        cb("mid", l, xs_mid[l][:10], True)
    assert cb_acc.n_docs == [1, 0]
    assert float(cb_acc.sums["n"][0].item()) == pytest.approx(10.0)


def test_from_cov_rescaling_covariance_and_gamma_none() -> None:
    d = 12
    cov = _rand_spd(d, seed=7)
    g = torch.Generator().manual_seed(11)
    gamma = torch.exp(torch.randn(d, generator=g, dtype=torch.float64) * 2.0)

    S, L, L_inv = from_cov(cov, gamma)
    assert torch.allclose(L @ L.T, S, atol=1e-11)
    assert torch.allclose(L_inv @ L, torch.eye(d, dtype=torch.float64), atol=1e-11)
    assert torch.allclose(L_inv.T @ L_inv, torch.linalg.inv(S), atol=1e-10)

    # Strict per-coordinate rescaling covariance: x -> K x, gamma -> K^{-1} gamma => S -> K S K
    K_diag = torch.exp(torch.randn(d, generator=g, dtype=torch.float64) * 1.5)
    cov_scaled = K_diag[:, None] * cov * K_diag[None, :]
    gamma_scaled = gamma / K_diag
    S_scaled, _, _ = from_cov(cov_scaled, gamma_scaled)
    expected = K_diag[:, None] * S * K_diag[None, :]
    assert torch.allclose(S_scaled, expected, atol=1e-10, rtol=1e-10)

    # gamma=None reduces cleanly to (cov + fl*I)^{1/2}
    S_none, L_none, _ = from_cov(cov, None, floor_frac=COV_FLOOR)
    lam, U = torch.linalg.eigh(cov)
    fl = COV_FLOOR * float(lam.mean().item())
    S_ref = (U * (lam + fl).sqrt().unsqueeze(0)) @ U.T
    assert torch.allclose(S_none, S_ref, atol=1e-12)
    assert torch.allclose(L_none @ L_none.T, S_ref, atol=1e-12)

    # Metric vector/covector helpers & unpack_metric
    c = torch.randn(5, d, generator=g, dtype=torch.float64)
    v = vector(c, S)
    assert torch.allclose(covector(v, S), c, atol=1e-10)
    assert torch.allclose(cov_norm(c, S).squeeze(-1), vec_norm(v, S).squeeze(-1), atol=1e-10)
    wc = whiten_cov(c, S)
    wv = whiten_vec(v, S)
    assert torch.allclose(wc @ wc.T, c @ S @ c.T, atol=1e-10)
    assert torch.allclose(wv @ wv.T, v @ torch.linalg.inv(S) @ v.T, atol=1e-10)

    # unpack_metric without cached pack gives identical factors up to orthogonal freedom
    S_raw = S.clone()
    L2, L2_inv = unpack_metric(S_raw)
    assert torch.allclose(L2 @ L2.T, S, atol=1e-10)
    assert torch.allclose(L2_inv @ L2, torch.eye(d, dtype=torch.float64), atol=1e-10)


def test_polar_matrix_orthogonal_invariance() -> None:
    d, V = 10, 48
    g = torch.Generator().manual_seed(21)
    K = torch.randn(d, d, generator=g, dtype=torch.float64)
    W_E = torch.randn(V, d, generator=g, dtype=torch.float64)
    gram_E = embed_gram(W_E)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    sigma_out = 0.2 * (A @ A.T) / d
    Q = _rand_orth(d, seed=22)

    P = polar_matrix(K, gram_E, sigma_out)
    assert torch.allclose(P, P.T, atol=1e-12)
    assert float(P.diagonal().mean().item()) == pytest.approx(1.0, abs=1e-12)

    # Exact formula check
    Pe = 0.5 * (K @ gram_E @ K.T + (K @ gram_E @ K.T).T)
    alpha_e = float(Pe.diagonal().sum().item()) / float(K.pow(2).sum().item())
    nu_bar = alpha_e * psd_trace_mean(sigma_out)
    kap, U = torch.linalg.eigh(Pe)
    M_ref = (U * (kap.clamp_min(0.0) + nu_bar).rsqrt().unsqueeze(0)) @ U.T
    M_ref = 0.5 * (M_ref + M_ref.T)
    M_ref = M_ref / M_ref.diagonal().mean()
    assert torch.allclose(P, M_ref, atol=1e-11, rtol=1e-11)

    # Orthogonal-frame equivariance: K -> Q K, sigma_out -> Q sigma_out Q^T => P -> Q P Q^T
    P_rot = polar_matrix(Q @ K, gram_E, Q @ sigma_out @ Q.T)
    assert torch.allclose(P_rot, Q @ P @ Q.T, atol=1e-11, rtol=1e-11)

    # Boundary zero Hessian works cleanly (no NaN)
    P_zero = polar_matrix(torch.eye(d, dtype=torch.float64), gram_E, torch.zeros(d, d, dtype=torch.float64))
    assert torch.isfinite(P_zero).all() and float(P_zero.diagonal().mean().item()) == pytest.approx(1.0, abs=1e-12)


def test_readout_gram_and_read_metric_matrix() -> None:
    V, d = 64, 10
    g = torch.Generator().manual_seed(31)
    W_U = torch.randn(V, d, generator=g, dtype=torch.float64)
    fnw = torch.rand(d, generator=g, dtype=torch.float64) + 0.5
    kept = torch.arange(V) % 2 == 0

    gram_chunked = readout_gram(W_U, kept=kept, final_norm_weight=fnw, chunk=7)
    U_kept = W_U[kept] * fnw
    U_c = U_kept - U_kept.mean(dim=0, keepdim=True)
    gram_ref = U_c.T @ U_c
    assert torch.allclose(gram_chunked, gram_ref, atol=1e-11)

    # Exact zero-floor_frac Hessian-floored read_metric_matrix identity
    cov = _rand_spd(d, seed=32)
    gamma = torch.rand(d, generator=g, dtype=torch.float64) + 0.3
    S_metric, L, _ = from_cov(cov, gamma=gamma)
    J = torch.randn(d, d, generator=g, dtype=torch.float64)
    B = torch.randn(d, d, generator=g, dtype=torch.float64)
    # Include a small negative mode to test PSD trace clamping in whitened frame
    sigma_in = 0.25 * (B @ B.T) / d - 0.01 * torch.eye(d, dtype=torch.float64)

    G = read_metric_matrix(J, S_metric, gram_ref, sigma_in)
    JL = J @ L
    Qs = 0.5 * (JL.T @ gram_ref @ JL + (JL.T @ gram_ref @ JL).T)
    alpha_u = float(Qs.diagonal().sum().item()) / float(JL.pow(2).sum().item())
    nu_bar = alpha_u * psd_trace_mean(L.T @ sigma_in @ L)
    kap, U = torch.linalg.eigh(Qs)
    kap = kap.clamp_min(0.0)
    G_raw = L @ ((U * (kap + nu_bar).rsqrt().unsqueeze(0)) @ U.T) @ L.T
    G_ref = G_raw / G_raw.diagonal().median()

    assert torch.allclose(G, G_ref, atol=1e-11, rtol=1e-11)
    assert float(G.diagonal().median().item()) == pytest.approx(1.0, abs=1e-11)

    # Strict coordinate-scale covariance: x -> D x, gamma -> D^{-1} gamma, J -> J D^{-1}, sigma_in -> D^{-1} sigma_in D^{-1}
    scale = torch.linspace(0.2, 5.0, d, dtype=torch.float64)
    cov_s = scale[:, None] * cov * scale[None, :]
    S_s, _, _ = from_cov(cov_s, gamma=gamma / scale)
    J_s = J / scale[None, :]
    sig_s = sigma_in / (scale[:, None] * scale[None, :])
    G_s = read_metric_matrix(J_s, S_s, gram_ref, sig_s)
    G_expected = scale[:, None] * G * scale[None, :]
    G_expected = G_expected / G_expected.diagonal().median()
    assert torch.allclose(G_s, G_expected, atol=1e-10, rtol=1e-10)

    # to_vector maps zero rows to zero and non-zero rows to unit Euclidean norm
    c = torch.cat((torch.zeros(1, d, dtype=torch.float64), torch.randn(3, d, generator=g, dtype=torch.float64)), dim=0)
    v = to_vector(c, G)
    assert torch.allclose(v[0], torch.zeros(d, dtype=torch.float64))
    assert torch.allclose(v[1:].norm(dim=-1), torch.ones(3, dtype=torch.float64), atol=1e-12)


def test_rslenses_site_pairing_single_vs_batched_and_probed_warning() -> None:
    L, d, V = 3, 8, 24
    g = torch.Generator().manual_seed(41)
    S_mid = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    S_out = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_mid = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_out = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_in = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_attn = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    cov_in = torch.stack([_rand_spd(d, 100 + i) for i in range(L + 1)])
    cov_mid = torch.stack([_rand_spd(d, 200 + i) for i in range(L)])
    HR_mid_out = torch.stack([0.1 * _rand_spd(d, 300 + i) for i in range(L)])
    HR_mid_in = torch.stack([0.1 * _rand_spd(d, 310 + i) for i in range(L)])
    HR_out_out = torch.stack([0.1 * _rand_spd(d, 320 + i) for i in range(L)])
    HR_out_in = torch.stack([0.1 * _rand_spd(d, 330 + i) for i in range(L)])
    HR_in_out = torch.stack([0.1 * _rand_spd(d, 340 + i) for i in range(L)])
    HR_in_in = torch.stack([0.1 * _rand_spd(d, 350 + i) for i in range(L)])
    HR_attn_out = torch.stack([0.1 * _rand_spd(d, 360 + i) for i in range(L)])
    HR_attn_in = torch.stack([0.1 * _rand_spd(d, 370 + i) for i in range(L)])
    HS_mid_out = torch.stack([0.1 * _rand_spd(d, 380 + i) for i in range(L)])
    HS_mid_in = torch.stack([0.1 * _rand_spd(d, 390 + i) for i in range(L)])
    HS_out_out = torch.stack([0.1 * _rand_spd(d, 400 + i) for i in range(L)])
    HS_out_in = torch.stack([0.1 * _rand_spd(d, 410 + i) for i in range(L)])
    gamma_in = torch.rand(L + 1, d, generator=g, dtype=torch.float64) + 0.5
    gamma_mid = torch.rand(L, d, generator=g, dtype=torch.float64) + 0.5

    lenses = RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        HR_mid_out=HR_mid_out,
        HR_mid_in=HR_mid_in,
        HR_out_out=HR_out_out,
        HR_out_in=HR_out_in,
        HS_mid_out=HS_mid_out,
        HS_mid_in=HS_mid_in,
        HS_out_out=HS_out_out,
        HS_out_in=HS_out_in,
        R_in=R_in,
        R_attn=R_attn,
        HR_in_out=HR_in_out,
        HR_in_in=HR_in_in,
        HR_attn_out=HR_attn_out,
        HR_attn_in=HR_attn_in,
        gamma_in=gamma_in,
        gamma_mid=gamma_mid,
        is_bar=True,
    )

    W_E = torch.randn(V, d, generator=g, dtype=torch.float64)
    W_U = torch.randn(V, d, generator=g, dtype=torch.float64)
    W_vecs = torch.randn(5, d, generator=g, dtype=torch.float64)

    # Single vs batched exact parity across all sites
    for l in range(L):
        for site in ("attn", "mlp", "in", "mid", "out"):
            sb = lenses.s_read_batch(l, site, W_vecs, W_E)
            for i in range(5):
                assert torch.allclose(lenses.s_read(l, site, W_vecs[i], W_E), sb[i], atol=1e-11)
            swb = lenses.s_write_batch(l, site, W_vecs, W_E)
            for i in range(5):
                assert torch.allclose(lenses.s_write(l, site, W_vecs[i], W_E), swb[i], atol=1e-11)
            rb = lenses.r_read_batch(l, site, W_vecs, W_U)
            for i in range(5):
                assert torch.allclose(lenses.r_read(l, site, W_vecs[i], W_U), rb[i], atol=1e-11)
            rwb = lenses.r_write_batch(l, site, W_vecs, W_U)
            for i in range(5):
                assert torch.allclose(lenses.r_write(l, site, W_vecs[i], W_U), rwb[i], atol=1e-11)

    # Canonical readout law checks:
    # 1. R-in: raw R_in[l] paired with cov_in[l] + gamma_in[l] + HR_in_in[l]
    l_chk = 1
    S_in_m, _, _ = from_cov(cov_in[l_chk], gamma_in[l_chk])
    gram_u = readout_gram(W_U)
    G_in_ref = read_metric_matrix(R_in[l_chk], S_in_m, gram_u, HR_in_in[l_chk])
    expected_attn_read = W_U @ (R_in[l_chk] @ (G_in_ref @ W_vecs[0]))
    assert torch.allclose(lenses.r_read(l_chk, "attn", W_vecs[0], W_U), expected_attn_read, atol=1e-11)

    # 2. R-in (mlp): raw R_mid[l] paired with cov_mid[l] + gamma_mid[l] + HR_mid_in[l]
    S_mid_m, _, _ = from_cov(cov_mid[l_chk], gamma_mid[l_chk])
    G_mid_ref = read_metric_matrix(R_mid[l_chk], S_mid_m, gram_u, HR_mid_in[l_chk])
    expected_mlp_read = W_U @ (R_mid[l_chk] @ (G_mid_ref @ W_vecs[0]))
    assert torch.allclose(lenses.r_read(l_chk, "mlp", W_vecs[0], W_U), expected_mlp_read, atol=1e-11)

    # 3. R-out: two-sided trace_floor conditioned R_attn[l] on BAR
    R_attn_cond = condition_trace_floor(R_attn[l_chk], HR_attn_out[l_chk], HR_attn_in[l_chk], sides="both", power=0.5)
    assert torch.allclose(lenses.r_write(l_chk, "attn", W_vecs[0], W_U), W_U @ (R_attn_cond @ W_vecs[0]), atol=1e-11)

    # 4. S-in: two-sided trace_floor conditioned S_mid[l]
    S_mid_cond = condition_trace_floor(S_mid[l_chk], HS_mid_out[l_chk], HS_mid_in[l_chk], sides="both", power=0.5)
    assert torch.allclose(lenses.s_read(l_chk, "mlp", W_vecs[0], W_E), W_E @ (S_mid_cond.T @ W_vecs[0]), atol=1e-11)

    # 5. S-out: raw S_out[l] with embedding-Gram polar floored by HS_out_out[l]
    gram_e = embed_gram(W_E)
    P_ref = polar_matrix(S_out[l_chk], gram_e, HS_out_out[l_chk])
    expected_s_write = W_E @ (S_out[l_chk].T @ (P_ref @ W_vecs[0]))
    assert torch.allclose(lenses.s_write(l_chk, "mlp", W_vecs[0], W_E), expected_s_write, atol=1e-11)

    # Verify BAR router projections
    q_r = W_vecs[0]
    assert torch.allclose(lenses.s_read_router(1, "attn", q_r, W_E), lenses.s_read(1, "in", q_r, W_E), atol=1e-11)
    assert torch.allclose(lenses.s_read_router(1, "mlp", q_r, W_E), lenses.s_read(1, "mid", q_r, W_E), atol=1e-11)
    assert torch.allclose(lenses.s_read_router(None, "readout", q_r, W_E), lenses.s_read(L - 1, "out", q_r, W_E), atol=1e-11)
    assert torch.allclose(lenses.r_read_router(1, "attn", q_r, W_U), lenses.r_read(1, "in", q_r, W_U), atol=1e-11)
    assert torch.allclose(lenses.r_read_router(1, "mlp", q_r, W_U), lenses.r_read(1, "mid", q_r, W_U), atol=1e-11)

    S_out_m, _, _ = from_cov(cov_in[-1], gamma_in[-1])
    G_ro_ref = read_metric_matrix(
        torch.eye(d, dtype=torch.float64), S_out_m, gram_u, torch.zeros(d, d, dtype=torch.float64)
    )
    assert torch.allclose(lenses.r_read_router(None, "readout", q_r, W_U), W_U @ (G_ro_ref @ q_r), atol=1e-11)

    # Probed lenses warn when polar() / s_write() is called
    probed = RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        HR_mid_out=HR_mid_out,
        HR_mid_in=HR_mid_in,
        HR_out_out=HR_out_out,
        HR_out_in=HR_out_in,
        HS_mid_out=HS_mid_out,
        HS_mid_in=HS_mid_in,
        HS_out_out=HS_out_out,
        HS_out_in=HS_out_in,
        is_probed=True,
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _ = probed.s_write(0, "mlp", W_vecs[0], W_E)
    assert any(issubclass(w.category, UserWarning) for w in rec)


def test_rslenses_final_norm_weight_centred_and_bounded_weakref_cache() -> None:
    import gc

    L, d, V = 2, 8, 24
    g = torch.Generator().manual_seed(77)
    S_mid = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    S_out = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_mid = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_out = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_in = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    cov_in = torch.stack([_rand_spd(d, 300 + i) for i in range(L + 1)])
    cov_mid = torch.stack([_rand_spd(d, 400 + i) for i in range(L)])
    Z = torch.zeros(L, d, d, dtype=torch.float64)
    fnw = torch.linspace(0.25, 4.0, d, dtype=torch.float64)

    lenses = RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        HR_mid_out=Z,
        HR_mid_in=Z,
        HR_out_out=Z,
        HR_out_in=Z,
        HS_mid_out=Z,
        HS_mid_in=Z,
        HS_out_out=Z,
        HS_out_in=Z,
        R_in=R_in,
        HR_in_out=Z,
        HR_in_in=Z,
        final_norm_weight=fnw,
        final_norm_centred=True,
    )

    W_U = torch.randn(V, d, generator=g, dtype=torch.float64)
    w = torch.randn(d, generator=g, dtype=torch.float64)

    # _apply_unembed must apply BOTH centring AND anisotropic final_norm_weight
    v_write = w @ R_out[0].T
    v_write_eff = (v_write - v_write.mean()) * fnw
    expected_write = v_write_eff @ W_U.T
    got_write = lenses.r_write(0, "mlp", w, W_U)
    assert torch.allclose(got_write, expected_write, atol=1e-11)
    assert not torch.allclose(got_write, v_write @ W_U.T, atol=1e-2)

    # r_read must also apply both centring and final_norm_weight matching readout_gram
    gram = readout_gram(W_U, final_norm_weight=fnw, centred=True)
    S_m, _, _ = from_cov(cov_mid[0], None)
    G_ref = read_metric_matrix(R_mid[0], S_m, gram, Z[0])
    v_read = (w @ G_ref.T) @ R_mid[0].T
    expected_read = ((v_read - v_read.mean()) * fnw) @ W_U.T
    assert torch.allclose(lenses.r_read(0, "mlp", w, W_U), expected_read, atol=1e-11)

    # r_read_router("readout") must also apply both centring and final_norm_weight
    S_ro, _, _ = from_cov(cov_in[-1], None)
    G_ro = read_metric_matrix(torch.eye(d, dtype=torch.float64), S_ro, gram, Z[0])
    v_ro = w @ G_ro.T
    expected_ro = ((v_ro - v_ro.mean()) * fnw) @ W_U.T
    assert torch.allclose(lenses.r_read_router(None, "readout", w, W_U), expected_ro, atol=1e-11)

    # Bounded LRU cache (max 4 entries) + weakref GC eviction for BOTH read_metric and polar
    kept_ws = [torch.randn(V, d, dtype=torch.float64) for _ in range(7)]
    for i in range(len(kept_ws)):
        _ = lenses.r_read(0, "mlp", w, kept_ws[i])
        _ = lenses.s_write(0, "mlp", w, kept_ws[i])
    assert len(lenses._gram_cache) <= 4
    assert len(lenses._read_metric_cache) <= 4
    assert len(lenses._polar_cache) <= 4
    kept_ws.clear()
    gc.collect()
    assert len(lenses._gram_cache) == 0
    assert len(lenses._read_metric_cache) == 0
    assert len(lenses._polar_cache) == 0


def test_square_basis_canonical_cache_aliasing_and_tiny_scale_norm(tmp_path: pytest.TempPathFactory) -> None:
    from pathlib import Path

    from rslens.bundle import load_rs_lenses, save_rs_lenses

    L, d, V = 3, 8, 24
    g = torch.Generator().manual_seed(91)
    Q = _rand_orth(d, seed=92)
    S_mid = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    S_out = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_mid = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_out = torch.randn(L, d, d, generator=g, dtype=torch.float64)
    R_in_0 = torch.randn(1, d, d, generator=g, dtype=torch.float64)
    cov_in = torch.stack([_rand_spd(d, 500 + i) for i in range(L + 1)])
    cov_mid = torch.stack([_rand_spd(d, 600 + i) for i in range(L)])
    HR_mid_out = torch.stack([0.1 * _rand_spd(d, 700 + i) for i in range(L)])
    HR_mid_in = torch.stack([0.1 * _rand_spd(d, 710 + i) for i in range(L)])
    HR_out_out = torch.stack([0.1 * _rand_spd(d, 720 + i) for i in range(L)])
    HR_out_in = torch.stack([0.1 * _rand_spd(d, 730 + i) for i in range(L)])
    HR_in_0_out = 0.1 * _rand_spd(d, 740).unsqueeze(0)
    HR_in_0_in = 0.1 * _rand_spd(d, 741).unsqueeze(0)
    HS_mid_out = torch.stack([0.1 * _rand_spd(d, 750 + i) for i in range(L)])
    HS_mid_in = torch.stack([0.1 * _rand_spd(d, 760 + i) for i in range(L)])
    HS_out_out = torch.stack([0.1 * _rand_spd(d, 770 + i) for i in range(L)])
    HS_out_in = torch.stack([0.1 * _rand_spd(d, 780 + i) for i in range(L)])

    # 1. Square [d, d] basis=Q is applied in _apply_embed and polar()
    lenses_q = RSLenses(
        S_mid=S_mid @ Q.T,
        S_out=S_out @ Q.T,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        HR_mid_out=HR_mid_out,
        HR_mid_in=HR_mid_in,
        HR_out_out=HR_out_out,
        HR_out_in=HR_out_in,
        HS_mid_out=HS_mid_out,
        HS_mid_in=Q @ HS_mid_in @ Q.T,
        HS_out_out=HS_out_out,
        HS_out_in=Q @ HS_out_in @ Q.T,
        R_in=R_in_0,
        HR_in_out=HR_in_0_out,
        HR_in_in=HR_in_0_in,
        basis=Q,
    )
    lenses_id = RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        HR_mid_out=HR_mid_out,
        HR_mid_in=HR_mid_in,
        HR_out_out=HR_out_out,
        HR_out_in=HR_out_in,
        HS_mid_out=HS_mid_out,
        HS_mid_in=HS_mid_in,
        HS_out_out=HS_out_out,
        HS_out_in=HS_out_in,
        R_in=R_in_0,
        HR_in_out=HR_in_0_out,
        HR_in_in=HR_in_0_in,
    )
    W_E = torch.randn(V, d, generator=g, dtype=torch.float64)
    W_U = torch.randn(V, d, generator=g, dtype=torch.float64)
    w = torch.randn(d, generator=g, dtype=torch.float64)
    assert torch.allclose(lenses_q.s_read(1, "mlp", w, W_E), lenses_id.s_read(1, "mlp", w, W_E), atol=1e-10)
    assert torch.allclose(lenses_q.s_write(1, "mlp", w, W_E), lenses_id.s_write(1, "mlp", w, W_E), atol=1e-10)

    # 2. Canonical cache aliasing & [1, d, d] R_in / HR_in roundtrip
    assert lenses_id.s_metric("out", 0) is lenses_id.s_metric("in", 1)
    assert lenses_id.s_conditioned("in", 1) is lenses_id.s_conditioned("out", 0)
    assert lenses_id.r_conditioned("in", 1) is lenses_id.r_conditioned("out", 0)
    assert lenses_id.read_metric("in", 1, W_U) is lenses_id.read_metric("out", 0, W_U)

    bpath = Path(str(tmp_path)) / "compact_non_bar.safetensors"
    save_rs_lenses(bpath, lenses_id)
    loaded, _ = load_rs_lenses(bpath)
    assert loaded.R_in is not None and loaded.R_in.shape == (1, d, d)
    assert loaded.HR_in_in is not None and loaded.HR_in_in.shape == (1, d, d)
    assert torch.allclose(loaded.r_read(0, "attn", w, W_U), lenses_id.r_read(0, "attn", w, W_U), atol=1e-11)
    assert torch.allclose(loaded.r_read(1, "attn", w, W_U), lenses_id.r_read(1, "attn", w, W_U), atol=1e-11)

    # 3. Tiny-scale (< 1e-12) normalization in polar_matrix and read_metric_matrix
    K_tiny = torch.randn(d, d, generator=g, dtype=torch.float64) * 1e-10
    sig_tiny = 0.1 * _rand_spd(d, 790) * 1e-20
    P_tiny = polar_matrix(K_tiny, embed_gram(W_E), sig_tiny)
    assert float(P_tiny.diagonal().mean().item()) == pytest.approx(1.0, abs=1e-10)

    S_tiny, _, _ = from_cov(cov_in[0] * 1e-18, None)
    G_tiny = read_metric_matrix(K_tiny, S_tiny, readout_gram(W_U), sig_tiny)
    assert float(G_tiny.diagonal().median().item()) == pytest.approx(1.0, abs=1e-10)


def test_round2_audit_regressions() -> None:
    """Regressions for Round-2 canonical rslens audit findings."""
    d, V = 64, 128
    g = torch.Generator().manual_seed(2021)
    W_U = torch.randn(V, d, generator=g, dtype=torch.float32)
    W_E = torch.randn(V, d, generator=g, dtype=torch.float32)
    cov = _rand_spd(d, 2022, dtype=torch.float32)
    S_m, _, _ = from_cov(cov, None)
    Z = torch.zeros(d, d, dtype=torch.float32)
    eye = torch.eye(d, dtype=torch.float32)

    # 1. Zero-noise LayerNorm (final_norm_centred=True -> exact nullspace along 1) must NOT blow up 10^6x
    gram_ln = readout_gram(W_U, centred=True)
    G_ln = read_metric_matrix(eye, S_m, gram_ln, Z)
    ones = torch.ones(d, dtype=torch.float32) / (d**0.5)
    c = torch.randn(8, d, generator=g, dtype=torch.float32)
    v = to_vector(c, G_ln)
    # Cosine with all-ones nullspace must be near 0 (not 1.0000!)
    assert float((v @ ones).abs().max().item()) < 0.25

    # Compare FP32 vs FP64 centred readout logits: must agree tightly without catastrophic cancellation
    G_ln64 = read_metric_matrix(eye.double(), from_cov(cov.double(), None)[0], readout_gram(W_U.double(), centred=True), Z.double())
    out32 = ((c @ G_ln.T) - (c @ G_ln.T).mean(dim=-1, keepdim=True)) @ W_U.T
    out64 = ((c.double() @ G_ln64.T) - (c.double() @ G_ln64.T).mean(dim=-1, keepdim=True)) @ W_U.double().T
    rel_err = float((out32.double() - out64).norm().item() / out64.norm().item())
    assert rel_err < 1e-4

    # 2. Rank-deficient polar_matrix with nu_bar == 0 uses Moore-Penrose pseudoinverse square root
    k_sub = 16
    q_sub, _ = torch.linalg.qr(torch.randn(d, k_sub, generator=g, dtype=torch.float32))
    K_sub = torch.randn(d, k_sub, generator=g, dtype=torch.float32)
    gram_sub = q_sub.T.double() @ embed_gram(W_E) @ q_sub.double()
    P_sub = polar_matrix(K_sub, gram_sub, Z)
    assert torch.isfinite(P_sub).all()
    assert float(P_sub.diagonal().mean().item()) == pytest.approx(1.0, abs=1e-5)
    # Exact nullspace of K_sub has zero projection under P_sub
    null_proj = torch.linalg.svd(K_sub.double(), full_matrices=True).U[:, k_sub:]
    assert float((null_proj.T @ P_sub.double() @ null_proj).abs().max().item()) < 1e-6

    # 3. BAR RSLenses.read_metric("attn", l, W_U), negative layer index rejection, clear_caches, chunked repeat parity
    L_b, d_b, V_b = 2, 12, 32
    R_bar = torch.randn(L_b, d_b, d_b, generator=g, dtype=torch.float32)
    S_bar = torch.randn(L_b, d_b, d_b, generator=g, dtype=torch.float32)
    cov_in_b = torch.stack([_rand_spd(d_b, 2030 + i, dtype=torch.float32) for i in range(L_b + 1)])
    cov_mid_b = torch.stack([_rand_spd(d_b, 2040 + i, dtype=torch.float32) for i in range(L_b)])
    H_b = torch.stack([0.1 * _rand_spd(d_b, 2050 + i, dtype=torch.float32) for i in range(L_b)])
    lenses_b = RSLenses(
        S_mid=S_bar,
        S_out=S_bar,
        R_mid=R_bar,
        R_out=R_bar,
        cov_in=cov_in_b,
        cov_mid=cov_mid_b,
        HR_mid_out=H_b,
        HR_mid_in=H_b,
        HR_out_out=H_b,
        HR_out_in=H_b,
        HS_mid_out=H_b,
        HS_mid_in=H_b,
        HS_out_out=H_b,
        HS_out_in=H_b,
        R_in=R_bar,
        R_attn=R_bar,
        HR_in_out=H_b,
        HR_in_in=H_b,
        HR_attn_out=H_b,
        HR_attn_in=H_b,
        is_bar=True,
    )
    W_Ub = torch.randn(V_b, d_b, generator=g, dtype=torch.float32)
    W_Eb = torch.randn(V_b, d_b, generator=g, dtype=torch.float32)
    G_attn = lenses_b.read_metric("attn", 0, W_Ub)
    assert G_attn.shape == (d_b, d_b) and torch.isfinite(G_attn).all()

    with pytest.raises(IndexError):
        lenses_b._r_at("in", -1)
    with pytest.raises(IndexError):
        lenses_b.s_metric("out", -1)
    with pytest.raises(IndexError):
        lenses_b._s_at("mid", L_b)

    # Chunked repeated calls trigger _last_sw / _last_rr promotion and match single-shot exactly
    W_many = torch.randn(600, d_b, generator=g, dtype=torch.float32)
    sw_full = lenses_b.s_write_batch(0, "mlp", W_many, W_Eb)
    sw_c0 = lenses_b.s_write_batch(0, "mlp", W_many[:300], W_Eb)
    sw_c1 = lenses_b.s_write_batch(0, "mlp", W_many[300:], W_Eb)
    assert torch.allclose(torch.cat((sw_c0, sw_c1), dim=0), sw_full, atol=1e-5)

    rr_full = lenses_b.r_read_batch(0, "mlp", W_many, W_Ub)
    rr_c0 = lenses_b.r_read_batch(0, "mlp", W_many[:300], W_Ub)
    rr_c1 = lenses_b.r_read_batch(0, "mlp", W_many[300:], W_Ub)
    assert torch.allclose(torch.cat((rr_c0, rr_c1), dim=0), rr_full, atol=1e-5)

    lenses_b.clear_caches()
    assert len(lenses_b._metric_cache) == 0 and len(lenses_b._gram_cache) == 0
    assert lenses_b._last_sw is None and lenses_b._last_rr is None

    # 4. MPS-resident RSLenses & MPS->CPU FP64 conditioning/polar/basis must not crash
    if torch.backends.mps.is_available():
        q_mps, _ = torch.linalg.qr(torch.randn(d_b, d_b, generator=g, dtype=torch.float32))
        lenses_mps = lenses_b.to("mps")
        lenses_mps.basis = q_mps.to("mps")
        W_Em = W_Eb.to("mps")
        W_Um = W_Ub.to("mps")
        w_m = torch.randn(40, d_b, generator=g, dtype=torch.float32).to("mps")
        assert torch.isfinite(lenses_mps.s_read_batch(0, "mlp", w_m, W_Em)).all()
        assert torch.isfinite(lenses_mps.s_write_batch(0, "mlp", w_m, W_Em)).all()
        assert torch.isfinite(lenses_mps.r_read_batch(0, "mlp", w_m, W_Um)).all()
        assert torch.isfinite(lenses_mps.r_write_batch(0, "mlp", w_m, W_Um)).all()
        assert psd_trace_mean(H_b[0].to("mps")) > 0.0
        assert torch.isfinite(condition_trace_floor(R_bar[0].to("mps"), H_b[0].to("mps"), H_b[0].to("mps"))).all()

        # 5. Bidirectional MPS <-> CPU FP64 conversions (Round-3 regressions)
        from rslens.hessian import HessianAccumulator
        from rslens.metric import move_metric
        from rslens.transport import Accumulator

        lenses_mps.final_norm_weight = torch.ones(d_b, device="mps", dtype=torch.float32)
        assert torch.isfinite(lenses_mps.r_read(0, "mlp", W_Ub[:2].double(), W_Ub.double())).all()
        assert torch.isfinite(lenses_mps.r_read_router(None, "readout", W_Ub[:2].double(), W_Ub.double())).all()
        S_cpu64, _, _ = from_cov(_rand_spd(d_b, 2060, dtype=torch.float64), None)
        S_mps = move_metric(S_cpu64, "mps")
        assert S_mps.device.type == "mps" and S_mps.dtype == torch.float32
        c64 = torch.randn(3, d_b, generator=g, dtype=torch.float64)
        assert torch.isfinite(vector(c64, S_mps)).all()
        assert torch.isfinite(covector(c64, S_mps)).all()
        assert torch.isfinite(to_vector(c64, S_mps)).all()
        Sums(2, d_b, device="mps").merge(Sums(2, d_b, device="cpu", dtype=torch.float64))
        Accumulator({"mid": 2}, d_b, device="mps").merge(Accumulator({"mid": 2}, d_b, device="cpu", dtype=torch.float64))
        HessianAccumulator({"mid": 2}, d_b, device="mps").merge(
            HessianAccumulator({"mid": 2}, d_b, device="cpu", dtype=torch.float64)
        )
        assert Sums(2, d_b, device="cpu", dtype=torch.float64).state(device="mps")["sums"]["in"].device.type == "mps"

    # 6. Zero-matrix discontinuity for 0 < max_k <= 1e-30 with nu_bar == 0 -> identity fallback
    K_dust = torch.eye(d_b, dtype=torch.float64) * 1e-18
    P_dust = polar_matrix(K_dust, torch.eye(d_b, dtype=torch.float64), torch.zeros(d_b, d_b, dtype=torch.float64))
    assert torch.allclose(P_dust, torch.eye(d_b, dtype=torch.float64), atol=1e-12)



