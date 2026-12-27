"""Tests for rslens.metric: Sums, from_cov, polar_matrix, readout_gram, read_metric_matrix, and RSLenses."""

from __future__ import annotations

import warnings

import pytest
import torch

from rslens.metric import (
    COV_FLOOR,
    FLOOR,
    RSLenses,
    Sums,
    cov_norm,
    covector,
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
    d = 10
    g = torch.Generator().manual_seed(21)
    K = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q = _rand_orth(d, seed=22)

    P = polar_matrix(K, floor_frac=FLOOR)
    assert torch.allclose(P, P.T, atol=1e-12)
    assert float(P.diagonal().mean().item()) == pytest.approx(1.0, abs=1e-12)

    # Orthogonal-frame invariance: K -> Q K Q^T => P -> Q P Q^T
    # Note: mean(diag(Q M Q^T)) == trace(Q M Q^T)/d == trace(M)/d == mean(diag(M)), so normalization is invariant too!
    K_rot = Q @ K @ Q.T
    P_rot = polar_matrix(K_rot, floor_frac=FLOOR)
    assert torch.allclose(P_rot, Q @ P @ Q.T, atol=1e-11, rtol=1e-11)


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

    # Exact S # Q^{-1} identity with S = from_cov(cov, gamma=None) => L = Sigma^{1/4}
    cov = _rand_spd(d, seed=32)
    S_metric, L, _ = from_cov(cov, gamma=None)
    J = torch.randn(d, d, generator=g, dtype=torch.float64)

    G = read_metric_matrix(J, S_metric, gram_ref, floor_frac=FLOOR)
    # Manual reference using L L^T = S_metric
    Q = J.T @ gram_ref @ J
    Qs = 0.5 * (L.T @ Q @ L + (L.T @ Q @ L).T)
    kap, U = torch.linalg.eigh(Qs)
    kap = kap.clamp_min(0.0)
    fl = FLOOR * float(kap[:-1].mean().item())
    G_raw = L @ ((U * (kap + fl).rsqrt().unsqueeze(0)) @ U.T) @ L.T
    G_ref = G_raw / G_raw.diagonal().median()

    assert torch.allclose(G, G_ref, atol=1e-11, rtol=1e-11)
    assert float(G.diagonal().median().item()) == pytest.approx(1.0, abs=1e-11)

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
    gamma_in = torch.rand(L + 1, d, generator=g, dtype=torch.float64) + 0.5
    gamma_mid = torch.rand(L, d, generator=g, dtype=torch.float64) + 0.5

    lenses = RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        R_in=R_in,
        R_attn=R_attn,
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

    # Critical bugfix check: r_read(l, "attn") MUST pair R_in[l] with cov_in[l] + gamma_in[l] (NOT R_mid[l]!)
    l_chk = 1
    S_in_m, _, _ = from_cov(cov_in[l_chk], gamma_in[l_chk])
    gram = readout_gram(W_U)
    G_in_ref = read_metric_matrix(R_in[l_chk], S_in_m, gram)
    expected_attn_read = W_U @ (R_in[l_chk] @ (G_in_ref @ W_vecs[0]))
    got_attn_read = lenses.r_read(l_chk, "attn", W_vecs[0], W_U)
    assert torch.allclose(got_attn_read, expected_attn_read, atol=1e-11)

    # Verify r_read(l, "mlp") pairs R_mid[l] with cov_mid[l] + gamma_mid[l]
    S_mid_m, _, _ = from_cov(cov_mid[l_chk], gamma_mid[l_chk])
    G_mid_ref = read_metric_matrix(R_mid[l_chk], S_mid_m, gram)
    expected_mlp_read = W_U @ (R_mid[l_chk] @ (G_mid_ref @ W_vecs[0]))
    assert torch.allclose(lenses.r_read(l_chk, "mlp", W_vecs[0], W_U), expected_mlp_read, atol=1e-11)

    # Verify r_write(l, "attn") uses R_attn[l] on BAR
    assert torch.allclose(lenses.r_write(l_chk, "attn", W_vecs[0], W_U), W_U @ (R_attn[l_chk] @ W_vecs[0]), atol=1e-11)

    # Verify BAR router projections
    q_r = W_vecs[0]
    assert torch.allclose(lenses.s_read_router(1, "attn", q_r, W_E), lenses.s_read(1, "in", q_r, W_E), atol=1e-11)
    assert torch.allclose(lenses.s_read_router(1, "mlp", q_r, W_E), lenses.s_read(1, "mid", q_r, W_E), atol=1e-11)
    assert torch.allclose(lenses.s_read_router(None, "readout", q_r, W_E), lenses.s_read(L - 1, "out", q_r, W_E), atol=1e-11)
    assert torch.allclose(lenses.r_read_router(1, "attn", q_r, W_U), lenses.r_read(1, "in", q_r, W_U), atol=1e-11)
    assert torch.allclose(lenses.r_read_router(1, "mlp", q_r, W_U), lenses.r_read(1, "mid", q_r, W_U), atol=1e-11)

    S_out_m, _, _ = from_cov(cov_in[-1], gamma_in[-1])
    G_ro_ref = read_metric_matrix(torch.eye(d, dtype=torch.float64), S_out_m, gram)
    assert torch.allclose(lenses.r_read_router(None, "readout", q_r, W_U), W_U @ (G_ro_ref @ q_r), atol=1e-11)

    # Probed lenses warn when polar() / s_write() is called
    probed = RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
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
    fnw = torch.linspace(0.25, 4.0, d, dtype=torch.float64)

    lenses = RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=cov_in,
        cov_mid=cov_mid,
        R_in=R_in,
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
    # Confirm uncentred / unweighted projection would clearly disagree
    assert not torch.allclose(got_write, v_write @ W_U.T, atol=1e-2)

    # r_read must also apply both centring and final_norm_weight matching readout_gram
    gram = readout_gram(W_U, final_norm_weight=fnw, centred=True)
    S_m, _, _ = from_cov(cov_mid[0], None)
    G_ref = read_metric_matrix(R_mid[0], S_m, gram)
    v_read = (w @ G_ref.T) @ R_mid[0].T
    expected_read = ((v_read - v_read.mean()) * fnw) @ W_U.T
    assert torch.allclose(lenses.r_read(0, "mlp", w, W_U), expected_read, atol=1e-11)

    # r_read_router("readout") must also apply both centring and final_norm_weight
    S_ro, _, _ = from_cov(cov_in[-1], None)
    G_ro = read_metric_matrix(torch.eye(d, dtype=torch.float64), S_ro, gram)
    v_ro = w @ G_ro.T
    expected_ro = ((v_ro - v_ro.mean()) * fnw) @ W_U.T
    assert torch.allclose(lenses.r_read_router(None, "readout", w, W_U), expected_ro, atol=1e-11)

    # Bounded LRU cache (max 4 entries) + weakref GC eviction
    kept_ws = [torch.randn(V, d, dtype=torch.float64) for _ in range(7)]
    for i in range(len(kept_ws)):
        _ = lenses.r_read(0, "mlp", w, kept_ws[i])
    assert len(lenses._gram_cache) <= 4
    assert len(lenses._read_metric_cache) <= 4
    kept_ws.clear()
    gc.collect()
    assert len(lenses._gram_cache) == 0
    assert len(lenses._read_metric_cache) == 0
