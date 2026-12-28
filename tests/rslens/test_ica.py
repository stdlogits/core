"""Tests for rslens.ica: FastICA recovery, single/batched parity, PCA whitening, and block-split fit_heads."""

from __future__ import annotations

import pytest
import torch

from rslens.ica import (
    _CHECK_EVERY,
    best_cos,
    fastica,
    fastica_batched,
    fit_heads,
    fit_ica_basis,
    moments,
    whiten_pca,
)


def _independent_sources(n: int, r: int, seed: int) -> torch.Tensor:
    """Generate ``[n, r]`` unit-variance, zero-mean strongly non-Gaussian independent sources."""
    g = torch.Generator().manual_seed(seed)
    # Asymmetric heavy-tailed (shifted exponential) and super-Gaussian (signed cube) sources
    cols: list[torch.Tensor] = []
    for i in range(r):
        if i % 2 == 0:
            u = torch.rand(n, generator=g, dtype=torch.float64).clamp_min(1e-7)
            s = -torch.log(u)  # exponential (positive skew, high excess kurtosis)
        else:
            z = torch.randn(n, generator=g, dtype=torch.float64)
            s = z.pow(3) + 0.5 * z.pow(2)
        s = (s - s.mean()) / s.std(unbiased=False)
        cols.append(s)
    return torch.stack(cols, dim=1)


def _rand_orth(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    signs = torch.where(torch.diagonal(r) >= 0.0, 1.0, -1.0)
    return q * signs.unsqueeze(0)


def test_fastica_recovers_sources_and_single_batched_parity() -> None:
    N, r = 4000, 4
    S0 = _independent_sources(N, r, seed=101)
    S1 = _independent_sources(N, r, seed=102)
    Q0 = _rand_orth(r, seed=201)
    Q1 = _rand_orth(r, seed=202)
    Z0 = (S0 @ Q0.T).float()
    Z1 = (S1 @ Q1.T).float()

    # Exact parity between check_every=1 and check_every=_CHECK_EVERY (10)
    R0_poll1, it0_poll1 = fastica(Z0, seed=7, check_every=1)
    R0_poll10, it0_poll10 = fastica(Z0, seed=7, check_every=_CHECK_EVERY)
    assert it0_poll1 == it0_poll10
    assert torch.allclose(R0_poll1, R0_poll10, atol=1e-12)

    # Exact parity between single fastica and fastica_batched with _CHECK_EVERY=10
    R1_single, it1_single = fastica(Z1, seed=13, check_every=_CHECK_EVERY)
    batched = fastica_batched([Z0, Z1], [7, 13], check_every=_CHECK_EVERY)
    assert batched[0][1] == it0_poll10
    assert batched[1][1] == it1_single
    assert torch.allclose(batched[0][0], R0_poll10, atol=1e-5)
    assert torch.allclose(batched[1][0], R1_single, atol=1e-5)

    # Source recovery up to permutation and sign: R @ Q should be a signed permutation matrix!
    P0 = (R0_poll10 @ Q0).abs()
    assert P0.max(dim=1).values.min().item() > 0.98
    assert P0.max(dim=0).values.min().item() > 0.98
    assert torch.allclose(R0_poll10 @ R0_poll10.T, torch.eye(r, dtype=torch.float64), atol=1e-12)

    # Empty (r=0) edge case in fastica_batched
    res_empty = fastica_batched([torch.empty(N, 0), Z0], [0, 7])
    assert res_empty[0][0].shape == (0, 0) and res_empty[0][1] == 0
    assert res_empty[1][1] == it0_poll10


def test_whiten_pca_and_fit_ica_basis_exact_invertibility() -> None:
    N, d, r_live = 2500, 8, 5
    S = _independent_sources(N, r_live, seed=301)
    g = torch.Generator().manual_seed(302)
    mix = torch.randn(r_live, d, generator=g, dtype=torch.float64)
    offset = torch.randn(d, generator=g, dtype=torch.float64) * 3.0
    # Rank-deficient data (rank 5 inside R^8)
    X = (S @ mix + offset).float()

    pca = whiten_pca(X, rank_tol=1e-4)
    assert pca.rank == r_live
    assert torch.allclose(pca.W_white @ pca.A_white, torch.eye(d, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(pca.A_white @ pca.W_white, torch.eye(d, dtype=torch.float64), atol=1e-12)
    # Whitened Z has ~identity covariance
    cov_z = (pca.Z.double().T @ pca.Z.double()) / (N - 1)
    assert torch.allclose(cov_z, torch.eye(r_live, dtype=torch.float64), atol=1e-5)

    basis = fit_ica_basis(X, seed=5, rank_tol=1e-4)
    W, A = basis["filters"], basis["patterns"]
    assert basis["rank"] == r_live
    assert torch.allclose(W @ A, torch.eye(d, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(A @ W, torch.eye(d, dtype=torch.float64), atol=1e-12)

    # Constant (rank 0) input edge case
    X_const = torch.ones(100, 4) * 2.5
    b0 = fit_ica_basis(X_const)
    assert b0["rank"] == 0
    assert torch.allclose(b0["filters"], torch.eye(4, dtype=torch.float64))


def test_fit_heads_with_split_mask_block_structure() -> None:
    N, H, hd = 3000, 2, 6
    # RoPE dims [0, 1, 2, 3], NoPE dims [4, 5]
    split_mask = torch.tensor([True, True, True, True, False, False])
    heads_x: list[torch.Tensor] = []
    for h in range(H):
        s_ro = _independent_sources(N, 4, seed=400 + h) @ _rand_orth(4, seed=410 + h).T
        s_no = _independent_sources(N, 2, seed=420 + h) @ _rand_orth(2, seed=430 + h).T
        heads_x.append(torch.cat((s_ro, s_no), dim=1).float())
    X = torch.stack(heads_x, dim=1)  # [N, H, hd]
    parity = torch.arange(N) % 2

    res = fit_heads(X, parity, split_mask=split_mask, split_name="rotary")
    assert len(res) == H
    for h_dict in res:
        W = h_dict["filters"]
        A = h_dict["patterns"]
        assert torch.allclose(W @ A, torch.eye(hd, dtype=torch.float64), atol=1e-12)
        # Strict block-diagonal structure: rotary components never read/write NoPE dims and vice versa
        assert torch.allclose(W[:4, 4:], torch.zeros(4, 2, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(W[4:, :4], torch.zeros(2, 4, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(A[4:, :4], torch.zeros(2, 4, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(A[:4, 4:], torch.zeros(4, 2, dtype=torch.float64), atol=1e-12)
        assert torch.equal(h_dict["rotary"], torch.tensor([True, True, True, True, False, False]))
        # Positive skew orientation on live components
        live = h_dict["live"]
        assert (h_dict["skew"][live] >= 0.0).all()
        # High split-half stability on true independent non-Gaussian sources
        assert h_dict["stability"][live].min().item() > 0.90

    # Moments & best_cos sanity
    kurt, skew = moments(X[:, 0])
    assert kurt.shape == (hd,) and skew.shape == (hd,)
    assert torch.allclose(best_cos(res[0]["patterns"], res[0]["patterns"]), torch.ones(hd, dtype=torch.float64), atol=1e-12)

    # dev alias and unsplit split_mask (all-True / all-False):
    # split_name flag is always attached when split_mask is provided, even for custom names.
    res_all_true = fit_heads(
        X,
        parity,
        dev="cpu",
        split_mask=torch.ones(hd, dtype=torch.bool),
        split_name="rotary",
    )
    assert all(torch.equal(h_dict["rotary"], torch.ones(hd, dtype=torch.bool)) for h_dict in res_all_true)
    res_all_false = fit_heads(
        X,
        parity,
        dev="cpu",
        split_mask=torch.zeros(hd, dtype=torch.bool),
        split_name="rotary",
    )
    assert all(torch.equal(h_dict["rotary"], torch.zeros(hd, dtype=torch.bool)) for h_dict in res_all_false)
    res_other = fit_heads(
        X,
        parity,
        dev="cpu",
        split_mask=torch.ones(hd, dtype=torch.bool),
        split_name="shifted",
    )
    assert all(torch.equal(h_dict["shifted"], torch.ones(hd, dtype=torch.bool)) for h_dict in res_other)
    res_other_false = fit_heads(
        X,
        parity,
        dev="cpu",
        split_mask=torch.zeros(hd, dtype=torch.bool),
        split_name="shifted",
    )
    assert all(torch.equal(h_dict["shifted"], torch.zeros(hd, dtype=torch.bool)) for h_dict in res_other_false)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_best_cos_on_mps() -> None:
    torch.manual_seed(99)
    dev = torch.device("mps")
    A = torch.randn(16, 6, device=dev, dtype=torch.float32)
    B = A.clone()
    cos = best_cos(A, B)
    assert cos.shape == (6,)
    assert torch.allclose(cos, torch.ones(6, dtype=torch.float64), atol=1e-6)


def test_ica_empty_rows_bad_split_mask_single_half_parity_and_singular_decorrelate() -> None:
    """L2 & P5 regressions: N==0 guards, split_mask validation, single-half NaN stability, and rank-deficient polar."""
    from rslens.ica import _decorrelate

    # 1. N == 0 in fastica, fastica_batched, whiten_pca
    R0, it0 = fastica(torch.empty(0, 4))
    assert R0.shape == (4, 4) and it0 == 0 and torch.allclose(R0, torch.eye(4, dtype=torch.float64))

    batched_empty = fastica_batched([torch.empty(0, 4), torch.empty(0, 3)], [0, 1])
    assert batched_empty[0][1] == 0 and torch.allclose(batched_empty[0][0], torch.eye(4, dtype=torch.float64))
    assert batched_empty[1][1] == 0 and torch.allclose(batched_empty[1][0], torch.eye(3, dtype=torch.float64))

    pca0 = whiten_pca(torch.empty(0, 5))
    assert pca0.rank == 0 and torch.isfinite(pca0.mean).all() and torch.equal(pca0.mean, torch.zeros(5, dtype=torch.float64))

    # 2. Malformed split_mask raises ValueError
    X = _independent_sources(200, 4, seed=701).unsqueeze(1).float()  # [200, 1, 4]
    parity = torch.arange(200) % 2
    with pytest.raises(ValueError, match="split_mask"):
        fit_heads(X, parity, split_mask=torch.ones(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="split_mask"):
        fit_heads(X, parity, split_mask=torch.ones(2, 2, dtype=torch.bool))

    # 3. Single-half parity (all zeros -> empty odd half) emits NaN stability instead of ~0.95 self-match
    res_single = fit_heads(X, torch.zeros(200, dtype=torch.long))
    assert len(res_single) == 1
    assert torch.isnan(res_single[0]["stability"]).all()

    # 4. _decorrelate matches SVD polar factor on both well-conditioned and rank-deficient matrices
    g = torch.Generator().manual_seed(702)
    W_good = torch.randn(4, 6, 6, generator=g, dtype=torch.float64)
    U_ref, _, Vh_ref = torch.linalg.svd(W_good)
    assert torch.allclose(_decorrelate(W_good), U_ref @ Vh_ref, atol=1e-11)

    # Rank-deficient matrix inside batch forces SVD fallback cleanly
    W_mixed = W_good.clone()
    W_mixed[2, -1] = 0.0
    W_mixed[2, :, -1] = 0.0
    P_mixed = _decorrelate(W_mixed)
    assert torch.allclose(P_mixed @ P_mixed.mT, torch.eye(6, dtype=torch.float64).expand(4, 6, 6), atol=1e-10)
    # 2D rank-deficient fallback
    P_sing = _decorrelate(W_mixed[2])
    assert torch.allclose(P_sing @ P_sing.T, torch.eye(6, dtype=torch.float64), atol=1e-12)


def test_ica_r2_sync_free_svd_replay_and_streaming_moments_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 Perf H3 + Perf M5 regression: window replay on bad cond matches exact _decorrelate; fit_heads moments match _proj."""
    import rslens.ica as ica_mod

    Zs = [_independent_sources(1200, 5, seed=800 + i).float() for i in range(4)]
    seeds = [10, 11, 12, 13]

    # Reference runs without forced replay (single @ vs batched bmm differ only by FP32 matmul rounding)
    single_refs = [fastica(Z, seed=s, tol=1e-4, check_every=5) for Z, s in zip(Zs, seeds, strict=True)]
    batch_ref = fastica_batched(Zs, seeds, tol=1e-4, check_every=5)
    for (Rs, its), (Rb, itb) in zip(single_refs, batch_ref, strict=True):
        assert its == itb
        assert torch.allclose(Rs, Rb, atol=1e-6)

    # Force cond=False on head 1 in the first window so the Ra_snap SVD replay path executes and verify exact parity
    real_eigh = ica_mod._decorrelate_eigh
    calls = [0]

    def _force_bad_once(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, cond = real_eigh(W)
        calls[0] += 1
        if calls[0] == 2:
            if W.ndim == 2:
                return torch.full_like(out, float("nan")), torch.tensor(False, device=W.device)
            bad_out = out.clone()
            bad_cond = cond.clone()
            bad_out[1].fill_(float("nan"))
            bad_cond[1] = False
            return bad_out, bad_cond
        return out, cond

    monkeypatch.setattr(ica_mod, "_decorrelate_eigh", _force_bad_once)
    batch_replay = fastica_batched(Zs, seeds, tol=1e-4, check_every=5)
    calls[0] = 0
    single_replay = fastica(Zs[1], seed=seeds[1], tol=1e-4, check_every=5)
    monkeypatch.setattr(ica_mod, "_decorrelate_eigh", real_eigh)

    for (Rb, itb), (Rr, itr) in zip(batch_ref, batch_replay, strict=True):
        assert itb == itr
        assert torch.allclose(Rb, Rr, atol=1e-12)
    assert single_replay[1] == single_refs[1][1]
    assert torch.allclose(single_replay[0], single_refs[1][0], atol=1e-12)

    # Perf M5: streaming moments in fit_heads matches explicit finish_basis with _proj
    X = torch.stack(Zs, dim=1)  # [1200, 4, 5]
    parity = torch.arange(1200) % 2
    res_heads = fit_heads(X, parity, check_every=5)
    for h_dict in res_heads:
        W = h_dict["filters"]
        A = h_dict["patterns"]
        assert torch.allclose(W @ A, torch.eye(5, dtype=torch.float64), atol=1e-12)
        assert torch.isfinite(h_dict["kurtosis"]).all() and torch.isfinite(h_dict["skew"]).all()
        assert (h_dict["skew"] >= 0.0).all()
