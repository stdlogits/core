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
    # split_name="rotary" attaches all-True / all-False flag; other split_names omit it.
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
    assert all("shifted" not in h_dict for h_dict in res_other)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_best_cos_on_mps() -> None:
    torch.manual_seed(99)
    dev = torch.device("mps")
    A = torch.randn(16, 6, device=dev, dtype=torch.float32)
    B = A.clone()
    cos = best_cos(A, B)
    assert cos.shape == (6,)
    assert torch.allclose(cos, torch.ones(6, dtype=torch.float64), atol=1e-6)
