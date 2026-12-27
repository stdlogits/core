"""Apple Silicon MPS Metal kernel parity tests against CPU references."""

from __future__ import annotations

import pytest
import torch

from relp.kernels import mps as mps_kernels

pytestmark = [
    pytest.mark.mps,
    pytest.mark.skipif(not mps_kernels.available(), reason="Apple Silicon MPS Metal shaders unavailable"),
]


@pytest.mark.parametrize("T", [1, 7, 16, 23, 32, 45])
def test_mps_unit_tril_inv_parity(T: int) -> None:
    torch.manual_seed(T)
    B = 4
    raw = torch.randn(B, T, T, dtype=torch.float32) * 0.2
    L = torch.tril(raw, diagonal=-1) + torch.eye(T, dtype=torch.float32)
    ref = torch.linalg.solve_triangular(L.double(), torch.eye(T, dtype=torch.float64).expand_as(L), upper=False, unitriangular=True).float()
    got = mps_kernels.unit_tril_inv(L.to("mps")).cpu()
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4), f"T={T}: max diff {(got - ref).abs().max().item()}"


def test_mps_delta_lw_parity() -> None:
    torch.manual_seed(11)
    B, HK, HV, T = 2, 2, 4, 20
    rep = HV // HK
    qk = torch.randn(B, HK, T, T, dtype=torch.float32) * 0.3
    kk = torch.randn(B, HK, T, T, dtype=torch.float32) * 0.3
    g = -torch.rand(B, HV, T, dtype=torch.float32) * 0.1
    gc = g.cumsum(dim=-1)
    beta = torch.rand(B, HV, T, dtype=torch.float32) * 1.5

    ar = torch.arange(T)
    causal = ar[None, :] <= ar[:, None]
    strict = ar[None, :] < ar[:, None]
    gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(~causal, float("-inf")).exp()
    W_ref = qk.repeat_interleave(rep, dim=1) * gam
    L_ref = torch.eye(T) + beta[..., None] * (kk.repeat_interleave(rep, dim=1) * gam * strict)

    L_mps, W_mps = mps_kernels.delta_lw(qk.to("mps"), kk.to("mps"), gc.to("mps"), beta.to("mps"))
    assert torch.allclose(L_mps.cpu(), L_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(W_mps.cpu(), W_ref, atol=1e-5, rtol=1e-5)


def test_mps_delta_sides_parity() -> None:
    torch.manual_seed(22)
    B, T, HK, HV, DK, DV = 2, 12, 2, 4, 16, 16
    rep = HV // HK
    k = torch.randn(B, T, HK, DK, dtype=torch.float32)
    k = k / k.norm(dim=-1, keepdim=True)
    q = torch.randn(B, T, HK, DK, dtype=torch.float32) * (DK**-0.5)
    v = torch.randn(B, T, HV, DV, dtype=torch.float32) * 0.5
    beta = torch.rand(B, T, HV, dtype=torch.float32) * 1.2
    decay = torch.rand(B, T, HV, dtype=torch.float32) * 0.5 + 0.4
    gate = torch.randn(B, T, HV, DV, dtype=torch.float32)
    eps = 1e-6

    # CPU reference
    S = torch.zeros(B, HV, DK, DV, dtype=torch.float64)
    o_ref = torch.zeros(B, T, HV, DV, dtype=torch.float64)
    u_ref = torch.zeros(B, T, HV, DV, dtype=torch.float64)
    k_rep = k.double().repeat_interleave(rep, dim=2)
    q_rep = q.double().repeat_interleave(rep, dim=2)
    for t in range(T):
        S = S * decay[:, t].double()[:, :, None, None]
        kt = k_rep[:, t]
        ut = (v[:, t].double() - torch.einsum("bhc,bhcv->bhv", kt, S)) * beta[:, t].double()[:, :, None]
        S = S + torch.einsum("bhc,bhv->bhcv", kt, ut)
        o_ref[:, t] = torch.einsum("bhc,bhcv->bhv", q_rep[:, t], S)
        u_ref[:, t] = ut
    sT_ref = S.clone()
    gr_ref = gate.double() * torch.rsqrt(o_ref.pow(2).mean(dim=-1, keepdim=True) + eps)

    # Pass 2 reference for query side
    S2 = torch.zeros(B, HV, DK, DV, dtype=torch.float64)
    rsq_ref = torch.zeros(B, T, HK, DK, dtype=torch.float64)
    for t in range(T):
        S2 = S2 * decay[:, t].double()[:, :, None, None] + torch.einsum("bhc,bhv->bhcv", k_rep[:, t], u_ref[:, t])
        w = (S2 * gr_ref[:, t, :, None, :]).pow(2).sum(dim=-1)  # [B, HV, DK]
        contrib = (q_rep[:, t].pow(2) * w).view(B, HK, rep, DK).sum(dim=2)
        rsq_ref[:, t] = contrib
    rside_ref = rsq_ref.view(B, T, HK * DK).sqrt().float()

    o_m, rside_m, u_m, gr_m, sT_m = mps_kernels.delta_sides(
        k.to("mps"),
        q.to("mps"),
        v.to("mps"),
        beta.to("mps"),
        decay.to("mps"),
        gate.to("mps"),
        eps,
        keep=True,
        final=True,
    )
    assert u_m is not None and sT_m is not None
    assert torch.allclose(o_m.cpu(), o_ref.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(u_m.cpu(), u_ref.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(sT_m.cpu(), sT_ref.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(gr_m.cpu(), gr_ref.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(rside_m.cpu(), rside_ref, atol=1e-4, rtol=1e-4)


def test_mps_stats_and_hist_parity() -> None:
    torch.manual_seed(33)
    P, N = 512, 32
    x = torch.randn(P, N, dtype=torch.float32) * 2.0
    x[0, :] = 0.0
    edges = torch.cat((torch.zeros(1), 2.0 ** (torch.arange(-40, 41, dtype=torch.float32) / 4.0)))
    NB = len(edges) + 1
    bins = torch.zeros(1, dtype=torch.int32)

    sum_m = torch.zeros(N, device="mps", dtype=torch.float32)
    sumsq_m = torch.zeros(N, device="mps", dtype=torch.float32)
    cnt_m = torch.zeros(2, NB, N, device="mps", dtype=torch.int32)
    mps_kernels.stats_and_hist(x.to("mps"), bins.to("mps"), edges.to("mps"), sum_m, sumsq_m, cnt_m, offset=41.0)

    assert torch.allclose(sum_m.cpu(), x.sum(dim=0), atol=1e-3, rtol=1e-4)
    assert torch.allclose(sumsq_m.cpu(), x.pow(2).sum(dim=0), atol=1e-2, rtol=1e-4)
    b_ref = torch.bucketize(x.abs(), edges)
    b_ref = torch.where(x < 0, b_ref + NB, b_ref)
    cnt_ref = torch.zeros(2 * NB, N, dtype=torch.int32)
    cnt_ref.scatter_add_(0, b_ref, torch.ones_like(b_ref, dtype=torch.int32))
    assert torch.equal(cnt_m.cpu().view(2 * NB, N), cnt_ref)

    # Portable bf16 unsigned path (cnt_out.dim() == 2)
    x_bf = x.to(torch.bfloat16)
    sum_bf = torch.zeros(N, device="mps", dtype=torch.float32)
    sumsq_bf = torch.zeros(N, device="mps", dtype=torch.float32)
    cnt_bf = torch.zeros(NB, N, device="mps", dtype=torch.int32)
    mps_kernels.stats_and_hist(x_bf.to("mps"), bins.to("mps"), edges.to("mps"), sum_bf, sumsq_bf, cnt_bf, offset=41.0)
    assert torch.allclose(sum_bf.cpu(), x_bf.float().sum(dim=0), atol=1e-2, rtol=1e-3)
    b_bf = torch.bucketize(x_bf.float().abs(), edges)
    cnt_bf_ref = torch.zeros(NB, N, dtype=torch.int32)
    cnt_bf_ref.scatter_add_(0, b_bf, torch.ones_like(b_bf, dtype=torch.int32))
    assert torch.equal(cnt_bf.cpu(), cnt_bf_ref)


def test_mps_empty_guards_and_deltanet_unit_tril_inv_parity() -> None:
    from relp.layers.deltanet import _unit_tril_inv

    # M == 0 guard on unit_tril_inv
    L_empty = torch.empty(0, 16, 16, device="mps", dtype=torch.float32)
    out_empty = mps_kernels.unit_tril_inv(L_empty)
    assert out_empty.shape == (0, 16, 16)

    # T == 0 guard on unit_tril_inv
    L_t0 = torch.empty(2, 0, 0, device="mps", dtype=torch.float32)
    assert mps_kernels.unit_tril_inv(L_t0).shape == (2, 0, 0)

    # B == 0 and T == 0 guards on delta_lw and delta_sides
    for B, T in ((0, 8), (2, 0)):
        qk = torch.empty(B, 2, T, T, device="mps", dtype=torch.float32)
        kk = torch.empty(B, 2, T, T, device="mps", dtype=torch.float32)
        gc = torch.empty(B, 4, T, device="mps", dtype=torch.float32)
        beta = torch.empty(B, 4, T, device="mps", dtype=torch.float32)
        L_e, W_e = mps_kernels.delta_lw(qk, kk, gc, beta)
        assert L_e.shape == (B, 4, T, T) and W_e.shape == (B, 4, T, T)

        k = torch.empty(B, T, 2, 16, device="mps", dtype=torch.float32)
        q = torch.empty(B, T, 2, 16, device="mps", dtype=torch.float32)
        v = torch.empty(B, T, 4, 16, device="mps", dtype=torch.float32)
        b_s = torch.empty(B, T, 4, device="mps", dtype=torch.float32)
        dec = torch.empty(B, T, 4, device="mps", dtype=torch.float32)
        gate = torch.empty(B, T, 4, 16, device="mps", dtype=torch.bfloat16)
        o_e, r_e, u_e, gr_e, sT_e = mps_kernels.delta_sides(k, q, v, b_s, dec, gate, 1e-6, keep=True, final=True)
        assert o_e.shape == (B, T, 4, 16)
        assert r_e.shape == (B, T, 32)
        assert u_e is not None and u_e.shape == (B, T, 4, 16)
        assert gr_e.shape == (B, T, 4, 16)
        assert sT_e is not None and sT_e.shape == (B, 4, 16, 16)

    # _unit_tril_inv dispatch parity on MPS vs CPU solve_triangular
    torch.manual_seed(77)
    L = torch.tril(torch.randn(3, 24, 24, dtype=torch.float32) * 0.2, diagonal=-1) + torch.eye(24)
    ref = torch.linalg.solve_triangular(L, torch.eye(24).expand_as(L), upper=False, unitriangular=True)
    got = _unit_tril_inv(L.to("mps")).cpu()
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
