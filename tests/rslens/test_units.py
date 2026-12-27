"""Tests for rslens.units: pure-weight BlockSpec extractors and static readout kernels."""

from __future__ import annotations

import pytest
import torch
from relp.spec import AttentionSpec, BlockSpec, DeltaNetSpec, DenseMLPSpec, MoESpec, NormSpec

from rslens.metric import from_cov
from rslens.units import (
    EmbeddingStats,
    copy_score,
    footprint_z,
    head_ov_copy_z,
    head_ov_matrices,
    head_write_subspaces,
    layer_logit_stats,
    layer_reads,
    mlp_read_directions,
    mlp_write_directions,
    null_share,
    null_subspace,
    ov_gate_read_directions,
    ov_value_read_directions,
    ov_write_directions,
    own_token_z,
    qk_key_read_directions,
    qk_query_read_directions,
    rms_norm_columns,
    s_tops,
)


def test_mlp_extractors_dense_ungated_and_moe() -> None:
    torch.manual_seed(0)
    d, f = 8, 12
    wg = torch.randn(f, d)
    wu = torch.randn(f, d)
    wd = torch.randn(d, f)
    g2 = torch.rand(d) + 0.5
    gp2 = torch.rand(d) + 0.5
    scalar = 0.75

    # Gated dense MLP with post2 + scalar + metric
    blk = BlockSpec(
        layer_idx=0,
        mixer=None,
        mlp=DenseMLPSpec(wg=wg, wu=wu, wd=wd),
        n2=NormSpec(weight=g2),
        post2=NormSpec(weight=gp2),
        scalar=scalar,
        mlp_gain=0.5,
    )
    W = mlp_write_directions(blk)
    assert torch.allclose(W, wd * gp2[:, None] * 0.5 * scalar, atol=1e-6)

    reads = mlp_read_directions(blk)
    assert reads.up is not None and reads.neg is not None
    assert torch.allclose(reads.gate, wg * g2[None, :], atol=1e-6)
    assert torch.allclose(reads.up, wu * g2[None, :], atol=1e-6)
    assert reads.poles.shape == (2 * f, d)
    assert torch.allclose(reads.poles[:f], reads.pos)
    assert torch.allclose(reads.poles[f:], reads.neg)

    # Negative-lobe override matches neuron-lens convention
    lobe = torch.cat((torch.ones(f), -torch.ones(f)))
    reads_lobe = mlp_read_directions(blk, lobe=lobe)
    b_hat = reads.up / reads.up.norm(dim=-1, keepdim=True)
    assert torch.allclose(reads_lobe.poles[f:], b_hat, atol=1e-6)

    # Metric-normalized reads
    S, _, _ = from_cov(torch.eye(d) * 2.0, g2)
    reads_m = mlp_read_directions(blk, metric=S)
    assert reads_m.poles.shape == (2 * f, d)

    # Ungated LayerNorm MLP (single pole, centred)
    blk_ug = BlockSpec(
        layer_idx=1,
        mixer=None,
        mlp=DenseMLPSpec(wg=wg, wu=None, wd=wd, act_name="gelu"),
        n2=NormSpec(weight=g2, centred=True),
    )
    W_ug = mlp_write_directions(blk_ug)
    assert torch.allclose(W_ug.mean(dim=0), torch.zeros(f), atol=1e-6)
    r_ug = mlp_read_directions(blk_ug)
    assert r_ug.up is None and r_ug.neg is None
    assert r_ug.poles.shape == (f, d)
    assert torch.allclose(r_ug.gate.mean(dim=-1), torch.zeros(f), atol=1e-6)

    # Sparse MoE with shared expert
    E, I, Is = 3, 4, 5
    moe = MoESpec(
        router_w=torch.randn(E, d),
        top_k=2,
        norm_topk_prob=True,
        gate_up_proj=torch.randn(E, 2 * I, d),
        down_proj=torch.randn(E, d, I),
        shared_expert=DenseMLPSpec(wg=torch.randn(Is, d), wu=torch.randn(Is, d), wd=torch.randn(d, Is)),
    )
    blk_moe = BlockSpec(layer_idx=2, mixer=None, mlp=moe, n2=NormSpec(weight=g2))
    W_moe = mlp_write_directions(blk_moe)
    assert W_moe.shape == (d, E * I + Is)
    r_moe = mlp_read_directions(blk_moe)
    assert r_moe.gate.shape == (E * I + Is, d)
    assert r_moe.up is not None and r_moe.up.shape == (E * I + Is, d)
    assert r_moe.poles.shape == (2 * (E * I + Is), d)


def test_ov_qk_and_head_extractors_attention_and_deltanet() -> None:
    torch.manual_seed(1)
    d, Hq, Hk, hd = 12, 4, 2, 3
    g1 = torch.rand(d) + 0.5
    gp1 = torch.rand(d) + 0.5

    # Gated GQA Attention with gate_in_q and bilinear B_h
    wq_full = torch.randn(Hq * 2 * hd, d)
    wk = torch.randn(Hk * hd, d)
    wv = torch.randn(Hk * hd, d)
    wo = torch.randn(d, Hq * hd)
    B = torch.randn(Hq, hd, hd)
    attn = AttentionSpec(
        wo=wo,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=wq_full,
        wk=wk,
        wv=wv,
        gate_in_q=True,
        B=B,
    )
    blk = BlockSpec(layer_idx=0, mixer=attn, mlp=None, n1=NormSpec(weight=g1), post1=NormSpec(weight=gp1))

    assert torch.allclose(ov_write_directions(blk), wo * gp1[:, None], atol=1e-6)
    ov_v = ov_value_read_directions(blk)
    assert ov_v.shape == (Hq * hd, d)
    # GQA: heads 0 and 1 share kv head 0
    assert torch.allclose(ov_v[:hd], ov_v[hd : 2 * hd])
    assert torch.allclose(ov_v[:hd], wv[:hd] * g1[None, :], atol=1e-6)

    ov_g = ov_gate_read_directions(blk)
    assert ov_g is not None and ov_g.shape == (Hq * hd, d)
    expected_g = wq_full.view(Hq, 2 * hd, d)[:, hd:].reshape(Hq * hd, d) * g1[None, :]
    assert torch.allclose(ov_g, expected_g, atol=1e-6)

    qk_k = qk_key_read_directions(blk)
    assert torch.allclose(qk_k, wk * g1[None, :], atol=1e-6)

    qk_q_raw = qk_query_read_directions(blk, apply_bilinear=False)
    qk_q_rot = qk_query_read_directions(blk, apply_bilinear=True)
    x_test = torch.randn(5, d)
    # Check routing equivalence: (x_norm @ W_q^T) @ B == x_norm @ W_q_rot^T
    q_manual = torch.einsum("bthk,hke->bthe", (x_test @ qk_q_raw.T).view(1, 5, Hq, hd), B)
    q_via_dir = (x_test @ qk_q_rot.T).view(1, 5, Hq, hd)
    assert torch.allclose(q_manual, q_via_dir, atol=1e-5)

    W_V, W_O = head_ov_matrices(blk)
    assert W_V.shape == (Hq, hd, d)
    assert W_O.shape == (Hq, d, hd)
    assert torch.allclose(head_write_subspaces(blk), W_O)

    # DeltaNet / bGDN with conv taps + B_h
    hk, hv, dk, dv, K = 2, 4, 3, 3, 4
    kd_tot, vd_tot = hk * dk, hv * dv
    dn = DeltaNetSpec(
        w_qkv=torch.randn(2 * kd_tot + vd_tot, d),
        w_z=torch.randn(vd_tot, d),
        w_a=torch.randn(hv, d),
        w_b=torch.randn(hv, d),
        w_out=torch.randn(d, vd_tot),
        conv_w=torch.randn(2 * kd_tot + vd_tot, K),
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        B=torch.randn(hk, dk, dk),
    )
    blk_dn = BlockSpec(layer_idx=1, mixer=dn, mlp=None, n1=NormSpec(weight=g1))
    tap_sums = dn.conv_w.sum(dim=-1)
    assert torch.allclose(
        ov_value_read_directions(blk_dn),
        dn.w_qkv[2 * kd_tot :] * tap_sums[2 * kd_tot :, None] * g1[None, :],
        atol=1e-6,
    )
    ov_gd = ov_gate_read_directions(blk_dn)
    assert ov_gd is not None
    assert torch.allclose(ov_gd, dn.w_z * g1[None, :], atol=1e-6)
    assert torch.allclose(
        qk_key_read_directions(blk_dn),
        dn.w_qkv[kd_tot : 2 * kd_tot] * tap_sums[kd_tot : 2 * kd_tot, None] * g1[None, :],
        atol=1e-6,
    )
    q_dn_raw = qk_query_read_directions(blk_dn, apply_bilinear=False)
    q_dn_rot = qk_query_read_directions(blk_dn, apply_bilinear=True)
    assert dn.B is not None
    assert torch.allclose(
        torch.einsum("bthk,hke->bthe", (x_test @ q_dn_raw.T).view(1, 5, hk, dk), dn.B),
        (x_test @ q_dn_rot.T).view(1, 5, hk, dk),
        atol=1e-5,
    )


def test_readout_kernels_layer_reads_null_share_footprint_and_copy_z() -> None:
    torch.manual_seed(2)
    V, d, n = 48, 10, 16
    W_U = torch.randn(V, d, dtype=torch.float64)
    gamma = torch.rand(d, dtype=torch.float64) + 0.5
    vecs = torch.randn(d, n, dtype=torch.float64)
    J = torch.randn(d, d, dtype=torch.float64)

    # layer_logit_stats exact match against dense logits
    mean, std = layer_logit_stats(vecs, W_U, gamma, J)
    t_norm = rms_norm_columns(J @ vecs, gamma)
    dense_logits = W_U @ t_norm
    assert torch.allclose(mean, dense_logits.mean(dim=1), atol=1e-10)
    assert torch.allclose(std, dense_logits.var(dim=1, unbiased=False).clamp_min(1e-8).sqrt(), atol=1e-10)

    # layer_reads with and without softcap, plus moments
    res = layer_reads(vecs.float(), W_U.float(), gamma.float(), J.float(), k=5, kz=4, moments=True)
    assert res["ids"][1].shape == (n, 5)
    assert res["probs"][-1].shape == (n, 5)
    assert res["zids"][1].shape == (n, 4)
    assert res["skew"].shape == (n,) and res["kurt"].shape == (n,)

    res_sc = layer_reads(vecs.float(), W_U.float(), gamma.float(), softcap=15.0, k=5, kz=4)
    assert res_sc["probs"][1].shape == (n, 5)

    # s_tops
    st = s_tops(vecs.T.float(), W_U.float(), k=4)
    assert st[("raw", 1)][0].shape == (n, 4)
    assert st[("z", -1)][1].shape == (n, 4)

    # null_share: exact 0 on top right-singular vector, exact 1 on bottom right-singular vector!
    M_eff = W_U * gamma[None, :]
    _, _, Vh = torch.linalg.svd(M_eff, full_matrices=True)
    v_top = Vh[0]
    v_bot = Vh[-1]
    nb = null_subspace(W_U, gamma, k_null=1)
    assert nb.shape == (d, 1)
    ns_top = null_share(v_top, null_basis=nb)
    ns_bot = null_share(v_bot, null_basis=nb)
    assert float(ns_top.item()) == pytest.approx(0.0, abs=1e-12)
    assert float(ns_bot.item()) == pytest.approx(1.0, abs=1e-12)
    # Also test computing null_basis on the fly via unembed + gamma
    ns_pair = null_share(torch.stack((v_top, v_bot), dim=1), unembed=W_U, gamma=gamma, k_null=1)
    assert torch.allclose(ns_pair, torch.tensor([0.0, 1.0], dtype=torch.float64), atol=1e-12)

    # footprint_z exact match to naive centered z over kept mask
    W_E = torch.randn(V, d, dtype=torch.float64)
    keep = torch.arange(V) >= 4
    covs = torch.randn(3, d, dtype=torch.float64)
    stats = EmbeddingStats.build(W_E, keep=keep, scale=2.0, chunk=11)
    fz = footprint_z(covs, stats, chunk=11)
    assert torch.isneginf(fz[:, :4]).all()

    e_kept = W_E[keep] * 2.0
    e_kept_c = e_kept - e_kept.mean(dim=0, keepdim=True)
    raw_scores = covs @ e_kept_c.T
    expected_fz = raw_scores / raw_scores.std(dim=1, unbiased=False, keepdim=True)
    assert torch.allclose(fz[:, 4:], expected_fz, atol=1e-11)

    sel = torch.tensor([4, 7, 19])
    assert torch.allclose(footprint_z(covs, stats, token_ids=sel), fz[:, sel], atol=1e-11)

    # head_ov_copy_z: exact match to dense M = A @ B^T, plus +1 / -1 copy scores
    H, k_hd = 2, 4
    A = torch.randn(V, H, k_hd, dtype=torch.float64)
    B = torch.randn(V, H, k_hd, dtype=torch.float64)
    oz, cs = head_ov_copy_z(A, B)
    assert oz.shape == (V, H) and cs.shape == (H,)
    for h in range(H):
        M_h = A[:, h] @ B[:, h].T  # [V, V]
        diag = M_h.diagonal()
        expected_oz = (diag - M_h.mean(dim=0)) / M_h.std(dim=0, unbiased=False)
        assert torch.allclose(oz[:, h], expected_oz, atol=1e-11)

    # Pure copying head (B == A -> M = A A^T PSD -> eigenvalues >= 0 -> copy_score == +1)
    # Pure suppressing head (B == -A -> eigenvalues <= 0 -> copy_score == -1)
    X_copy = torch.randn(V, k_hd, dtype=torch.float64)
    assert float(copy_score(X_copy, X_copy).item()) == pytest.approx(1.0, abs=1e-6)
    assert float(copy_score(X_copy, -X_copy).item()) == pytest.approx(-1.0, abs=1e-6)
    assert torch.allclose(own_token_z(A[:, 0], B[:, 0]), oz[:, 0], atol=1e-11)
