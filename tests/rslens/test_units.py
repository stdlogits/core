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


def test_units_m1_l3_p10_p17_regressions() -> None:
    """Regressions for M1 (footprint_z token_ids keep mask), L3 (parallel ov_write scalar), P10/P17."""
    torch.manual_seed(123)
    V, d = 40, 12
    # M1: footprint_z(..., token_ids=ids) masks dropped tokens to -inf matching full footprint_z[:, ids]
    W_E = torch.randn(V, d, dtype=torch.float64) + 50.0  # large mean also tests shifted 1-pass EmbeddingStats!
    keep = torch.arange(V) >= 5
    stats = EmbeddingStats.build(W_E, keep=keep, scale=1.5, chunk=7)
    covs = torch.randn(6, d, dtype=torch.float64)
    full = footprint_z(covs, stats, chunk=7, cov_chunk=2)
    ids = torch.tensor([0, 3, 5, 10, 4, 20])
    sel = footprint_z(covs, stats, token_ids=ids)
    assert torch.isneginf(sel[:, [0, 1, 4]]).all()
    assert torch.isfinite(sel[:, [2, 3, 5]]).all()
    assert torch.allclose(sel[:, [2, 3, 5]], full[:, [5, 10, 20]], atol=1e-11)

    # Also check shifted 1-pass EmbeddingStats accuracy under huge mean (FP32)
    W_E32 = (torch.randn(V, d, dtype=torch.float32) * 0.05 + 100.0)
    stats32 = EmbeddingStats.build(W_E32, keep=keep, chunk=9)
    e_ref = W_E32[keep].double()
    e_ref_c = e_ref - e_ref.mean(dim=0, keepdim=True)
    cov_ref = (e_ref_c.T @ e_ref_c) / float(e_ref.shape[0])
    assert torch.allclose(stats32.cov.double(), cov_ref, atol=1e-5, rtol=1e-4)

    # L3: ov_write_directions applies block.scalar when block.parallel=True, omits when parallel=False
    Hq, Hk, hd = 4, 2, 3
    wo = torch.randn(d, Hq * hd)
    wv = torch.randn(Hk * hd, d)
    attn = AttentionSpec(
        wo=wo,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=torch.randn(Hq * hd, d),
        wk=torch.randn(Hk * hd, d),
        wv=wv,
    )
    g1 = torch.rand(d) + 0.5
    blk_seq = BlockSpec(layer_idx=0, mixer=attn, mlp=None, n1=NormSpec(weight=g1, centred=True), scalar=0.4, parallel=False)
    blk_par = BlockSpec(layer_idx=0, mixer=attn, mlp=None, n1=NormSpec(weight=g1, centred=True), scalar=0.4, parallel=True)
    w_seq = ov_write_directions(blk_seq)
    w_par = ov_write_directions(blk_par)
    assert torch.allclose(w_par, w_seq * 0.4, atol=1e-6)

    # P17: GQA ov_value_read_directions with centred norm still matches post-expand modifiers exactly
    v_read = ov_value_read_directions(blk_seq)
    wv_exp = wv.view(Hk, hd, d).repeat_interleave(Hq // Hk, dim=0).reshape(Hq * hd, d)
    wv_exp = wv_exp * g1[None, :]
    wv_exp = wv_exp - wv_exp.mean(dim=-1, keepdim=True)
    assert torch.allclose(v_read, wv_exp, atol=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_units_mps_cpu_fp64_cross_device_safe_to() -> None:
    """M2 regression: MPS <-> CPU FP64 cross-device calls in rslens.units must not crash."""
    dev = torch.device("mps")
    V, d, n = 32, 8, 6
    vecs_mps = torch.randn(d, n, device=dev, dtype=torch.float32)
    gamma_cpu64 = torch.rand(d, dtype=torch.float64) + 0.5
    W_U_mps = torch.randn(V, d, device=dev, dtype=torch.float32)
    W_U_cpu64 = W_U_mps.cpu().double()

    assert torch.isfinite(rms_norm_columns(vecs_mps, gamma_cpu64)).all()
    res = layer_reads(vecs_mps.cpu().double(), W_U_mps, gamma=gamma_cpu64, softcap=20.0, moments=True, k=4, kz=4)
    assert torch.isfinite(res["probs"][1]).all() and torch.isfinite(res["skew"]).all()

    nb_cpu64 = null_subspace(W_U_cpu64, gamma_cpu64, k_null=2)
    assert torch.isfinite(null_share(vecs_mps, null_basis=nb_cpu64)).all()

    stats_mps = EmbeddingStats.build(W_U_mps)
    cov_cpu64 = torch.randn(3, d, dtype=torch.float64)
    assert torch.isfinite(footprint_z(cov_cpu64, stats_mps)).all()


def test_null_subspace_fp64_ill_conditioned_and_centre_nullspace() -> None:
    """R2 H1 regression: null_subspace preserves FP64 precision on ill-conditioned W_U and projects out all-ones when centre=True."""
    g = torch.Generator().manual_seed(2028)
    V, d = 64, 16
    U, _ = torch.linalg.qr(torch.randn(V, d, generator=g, dtype=torch.float64))
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    # Condition number 1e6: squaring in FP32 (1e12) wipes out the bottom singular direction, whereas FP64 preserves it.
    sv = torch.logspace(0.0, -6.0, d, dtype=torch.float64)
    W_U = (U * sv.unsqueeze(0)) @ Q.T
    gamma = torch.ones(d, dtype=torch.float64)

    nb = null_subspace(W_U, gamma, k_null=1, chunk=19)
    assert nb.dtype == torch.float64
    v_bot = Q[:, -1]
    cos = float((nb[:, 0] @ v_bot).abs().item())
    assert cos > 1.0 - 1e-7

    # centre=True with large mean offset in FP32: all-ones direction must be recovered as the exact bottom singular vector.
    W_U_32 = (torch.randn(V, d, generator=g, dtype=torch.float32) * 0.2 + 10.0)
    nb_c = null_subspace(W_U_32, k_null=1, centre=True, chunk=19)
    ones = torch.ones(d, dtype=torch.float32) / (d**0.5)
    assert float((nb_c[:, 0] @ ones).abs().item()) > 1.0 - 1e-6


def test_embedding_stats_chan_merge_adversarial_chunks() -> None:
    """P2 regression: EmbeddingStats.build uses Chan's parallel chunk-mean merge, staying exact
    on adversarial sorted/offset FP32 chunks where first-chunk m0 shifting catastrophically cancels."""
    g = torch.Generator().manual_seed(2031)
    d = 8
    n0, n1 = 32, 64
    # Chunk 0 lives near 0; subsequent chunks live at +1e4 along dim 0 with tiny 1e-2 variance along dims 1..d-1.
    # Under first-chunk m0 shifting in FP32, shifted^T @ shifted ~ 1e8 wipes out the 1e-4 variance in dims 1..d-1.
    c0 = torch.randn(n0, d, generator=g, dtype=torch.float32) * 1e-2
    c1 = torch.randn(n1, d, generator=g, dtype=torch.float32) * 1e-2
    c1[:, 0] += 1.0e4
    c1[:, 1] += 5.0e3
    emb32 = torch.cat((c0, c1), dim=0)
    scale = 2.5

    # Exact FP64 reference
    emb64 = emb32.double() * scale
    mean_ref = emb64.mean(dim=0)
    centered = emb64 - mean_ref
    cov_ref = (centered.T @ centered) / float(emb64.shape[0])

    for chunk in (7, 16, 32, 128):
        stats = EmbeddingStats.build(emb32, scale=scale, chunk=chunk)
        assert stats.mean.dtype == torch.float32 and stats.cov.dtype == torch.float32
        assert torch.allclose(stats.mean.double(), mean_ref, atol=1e-3, rtol=1e-6)
        assert torch.allclose(stats.cov.double(), cov_ref, atol=1e-4, rtol=1e-5)
        # Small-variance orthogonal block (dims 2..d-1) must stay positive and accurate to <1% rel error
        orth_got = stats.cov[2:, 2:].double()
        orth_ref = cov_ref[2:, 2:]
        assert (orth_got.diagonal() > 0).all()
        assert torch.allclose(orth_got, orth_ref, atol=1e-6, rtol=1e-3)

    # Also verify keep mask + MPS when available
    keep = torch.ones(n0 + n1, dtype=torch.bool)
    keep[3:10] = False
    emb64_k = emb32[keep].double() * scale
    mean_k_ref = emb64_k.mean(dim=0)
    ck = emb64_k - mean_k_ref
    cov_k_ref = (ck.T @ ck) / float(emb64_k.shape[0])
    stats_k = EmbeddingStats.build(emb32, keep=keep, scale=scale, chunk=11)
    assert torch.allclose(stats_k.mean.double(), mean_k_ref, atol=1e-3, rtol=1e-6)
    assert torch.allclose(stats_k.cov[2:, 2:].double(), cov_k_ref[2:, 2:], atol=1e-6, rtol=1e-3)

    if torch.backends.mps.is_available():
        stats_mps = EmbeddingStats.build(emb32.to("mps"), scale=scale, chunk=16)
        assert stats_mps.cov.device.type == "mps"
        assert torch.allclose(stats_mps.cov[2:, 2:].cpu().double(), cov_ref[2:, 2:], atol=1e-6, rtol=1e-3)


def test_footprint_z_empty_covectors() -> None:
    """footprint_z handles empty [0, d] covectors cleanly when cov_chunk is None or set."""
    torch.manual_seed(42)
    W_E = torch.randn(32, 8, dtype=torch.float32)
    out_none = footprint_z(torch.empty(0, 8), W_E)
    assert out_none.shape == (0, 32)
    out_chunked = footprint_z(torch.empty(0, 8), W_E, cov_chunk=4)
    assert out_chunked.shape == (0, 32)

