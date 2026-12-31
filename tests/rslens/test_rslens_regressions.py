"""Round 2 convergence audit and production-scale regression tests for rslens."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relp import linearize
from relp.ops import relp_attention, relp_bar_router, relp_norm, relp_swiglu
from relp.spec import AttentionSpec, BlockSpec, DenseMLPSpec, MoESpec, NormSpec, RouterSpec, StackSpec
from rslens import (
    Accumulator,
    LensBundleMeta,
    Sums,
    fit_heads,
    fit_rs_lenses,
    from_cov,
    head_write_subspaces,
    hidden_lse,
    kl_vec,
    kl_vec_hidden,
    layer_reads,
    load_bundle,
    precompute_hidden_kl_ref,
    precompute_hidden_kl_ref_from_hidden,
    r_lens_doc,
    read_metric_matrix,
    readout_gram,
    s_lens_doc,
    save_bundle,
)
from rslens import kl as kl_mod
from rslens import transport as transport_mod
from rslens import units as units_mod
from rslens.transport import (
    AsyncZeroRowsError,
    _check_doc_mps_zeros,
    _DocOut,
    _is_oom,
    offload,
)
from sprout import BTGATransformer, OrganismConfig


def test_r_lens_doc_retry_with_precomputed_maps_and_penultimate_r() -> None:
    """Proves r_lens_doc retry computes max_layer = len(maps) - 1 cleanly (both full and penultimate)."""
    torch.manual_seed(7)
    cfg = OrganismConfig(
        arch="btga",
        vocab_size=16,
        output_size=16,
        seq_len=8,
        d_model=8,
        n_layers=3,
        n_heads=2,
        mlp_dim=16,
        causal=True,
        pos_embed=False,
    )
    model = BTGATransformer(cfg).double().eval()
    ids = torch.randint(0, 16, (8,))

    for n_maps in (3, 2):  # full stack and penultimate (L - 1)
        maps_ref = linearize(model, ids, skip_first=0, drop_last=False, max_layer=n_maps - 1)
        acc_ref = Accumulator({"out": n_maps, "mid": n_maps}, 8)
        r_lens_doc(model, ids, acc_ref, 0, skip_first=0, drop_last=False, maps=list(maps_ref), consume=False)

        # Simulate a retry after consuming layer 0 via a one-shot AsyncZeroRowsError
        maps_retry = list(maps_ref)
        acc_retry = Accumulator({"out": n_maps, "mid": n_maps}, 8)
        calls = {"n": 0}

        def _flaky_cancel() -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                maps_retry[0] = None  # type: ignore[call-overload]
                raise AsyncZeroRowsError("simulated retry after partial consume")

        r_lens_doc(
            model,
            ids,
            acc_retry,
            0,
            skip_first=0,
            drop_last=False,
            dim_batch=4,
            maps=maps_retry,  # type: ignore[arg-type]
            consume=True,
            cancel_check=_flaky_cancel,
        )
        assert calls["n"] > 1
        assert torch.allclose(acc_retry.mean("out"), acc_ref.mean("out"), atol=1e-12, rtol=1e-12)
        assert torch.allclose(acc_retry.mean("mid"), acc_ref.mean("mid"), atol=1e-12, rtol=1e-12)


def test_readout_gram_preserves_fp64_final_norm_weight() -> None:
    """Proves FP64 readout_gram does not downcast final_norm_weight to FP32."""
    torch.manual_seed(11)
    V, d = 64, 16
    W_U = torch.randn(V, d, dtype=torch.float64)
    gamma = torch.exp(torch.randn(d, dtype=torch.float64) * 2.0)

    G = readout_gram(W_U, final_norm_weight=gamma, centred=True)
    U = W_U * gamma
    U = U - U.mean(dim=-1, keepdim=True)
    U = U - U.mean(dim=0, keepdim=True)
    G_exact = U.T @ U
    assert torch.allclose(G, G_exact, atol=1e-11, rtol=1e-11)


def test_layer_reads_renorm_false_respects_centre_true() -> None:
    """Proves layer_reads(renorm=False, centre=True) subtracts column mean before scaling by gamma."""
    torch.manual_seed(13)
    V, d, n = 32, 12, 4
    W_U = torch.randn(V, d)
    gamma = torch.linspace(0.5, 2.0, d)
    vecs = torch.randn(d, n)
    vecs_shifted = vecs + 5.0  # pure DC offset across coordinates

    r_base = layer_reads(vecs, W_U, gamma=gamma, renorm=False, centre=True, k=5, kz=5)
    r_shift = layer_reads(vecs_shifted, W_U, gamma=gamma, renorm=False, centre=True, k=5, kz=5)
    r_nocentre = layer_reads(vecs_shifted, W_U, gamma=gamma, renorm=False, centre=False, k=5, kz=5)

    assert torch.equal(r_base["ids"][1], r_shift["ids"][1])
    assert torch.allclose(r_base["probs"][1], r_shift["probs"][1], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(r_shift["probs"][1], r_nocentre["probs"][1], atol=1e-3)


def test_doc_out_staging_vs_direct_inplace_and_dirty_guard() -> None:
    """_DocOut stages only on MPS; on CPU/CUDA it writes directly in-place and sets dirty[0]."""
    acc = Accumulator({"mid": 2, "out": 2}, 4, device="cpu")
    dirty = [False]

    # CPU: direct in-place, zero staging buffer allocation
    direct = _DocOut(acc, {"mid", "out"}, 0, torch.device("cpu"), dirty=dirty)
    assert not direct.staged
    assert direct.bufs["mid"] is acc.sums[("mid", 0)]
    assert direct.bufs["out"] is acc.sums[("out", 0)]
    assert not dirty[0]
    direct.add("mid", 0, torch.ones(4, 4))
    assert dirty[0]
    assert torch.equal(acc.sums[("mid", 0)][0], torch.ones(4, 4))
    direct.commit(3.0)
    assert acc.n_docs == [1, 0] and acc.weights == [3.0, 0.0]

    # MPS device flag: CPU staging isolated from acc.sums until commit()
    acc2 = Accumulator({"mid": 2}, 4, device="cpu")
    dirty2 = [False]
    staged = _DocOut(acc2, {"mid"}, 0, torch.device("mps"), dirty=dirty2)
    assert staged.staged
    assert staged.bufs["mid"] is not acc2.sums[("mid", 0)]
    staged.add("mid", 0, torch.full((4, 4), 2.0))
    assert not dirty2[0]
    assert torch.equal(acc2.sums[("mid", 0)][0], torch.zeros(4, 4))
    staged.commit(5.0)
    assert torch.equal(acc2.sums[("mid", 0)][0], torch.full((4, 4), 2.0))
    assert acc2.n_docs == [1, 0] and acc2.weights == [5.0, 0.0]


def test_mid_sweep_oom_raises_without_double_count_and_retry_false_propagates() -> None:
    """Mid-sweep failure after a direct write re-raises immediately; retry=False propagates OOM."""
    torch.manual_seed(17)
    cfg = OrganismConfig(
        arch="btga",
        vocab_size=16,
        output_size=16,
        seq_len=8,
        d_model=8,
        n_layers=3,
        n_heads=2,
        mlp_dim=16,
        causal=True,
        pos_embed=False,
    )
    model = BTGATransformer(cfg).eval()
    ids = torch.randint(0, 16, (8,))

    # 1) Fail on layer 1 (after layer 0 has written directly to acc on CPU) -> must NOT retry
    acc_s = Accumulator({"mid": 3, "out": 3}, 8)
    calls = {"n": 0}

    def _fail_after_first_layer() -> None:
        calls["n"] += 1
        if torch.any(acc_s.sums[("out", 0)][0] != 0):
            raise AsyncZeroRowsError("simulated mid-sweep OOM after layer 0 wrote")

    with pytest.raises(AsyncZeroRowsError, match="mid-sweep"):
        s_lens_doc(
            model,
            ids,
            acc_s,
            0,
            skip_first=0,
            drop_last=False,
            dim_batch=4,
            retry=True,
            cancel_check=_fail_after_first_layer,
        )
    # Must NOT have committed n_docs or retried after dirty write
    assert acc_s.n_docs == [0, 0]
    assert acc_s.weights == [0.0, 0.0]

    # 2) retry=False must propagate OOM immediately on the first attempt without halving dim_batch
    acc_r = Accumulator({"out": 2, "mid": 3}, 8)
    attempts = {"n": 0}

    def _fail_immediately() -> None:
        attempts["n"] += 1
        raise AsyncZeroRowsError("oom on first check")

    with pytest.raises(AsyncZeroRowsError, match="oom on first check"):
        r_lens_doc(
            model,
            ids,
            acc_r,
            0,
            skip_first=0,
            drop_last=False,
            dim_batch=8,
            retry=False,
            cancel_check=_fail_immediately,
        )
    assert attempts["n"] == 1


def test_is_oom_tightened_matching() -> None:
    """_is_oom matches real OOM / Metal command-buffer / MPSGraph memory errors, not generic MPS errors."""
    assert _is_oom(AsyncZeroRowsError("zero rows"))
    assert _is_oom(torch.OutOfMemoryError("CUDA out of memory"))
    assert _is_oom(RuntimeError("MPS backend out of memory"))
    assert _is_oom(RuntimeError("Metal command buffer execution failed"))
    assert _is_oom(RuntimeError("MPSGraph failed to allocate memory for tensor"))
    assert not _is_oom(RuntimeError("MPS backend does not support float64"))
    assert not _is_oom(RuntimeError("RuntimeError: shape mismatch"))


def test_accumulator_and_sums_state_zero_copy_default_and_cpu_snapshot_isolation() -> None:
    """Default state() is zero-copy; state(device='cpu') and state(clone=True) isolate snapshots."""
    acc = Accumulator({"mid": 2}, 4)
    acc.sums[("mid", 0)].fill_(3.0)
    acc.n_docs[0] = 1
    acc.weights[0] = 1.0

    st_view = acc.state()
    assert st_view["sums"][("mid", 0)].data_ptr() == acc.sums[("mid", 0)].data_ptr()

    st_cpu = acc.state(device="cpu")
    assert st_cpu["sums"][("mid", 0)].data_ptr() != acc.sums[("mid", 0)].data_ptr()
    acc.sums[("mid", 0)].fill_(9.0)
    assert torch.equal(st_cpu["sums"][("mid", 0)], torch.full((2, 4, 4), 3.0))

    st_clone = acc.state(clone=True)
    assert st_clone["sums"][("mid", 0)].data_ptr() != acc.sums[("mid", 0)].data_ptr()

    restored_view = Accumulator.from_state(st_cpu)
    assert restored_view.sums[("mid", 0)].data_ptr() == st_cpu["sums"][("mid", 0)].data_ptr()
    restored_clone = Accumulator.from_state(st_cpu, clone=True)
    assert restored_clone.sums[("mid", 0)].data_ptr() != st_cpu["sums"][("mid", 0)].data_ptr()

    s = Sums(2, 4)
    s.sums["mid"].fill_(5.0)
    s_view = s.state()
    assert s_view["sums"]["mid"].data_ptr() == s.sums["mid"].data_ptr()
    s_cpu = s.state(device="cpu")
    assert s_cpu["sums"]["mid"].data_ptr() != s.sums["mid"].data_ptr()
    s.sums["mid"].fill_(11.0)
    assert torch.equal(s_cpu["sums"]["mid"], torch.full((2, 2, 4), 5.0))


def test_check_doc_mps_zeros_catches_single_direction_and_allows_source_gt_zero() -> None:
    """_check_doc_mps_zeros catches partial-block single-row/col zeroing and skips layers < source."""
    mps = torch.device("mps")

    # R-lens: single zero row in layer 1 while other rows are nonzero -> must raise
    r_mat = torch.ones(3, 8, 8)
    r_mat[1, 5, :] = 0.0
    with pytest.raises(AsyncZeroRowsError):
        _check_doc_mps_zeros({"mid": r_mat}, mps, dim_batch=4, expect_nonzero=True, sweep_dim=-1)

    # S-lens: single zero column in layer 2 while other cols are nonzero -> must raise
    s_mat = torch.ones(3, 8, 8)
    s_mat[2, :, 3] = 0.0
    with pytest.raises(AsyncZeroRowsError):
        _check_doc_mps_zeros({"out": s_mat}, mps, dim_batch=4, expect_nonzero=True, sweep_dim=-2)

    # S-lens with source=2: layers 0 and 1 are all-zero, layer 2 is nonzero -> must pass
    s_src = torch.zeros(3, 8, 8)
    s_src[2] = 1.0
    _check_doc_mps_zeros(
        {"out": s_src},
        mps,
        dim_batch=4,
        expect_nonzero=True,
        sweep_dim=-2,
        skip_zero_layers={"out": {0, 1}},
    )

    # dim_batch=1 accepts genuine zero rows without raising
    _check_doc_mps_zeros({"mid": r_mat}, mps, dim_batch=1, expect_nonzero=True, sweep_dim=-1)


def test_read_metric_matrix_reuses_fp32_metric_pack_without_extra_eigh(monkeypatch: pytest.MonkeyPatch) -> None:
    """read_metric_matrix reuses from_cov's FP32 _metric_pack (only 1 eigh, norm-frame conditioning)."""
    torch.manual_seed(23)
    d = 16
    A = torch.randn(d, d)
    cov = (A @ A.T) / d + 0.05 * torch.eye(d)
    # Wide gamma dynamic range (Gemma-like conditioning)
    gamma = torch.logspace(-3, 3, d)
    S_fp32, L_fp32, _ = from_cov(cov, gamma)
    assert S_fp32.dtype == torch.float32
    assert L_fp32.dtype == torch.float32

    J = torch.randn(d, d)
    W_U = torch.randn(64, d)
    gram = readout_gram(W_U, final_norm_weight=torch.ones(d))

    eigh_calls = {"n": 0}
    real_eigh = torch.linalg.eigh

    def _spy_eigh(*args: object, **kwargs: object) -> object:
        eigh_calls["n"] += 1
        return real_eigh(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.linalg, "eigh", _spy_eigh)
    G = read_metric_matrix(J, S_fp32, gram, torch.zeros(d, d))
    assert eigh_calls["n"] == 1
    assert torch.isfinite(G).all()

    # Exact reference using L_fp32 directly
    S_fp64, _, _ = from_cov(cov.double(), gamma.double())
    G_ref = read_metric_matrix(J.double(), S_fp64, gram, torch.zeros(d, d, dtype=torch.float64)).float()
    assert torch.allclose(G, G_ref, atol=1e-4, rtol=1e-4)


def test_readout_gram_device_execution_matches_cpu() -> None:
    """readout_gram executes slices on requested device and matches exact CPU reference."""
    torch.manual_seed(29)
    V, d = 128, 16
    W_U = torch.randn(V, d, dtype=torch.bfloat16)
    gamma = torch.randn(d)
    kept = torch.arange(0, V, 2)

    g_cpu = readout_gram(W_U, kept=kept, final_norm_weight=gamma, centred=True, chunk=32, device="cpu")
    U = W_U[kept].float() * gamma.float()
    U = U - U.mean(dim=-1, keepdim=True)
    U = U - U.mean(dim=0, keepdim=True)
    g_ref = (U.double().T @ U.double())
    assert torch.allclose(g_cpu, g_ref, atol=1e-4, rtol=1e-4)

    if torch.backends.mps.is_available():
        g_mps = readout_gram(W_U, kept=kept, final_norm_weight=gamma, centred=True, chunk=32, device="mps")
        assert g_mps.device.type == "cpu" and g_mps.dtype == torch.float64
        assert torch.allclose(g_mps, g_cpu, atol=1e-4, rtol=1e-4)


def test_head_write_subspaces_skips_qkv_and_norm_offset_support() -> None:
    """head_write_subspaces does not touch Q/K/V weights, and units respect NormSpec.offset."""
    torch.manual_seed(31)
    d, H, hd = 12, 3, 4
    wo = torch.randn(d, H * hd)
    attn = AttentionSpec(wo=wo, n_heads=H, n_kv_heads=H, head_dim=hd, scaling=1.0)
    # wq=wk=wv=wqkv=None: head_write_subspaces must succeed without reading QKV!
    post_w = torch.randn(d)
    post_norm = SimpleNamespace(weight=post_w, eps=1e-6, centred=False, bias=None, offset=1.0)
    blk = BlockSpec(layer_idx=0, n1=NormSpec(weight=None), n2=None, mixer=attn, mlp=None, post1=post_norm)  # type: ignore[arg-type]

    W_O = head_write_subspaces(blk)
    expected = ((post_w + 1.0)[:, None] * wo).view(d, H, hd).permute(1, 0, 2).contiguous()
    assert torch.allclose(W_O, expected, atol=1e-6)


def test_layer_reads_softcap_buffered_matches_unbuffered(monkeypatch: pytest.MonkeyPatch) -> None:
    """layer_reads with softcap matches bit-identically between buffered and unbuffered paths."""
    torch.manual_seed(37)
    V, d, n = 64, 16, 12
    vecs = torch.randn(d, n)
    W_U = torch.randn(V, d)
    gamma = torch.ones(d)

    r_buf = layer_reads(vecs, W_U, gamma=gamma, softcap=30.0, k=5, kz=5, moments=True, chunk=4)
    monkeypatch.setattr(units_mod, "_SOFTCAP_LOGITS_CAP", 1)
    r_unbuf = layer_reads(vecs, W_U, gamma=gamma, softcap=30.0, k=5, kz=5, moments=True, chunk=4)

    for s in (1, -1):
        assert torch.equal(r_buf["ids"][s], r_unbuf["ids"][s])
        assert torch.equal(r_buf["zids"][s], r_unbuf["zids"][s])
        assert torch.allclose(r_buf["probs"][s], r_unbuf["probs"][s], atol=1e-6)
        assert torch.allclose(r_buf["z"][s], r_unbuf["z"][s], atol=1e-6)
    assert torch.allclose(r_buf["skew"], r_unbuf["skew"], atol=1e-6)
    assert torch.allclose(r_buf["kurt"], r_unbuf["kurt"], atol=1e-6)


def test_bundle_deduplicates_different_offset_storage_slices(tmp_path: Path) -> None:
    """save_bundle clones slices sharing underlying storage at different offsets cleanly."""
    base = torch.arange(16, dtype=torch.float32)
    a = base[:8]
    b = base[8:]
    assert a.data_ptr() != b.data_ptr()
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()

    out = tmp_path / "sliced.safetensors"
    save_bundle(out, {"a": a, "b": b}, LensBundleMeta(d_model=8, n_layers=1))
    loaded, _ = load_bundle(out)
    assert torch.equal(loaded["a"], a)
    assert torch.equal(loaded["b"], b)


def test_kl_chunked_large_vocab_fp32_parity_and_bf16_self_kl_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked large-vocab KL matches unchunked FP32 exactly (including +1000 logit shift) and KL(p||p)==0 on BF16."""
    torch.manual_seed(41)
    N, V, d, d_cand = 24, 193, 16, 12
    h_ref = torch.randn(N, d, dtype=torch.bfloat16)
    h_cand = (h_ref.float() + 0.15 * torch.randn(N, d)).bfloat16()
    reads = torch.randn(V, d, dtype=torch.bfloat16)
    cand_reads = torch.randn(V, d_cand, dtype=torch.bfloat16)

    # Unchunked reference (threshold huge)
    ent_u, expw_u = precompute_hidden_kl_ref_from_hidden(h_ref, reads)
    ent_uc, expw_uc = precompute_hidden_kl_ref_from_hidden(h_ref, reads, cand_reads=cand_reads)
    lse_u = hidden_lse(h_cand, reads)
    kl_self_u = kl_vec_hidden(h_ref, ent_u, expw_u, reads)
    kl_diff_u = kl_vec_hidden(h_cand, ent_u, expw_u, reads)
    ref_logits = h_ref.float() @ reads.float().T
    ent_lg_u, expw_lg_u = precompute_hidden_kl_ref(ref_logits, reads)

    # KL(p || p) == 0 on BF16 reads
    assert float(kl_self_u.max().item()) <= 1e-5

    # Lower threshold so vocab chunking runs across many chunks (v_step ~ 8)
    monkeypatch.setattr(kl_mod, "_READS_F32_CACHE_MAX_BYTES", 1024)
    ent_c, expw_c = precompute_hidden_kl_ref_from_hidden(h_ref, reads)
    ent_cc, expw_cc = precompute_hidden_kl_ref_from_hidden(h_ref, reads, cand_reads=cand_reads)
    lse_c = hidden_lse(h_cand, reads)
    kl_self_c = kl_vec_hidden(h_ref, ent_c, expw_c, reads)
    kl_diff_c = kl_vec_hidden(h_cand, ent_c, expw_c, reads)
    ent_lg_c, expw_lg_c = precompute_hidden_kl_ref(ref_logits, reads)

    assert float(kl_self_c.max().item()) <= 1e-5
    assert torch.allclose(ent_c, ent_u, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_c, expw_u, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_cc, ent_uc, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_cc, expw_uc, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_c, lse_u, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl_diff_c, kl_diff_u, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_lg_c, ent_lg_u, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_lg_c, expw_lg_u, atol=1e-5, rtol=1e-5)

    # Shift-invariance check (+1000 constant logit shift via bias coordinate)
    h_shift = torch.cat((h_ref.float(), torch.full((N, 1), 1000.0)), dim=-1).bfloat16()
    reads_shift = torch.cat((reads.float(), torch.ones(V, 1)), dim=-1).bfloat16()
    ent_s, _ = precompute_hidden_kl_ref_from_hidden(h_shift, reads_shift)
    assert torch.allclose(ent_s, ent_u, atol=1e-4, rtol=1e-4)


def test_fit_heads_rotary_flag_on_uniform_split_mask() -> None:
    """fit_heads attaches 'rotary' bool vector even when split_mask is all-True or all-False."""
    torch.manual_seed(43)
    N, H, hd = 512, 2, 4
    X = torch.randn(N, H, hd).pow(3)
    parity = torch.arange(N) % 2

    all_ro = fit_heads(X, parity, split_mask=torch.ones(hd, dtype=torch.bool), split_name="rotary")
    all_no = fit_heads(X, parity, split_mask=torch.zeros(hd, dtype=torch.bool), split_name="rotary")
    assert all(torch.equal(d["rotary"], torch.ones(hd, dtype=torch.bool)) for d in all_ro)
    assert all(torch.equal(d["rotary"], torch.zeros(hd, dtype=torch.bool)) for d in all_no)


def _make_nonbar_spec(
    *, d: int = 8, n_layers: int = 3, parallel: bool = False, seed: int = 53
) -> StackSpec:
    g = torch.Generator().manual_seed(seed)
    blocks = []
    for l_idx in range(n_layers):
        attn = AttentionSpec(
            wq=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wk=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wv=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wo=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=d // 2,
            scaling=0.5,
        )
        mlp = DenseMLPSpec(
            wg=torch.randn((10, d), generator=g, dtype=torch.float64) * 0.2,
            wu=None if parallel else torch.randn((10, d), generator=g, dtype=torch.float64) * 0.2,
            wd=torch.randn((d, 10), generator=g, dtype=torch.float64) * 0.2,
        )
        blocks.append(
            BlockSpec(
                layer_idx=l_idx,
                mixer=attn,
                mlp=mlp,
                n1=NormSpec(weight=torch.ones(d, dtype=torch.float64), centred=parallel),
                n2=NormSpec(weight=torch.ones(d, dtype=torch.float64), centred=parallel),
                parallel=parallel,
            )
        )
    return StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=torch.randn((16, d), generator=g, dtype=torch.float64) * 0.3,
        final_norm=NormSpec(weight=torch.ones(d, dtype=torch.float64), centred=parallel),
    )


def test_s_lens_doc_retry_with_precomputed_partial_maps() -> None:
    """Proves s_lens_doc retry computes max_layer = len(maps) - 1 cleanly for partial maps."""
    torch.manual_seed(47)
    spec = _make_nonbar_spec(d=8, n_layers=3, parallel=False, seed=47)
    ids = torch.randint(0, 16, (8,))

    for n_maps in (3, 2):  # full stack and partial (L - 1)
        maps_ref = linearize(spec, ids, skip_first=0, drop_last=False, max_layer=n_maps - 1)
        acc_ref = Accumulator({"mid": n_maps, "out": n_maps}, 8)
        s_lens_doc(spec, ids, acc_ref, 0, skip_first=0, drop_last=False, maps=list(maps_ref), consume=False)

        maps_retry = list(maps_ref)
        acc_retry = Accumulator({"mid": n_maps, "out": n_maps}, 8)
        calls = {"n": 0}

        def _flaky_cancel() -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                maps_retry[0] = None  # type: ignore[call-overload]
                raise AsyncZeroRowsError("simulated retry after partial consume")

        s_lens_doc(
            spec,
            ids,
            acc_retry,
            0,
            skip_first=0,
            drop_last=False,
            dim_batch=4,
            maps=maps_retry,  # type: ignore[arg-type]
            consume=True,
            cancel_check=_flaky_cancel,
        )
        assert calls["n"] > 1
        assert torch.allclose(acc_retry.mean("mid"), acc_ref.mean("mid"), atol=1e-12, rtol=1e-12)
        assert torch.allclose(acc_retry.mean("out"), acc_ref.mean("out"), atol=1e-12, rtol=1e-12)


def test_first_layer_mixer_oom_retries_cleanly_without_dirty_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deferred per-layer doc_out.add lets first-layer mixer OOM halve dim_batch cleanly when staged=False."""
    torch.manual_seed(53)
    d = 8
    ids = torch.randint(0, 16, (8,))

    # 1. Contracted non-parallel _r_lens_sweep (staged=False on CPU)
    std_spec = _make_nonbar_spec(d=d, n_layers=3, parallel=False, seed=53)
    acc_ref = Accumulator({"out": 3, "mid": 3, "in": 3}, d)
    r_lens_doc(std_spec, ids, acc_ref, 0, skip_first=0, drop_last=False, dim_batch=2, compile_steps=False)

    real_r_mix = transport_mod._r_mix_step
    seen_r: list[int] = []

    def _oom_first_r_mix(m, g, rw, mix8=None, seed=None):  # type: ignore[no-untyped-def]
        b = int(g.shape[0])
        seen_r.append(b)
        if b > 2:
            raise RuntimeError("CUDA out of memory")
        return real_r_mix(m, g, rw, mix8, seed)

    monkeypatch.setattr(transport_mod, "_r_mix_step", _oom_first_r_mix)
    acc_retry = Accumulator({"out": 3, "mid": 3, "in": 3}, d)
    r_lens_doc(std_spec, ids, acc_retry, 0, skip_first=0, drop_last=False, dim_batch=4, compile_steps=False)
    assert seen_r[0] == 4 and 2 in seen_r
    assert acc_retry.n_docs == [1, 0]
    for kind in ("out", "mid", "in"):
        assert torch.allclose(acc_retry.mean(kind), acc_ref.mean(kind), atol=1e-12, rtol=1e-12)

    # 2. Parallel _s_lens_sweep (staged=False on CPU)
    par_spec = _make_nonbar_spec(d=d, n_layers=3, parallel=True, seed=55)
    acc_s_ref = Accumulator({"mid": 3, "out": 3}, d)
    s_lens_doc(par_spec, ids, acc_s_ref, 0, skip_first=0, drop_last=False, dim_batch=2, compile_steps=False)

    real_s_par = transport_mod._s_mix_par_step
    seen_s: list[int] = []

    def _oom_first_s_par(m, x, mix8=None, seed=None):  # type: ignore[no-untyped-def]
        b = int(x.shape[0])
        seen_s.append(b)
        if b > 2:
            raise RuntimeError("CUDA out of memory")
        return real_s_par(m, x, mix8, seed)

    monkeypatch.setattr(transport_mod, "_s_mix_par_step", _oom_first_s_par)
    acc_s_retry = Accumulator({"mid": 3, "out": 3}, d)
    s_lens_doc(par_spec, ids, acc_s_retry, 0, skip_first=0, drop_last=False, dim_batch=4, compile_steps=False)
    assert seen_s[0] == 4 and 2 in seen_s
    assert acc_s_retry.n_docs == [1, 0]
    for kind in ("mid", "out"):
        assert torch.allclose(acc_s_retry.mean(kind), acc_s_ref.mean(kind), atol=1e-12, rtol=1e-12)

    # 3. _r_lens_bar (staged=False on CPU)
    T = 6
    g = torch.Generator().manual_seed(59)
    blocks = []
    for l_idx in range(2):
        attn = AttentionSpec(
            wq=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wk=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wv=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wo=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=4,
            scaling=0.5,
        )
        mlp = DenseMLPSpec(
            wg=torch.randn((10, d), generator=g, dtype=torch.float64) * 0.2,
            wu=torch.randn((10, d), generator=g, dtype=torch.float64) * 0.2,
            wd=torch.randn((d, 10), generator=g, dtype=torch.float64) * 0.2,
        )
        attn_r = (
            RouterSpec(
                query=torch.randn((d,), generator=g, dtype=torch.float64) * 0.3,
                bias=torch.randn((2,), generator=g, dtype=torch.float64) * 0.2,
            )
            if l_idx == 1
            else None
        )
        mlp_r = RouterSpec(
            query=torch.randn((d,), generator=g, dtype=torch.float64) * 0.3,
            bias=torch.randn((2,), generator=g, dtype=torch.float64) * 0.2,
        )
        blocks.append(
            BlockSpec(
                layer_idx=l_idx,
                mixer=attn,
                mlp=mlp,
                n1=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
                n2=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
                attn_router=attn_r,
                mlp_router=mlp_r,
                opens_cell=(l_idx == 0),
                closes_cell=(l_idx == 1),
            )
        )
    bar_spec = StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=torch.randn((16, d), generator=g, dtype=torch.float64) * 0.3,
        final_norm=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
        readout_router=RouterSpec(
            query=torch.randn((d,), generator=g, dtype=torch.float64) * 0.3,
            bias=torch.randn((2,), generator=g, dtype=torch.float64) * 0.2,
        ),
    )
    bar_ids = torch.randint(0, 16, (T,))
    acc_bar_ref = Accumulator({"out": 2, "mid": 2, "attn": 2, "in": 2}, d)
    r_lens_doc(bar_spec, bar_ids, acc_bar_ref, 0, skip_first=0, drop_last=False, dim_batch=2, compile_steps=False)

    real_bar_mix = transport_mod._r_bar_mix_step
    seen_bar: list[int] = []

    def _oom_first_bar_mix(m, g_t, gain, rw, mix8=None, seed=None):  # type: ignore[no-untyped-def]
        b = int(g_t.shape[0])
        seen_bar.append(b)
        if b > 2:
            raise RuntimeError("CUDA out of memory")
        return real_bar_mix(m, g_t, gain, rw, mix8, seed)

    monkeypatch.setattr(transport_mod, "_r_bar_mix_step", _oom_first_bar_mix)
    acc_bar_retry = Accumulator({"out": 2, "mid": 2, "attn": 2, "in": 2}, d)
    r_lens_doc(bar_spec, bar_ids, acc_bar_retry, 0, skip_first=0, drop_last=False, dim_batch=4, compile_steps=False)
    assert seen_bar[0] == 4 and 2 in seen_bar
    assert acc_bar_retry.n_docs == [1, 0]
    for kind in ("out", "mid", "attn", "in"):
        assert torch.allclose(acc_bar_retry.mean(kind), acc_bar_ref.mean(kind), atol=1e-12, rtol=1e-12)


def test_kl_online_ref_chunk_leading_neg_inf_vocab_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leading all -inf vocab chunk followed by finite chunks produces zero NaNs and exact parity."""
    torch.manual_seed(61)
    N, V, d, d_cand = 12, 24, 8, 6
    hc = torch.randn(N, d, dtype=torch.float32)
    hc[:, 0] = 1e4  # 1e4 * -1e38 -> -inf in fp32
    reads = torch.randn(V, d, dtype=torch.float32)
    reads[:8, 0] = -1e38
    reads[8:, 0] = 0.0
    cand_reads = torch.randn(V, d_cand, dtype=torch.float32)

    # Verify leading chunks (v_step=4 -> first 2 chunks) are all -inf and tail is finite
    logits_full = hc @ reads.T
    assert torch.isneginf(logits_full[:, :8]).all()
    assert torch.isfinite(logits_full[:, 8:]).all()

    lp = torch.nn.functional.log_softmax(logits_full, dim=-1)
    p = lp.exp()
    ent_ref = -(p * torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))).sum(dim=-1)
    expw_ref = p @ cand_reads
    expw_self_ref = p @ reads

    ent_c, expw_c = kl_mod._online_ref_chunk(hc, reads, cand_reads, torch.float32, v_step=4)
    assert torch.isfinite(ent_c).all() and torch.isfinite(expw_c).all()
    assert torch.allclose(ent_c, ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_c, expw_ref, atol=1e-5, rtol=1e-5)

    ent_self, expw_self = kl_mod._online_ref_chunk(hc, reads, None, torch.float32, v_step=4)
    assert torch.isfinite(ent_self).all() and torch.isfinite(expw_self).all()
    assert torch.allclose(ent_self, ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_self, expw_self_ref, atol=1e-5, rtol=1e-5)

    # End-to-end precompute_hidden_kl_ref_from_hidden with BF16 reads forcing vocab chunking
    reads_bf16 = reads.bfloat16()
    cand_bf16 = cand_reads.bfloat16()
    hc_bf16 = hc.bfloat16()
    logits_bf16 = hc_bf16.float() @ reads_bf16.float().T
    assert torch.isneginf(logits_bf16[:, :8]).all()
    assert torch.isfinite(logits_bf16[:, 8:]).all()
    lp_b = torch.nn.functional.log_softmax(logits_bf16, dim=-1)
    p_b = lp_b.exp()
    ent_b_ref = -(p_b * torch.where(torch.isfinite(lp_b), lp_b, torch.zeros_like(lp_b))).sum(dim=-1)
    expw_b_ref = p_b @ cand_bf16.float()

    monkeypatch.setattr(kl_mod, "_READS_F32_CACHE_MAX_BYTES", 256)
    ent_e2e, expw_e2e = precompute_hidden_kl_ref_from_hidden(hc_bf16, reads_bf16, cand_reads=cand_bf16)
    assert torch.isfinite(ent_e2e).all() and torch.isfinite(expw_e2e).all()
    assert torch.allclose(ent_e2e, ent_b_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_e2e, expw_b_ref, atol=1e-5, rtol=1e-5)


def test_transport_tensor_gain_no_dynamo_graph_breaks() -> None:
    """0-D tensor branch gains must trace cleanly under torch._dynamo with zero graph breaks."""
    from relp.layers import slice_mlp

    torch.manual_seed(67)
    d = 8
    spec = _make_nonbar_spec(d=d, n_layers=1, parallel=False, seed=67)
    b0 = spec.blocks[0]
    spec_t = StackSpec(
        blocks=(
            BlockSpec(
                layer_idx=b0.layer_idx,
                mixer=b0.mixer,
                mlp=b0.mlp,
                n1=b0.n1,
                n2=b0.n2,
                attn_gain=torch.tensor(0.75, dtype=torch.float32),
                mlp_gain=torch.tensor(1.25, dtype=torch.float32),
            ),
        ),
        d_model=spec.d_model,
        embed_weight=spec.embed_weight,
        final_norm=spec.final_norm,
    )
    ids = torch.randint(0, 16, (6,))
    maps = linearize(spec_t, ids, skip_first=0, drop_last=False)
    m = maps[0]
    assert isinstance(m.attn_gain, torch.Tensor) and isinstance(m.mlp_gain, torch.Tensor)
    N = m.n_rows
    X = torch.randn((4, N, d), dtype=torch.float64)
    rw = torch.ones(N, dtype=torch.float64)
    c = slice_mlp(m, 0, N)

    exp_s_mlp = torch._dynamo.explain(transport_mod._s_mlp_step)(c, X, rw, m.mlp_gain)
    assert exp_s_mlp.graph_break_count == 0
    exp_r_mlp = torch._dynamo.explain(transport_mod._r_mlp_step)(c, X, rw, m.mlp_gain)
    assert exp_r_mlp.graph_break_count == 0
    exp_s_mix = torch._dynamo.explain(transport_mod._s_mix_step)(m, X, rw)
    assert exp_s_mix.graph_break_count == 0
    exp_r_mix = torch._dynamo.explain(transport_mod._r_mix_step)(m, X, rw)
    assert exp_r_mix.graph_break_count == 0

    # End-to-end R/S sweep with 0-D tensor gains matches float-gain reference.
    spec_f = StackSpec(
        blocks=(
            BlockSpec(
                layer_idx=b0.layer_idx,
                mixer=b0.mixer,
                mlp=b0.mlp,
                n1=b0.n1,
                n2=b0.n2,
                attn_gain=0.75,
                mlp_gain=1.25,
            ),
        ),
        d_model=spec.d_model,
        embed_weight=spec.embed_weight,
        final_norm=spec.final_norm,
    )
    acc_t = Accumulator({"mid": 1, "out": 1}, d)
    acc_f = Accumulator({"mid": 1, "out": 1}, d)
    s_lens_doc(spec_t, ids, acc_t, 0, skip_first=0, drop_last=False, compile_steps=False)
    s_lens_doc(spec_f, ids, acc_f, 0, skip_first=0, drop_last=False, compile_steps=False)
    assert torch.allclose(acc_t.mean("mid"), acc_f.mean("mid"), atol=1e-12)
    assert torch.allclose(acc_t.mean("out"), acc_f.mean("out"), atol=1e-12)


# ---------------------------------------------------------------------------
# Standalone Performance & Correctness Audit regression tests
# ---------------------------------------------------------------------------


def _make_moe_spec(*, d: int = 8, n_layers: int = 2, seed: int = 71) -> StackSpec:
    g = torch.Generator().manual_seed(seed)
    blocks = []
    for l_idx in range(n_layers):
        attn = AttentionSpec(
            wq=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wk=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wv=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wo=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=d // 2,
            scaling=0.5,
        )
        moe = MoESpec(
            router_w=torch.randn((3, d), generator=g, dtype=torch.float64) * 0.4,
            top_k=2,
            norm_topk_prob=True,
            gate_up_proj=torch.randn((3, 8, d), generator=g, dtype=torch.float64) * 0.2,
            down_proj=torch.randn((3, d, 4), generator=g, dtype=torch.float64) * 0.2,
            act_name="silu",
            shared_expert=DenseMLPSpec(
                wg=torch.randn((4, d), generator=g, dtype=torch.float64) * 0.2,
                wu=torch.randn((4, d), generator=g, dtype=torch.float64) * 0.2,
                wd=torch.randn((d, 4), generator=g, dtype=torch.float64) * 0.2,
            ),
            shared_expert_gate_w=torch.randn((1, d), generator=g, dtype=torch.float64) * 0.2,
        )
        blocks.append(
            BlockSpec(
                layer_idx=l_idx,
                mixer=attn,
                mlp=moe,
                n1=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
                n2=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
            )
        )
    return StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=torch.randn((16, d), generator=g, dtype=torch.float64) * 0.3,
        final_norm=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
    )


def _make_bar_spec(
    *,
    d: int = 8,
    opens_flags: tuple[bool, ...] = (True, False),
    closes_flags: tuple[bool, ...] = (False, True),
    seed: int = 73,
) -> StackSpec:
    assert len(opens_flags) == len(closes_flags)
    g = torch.Generator().manual_seed(seed)
    blocks = []
    n_bank = 1
    has_partial = False
    for l_idx, (op, cl) in enumerate(zip(opens_flags, closes_flags, strict=True)):
        attn = AttentionSpec(
            wq=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wk=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wv=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            wo=torch.randn((d, d), generator=g, dtype=torch.float64) * 0.2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=d // 2,
            scaling=0.5,
        )
        mlp = DenseMLPSpec(
            wg=torch.randn((10, d), generator=g, dtype=torch.float64) * 0.2,
            wu=torch.randn((10, d), generator=g, dtype=torch.float64) * 0.2,
            wd=torch.randn((d, 10), generator=g, dtype=torch.float64) * 0.2,
        )
        eff_open = op or (not has_partial)
        attn_slots = n_bank if eff_open else (n_bank + 1)
        attn_r = (
            RouterSpec(
                query=torch.randn((d,), generator=g, dtype=torch.float64) * 0.3,
                bias=torch.randn((attn_slots,), generator=g, dtype=torch.float64) * 0.2,
            )
            if l_idx > 0
            else None
        )
        mlp_slots = n_bank + 1
        mlp_r = RouterSpec(
            query=torch.randn((d,), generator=g, dtype=torch.float64) * 0.3,
            bias=torch.randn((mlp_slots,), generator=g, dtype=torch.float64) * 0.2,
        )
        blocks.append(
            BlockSpec(
                layer_idx=l_idx,
                mixer=attn,
                mlp=mlp,
                n1=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
                n2=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
                attn_router=attn_r,
                mlp_router=mlp_r,
                attn_gain=0.85,
                mlp_gain=0.95,
                opens_cell=op,
                closes_cell=cl,
            )
        )
        if cl:
            n_bank += 1
            has_partial = False
        else:
            has_partial = True
    ro_slots = n_bank + (1 if has_partial else 0)
    return StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=torch.randn((16, d), generator=g, dtype=torch.float64) * 0.3,
        final_norm=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
        readout_router=RouterSpec(
            query=torch.randn((d,), generator=g, dtype=torch.float64) * 0.3,
            bias=torch.randn((ro_slots,), generator=g, dtype=torch.float64) * 0.2,
        ),
    )


@pytest.mark.parametrize("kind", ["standard", "parallel", "moe", "bar"])
@pytest.mark.parametrize("k_outer", [3, 4])
def test_outer_tiled_layer_major_sweeps_exact_fp64_parity_and_consume(
    kind: str,
    k_outer: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outer-tiled (k_outer < d) S/R sweeps match single-pass (< 1e-12 FP64) with consume=True."""
    torch.manual_seed(79)
    d = 8
    ids = torch.randint(0, 16, (7,))
    if kind == "standard":
        spec = _make_nonbar_spec(d=d, n_layers=3, parallel=False, seed=79)
    elif kind == "parallel":
        spec = _make_nonbar_spec(d=d, n_layers=3, parallel=True, seed=81)
    elif kind == "moe":
        spec = _make_moe_spec(d=d, n_layers=2, seed=83)
    else:
        spec = _make_bar_spec(d=d, opens_flags=(True, False), closes_flags=(False, True), seed=85)

    L = spec.n_layers
    s_targets = {"mid": L, "out": L}
    r_targets = {"out": L, "mid": L, "attn": L, "in": L} if kind == "bar" else {"out": L - 1, "mid": L, "in": L}

    # Single-pass reference
    acc_s_ref = Accumulator(s_targets, d, dtype=torch.float64)
    acc_r_ref = Accumulator(r_targets, d, dtype=torch.float64)
    s_lens_doc(spec, ids, acc_s_ref, 0, skip_first=0, drop_last=False, dim_batch=4, compile_steps=False)
    r_lens_doc(spec, ids, acc_r_ref, 0, skip_first=0, drop_last=False, dim_batch=4, compile_steps=False)

    # Outer-tiled with precomputed maps + consume=True (must consume ONLY on final outer pass!)
    maps_s = linearize(spec, ids, skip_first=0, drop_last=False)
    maps_r = linearize(spec, ids, skip_first=0, drop_last=False)
    acc_s_tile = Accumulator(s_targets, d, dtype=torch.float64)
    acc_r_tile = Accumulator(r_targets, d, dtype=torch.float64)

    monkeypatch.setattr(transport_mod, "_MAX_OUTER_DIRS", k_outer)
    s_lens_doc(
        spec,
        ids,
        acc_s_tile,
        0,
        skip_first=0,
        drop_last=False,
        dim_batch=4,
        maps=maps_s,
        consume=True,
        compile_steps=False,
    )
    r_lens_doc(
        spec,
        ids,
        acc_r_tile,
        0,
        skip_first=0,
        drop_last=False,
        dim_batch=4,
        maps=maps_r,
        consume=True,
        compile_steps=False,
    )

    assert len(maps_s) == 0 and len(maps_r) == 0
    assert acc_s_tile.n_docs == [1, 0] and acc_r_tile.n_docs == [1, 0]
    assert acc_s_tile.weights == acc_s_ref.weights and acc_r_tile.weights == acc_r_ref.weights
    for t in s_targets:
        assert torch.allclose(acc_s_tile.mean(t), acc_s_ref.mean(t), atol=1e-12, rtol=1e-12)
    for t in r_targets:
        assert torch.allclose(acc_r_tile.mean(t), acc_r_ref.mean(t), atol=1e-12, rtol=1e-12)


def test_outer_tile_oom_retry_shrinks_k_outer_and_cuda_sizing(monkeypatch: pytest.MonkeyPatch) -> None:
    """OOM during [k_outer, N, d] allocation halves k_outer and succeeds; CUDA sizing formula is exact."""
    torch.manual_seed(89)
    d = 8
    ids = torch.randint(0, 16, (6,))
    spec = _make_nonbar_spec(d=d, n_layers=2, parallel=False, seed=89)

    acc_s_ref = Accumulator({"mid": 2, "out": 2}, d, dtype=torch.float64)
    acc_r_ref = Accumulator({"out": 1, "mid": 2, "in": 2}, d, dtype=torch.float64)
    s_lens_doc(spec, ids, acc_s_ref, 0, skip_first=0, drop_last=False, dim_batch=2, compile_steps=False)
    r_lens_doc(spec, ids, acc_r_ref, 0, skip_first=0, drop_last=False, dim_batch=2, compile_steps=False)

    real_seed = transport_mod._seed
    seen_s: list[int] = []

    def _oom_large_seed_s(b, N, d_in, start, device, dtype):  # type: ignore[no-untyped-def]
        seen_s.append(int(b))
        if b > 3:
            raise torch.OutOfMemoryError("simulated [k_outer, N, d] OOM")
        return real_seed(b, N, d_in, start, device, dtype)

    monkeypatch.setattr(transport_mod, "_seed", _oom_large_seed_s)
    acc_s_retry = Accumulator({"mid": 2, "out": 2}, d, dtype=torch.float64)
    # Even with dim_batch=1, OOM retry MUST shrink k_outer (8 -> 4 -> 2)!
    s_lens_doc(spec, ids, acc_s_retry, 0, skip_first=0, drop_last=False, dim_batch=1, compile_steps=False)
    assert seen_s[:3] == [8, 4, 2]
    assert acc_s_retry.n_docs == [1, 0]
    for t in ("mid", "out"):
        assert torch.allclose(acc_s_retry.mean(t), acc_s_ref.mean(t), atol=1e-12, rtol=1e-12)

    seen_r: list[int] = []

    def _oom_large_seed_r(b, N, d_in, start, device, dtype):  # type: ignore[no-untyped-def]
        seen_r.append(int(b))
        if b > 3:
            raise torch.OutOfMemoryError("simulated R [k_outer, N, d] OOM")
        return real_seed(b, N, d_in, start, device, dtype)

    monkeypatch.setattr(transport_mod, "_seed", _oom_large_seed_r)
    acc_r_retry = Accumulator({"out": 1, "mid": 2, "in": 2}, d, dtype=torch.float64)
    r_lens_doc(spec, ids, acc_r_retry, 0, skip_first=0, drop_last=False, dim_batch=4, compile_steps=False)
    assert seen_r[:3] == [8, 4, 2]
    assert acc_r_retry.n_docs == [1, 0]
    for t in ("out", "mid", "in"):
        assert torch.allclose(acc_r_retry.mean(t), acc_r_ref.mean(t), atol=1e-12, rtol=1e-12)

    # Verify _outer_tile CUDA VRAM sizing formula directly via mocked mem_get_info
    class _DummyCtx:
        def __init__(self, _dev: object) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: object) -> None:
            return None

    fake_cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "device", _DummyCtx)

    # 80 GB avail, d=5120, N=4096, bf16 (2 B), n_bufs=1 -> per_dir=41.94 MB, 0.50*80 GB = 40 GB -> raw_k=953 -> 928 (b_eff=32)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (80 * 10**9, 80 * 10**9))
    assert transport_mod._outer_tile(5120, 4096, 5120, 1, torch.bfloat16, fake_cuda, 256) == 928
    # Must NEVER clamp upward above raw_k when raw_k < b_eff (e.g. 20 GiB free, BAR n_bufs=10, d=4096, N=2048 -> raw_k=64 -> 64; 10 GiB -> raw_k=32 -> 32; 5 GiB -> raw_k=16 -> 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (20 * 1024**3, 24 * 1024**3))
    assert transport_mod._outer_tile(4096, 2048, 4096, 10, torch.bfloat16, fake_cuda, 256) == 64
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (5 * 1024**3, 24 * 1024**3))
    assert transport_mod._outer_tile(4096, 2048, 4096, 10, torch.bfloat16, fake_cuda, 256) == 16
    # Single-pass when all directions fit (T=128)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (80 * 10**9, 80 * 10**9))
    assert transport_mod._outer_tile(5120, 128, 5120, 1, torch.bfloat16, fake_cuda, 256) == 5120
    # Respects explicit cap from OOM retry
    assert transport_mod._outer_tile(5120, 4096, 5120, 1, torch.bfloat16, fake_cuda, 256, max_outer_dirs=128) == 128


@pytest.mark.parametrize(
    ("opens_flags", "closes_flags"),
    [
        ((False, False), (True, True)),
        ((False, False, False), (False, True, False)),
    ],
)
def test_r_lens_bar_opens_cell_false_on_partial_none_matches_brute_force(
    opens_flags: tuple[bool, ...],
    closes_flags: tuple[bool, ...],
) -> None:
    """_r_lens_bar replays effective opens when opens_cell=False on partial is None, matching autograd Jacobian."""
    torch.manual_seed(97)
    d = 8
    T = 5
    spec = _make_bar_spec(d=d, opens_flags=opens_flags, closes_flags=closes_flags, seed=97)
    ids = torch.randint(0, 16, (T,))
    assert spec.embed_weight is not None
    L = spec.n_layers

    h0 = spec.embed_weight[ids].unsqueeze(0).detach()
    t_idx = torch.arange(T)[:, None]
    s_idx = torch.arange(T)[None, :]
    causal = (s_idx <= t_idx).unsqueeze(0).unsqueeze(0)

    def _bar_forward(deltas: dict[tuple[str, int], torch.Tensor]) -> torch.Tensor:
        bank: list[torch.Tensor] = [h0]
        partial: torch.Tensor | None = None
        for blk in spec.blocks:
            i = blk.layer_idx
            attn_srcs = bank if (blk.opens_cell or partial is None) else [*bank, partial]
            h_a = relp_bar_router(blk.attn_router, attn_srcs, rules="relp") if blk.attn_router is not None else attn_srcs[0]
            h_a = h_a + deltas[("in", i)]
            assert blk.mixer is not None and isinstance(blk.mixer, AttentionSpec)
            x1 = relp_norm(h_a, blk.n1, rules="relp")
            sx1 = relp_norm(h_a, blk.n1, rules="standard")
            a = relp_attention(x1, blk.mixer, scores_x=sx1, mask=causal, rules="relp") * blk.attn_gain
            partial = a if (blk.opens_cell or partial is None) else (partial + a)
            partial = partial + deltas[("attn", i)]
            h_mid = relp_bar_router(blk.mlp_router, [*bank, partial], rules="relp") if blk.mlp_router is not None else partial
            h_mid = h_mid + deltas[("mid", i)]
            assert blk.mlp is not None and isinstance(blk.mlp, DenseMLPSpec)
            x2 = relp_norm(h_mid, blk.n2, rules="relp")
            z = relp_swiglu(x2, blk.mlp, rules="relp") * blk.mlp_gain
            partial = partial + z + deltas[("out", i)]
            if blk.closes_cell:
                bank.append(partial)
                partial = None
        final_srcs = bank if partial is None else [*bank, partial]
        assert spec.readout_router is not None
        return relp_bar_router(spec.readout_router, final_srcs, rules="relp")

    probe_keys = [(k, l) for k in ("out", "mid", "attn", "in") for l in range(L)]
    ref = {k: torch.zeros(L, d, d, dtype=torch.float64) for k in ("out", "mid", "attn", "in")}
    for c in range(d):
        deltas = {pk: torch.zeros(1, T, d, dtype=torch.float64, requires_grad=True) for pk in probe_keys}
        h_fin = _bar_forward(deltas)
        val = h_fin[0, :, c].sum() / float(T)
        grads = torch.autograd.grad(val, [deltas[pk] for pk in probe_keys])
        for (kind, l_idx), g_t in zip(probe_keys, grads, strict=True):
            ref[kind][l_idx, c] = g_t[0].sum(dim=0)

    # Compare single-pass and outer-tiled (k_outer=3)
    for k_outer in (None, 3):
        acc = Accumulator({"out": L, "mid": L, "attn": L, "in": L}, d, dtype=torch.float64)
        r_lens_doc(
            spec,
            ids,
            acc,
            0,
            skip_first=0,
            drop_last=False,
            dim_batch=4,
            compile_steps=False,
            _max_outer_dirs=k_outer,
        )
        for kind in ("out", "mid", "attn", "in"):
            assert torch.allclose(acc.mean(kind), ref[kind], atol=1e-11, rtol=1e-11)


def test_fit_rs_lenses_offload_uses_skip_blocks_and_matches_non_offloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fit_rs_lenses on an offloaded module calls from_module(..., skip_blocks=True) and matches non-offloaded."""
    torch.manual_seed(101)
    cfg = OrganismConfig(
        arch="btga",
        vocab_size=16,
        output_size=16,
        seq_len=8,
        d_model=8,
        n_layers=3,
        n_heads=2,
        mlp_dim=16,
        causal=True,
        pos_embed=False,
    )
    model_plain = BTGATransformer(cfg).double().eval()
    model_off = BTGATransformer(cfg).double().eval()
    model_off.load_state_dict(model_plain.state_dict())
    offload(model_off, device="cpu", keep=1)
    ids = torch.randint(0, 16, (2, 8))

    ref = fit_rs_lenses(
        model_plain, ids, first=0, drop_last=False, penultimate_r=False, dim_batch=4, compile_steps=False
    )

    skip_flags: list[bool] = []
    real_from_module = transport_mod.from_module

    def _spy_from_module(mod, *, skip_blocks=False):  # type: ignore[no-untyped-def]
        skip_flags.append(bool(skip_blocks))
        return real_from_module(mod, skip_blocks=skip_blocks)

    monkeypatch.setattr(transport_mod, "from_module", _spy_from_module)
    got = fit_rs_lenses(
        model_off, ids, first=0, drop_last=False, penultimate_r=False, dim_batch=4, compile_steps=False
    )

    assert skip_flags == [True]
    assert got.R_in is not None and ref.R_in is not None
    assert got.gamma_in is not None and ref.gamma_in is not None
    assert got.gamma_mid is not None and ref.gamma_mid is not None
    assert torch.allclose(got.S_mid, ref.S_mid, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.S_out, ref.S_out, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.R_mid, ref.R_mid, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.R_in, ref.R_in, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.R_out, ref.R_out, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.cov_in, ref.cov_in, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.cov_mid, ref.cov_mid, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.gamma_in, ref.gamma_in, atol=1e-12, rtol=1e-12)
    assert torch.allclose(got.gamma_mid, ref.gamma_mid, atol=1e-12, rtol=1e-12)
    assert got.split_half.keys() == ref.split_half.keys()
    for key in ref.split_half:
        assert got.split_half[key] == pytest.approx(ref.split_half[key], rel=1e-10, abs=1e-12)


def test_kl_neg_inf_logits_zero_nans_and_preserves_pos_inf() -> None:
    """kl_vec, precompute_hidden_kl_ref, and unchunked precompute_hidden_kl_ref_from_hidden guard 0*(-inf)=NaN."""
    torch.manual_seed(103)
    N, V, d = 6, 12, 8
    ref_logits = torch.randn(N, V, dtype=torch.float32)
    cand_logits = torch.randn(N, V, dtype=torch.float32)

    # Row 0: ref has -inf where cand is finite -> finite KL, no NaN
    ref_logits[0, :4] = float("-inf")
    # Row 1: both ref and cand have -inf on same tokens -> finite KL, no NaN
    ref_logits[1, :4] = float("-inf")
    cand_logits[1, :4] = float("-inf")
    # Row 2: p_ref > 0 where cand is -inf -> +inf MUST be preserved
    cand_logits[2, 0] = float("-inf")

    kv = kl_vec(ref_logits, cand_logits)
    assert not torch.isnan(kv).any()
    assert torch.isfinite(kv[:2]).all() and torch.isfinite(kv[3:]).all()
    assert torch.isposinf(kv[2])

    # Also with explicit ref_lse
    ref_lse = torch.logsumexp(ref_logits, dim=-1, keepdim=True)
    kv_lse = kl_vec(ref_logits, cand_logits, ref_lse=ref_lse)
    assert not torch.isnan(kv_lse).any()
    assert torch.allclose(kv_lse[:2], kv[:2], atol=1e-6)
    assert torch.isposinf(kv_lse[2])

    # Reference KL on finite support for rows 0 and 1
    lp0 = torch.nn.functional.log_softmax(ref_logits[0, 4:], dim=-1)
    lq0 = torch.nn.functional.log_softmax(cand_logits[0], dim=-1)[4:]
    assert torch.allclose(kv[0], (lp0.exp() * (lp0 - lq0)).sum(), atol=1e-6)

    reads = torch.randn(V, d, dtype=torch.float32)
    ent_lg, expw_lg = precompute_hidden_kl_ref(ref_logits, reads)
    assert torch.isfinite(ent_lg).all() and torch.isfinite(expw_lg).all()
    ent0_ref = -(lp0.exp() * lp0).sum()
    assert torch.allclose(ent_lg[0], ent0_ref, atol=1e-6)

    # Unchunked precompute_hidden_kl_ref_from_hidden with -inf logits
    h = torch.randn(N, d, dtype=torch.float32)
    h[:, 0] = 1e4
    reads_inf = torch.randn(V, d, dtype=torch.float32)
    reads_inf[:4, 0] = -1e38
    reads_inf[4:, 0] = 0.0
    assert torch.isneginf((h @ reads_inf.T)[:, :4]).all()
    ent_h, expw_h = precompute_hidden_kl_ref_from_hidden(h, reads_inf)
    assert torch.isfinite(ent_h).all() and torch.isfinite(expw_h).all()
    lp_fin = torch.nn.functional.log_softmax((h @ reads_inf.T)[:, 4:], dim=-1)
    assert torch.allclose(ent_h, -(lp_fin.exp() * lp_fin).sum(dim=-1), atol=1e-5)


def test_kl_outer_vocab_inner_pos_casts_reads_once_per_vocab_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked hidden_lse, kl_vec_hidden, and precompute_hidden_kl_ref_from_hidden cast each vocab slice ONCE."""
    torch.manual_seed(107)
    N, V, d, d_cand = 20, 30, 8, 6
    pos_chunk = 5  # 4 position chunks
    v_step = 8  # ceil(30 / 8) = 4 vocab chunks

    h_ref = torch.randn(N, d, dtype=torch.bfloat16)
    h_cand = torch.randn(N, d, dtype=torch.bfloat16)
    reads = torch.randn(V, d, dtype=torch.bfloat16)
    cand_reads = torch.randn(V, d_cand, dtype=torch.bfloat16)

    # Unchunked references
    lse_ref = hidden_lse(h_cand, reads)
    ent_ref, expw_ref = precompute_hidden_kl_ref_from_hidden(h_ref, reads)
    ent_cr_ref, expw_cr_ref = precompute_hidden_kl_ref_from_hidden(h_ref, reads, cand_reads=cand_reads)
    kl_ref = kl_vec_hidden(h_cand, ent_ref, expw_ref, reads)

    # Force vocab chunking with 4 vocab chunks across 4 position chunks
    monkeypatch.setattr(kl_mod, "_should_chunk_reads", lambda _r, _dt: True)
    monkeypatch.setattr(kl_mod, "_reads_vocab_chunk", lambda _d, _dt: v_step)

    reads_storage_ptr = reads.untyped_storage().data_ptr()
    cand_storage_ptr = cand_reads.untyped_storage().data_ptr()
    orig_to = torch.Tensor.to
    counts = {"reads": 0, "cand": 0}

    def _counting_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        ptr = self.untyped_storage().data_ptr()
        if ptr == reads_storage_ptr and self.dtype == torch.bfloat16:
            counts["reads"] += 1
        elif ptr == cand_storage_ptr and self.dtype == torch.bfloat16:
            counts["cand"] += 1
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.Tensor, "to", _counting_to)

    counts["reads"] = 0
    lse_got = hidden_lse(h_cand, reads, pos_chunk=pos_chunk)
    assert counts["reads"] == 4  # 4 vocab chunks, NOT 4 * 4 = 16!
    assert torch.allclose(lse_got, lse_ref, atol=1e-5, rtol=1e-5)

    counts["reads"] = 0
    kl_got = kl_vec_hidden(h_cand, ent_ref, expw_ref, reads, pos_chunk=pos_chunk)
    assert counts["reads"] == 4
    assert torch.allclose(kl_got, kl_ref, atol=1e-5, rtol=1e-5)

    counts["reads"] = 0
    ent_got, expw_got = precompute_hidden_kl_ref_from_hidden(h_ref, reads, pos_chunk=pos_chunk)
    assert counts["reads"] == 4
    assert torch.allclose(ent_got, ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_got, expw_ref, atol=1e-5, rtol=1e-5)

    counts["reads"] = 0
    counts["cand"] = 0
    ent_cr_got, expw_cr_got = precompute_hidden_kl_ref_from_hidden(
        h_ref, reads, cand_reads=cand_reads, pos_chunk=pos_chunk
    )
    assert counts["reads"] == 4 and counts["cand"] == 4
    assert torch.allclose(ent_cr_got, ent_cr_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(expw_cr_got, expw_cr_ref, atol=1e-5, rtol=1e-5)


def test_layer_reads_moments_zero_and_constant_columns_no_nans() -> None:
    """layer_reads(..., moments=True) produces finite skew/kurt on zero, constant, and tiny columns."""
    torch.manual_seed(109)
    V, d = 64, 12
    W_U = torch.randn(V, d, dtype=torch.float32)
    # Column 0 of W_U is constant (all 1.0) so e_0 yields constant logits across vocab!
    W_U[:, 0] = 1.0

    v_zero = torch.zeros(d, dtype=torch.float32)
    v_const = torch.zeros(d, dtype=torch.float32)
    v_const[0] = 3.5
    v_tiny = torch.randn(d, dtype=torch.float32) * 1e-20
    v_norm = torch.randn(d, dtype=torch.float32)
    vecs = torch.stack((v_zero, v_const, v_tiny, v_norm), dim=1)  # [d, 4]

    for softcap in (None, 30.0):
        res = layer_reads(
            vecs,
            W_U,
            gamma=torch.ones(d),
            renorm=False,
            softcap=softcap,
            k=5,
            kz=5,
            moments=True,
        )
        skew = res["skew"]
        kurt = res["kurt"]
        assert torch.isfinite(skew).all(), f"non-finite skew with softcap={softcap}: {skew}"
        assert torch.isfinite(kurt).all(), f"non-finite kurt with softcap={softcap}: {kurt}"
        assert float(skew[0].item()) == 0.0 and float(kurt[0].item()) == 0.0
        if softcap is None:
            assert float(skew[1].item()) == 0.0 and float(kurt[1].item()) == 0.0

        # Normal column matches exact FP64 moment formula
        lg3 = (v_norm.double() @ W_U.double().T)
        if softcap is not None:
            lg3 = torch.tanh(lg3 / softcap) * softcap
        c3 = lg3 - lg3.mean()
        sd3 = c3.pow(2).mean().sqrt()
        u3 = c3 / sd3
        assert torch.allclose(skew[3].double(), u3.pow(3).mean(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(kurt[3].double(), u3.pow(4).mean(), atol=1e-5, rtol=1e-5)


def test_fp16_bf16_tangent_dtype_outer_tile_single_pass_and_tf32_ctx(monkeypatch: pytest.MonkeyPatch) -> None:
    """FP16 layers use BF16 tangents, _outer_tile avoids unneeded tiling with >=12 GiB headroom, and TF32 is gated by dtype."""
    torch.manual_seed(113)
    d = 8
    ids = torch.randint(0, 16, (6,))
    base = _make_nonbar_spec(d=d, n_layers=1, parallel=False, seed=113)

    def _to_dtype(spec: StackSpec, dt: torch.dtype) -> StackSpec:
        from dataclasses import replace

        def _c(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(dt)

        def _cn(n: NormSpec | None) -> NormSpec | None:
            return None if n is None else replace(n, weight=_c(n.weight))

        blocks = []
        for b in spec.blocks:
            mx = b.mixer
            assert isinstance(mx, AttentionSpec)
            mx2 = replace(mx, wo=mx.wo.to(dt), wq=_c(mx.wq), wk=_c(mx.wk), wv=_c(mx.wv))
            ml = b.mlp
            assert isinstance(ml, DenseMLPSpec)
            ml2 = replace(ml, wg=ml.wg.to(dt), wd=ml.wd.to(dt), wu=_c(ml.wu))
            blocks.append(replace(b, mixer=mx2, mlp=ml2, n1=_cn(b.n1), n2=_cn(b.n2)))
        return replace(spec, blocks=tuple(blocks), embed_weight=_c(spec.embed_weight), final_norm=_cn(spec.final_norm))

    maps_f32 = linearize(_to_dtype(base, torch.float32), ids, skip_first=0, drop_last=False)
    maps_bf16 = linearize(_to_dtype(base, torch.bfloat16), ids, skip_first=0, drop_last=False)
    maps_fp16 = linearize(_to_dtype(base, torch.float16), ids, skip_first=0, drop_last=False)

    assert transport_mod._tangent_dtype(maps_f32) == torch.float32
    assert transport_mod._tangent_dtype(maps_bf16) == torch.bfloat16
    assert transport_mod._tangent_dtype(maps_fp16) == torch.bfloat16

    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        with transport_mod._sweep_tf32_ctx(maps_f32):
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.get_float32_matmul_precision() == "high"
        with transport_mod._sweep_tf32_ctx(maps_bf16):
            assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(prev)

    class _DummyCtx:
        def __init__(self, _dev: object) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: object) -> None:
            return None

    fake_cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "device", _DummyCtx)
    # Pythia-12B at T=384 (N=367, d=5120, n_bufs=2, bf16 -> 35.8 GiB) with 53.5 GiB free (>17 GiB headroom) stays untiled!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (int(53.5 * 1024**3), int(79.2 * 1024**3)))
    assert transport_mod._outer_tile(5120, 367, 5120, 2, torch.bfloat16, fake_cuda, 256) == 5120
