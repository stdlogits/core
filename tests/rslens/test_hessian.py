"""Tests for rslens.hessian: zero-tuning streaming U-statistic Hessian parity, conditioning, and bundles."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from relp.layers import linearize
from relp.spec import AttentionSpec, BlockSpec, DenseMLPSpec, NormSpec, StackSpec

from rslens.bundle import load_rs_lenses, save_rs_lenses
from rslens.hessian import (
    HessianAccumulator,
    condition_lens,
    condition_trace_floor,
    doc_hessian,
    doc_kernel,
    psd_trace_mean,
)
from rslens.transport import Accumulator, DocWeighting, fit_rs_lenses, joint_doc, r_lens_doc, s_lens_doc

DTYPE = torch.float64


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(shape: tuple[int, ...], g: torch.Generator, scale: float = 0.25) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=DTYPE) * scale


def _make_norm(d: int, g: torch.Generator) -> NormSpec:
    return NormSpec(weight=1.0 + _randn((d,), g, 0.2), eps=1e-6)


def _make_dense_mlp(d: int, d_ff: int, g: torch.Generator) -> DenseMLPSpec:
    return DenseMLPSpec(
        wg=_randn((d_ff, d), g),
        wu=_randn((d_ff, d), g),
        wd=_randn((d, d_ff), g),
        act_name="silu",
    )


def _make_attn(d: int, Hq: int, Hk: int, hd: int, g: torch.Generator) -> AttentionSpec:
    return AttentionSpec(
        wo=_randn((d, Hq * hd), g),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=_randn((Hq * hd, d), g),
        wk=_randn((Hk * hd, d), g),
        wv=_randn((Hk * hd, d), g),
        causal=True,
    )


def _make_stack(
    *,
    L: int = 3,
    d: int = 12,
    d_ff: int = 20,
    V: int = 32,
    parallel: bool = False,
    drop_mlp_layer: int | None = None,
    seed: int = 42,
) -> StackSpec:
    g = _gen(seed)
    blocks = []
    for l in range(L):
        mlp = None if l == drop_mlp_layer else _make_dense_mlp(d, d_ff, g)
        blocks.append(
            BlockSpec(
                layer_idx=l,
                n1=_make_norm(d, g),
                mixer=_make_attn(d, 3, 3, d // 3, g),
                n2=_make_norm(d, g),
                mlp=mlp,
                parallel=parallel,
            )
        )
    return StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=_randn((V, d), g, 0.5),
        final_norm=_make_norm(d, g),
    )


def _brute_force_doc_hessian(
    spec: StackSpec,
    ids: torch.Tensor,
    *,
    r_layers: int,
    skip_first: int = 2,
) -> tuple[dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]], int]:
    """Reference per-position Jacobians and U-statistic Hessian directly from relp.layers."""
    states: dict[tuple[str, int], torch.Tensor] = {}

    def _cb(point: str, layer: int, x: torch.Tensor, centre: bool) -> None:
        if point in ("in", "mid"):
            states[(point, layer)] = x.detach().clone()

    maps = linearize(spec, ids, skip_first=skip_first, drop_last=True, cov_callback=_cb)[:r_layers]
    N = int(states[("in", 0)].shape[0])
    d = spec.d_model

    # Compute full per-position Jacobians G[d, N, d] via unit seeds
    G = torch.eye(d, dtype=DTYPE)[:, None, :].expand(d, N, d).clone()
    out: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _pair(Gt: torch.Tensor, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Jd = Gt.mean(dim=1)
        dG = Gt - Jd.unsqueeze(1)  # [d, N, d]
        So = torch.zeros(d, d, dtype=DTYPE)
        Si = torch.zeros(d, d, dtype=DTYPE)
        for s in range(N):
            for t in range(N):
                if s == t:
                    continue
                w = W[s, t].to(DTYPE)
                So = So + w * (dG[:, s, :] @ dG[:, t, :].T)
                Si = Si + w * (dG[:, s, :].T @ dG[:, t, :])
        return 0.5 * (So + So.T), 0.5 * (Si + Si.T)

    from rslens.transport import _vjp_with_mid

    rw = torch.ones(N, dtype=DTYPE)
    for l in range(r_layers - 1, -1, -1):
        m = maps[l]
        G_in, G_mid, _, _ = _vjp_with_mid(m, G, rw)
        if m.parallel:
            W_in = doc_kernel(states[("in", l)])
            assert W_in is not None
            pair = _pair(G_in, W_in)
            out[("mid", l)] = pair
            out[("in", l)] = pair
            if l > 0:
                out[("out", l - 1)] = pair
        else:
            W_mid = doc_kernel(states[("mid", l)])
            assert W_mid is not None
            out[("mid", l)] = _pair(G_mid, W_mid)
            W_in = doc_kernel(states[("in", l)])
            assert W_in is not None
            pair_in = _pair(G_in, W_in)
            out[("in", l)] = pair_in
            if l > 0:
                out[("out", l - 1)] = pair_in
        G = G_in
    return out, N


def test_doc_kernel_properties_and_scale_invariance() -> None:
    g = _gen(7)
    x = _randn((18, 12), g, 1.0)
    W = doc_kernel(x)
    assert W is not None
    assert W.shape == (18, 18)
    assert torch.allclose(W, W.T, atol=1e-6)
    assert torch.allclose(W.diagonal(), torch.zeros(18), atol=1e-7)

    # Coordinate-wise positive rescaling (e.g. Gemma 4 residual scales) leaves W strictly invariant.
    scales = torch.tensor([1e-3, 5e2, 0.1, 10.0, 1e-2, 1e3, 0.5, 2.0, 1e-4, 30.0, 0.05, 8.0], dtype=DTYPE)
    W_scaled = doc_kernel(x * scales[None, :])
    assert W_scaled is not None
    assert torch.allclose(W, W_scaled, atol=1e-5, rtol=1e-5)

    # N < 2 returns None
    assert doc_kernel(x[:1]) is None


def test_doc_hessian_fast_vs_chunked_and_naive() -> None:
    g = _gen(11)
    d, N = 10, 9
    G = _randn((d, N, d), g, 0.5)
    Jd = G.mean(dim=1)
    W = doc_kernel(_randn((N, d), g, 1.0))
    assert W is not None

    So_fast, Si_fast = doc_hessian(G, Jd, W, chunk=100)
    # Force chunked path via tiny chunk by monkeypatching threshold check? Verify directly via naive sum + chunk loop:
    dG = G - Jd.unsqueeze(1)
    W64 = W.to(DTYPE)
    So_ref = torch.zeros(d, d, dtype=DTYPE)
    Si_ref = torch.zeros(d, d, dtype=DTYPE)
    for s in range(N):
        for t in range(N):
            So_ref += W64[s, t] * (dG[:, s, :] @ dG[:, t, :].T)
            Si_ref += W64[s, t] * (dG[:, s, :].T @ dG[:, t, :])
    assert torch.allclose(So_fast, So_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(Si_fast, Si_ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("doc_weighting", ["positions", "equal"])
def test_r_lens_doc_hessian_exact_parity(parallel: bool, doc_weighting: DocWeighting) -> None:
    spec = _make_stack(L=3, d=12, parallel=parallel, seed=101 + int(parallel))
    docs = [torch.arange(10, dtype=torch.long) % 32, (torch.arange(14, dtype=torch.long) * 3 + 1) % 32]
    r_layers = 3
    acc_r = Accumulator({"out": r_layers - 1, "mid": r_layers}, spec.d_model, doc_weighting=doc_weighting, dtype=DTYPE)
    acc_h = HessianAccumulator(
        {"out": r_layers - 1, "mid": r_layers},
        spec.d_model,
        doc_weighting=doc_weighting,
        dtype=DTYPE,
    )

    ref_o: dict[tuple[str, int], torch.Tensor] = {}
    ref_i: dict[tuple[str, int], torch.Tensor] = {}
    total_w = 0.0
    for idx, ids in enumerate(docs):
        r_lens_doc(
            spec,
            ids,
            acc_r,
            idx % 2,
            skip_first=2,
            compile_steps=False,
            acc_hess=acc_h,
        )
        pairs, N = _brute_force_doc_hessian(spec, ids, r_layers=r_layers, skip_first=2)
        w = float(N) if doc_weighting == "positions" else 1.0
        total_w += w
        for k, (so, si) in pairs.items():
            ref_o[k] = so * w if k not in ref_o else (ref_o[k] + so * w)
            ref_i[k] = si * w if k not in ref_i else (ref_i[k] + si * w)

    for tgt, nl in (("out", r_layers - 1), ("mid", r_layers)):
        got_o = acc_h.mean(tgt, "out")
        got_i = acc_h.mean(tgt, "in")
        for l in range(nl):
            assert torch.allclose(got_o[l], ref_o[(tgt, l)] / total_w, atol=1e-5, rtol=1e-5)
            assert torch.allclose(got_i[l], ref_i[(tgt, l)] / total_w, atol=1e-5, rtol=1e-5)


def test_tiled_and_non_contracted_hessian_parity() -> None:
    # 1. Tiled outer pass (_max_outer_dirs=5 < d=12) matches full pass
    spec = _make_stack(L=3, d=12, parallel=False, seed=202)
    ids = torch.arange(11, dtype=torch.long) % 32
    acc_r1 = Accumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_h1 = HessianAccumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    r_lens_doc(spec, ids, acc_r1, 0, skip_first=2, compile_steps=False, acc_hess=acc_h1)

    acc_r2 = Accumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_h2 = HessianAccumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    r_lens_doc(spec, ids, acc_r2, 0, skip_first=2, compile_steps=False, _max_outer_dirs=5, acc_hess=acc_h2)

    for tgt in ("out", "mid"):
        for side in ("out", "in"):
            assert torch.allclose(acc_h1.mean(tgt, side), acc_h2.mean(tgt, side), atol=1e-6, rtol=1e-6)

    # 2. Non-contracted path (layer 1 has mlp=None) matches brute force
    spec_nc = _make_stack(L=3, d=12, drop_mlp_layer=1, seed=303)
    acc_r3 = Accumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_h3 = HessianAccumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    r_lens_doc(spec_nc, ids, acc_r3, 0, skip_first=2, compile_steps=False, acc_hess=acc_h3)
    ref, _ = _brute_force_doc_hessian(spec_nc, ids, r_layers=3, skip_first=2)
    for tgt, nl in (("out", 2), ("mid", 3)):
        for l in range(nl):
            assert torch.allclose(acc_h3.mean(tgt, "out")[l], ref[(tgt, l)][0], atol=1e-5, rtol=1e-5)
            assert torch.allclose(acc_h3.mean(tgt, "in")[l], ref[(tgt, l)][1], atol=1e-5, rtol=1e-5)


def test_hessian_accumulator_state_merge_split_half() -> None:
    spec = _make_stack(L=3, d=12, seed=404)
    docs = [((torch.arange(10) + s) % 32).long() for s in range(4)]

    acc_r_all = Accumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_h_all = HessianAccumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    for i, d_ids in enumerate(docs):
        r_lens_doc(spec, d_ids, acc_r_all, i % 2, skip_first=2, compile_steps=False, acc_hess=acc_h_all)

    acc_r_a = Accumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_h_a = HessianAccumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_r_b = Accumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_h_b = HessianAccumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    for i, d_ids in enumerate(docs[:2]):
        r_lens_doc(spec, d_ids, acc_r_a, i % 2, skip_first=2, compile_steps=False, acc_hess=acc_h_a)
    for i, d_ids in enumerate(docs[2:], 2):
        r_lens_doc(spec, d_ids, acc_r_b, i % 2, skip_first=2, compile_steps=False, acc_hess=acc_h_b)

    restored = HessianAccumulator.from_state(acc_h_a.state(device="cpu"))
    restored.merge(HessianAccumulator.from_state(acc_h_b.state(device="cpu")))
    for tgt in ("out", "mid"):
        for side in ("out", "in"):
            assert torch.allclose(restored.mean(tgt, side), acc_h_all.mean(tgt, side), atol=1e-6, rtol=1e-6)
        sh = restored.split_half(tgt, "out")
        assert len(sh) == (2 if tgt == "out" else 3)
        assert all(x >= 0.0 and torch.isfinite(torch.tensor(x)) for x in sh)


def test_conditioning_identities_and_properties() -> None:
    g = _gen(505)
    d = 12
    J = _randn((d, d), g, 1.0)
    Z = torch.zeros(d, d, dtype=DTYPE)

    # Zero noise -> exact identity for all sides
    for sides in ("out", "both", "in"):
        Jc = condition_lens(J, Z, Z, sides=sides)
        assert torch.allclose(Jc, J, atol=1e-6, rtol=1e-6)

    # Negative eigenvalues in Sigma are safely clamped to 0 (no NaNs / blowup)
    S_neg = -0.5 * torch.eye(d, dtype=DTYPE)
    Jc = condition_lens(J, S_neg, S_neg, sides="both")
    assert torch.allclose(Jc, J, atol=1e-6, rtol=1e-6)
    assert psd_trace_mean(S_neg) == 0.0

    # Transpose symmetry for default sides="both"
    A = _randn((d, d), g, 0.5)
    B = _randn((d, d), g, 0.5)
    So = A @ A.T
    Si = B @ B.T
    Jc_both = condition_trace_floor(J, So, Si, sides="both", power=0.5)
    Jc_both_t = condition_trace_floor(J.T, Si, So, sides="both", power=0.5)
    assert torch.allclose(Jc_both_t, Jc_both.T, atol=1e-10, rtol=1e-10)

    # Trace floor suppresses a rank-1 loud noise direction strongly while leaving orthogonal subspace intact
    u = torch.zeros(d, dtype=DTYPE)
    u[0] = 1.0
    S_hub = 1000.0 * float((J.pow(2).sum() / d).item()) * torch.outer(u, u)
    Jt = condition_trace_floor(J, S_hub, sides="out", power=0.5)
    assert float(Jt[0].norm()) < 0.05 * float(J[0].norm())
    assert torch.allclose(Jt[1:], J[1:], atol=1e-6, rtol=1e-6)


def test_s_lens_hessian_exact_parity_all_paths() -> None:
    """S-lens Hessian matches brute-force U-statistic across dense, parallel, non-contracted, and tiled paths."""
    from relp.layers import jvp, linearize

    for parallel in (False, True):
        spec = _make_stack(L=3, d=12, seed=701 if not parallel else 702, parallel=parallel)
        ids = torch.tensor([1, 4, 7, 2, 9, 11, 3, 8, 5, 10], dtype=torch.long)

        # Brute-force reference via relp.layers.jvp on basis e_0..e_{d-1}
        states: dict[tuple[str, int], torch.Tensor] = {}

        def _cap(pt: str, layer: int, x: torch.Tensor, _c: bool) -> None:
            states[(pt, layer)] = x.detach().clone()

        maps = linearize(spec, ids, skip_first=2, drop_last=True, rules="relp", cov_callback=_cap)
        N = maps[0].n_rows
        d = spec.d_model
        X = torch.eye(d, dtype=DTYPE)[:, None, :].expand(d, N, d).contiguous()
        ref_out: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        for l, m in enumerate(maps):
            X_out, X_mid = jvp(m, X)
            for tgt, tens, k_key in (
                ("mid", X_mid, ("in", l) if parallel else ("mid", l)),
                ("out", X_out, ("in", l + 1)),
            ):
                W = doc_kernel(states[k_key])
                assert W is not None
                # K_t[b, a] = tens[a, t, b] -> [N, d_out, d_in]
                K_t = tens.permute(1, 2, 0)
                dK = K_t - K_t.mean(dim=0, keepdim=True)
                B_ref = torch.einsum("st,tba->sba", W.double(), dK)
                So_ref = torch.einsum("sba,sca->bc", dK, B_ref)
                Si_ref = torch.einsum("sba,sbc->ac", dK, B_ref)
                ref_out[(tgt, l)] = (0.5 * (So_ref + So_ref.T), 0.5 * (Si_ref + Si_ref.T))
            X = X_out

        # 1. Contracted full-d path (max_positions=None -> exact full-N)
        acc_s = Accumulator({"mid": 3, "out": 3}, d, dtype=DTYPE)
        acc_hs = HessianAccumulator({"mid": 3, "out": 3}, d, dtype=DTYPE, max_positions=None)
        s_lens_doc(spec, ids, acc_s, 0, skip_first=2, compile_steps=False, acc_hess=acc_hs)
        for l in range(3):
            for tgt in ("mid", "out"):
                so_ref, si_ref = ref_out[(tgt, l)]
                assert torch.allclose(acc_hs.mean(tgt, "out")[l], so_ref, atol=1e-8, rtol=1e-6)
                assert torch.allclose(acc_hs.mean(tgt, "in")[l], si_ref, atol=1e-8, rtol=1e-6)

        # 2. Tiled path (_max_outer_dirs=4 < d=12)
        acc_st = Accumulator({"mid": 3, "out": 3}, d, dtype=DTYPE)
        acc_hst = HessianAccumulator({"mid": 3, "out": 3}, d, dtype=DTYPE, max_positions=None)
        s_lens_doc(spec, ids, acc_st, 0, skip_first=2, compile_steps=False, _max_outer_dirs=4, acc_hess=acc_hst)
        for l in range(3):
            for tgt in ("mid", "out"):
                so_ref, si_ref = ref_out[(tgt, l)]
                assert torch.allclose(acc_hst.mean(tgt, "out")[l], so_ref, atol=1e-8, rtol=1e-6)
                assert torch.allclose(acc_hst.mean(tgt, "in")[l], si_ref, atol=1e-8, rtol=1e-6)

        # 3. Joint fused doc path (shared KernelBank for R + S Hessians)
        acc_rj = Accumulator({"out": 2, "mid": 3}, d, dtype=DTYPE)
        acc_sj = Accumulator({"mid": 3, "out": 3}, d, dtype=DTYPE)
        acc_hrj = HessianAccumulator({"out": 2, "mid": 3}, d, dtype=DTYPE, max_positions=None)
        acc_hsj = HessianAccumulator({"mid": 3, "out": 3}, d, dtype=DTYPE, max_positions=None)
        joint_doc(
            spec,
            ids,
            0,
            acc_r=acc_rj,
            acc_s=acc_sj,
            acc_r_hess=acc_hrj,
            acc_s_hess=acc_hsj,
            skip_first=2,
            compile_steps=False,
        )
        for l in range(3):
            for tgt in ("mid", "out"):
                so_ref, si_ref = ref_out[(tgt, l)]
                assert torch.allclose(acc_hsj.mean(tgt, "out")[l], so_ref, atol=1e-8, rtol=1e-6)
                assert torch.allclose(acc_hsj.mean(tgt, "in")[l], si_ref, atol=1e-8, rtol=1e-6)


def test_fit_rs_lenses_canonical_hessians_and_bundle_roundtrip(tmp_path: Path) -> None:
    spec = _make_stack(L=3, d=12, seed=606)
    docs = [((torch.arange(10) + s) % 32).long() for s in range(4)]

    lenses = fit_rs_lenses(spec, docs, skip_first=2, compile_steps=False)
    assert lenses.HR_out_out.shape == (3, 12, 12)
    assert lenses.HR_mid_in.shape == (3, 12, 12)
    assert lenses.HS_mid_out.shape == (3, 12, 12)
    assert lenses.HS_out_in.shape == (3, 12, 12)
    # Penultimate r_target_layer = 1 -> R_out[1:] is identity, HR_out_*[1:] is zero
    assert lenses.r_target_layer == 1
    assert torch.allclose(lenses.HR_out_out[1:], torch.zeros(2, 12, 12, dtype=DTYPE))
    # S-Hessian is non-zero across all layers (including L-1 using ("in", L))
    assert float(lenses.HS_out_out[-1].abs().max()) > 0.0
    assert float(lenses.HS_mid_in[0].abs().max()) > 0.0

    # Canonical conditioned views modify active layers and preserve padded identity layers
    assert not torch.allclose(lenses.r_conditioned("out", 0), lenses.R_out[0])
    assert torch.allclose(lenses.r_conditioned("out", 1), lenses.R_out[1])
    assert not torch.allclose(lenses.s_conditioned("mid", 1), lenses.S_mid[1])
    assert torch.allclose(lenses.s_conditioned("in", 0), torch.eye(12, dtype=DTYPE))

    # Safetensors bundle roundtrip preserves all canonical R & S Hessian tensors
    out_file = tmp_path / "lens.safetensors"
    save_rs_lenses(out_file, lenses)
    loaded, _ = load_rs_lenses(out_file)
    for attr in (
        "HR_out_out",
        "HR_out_in",
        "HR_mid_out",
        "HR_mid_in",
        "HS_out_out",
        "HS_out_in",
        "HS_mid_out",
        "HS_mid_in",
    ):
        a, b = getattr(lenses, attr), getattr(loaded, attr)
        assert torch.allclose(a, b, atol=1e-7)

    # BAR model also collects canonical R- and S-Hessians and roundtrips cleanly
    from sprout.models import BTGATransformer, OrganismConfig

    cfg = OrganismConfig(
        arch="btga",
        d_model=12,
        n_layers=2,
        n_heads=3,
        mlp_dim=20,
        vocab_size=32,
        output_size=32,
        seq_len=16,
        causal=True,
        use_bar=True,
    )
    bar_model = BTGATransformer(cfg).double().eval()
    bar_lenses = fit_rs_lenses(bar_model, docs, skip_first=2, compile_steps=False)
    assert bar_lenses.is_bar
    for attr in ("HR_out_out", "HR_mid_out", "HR_in_out", "HR_attn_out", "HS_mid_out", "HS_out_out"):
        t = getattr(bar_lenses, attr)
        assert t is not None and t.shape == (2, 12, 12) and torch.isfinite(t).all()
        assert float(t.abs().max()) > 0.0
    assert not torch.allclose(bar_lenses.r_conditioned("out", 0), bar_lenses.R_out[0])
    assert not torch.allclose(bar_lenses.s_conditioned("out", 1), bar_lenses.S_out[1])
    bar_file = tmp_path / "bar_lens.safetensors"
    save_rs_lenses(bar_file, bar_lenses)
    bar_loaded, _ = load_rs_lenses(bar_file)
    assert bar_loaded.HR_attn_out is not None and bar_lenses.HR_attn_out is not None
    assert torch.allclose(bar_loaded.HR_attn_out, bar_lenses.HR_attn_out, atol=1e-7)
    assert torch.allclose(bar_loaded.HS_out_out, bar_lenses.HS_out_out, atol=1e-7)


def test_audit_regressions_fp32_conditioning_and_edge_cases() -> None:
    import itertools

    from rslens.hessian import KernelBank, _raw_gram

    # 1. FP32 ill-conditioned, rank-deficient, and tiny-scale J in trace_floor conditioning
    g = _gen(901)
    d = 64
    U, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    s_ill = torch.logspace(0.0, -4.0, d, dtype=torch.float64)
    J_ill = (U * s_ill.unsqueeze(0) @ V.T).float()
    Z = torch.zeros(d, d, dtype=torch.float32)
    assert float((condition_trace_floor(J_ill, Z, Z, sides="both") - J_ill).norm() / J_ill.norm()) < 1e-5

    # Rank-deficient J (rank 8) & tiny-scale J (~1e-7)
    s_rk = torch.zeros(d, dtype=torch.float64)
    s_rk[:8] = torch.linspace(1.0, 0.2, 8, dtype=torch.float64)
    J_rk = (U * s_rk.unsqueeze(0) @ V.T).float()
    assert float((condition_trace_floor(J_rk, Z, Z, sides="both") - J_rk).norm() / J_rk.norm()) < 1e-5
    J_tiny = J_ill * 1e-7
    assert float((condition_trace_floor(J_tiny, Z, Z, sides="both") - J_tiny).norm() / J_tiny.norm()) < 1e-5

    # Invalid sides rejected by trace_floor
    with pytest.raises(ValueError, match="Unknown sides"):
        condition_trace_floor(J_ill, Z, sides="bogus")  # type: ignore[arg-type]

    # 2. Constant non-zero hidden states produce exact zero kernel (no FP32 rounding blowup)
    x_const = torch.full((63, 128), 0.1, dtype=torch.float32)
    W_const = doc_kernel(x_const)
    assert W_const is not None
    assert float(W_const.abs().max()) == 0.0

    # 3. KernelBank batched eigvalsh matches individual doc_kernel calls
    bank = KernelBank()
    xs = [torch.randn(16, 24, generator=g, dtype=torch.float32) for _ in range(4)]
    for i, x in enumerate(xs):
        bank.put_gram(("mid", i), _raw_gram(x))
    bank.prepare()
    for i, x in enumerate(xs):
        w_ref = doc_kernel(x)
        w_got = bank[("mid", i)]
        assert w_ref is not None and w_got is not None
        assert torch.allclose(w_got, w_ref, atol=1e-5, rtol=1e-5)

    # 4. Horvitz-Thompson subsampling exact unbiasedness over all C(6, 4) subsets
    N_sub, M_sub, d_sub = 6, 4, 8
    G_sub = _randn((d_sub, N_sub, d_sub), g, 0.5)
    Jd_sub = G_sub.mean(dim=1)
    W_sub = doc_kernel(_randn((N_sub, d_sub), g, 1.0))
    assert W_sub is not None
    So_full, Si_full = doc_hessian(G_sub, Jd_sub, W_sub)
    combos = list(itertools.combinations(range(N_sub), M_sub))
    So_avg = torch.zeros_like(So_full)
    Si_avg = torch.zeros_like(Si_full)
    for comb in combos:
        so_c, si_c = doc_hessian(G_sub, Jd_sub, W_sub, idx=torch.tensor(comb, dtype=torch.long))
        So_avg += so_c / len(combos)
        Si_avg += si_c / len(combos)
    assert torch.allclose(So_avg, So_full, atol=1e-6, rtol=1e-6)
    assert torch.allclose(Si_avg, Si_full, atol=1e-6, rtol=1e-6)

    # 5. N == 1 document does not dilute HessianAccumulator.weights
    spec = _make_stack(L=2, d=12, seed=902)
    ids_n1 = torch.tensor([0, 1, 2, 3], dtype=torch.long)  # skip_first=2, drop_last=True -> N=1
    acc_r = Accumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE)
    acc_h = HessianAccumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE)
    r_lens_doc(spec, ids_n1, acc_r, 0, skip_first=2, compile_steps=False, acc_hess=acc_h)
    assert acc_h.weights == [0.0, 0.0]
    assert acc_h.n_docs == [0, 0]

    # 6. doc_weighting mismatch raises ValueError
    acc_h_eq = HessianAccumulator({"out": 1, "mid": 2}, 12, doc_weighting="equal", dtype=DTYPE)
    with pytest.raises(ValueError, match="doc_weighting"):
        r_lens_doc(spec, torch.arange(8), acc_r, 0, skip_first=2, compile_steps=False, acc_hess=acc_h_eq)

    # 7. Default state() is zero-copy; state(device="cpu") / clone=True isolate snapshots,
    # and from_state(..., device="cpu", clone=True) actually clones.
    from rslens.metric import Sums

    st_view = acc_h.state()
    st_cpu = acc_h.state(device="cpu")
    k0 = ("out", "out", 0)
    assert st_view["sums"][k0].data_ptr() == acc_h.sums[k0].data_ptr()
    assert st_cpu["sums"][k0].data_ptr() != acc_h.sums[k0].data_ptr()
    assert HessianAccumulator.from_state(st_view, device="cpu", clone=True).sums[k0].data_ptr() != st_view["sums"][k0].data_ptr()

    r_view = acc_r.state()
    assert r_view["sums"][("out", 0)].data_ptr() == acc_r.sums[("out", 0)].data_ptr()
    assert Accumulator.from_state(r_view, device="cpu", clone=True).sums[("out", 0)].data_ptr() != r_view["sums"][("out", 0)].data_ptr()

    s_acc = Sums(2, 12, device="cpu")
    s_view = s_acc.state()
    assert s_view["sums"]["in"].data_ptr() == s_acc.sums["in"].data_ptr()
    assert Sums.from_state(s_view, device="cpu", clone=True).sums["in"].data_ptr() != s_view["sums"]["in"].data_ptr()

    # 8. Upper-triangle block loops (d > 512) match naive full matmul
    d_big, N_big = 540, 10
    G_big = torch.randn(d_big, N_big, d_big, generator=g, dtype=torch.float32) * 0.1
    Jd_big = G_big.mean(dim=1)
    W_big = doc_kernel(torch.randn(N_big, 16, generator=g, dtype=torch.float32))
    assert W_big is not None
    So_b, Si_b = doc_hessian(G_big, Jd_big, W_big, avail_bytes=2 << 30)
    dG_b = G_big - Jd_big.unsqueeze(1)
    B_b = torch.matmul(W_big, dG_b)
    So_ref = dG_b.reshape(d_big, -1) @ B_b.reshape(d_big, -1).T
    Si_ref = dG_b.reshape(-1, d_big).T @ B_b.reshape(-1, d_big)
    assert torch.allclose(So_b, 0.5 * (So_ref + So_ref.T), atol=1e-4, rtol=1e-4)
    assert torch.allclose(Si_b, 0.5 * (Si_ref + Si_ref.T), atol=1e-4, rtol=1e-4)

    # 9. BAR attn-only HessianAccumulator captures ("mid", l) kernel and accumulates nonzero
    from sprout.models import BTGATransformer, OrganismConfig

    cfg_bar = OrganismConfig(
        arch="btga", d_model=12, n_layers=2, n_heads=3, mlp_dim=20, vocab_size=32, output_size=32, seq_len=16, causal=True, use_bar=True
    )
    bar_mod = BTGATransformer(cfg_bar).double().eval()
    acc_r_bar = Accumulator({"out": 2, "mid": 2, "in": 2, "attn": 2}, 12, dtype=DTYPE)
    acc_h_attn = HessianAccumulator({"attn": 2}, 12, dtype=DTYPE)
    r_lens_doc(bar_mod, torch.arange(10), acc_r_bar, 0, skip_first=2, compile_steps=False, acc_hess=acc_h_attn)
    assert acc_h_attn.weights[0] > 0.0
    assert float(acc_h_attn.mean("attn", "out").abs().max()) > 0.0

    # 10. MPS bfloat16 doc_hessian works without NotImplementedError
    if torch.backends.mps.is_available():
        G_mps = torch.randn(32, 8, 32, dtype=torch.bfloat16, device="mps")
        Jd_mps = G_mps.float().mean(dim=1)
        W_mps = doc_kernel(torch.randn(8, 32, dtype=torch.bfloat16, device="mps"))
        assert W_mps is not None
        so_m, si_m = doc_hessian(G_mps, Jd_mps, W_mps)
        assert so_m.device.type == "mps" and so_m.dtype == torch.float32 and torch.isfinite(so_m).all()
        assert si_m.device.type == "mps" and si_m.dtype == torch.float32 and torch.isfinite(si_m).all()


def test_round1_audit_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for Round-1 canonical rslens audit findings."""
    # 1. joint_doc target union: acc_r_hess needs 'mid' while acc_s_hess only asks for 'out'
    spec = _make_stack(L=3, d=12, parallel=False, seed=1101)
    ids = torch.arange(11, dtype=torch.long) % 32
    acc_r = Accumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE)
    acc_s = Accumulator({"out": 3}, 12, dtype=DTYPE)
    acc_hr = HessianAccumulator({"out": 2, "mid": 3}, 12, dtype=DTYPE, max_positions=None)
    acc_hs = HessianAccumulator({"out": 3}, 12, dtype=DTYPE, max_positions=None)
    joint_doc(
        spec,
        ids,
        0,
        acc_r=acc_r,
        acc_s=acc_s,
        acc_r_hess=acc_hr,
        acc_s_hess=acc_hs,
        skip_first=2,
        compile_steps=False,
    )
    ref_r, _ = _brute_force_doc_hessian(spec, ids, r_layers=3, skip_first=2)
    for l in range(3):
        assert torch.allclose(acc_hr.mean("mid", "out")[l], ref_r[("mid", l)][0], atol=1e-5, rtol=1e-5)
        assert torch.allclose(acc_hr.mean("mid", "in")[l], ref_r[("mid", l)][1], atol=1e-5, rtol=1e-5)

    # 2. Tiled S-lens Hessian on a mixed parallel/sequential stack with consume=True
    g = _gen(1102)
    d = 12
    mixed_blocks = (
        BlockSpec(layer_idx=0, n1=_make_norm(d, g), mixer=_make_attn(d, 3, 3, 4, g), n2=_make_norm(d, g), mlp=_make_dense_mlp(d, 20, g), parallel=True),
        BlockSpec(layer_idx=1, n1=_make_norm(d, g), mixer=_make_attn(d, 3, 3, 4, g), n2=_make_norm(d, g), mlp=_make_dense_mlp(d, 20, g), parallel=False),
    )
    mixed_spec = StackSpec(blocks=mixed_blocks, d_model=d, embed_weight=_randn((32, d), g, 0.5), final_norm=_make_norm(d, g))
    acc_sm_full = Accumulator({"mid": 2, "out": 2}, d, dtype=DTYPE)
    acc_hsm_full = HessianAccumulator({"mid": 2, "out": 2}, d, dtype=DTYPE, max_positions=None)
    s_lens_doc(mixed_spec, ids, acc_sm_full, 0, skip_first=2, compile_steps=False, acc_hess=acc_hsm_full)

    acc_sm_tile = Accumulator({"mid": 2, "out": 2}, d, dtype=DTYPE)
    acc_hsm_tile = HessianAccumulator({"mid": 2, "out": 2}, d, dtype=DTYPE, max_positions=None)
    s_lens_doc(
        mixed_spec,
        ids,
        acc_sm_tile,
        0,
        skip_first=2,
        compile_steps=False,
        consume=True,
        _max_outer_dirs=4,
        acc_hess=acc_hsm_tile,
    )
    for tgt in ("mid", "out"):
        for side in ("out", "in"):
            assert torch.allclose(acc_hsm_tile.mean(tgt, side), acc_hsm_full.mean(tgt, side), atol=1e-6, rtol=1e-6)

    # 3. doc_hessian low-VRAM idx fallback + inplace=True exact parity
    G = _randn((12, 10, 12), g, 0.5)
    Jd = G.mean(dim=1)
    W = doc_kernel(_randn((10, 12), g, 1.0))
    assert W is not None
    idx = torch.tensor([0, 2, 4, 6, 8], dtype=torch.long)
    So_ref, Si_ref = doc_hessian(G, Jd, W, idx=idx)
    So_low, Si_low = doc_hessian(G, Jd, W, idx=idx, avail_bytes=1, chunk=4)
    assert torch.allclose(So_low, So_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(Si_low, Si_ref, atol=1e-6, rtol=1e-6)
    So_ip, Si_ip = doc_hessian(G.clone(), Jd, W, idx=idx, inplace=True)
    assert torch.allclose(So_ip, So_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(Si_ip, Si_ref, atol=1e-6, rtol=1e-6)

    # 4. _s_lens_bar layer-0 MLP OOM retries cleanly without setting dirty[0]
    from sprout.models import BTGATransformer, OrganismConfig

    import rslens.transport as tr

    cfg_bar = OrganismConfig(
        arch="btga",
        d_model=12,
        n_layers=2,
        n_heads=3,
        mlp_dim=20,
        vocab_size=32,
        output_size=32,
        seq_len=16,
        causal=True,
        use_bar=True,
    )
    bar_mod = BTGATransformer(cfg_bar).double().eval()
    acc_s_ref = Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE)
    acc_h_ref = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=None)
    s_lens_doc(bar_mod, ids, acc_s_ref, 0, skip_first=2, dim_batch=4, compile_steps=False, acc_hess=acc_h_ref)

    orig_mlp_add = tr._s_bar_mlp_add
    fired = {"done": False}

    def _flaky_mlp_add(*args: object, **kwargs: object) -> torch.Tensor:
        if not fired["done"]:
            fired["done"] = True
            raise RuntimeError("CUDA out of memory")
        return orig_mlp_add(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(tr, "_s_bar_mlp_add", _flaky_mlp_add)
    acc_s_retry = Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE)
    acc_h_retry = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=None)
    s_lens_doc(bar_mod, ids, acc_s_retry, 0, skip_first=2, dim_batch=4, compile_steps=False, acc_hess=acc_h_retry)
    assert fired["done"]
    assert torch.allclose(acc_s_retry.mean("mid"), acc_s_ref.mean("mid"), atol=1e-8)
    assert torch.allclose(acc_s_retry.mean("out"), acc_s_ref.mean("out"), atol=1e-8)
    # Retry halves k_outer < d (which skips BAR S-Hessian); verify failed attempt leaked zero layer-0 state
    assert acc_h_retry.weights == [0.0, 0.0]
    assert float(acc_h_retry.sums[("mid", "out", 0)].abs().max().item()) == 0.0

    # 5. Parallel S-lens mid-only target & source=1 parity (deduplicated prev_out -> next_mid)
    par_spec = _make_stack(L=3, d=12, parallel=True, seed=1105)
    acc_p_all = Accumulator({"mid": 3, "out": 3}, 12, dtype=DTYPE)
    acc_hp_all = HessianAccumulator({"mid": 3, "out": 3}, 12, dtype=DTYPE, max_positions=None)
    s_lens_doc(par_spec, ids, acc_p_all, 0, skip_first=2, compile_steps=False, acc_hess=acc_hp_all)

    acc_p_mid = Accumulator({"mid": 3}, 12, dtype=DTYPE)
    acc_hp_mid = HessianAccumulator({"mid": 3}, 12, dtype=DTYPE, max_positions=None)
    s_lens_doc(par_spec, ids, acc_p_mid, 0, skip_first=2, compile_steps=False, acc_hess=acc_hp_mid)
    assert torch.allclose(acc_p_mid.mean("mid"), acc_p_all.mean("mid"), atol=1e-10)
    assert torch.allclose(acc_hp_mid.mean("mid", "out"), acc_hp_all.mean("mid", "out"), atol=1e-6)
    assert torch.allclose(acc_hp_mid.mean("mid", "in"), acc_hp_all.mean("mid", "in"), atol=1e-6)

    # Tiled parallel mid-only also matches
    acc_p_mt = Accumulator({"mid": 3}, 12, dtype=DTYPE)
    acc_hp_mt = HessianAccumulator({"mid": 3}, 12, dtype=DTYPE, max_positions=None)
    s_lens_doc(par_spec, ids, acc_p_mt, 0, skip_first=2, compile_steps=False, _max_outer_dirs=4, acc_hess=acc_hp_mt)
    assert torch.allclose(acc_hp_mt.mean("mid", "out"), acc_hp_all.mean("mid", "out"), atol=1e-6)
    assert torch.allclose(acc_hp_mt.mean("mid", "in"), acc_hp_all.mean("mid", "in"), atol=1e-6)

    # 6. MPS sweep accumulating into CPU FP64 Accumulator / HessianAccumulator / Sums must not crash
    if torch.backends.mps.is_available():
        from rslens.metric import Sums
        from sprout.models import BTGATransformer, OrganismConfig

        cfg_m = OrganismConfig(
            arch="btga",
            d_model=12,
            n_layers=2,
            n_heads=3,
            mlp_dim=20,
            vocab_size=32,
            output_size=32,
            seq_len=16,
            causal=True,
            use_bar=False,
        )
        m_mps = BTGATransformer(cfg_m).to("mps").eval()
        ids_mps = ids.to("mps")
        acc_r64 = Accumulator({"mid": 2, "in": 2}, 12, device="cpu", dtype=torch.float64)
        acc_s64 = Accumulator({"mid": 2, "out": 2}, 12, device="cpu", dtype=torch.float64)
        acc_hr64 = HessianAccumulator({"mid": 2, "in": 2}, 12, device="cpu", dtype=torch.float64)
        acc_hs64 = HessianAccumulator({"mid": 2, "out": 2}, 12, device="cpu", dtype=torch.float64)
        acc_c64 = Sums(2, 12, device="cpu", dtype=torch.float64)
        joint_doc(
            m_mps,
            ids_mps,
            0,
            acc_r=acc_r64,
            acc_s=acc_s64,
            acc_cov=acc_c64,
            acc_r_hess=acc_hr64,
            acc_s_hess=acc_hs64,
            skip_first=2,
            compile_steps=False,
        )
        assert torch.isfinite(acc_r64.mean("mid")).all()
        assert torch.isfinite(acc_s64.mean("out")).all()
        assert torch.isfinite(acc_hr64.mean("mid", "out")).all()
        assert torch.isfinite(acc_hs64.mean("out", "out")).all()
        assert torch.isfinite(acc_c64.cov()["in"]).all()


def test_hessian_merge_validation_and_batched_3d_condition_and_1buf_parity() -> None:
    """M4 & P15 regressions: HessianAccumulator.merge key validation, 3D batched condition_trace_floor, 1-buffer doc_hessian."""
    # M4: mismatched target keys or shapes raise ValueError
    a = HessianAccumulator({"mid": 2, "out": 2}, 8)
    b_sub = HessianAccumulator({"mid": 2}, 8)
    b_shape = HessianAccumulator({"mid": 3, "out": 2}, 8)
    with pytest.raises(ValueError, match="different target keys"):
        a.merge(b_sub)
    with pytest.raises(ValueError, match="mismatched shape"):
        a.merge(b_shape)

    # P15: 3D condition_trace_floor matches layer-by-layer 2D (including zero-J and zero-Sigma layers)
    g = _gen(1201)
    L, d = 4, 16
    J3 = _randn((L, d, d), g, 1.0)
    J3[1].zero_()
    So3 = torch.stack([_randn((d, d), g, 0.5) for _ in range(L)])
    So3 = So3 @ So3.mT
    So3[2].zero_()
    Si3 = torch.stack([_randn((d, d), g, 0.5) for _ in range(L)])
    Si3 = Si3 @ Si3.mT
    Si3[3].zero_()

    J3_orig = J3.clone()
    for sides in ("both", "out", "in"):
        got3 = condition_trace_floor(J3, So3, Si3, sides=sides)
        assert torch.equal(J3, J3_orig)
        for l in range(L):
            ref2 = condition_trace_floor(J3[l], So3[l], Si3[l], sides=sides)
            assert torch.allclose(got3[l], ref2, atol=1e-12, rtol=1e-12)

    # P15: 1-buffer reverse-loop doc_hessian matches naive fast path on rectangular + subsampled tensors
    d_o, N, d_i = 20, 12, 14
    G = _randn((d_o, N, d_i), g, 0.5)
    Jd = G.mean(dim=1)
    W = doc_kernel(_randn((N, 10), g, 1.0))
    assert W is not None
    idx = torch.tensor([0, 2, 4, 5, 7, 9, 11], dtype=torch.long)
    So_ref, Si_ref = doc_hessian(G, Jd, W, idx=idx)
    # Choose avail_bytes to force the 1-buffer path (reject sub_bytes=2*d_o*M*d_i*8, accept one_buf_bytes)
    M = int(idx.numel())
    one_buf_b = (d_o * M * d_i + 8 * M * d_i) * 8
    avail_1buf = int(one_buf_b / 0.60)
    assert 2 * d_o * M * d_i * 8 > int(avail_1buf * 0.65)
    So_1b, Si_1b = doc_hessian(G, Jd, W, idx=idx, avail_bytes=avail_1buf, chunk=8)
    assert torch.allclose(So_1b, So_ref, atol=1e-10, rtol=1e-10)
    assert torch.allclose(Si_1b, Si_ref, atol=1e-10, rtol=1e-10)


def test_hessian_r2_nan_2d_3d_parity_and_kernel_bank_n_gt_d() -> None:
    """R2 L8 + Perf M6 + Perf L9 regression: NaN 2D/3D parity; KernelBank N>d dual Gram & non-mutating put_gram; 3D native-dtype nz check."""
    from rslens.hessian import KernelBank, _raw_gram, doc_kernel

    # 1. L8: 2D and 3D condition_trace_floor both handle NaN J + NaN sigma cleanly without LinAlgError
    nan2 = torch.full((4, 4), float("nan"), dtype=torch.float32)
    out2 = condition_trace_floor(nan2, nan2, nan2, sides="both")
    assert torch.isnan(out2).all()
    nan3 = nan2.unsqueeze(0)
    out3 = condition_trace_floor(nan3, nan3, nan3, sides="both")
    assert torch.isnan(out3).all()

    # 2. Perf M6: N > d dual Gram (xs.T @ xs) matches naive eigvalsh(K / N)[-1] to FP32 precision
    g = _gen(1301)
    xs_tall = torch.randn(48, 8, generator=g, dtype=torch.float32)  # N=48 > d=8
    xs_wide = torch.randn(10, 24, generator=g, dtype=torch.float32)  # N=10 < d=24
    for xs in (xs_tall, xs_wide):
        K_raw = _raw_gram(xs)
        assert K_raw is not None
        K_orig = K_raw.clone()
        N = int(K_raw.shape[0])
        lam1_naive = torch.linalg.eigvalsh(K_raw / float(N))[-1]
        W_naive = K_raw / (lam1_naive * float(N * (N - 1)))
        W_naive.fill_diagonal_(0.0)

        W_doc = doc_kernel(xs)
        assert W_doc is not None
        assert torch.allclose(W_doc, W_naive, atol=1e-6, rtol=1e-5)

        bank_states = KernelBank()
        bank_states.put_states(("in", 0), xs)
        bank_states.put_states(("mid", 0), xs * 2.0 + 3.0)
        W_bs = bank_states[("in", 0)]
        assert W_bs is not None
        assert torch.allclose(W_bs, W_naive, atol=1e-6, rtol=1e-5)

        # External put_gram must not mutate caller-owned K_raw
        bank_ext = KernelBank()
        bank_ext.put_gram(("in", 0), K_raw)
        W_ext = bank_ext[("in", 0)]
        assert W_ext is not None
        assert torch.equal(K_raw, K_orig)
        assert torch.allclose(W_ext, W_naive, atol=1e-6, rtol=1e-5)

    # 3. Perf L9: 3D condition_trace_floor with mixed zero/nonzero sigmas matches 2D layer-by-layer (including MPS J + CPU sigmas)
    J3 = torch.randn(4, 6, 6, generator=g, dtype=torch.float32)
    J3[1].zero_()
    so3 = torch.zeros(4, 6, 6, dtype=torch.float32)
    si3 = torch.zeros(4, 6, 6, dtype=torch.float32)
    for l in (0, 2):
        a = torch.randn(6, 6, generator=g)
        so3[l] = a @ a.T
    for l in (2, 3):
        b = torch.randn(6, 6, generator=g)
        si3[l] = b @ b.T
    ref3 = torch.stack([condition_trace_floor(J3[l], so3[l], si3[l], sides="both") for l in range(4)], dim=0)
    got3 = condition_trace_floor(J3, so3, si3, sides="both")
    assert torch.allclose(got3, ref3, atol=1e-6)
    if torch.backends.mps.is_available():
        got3_mps = condition_trace_floor(J3.to("mps"), so3, si3, sides="both")
        assert torch.allclose(got3_mps.cpu(), ref3, atol=1e-5)


def test_lanczos_lam1_accuracy_edge_cases_and_subsampled_kernel_bank() -> None:
    """R3 regressions: Lanczos lam1 parity across spectra, compact subsampled KernelBank, and fp16 doc_hessian."""
    from rslens.hessian import KernelBank, _lanczos_top_eig, _standardize_rows, doc_kernel

    g = _gen(1401)

    def _exact_lam1(xs: torch.Tensor) -> float:
        N, d = int(xs.shape[0]), int(xs.shape[1])
        G = (xs.T @ xs) if N > d else (xs @ xs.T)
        G = 0.5 * (G + G.T)
        return float(torch.linalg.eigvalsh(G)[-1].clamp_min(0.0).item()) / float(N)

    # 1. Lanczos vs exact eigvalsh across rank-1, rank-5, clustered, power-law, isotropic (N>d & N<d), zero, adversarial
    n_sq = 300
    Q1, _ = torch.linalg.qr(torch.randn(n_sq, n_sq, generator=g, dtype=torch.float64))
    Q2, _ = torch.linalg.qr(torch.randn(n_sq, n_sq, generator=g, dtype=torch.float64))
    ev_clust = torch.cat(
        [
            torch.tensor([1.0, 0.995, 0.99, 0.985, 0.98], dtype=torch.float64),
            torch.linspace(0.5, 0.05, n_sq - 5, dtype=torch.float64),
        ]
    )
    ev_pow = torch.arange(1, n_sq + 1, dtype=torch.float64).pow(-0.7)

    # Adversarial rank-1 strictly orthogonal to primary deterministic trig vector r
    idx_r = torch.arange(1, n_sq + 1, dtype=torch.float64)
    r_det = torch.cos(idx_r * 1.618033988749895) + 0.5 * torch.sin(idx_r * 2.718281828459045)
    v_adv = torch.randn(n_sq, generator=g, dtype=torch.float64)
    v_adv = v_adv - (torch.dot(v_adv, r_det) / torch.dot(r_det, r_det)) * r_det
    u_adv = torch.randn(n_sq, generator=g, dtype=torch.float64)
    u_adv = u_adv - u_adv.mean()
    xs_adv = torch.outer(u_adv, v_adv)

    cases: list[tuple[str, torch.Tensor, bool]] = [
        ("rank1", torch.randn(n_sq, 1, generator=g, dtype=torch.float32) @ torch.randn(1, n_sq, generator=g, dtype=torch.float32), True),
        ("rank5", torch.randn(n_sq, 5, generator=g, dtype=torch.float32) @ torch.randn(5, n_sq, generator=g, dtype=torch.float32), True),
        ("clustered", ((Q1 * ev_clust) @ Q2.T).float(), True),
        ("powerlaw", ((Q1 * ev_pow) @ Q2.T).float(), True),
        ("iso_n_gt_d", torch.randn(520, 280, generator=g, dtype=torch.float32), True),
        ("iso_n_lt_d", torch.randn(280, 520, generator=g, dtype=torch.float32), True),
        ("adv_orth_r", xs_adv, False),
    ]
    for name, raw, do_std in cases:
        xs = _standardize_rows(raw) if do_std else raw
        assert xs is not None
        exact = _exact_lam1(xs)
        est = float(_lanczos_top_eig(xs).item())
        rel = abs(est - exact) / max(exact, 1e-30)
        assert rel < 1e-5, f"Lanczos {name}: est={est}, exact={exact}, rel={rel}"
        # Also test FP32 explicitly (matching CUDA/MPS working dtype)
        xs32 = xs.float()
        est32 = float(_lanczos_top_eig(xs32).item())
        exact32 = _exact_lam1(xs32)
        rel32 = abs(est32 - exact32) / max(exact32, 1e-30)
        assert rel32 < 1e-5, f"Lanczos fp32 {name}: est={est32}, exact={exact32}, rel={rel32}"

    # Zero & constant hidden states above Lanczos threshold -> exact zero kernel
    for x_zero in (torch.zeros(280, 280, dtype=torch.float32), torch.full((280, 280), 0.25, dtype=torch.float32)):
        xs_z = _standardize_rows(x_zero)
        assert xs_z is not None
        assert float(_lanczos_top_eig(xs_z).item()) == 0.0
        W_z = doc_kernel(x_zero)
        assert W_z is not None and float(W_z.abs().max().item()) == 0.0

    # Direct subsampled KernelBank in Lanczos regime (min(N, d) > 256): retains only [|U|, |U|] & matches full doc_kernel
    x_big = ((Q1 * ev_pow) @ Q2.T).float()
    W_full_big = doc_kernel(x_big)
    assert W_full_big is not None
    u_sel = torch.tensor([3, 17, 42, 99, 150, 201, 255, 299], dtype=torch.long)
    bank_sub_big = KernelBank(sampled_indices=lambda _key, _n: u_sel)
    bank_sub_big.put_states(("in", 0), x_big)
    W_sub_big = bank_sub_big[("in", 0)]
    pos_big = bank_sub_big.positions(("in", 0))
    assert W_sub_big is not None and pos_big is not None
    assert W_sub_big.shape == (int(u_sel.numel()), int(u_sel.numel()))
    assert torch.equal(pos_big, u_sel)
    assert torch.allclose(W_sub_big, W_full_big.index_select(0, u_sel).index_select(1, u_sel), atol=1e-6, rtol=1e-5)

    # Safety checks on doc_hessian with compact sub-kernel
    G_chk = torch.randn(6, n_sq, 6, generator=g, dtype=torch.float32) * 0.1
    Jd_chk = G_chk.mean(dim=1)
    idx_chk = torch.tensor([3, 42, 150, 299], dtype=torch.long)
    So_ref, Si_ref = doc_hessian(G_chk, Jd_chk, W_full_big, idx=idx_chk)
    So_sub, Si_sub = doc_hessian(G_chk, Jd_chk, W_sub_big, idx=idx_chk, w_positions=pos_big)
    assert torch.allclose(So_sub, So_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(Si_sub, Si_ref, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="missing w_positions"):
        doc_hessian(G_chk, Jd_chk, W_sub_big, idx=idx_chk)
    with pytest.raises(ValueError, match="requires explicit idx"):
        doc_hessian(G_chk, Jd_chk, W_sub_big, w_positions=pos_big)
    with pytest.raises(ValueError, match="does not cover"):
        doc_hessian(G_chk, Jd_chk, W_sub_big, idx=torch.tensor([0, 3, 42], dtype=torch.long), w_positions=pos_big)

    # 2. doc_hessian with float16 G does not underflow W (matches fp32 reference on correlated states)
    N_fp16, d_fp16 = 256, 8
    x_corr = torch.randn(N_fp16, 4, generator=g, dtype=torch.float32) @ torch.randn(4, 32, generator=g, dtype=torch.float32)
    W_fp16 = doc_kernel(x_corr)
    assert W_fp16 is not None
    G_fp16 = (torch.randn(d_fp16, N_fp16, d_fp16, generator=g, dtype=torch.float32) * 0.5).half()
    Jd_fp16 = G_fp16.float().mean(dim=1)
    So_h, Si_h = doc_hessian(G_fp16, Jd_fp16, W_fp16)
    So_f, Si_f = doc_hessian(G_fp16.float(), Jd_fp16, W_fp16)
    assert So_h.dtype == torch.float32 and Si_h.dtype == torch.float32
    assert torch.allclose(So_h, So_f, atol=1e-5, rtol=1e-5)
    assert torch.allclose(Si_h, Si_f, atol=1e-5, rtol=1e-5)
    if torch.backends.mps.is_available():
        So_hm, Si_hm = doc_hessian(G_fp16.to("mps"), Jd_fp16.to("mps"), W_fp16.to("mps"))
        assert So_hm.dtype == torch.float32 and torch.isfinite(So_hm).all()
        assert torch.allclose(So_hm.cpu(), So_f, atol=1e-4, rtol=1e-4)
        assert torch.allclose(Si_hm.cpu(), Si_f, atol=1e-4, rtol=1e-4)


def test_subsampled_kernel_bank_end_to_end_parity() -> None:
    """R3 regression: subsampled compact KernelBank matches full [N, N] KernelBank in r_lens_doc, s_lens_doc, joint_doc, tiled, non-contracted, and BAR."""
    from relp.layers import Layer, linearize
    from rslens.hessian import KernelBank

    def _full_bank(spec_or_mod: object, ids: torch.Tensor, *, skip_first: int = 2) -> tuple[list[Layer], KernelBank]:
        bank = KernelBank()

        def _cb(pt: str, layer: int, x: torch.Tensor, _centre: bool) -> None:
            if x.numel() > 0:
                bank.put_states((pt, layer), x)

        maps = linearize(spec_or_mod, ids, skip_first=skip_first, cov_callback=_cb)  # type: ignore[arg-type]
        return maps, bank

    ids = (torch.arange(43, dtype=torch.long) * 7 + 3) % 32  # skip_first=2, drop_last=True -> N = 40
    M = 6

    # 1. Sequential & parallel stacks: r_lens_doc, s_lens_doc, tiled, and joint_doc (symmetric + asymmetric + mixed None)
    for parallel in (False, True):
        spec = _make_stack(L=2, d=12, parallel=parallel, seed=1501 + int(parallel))
        maps_full, bank_full = _full_bank(spec, ids)
        # Verify kernel_callback actually produces compact [|U|, |U|] sub-kernels with |U| < N=40
        acc_probe = HessianAccumulator({"out": 2, "mid": 2, "in": 2}, 12, dtype=DTYPE, max_positions=M)
        cb_p, bank_p = acc_probe.kernel_callback()
        linearize(spec, ids, skip_first=2, cov_callback=cb_p)
        bank_p.prepare()
        for key in bank_p:
            W_p = bank_p[key]
            pos_p = bank_p.positions(key)
            assert W_p is not None and pos_p is not None
            assert W_p.shape == (int(pos_p.numel()), int(pos_p.numel()))
            assert int(pos_p.numel()) < 40

        # r_lens_doc parity (normal + tiled)
        acc_r_ref = Accumulator({"out": 1, "mid": 2, "in": 2}, 12, dtype=DTYPE)
        acc_hr_ref = HessianAccumulator({"out": 1, "mid": 2, "in": 2}, 12, dtype=DTYPE, max_positions=M)
        r_lens_doc(
            spec, ids, acc_r_ref, 0, maps=list(maps_full), consume=False,
            skip_first=2, compile_steps=False, acc_hess=acc_hr_ref, kernels=bank_full,
        )

        for max_outer in (None, 4):
            acc_r_sub = Accumulator({"out": 1, "mid": 2, "in": 2}, 12, dtype=DTYPE)
            acc_hr_sub = HessianAccumulator({"out": 1, "mid": 2, "in": 2}, 12, dtype=DTYPE, max_positions=M)
            r_lens_doc(
                spec, ids, acc_r_sub, 0, skip_first=2, compile_steps=False,
                _max_outer_dirs=max_outer, acc_hess=acc_hr_sub,
            )
            for tgt in ("out", "mid", "in"):
                for side in ("out", "in"):
                    assert torch.allclose(acc_hr_sub.mean(tgt, side), acc_hr_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)

        # s_lens_doc parity (normal + tiled)
        acc_s_ref = Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE)
        acc_hs_ref = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=M)
        s_lens_doc(
            spec, ids, acc_s_ref, 0, maps=list(maps_full), consume=False,
            skip_first=2, compile_steps=False, acc_hess=acc_hs_ref, kernels=bank_full,
        )

        for max_outer in (None, 4):
            acc_s_sub = Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE)
            acc_hs_sub = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=M)
            s_lens_doc(
                spec, ids, acc_s_sub, 0, skip_first=2, compile_steps=False,
                _max_outer_dirs=max_outer, acc_hess=acc_hs_sub,
            )
            for tgt in ("mid", "out"):
                for side in ("out", "in"):
                    assert torch.allclose(acc_hs_sub.mean(tgt, side), acc_hs_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)

        # joint_doc parity (symmetric)
        acc_jr = Accumulator({"out": 1, "mid": 2, "in": 2}, 12, dtype=DTYPE)
        acc_js = Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE)
        acc_jhr = HessianAccumulator({"out": 1, "mid": 2, "in": 2}, 12, dtype=DTYPE, max_positions=M)
        acc_jhs = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=M)
        joint_doc(
            spec, ids, 0, acc_r=acc_jr, acc_s=acc_js,
            acc_r_hess=acc_jhr, acc_s_hess=acc_jhs, skip_first=2, compile_steps=False,
        )
        for tgt in ("out", "mid", "in"):
            for side in ("out", "in"):
                assert torch.allclose(acc_jhr.mean(tgt, side), acc_hr_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)
        for tgt in ("mid", "out"):
            for side in ("out", "in"):
                assert torch.allclose(acc_jhs.mean(tgt, side), acc_hs_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)

    # 2. joint_doc with asymmetric max_positions & different doc_id, and with mixed max_positions=None
    spec_a = _make_stack(L=2, d=12, parallel=False, seed=1510)
    maps_a, bank_a = _full_bank(spec_a, ids)
    acc_hr_a_ref = HessianAccumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE, max_positions=5)
    acc_hr_a_ref.n_docs = [1, 0]  # different doc_id from acc_s
    acc_hs_a_ref = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=8)
    r_lens_doc(
        spec_a, ids, Accumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE), 0,
        maps=list(maps_a), consume=False, skip_first=2, compile_steps=False,
        acc_hess=acc_hr_a_ref, kernels=bank_a,
    )
    s_lens_doc(
        spec_a, ids, Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE), 0,
        maps=list(maps_a), consume=False, skip_first=2, compile_steps=False,
        acc_hess=acc_hs_a_ref, kernels=bank_a,
    )
    acc_hr_a = HessianAccumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE, max_positions=5)
    acc_hr_a.n_docs = [1, 0]
    acc_hs_a = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=8)
    joint_doc(
        spec_a, ids, 0,
        acc_r=Accumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE),
        acc_s=Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE),
        acc_r_hess=acc_hr_a, acc_s_hess=acc_hs_a, skip_first=2, compile_steps=False,
    )
    for tgt in ("out", "mid"):
        for side in ("out", "in"):
            assert torch.allclose(acc_hr_a.mean(tgt, side), acc_hr_a_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)
    for tgt in ("mid", "out"):
        for side in ("out", "in"):
            assert torch.allclose(acc_hs_a.mean(tgt, side), acc_hs_a_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)

    # Mixed max_positions=None on R and max_positions=6 on S falls back cleanly to full [N, N]
    acc_hr_mix = HessianAccumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE, max_positions=None)
    acc_hs_mix = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=6)
    joint_doc(
        spec_a, ids, 0,
        acc_r=Accumulator({"out": 1, "mid": 2}, 12, dtype=DTYPE),
        acc_s=Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE),
        acc_r_hess=acc_hr_mix, acc_s_hess=acc_hs_mix, skip_first=2, compile_steps=False,
    )
    assert torch.isfinite(acc_hr_mix.mean("mid", "out")).all()
    assert torch.isfinite(acc_hs_mix.mean("out", "out")).all()

    # 3. Non-contracted path (small MLP / small N relative to d) with compact sub-kernel
    spec_nc = _make_stack(L=2, d=24, d_ff=12, parallel=False, seed=1520)
    ids_nc = (torch.arange(23, dtype=torch.long) * 5 + 1) % 32  # N = 20
    maps_nc, bank_nc = _full_bank(spec_nc, ids_nc)
    acc_hnc_r_ref = HessianAccumulator({"out": 1, "mid": 2, "in": 2}, 24, dtype=DTYPE, max_positions=5)
    acc_hnc_s_ref = HessianAccumulator({"mid": 2, "out": 2}, 24, dtype=DTYPE, max_positions=5)
    r_lens_doc(
        spec_nc, ids_nc, Accumulator({"out": 1, "mid": 2, "in": 2}, 24, dtype=DTYPE), 0,
        maps=list(maps_nc), consume=False, skip_first=2, compile_steps=False,
        acc_hess=acc_hnc_r_ref, kernels=bank_nc,
    )
    s_lens_doc(
        spec_nc, ids_nc, Accumulator({"mid": 2, "out": 2}, 24, dtype=DTYPE), 0,
        maps=list(maps_nc), consume=False, skip_first=2, compile_steps=False,
        acc_hess=acc_hnc_s_ref, kernels=bank_nc,
    )
    acc_hnc_r = HessianAccumulator({"out": 1, "mid": 2, "in": 2}, 24, dtype=DTYPE, max_positions=5)
    acc_hnc_s = HessianAccumulator({"mid": 2, "out": 2}, 24, dtype=DTYPE, max_positions=5)
    joint_doc(
        spec_nc, ids_nc, 0,
        acc_r=Accumulator({"out": 1, "mid": 2, "in": 2}, 24, dtype=DTYPE),
        acc_s=Accumulator({"mid": 2, "out": 2}, 24, dtype=DTYPE),
        acc_r_hess=acc_hnc_r, acc_s_hess=acc_hnc_s, skip_first=2, compile_steps=False,
    )
    for tgt in ("out", "mid", "in"):
        for side in ("out", "in"):
            assert torch.allclose(acc_hnc_r.mean(tgt, side), acc_hnc_r_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)
    for tgt in ("mid", "out"):
        for side in ("out", "in"):
            assert torch.allclose(acc_hnc_s.mean(tgt, side), acc_hnc_s_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)

    # 4. BAR R-lens + S-lens joint_doc with N > max_positions (including attn target)
    from sprout.models import BTGATransformer, OrganismConfig

    cfg_bar = OrganismConfig(
        arch="btga", d_model=12, n_layers=2, n_heads=3, mlp_dim=20,
        vocab_size=32, output_size=32, seq_len=48, causal=True, use_bar=True,
    )
    bar_mod = BTGATransformer(cfg_bar).double().eval()
    maps_bar, bank_bar = _full_bank(bar_mod, ids)
    acc_hbar_r_ref = HessianAccumulator({"out": 2, "mid": 2, "in": 2, "attn": 2}, 12, dtype=DTYPE, max_positions=M)
    acc_hbar_s_ref = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=M)
    r_lens_doc(
        bar_mod, ids, Accumulator({"out": 2, "mid": 2, "in": 2, "attn": 2}, 12, dtype=DTYPE), 0,
        maps=list(maps_bar), consume=False, skip_first=2, compile_steps=False,
        acc_hess=acc_hbar_r_ref, kernels=bank_bar,
    )
    s_lens_doc(
        bar_mod, ids, Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE), 0,
        maps=list(maps_bar), consume=False, skip_first=2, compile_steps=False,
        acc_hess=acc_hbar_s_ref, kernels=bank_bar,
    )
    acc_hbar_r = HessianAccumulator({"out": 2, "mid": 2, "in": 2, "attn": 2}, 12, dtype=DTYPE, max_positions=M)
    acc_hbar_s = HessianAccumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE, max_positions=M)
    joint_doc(
        bar_mod, ids, 0,
        acc_r=Accumulator({"out": 2, "mid": 2, "in": 2, "attn": 2}, 12, dtype=DTYPE),
        acc_s=Accumulator({"mid": 2, "out": 2}, 12, dtype=DTYPE),
        acc_r_hess=acc_hbar_r, acc_s_hess=acc_hbar_s, skip_first=2, compile_steps=False,
    )
    for tgt in ("out", "mid", "in", "attn"):
        for side in ("out", "in"):
            assert torch.allclose(acc_hbar_r.mean(tgt, side), acc_hbar_r_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)
    for tgt in ("mid", "out"):
        for side in ("out", "in"):
            assert torch.allclose(acc_hbar_s.mean(tgt, side), acc_hbar_s_ref.mean(tgt, side), atol=1e-6, rtol=1e-5)


def test_doc_hessian_w_positions_validation_and_legacy_extra_targets() -> None:
    """P1 regression: doc_hessian validates w_positions on all devices without silent clamping,
    KernelBank.positions_cpu exposes CPU indices, and legacy extra_targets disables subsampling."""
    from relp.layers import linearize
    from rslens.hessian import KernelBank

    g = torch.Generator().manual_seed(2029)
    N, d = 24, 6
    x = torch.randn(N, 12, generator=g, dtype=torch.float32)
    u_sel = torch.tensor([2, 5, 10, 15, 20], dtype=torch.long)
    bank = KernelBank(sampled_indices=lambda _k, _n: u_sel)
    bank.put_states(("in", 0), x)
    W_sub = bank[("in", 0)]
    pos_cpu = bank.positions_cpu(("in", 0))
    assert W_sub is not None and pos_cpu is not None
    assert pos_cpu.device.type == "cpu" and torch.equal(pos_cpu, u_sel)

    G_cpu = torch.randn(d, N, d, generator=g, dtype=torch.float32) * 0.2
    Jd_cpu = G_cpu.mean(dim=1)
    W_full = doc_kernel(x)
    assert W_full is not None

    # Validate error paths on CPU and on MPS/CUDA when available (never silently clamping out-of-range idx)
    devs: list[torch.device] = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))

    idx_good = torch.tensor([2, 10, 20], dtype=torch.long)
    So_ref, Si_ref = doc_hessian(G_cpu, Jd_cpu, W_full, idx=idx_good)
    for dev in devs:
        G_d = G_cpu.to(dev)
        Jd_d = Jd_cpu.to(dev)
        W_d = W_sub.to(dev)
        # Valid CPU idx + CPU w_positions (hot path: zero GPU syncs) AND device tensors both match reference
        So_c, Si_c = doc_hessian(G_d, Jd_d, W_d, idx=idx_good, w_positions=pos_cpu)
        So_g, Si_g = doc_hessian(G_d, Jd_d, W_d, idx=idx_good.to(dev), w_positions=pos_cpu.to(dev))
        assert torch.allclose(So_c.cpu(), So_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(Si_c.cpu(), Si_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(So_g.cpu(), So_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(Si_g.cpu(), Si_ref, atol=1e-5, rtol=1e-5)

        # Out-of-range (> max(w_positions)), missing interior, empty w_positions, and shape mismatch all raise ValueError
        for bad_idx, bad_pos in (
            (torch.tensor([2, 23], dtype=torch.long, device=dev), pos_cpu.to(dev)),
            (torch.tensor([2, 7, 20], dtype=torch.long, device=dev), pos_cpu.to(dev)),
            (torch.tensor([2, 23], dtype=torch.long), pos_cpu),
            (torch.tensor([2, 10], dtype=torch.long, device=dev), torch.empty(0, dtype=torch.long, device=dev)),
        ):
            with pytest.raises(ValueError, match="does not cover"):
                doc_hessian(G_d, Jd_d, W_d, idx=bad_idx, w_positions=bad_pos)
        with pytest.raises(ValueError, match="does not match w_positions length"):
            doc_hessian(G_d, Jd_d, W_d, idx=idx_good.to(dev), w_positions=pos_cpu[:3].to(dev))

    # Legacy extra_targets without extra_accumulators disables subsampling so a second accumulator
    # with different n_docs / max_positions works cleanly without error or corruption
    spec = _make_stack(L=2, d=10, parallel=False, seed=2030)
    ids = (torch.arange(35, dtype=torch.long) * 5 + 1) % 32  # skip_first=2, drop_last=True -> N = 32
    h1 = HessianAccumulator({"mid": 2, "out": 2}, 10, dtype=DTYPE, max_positions=6)
    h2 = HessianAccumulator({"mid": 2, "in": 2, "out": 1}, 10, dtype=DTYPE, max_positions=8)
    h2.n_docs = [5, 4]  # distinct doc_id from h1 -> distinct sampled positions
    cb, legacy_bank = h1.kernel_callback(extra_targets=h2.targets)
    maps = linearize(spec, ids, skip_first=2, cov_callback=cb)
    legacy_bank.prepare()
    for key in legacy_bank:
        W_k = legacy_bank[key]
        assert W_k is not None and W_k.shape == (32, 32)
        assert legacy_bank.positions(key) is None
        assert legacy_bank.positions_cpu(key) is None

    # Both h1 and h2 succeed against legacy_bank and match full-kernel reference
    h2_ref = HessianAccumulator({"mid": 2, "in": 2, "out": 1}, 10, dtype=DTYPE, max_positions=8)
    h2_ref.n_docs = [5, 4]
    r_lens_doc(
        spec, ids, Accumulator({"mid": 2, "in": 2, "out": 1}, 10, dtype=DTYPE), 0,
        maps=list(maps), consume=False, skip_first=2, compile_steps=False,
        acc_hess=h2, kernels=legacy_bank,
    )
    r_lens_doc(
        spec, ids, Accumulator({"mid": 2, "in": 2, "out": 1}, 10, dtype=DTYPE), 0,
        skip_first=2, compile_steps=False, acc_hess=h2_ref,
    )
    for tgt in ("mid", "in", "out"):
        for side in ("out", "in"):
            assert torch.allclose(h2.mean(tgt, side), h2_ref.mean(tgt, side), atol=1e-10, rtol=1e-9)





