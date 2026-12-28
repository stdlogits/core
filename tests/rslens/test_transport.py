"""Tests for rslens.transport: FP64 brute-force Jacobian parity across architectures, doc weighting, basis/probing, and Sprout integration."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import pytest
import torch
from relp.ops import (
    relp_attention,
    relp_bar_router,
    relp_deltanet,
    relp_moe,
    relp_norm,
    relp_swiglu,
)
from relp.rules import Rules
from relp.spec import (
    AttentionSpec,
    BlockSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    MoESpec,
    NormSpec,
    RouterSpec,
    StackSpec,
)
from sprout.models import BTGATransformer, HybridTransformer, OrganismConfig

from rslens.metric import Sums
from rslens.transport import Accumulator, fit_rs_lenses, input_reads_doc, joint_doc, r_lens_doc, s_lens_doc

DTYPE = torch.float64


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(shape: tuple[int, ...], g: torch.Generator, scale: float = 0.25) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=DTYPE) * scale


def _make_rope(T: int, rd: int) -> tuple[torch.Tensor, torch.Tensor]:
    if rd == 0:
        return torch.ones(T, 0, dtype=DTYPE), torch.zeros(T, 0, dtype=DTYPE)
    pos = torch.arange(T, dtype=DTYPE)[:, None]
    inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, dtype=DTYPE) / rd))
    ang = pos * inv[None, :]
    emb = torch.cat((ang, ang), dim=-1)
    return emb.cos(), emb.sin()


def _make_norm(d: int, g: torch.Generator, *, centred: bool = False) -> NormSpec:
    w = 1.0 + _randn((d,), g, 0.2)
    b = _randn((d,), g, 0.1) if centred else None
    return NormSpec(weight=w, eps=1e-6, centred=centred, bias=b)


def _make_dense_mlp(d: int, d_ff: int, g: torch.Generator, *, gated: bool = True) -> DenseMLPSpec:
    return DenseMLPSpec(
        wg=_randn((d_ff, d), g),
        wu=_randn((d_ff, d), g) if gated else None,
        wd=_randn((d, d_ff), g),
        act_name="silu",
    )


def _make_moe(d: int, d_ff: int, E: int, k: int, g: torch.Generator) -> MoESpec:
    return MoESpec(
        router_w=_randn((E, d), g, 0.5),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=_randn((E, 2 * d_ff, d), g),
        down_proj=_randn((E, d, d_ff), g),
        act_name="silu",
        shared_expert=_make_dense_mlp(d, d_ff, g),
        shared_expert_gate_w=_randn((1, d), g),
    )


def _make_attn(
    d: int,
    Hq: int,
    Hk: int,
    hd: int,
    T_max: int,
    g: torch.Generator,
    *,
    gated: bool = False,
    btga: bool = False,
    rope: bool = True,
) -> AttentionSpec:
    wq = _randn((Hq * hd, d), g)
    wk = _randn((Hk * hd, d), g)
    wv = _randn((Hk * hd, d), g)
    wo = _randn((d, Hq * hd), g)
    w_gate = _randn((Hq * hd, d), g) if (gated or btga) else None
    q_norm = _make_norm(hd, g) if btga else None
    k_norm = NormSpec(weight=None, eps=1e-6) if btga else None
    B = torch.eye(hd, dtype=DTYPE).unsqueeze(0).expand(Hq, hd, hd).clone() + _randn((Hq, hd, hd), g, 0.15) if btga else None
    return AttentionSpec(
        wo=wo,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=wq,
        wk=wk,
        wv=wv,
        w_gate=w_gate,
        q_norm=q_norm,
        k_norm=k_norm,
        qk_silu=btga,
        B=B,
        causal=True,
        rope_tables=_make_rope(T_max, hd) if (rope and not btga) else None,
    )


def _make_deltanet(d: int, hk: int, hv: int, dk: int, dv: int, g: torch.Generator, *, bilinear: bool = True) -> DeltaNetSpec:
    C = 2 * hk * dk + hv * dv
    B_mat = torch.eye(dk, dtype=DTYPE).unsqueeze(0).expand(hk, dk, dk).clone() + _randn((hk, dk, dk), g, 0.15) if bilinear else None
    return DeltaNetSpec(
        w_qkv=_randn((C, d), g),
        w_z=_randn((hv * dv, d), g),
        w_a=_randn((hv, d), g),
        w_b=_randn((hv, d), g),
        w_out=_randn((d, hv * dv), g),
        conv_w=_randn((C, 3), g, 0.4),
        A_log=_randn((hv,), g, 0.2),
        dt_bias=_randn((hv,), g, 0.2),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=1.0 + _randn((dv,), g, 0.2), eps=1e-6),
        B=B_mat,
        gate_act="sigmoid" if bilinear else "silu",
        beta_scale=2.0 if bilinear else 1.0,
    )


def _make_stack(kind: str, seed: int = 0) -> StackSpec:
    g = _gen(seed)
    d, T_max = 8, 16
    V = 32
    emb = _randn((V, d), g, 0.5)
    blocks: list[BlockSpec] = []
    readout_router: RouterSpec | None = None

    if kind == "dense":
        for l in range(2):
            blocks.append(
                BlockSpec(
                    layer_idx=l,
                    mixer=_make_attn(d, 2, 2, 4, T_max, g),
                    mlp=_make_dense_mlp(d, 10, g),
                    n1=_make_norm(d, g),
                    n2=_make_norm(d, g),
                )
            )
    elif kind == "btga":
        for l in range(2):
            blocks.append(
                BlockSpec(
                    layer_idx=l,
                    mixer=_make_attn(d, 2, 2, 4, T_max, g, btga=True),
                    mlp=_make_dense_mlp(d, 10, g),
                    n1=_make_norm(d, g),
                    n2=_make_norm(d, g),
                    attn_gain=0.8,
                    mlp_gain=0.9,
                )
            )
    elif kind == "deltanet":
        for l in range(2):
            blocks.append(
                BlockSpec(
                    layer_idx=l,
                    mixer=_make_deltanet(d, 2, 2, 4, 4, g, bilinear=(l == 0)),
                    mlp=_make_dense_mlp(d, 10, g),
                    n1=_make_norm(d, g),
                    n2=_make_norm(d, g),
                )
            )
    elif kind == "moe":
        for l in range(2):
            blocks.append(
                BlockSpec(
                    layer_idx=l,
                    mixer=_make_attn(d, 2, 1, 4, T_max, g, gated=True),
                    mlp=_make_moe(d, 4, 3, 2, g),
                    n1=_make_norm(d, g),
                    n2=_make_norm(d, g),
                )
            )
    elif kind == "parallel":
        for l in range(2):
            blocks.append(
                BlockSpec(
                    layer_idx=l,
                    mixer=_make_attn(d, 2, 2, 4, T_max, g),
                    mlp=_make_dense_mlp(d, 10, g, gated=False),
                    n1=_make_norm(d, g, centred=True),
                    n2=_make_norm(d, g, centred=True),
                    parallel=True,
                )
            )
    elif kind == "bar":
        for l in range(2):
            # 2 layers, 1 cell (layer 0 opens, layer 1 closes)
            attn_r = RouterSpec(query=_randn((d,), g, 0.3), bias=_randn((2,), g, 0.2)) if l == 1 else None
            mlp_r = RouterSpec(query=_randn((d,), g, 0.3), bias=_randn((2,), g, 0.2))
            blocks.append(
                BlockSpec(
                    layer_idx=l,
                    mixer=_make_attn(d, 2, 2, 4, T_max, g, btga=True),
                    mlp=_make_dense_mlp(d, 10, g),
                    n1=_make_norm(d, g),
                    n2=_make_norm(d, g),
                    attn_router=attn_r,
                    mlp_router=mlp_r,
                    attn_gain=0.85,
                    mlp_gain=0.95,
                    opens_cell=(l == 0),
                    closes_cell=(l == 1),
                )
            )
        readout_router = RouterSpec(query=_randn((d,), g, 0.3), bias=_randn((2,), g, 0.2))
    else:
        raise ValueError(kind)

    return StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=emb,
        final_norm=_make_norm(d, g, centred=(kind == "parallel")),
        readout_router=readout_router,
    )


def _forward_with_site_probes(
    spec: StackSpec,
    h0: torch.Tensor,
    *,
    rules: Rules,
    deltas: Mapping[tuple[str, int], torch.Tensor] | None = None,
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[tuple[str, int], torch.Tensor]]:
    """Autograd forward pass using ``relp.ops`` recording every site and adding optional probe perturbations."""
    B, T, _ = h0.shape
    h = h0
    is_bar = spec.readout_router is not None or any(b.attn_router is not None or b.mlp_router is not None for b in spec.blocks)
    bank: list[torch.Tensor] = [h] if is_bar else []
    partial: torch.Tensor | None = None
    sites: dict[tuple[str, int], torch.Tensor] = {}

    t_idx = torch.arange(T, device=h.device)[:, None]
    s_idx = torch.arange(T, device=h.device)[None, :]
    causal = (s_idx <= t_idx).unsqueeze(0).unsqueeze(0).expand(B, 1, T, T)

    for blk in spec.blocks:
        i = blk.layer_idx
        if is_bar:
            attn_srcs = bank if (blk.opens_cell or partial is None) else [*bank, partial]
            h_a = relp_bar_router(blk.attn_router, attn_srcs, rules=rules) if blk.attn_router is not None else attn_srcs[0]
            if i > 0:
                sites[("out", i - 1)] = h_a
            sites[("in", i)] = h_a
            if deltas is not None and ("in", i) in deltas:
                h_a = h_a + deltas[("in", i)]
        else:
            sites[("in", i)] = h
            if deltas is not None and ("in", i) in deltas:
                h = h + deltas[("in", i)]
            if blk.parallel and deltas is not None and ("mid", i) in deltas:
                h = h + deltas[("mid", i)]
            h_a = h

        if blk.mixer is not None:
            x1 = relp_norm(h_a, blk.n1, rules=rules)
            sx1 = relp_norm(h_a, blk.n1, rules="standard") if (rules == "relp" and blk.n1 is not None) else x1
            if isinstance(blk.mixer, DeltaNetSpec):
                a = relp_deltanet(x1, blk.mixer, scores_x=sx1, rules=rules)
            else:
                a = relp_attention(x1, blk.mixer, scores_x=sx1, mask=causal if blk.mixer.causal else None, rules=rules)
            if blk.post1 is not None:
                a = relp_norm(a, blk.post1, rules=rules)
            if blk.attn_gain != 1.0:
                a = a * blk.attn_gain
        else:
            a = torch.zeros_like(h_a)

        if inject_resid is not None and (i, "attn") in inject_resid:
            a = a + inject_resid[(i, "attn")].to(a.dtype)

        if is_bar:
            partial = a if (blk.opens_cell or partial is None) else (partial + a)
            if deltas is not None and ("attn", i) in deltas:
                partial = partial + deltas[("attn", i)]
            h_mid = relp_bar_router(blk.mlp_router, [*bank, partial], rules=rules) if blk.mlp_router is not None else partial
            sites[("mid", i)] = h_mid
            if deltas is not None and ("mid", i) in deltas:
                h_mid = h_mid + deltas[("mid", i)]
        else:
            h_mid = h if blk.parallel else (h + a)
            sites[("mid", i)] = h_mid
            if (not blk.parallel) and deltas is not None and ("mid", i) in deltas:
                h_mid = h_mid + deltas[("mid", i)]

        if blk.mlp is not None:
            x2 = relp_norm(h_mid, blk.n2, rules=rules)
            if isinstance(blk.mlp, MoESpec):
                sx2 = relp_norm(h_mid, blk.n2, rules="standard") if (rules == "relp" and blk.n2 is not None) else x2
                z = relp_moe(x2, blk.mlp, scores_x=sx2, rules=rules)
            else:
                z = relp_swiglu(x2, blk.mlp, rules=rules)
            if blk.post2 is not None:
                z = relp_norm(z, blk.post2, rules=rules)
            if blk.mlp_gain != 1.0:
                z = z * blk.mlp_gain
        else:
            z = torch.zeros_like(h_mid)

        if inject_resid is not None and (i, "mlp") in inject_resid:
            z = z + inject_resid[(i, "mlp")].to(z.dtype)

        if is_bar:
            assert partial is not None
            partial = partial + z
            if deltas is not None and ("out", i) in deltas:
                partial = partial + deltas[("out", i)]
            if blk.closes_cell:
                bank.append(partial)
                partial = None
            h = h_mid
        else:
            h_out = h_mid + z
            if blk.parallel:
                h_out = h_out + a
            sites[("out", i)] = h_out
            if deltas is not None and ("out", i) in deltas:
                h_out = h_out + deltas[("out", i)]
            h = h_out

    if is_bar:
        final_srcs = bank if partial is None else [*bank, partial]
        h = relp_bar_router(spec.readout_router, final_srcs, rules=rules) if spec.readout_router is not None else final_srcs[-1]
        sites[("out", spec.n_layers - 1)] = h

    return h, sites


def _brute_force_s_r(
    spec: StackSpec,
    ids: torch.Tensor,
    *,
    skip_first: int,
    drop_last: bool,
    rules: Rules,
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Exact brute-force autograd S-lens and R-lens averaged over valid positions ``[skip_first, T_eff)``."""
    assert spec.embed_weight is not None
    ids_eff = ids[:-1] if drop_last else ids
    T_eff = int(ids_eff.shape[0])
    N = T_eff - skip_first
    d = spec.d_model
    L = spec.n_layers
    is_bar = spec.readout_router is not None

    h0_base = spec.embed_weight[ids_eff].unsqueeze(0).detach()  # [1, T_eff, d]

    # S-lens: sum_{s >= S} mean_{t >= S} d site(t) / d h0(s)
    # Using reverse-mode autograd on sum_{t >= S} site(t)[c] wrt h0[:, S:] gives exact row c of S!
    S_mid = torch.zeros(L, d, d, dtype=DTYPE)
    S_out = torch.zeros(L, d, d, dtype=DTYPE)
    for l in range(L):
        for kind, dst in (("mid", S_mid), ("out", S_out)):
            for c in range(d):
                h0 = h0_base.clone().requires_grad_(True)
                _, sites = _forward_with_site_probes(spec, h0, rules=rules, inject_resid=inject_resid)
                val = sites[(kind, l)][0, skip_first:, c].sum() / float(N)
                (grad,) = torch.autograd.grad(val, h0)
                dst[l, c] = grad[0, skip_first:].sum(dim=0)

    # R-lens: mean_{t >= S} sum_{t' >= S} d h_final(t')[c] / d delta_site(t)
    R_mid = torch.zeros(L, d, d, dtype=DTYPE)
    R_in = torch.zeros(L, d, d, dtype=DTYPE)
    R_out = torch.zeros(L if is_bar else L - 1, d, d, dtype=DTYPE)
    R_attn = torch.zeros(L, d, d, dtype=DTYPE) if is_bar else None

    probe_keys: list[tuple[str, int]] = [("mid", l) for l in range(L)] + [("in", l) for l in range(L)]
    probe_keys += [("out", l) for l in range(L if is_bar else L - 1)]
    if is_bar:
        probe_keys += [("attn", l) for l in range(L)]

    for c in range(d):
        deltas = {k: torch.zeros_like(h0_base, requires_grad=True) for k in probe_keys}
        h_final, _ = _forward_with_site_probes(spec, h0_base, rules=rules, deltas=deltas, inject_resid=inject_resid)
        scalar = h_final[0, skip_first:, c].sum() / float(N)
        grads = torch.autograd.grad(scalar, [deltas[k] for k in probe_keys], allow_unused=True)
        for (kind, l), gr in zip(probe_keys, grads, strict=True):
            row = torch.zeros(d, dtype=DTYPE) if gr is None else gr[0, skip_first:].sum(dim=0)
            if kind == "mid":
                R_mid[l, c] = row
            elif kind == "in":
                R_in[l, c] = row
            elif kind == "out":
                R_out[l, c] = row
            elif kind == "attn" and R_attn is not None:
                R_attn[l, c] = row

    r_out_dict: dict[str, torch.Tensor] = {"mid": R_mid, "in": R_in, "out": R_out}
    if R_attn is not None:
        r_out_dict["attn"] = R_attn
    return {"mid": S_mid, "out": S_out}, r_out_dict


@pytest.mark.parametrize("arch_kind", ["dense", "btga", "deltanet", "moe", "parallel", "bar"])
@pytest.mark.parametrize("rules", ["relp", "standard"])
def test_transport_exact_fp64_jacobian_parity(arch_kind: str, rules: Rules) -> None:
    spec = _make_stack(arch_kind, seed=10)
    ids = torch.tensor([1, 5, 3, 9, 2, 7, 4], dtype=torch.long)
    skip_first = 2
    L, d = spec.n_layers, spec.d_model
    is_bar = arch_kind == "bar"

    s_ref, r_ref = _brute_force_s_r(spec, ids, skip_first=skip_first, drop_last=True, rules=rules)

    acc_s = Accumulator({"mid": L, "out": L}, d, dtype=DTYPE)
    r_layers_map = {"out": L, "mid": L, "in": L, "attn": L} if is_bar else {"out": L - 1, "mid": L, "in": L}
    acc_r = Accumulator(r_layers_map, d, dtype=DTYPE)
    acc_cov = Sums(L, d, dtype=DTYPE)

    joint_doc(
        spec,
        ids,
        0,
        acc_r=acc_r,
        acc_s=acc_s,
        acc_cov=acc_cov,
        dim_batch=2,
        skip_first=skip_first,
        drop_last=True,
        rules=rules,
    )

    assert torch.allclose(acc_s.mean("mid"), s_ref["mid"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(acc_s.mean("out"), s_ref["out"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(acc_r.mean("mid"), r_ref["mid"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(acc_r.mean("in"), r_ref["in"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(acc_r.mean("out"), r_ref["out"], atol=1e-10, rtol=1e-9)
    if is_bar:
        assert torch.allclose(acc_r.mean("attn"), r_ref["attn"], atol=1e-10, rtol=1e-9)
    assert acc_cov.n_docs == [1, 0]
    assert float(acc_cov.sums["n"][0].item()) == pytest.approx(float(len(ids) - 1 - skip_first))

    # Standalone s_lens_doc and r_lens_doc match fused joint_doc identically
    acc_s_solo = Accumulator({"mid": L, "out": L}, d, dtype=DTYPE)
    acc_r_solo = Accumulator(r_layers_map, d, dtype=DTYPE)
    s_lens_doc(spec, ids, acc_s_solo, 0, dim_batch=2, skip_first=skip_first, drop_last=True, rules=rules)
    r_lens_doc(spec, ids, acc_r_solo, 0, dim_batch=2, skip_first=skip_first, drop_last=True, rules=rules)
    assert torch.allclose(acc_s_solo.mean("out"), acc_s.mean("out"), atol=1e-12)
    assert torch.allclose(acc_r_solo.mean("mid"), acc_r.mean("mid"), atol=1e-12)
    assert torch.allclose(acc_r_solo.mean("out"), acc_r.mean("out"), atol=1e-12)


def test_doc_weighting_skip_first_zero_and_inject_resid() -> None:
    spec = _make_stack("dense", seed=20)
    L, d = spec.n_layers, spec.d_model
    doc_short = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)       # T=5, drop_last=True => N=4
    doc_long = torch.tensor([6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.long)  # T=9 => N=8

    # Separate single-doc means
    acc_short = Accumulator({"mid": L, "out": L}, d, doc_weighting="positions", dtype=DTYPE)
    acc_long = Accumulator({"mid": L, "out": L}, d, doc_weighting="positions", dtype=DTYPE)
    s_lens_doc(spec, doc_short, acc_short, 0, skip_first=0, drop_last=True)
    s_lens_doc(spec, doc_long, acc_long, 0, skip_first=0, drop_last=True)
    m_short = acc_short.mean("out")
    m_long = acc_long.mean("out")

    # Position-weighted vs equal-doc-weighted
    acc_pos = Accumulator({"mid": L, "out": L}, d, doc_weighting="positions", dtype=DTYPE)
    acc_eq = Accumulator({"mid": L, "out": L}, d, doc_weighting="equal", dtype=DTYPE)
    for half, doc in enumerate((doc_short, doc_long)):
        s_lens_doc(spec, doc, acc_pos, half, skip_first=0, drop_last=True)
        s_lens_doc(spec, doc, acc_eq, half, skip_first=0, drop_last=True)

    assert torch.allclose(acc_pos.mean("out"), (4.0 * m_short + 8.0 * m_long) / 12.0, atol=1e-11)
    assert torch.allclose(acc_eq.mean("out"), 0.5 * (m_short + m_long), atol=1e-11)
    assert not torch.allclose(acc_pos.mean("out"), acc_eq.mean("out"))

    # T=5 with skip_first=0 and drop_last=False + inject_resid exact parity against autograd!
    inj = {
        (0, "attn"): torch.randn(1, 5, d, generator=_gen(33), dtype=DTYPE) * 0.2,
        (1, "mlp"): torch.randn(1, 5, d, generator=_gen(34), dtype=DTYPE) * 0.2,
    }
    s_ref, r_ref = _brute_force_s_r(spec, doc_short, skip_first=0, drop_last=False, rules="relp", inject_resid=inj)
    acc_s_inj = Accumulator({"mid": L, "out": L}, d, dtype=DTYPE)
    acc_r_inj = Accumulator({"out": L - 1, "mid": L, "in": L}, d, dtype=DTYPE)
    joint_doc(
        spec,
        doc_short,
        0,
        acc_r=acc_r_inj,
        acc_s=acc_s_inj,
        skip_first=0,
        drop_last=False,
        rules="relp",
        inject_resid=inj,
    )
    assert torch.allclose(acc_s_inj.mean("out"), s_ref["out"], atol=1e-10)
    assert torch.allclose(acc_r_inj.mean("mid"), r_ref["mid"], atol=1e-10)


def test_basis_vs_n_probes_and_fit_rs_lenses_end_to_end() -> None:
    spec = _make_stack("btga", seed=40)
    d = spec.d_model
    docs = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)

    # Full exact fit
    full = fit_rs_lenses(spec, docs, skip_first=0, drop_last=True, penultimate_r=False)
    assert not full.is_probed
    assert full.S_mid.shape == (2, d, d)
    assert full.R_out.shape == (2, d, d)
    # Non-BAR stores only layer 0 in R_in; layer l >= 1 resolves to R_out[l - 1].
    assert full.R_in is not None and full.R_in.shape == (1, d, d)
    assert torch.allclose(full._r_at("in", 1), full.R_out[0], atol=1e-12)
    # R_out[-1] is identity when penultimate_r=False
    assert torch.allclose(full.R_out[-1], torch.eye(d, dtype=DTYPE), atol=1e-12)

    # Exact rectangular subspace basis [k, d] -> S_mid == full.S_mid @ basis.T
    k = 3
    q_mat, _ = torch.linalg.qr(torch.randn(d, k, generator=_gen(41), dtype=DTYPE))
    basis = q_mat.T.contiguous()  # [k, d]
    sub = fit_rs_lenses(spec, docs, skip_first=0, drop_last=True, penultimate_r=False, basis=basis)
    assert not sub.is_probed
    assert sub.S_mid.shape == (2, d, k)
    assert torch.allclose(sub.S_mid, full.S_mid @ basis.T, atol=1e-10)
    assert torch.allclose(sub.S_out, full.S_out @ basis.T, atol=1e-10)

    # Approximate Hutchinson probing (n_probes < d): marks is_probed=True, warns on polar()
    probed = fit_rs_lenses(spec, docs, skip_first=0, drop_last=True, penultimate_r=False, n_probes=3, probe_seed=0)
    assert probed.is_probed is True
    assert probed.S_mid.shape == (2, d, d)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _ = probed.polar("mid", 0, torch.randn(16, d, dtype=DTYPE))
    assert any(issubclass(w.category, UserWarning) for w in rec)

    # Verify Hutchinson estimator is unbiased in expectation (averaging many independent seeds converges)
    avg_s = sum(
        fit_rs_lenses(spec, docs[:1], skip_first=0, drop_last=True, penultimate_r=False, n_probes=3, probe_seed=s).S_out
        for s in range(60)
    ) / 60.0
    full_single = fit_rs_lenses(spec, docs[:1], skip_first=0, drop_last=True, penultimate_r=False).S_out
    rel_err = float((avg_s - full_single).norm().item() / full_single.norm().item())
    assert rel_err < 0.25

    # Mutual exclusion of basis and n_probes
    with pytest.raises(ValueError, match="at most one"):
        fit_rs_lenses(spec, docs, skip_first=0, basis=basis, n_probes=3)


@pytest.mark.parametrize("use_bar", [False, True])
def test_sprout_btga_and_hybrid_integration(use_bar: bool) -> None:
    torch.manual_seed(55)
    V, T, d = 16, 6, 8
    ids = torch.randint(0, V, (2, T))

    cfg_btga = OrganismConfig(
        arch="btga",
        d_model=d,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
        vocab_size=V,
        output_size=V,
        seq_len=T,
        causal=True,
        use_bar=use_bar,
    )
    model_btga = BTGATransformer(cfg_btga).eval()
    lenses_btga = fit_rs_lenses(model_btga, ids, skip_first=0, drop_last=True, penultimate_r=False)
    assert lenses_btga.n_layers == 2
    assert lenses_btga.d_model == d
    assert lenses_btga.is_bar is use_bar
    assert torch.isfinite(lenses_btga.S_mid).all()
    assert torch.isfinite(lenses_btga.R_mid).all()
    assert torch.isfinite(lenses_btga.cov_in).all()

    assert model_btga.embed is not None
    W_E = model_btga.embed.weight.detach()
    W_U = model_btga.unembed.weight.detach()
    w = torch.randn(d)
    assert lenses_btga.s_read(0, "attn", w, W_E).shape == (V,)
    assert lenses_btga.s_write(0, "mlp", w, W_E).shape == (V,)
    assert lenses_btga.r_read(1, "attn", w, W_U).shape == (V,)
    assert lenses_btga.r_write(1, "mlp", w, W_U).shape == (V,)
    if use_bar:
        assert lenses_btga.R_attn is not None
        assert lenses_btga.r_read_router(None, "readout", w, W_U).shape == (V,)

    cfg_hyb = OrganismConfig(
        arch="hybrid",
        d_model=d,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
        vocab_size=V,
        output_size=V,
        seq_len=T,
        causal=True,
        pos_embed=False,
        use_bar=use_bar,
    )
    model_hyb = HybridTransformer(cfg_hyb).eval()
    lenses_hyb = fit_rs_lenses(model_hyb, ids, skip_first=0, drop_last=True, penultimate_r=True)
    assert lenses_hyb.n_layers == 2
    assert lenses_hyb.is_bar is use_bar
    assert torch.isfinite(lenses_hyb.S_out).all()
    assert torch.isfinite(lenses_hyb.R_out).all()
    assert lenses_hyb.r_read(0, "mlp", w, model_hyb.unembed.weight.detach()).shape == (V,)


@pytest.mark.parametrize("rules", ["relp", "standard"])
def test_bar_with_mlp_none_exact_fp64_parity_and_sprout(rules: Rules) -> None:
    g = _gen(88)
    d, T_max, V = 8, 16, 24
    emb = _randn((V, d), g, 0.5)
    blocks = (
        BlockSpec(
            layer_idx=0,
            mixer=_make_attn(d, 2, 2, 4, T_max, g, btga=True),
            mlp=None,
            n1=_make_norm(d, g),
            n2=None,
            attn_router=None,
            mlp_router=None,
            attn_gain=0.9,
            opens_cell=True,
            closes_cell=False,
        ),
        BlockSpec(
            layer_idx=1,
            mixer=_make_attn(d, 2, 2, 4, T_max, g, btga=True),
            mlp=None,
            n1=_make_norm(d, g),
            n2=None,
            attn_router=RouterSpec(query=_randn((d,), g, 0.3), bias=_randn((2,), g, 0.2)),
            mlp_router=None,
            attn_gain=0.85,
            opens_cell=False,
            closes_cell=True,
        ),
    )
    spec = StackSpec(
        blocks=blocks,
        d_model=d,
        embed_weight=emb,
        final_norm=_make_norm(d, g),
        readout_router=RouterSpec(query=_randn((d,), g, 0.3), bias=_randn((2,), g, 0.2)),
    )
    ids = torch.tensor([1, 4, 2, 7, 5, 3, 8], dtype=torch.long)
    s_ref, r_ref = _brute_force_s_r(spec, ids, skip_first=2, drop_last=True, rules=rules)

    lenses = fit_rs_lenses(spec, ids, first=2, drop_last=True, rules=rules, dim_batch=2)
    assert lenses.is_bar is True
    assert lenses.R_attn is not None
    assert lenses.R_in is not None
    assert float(lenses.R_attn.abs().max().item()) > 1e-3
    assert torch.allclose(lenses.S_mid, s_ref["mid"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(lenses.S_out, s_ref["out"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(lenses.R_attn, r_ref["attn"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(lenses.R_out, r_ref["out"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(lenses.R_in, r_ref["in"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(lenses.R_mid, torch.zeros_like(lenses.R_mid), atol=1e-12)
    assert lenses.mean_readout_rw is not None and lenses.mean_readout_rw.shape == (2,)
    assert len(lenses.mean_attn_rw) == 2 and lenses.mean_attn_rw[0] is None and lenses.mean_attn_rw[1] is not None

    # End-to-end Sprout BTGATransformer with mlp_dim=0, use_bar=True
    torch.manual_seed(89)
    cfg = OrganismConfig(
        arch="btga",
        d_model=d,
        n_layers=2,
        n_heads=2,
        mlp_dim=0,
        vocab_size=V,
        output_size=V,
        seq_len=6,
        causal=True,
        use_bar=True,
    )
    model = BTGATransformer(cfg).eval()
    lenses_m = fit_rs_lenses(model, torch.randint(0, V, (2, 6)), first=0, drop_last=True)
    assert lenses_m.is_bar is True
    assert lenses_m.R_attn is not None and float(lenses_m.R_attn.abs().max().item()) > 1e-4
    assert lenses_m.mean_readout_rw is not None


@pytest.mark.parametrize("arch_kind", ["dense", "parallel"])
def test_first_alias_input_reads_doc_and_cancel_check(arch_kind: str) -> None:
    spec = _make_stack(arch_kind, seed=61)
    d = spec.d_model
    ids = torch.tensor([2, 6, 1, 8, 3, 5, 9], dtype=torch.long)
    skip = 2

    # first alias matches skip_first across fit_rs_lenses, joint_doc, s_lens_doc, r_lens_doc
    l_skip = fit_rs_lenses(spec, ids, skip_first=skip, drop_last=True, penultimate_r=False)
    l_first = fit_rs_lenses(spec, ids, first=skip, drop_last=True, penultimate_r=False)
    assert torch.allclose(l_skip.S_mid, l_first.S_mid, atol=1e-12)
    assert torch.allclose(l_skip.R_mid, l_first.R_mid, atol=1e-12)

    acc_s = Accumulator({"mid": 2, "out": 2}, d, dtype=DTYPE)
    s_lens_doc(spec, ids, acc_s, 0, first=skip, drop_last=True)
    assert torch.allclose(acc_s.mean("mid"), l_skip.S_mid, atol=1e-12)

    # input_reads_doc exact FP64 parity against c_i @ S_mid[L_i]
    covs = _randn((4, d), _gen(62), 1.0)
    layer_idx = [0, 1, 0, 1]
    reads = input_reads_doc(spec, ids, covs, layer_idx, first=skip, drop_last=True)
    expected = torch.stack([covs[i] @ l_skip.S_mid[layer_idx[i]] for i in range(4)], dim=0)
    assert torch.allclose(reads, expected, atol=1e-10, rtol=1e-9)

    # Masked input_reads_doc matches masked s_lens_doc
    N = len(ids) - 1 - skip
    seed_rows = torch.tensor([True, False, True, True][:N], dtype=torch.bool)
    source_rows = torch.tensor([True, True, False, False][:N], dtype=torch.bool)
    reads_m = input_reads_doc(
        spec,
        ids,
        covs,
        layer_idx,
        seed_rows=seed_rows,
        source_rows=source_rows,
        first=skip,
        drop_last=True,
    )
    acc_sm = Accumulator({"mid": 2}, d, dtype=DTYPE)
    s_lens_doc(
        spec,
        ids,
        acc_sm,
        0,
        source_rows=source_rows,
        target_rows=seed_rows,
        first=skip,
        drop_last=True,
    )
    s_mid_m = acc_sm.mean("mid")
    expected_m = torch.stack([covs[i] @ s_mid_m[layer_idx[i]] for i in range(4)], dim=0)
    assert torch.allclose(reads_m, expected_m, atol=1e-10, rtol=1e-9)

    # BAR rejects input_reads_doc cleanly
    bar_spec = _make_stack("bar", seed=63)
    with pytest.raises(NotImplementedError):
        input_reads_doc(bar_spec, ids, covs, layer_idx, first=skip, drop_last=True)

    # cancel_check aborts cleanly
    class _Cancelled(RuntimeError):
        pass

    calls = 0

    def _cancel() -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise _Cancelled("stopped")

    with pytest.raises(_Cancelled):
        fit_rs_lenses(spec, ids, first=skip, dim_batch=2, cancel_check=_cancel)
    assert calls >= 2


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_genuine_zero_model_does_not_raise_async_zero_rows() -> None:
    dev = torch.device("mps")
    d, V = 8, 16
    cfg = OrganismConfig(
        arch="btga",
        d_model=d,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
        vocab_size=V,
        output_size=V,
        seq_len=6,
        causal=True,
        use_bar=True,
    )
    model = BTGATransformer(cfg).to(dev).eval()
    # Zero out every output projection so layer Jacobians are genuinely zero!
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    ids = torch.randint(0, V, (1, 6), device=dev)
    lenses = fit_rs_lenses(model, ids, first=0, drop_last=True, dim_batch=4, compile_steps=False)
    assert torch.isfinite(lenses.S_mid).all()
    assert torch.isfinite(lenses.R_out).all()


def test_transport_h2_m3_m4_l4_p1_p4_p11_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for H2 (_split_docs), M3 (input_reads_doc weighted source_rows), M4 (Accumulator.merge),
    L4 (transactional acc_cov), P1 (non-FP8 m_cache), P4 (input_reads_doc max_layer/dim_batch), and P11 (mlp/mix None)."""
    import rslens.transport as tr

    # H2: _split_docs mixed Tensor / Sequence inputs & embeds + length validation
    ids_2x4 = torch.arange(8).view(2, 4)
    emb0 = torch.randn(1, 4, 6)
    emb1 = torch.randn(1, 4, 6)
    docs_t_seq = tr._split_docs(ids_2x4, [emb0, emb1], None)
    assert len(docs_t_seq) == 2
    assert docs_t_seq[0][1] is emb0 and docs_t_seq[1][1] is emb1

    emb_3d = torch.randn(2, 4, 6)
    docs_seq_t = tr._split_docs([ids_2x4[0], ids_2x4[1]], emb_3d, None)
    assert len(docs_seq_t) == 2
    assert docs_seq_t[0][1] is not None and docs_seq_t[0][1].shape == (1, 4, 6)
    assert torch.equal(docs_seq_t[0][1], emb_3d[0:1])
    assert docs_seq_t[1][1] is not None and torch.equal(docs_seq_t[1][1], emb_3d[1:2])

    with pytest.raises(ValueError, match="embeds length"):
        tr._split_docs(ids_2x4, [emb0], None)
    with pytest.raises(ValueError, match="embeds batch size"):
        tr._split_docs([ids_2x4[0], ids_2x4[1]], torch.randn(3, 4, 6), None)

    # M4: Accumulator.merge validates target keys & shapes
    acc_a = Accumulator({"mid": 2, "out": 2}, 8)
    acc_sub = Accumulator({"mid": 2}, 8)
    acc_bad = Accumulator({"mid": 3, "out": 2}, 8)
    with pytest.raises(ValueError, match="different target keys"):
        acc_a.merge(acc_sub)
    with pytest.raises(ValueError, match="mismatched shape"):
        acc_a.merge(acc_bad)

    # M3 & P4: input_reads_doc preserves float source_rows weights, chunks by dim_batch, passes max_layer to linearize
    spec = _make_stack("dense", seed=77)
    d = spec.d_model
    ids = torch.tensor([1, 4, 2, 7, 5, 3, 8], dtype=torch.long)
    skip = 1
    N = len(ids) - 1 - skip
    src_w = torch.tensor([0.25, 0.5, 2.0, 0.0, 1.0][:N], dtype=DTYPE)
    covs = _randn((5, d), _gen(78), 1.0)
    layer_idx = [0, 1, 0, 1, 0]

    acc_sm = Accumulator({"mid": 2}, d, dtype=DTYPE)
    s_lens_doc(spec, ids, acc_sm, 0, source_rows=src_w, first=skip, drop_last=True, compile_steps=False)
    s_mid_w = acc_sm.mean("mid")
    expected_w = torch.stack([covs[i] @ s_mid_w[layer_idx[i]] for i in range(5)], dim=0)
    got_w = input_reads_doc(spec, ids, covs, layer_idx, dim_batch=2, source_rows=src_w, first=skip, drop_last=True, compile_steps=False)
    assert torch.allclose(got_w, expected_w, atol=1e-10, rtol=1e-9)

    # P4: Verify max_layer=0 is passed to linearize when all queries are at layer 0
    seen_max_layer: list[int | None] = []
    real_lin = tr.linearize

    def _spy_lin(*args: object, **kwargs: object) -> object:
        seen_max_layer.append(kwargs.get("max_layer"))  # type: ignore[arg-type]
        return real_lin(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(tr, "linearize", _spy_lin)
    got_l0 = input_reads_doc(spec, ids, covs[:2], [0, 0], first=skip, drop_last=True, compile_steps=False)
    assert seen_max_layer == [0]
    assert torch.allclose(got_l0, torch.stack([covs[i] @ fit_rs_lenses(spec, ids, first=skip, drop_last=True).S_mid[0] for i in range(2)]), atol=1e-10)
    monkeypatch.setattr(tr, "linearize", real_lin)

    # L4: joint_doc does not leave acc_cov mutated if linearize raises mid-document
    acc_cov = Sums(2, d, dtype=DTYPE)
    acc_r = Accumulator({"mid": 2, "out": 1}, d, dtype=DTYPE)

    def _fail_mid_linearize(*args: object, **kwargs: object) -> object:
        cb = kwargs.get("cov_callback")
        assert callable(cb)
        cb("in", 0, torch.randn(4, d, dtype=DTYPE), False)
        cb("mid", 0, torch.randn(4, d, dtype=DTYPE), False)
        raise RuntimeError("simulated layer-1 OOM inside linearize")

    monkeypatch.setattr(tr, "linearize", _fail_mid_linearize)
    with pytest.raises(RuntimeError, match="simulated layer-1 OOM"):
        joint_doc(spec, ids, 0, acc_r=acc_r, acc_cov=acc_cov, first=skip, drop_last=True)
    assert acc_cov.n_docs == [0, 0]
    assert float(acc_cov.sums["n"].sum().item()) == 0.0
    assert float(acc_cov.sums["in"].abs().max().item()) == 0.0
    assert float(acc_cov.sums["in_xx"].abs().max().item()) == 0.0
    monkeypatch.setattr(tr, "linearize", real_lin)

    # P11: Hybrid stack with mlp=None on layer 0 and mix=None on layer 1 uses contracted sweep and matches brute force
    g = _gen(79)
    for par in (False, True):
        blocks_hyb = (
            BlockSpec(
                layer_idx=0,
                mixer=_make_attn(d, 2, 2, 4, 16, g),
                mlp=None,
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
                parallel=par,
            ),
            BlockSpec(
                layer_idx=1,
                mixer=None,
                mlp=_make_dense_mlp(d, 10, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
                parallel=par,
            ),
        )
        spec_hyb = StackSpec(
            blocks=blocks_hyb,
            d_model=d,
            embed_weight=_randn((32, d), g, 0.5),
            final_norm=_make_norm(d, g),
        )
        s_ref, r_ref = _brute_force_s_r(spec_hyb, ids, skip_first=skip, drop_last=True, rules="relp")
        acc_sh = Accumulator({"mid": 2, "out": 2}, d, dtype=DTYPE)
        acc_rh = Accumulator({"out": 1, "mid": 2, "in": 2}, d, dtype=DTYPE)
        joint_doc(spec_hyb, ids, 0, acc_r=acc_rh, acc_s=acc_sh, first=skip, drop_last=True, compile_steps=False)
        assert torch.allclose(acc_sh.mean("mid"), s_ref["mid"], atol=1e-10, rtol=1e-9)
        assert torch.allclose(acc_sh.mean("out"), s_ref["out"], atol=1e-10, rtol=1e-9)
        assert torch.allclose(acc_rh.mean("mid"), r_ref["mid"], atol=1e-10, rtol=1e-9)
        assert torch.allclose(acc_rh.mean("in"), r_ref["in"], atol=1e-10, rtol=1e-9)
        assert torch.allclose(acc_rh.mean("out"), r_ref["out"], atol=1e-10, rtol=1e-9)


def test_transport_r2_inject_resid_seq_fp8_validation_compile_cache_and_input_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 M6 + L9 + Perf H1 + Perf M8 regressions."""
    import rslens.transport as tr

    # 1. M6: _split_docs and fit_rs_lenses slice batched 3D [B, T, d] inject_resid on Sequence[Tensor] inputs
    spec = _make_stack("dense", seed=91)
    d = spec.d_model
    g = _gen(92)
    ids_batch = torch.tensor([[1, 3, 5, 2, 7, 4, 6], [2, 6, 1, 4, 3, 7, 5]], dtype=torch.long)
    inj_3d = {(0, "attn"): _randn((2, 6, d), g, 0.2)}
    lenses_tensor = fit_rs_lenses(spec, ids_batch, inject_resid=inj_3d, first=1, drop_last=True, compile_steps=False)
    lenses_seq = fit_rs_lenses(
        spec, [ids_batch[0], ids_batch[1]], inject_resid=inj_3d, first=1, drop_last=True, compile_steps=False
    )
    assert torch.allclose(lenses_seq.S_mid, lenses_tensor.S_mid, atol=1e-11)
    assert torch.allclose(lenses_seq.R_mid, lenses_tensor.R_mid, atol=1e-11)

    # 2. L9: pre-built maps with mismatched fp8 flag raise ValueError in s_lens_doc and r_lens_doc
    maps_no_fp8 = tr.linearize(spec, ids_batch[0], skip_first=1, drop_last=True, fp8=False)
    acc_s = Accumulator({"mid": 2, "out": 2}, d, dtype=DTYPE)
    acc_r = Accumulator({"mid": 2, "out": 1}, d, dtype=DTYPE)
    with pytest.raises(ValueError, match="fp8"):
        s_lens_doc(spec, ids_batch[0], acc_s, 0, maps=maps_no_fp8, fp8=True, first=1)
    with pytest.raises(ValueError, match="fp8"):
        r_lens_doc(spec, ids_batch[0], acc_r, 0, maps=maps_no_fp8, fp8=True, first=1)

    # 3. Perf H1: _should_compile("auto", mps, d) is False; CUDA is True; compile failures cache persistently
    assert tr._should_compile("auto", torch.device("mps"), 1024) is False
    assert tr._should_compile("auto", torch.device("mps"), 64) is False
    assert tr._should_compile("auto", torch.device("cuda"), 64) is True
    assert tr._should_compile("auto", torch.device("cpu"), 1024) is False

    compile_calls = [0]

    def _dummy_step(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    def _failing_compiled(_fn: object) -> object:
        def _boom(*_args: object, **_kwargs: object) -> object:
            compile_calls[0] += 1
            raise RuntimeError("simulated Metal Dynamo failure")

        return _boom

    monkeypatch.setattr(tr, "_compiled", _failing_compiled)
    tr._compiled_with_fallback.cache_clear()
    tr._COMPILE_FAILED.discard((_dummy_step, "mps"))
    try:
        fn1 = tr._maybe_compile(_dummy_step, torch.device("mps"), True)
        assert torch.equal(fn1(torch.zeros(2)), torch.ones(2))
        assert compile_calls[0] == 1
        assert (_dummy_step, "mps") in tr._COMPILE_FAILED
        # Subsequent lookup returns raw eager function directly without calling compiled again
        fn2 = tr._maybe_compile(_dummy_step, torch.device("mps"), True)
        assert fn2 is _dummy_step
        assert torch.equal(fn2(torch.zeros(2)), torch.ones(2))
        assert compile_calls[0] == 1
    finally:
        tr._COMPILE_FAILED.discard((_dummy_step, "mps"))
        tr._compiled_with_fallback.cache_clear()

    # 4. Perf M8: input_reads_doc exact parity across sequential, parallel, DeltaNet, and btga + prefetch
    for kind in ("dense", "parallel", "deltanet", "btga"):
        sp = _make_stack(kind, seed=95)
        covs = _randn((6, sp.d_model), _gen(96), 1.0)
        l_idx = [1, 0, 1, 0, 1, 0]
        acc_ref = Accumulator({"mid": 2}, sp.d_model, dtype=DTYPE)
        s_lens_doc(sp, ids_batch[0], acc_ref, 0, first=1, drop_last=True, compile_steps=False)
        s_mid = acc_ref.mean("mid")
        expected = torch.stack([covs[i] @ s_mid[l_idx[i]] for i in range(6)], dim=0)
        got = input_reads_doc(sp, ids_batch[0], covs, l_idx, dim_batch=2, first=1, drop_last=True, compile_steps=False)
        assert torch.allclose(got, expected, atol=1e-10, rtol=1e-9), f"input_reads_doc mismatch on {kind}"

    prefetched: list[int] = []
    monkeypatch.setattr(tr, "_res_prefetch", lambda _t, layer: prefetched.append(layer))
    input_reads_doc(spec, ids_batch[0], _randn((2, d), _gen(97), 1.0), [1, 0], first=1, drop_last=True, compile_steps=False)
    assert prefetched == [0]
