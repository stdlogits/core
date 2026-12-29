"""Regression tests for full-code relp correctness & performance audit fixes."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from relp.adapters import embed, embed_norm
from relp.conservative import begin_trace, trace
from relp.kernels import mps as mps_kernels
from relp.layers import (
    delta_pattern,
    delta_pattern_prefix,
    delta_pattern_suffix_key,
    jvp,
    linearize,
    stack_jvp,
    stack_vjp,
    vjp,
)
from relp.layers.mlp import _combine
from relp.layers.norms import MoE
from relp.ops import _GroupedLinearWorkFn, relp_attention, relp_deltanet, relp_forward_spec, relp_moe
from relp.rules import relp_rules
from relp.spec import AttentionSpec, BlockSpec, DeltaNetSpec, DenseMLPSpec, MoESpec, NormSpec, StackSpec


def _make_scalar_gdn_spec(
    d: int = 16,
    hk: int = 2,
    hv: int = 4,
    dk: int = 4,
    dv: int = 4,
    dtype: torch.dtype = torch.float32,
    seed: int = 11,
) -> DeltaNetSpec:
    g = torch.Generator().manual_seed(seed)
    kd, vd = hk * dk, hv * dv
    return DeltaNetSpec(
        w_qkv=torch.randn(2 * kd + vd, d, generator=g, dtype=dtype) * 0.25,
        w_z=torch.randn(vd, d, generator=g, dtype=dtype) * 0.25,
        w_a=torch.randn(hv, d, generator=g, dtype=dtype) * 0.25,
        w_b=torch.randn(hv, d, generator=g, dtype=dtype) * 0.25,
        w_out=torch.randn(d, vd, generator=g, dtype=dtype) * 0.25,
        conv_w=torch.randn(2 * kd + vd, 3, generator=g, dtype=dtype) * 0.25,
        A_log=torch.randn(hv, generator=g, dtype=dtype) * 0.2,
        dt_bias=torch.randn(hv, generator=g, dtype=dtype) * 0.2,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=torch.ones(dv, dtype=dtype), eps=1e-6),
        eps=1e-6,
        gate_act="silu",
        vector_decay=False,
    )


def _make_gqa_chunked_attn_spec(
    d: int = 16,
    Hq: int = 4,
    Hk: int = 2,
    hd: int = 4,
    dtype: torch.dtype = torch.float64,
    seed: int = 23,
) -> tuple[AttentionSpec, AttentionSpec]:
    g = torch.Generator().manual_seed(seed)
    wq = torch.randn(Hq * hd, d, generator=g, dtype=dtype) * 0.2
    wk = torch.randn(Hk * hd, d, generator=g, dtype=dtype) * 0.2
    wv = torch.randn(Hk * hd, d, generator=g, dtype=dtype) * 0.2
    wo = torch.randn(d, Hq * hd, generator=g, dtype=dtype) * 0.2
    bq = torch.randn(Hq * hd, generator=g, dtype=dtype) * 0.05
    bk = torch.randn(Hk * hd, generator=g, dtype=dtype) * 0.05
    bv = torch.randn(Hk * hd, generator=g, dtype=dtype) * 0.05
    wqkv = torch.cat((wq, wk, wv), dim=0)
    bqkv = torch.cat((bq, bk, bv), dim=0)
    spec_chunked = AttentionSpec(
        wqkv=wqkv,
        bqkv=bqkv,
        wqkv_layout="chunked",
        wo=wo,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        causal=True,
    )
    spec_split = AttentionSpec(
        wq=wq,
        wk=wk,
        wv=wv,
        bq=bq,
        bk=bk,
        bv=bv,
        wo=wo,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        causal=True,
    )
    return spec_chunked, spec_split


def test_scalar_gdn_extreme_decay_no_nan_and_long_horizon_parity() -> None:
    """Scalar GDN chunk-local cumsum + FP32 -105 clamp stay finite under extreme -1e7 forget spikes."""
    d, hk, hv, dk, dv = 16, 2, 4, 4, 4
    base = _make_scalar_gdn_spec(d, hk, hv, dk, dv, dtype=torch.float32, seed=101)
    # Trigger extreme negative log-decay (~ -1e7) on token 5 via huge A_log & dt_bias
    extreme = replace(
        base,
        A_log=torch.full((hv,), 14.0, dtype=torch.float32),
        dt_bias=torch.full((hv,), 5.0, dtype=torch.float32),
    )
    g = torch.Generator().manual_seed(102)
    x = torch.randn(2, 72, d, generator=g, dtype=torch.float32, requires_grad=True)

    # 1. relp_deltanet (_ChunkedDeltaRuleFn forward + backward)
    y = relp_deltanet(x, extreme, rules="relp")
    assert torch.isfinite(y).all()
    (gx,) = torch.autograd.grad(y.sum(), x)
    assert torch.isfinite(gx).all()

    # 2. linearize + jvp + vjp + delta_pattern + prefix/suffix
    blk = BlockSpec(layer_idx=0, mixer=extreme, mlp=None, n1=NormSpec(weight=torch.ones(d)))
    spec = StackSpec(blocks=(blk,), d_model=d, embed_weight=torch.randn(16, d), unembed_weight=torch.randn(16, d))
    x_det = x.detach()
    maps = linearize(spec, x_det, skip_first=0, drop_last=False)
    dx = torch.randn(3, 2 * 72, d)
    dy, _ = jvp(maps[0], dx)
    dg, _, _ = vjp(maps[0], dx)
    assert torch.isfinite(dy).all() and torch.isfinite(dg).all()

    pat = delta_pattern(extreme, x_det[:1, :20])
    assert torch.isfinite(pat.A).all()
    pre = delta_pattern_prefix(extreme, x_det[:1, :10])
    suf = delta_pattern_suffix_key(extreme, pre, x_det[:1, 10:20])
    assert torch.isfinite(suf).all()

    # 3. conservative.trace (_ConservativeDeltaNetFn + short-T scalar branch)
    for T_c in (12, 72):
        for mode in ("freeze_routing", "slots"):
            res = trace(
                spec,
                x_det[:1, :T_c],
                target_vec=torch.randn(d),
                mode=mode,
                is_embeds=True,
                capture_internals=(T_c == 12),
            )
            assert torch.isfinite(res.emb_relevance).all()
            assert res.conservation_error < 1e-4


def test_scalar_gdn_bmm_jvp_vjp_exact_fp64_parity() -> None:
    """Rewritten 3D bmm scalar _delta_core_jvp/_delta_core_vjp match autograd Jacobian in FP64."""
    d, hk, hv, dk, dv = 12, 2, 4, 4, 4
    dn = _make_scalar_gdn_spec(d, hk, hv, dk, dv, dtype=torch.float64, seed=201)
    blk = BlockSpec(layer_idx=0, mixer=dn, mlp=None, n1=NormSpec(weight=torch.ones(d, dtype=torch.float64)))
    spec = StackSpec(blocks=(blk,), d_model=d)
    torch.manual_seed(202)
    B, T = 2, 70  # spans 3 chunks (C=32) + padding
    x = torch.randn(B, T, d, dtype=torch.float64)
    maps = linearize(spec, x, skip_first=2, drop_last=False, rules="relp")

    k_dir = 3
    N = T - 2
    U = torch.randn(k_dir, B * N, d, dtype=torch.float64)
    V = torch.randn(k_dir, B * N, d, dtype=torch.float64)

    y_jvp, _ = jvp(maps[0], U)
    y_vjp, _, _ = vjp(maps[0], V)
    # Adjoint identity <V, J U> == <J^T V, U>
    lhs = (V * y_jvp).sum(dim=(-2, -1))
    rhs = (y_vjp * U).sum(dim=(-2, -1))
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)

    # Exact parity against relp_forward_spec autograd VJP
    x_req = x.detach().clone().requires_grad_(True)
    y_ref = relp_forward_spec(spec, x_req, is_embeds=True, rules="relp")
    v_full = torch.zeros_like(y_ref)
    v_full[:, 2:, :] = V[0].view(B, N, d)
    (gx_ref,) = torch.autograd.grad(y_ref, x_req, v_full)
    assert torch.allclose(y_vjp[0], gx_ref[:, 2:, :].reshape(B * N, d), atol=1e-10, rtol=1e-10)


def test_conservative_works_under_inference_mode() -> None:
    """begin_trace, trace, backward, and backward_target succeed inside torch.inference_mode()."""
    torch.manual_seed(301)
    d, f, V, T = 16, 24, 32, 8
    attn = AttentionSpec(
        wo=torch.randn(d, d) * 0.2,
        wq=torch.randn(d, d) * 0.2,
        wk=torch.randn(8, d) * 0.2,
        wv=torch.randn(8, d) * 0.2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        scaling=0.5,
    )
    mlp = DenseMLPSpec(
        wg=torch.randn(f, d) * 0.2,
        wu=torch.randn(f, d) * 0.2,
        wd=torch.randn(d, f) * 0.2,
        act_name="silu",
    )
    blk = BlockSpec(layer_idx=0, mixer=attn, mlp=mlp, n1=NormSpec(weight=torch.ones(d)), n2=NormSpec(weight=torch.ones(d)))
    spec = StackSpec(
        blocks=(blk,),
        d_model=d,
        embed_weight=torch.randn(V, d) * 0.2,
        final_norm=NormSpec(weight=torch.ones(d)),
        unembed_weight=torch.randn(V, d) * 0.2,
    )
    with torch.inference_mode():
        ids = torch.randint(0, V, (2, T))
        emb = torch.randn(2, T, d)
        tvec = torch.randn(d)
        tpos = torch.tensor([T - 1, T - 2])

        res_ids = trace(spec, ids, target_tokens=(1, 2), mode="freeze_routing")
        assert res_ids.conservation_error < 1e-5

        sess = begin_trace(spec, emb, is_embeds=True, mode="slots")
        res_emb = sess.backward_target(target_vec=tvec, target_pos=tpos, retain_graph=False)
        assert res_emb.conservation_error < 1e-5
        assert 0 in res_emb.query_relevance and 0 in res_emb.key_relevance


def test_norm_patch_preserves_layernorm_bias_grad() -> None:
    """rules._norm_patch_with_primal must not drop LayerNorm.bias.grad."""
    torch.manual_seed(401)
    d = 12
    ln = nn.LayerNorm(d)
    x = torch.randn(2, 5, d, requires_grad=True)
    go = torch.randn(2, 5, d)

    class _Blk(nn.Module):
        def __init__(self, norm: nn.Module) -> None:
            super().__init__()
            self.input_layernorm = norm

    class _Wrap(nn.Module):
        def __init__(self, norm: nn.Module) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Blk(norm)])

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            ln0 = self.layers[0].input_layernorm
            assert isinstance(ln0, nn.Module)
            return ln0(inp)

    mod = _Wrap(ln)
    with relp_rules(mod):
        y = mod(x)
        y.backward(go)
    assert ln.bias.grad is not None
    assert torch.allclose(ln.bias.grad, go.sum(dim=(0, 1)), atol=1e-6)


def test_gated_attn_patch_config_sliding_window_and_c_proj() -> None:
    """rules._gated_attn_patch reads config.sliding_window and accepts c_proj as output projection."""
    torch.manual_seed(402)
    d, hd = 12, 4

    class _Cfg:
        sliding_window = 2
        use_sliding_window = True

    class _ToyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _Cfg()
            self.head_dim = hd
            self.scaling = hd**-0.5
            self.is_causal = True
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.c_proj = nn.Linear(d, d, bias=False)
            self.gate_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
            raise RuntimeError("should be patched")

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _ToyAttn()

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_ToyBlock()])

    m = _ToyModel()
    x = torch.randn(1, 6, d, requires_grad=True)
    attn0 = m.layers[0].self_attn
    assert isinstance(attn0, nn.Module)
    with relp_rules(m):
        out = attn0(x)
        y = out[0] if isinstance(out, tuple) else out
    # Perturbing token 0 must NOT affect token 5 when sliding_window=2 (5 - 0 = 5 >= 2)
    (gx,) = torch.autograd.grad(y[0, 5].sum(), x)
    assert float(gx[0, 0].abs().max().item()) == 0.0
    assert float(gx[0, 4].abs().max().item()) > 0.0


def test_gqa_wqkv_chunked_parity() -> None:
    """wqkv_layout='chunked' with GQA (Hq != Hk) matches split wq/wk/wv across ops, layers, and conservative."""
    d, Hq, Hk, hd = 16, 4, 2, 4
    spec_c, spec_s = _make_gqa_chunked_attn_spec(d, Hq, Hk, hd, dtype=torch.float64, seed=501)
    torch.manual_seed(502)
    x = torch.randn(2, 7, d, dtype=torch.float64)

    # 1. relp.ops.relp_attention
    yc = relp_attention(x, spec_c, rules="relp")
    ys = relp_attention(x, spec_s, rules="relp")
    assert torch.allclose(yc, ys, atol=1e-12, rtol=1e-12)

    # 2. relp.layers linearize + jvp + vjp
    n1 = NormSpec(weight=torch.ones(d, dtype=torch.float64))
    stack_c = StackSpec(blocks=(BlockSpec(layer_idx=0, mixer=spec_c, mlp=None, n1=n1),), d_model=d)
    stack_s = StackSpec(blocks=(BlockSpec(layer_idx=0, mixer=spec_s, mlp=None, n1=n1),), d_model=d)
    mc = linearize(stack_c, x, skip_first=0, drop_last=False)
    ms = linearize(stack_s, x, skip_first=0, drop_last=False)
    U = torch.randn(2, 14, d, dtype=torch.float64)
    assert torch.allclose(jvp(mc[0], U)[0], jvp(ms[0], U)[0], atol=1e-12, rtol=1e-12)
    assert torch.allclose(vjp(mc[0], U)[0], vjp(ms[0], U)[0], atol=1e-12, rtol=1e-12)

    # 3. relp.conservative.trace (both freeze_routing and slots)
    tvec = torch.randn(d, dtype=torch.float64)
    for mode in ("freeze_routing", "slots"):
        rc = trace(stack_c, x[:1], target_vec=tvec, is_embeds=True, mode=mode)
        rs = trace(stack_s, x[:1], target_vec=tvec, is_embeds=True, mode=mode)
        assert torch.allclose(rc.emb_relevance, rs.emb_relevance, atol=1e-10, rtol=1e-10)


def test_routerless_bar_slice_is_bar_consistency() -> None:
    """Routerless BAR slices (opens_cell/closes_cell or routing_block_size > 0) agree across stack_jvp/vjp/ops/trace."""
    torch.manual_seed(601)
    d = 12
    attn = AttentionSpec(
        wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wq=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wk=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wv=torch.randn(d, d, dtype=torch.float64) * 0.2,
        n_heads=3,
        n_kv_heads=3,
        head_dim=4,
        scaling=0.5,
    )
    blk = BlockSpec(
        layer_idx=0,
        mixer=attn,
        mlp=None,
        n1=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
        opens_cell=True,
        closes_cell=True,
    )
    spec = StackSpec(blocks=(blk,), d_model=d, routing_block_size=1)
    x = torch.randn(1, 5, d, dtype=torch.float64, requires_grad=True)
    y_ops = relp_forward_spec(spec, x, is_embeds=True, rules="relp")
    maps = linearize(spec, x.detach(), skip_first=0, drop_last=False, rules="relp")
    V = torch.randn(1, 5, d, dtype=torch.float64)
    (gx_ops,) = torch.autograd.grad(y_ops, x, V)
    gx_vjp = stack_vjp(maps, V)
    assert torch.allclose(gx_vjp, gx_ops, atol=1e-11, rtol=1e-11)
    U = torch.randn(2, 5, d, dtype=torch.float64)
    y_jvp = stack_jvp(maps, U)
    assert torch.allclose((V * y_jvp[:1]).sum(), (gx_vjp * U[:1]).sum(), atol=1e-11, rtol=1e-11)

    res = trace(spec, x.detach(), target_vec=torch.randn(d, dtype=torch.float64), is_embeds=True)
    assert res.conservation_error < 1e-11


def test_conservative_slots_hook_based_qh_kh_and_sdpa_parity() -> None:
    """slots mode uses hooks for qh/kh when capture_grads=False (bit-identical to capture_grads=True)."""
    torch.manual_seed(701)
    d, f, V, T = 16, 24, 32, 10
    attn = AttentionSpec(
        wo=torch.randn(d, d) * 0.2,
        wq=torch.randn(d, d) * 0.2,
        wk=torch.randn(8, d) * 0.2,
        wv=torch.randn(8, d) * 0.2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        scaling=0.5,
    )
    mlp = DenseMLPSpec(wg=torch.randn(f, d) * 0.2, wu=torch.randn(f, d) * 0.2, wd=torch.randn(d, f) * 0.2, act_name="silu")
    blk = BlockSpec(layer_idx=0, mixer=attn, mlp=mlp, n1=NormSpec(weight=torch.ones(d)), n2=NormSpec(weight=torch.ones(d)))
    spec = StackSpec(
        blocks=(blk,),
        d_model=d,
        embed_weight=torch.randn(V, d) * 0.2,
        unembed_weight=torch.randn(V, d) * 0.2,
    )
    ids = torch.randint(0, V, (2, T))
    sess_lean = begin_trace(spec, ids, mode="slots", capture_grads=False)
    assert len(sess_lean.qh_caps) == 0 and len(sess_lean.kh_caps) == 0
    r_lean = sess_lean.backward_target(target_tokens=(1, 2), retain_graph=False)
    r_full = trace(spec, ids, target_tokens=(1, 2), mode="slots", capture_grads=True)
    assert r_lean.conservation_error < 1e-5
    assert torch.allclose(r_lean.query_relevance[0], r_full.query_relevance[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(r_lean.key_relevance[0], r_full.key_relevance[0], atol=1e-6, rtol=1e-6)


def test_moe_combine_cpu_slot_loop_and_mps_metal_kernel() -> None:
    """_combine matches dense gather on CPU (slot loop) and MPS (Metal kernel) across dtypes."""
    torch.manual_seed(801)
    N, k, M, b, d = 19, 4, 76, 5, 32
    inv = torch.randperm(M)[: N * k].view(N, k)
    slot_w = torch.softmax(torch.randn(N, k), dim=-1)
    y = torch.randn(M, b, d)

    def _ref(y_t: torch.Tensor, inv_t: torch.Tensor, sw_t: torch.Tensor) -> torch.Tensor:
        return (y_t[inv_t].float() * sw_t.float()[..., None, None]).sum(dim=1).transpose(0, 1)

    dummy_moe = MoE(
        w_gu=torch.empty(0, dtype=y.dtype),
        w_dn=torch.empty(0, dtype=y.dtype),
        w_r=torch.empty(0, dtype=y.dtype),
        pos=torch.empty(0, dtype=torch.long),
        inv=inv,
        offs=torch.empty(0, dtype=torch.int32),
        slot_w=slot_w,
        idx=torch.empty(0, dtype=torch.long),
        cg=torch.empty(0),
        cu=torch.empty(0),
        eo=torch.empty(0),
        sh=None,
        ws=None,
        sg=None,
        dsg=None,
        so=None,
        p_all=None,
    )
    out_cpu = _combine(dummy_moe, y)
    assert torch.allclose(out_cpu, _ref(y, inv, slot_w), atol=1e-6, rtol=1e-6)

    if torch.backends.mps.is_available():
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            ym = y.to(device="mps", dtype=dt)
            invm = inv.to("mps")
            swm = slot_w.to("mps")
            out_mps = mps_kernels.moe_combine(invm, swm, ym)
            ref_mps = _ref(ym.cpu(), inv, slot_w)
            assert torch.allclose(out_mps.cpu(), ref_mps, atol=1e-5, rtol=1e-5)

        # Edge cases: N=0 and K=0
        z_n = mps_kernels.moe_combine(
            torch.empty(0, k, device="mps", dtype=torch.long),
            torch.empty(0, k, device="mps"),
            y.to("mps"),
        )
        assert z_n.shape == (b, 0, d)
        z_k = mps_kernels.moe_combine(
            torch.empty(N, 0, device="mps", dtype=torch.long),
            torch.empty(N, 0, device="mps"),
            y.to("mps"),
        )
        assert z_k.shape == (b, N, d) and float(z_k.abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_mps_custom_ops_torch_compile_zero_breaks() -> None:
    """All MPS Metal custom ops trace cleanly under torch._dynamo.explain with 0 graph breaks."""
    torch.manual_seed(901)
    dev = torch.device("mps")
    L = torch.eye(32, device=dev).unsqueeze(0).expand(4, 32, 32).clone()
    L.tril_(-1).mul_(0.05).add_(torch.eye(32, device=dev))
    exp = torch._dynamo.explain(mps_kernels.unit_tril_inv)(L)
    assert exp.graph_count == 1 and exp.graph_break_count == 0

    inv = torch.arange(16, device=dev).view(8, 2)
    sw = torch.full((8, 2), 0.5, device=dev)
    y = torch.randn(16, 3, 16, device=dev, dtype=torch.bfloat16)
    exp2 = torch._dynamo.explain(mps_kernels.moe_combine)(inv, sw, y)
    assert exp2.graph_count == 1 and exp2.graph_break_count == 0

    wg = torch.randn(16, 8, device=dev, dtype=torch.bfloat16)
    cg = torch.randn(4, 16, device=dev, dtype=torch.bfloat16)
    exp3 = torch._dynamo.explain(mps_kernels.build_rows)(wg, None, cg, None, None)
    assert exp3.graph_count == 1 and exp3.graph_break_count == 0

    # Non-aliasing custom op outputs when optional outputs are disabled (default args!)
    k = torch.randn(1, 8, 2, 16, device=dev)
    q = torch.randn(1, 8, 2, 16, device=dev)
    v = torch.randn(1, 8, 2, 16, device=dev)
    beta = torch.full((1, 8, 2), 0.5, device=dev)
    decay = torch.full((1, 8, 2), 0.9, device=dev)
    gate = torch.ones(1, 8, 2, 16, device=dev)
    o, rsq, u_opt, gr, sT_opt = mps_kernels.delta_sides(k, q, v, beta, decay, gate, 1e-6, keep=False, final=False)
    assert o.shape == (1, 8, 2, 16) and rsq.shape == (1, 8, 32) and gr.shape == (1, 8, 2, 16)
    assert u_opt is None and sT_opt is None

    sr0 = torch.randn(1, 1, 2, 8, 8, device=dev)
    nodes = torch.tensor([0.5], device=dev)
    weights = torch.tensor([1.0], device=dev)
    ab_opt, gs_opt = mps_kernels.looks_softmax_quad(sr0, None, None, None, nodes, weights, need_v=False, need_qk=False)
    assert ab_opt is None and gs_opt is None


def test_rope_tables_3d_not_misclassified_as_batch() -> None:
    """3D [T_max, H|1, rd] rope_tables are never confused with [B, T, rd] when T_max == B."""
    torch.manual_seed(910)
    d, Hq, Hk, hd = 8, 2, 2, 4
    angles = torch.randn(4, 4) * 0.5
    c2, s2 = angles.cos(), angles.sin()
    wq, wk, wv, wo = (torch.randn(d, d) * 0.2 for _ in range(4))

    sp_2d = AttentionSpec(wo=wo, wq=wq, wk=wk, wv=wv, n_heads=Hq, n_kv_heads=Hk, head_dim=hd, scaling=0.5, rope_tables=(c2, s2))
    sp_3d_1 = AttentionSpec(
        wo=wo, wq=wq, wk=wk, wv=wv, n_heads=Hq, n_kv_heads=Hk, head_dim=hd, scaling=0.5, rope_tables=(c2[:, None, :], s2[:, None, :])
    )
    sp_3d_h = AttentionSpec(
        wo=wo,
        wq=wq,
        wk=wk,
        wv=wv,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=0.5,
        rope_tables=(c2[:, None, :].expand(4, Hq, 4).contiguous(), s2[:, None, :].expand(4, Hq, 4).contiguous()),
    )
    x1 = torch.randn(4, 1, d)
    assert torch.allclose(relp_attention(x1, sp_3d_1), relp_attention(x1, sp_2d), atol=1e-6)
    x2 = torch.randn(4, 2, d)
    assert torch.allclose(relp_attention(x2, sp_3d_h), relp_attention(x2, sp_2d), atol=1e-6)


def test_adapters_embed_unwraps_for_causal_lm() -> None:
    """adapters.embed and embed_norm unwrap top-level ForCausalLM via decoder_stack."""
    torch.manual_seed(911)
    V, T, d = 16, 6, 8

    class _Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(V, d)
            self.wpe = nn.Embedding(T, d)
            self.embed_norm = nn.LayerNorm(d)
            self.h = nn.ModuleList([nn.Identity()])

    class _Outer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = _Inner()

        def get_input_embeddings(self) -> nn.Module:
            return self.transformer.wte

    m = _Outer()
    ids = torch.arange(T)
    assert embed_norm(m) is m.transformer.embed_norm
    assert torch.allclose(embed(m, ids), embed(m.transformer, ids))


def test_relp_moe_empty_requires_grad_and_grouped_linear_create_graph_guard() -> None:
    """relp_moe preserves requires_grad at BT=0 and _GroupedLinearWorkFn guards create_graph=True."""
    torch.manual_seed(912)
    E, d, I = 4, 16, 16
    moe = MoESpec(
        router_w=torch.randn(E, d) * 0.2,
        gate_up_proj=torch.randn(E, 2 * I, d) * 0.2,
        down_proj=torch.randn(E, d, I) * 0.2,
        act_name="silu",
        top_k=2,
        norm_topk_prob=True,
    )
    x0 = torch.empty(1, 0, d, requires_grad=True)
    y0 = relp_moe(x0, moe)
    assert y0.shape == (1, 0, d) and y0.requires_grad

    x = torch.randn(6, d, requires_grad=True)
    w = torch.randn(E, d, d) * 0.2
    offs = torch.tensor([1, 3, 4, 6], dtype=torch.int32)
    y = _GroupedLinearWorkFn.apply(x, w, offs, torch.float32)
    assert isinstance(y, torch.Tensor)
    with pytest.raises(RuntimeError, match="higher-order differentiation|create_graph"):
        torch.autograd.grad(y.sum(), x, create_graph=True)


def test_scalar_gdn_primal_chunk_local_long_horizon_accuracy() -> None:
    """Scalar _delta_primal avoids global FP32 cumsum drift on long strong-decay prefixes."""
    d, hk, hv, dk, dv = 8, 2, 2, 4, 4
    base = _make_scalar_gdn_spec(d, hk, hv, dk, dv, dtype=torch.float32, seed=913)
    # Construct input so first 1000 tokens have large negative g and last 48 have mild g
    spec_f32 = replace(base, A_log=torch.zeros(hv), dt_bias=torch.zeros(hv))
    spec_f64 = replace(
        spec_f32,
        w_qkv=spec_f32.w_qkv.double(),
        w_z=spec_f32.w_z.double(),
        w_a=spec_f32.w_a.double(),
        w_b=spec_f32.w_b.double(),
        w_out=spec_f32.w_out.double(),
        conv_w=spec_f32.conv_w.double(),
        A_log=spec_f32.A_log.double(),
        dt_bias=spec_f32.dt_bias.double(),
        out_norm=NormSpec(weight=torch.ones(dv, dtype=torch.float64), eps=1e-6),
    )
    torch.manual_seed(914)
    T = 1056
    x = torch.randn(1, T, d)
    # Drive w_a @ x strongly positive on prefix tokens -> g ~= -100 via -softplus(100)
    wa_dir = spec_f32.w_a[0] / spec_f32.w_a[0].norm().clamp_min(1e-6)
    x[:, :1000] = x[:, :1000] + 400.0 * wa_dir
    from relp.layers.deltanet import _delta_primal

    y32, _ = _delta_primal(spec_f32, x, 0, exact=False)
    y64, _ = _delta_primal(spec_f64, x.double(), 0, exact=False)
    assert float((y32[:, 1000:] - y64[:, 1000:].float()).abs().max().item()) < 5e-4


def test_relp_moe_bf16_saves_native_weights_and_matches_fp32() -> None:
    """relp_moe passes native BF16 weights to _GroupedLinearWorkFn without pinning FP32 copies."""
    torch.manual_seed(915)
    E, d, I = 4, 32, 32
    moe_f32 = MoESpec(
        router_w=torch.randn(E, d) * 0.2,
        gate_up_proj=torch.randn(E, 2 * I, d) * 0.2,
        down_proj=torch.randn(E, d, I) * 0.2,
        act_name="silu",
        top_k=2,
        norm_topk_prob=True,
    )
    moe_bf16 = MoESpec(
        router_w=moe_f32.router_w.bfloat16(),
        gate_up_proj=moe_f32.gate_up_proj.bfloat16(),
        down_proj=moe_f32.down_proj.bfloat16(),
        act_name="silu",
        top_k=2,
        norm_topk_prob=True,
    )
    x_f32 = torch.randn(1, 8, d, requires_grad=True)
    x_bf16 = x_f32.detach().bfloat16().requires_grad_(True)
    y_bf16 = relp_moe(x_bf16, moe_bf16)

    # Walk autograd graph and verify _GroupedLinearWorkFnBackward saves BF16 weights (not upcast FP32).
    seen: set[int] = set()
    stack = [y_bf16.grad_fn]
    gmm_nodes = []
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        if type(fn).__name__ == "_GroupedLinearWorkFnBackward":
            gmm_nodes.append(fn)
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                stack.append(nxt)
    assert len(gmm_nodes) == 2
    for node in gmm_nodes:
        saved_w = node.saved_tensors[0]  # type: ignore[attr-defined]
        assert saved_w.dtype == torch.bfloat16

    y_ref = relp_moe(x_f32, replace(moe_f32, router_w=moe_bf16.router_w.float(), gate_up_proj=moe_bf16.gate_up_proj.float(), down_proj=moe_bf16.down_proj.float()))
    assert torch.allclose(y_bf16.float(), y_ref, atol=2e-2, rtol=2e-2)
    g_bf16 = torch.autograd.grad(y_bf16.float().sum(), x_bf16)[0].float()
    g_ref = torch.autograd.grad(y_ref.sum(), x_f32)[0]
    assert torch.allclose(g_bf16, g_ref, atol=2e-2, rtol=2e-2)


def test_cpu_bf16_contracted_mlp_jvp_vjp_parity() -> None:
    """CPU BF16 _contract_rows / mlp_bmm_* / mlp_chunk_* promote cleanly and match FP32."""
    from relp.layers.mlp import _contract_rows, _dense_primal, mlp_bmm_jvp, mlp_bmm_vjp, mlp_chunk_jvp, mlp_chunk_vjp
    from relp.layers.norms import MLPChunk

    torch.manual_seed(916)
    d, f, T, k = 32, 64, 8, 4
    wg = torch.randn(f, d) * 0.2
    wu = torch.randn(f, d) * 0.2
    wd = torch.randn(d, f) * 0.2
    spec_bf16 = DenseMLPSpec(wg=wg.bfloat16(), wu=wu.bfloat16(), wd=wd.bfloat16(), act_name="silu")
    x = torch.randn(1, T, d)
    _, m32 = _dense_primal(
        DenseMLPSpec(wg=wg.bfloat16().float(), wu=wu.bfloat16().float(), wd=wd.bfloat16().float(), act_name="silu"),
        x,
        0,
        exact=True,
    )
    _, m16 = _dense_primal(spec_bf16, x.bfloat16(), 0, exact=True)
    c32 = MLPChunk(m32, None, None, None, False)
    c16 = MLPChunk(m16, None, None, None, False)

    M32 = _contract_rows(m32)
    M16 = _contract_rows(m16)
    assert M16.dtype == torch.bfloat16
    assert torch.allclose(M16.float(), M32, atol=2e-2, rtol=2e-2)

    X = torch.randn(k, T, d)
    G = torch.randn(k, T, d)
    assert torch.allclose(mlp_bmm_jvp(c16, M16, X), mlp_bmm_jvp(c32, M32, X), atol=3e-2, rtol=3e-2)
    assert torch.allclose(mlp_bmm_vjp(c16, M16, G), mlp_bmm_vjp(c32, M32, G), atol=3e-2, rtol=3e-2)
    assert torch.allclose(mlp_chunk_jvp(c16, X), mlp_chunk_jvp(c32, X), atol=3e-2, rtol=3e-2)
    assert torch.allclose(mlp_chunk_vjp(c16, G), mlp_chunk_vjp(c32, G), atol=3e-2, rtol=3e-2)


def test_adapters_embed_and_residual_input_wrapper_without_getter() -> None:
    """embed() and residual_input() unwrap via decoder_stack() even without get_input_embeddings()."""
    from relp.adapters import embed, residual_input

    V, T, d = 16, 4, 8

    class _Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(V, d)
            self.layers = nn.ModuleList([nn.Identity()])

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Inner()

    w = _Wrapper()
    ids = torch.arange(T)
    assert residual_input(w) is w.model.embed_tokens
    assert torch.allclose(embed(w, ids), w.model.embed_tokens(ids))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_mps_bf16_signed_stats_and_hist_skips_nan_and_negative_bins() -> None:
    """MPS signed BF16 stats_and_hist excludes NaN from counts and guards negative LUT entries."""
    from relp.kernels import mps as mps_kernels

    if not mps_kernels.available():
        pytest.skip("MPS Metal kernels unavailable")
    P, N, nb = 10, 17, 16
    x = torch.randn(P, N, device="mps", dtype=torch.bfloat16)
    x[3, 5] = float("nan")
    bins = torch.zeros(65536, device="mps", dtype=torch.int32)
    # Place negative sentinel on NaN bit pattern to ensure no OOB write occurs
    nan_bits = int(torch.tensor(float("nan"), dtype=torch.bfloat16).view(torch.uint16).item())
    bins[nan_bits] = -1
    edges = torch.zeros(nb - 1, device="mps", dtype=torch.float32)
    sum_out = torch.zeros(N, device="mps", dtype=torch.float32)
    sumsq = torch.zeros(N, device="mps", dtype=torch.float32)
    cnt_out = torch.zeros(2, nb, N, device="mps", dtype=torch.int32)
    mps_kernels.stats_and_hist(x, bins, edges, sum_out, sumsq, cnt_out)
    totals = cnt_out.sum(dim=(0, 1)).cpu()
    assert int(totals[5].item()) == P - 1
    assert all(int(totals[j].item()) == P for j in range(N) if j != 5)


def test_cuda_moe_cfg_respects_gpu_smem_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """_moe_cfg stays within shared-memory limits for BF16/FP32 across 4090, A100, and H100."""
    from types import SimpleNamespace

    from relp.kernels import cuda as cuda_kernels

    for max_smem in (101376, 166912, 232448):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev, m=max_smem: SimpleNamespace(shared_memory_per_block_optin=m, shared_memory_per_block=49152),
        )
        for is_jvp in (True, False):
            for elem_bytes in (2, 4):
                BM, BN, BK, _nw, ns = cuda_kernels._moe_cfg(is_jvp, 1024, 512, elem_bytes, torch.device("cuda", 0))
                w_tiles = 2 if is_jvp else 1
                est = (BM * BK + w_tiles * BK * BN) * elem_bytes * ns
                assert est <= max_smem - 8192



