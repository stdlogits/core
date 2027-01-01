"""Regression, parity, and kernel tests for Round 2 correctness & performance fixes."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from relp.conservative import (
    _ConservativeDeltaNetFn,
    _LinearLiveSliceWorkFn,
    _conservative_deltanet,
    _gauss_legendre_01,
    begin_trace,
    trace,
)
from relp.kernels import cuda as cuda_kernels
from relp.kernels import mps as mps_kernels
from relp.layers import linearize, moe_jvp_layer, moe_vjp_layer, stack_jvp, stack_vjp
from relp.layers.attention import _attention_primal, _attn_jvp, _attn_vjp
from relp.layers.deltanet import _conv_eager, delta_pattern_prefix
from relp.layers.mlp import _contract_rows, _gmm
from relp.layers.norms import DenseMLP
from relp.ops import (
    _ChunkedDeltaRuleFn,
    _grouped_mm_compatible,
    relp_act,
    relp_attention,
    relp_forward_spec,
    relp_half,
    relp_moe,
    relp_swiglu,
)
from relp.rules import relp_rules
from relp.spec import AttentionSpec, BlockSpec, DeltaNetSpec, DenseMLPSpec, MoESpec, NormSpec, StackSpec


def _rng(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _r(shape: tuple[int, ...], g: torch.Generator, scale: float = 0.2, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=dtype) * scale


def _walk_nodes(root: torch.Tensor) -> list[str]:
    seen: set[int] = set()
    names: list[str] = []
    stack = [root.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        names.append(type(fn).__name__)
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                stack.append(nxt)
    return names


# ------------------------------------------------------------------ Correctness H1: conservative no_tf32()

def test_h1_conservative_begin_trace_and_backward_enter_no_tf32() -> None:
    """begin_trace and TraceSession.backward run under no_tf32() ('highest') and restore caller precision."""
    g = _rng(101)
    d, H, hd, V, T = 16, 4, 4, 24, 6
    at = AttentionSpec(
        wo=_r((d, d), g, dtype=torch.float32),
        wq=_r((d, d), g, dtype=torch.float32),
        wk=_r((d, d), g, dtype=torch.float32),
        wv=_r((d, d), g, dtype=torch.float32),
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None, n1=NormSpec(weight=torch.ones(d))),),
        d_model=d,
        embed_weight=_r((V, d), g, dtype=torch.float32),
        unembed_weight=_r((V, d), g, dtype=torch.float32),
    )
    seen_fwd: list[str] = []
    seen_bwd: list[str] = []
    orig_linear = F.linear

    def _spy_linear(*args: object, **kwargs: object) -> torch.Tensor:
        seen_fwd.append(torch.get_float32_matmul_precision())
        return orig_linear(*args, **kwargs)  # type: ignore[arg-type]

    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with patch("torch.nn.functional.linear", side_effect=_spy_linear):
            sess = begin_trace(spec, torch.arange(T), mode="freeze_routing")
        assert torch.get_float32_matmul_precision() == "high"
        assert seen_fwd and all(p == "highest" for p in seen_fwd)

        sess.emb.register_hook(lambda _grad: seen_bwd.append(torch.get_float32_matmul_precision()) or None)
        res = sess.backward_target(target_tokens=(1, 2), retain_graph=False)
        assert torch.get_float32_matmul_precision() == "high"
        assert seen_bwd == ["highest"]
        assert res.conservation_error < 1e-5
    finally:
        torch.set_float32_matmul_precision(prev)


# ------------------------------------------------------------------ Correctness H2: bidirectional block mask on global layers

@pytest.mark.parametrize("sliding_window", [None, 4])
def test_h2_block_mask_applied_on_global_and_sliding_layers(sliding_window: int | None) -> None:
    """Bidirectional block overlay applies on global (sliding_window=None) AND sliding layers in ops & linearize."""
    g = _rng(202)
    B, T, d, Hq, Hk, hd = 2, 8, 16, 4, 2, 4
    at = AttentionSpec(
        wo=_r((d, d), g),
        wq=_r((d, d), g),
        wk=_r((Hk * hd, d), g),
        wv=_r((Hk * hd, d), g),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        causal=True,
        sliding_window=sliding_window,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None, n1=NormSpec(weight=_r((d,), g, 0.3) + 1.0)),),
        d_model=d,
    )
    x = _r((B, T, d), g, 0.5).requires_grad_(True)
    blk = torch.tensor(
        [
            [False, False, True, True, True, True, False, False],
            [False, False, False, True, True, True, True, False],
        ],
        dtype=torch.bool,
    )

    y_blk = relp_forward_spec(spec, x, rules="relp", is_embeds=True, block=blk)
    y_noblk = relp_forward_spec(spec, x, rules="relp", is_embeds=True, block=None)
    assert float((y_blk - y_noblk).abs().max().item()) > 1e-3, "block mask was ignored!"

    # Verify exact match against manual OR(causal, both) [& sliding_window] mask
    t_idx = torch.arange(T)[:, None]
    s_idx = torch.arange(T)[None, :]
    vis = (s_idx <= t_idx)[None, None] | (blk[:, None, :, None] & blk[:, None, None, :])
    if sliding_window is not None:
        vis = vis & (s_idx > t_idx - sliding_window)
    x1 = spec.blocks[0].n1
    assert x1 is not None
    from relp.ops import relp_norm

    xn = relp_norm(x, x1, rules="relp")
    s_xn = relp_norm(x, x1, rules="standard")
    y_ref = x + relp_attention(xn, at, scores_x=s_xn, mask=vis, rules="relp")
    assert torch.allclose(y_blk, y_ref, atol=1e-12, rtol=1e-12)

    # Verify linearize + stack_vjp/jvp match relp_forward_spec with block on global & sliding layers
    S = 2
    maps = linearize(spec, x.detach(), block=blk, skip_first=S, drop_last=False, rules="relp")
    G = _r((2, B * (T - S), d), g, 0.5)
    X_dir = _r((2, B * (T - S), d), g, 0.5)
    vjp_got = stack_vjp(maps, G)
    jvp_got = stack_jvp(maps, X_dir)
    assert torch.allclose((G * jvp_got).sum(dim=(-2, -1)), (vjp_got * X_dir).sum(dim=(-2, -1)), atol=1e-11, rtol=1e-11)
    for k_i in range(2):
        gf = torch.zeros_like(y_blk)
        gf[:, S:] = G[k_i].view(B, T - S, d)
        (gx,) = torch.autograd.grad(y_blk, x, gf, retain_graph=True)
        assert torch.allclose(vjp_got[k_i], gx[:, S:].reshape(-1, d), atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ Correctness H3: bidirectional + skip_first > 0 guard

def test_h3_bidirectional_linearize_rejects_nonzero_skip_first() -> None:
    """linearize raises ValueError if any attention layer has causal=False and skip_first/first > 0."""
    g = _rng(303)
    B, T, d, H, hd = 2, 6, 16, 4, 4

    def _bidir_block(idx: int) -> BlockSpec:
        at = AttentionSpec(
            wo=_r((d, d), g),
            wq=_r((d, d), g),
            wk=_r((d, d), g),
            wv=_r((d, d), g),
            n_heads=H,
            n_kv_heads=H,
            head_dim=hd,
            scaling=hd**-0.5,
            causal=False,
        )
        return BlockSpec(layer_idx=idx, mixer=at, mlp=None, n1=NormSpec(weight=_r((d,), g, 0.2) + 1.0))

    spec = StackSpec(blocks=(_bidir_block(0), _bidir_block(1)), d_model=d)
    x = _r((B, T, d), g, 0.5).requires_grad_(True)

    with pytest.raises(ValueError, match="causal=False"):
        linearize(spec, x.detach(), skip_first=2, drop_last=False)

    # skip_first=0 succeeds and matches ops.relp_forward_spec exactly across 2 bidirectional layers
    maps = linearize(spec, x.detach(), skip_first=0, drop_last=False, rules="relp")
    y = relp_forward_spec(spec, x, rules="relp", is_embeds=True)
    G = _r((1, B * T, d), g, 0.5)
    (gx,) = torch.autograd.grad(y, x, G[0].view(B, T, d))
    assert torch.allclose(stack_vjp(maps, G)[0], gx.reshape(B * T, d), atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ Correctness M4: _gmm alignment & SM guards

@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_m4_gmm_unaligned_shapes_fallback_cleanly(dt: torch.dtype) -> None:
    """_gmm falls back to per-expert loop when d or I is not 16-byte aligned (no RuntimeError)."""
    torch.manual_seed(404)
    d, I, E, k, T = 12, 10, 4, 2, 6  # 10*4=40 % 16 != 0, 12*2=24 % 16 != 0
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        x = torch.randn(8, d, device=dev, dtype=dt)
        w = torch.randn(E, 2 * I, d, device=dev, dtype=dt) * 0.2
        offs = torch.tensor([2, 2, 5, 8], device=dev, dtype=torch.int32)
        got = _gmm(x, w, offs)
        ref = torch.cat([F.linear(x[0:2], w[0]), F.linear(x[2:5], w[2]), F.linear(x[5:8], w[3])], dim=0)
        assert torch.allclose(got.float(), ref.float(), atol=1e-5 if dt == torch.float32 else 2e-2)

        # End-to-end linearize + JVP/VJP with unaligned MoE
        moe = MoESpec(
            router_w=torch.randn(E, d, device=dev, dtype=dt) * 0.2,
            top_k=k,
            norm_topk_prob=True,
            gate_up_proj=torch.randn(E, 2 * I, d, device=dev, dtype=dt) * 0.2,
            down_proj=torch.randn(E, d, I, device=dev, dtype=dt) * 0.2,
        )
        spec = StackSpec(blocks=(BlockSpec(layer_idx=0, mixer=None, mlp=moe),), d_model=d)
        inp = torch.randn(1, T, d, device=dev, dtype=dt) * 0.3
        maps = linearize(spec, inp, skip_first=0, drop_last=False)
        X = torch.randn(2, T, d, device=dev, dtype=torch.float32) * 0.2
        G = torch.randn(2, T, d, device=dev, dtype=torch.float32) * 0.2
        jvp_o = stack_jvp(maps, X)
        vjp_o = stack_vjp(maps, G)
        tol = 1e-4 if dt == torch.float32 else 5e-2
        assert torch.allclose((G * jvp_o).sum(dim=(-2, -1)), (vjp_o * X).sum(dim=(-2, -1)), atol=tol, rtol=tol)


# ------------------------------------------------------------------ Correctness M6 & L7–L9

def test_m6_l7_l8_l9_empty_guards_softcap_zero_and_cuda_static_checks() -> None:
    """M6 empty _conv_eager/cuda guards, L7 _delta_patch T==0, L8 softcap=0.0->None, L9 HAS_U guard."""
    # M6: _conv_eager empty sequence on CPU (and MPS if available)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        wc = torch.randn(16, 4, device=dev)
        out0 = _conv_eager(torch.empty(2, 0, 16, device=dev), wc)
        assert out0.shape == (2, 0, 16)
        outb0 = _conv_eager(torch.empty(0, 5, 16, device=dev), wc)
        assert outb0.shape == (0, 5, 16)
        if dev == "mps":
            dspec = DeltaNetSpec(
                w_qkv=torch.randn(48, 16, device=dev) * 0.2,
                w_z=torch.randn(16, 16, device=dev) * 0.2,
                w_a=torch.randn(4, 16, device=dev) * 0.2,
                w_b=torch.randn(4, 16, device=dev) * 0.2,
                w_out=torch.randn(16, 16, device=dev) * 0.2,
                conv_w=torch.randn(48, 4, device=dev) * 0.2,
                A_log=torch.zeros(4, device=dev),
                dt_bias=torch.zeros(4, device=dev),
                num_k_heads=4,
                num_v_heads=4,
                head_k_dim=4,
                head_v_dim=4,
            )
            pre = delta_pattern_prefix(dspec, torch.empty(2, 0, 16, device=dev))
            assert pre["K_pre_M"].shape == (2, 4, 4, 0)

    # L7: _delta_patch with T == 0
    class _MiniDelta(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_k_heads = 2
            self.num_v_heads = 2
            self.head_k_dim = 4
            self.head_v_dim = 4
            self.in_proj_qkv = nn.Linear(8, 24, bias=False)
            self.in_proj_z = nn.Linear(8, 8, bias=False)
            self.in_proj_b = nn.Linear(8, 2, bias=False)
            self.in_proj_a = nn.Linear(8, 2, bias=False)
            self.out_proj = nn.Linear(8, 8, bias=False)
            self.conv1d = nn.Conv1d(24, 24, kernel_size=4, groups=24, bias=False)
            self.A_log = nn.Parameter(torch.zeros(2))
            self.dt_bias = nn.Parameter(torch.zeros(2))
            self.norm = nn.RMSNorm(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _DeltaBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(8)
            self.linear_attn = _MiniDelta()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.linear_attn(self.input_layernorm(x))

    class _DeltaModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DeltaBlock()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layers[0](x)

    dm = _DeltaModel()
    with relp_rules(dm, rules="relp"):
        y0 = dm(torch.empty(2, 0, 8))
        assert y0.shape == (2, 0, 8)

    # L8: _gated_attn_patch with attn_logit_softcapping == 0.0 (and L3 single q_proj call when q_norm is None)
    q_calls = 0

    class _CountingLinear(nn.Linear):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            nonlocal q_calls
            q_calls += 1
            return super().forward(input)

    class _MiniGatedAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 4
            self.scaling = 0.5
            self.is_causal = True
            self.attn_logit_softcapping = 0.0
            self.q_proj = _CountingLinear(8, 16, bias=False)  # gate_in_q
            self.k_proj = nn.Linear(8, 8, bias=False)
            self.v_proj = nn.Linear(8, 8, bias=False)
            self.o_proj = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return x, None

    class _AttnBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(8)
            self.self_attn = _MiniGatedAttn()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.self_attn(self.input_layernorm(x))
            o = out[0] if isinstance(out, tuple) else out
            return x + o

    class _AttnModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_AttnBlock()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layers[0](x)

    am = _AttnModel()
    x_a = torch.randn(1, 5, 8)
    with relp_rules(am, rules="relp"):
        ya = am(x_a)
    assert torch.isfinite(ya).all()
    assert q_calls == 1, f"Expected 1 q_proj call when q_norm is None, got {q_calls}"

    # Static checks on CUDA kernels: M6, L9, Perf H3, Perf H4, Perf L5
    src_cuda = inspect.getsource(cuda_kernels)
    moe_up_src = src_cuda[src_cuda.index("def _moe_up(") : src_cuda.index("def _build_rows_bf16(")]
    assert "if e < 0:\n            return" in moe_up_src
    assert "HAS_U=(wu is not None and cu is not None)" in src_cuda
    assert "HAS_U=has_u" in src_cuda and "has_u = wu_c is not None and cu_c is not None" in src_cuda
    assert "def _looks_quad_tiled_kernel(" in src_cuda
    assert "def attn_softmax_jvp(" in src_cuda and "def attn_softmax_vjp(" in src_cuda
    conv_src = src_cuda[src_cuda.index("def causal_conv1d_ntc(") : src_cuda.index("def apply_conv_triton(")]
    assert "if B == 0 or T == 0 or C == 0:" in conv_src
    dlw_src = src_cuda[src_cuda.index("def delta_lw(") : src_cuda.index("def _rows(")]
    assert "if B == 0 or T == 0 or hv == 0:" in dlw_src
    dvjp_src = src_cuda[src_cuda.index("def _delta_vjp_op(") : src_cuda.index("def _delta_vjp_fake(")]
    assert "gbp[0] if nv == 1" in dvjp_src and "gcp[0] if nk == 1" in dvjp_src


# ------------------------------------------------------------------ Perf H2, M4: grouped_mm CPU/MPS & lean relp_act/half

@pytest.mark.parametrize("act_name", ["silu", "gelu", "gelu_tanh", "relu"])
def test_m4_lean_relp_act_and_half_broadcast_parity(act_name: str) -> None:
    """Lean _RelpActFn, _RelpHalfFn (incl. broadcast shapes), and fused relp_swiglu match exact FP64 reference."""
    g = _rng(505)
    x = _r((2, 5, 12), g, 0.7).requires_grad_(True)
    go = _r((2, 5, 12), g, 0.5)
    y = relp_act(x, act_name, rules="relp")
    (gx,) = torch.autograd.grad(y, x, go)
    from relp.rules import act_factor, apply_act

    y_ref = apply_act(act_name, x.detach())
    gx_ref = go * act_factor(act_name, x.detach())
    assert torch.allclose(y, y_ref, atol=1e-13, rtol=1e-13)
    assert torch.allclose(gx, gx_ref, atol=1e-13, rtol=1e-13)

    # Broadcast shapes in relp_half: [2, 5, 12] * [1, 5, 1]
    a = _r((2, 5, 12), g, 0.5).requires_grad_(True)
    b = _r((1, 5, 1), g, 0.5).requires_grad_(True)
    h = relp_half(a, b, beta_a=0.5, beta_b=1.0, rules="relp")
    ga, gb = torch.autograd.grad(h, (a, b), go)
    assert ga.shape == a.shape and gb.shape == b.shape
    assert torch.allclose(ga, 0.5 * go * b.detach(), atol=1e-13, rtol=1e-13)
    assert torch.allclose(gb, (1.0 * go * a.detach()).sum(dim=(0, 2), keepdim=True), atol=1e-13, rtol=1e-13)

    # relp_swiglu uses fused _RelpGatedHalfFn in work precision (exact Euler conservation)
    spec = DenseMLPSpec(wg=_r((16, 12), g), wu=_r((16, 12), g), wd=_r((12, 16), g), act_name=act_name)
    out = relp_swiglu(x, spec, rules="relp")
    assert "_RelpGatedHalfFnBackward" in _walk_nodes(out)
    (gx_mlp,) = torch.autograd.grad(out, x, go)
    assert float(((x * gx_mlp).sum() - (out * go).sum()).abs().item()) < 1e-12


def test_h2_grouped_mm_cpu_mps_and_hoisted_fallback_parity() -> None:
    """_grouped_mm_compatible enables CPU/MPS FP32/BF16, and both grouped_mm & hoisted fallback match."""
    torch.manual_seed(606)
    d, I, E, k, T, V = 16, 16, 6, 2, 8, 24
    x = torch.randn(2, T, d, dtype=torch.float32, requires_grad=True)
    moe = MoESpec(
        router_w=torch.randn(E, d) * 0.3,
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=torch.randn(E, 2 * I, d) * 0.2,
        down_proj=torch.randn(E, d, I) * 0.2,
    )
    assert _grouped_mm_compatible(x.view(-1, d), moe.gate_up_proj, moe.down_proj)
    assert not _grouped_mm_compatible(x.view(-1, d).double(), moe.gate_up_proj.double(), moe.down_proj.double())

    y_gmm = relp_moe(x, moe, rules="relp")
    go = torch.randn_like(y_gmm)
    (gx_gmm,) = torch.autograd.grad(y_gmm, x, go)

    x2 = x.detach().clone().requires_grad_(True)
    with patch("relp.ops._grouped_mm_compatible", return_value=False):
        y_fb = relp_moe(x2, moe, rules="relp")
        (gx_fb,) = torch.autograd.grad(y_fb, x2, go)
    assert torch.allclose(y_gmm, y_fb, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gx_gmm, gx_fb, atol=1e-5, rtol=1e-5)

    # Conservative trace with grouped_mm vs hoisted fallback on CPU
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=None, mlp=moe, n2=NormSpec(weight=torch.ones(d))),),
        d_model=d,
        embed_weight=torch.randn(V, d) * 0.3,
        unembed_weight=torch.randn(V, d) * 0.3,
    )
    ids = torch.arange(T)
    r_gmm = trace(spec, ids, target_tokens=(1, 2))
    with patch("relp.conservative._grouped_mm_compatible", return_value=False):
        r_fb = trace(spec, ids, target_tokens=(1, 2))
    assert r_gmm.conservation_error < 1e-5 and r_fb.conservation_error < 1e-5
    assert torch.allclose(r_gmm.emb_relevance, r_fb.emb_relevance, atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ Perf M1, M2, M3, M5, H6, L1, L2

def test_m1_m2_m3_m5_h6_l2_conservative_optimizations() -> None:
    """Verify M1 lean caps/release, M2 hoisted DeltaNet backward, M3 freeze_routing Q/K/Z no_grad,
    M5 probs_cap reuse, H6 live-slice non-contiguous cast, and L2 chunked wqkv slice."""
    g = _rng(707)
    B, T, d, H, hd, V = 2, 40, 16, 4, 4, 32

    # M2 + M3: DeltaNet T=40 (>16) freeze_routing & slots parity + zero Q/K/sigmoid-Z grad nodes
    for gate_act in ("sigmoid", "silu"):
        dn = DeltaNetSpec(
            w_qkv=_r((3 * d, d), g),
            w_z=_r((d, d), g),
            w_a=_r((H, d), g),
            w_b=_r((H, d), g),
            w_out=_r((d, d), g),
            conv_w=_r((3 * d, 4), g),
            A_log=_r((H,), g, 0.2),
            dt_bias=_r((H,), g, 0.2),
            num_k_heads=H,
            num_v_heads=H,
            head_k_dim=hd,
            head_v_dim=hd,
            gate_act=gate_act,
        )
        x = _r((B, T, d), g, 0.4).requires_grad_(True)
        out_fr, _, _, _, _ = _conservative_deltanet(x, dn, mode="freeze_routing")
        lin_cnt = _walk_nodes(out_fr).count("_LinearWorkFnBackward")
        expected_lin = 2 if gate_act == "sigmoid" else 3  # V + w_out (+ Z if silu)
        assert lin_cnt == expected_lin, f"gate_act={gate_act}: expected {expected_lin} linear nodes, got {lin_cnt}"

        spec_dn = StackSpec(
            blocks=(BlockSpec(layer_idx=0, mixer=dn, mlp=None, n1=NormSpec(weight=torch.ones(d, dtype=torch.float64))),),
            d_model=d,
            embed_weight=_r((V, d), g),
            unembed_weight=_r((V, d), g),
        )
        for mode in ("freeze_routing", "slots"):
            res = trace(spec_dn, torch.arange(T) % V, target_tokens=(1, 2), mode=mode)
            assert res.conservation_error < 1e-10

    # Direct _ConservativeDeltaNetFn & _ChunkedDeltaRuleFn FP64 parity vs unrolled T=40
    q = _r((B, H, T, hd), g, 0.3).requires_grad_(True)
    k = _r((B, H, T, hd), g, 0.3).requires_grad_(True)
    v = _r((B, H, T, hd), g, 0.3).requires_grad_(True)
    beta = torch.sigmoid(_r((B, H, T), g, 0.3))
    gd = -F.softplus(_r((B, H, T), g, 0.3))
    o_c = _ConservativeDeltaNetFn.apply(q, k, v, beta, gd, True)
    assert isinstance(o_c, torch.Tensor)
    go = _r(o_c.shape, g, 0.5)
    gq, gk, gv = torch.autograd.grad(o_c, (q, k, v), go)
    # Euler identity: (q*gq + k*gk + v*gv).sum() == (o_c*go).sum()
    assert float(((q * gq + k * gk + v * gv).sum() - (o_c * go).sum()).abs().item()) < 1e-11

    gd_g = gd.detach().clone().requires_grad_(True)
    beta_g = beta.detach().clone().requires_grad_(True)
    o_ch = _ChunkedDeltaRuleFn.apply(q, k, v, gd_g, beta_g)
    assert isinstance(o_ch, torch.Tensor)
    assert torch.allclose(o_ch, o_c, atol=1e-11, rtol=1e-11)

    # M1 + M5 + L2: lean session has empty caps, releases hooks on retain_graph=False, chunked wqkv matches separate
    at_chunked = AttentionSpec(
        wo=_r((d, d), g),
        wqkv=_r((3 * d, d), g),
        bqkv=None,
        wqkv_layout="chunked",
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    mlp_spec = DenseMLPSpec(wg=_r((24, d), g), wu=_r((24, d), g), wd=_r((d, 24), g))
    spec_at = StackSpec(
        blocks=(
            BlockSpec(
                layer_idx=0,
                mixer=at_chunked,
                mlp=mlp_spec,
                n1=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
                n2=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
            ),
        ),
        d_model=d,
        embed_weight=_r((V, d), g),
        unembed_weight=_r((V, d), g),
    )
    ids = torch.arange(10)
    s_lean = begin_trace(spec_at, ids, mode="freeze_routing", capture_grads=False, capture_internals=False)
    assert s_lean.mlp_caps == [] and s_lean.ov_caps == [] and s_lean.resid_cuts == []
    s_cap = begin_trace(spec_at, ids, mode="freeze_routing", capture_internals=True)
    r_lean1 = s_lean.backward_target(target_token=1, retain_graph=True)
    r_cap1 = s_cap.backward_target(target_token=1, retain_graph=True)
    r_lean2 = s_lean.backward_target(target_token=2, retain_graph=False)
    r_cap2 = s_cap.backward_target(target_token=2, retain_graph=False)
    assert torch.allclose(r_lean1.emb_relevance, r_cap1.emb_relevance, atol=1e-12, rtol=1e-12)
    assert torch.allclose(r_lean2.emb_relevance, r_cap2.emb_relevance, atol=1e-12, rtol=1e-12)

    # H6: _LinearLiveSliceWorkFn with BF16 weights & FP32 work dtype
    xb = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    wb = torch.randn(48, 16, dtype=torch.bfloat16) * 0.2
    live, _ = _LinearLiveSliceWorkFn.apply(xb, wb, None, torch.float32, 4, 3, 2, 4)
    gl = torch.randn_like(live)
    (gxb,) = torch.autograd.grad(live, xb, gl)
    wb_live = wb.view(4, 3, 4, 16)[:, 2].float().reshape(16, 16)
    assert torch.allclose(gxb, gl.reshape(2, 5, 16) @ wb_live, atol=1e-6, rtol=1e-6)


def test_l1_moe_jvp_vjp_layer_split_rx_parity() -> None:
    """L1: moe_jvp_layer/moe_vjp_layer pass c separately and match ops.relp_forward_spec to <1e-11."""
    g = _rng(808)
    B, T, d, I, E, k = 2, 6, 16, 12, 4, 2
    moe = MoESpec(
        router_w=_r((E, d), g),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=_r((E, 2 * I, d), g),
        down_proj=_r((E, d, I), g),
        shared_expert=DenseMLPSpec(wg=_r((8, d), g), wu=_r((8, d), g), wd=_r((d, 8), g)),
        shared_expert_gate_w=_r((1, d), g),
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=None, mlp=moe, n2=NormSpec(weight=_r((d,), g, 0.3) + 1.0)),),
        d_model=d,
    )
    x = _r((B, T, d), g, 0.5).requires_grad_(True)
    maps = linearize(spec, x.detach(), skip_first=1, drop_last=False, rules="relp")
    assert maps[0].mlp is not None and getattr(maps[0].mlp, "rx", None) is not None
    N = B * (T - 1)
    X_dir = _r((3, N, d), g, 0.5)
    G = _r((3, N, d), g, 0.5)
    j_out = moe_jvp_layer(maps[0], X_dir)
    v_out = moe_vjp_layer(maps[0], G)
    assert torch.allclose((G * j_out).sum(dim=(-2, -1)), (v_out * X_dir).sum(dim=(-2, -1)), atol=1e-11, rtol=1e-11)

    y = relp_forward_spec(spec, x, rules="relp", is_embeds=True)
    gf = torch.zeros_like(y)
    gf[:, 1:] = G[0].view(B, T - 1, d)
    (gx,) = torch.autograd.grad(y, x, gf)
    # y = x + mlp(n2(x)), so gx = G + v_out
    assert torch.allclose(v_out[0], gx[:, 1:].reshape(N, d) - G[0], atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ MPS Kernels: H1, H4, H5, M5, L4

@pytest.mark.skipif(not mps_kernels.available(), reason="MPS Metal shaders unavailable")
def test_mps_h1_attn_softmax_jvp_vjp_parity() -> None:
    """H1: MPS fused attn_softmax_jvp/vjp match PyTorch reference across reg (tp<=2048) & stream (tp>2048)."""
    torch.manual_seed(909)
    for tp, s0, n_doc in [(24, 4, 16), (64, 0, 64), (300, 16, 250), (2100, 8, 2048)]:
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            for has_sf in (False, True):
                hc, kc, gn = 2, 3, 4
                ds1 = torch.randn(hc, kc, gn, tp, device="mps", dtype=dt) * 0.4
                ds2 = torch.randn(hc, gn, kc, n_doc, device="mps", dtype=dt) * 0.4
                p = torch.softmax(torch.randn(hc, gn, tp, device="mps", dtype=torch.float32), dim=-1).to(dt)
                sf = (torch.rand(hc, gn, tp, device="mps", dtype=dt) * 0.5 + 0.2) if has_sf else None
                sf_sc = 1.0 if has_sf else 0.125

                dp = mps_kernels.attn_softmax_jvp(ds1, ds2, p, sf, sf_sc, s0)
                ds_ref = ds1.float().clone()
                ds_ref[..., s0 : s0 + n_doc].add_(ds2.transpose(1, 2).float())
                ds_ref.mul_(sf[:, None].float() if sf is not None else sf_sc)
                ds_ref.mul_(p[:, None].float())
                ds_ref.addcmul_(p[:, None].float(), ds_ref.sum(dim=-1, keepdim=True), value=-1.0)
                tol = 1e-6 if dt == torch.float32 else (5e-3 if dt == torch.bfloat16 else 2e-3)
                assert float((dp.float() - ds_ref.to(dt).float()).abs().max().item()) < tol

                gs = mps_kernels.attn_softmax_vjp(ds1, p, sf, sf_sc)
                gp_ref = ds1.float() * p[:, None].float()
                gp_ref.addcmul_(p[:, None].float(), gp_ref.sum(dim=-1, keepdim=True), value=-1.0)
                gp_ref.mul_(sf[:, None].float() if sf is not None else sf_sc)
                assert float((gs.float() - gp_ref.to(dt).float()).abs().max().item()) < tol

    # End-to-end _attn_jvp and _attn_vjp parity vs PyTorch fallback on MPS (FP32)
    d, Hq, Hk, hd, T = 32, 4, 2, 8, 40
    at = AttentionSpec(
        wo=torch.randn(d, d, device="mps") * 0.1,
        wq=torch.randn(d, d, device="mps") * 0.1,
        wk=torch.randn(Hk * hd, d, device="mps") * 0.1,
        wv=torch.randn(Hk * hd, d, device="mps") * 0.1,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        logit_softcap=25.0,
    )
    x = torch.randn(1, T, d, device="mps") * 0.3
    cos = torch.ones(T, 1, 0, device="mps")
    mask = torch.full((1, 1, T, T), float("-inf"), device="mps").triu(1)
    _, m = _attention_primal(at, x, cos, cos, mask, S=4, exact=False)
    X = torch.randn(3, T - 4, d, device="mps") * 0.2
    G = torch.randn(3, T - 4, d, device="mps") * 0.2
    j_mps = _attn_jvp(m, X)
    v_mps = _attn_vjp(m, G)
    with patch("relp.kernels.mps.available", return_value=False):
        j_pt = _attn_jvp(m, X)
        v_pt = _attn_vjp(m, G)
    assert isinstance(v_mps, torch.Tensor) and isinstance(v_pt, torch.Tensor)
    assert torch.allclose(j_mps, j_pt, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_mps, v_pt, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not mps_kernels.available(), reason="MPS Metal shaders unavailable")
@pytest.mark.parametrize(
    "T,sw,cap,causal,m_nodes,use_explicit_mask",
    [
        (24, None, None, True, 16, False),
        (2100, 128, 50.0, True, 48, False),
        (2560, 256, 30.0, True, 48, False),
        (2100, None, None, False, 72, False),
        (2100, None, 25.0, False, 16, True),
    ],
)
def test_mps_h4_m5_looks_quad_tiled_and_adaptive_tg_parity(
    T: int,
    sw: int | None,
    cap: float | None,
    causal: bool,
    m_nodes: int,
    use_explicit_mask: bool,
) -> None:
    """H4 + M5 + L4: 2-phase tiled online-softmax (T>2048) & adaptive TG match CPU reference to <1e-6."""
    torch.manual_seed(1010 + T + m_nodes)
    nodes_py, weights_py = _gauss_legendre_01(m_nodes)
    nt = torch.tensor(nodes_py, device="mps", dtype=torch.float32)
    wt = torch.tensor(weights_py, device="mps", dtype=torch.float32)
    sr0 = torch.randn(1, 1, 1, T, T, device="mps", dtype=torch.float32) * 0.3
    gv0 = torch.randn(1, 1, 1, T, T, device="mps", dtype=torch.float32) * 0.3
    pb = torch.randn(1, 1, 1, T, T, device="mps", dtype=torch.float32) * 0.1
    mask_t: torch.Tensor | None = None
    if use_explicit_mask:
        # Leave an entire 1024-element tile masked to -inf on row 0 to test tile_max == -inf handling!
        m_cpu = torch.full((1, 1, 1, T, T), float("-inf"), dtype=torch.float32)
        m_cpu[..., :, 1200:1300] = 0.0
        mask_t = m_cpu.to("mps")

    ab, gs = mps_kernels.looks_softmax_quad(
        sr0,
        gv0,
        pb,
        mask_t,
        nt,
        wt,
        logit_softcap=cap,
        causal=causal,
        sliding_window=sw,
    )
    assert ab is not None and gs is not None
    rows_check = sorted({0, min(T - 1, 127), min(T - 1, 128), min(T - 1, 1024), T - 1})
    sr_c = sr0[0, 0, 0, rows_check].cpu()
    gv_c = gv0[0, 0, 0, rows_check].cpu()
    pb_c = pb[0, 0, 0, rows_check].cpu()
    if mask_t is not None:
        m_ref = mask_t[0, 0, 0, rows_check].cpu()
    else:
        s_idx = torch.arange(T)[None, :]
        t_idx = torch.tensor(rows_check)[:, None]
        m_ref = torch.zeros(len(rows_check), T)
        if causal:
            m_ref = m_ref.masked_fill(s_idx > t_idx, float("-inf"))
        if sw is not None:
            m_ref = m_ref.masked_fill(s_idx <= t_idx - sw, float("-inf"))

    ab_ref = torch.zeros_like(sr_c)
    gs_ref = torch.zeros_like(sr_c)
    for alpha, wn in zip(nodes_py, weights_py):
        a2 = alpha * alpha
        s_a = a2 * sr_c
        if cap is not None:
            th = torch.tanh(s_a / cap)
            se = cap * th + pb_c + m_ref
            dsf = 1.0 - th * th
        else:
            se = s_a + pb_c + m_ref
            dsf = 1.0
        A = torch.softmax(se, dim=-1)
        ab_ref += wn * A
        gs_ref += (wn * a2) * A * (gv_c - (A * gv_c).sum(dim=-1, keepdim=True)) * dsf

    assert float((ab[0, 0, 0, rows_check].cpu() - ab_ref).abs().max().item()) < 1e-6
    assert float((gs[0, 0, 0, rows_check].cpu() - gs_ref).abs().max().item()) < 1e-6


@pytest.mark.skipif(not mps_kernels.available(), reason="MPS Metal shaders unavailable")
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
def test_mps_h5_contract_rows_tiled_parity(dt: torch.dtype) -> None:
    """H5: tiled MPS _contract_rows matches reference across bf16/fp16/fp32."""
    torch.manual_seed(1111)
    # Use large enough d_ff*n*d or small budget? Test real multi-tile by verifying 256MB-exceeding shape on bf16/fp32
    d_ff, n, d = 192, 4, 32
    mlp = DenseMLP(
        wg=(torch.randn(d_ff, d, device="mps") * 0.2).to(dt),
        wu=(torch.randn(d_ff, d, device="mps") * 0.2).to(dt),
        wd=(torch.randn(d, d_ff, device="mps") * 0.2).to(dt),
        cg=(torch.randn(n, d_ff, device="mps") * 0.2).to(dt),
        cu=(torch.randn(n, d_ff, device="mps") * 0.2).to(dt),
    )
    n2_a = (torch.randn(n, d, device="mps") * 0.5 + 1.0).to(dt)
    with patch("relp.layers.mlp._CONTRACT_ROWS_BUDGET_BYTES", 32 * 1024):
        got = _contract_rows(mlp, n2_a)
    with patch("relp.kernels.mps.available", return_value=False):
        ref = _contract_rows(mlp, n2_a)
    tol = 1e-5 if dt == torch.float32 else 2e-2
    assert float((got.float() - ref.float()).abs().max().item()) < tol
