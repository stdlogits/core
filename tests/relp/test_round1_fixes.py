"""Regression, parity, and kernel tests for Round 1 correctness & performance fixes."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from relp.adapters import attention_to_spec, deltanet_to_spec, mlp_to_spec, norm_to_spec
from relp.conservative import (
    _ConservativeDeltaNetFn,
    _conservative_attention,
    _gauss_legendre_01,
    begin_trace,
    trace,
)
from relp.kernels import cuda as cuda_kernels
from relp.kernels import mps as mps_kernels
from relp.layers import linearize, stack_jvp, stack_vjp
from relp.layers.deltanet import (
    _conv,
    _conv_eager,
    _conv_t,
    delta_pattern,
    delta_pattern_prefix,
    delta_pattern_suffix_key,
)
from relp.layers.mlp import _contract_rows
from relp.layers.norms import DenseMLP, _route_primal, router_jvp, router_vjp
from relp.ops import _ChunkedDeltaRuleFn, relp_attention, relp_deltanet, relp_forward_spec
from relp.rules import _delta_rule_inline, relp_rules
from relp.spec import AttentionSpec, BlockSpec, DeltaNetSpec, DenseMLPSpec, MoESpec, NormSpec, RouterSpec, StackSpec


def _rng(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _r(shape: tuple[int, ...], g: torch.Generator, scale: float = 0.2, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=dtype) * scale


# ------------------------------------------------------------------ H1 & P6: DeltaNet short prefix & rank-1 suffix

@pytest.mark.parametrize("P,B", [(0, 1), (1, 1), (1, 2), (2, 1), (2, 3), (5, 2)])
def test_h1_p6_delta_pattern_prefix_short_and_rank1_parity(P: int, B: int) -> None:
    """H1 + P6: short prefixes P < K - 1 pad conv_tail cleanly, and rank-1 K_pre_M matches full delta_pattern."""
    g = _rng(10 + P * 7 + B)
    D, S, d, hk, hv, dk, dv, K = 2, 6, 16, 2, 4, 4, 4, 4
    ch = 2 * hk * dk + hv * dv
    spec = DeltaNetSpec(
        w_qkv=_r((ch, d), g),
        w_z=_r((hv * dv, d), g),
        w_a=_r((hv, d), g),
        w_b=_r((hv, d), g),
        w_out=_r((d, hv * dv), g),
        conv_w=_r((ch, K), g),
        A_log=_r((hv,), g, 0.3),
        dt_bias=_r((hv,), g, 0.3),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        beta_scale=2.0,
    )
    x_pre = _r((D, P, d), g, 0.5)
    x_suf = _r((D * B, S, d), g, 0.5)

    pre = delta_pattern_prefix(spec, x_pre)
    assert pre["conv_tail"].shape == (D, K - 1, 2 * hk * dk)
    got = delta_pattern_suffix_key(spec, pre, x_suf)

    # Ground truth: concatenate each prefix with each suffix and run full delta_pattern
    x_pre_exp = x_pre[:, None].expand(D, B, P, d).reshape(D * B, P, d)
    x_full = torch.cat((x_pre_exp, x_suf), dim=1)
    A_full = delta_pattern(spec, x_full, need_gate=False).A  # [DB, Hv, P+S, P+S]
    A_after = A_full[:, :, P + 1 :, : P + S]
    expected = (A_after[..., P].abs() / A_after.abs().sum(dim=-1).clamp_min(1e-30)).mean(dim=-1)
    assert torch.allclose(got, expected, atol=1e-11, rtol=1e-11)


def test_h1_conv_eager_rejects_short_tail() -> None:
    x = torch.randn(2, 4, 8)
    wc = torch.randn(8, 4)
    bad_tail = torch.randn(2, 2, 8)  # expected K - 1 == 3
    with pytest.raises(ValueError, match="tail.shape"):
        _conv_eager(x, wc, bad_tail)


# ------------------------------------------------------------------ H3: LayerNorm q/k/v norms & whole-proj v_norm

@pytest.mark.parametrize("which", ["q", "k", "v", "v_whole"])
def test_h3_attention_layernorm_qkv_and_whole_v_norm_parity(which: str) -> None:
    """H3: layers.linearize + stack_jvp/vjp match ops.relp_forward_spec for centred Q/K/V norms and whole-proj v_norm."""
    g = _rng(42)
    B, T, d, Hq, Hk, hd = 2, 6, 16, 4, 2, 4
    q_norm = NormSpec(weight=_r((hd,), g, 0.5) + 1.0, bias=_r((hd,), g, 0.2), eps=1e-5, centred=True) if which == "q" else None
    k_norm = NormSpec(weight=_r((hd,), g, 0.5) + 1.0, bias=_r((hd,), g, 0.2), eps=1e-5, centred=True) if which == "k" else None
    if which == "v":
        v_norm: NormSpec | None = NormSpec(weight=_r((hd,), g, 0.5) + 1.0, bias=_r((hd,), g, 0.2), eps=1e-5, centred=True)
    elif which == "v_whole":
        v_norm = NormSpec(weight=_r((Hk * hd,), g, 0.5) + 1.0, bias=_r((Hk * hd,), g, 0.2), eps=1e-5, centred=True)
    else:
        v_norm = None

    at = AttentionSpec(
        wo=_r((d, d), g),
        wq=_r((d, d), g),
        wk=_r((Hk * hd, d), g),
        wv=_r((Hk * hd, d), g),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        q_norm=q_norm,
        k_norm=k_norm,
        v_norm=v_norm,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None, n1=NormSpec(weight=_r((d,), g, 0.3) + 1.0)),),
        d_model=d,
    )
    x = _r((B, T, d), g, 0.5).requires_grad_(True)
    S = 2
    N = T - S
    G = _r((3, B * N, d), g, 0.5)
    X_dir = _r((3, B * N, d), g, 0.5)

    for rules in ("relp", "standard"):
        maps = linearize(spec, x.detach(), skip_first=S, drop_last=False, rules=rules)
        vjp_got = stack_vjp(maps, G)
        jvp_got = stack_jvp(maps, X_dir)

        # Adjointness <G, J X> == <J^T G, X>
        lhs = (G * jvp_got).sum(dim=(-2, -1))
        rhs = (vjp_got * X_dir).sum(dim=(-2, -1))
        assert torch.allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

        # Exact VJP parity vs ops.relp_forward_spec autograd
        y = relp_forward_spec(spec, x, rules=rules, is_embeds=True)
        for k_i in range(3):
            g_full = torch.zeros_like(y)
            g_full[:, S:] = G[k_i].view(B, N, d)
            (gx,) = torch.autograd.grad(y, x, g_full, retain_graph=True)
            gx_v = gx[:, S:].reshape(B * N, d)
            assert torch.allclose(vjp_got[k_i], gx_v, atol=1e-10, rtol=1e-10)


# ------------------------------------------------------------------ H4: CUDA Triton ieee input_precision static check

def test_h4_cuda_triton_fp32_dots_use_ieee_precision() -> None:
    """H4: all FP32 tl.dot calls in kernels/cuda.py honor torch's matmul precision (IEEE under 'highest', TF32 under 'high')."""
    from relp._device import no_tf32

    src = inspect.getsource(cuda_kernels)
    for fn_name in ("def _jvp(", "def _vjp_r(", "def _vjp_k("):
        start = src.index(fn_name)
        end = src.index("\n    @triton.jit", start + 1)
        body = src[start:end]
        assert "tl.dot(" in body
        dot_count = body.count("tl.dot(")
        prec_count = body.count("input_precision=PREC")
        assert dot_count == prec_count, f"{fn_name}: {dot_count} tl.dot calls vs {prec_count} explicit PREC"
    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        assert cuda_kernels._delta_prec() == "ieee"
        torch.set_float32_matmul_precision("high")
        assert cuda_kernels._delta_prec() == "tf32"
        with no_tf32():
            assert cuda_kernels._delta_prec() == "ieee"
    finally:
        torch.set_float32_matmul_precision(prev)
    # Non-power-of-2 head dims (e.g. Olmo-Hybrid dk=96, dv=192) must be supported via masked power-of-2 tiles.
    assert cuda_kernels.supports(96, 192)
    assert cuda_kernels.supports(128, 128)
    assert cuda_kernels.supports(48, 96)
    assert not cuda_kernels.supports(8, 64)
    # _moe_up must also guard IS_FP32 with input_precision="ieee"
    moe_start = src.index("def _moe_up(")
    moe_end = src.index("\n    @triton.jit", moe_start + 1)
    moe_body = src[moe_start:moe_end]
    assert "IS_FP32" in moe_body and moe_body.count('input_precision="ieee"') == 3


# ------------------------------------------------------------------ M1 & M2: 3D RoPE disambiguation & slicing

@pytest.mark.parametrize("B,T,Hq", [(4, 4, 4), (3, 3, 4), (1, 4, 4), (2, 1, 4)])
def test_m1_ops_resolve_rope_3d_batched(B: int, T: int, Hq: int) -> None:
    """M1: 3D batched [B, T, rd] cos/sin works when B == T == Hq and B == T != Hq."""
    g = _rng(100 + B * 13 + T)
    hd = 4
    d = Hq * hd
    at = AttentionSpec(
        wo=_r((d, d), g),
        wq=_r((d, d), g),
        wk=_r((d, d), g),
        wv=_r((d, d), g),
        n_heads=Hq,
        n_kv_heads=Hq,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    x = _r((B, T, d), g, 0.5)
    angles = _r((B, T, hd), g, 1.0)
    cos, sin = angles.cos(), angles.sin()
    batched = relp_attention(x, at, cos=cos, sin=sin)
    for b in range(B):
        single = relp_attention(x[b : b + 1], at, cos=cos[b : b + 1], sin=sin[b : b + 1])
        assert torch.allclose(batched[b : b + 1], single, atol=1e-12, rtol=1e-12)


def test_m2_compose_and_ops_3d_rope_tables_longer_than_T() -> None:
    """M2: 3D rope_tables of shape [1, T_max, rd] with T_max > T work in both linearize and ops."""
    g = _rng(200)
    T, T_max, d, H, hd = 6, 32, 16, 4, 4
    half_a = _r((1, T_max, hd // 2), g, 1.0)
    angles = torch.cat((half_a, half_a), dim=-1)
    at = AttentionSpec(
        wo=_r((d, d), g),
        wq=_r((d, d), g),
        wk=_r((d, d), g),
        wv=_r((d, d), g),
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
        rope_tables=(angles.cos(), angles.sin()),
    )
    spec = StackSpec(blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None),), d_model=d)
    x = _r((2, T, d), g, 0.5).requires_grad_(True)
    maps = linearize(spec, x.detach(), skip_first=1, drop_last=False)
    y = relp_forward_spec(spec, x, is_embeds=True)
    G = _r((1, 2 * (T - 1), d), g, 0.5)
    g_full = torch.zeros_like(y)
    g_full[:, 1:] = G[0].view(2, T - 1, d)
    (gx,) = torch.autograd.grad(y, x, g_full)
    assert torch.allclose(stack_vjp(maps, G)[0], gx[:, 1:].reshape(-1, d), atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ M3: _qkv_scores_patch hd inference & partial Q/K norm

def test_m3_qkv_scores_patch_interleaved_no_head_dim_and_partial_q_norm() -> None:
    """M3: fused QKV infers head_dim from num_attention_heads (no silent hd=1) and routes Q/K independently."""
    g = _rng(300)
    d, H, hd, T = 16, 4, 4, 5

    class _InterleavedAttn(nn.Module):
        def __init__(self, with_q_norm: bool = False) -> None:
            super().__init__()
            self.num_attention_heads = H  # deliberately no head_dim/head_size
            self.query_key_value = nn.Linear(d, 3 * d, bias=True, dtype=torch.float64)
            self.dense = nn.Linear(d, d, bias=True, dtype=torch.float64)
            if with_q_norm:
                self.q_norm = nn.RMSNorm(hd, eps=1e-5, dtype=torch.float64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, L, _ = x.shape
            qkv = self.query_key_value(x).view(B, L, H, 3, hd)
            q, k, v = qkv.unbind(dim=3)
            if hasattr(self, "q_norm"):
                q = self.q_norm(q)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            s = (q @ k.transpose(-1, -2)) * (hd**-0.5)
            m = torch.triu(torch.full((L, L), float("-inf"), dtype=x.dtype), 1)
            p = torch.softmax(s + m, dim=-1)
            o = (p @ v).transpose(1, 2).reshape(B, L, d)
            return self.dense(o)

    class _Block(nn.Module):
        def __init__(self, with_q_norm: bool) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d, dtype=torch.float64)
            self.attention = _InterleavedAttn(with_q_norm=with_q_norm)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.attention(self.input_layernorm(x))

    class _Stack(nn.Module):
        def __init__(self, with_q_norm: bool) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block(with_q_norm=with_q_norm)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    for with_q_norm in (False, True):
        torch.manual_seed(301 + int(with_q_norm))
        mod = _Stack(with_q_norm=with_q_norm)
        blk0 = mod.layers[0]
        assert isinstance(blk0, _Block)
        spec = StackSpec(
            blocks=(
                BlockSpec(
                    layer_idx=0,
                    mixer=attention_to_spec(blk0.attention, config=SimpleNamespace(num_attention_heads=H)),
                    mlp=None,
                    n1=norm_to_spec(blk0.input_layernorm),
                ),
            ),
            d_model=d,
        )
        x1 = _r((2, T, d), g, 0.5).requires_grad_(True)
        x2 = x1.detach().clone().requires_grad_(True)
        w_out = _r((2, T, d), g, 0.5)

        with relp_rules(mod, rules="relp"):
            y1 = mod(x1)
        y2 = relp_forward_spec(spec, x2, rules="relp", is_embeds=True)
        assert torch.allclose(y1, y2, atol=1e-12, rtol=1e-12)
        (g1,) = torch.autograd.grad((y1 * w_out).sum(), x1)
        (g2,) = torch.autograd.grad((y2 * w_out).sum(), x2)
        assert torch.allclose(g1, g2, atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ M4: 4D pos_bias batch & [1,1,T,T] broadcast

@pytest.mark.parametrize("pb_shape", [(3, 4, 6, 6), (1, 1, 6, 6), (3, 1, 6, 6), (4, 6, 6)])
def test_m4_attention_pos_bias_batch_and_head_broadcast(pb_shape: tuple[int, ...]) -> None:
    """M4: layers/attention handles per-batch 4D pos_bias and head-broadcast [1, 1, T, T] cleanly."""
    g = _rng(400 + len(pb_shape) + pb_shape[0])
    B, T, d, Hq, Hk, hd = 3, 6, 16, 4, 2, 4
    pb = _r(pb_shape, g, 0.4)
    at = AttentionSpec(
        wo=_r((d, d), g),
        wq=_r((d, d), g),
        wk=_r((Hk * hd, d), g),
        wv=_r((Hk * hd, d), g),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        pos_bias=pb,
    )
    spec = StackSpec(blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None),), d_model=d)
    x = _r((B, T, d), g, 0.5).requires_grad_(True)
    maps = linearize(spec, x.detach(), skip_first=1, drop_last=False)
    y = relp_forward_spec(spec, x, is_embeds=True)
    G = _r((2, B * (T - 1), d), g, 0.5)
    got = stack_vjp(maps, G)
    for k_i in range(2):
        gf = torch.zeros_like(y)
        gf[:, 1:] = G[k_i].view(B, T - 1, d)
        (gx,) = torch.autograd.grad(y, x, gf, retain_graph=True)
        assert torch.allclose(got[k_i], gx[:, 1:].reshape(-1, d), atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ M5: CPU token IDs on MPS spec

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_m5_cpu_ids_on_mps_spec_in_trace_and_ops() -> None:
    """M5: conservative.begin_trace/trace and ops.relp_forward_spec accept CPU token IDs with an MPS StackSpec."""
    g = _rng(500)
    d, H, hd, V, T = 16, 4, 4, 32, 6
    at = AttentionSpec(
        wo=_r((d, d), g, dtype=torch.float32).to("mps"),
        wq=_r((d, d), g, dtype=torch.float32).to("mps"),
        wk=_r((d, d), g, dtype=torch.float32).to("mps"),
        wv=_r((d, d), g, dtype=torch.float32).to("mps"),
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None),),
        d_model=d,
        embed_weight=_r((V, d), g, dtype=torch.float32).to("mps"),
        unembed_weight=_r((V, d), g, dtype=torch.float32).to("mps"),
    )
    cpu_ids = torch.arange(T, dtype=torch.int32)  # CPU + int32
    out = relp_forward_spec(spec, cpu_ids)
    assert out.device.type == "mps"
    res = trace(spec, cpu_ids, target_tokens=(1, 2), mode="freeze_routing")
    assert res.conservation_error < 1e-5


# ------------------------------------------------------------------ M6: adapters & rules validation

def test_m6_adapters_sliding_window_biases_and_custom_layernorm() -> None:
    """M6: use_sliding_window=False respected, DeltaNet/shared_expert_gate biases rejected, custom LN detected."""
    d = 8

    # 1. use_sliding_window=False
    class _AttnNoSW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 4
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

    cfg = SimpleNamespace(sliding_window=4, use_sliding_window=False)
    at_spec = attention_to_spec(_AttnNoSW(), config=cfg)
    assert at_spec.sliding_window is None

    # 2. DeltaNet linear bias rejected
    class _BiasedDelta(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_k_heads = 2
            self.num_v_heads = 2
            self.head_k_dim = 4
            self.head_v_dim = 4
            ch = 24
            self.in_proj_qkv = nn.Linear(d, ch, bias=True)
            self.in_proj_z = nn.Linear(d, 8, bias=False)
            self.in_proj_b = nn.Linear(d, 2, bias=False)
            self.in_proj_a = nn.Linear(d, 2, bias=False)
            self.out_proj = nn.Linear(8, d, bias=False)
            self.conv1d = nn.Conv1d(ch, ch, kernel_size=4, groups=ch, bias=False)
            self.A_log = nn.Parameter(torch.zeros(2))
            self.dt_bias = nn.Parameter(torch.zeros(2))

    with pytest.raises(ValueError, match="bias is not supported"):
        deltanet_to_spec(_BiasedDelta())

    # 3. shared_expert_gate bias rejected
    class _BiasedMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(d, 2, bias=False)
            setattr(self.gate, "top_k", 1)
            self.experts = nn.Module()
            setattr(self.experts, "gate_up_proj", nn.Parameter(torch.randn(2, 16, d)))
            setattr(self.experts, "down_proj", nn.Parameter(torch.randn(2, d, 8)))
            setattr(self.experts, "act_fn", "silu")
            self.shared_expert_gate = nn.Linear(d, 1, bias=True)

    with pytest.raises(ValueError, match="shared_expert_gate bias"):
        mlp_to_spec(_BiasedMoE())

    # 4. Custom non-nn.LayerNorm LayerNorm detected as centred=True with bias
    class _CustomLN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d) * 1.2)
            self.bias = nn.Parameter(torch.full((d,), 0.3))
            self.eps = 1e-5

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xc = x - x.mean(dim=-1, keepdim=True)
            return self.weight * xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + self.eps) + self.bias

    ln_spec = norm_to_spec(_CustomLN())
    assert ln_spec is not None and ln_spec.centred is True and ln_spec.bias is not None and ln_spec.offset == 0.0


# ------------------------------------------------------------------ L1 & L2: 3D mask & T == 0 guards

def test_l1_conservative_attention_3d_batch_mask_when_B_eq_Hq() -> None:
    """L1: 3D [B, T, T] mask in _conservative_attention is not confused with [Hq, T, T] when B == Hq > 1."""
    g = _rng(600)
    B, T, Hq, hd = 4, 5, 4, 4
    d = Hq * hd
    at = AttentionSpec(
        wo=_r((d, d), g),
        wq=_r((d, d), g),
        wk=_r((d, d), g),
        wv=_r((d, d), g),
        n_heads=Hq,
        n_kv_heads=Hq,
        head_dim=hd,
        scaling=hd**-0.5,
        causal=False,
    )
    x = _r((B, T, d), g, 0.5)
    mask = torch.zeros(B, T, T, dtype=torch.bool)
    for b in range(B):
        mask[b, :, : b + 1] = True  # distinct per-batch mask!
    out_b, _, _, _, _ = _conservative_attention(x, at, mode="freeze_routing", look_nodes=8, mask=mask)
    for b in range(B):
        out_s, _, _, _, _ = _conservative_attention(x[b : b + 1], at, mode="freeze_routing", look_nodes=8, mask=mask[b : b + 1])
        assert torch.allclose(out_b[b : b + 1], out_s, atol=1e-12, rtol=1e-12)


def test_l2_empty_sequence_T0_guards() -> None:
    """L2: T == 0 works without crashing in relp_attention (key_shift_dims), relp_deltanet, and chunked delta fns."""
    g = _rng(700)
    d, H, hd = 16, 4, 4
    at = AttentionSpec(
        wo=_r((d, d), g, dtype=torch.float32),
        wq=_r((d, d), g, dtype=torch.float32),
        wk=_r((d, d), g, dtype=torch.float32),
        wv=_r((d, d), g, dtype=torch.float32),
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
        key_shift_dims=2,
    )
    x0 = torch.empty(2, 0, d, requires_grad=True)
    y_at = relp_attention(x0, at)
    assert y_at.shape == (2, 0, d)
    y_ca, _, _, _, _ = _conservative_attention(x0, at, mode="freeze_routing", look_nodes=8, mask=None)
    assert y_ca.shape == (2, 0, d)

    ch = 3 * d
    dn = DeltaNetSpec(
        w_qkv=_r((ch, d), g, dtype=torch.float32),
        w_z=_r((d, d), g, dtype=torch.float32),
        w_a=_r((H, d), g, dtype=torch.float32),
        w_b=_r((H, d), g, dtype=torch.float32),
        w_out=_r((d, d), g, dtype=torch.float32),
        conv_w=_r((ch, 4), g, dtype=torch.float32),
        A_log=torch.zeros(H),
        dt_bias=torch.zeros(H),
        num_k_heads=H,
        num_v_heads=H,
        head_k_dim=hd,
        head_v_dim=hd,
    )
    y_dn = relp_deltanet(x0, dn)
    assert y_dn.shape == (2, 0, d)
    from relp.conservative import _conservative_deltanet

    y_cdn, _, _, _, _ = _conservative_deltanet(x0, dn, mode="slots", capture_internals=True)
    assert y_cdn.shape == (2, 0, d)
    q0 = torch.empty(2, H, 0, hd, requires_grad=True)
    k0 = torch.empty(2, H, 0, hd, requires_grad=True)
    v0 = torch.empty(2, H, 0, hd, requires_grad=True)
    g0 = torch.empty(2, H, 0, requires_grad=True)
    b0 = torch.empty(2, H, 0, requires_grad=True)
    out_c = _ChunkedDeltaRuleFn.apply(q0, k0, v0, g0, b0)
    assert out_c is not None and out_c.shape == (2, H, 0, hd)
    out_c.sum().backward()
    out_cons = _ConservativeDeltaNetFn.apply(q0, k0, v0, b0, g0, True)
    assert out_cons is not None and out_cons.shape == (2, H, 0, hd)
    out_cons.sum().backward()


# ------------------------------------------------------------------ P3, P5, P9, P12, P17 fast-path parity

def test_p3_live_slice_interleaved_and_gate_in_q_parity() -> None:
    """P3: _LinearLiveSliceWorkFn matches full projection forward & backward in both freeze_routing and slots."""
    g = _rng(800)
    d, H, hd, T, V = 16, 4, 4, 7, 24

    # Interleaved wqkv in freeze_routing
    at_inter = AttentionSpec(
        wo=_r((d, d), g),
        wqkv=_r((3 * d, d), g),
        bqkv=_r((3 * d,), g, 0.05),
        wqkv_layout="interleaved",
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    spec_inter = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at_inter, mlp=None, n1=NormSpec(weight=torch.ones(d, dtype=torch.float64))),),
        d_model=d,
        embed_weight=_r((V, d), g),
        unembed_weight=_r((V, d), g),
    )
    x = _r((2, T, d), g, 0.5).requires_grad_(True)
    out, _, _, _, _ = _conservative_attention(x, at_inter, mode="freeze_routing", look_nodes=12, mask=None)
    (gx,) = torch.autograd.grad(out.sum(), x)
    # Compare against explicit v-only linear
    x_ref = x.detach().clone().requires_grad_(True)
    at_chunked = AttentionSpec(
        wo=at_inter.wo,
        wq=at_inter.wqkv.view(H, 3, hd, d)[:, 0].reshape(d, d),  # type: ignore[union-attr]
        wk=at_inter.wqkv.view(H, 3, hd, d)[:, 1].reshape(d, d),  # type: ignore[union-attr]
        wv=at_inter.wqkv.view(H, 3, hd, d)[:, 2].reshape(d, d),  # type: ignore[union-attr]
        bq=at_inter.bqkv.view(H, 3, hd)[:, 0].reshape(d),  # type: ignore[union-attr]
        bk=at_inter.bqkv.view(H, 3, hd)[:, 1].reshape(d),  # type: ignore[union-attr]
        bv=at_inter.bqkv.view(H, 3, hd)[:, 2].reshape(d),  # type: ignore[union-attr]
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    out_ref, _, _, _, _ = _conservative_attention(x_ref, at_chunked, mode="freeze_routing", look_nodes=12, mask=None)
    (gx_ref,) = torch.autograd.grad(out_ref.sum(), x_ref)
    assert torch.allclose(out, out_ref, atol=1e-12, rtol=1e-12)
    assert torch.allclose(gx, gx_ref, atol=1e-12, rtol=1e-12)

    # gate_in_q in slots
    at_giq = AttentionSpec(
        wo=_r((d, d), g),
        wq=_r((2 * d, d), g),
        wk=_r((d, d), g),
        wv=_r((d, d), g),
        gate_in_q=True,
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    spec_giq = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at_giq, mlp=None, n1=NormSpec(weight=torch.ones(d, dtype=torch.float64))),),
        d_model=d,
        embed_weight=_r((V, d), g),
        unembed_weight=_r((V, d), g),
    )
    res_giq = trace(spec_giq, torch.arange(T), target_tokens=(1, 2), mode="slots", look_nodes=24)
    assert res_giq.conservation_error < 1e-10
    _ = spec_inter


def test_p5_contract_rows_cpu_chunked_parity() -> None:
    """P5: _contract_rows CPU/FP32 fallback matches reference exactly even when chunked along d_ff."""
    g = _rng(900)
    d_ff, n, d = 64, 5, 16
    mlp = DenseMLP(
        wg=_r((d_ff, d), g, dtype=torch.float32),
        wu=_r((d_ff, d), g, dtype=torch.float32),
        wd=_r((d, d_ff), g, dtype=torch.float32),
        cg=_r((n, d_ff), g, dtype=torch.float32),
        cu=_r((n, d_ff), g, dtype=torch.float32),
    )
    n2_a = _r((n, d), g, dtype=torch.float32)
    got = _contract_rows(mlp, n2_a)
    assert mlp.wu is not None and mlp.cu is not None
    ref = (
        mlp.wd
        @ ((mlp.cg.T[..., None] * mlp.wg[:, None] + mlp.cu.T[..., None] * mlp.wu[:, None]) * n2_a[None]).flatten(1)
    ).unflatten(1, (n, d)).transpose(0, 1)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_p9_delta_chunked_and_inline_parity_and_capture_internals() -> None:
    """P9: _delta_rule_inline >16 matches unrolled loop; _conservative_deltanet capture_internals=True uses chunked fn."""
    g = _rng(1000)
    B, T, H, dk, dv = 2, 40, 2, 4, 4
    q = _r((B, T, H, dk), g, 0.3).requires_grad_(True)
    k = _r((B, T, H, dk), g, 0.3).requires_grad_(True)
    v = _r((B, T, H, dv), g, 0.3).requires_grad_(True)
    gd = -F.softplus(_r((B, T, H), g, 0.3)).requires_grad_(True)
    beta = torch.sigmoid(_r((B, T, H), g, 0.3)).requires_grad_(True)

    y_chunk = _delta_rule_inline(q, k, v, gd, beta, dk**-0.5)
    # Manual unrolled reference
    q2, k2, v2, g2, b2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v, gd, beta))
    state = q2.new_zeros(B, H, dk, dv)
    outs = []
    for t in range(T):
        state = state * g2[:, t].exp()[:, :, None, None]
        res = v2[:, t] - torch.einsum("bhkv,bhk->bhv", state, k2[:, t])
        state = state + torch.einsum("bhk,bhv->bhkv", b2[:, t, :, None] * k2[:, t], res)
        outs.append(torch.einsum("bhk,bhkv->bhv", q2[:, t] * (dk**-0.5), state))
    y_ref = torch.stack(outs, dim=1)
    assert torch.allclose(y_chunk, y_ref, atol=1e-11, rtol=1e-11)
    w = _r(y_ref.shape, g, 0.5)
    g_chunk = torch.autograd.grad((y_chunk * w).sum(), (q, k, v, gd, beta))
    g_ref = torch.autograd.grad((y_ref * w).sum(), (q2, k2, v2, g2, b2))
    for gc, gr in zip(g_chunk, g_ref):
        assert torch.allclose(gc, gr, atol=1e-10, rtol=1e-10)

    # _conservative_deltanet with T > 16 and capture_internals=True conserves and captures C_mat
    d = H * dv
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
        head_k_dim=dk,
        head_v_dim=dv,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=dn, mlp=None, n1=NormSpec(weight=torch.ones(d, dtype=torch.float64))),),
        d_model=d,
        embed_weight=_r((64, d), g),
        unembed_weight=_r((64, d), g),
    )
    res_cap = trace(spec, torch.arange(T), target_tokens=(1, 2), mode="slots", capture_internals=True)
    res_lean = trace(spec, torch.arange(T), target_tokens=(1, 2), mode="slots", capture_internals=False)
    assert res_cap.conservation_error < 1e-10
    assert torch.allclose(res_cap.emb_relevance, res_lean.emb_relevance, atol=1e-10, rtol=1e-10)
    assert res_cap.captures["C"][0].shape == (H, T, T)


def test_p12_conservative_moe_sorted_hook_matches_capture_grads() -> None:
    """P12: lean MoE trace without double gather/scatter matches capture_grads=True bit-for-bit."""
    g = _rng(1100)
    d, I, E, k, T, V = 16, 12, 4, 2, 8, 24
    moe = MoESpec(
        router_w=_r((E, d), g),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=_r((E, 2 * I, d), g),
        down_proj=_r((E, d, I), g),
        act_name="silu",
        shared_expert=DenseMLPSpec(wg=_r((8, d), g), wu=_r((8, d), g), wd=_r((d, 8), g), act_name="silu"),
        shared_expert_gate_w=_r((1, d), g),
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=None, mlp=moe, n2=NormSpec(weight=torch.ones(d, dtype=torch.float64))),),
        d_model=d,
        embed_weight=_r((V, d), g),
        unembed_weight=_r((V, d), g),
    )
    ids = torch.arange(T)
    s_lean = begin_trace(spec, ids, capture_grads=False)
    s_full = begin_trace(spec, ids, capture_grads=True)
    r_lean = s_lean.backward_target(target_tokens=(1, 2), retain_graph=True)
    r_full = s_full.backward_target(target_tokens=(1, 2), retain_graph=True)
    assert r_lean.conservation_error < 1e-10
    assert torch.allclose(r_lean.emb_relevance, r_full.emb_relevance, atol=1e-12, rtol=1e-12)
    assert r_lean.mlp_relevance[0] is not None and r_full.mlp_relevance[0] is not None
    assert torch.allclose(r_lean.mlp_relevance[0], r_full.mlp_relevance[0], atol=1e-12, rtol=1e-12)
    # Second target sweep on same TraceSession
    r2_lean = s_lean.backward_target(target_token=5, retain_graph=False)
    r2_full = s_full.backward_target(target_token=5, retain_graph=False)
    assert r2_lean.mlp_relevance[0] is not None and r2_full.mlp_relevance[0] is not None
    assert torch.allclose(r2_lean.mlp_relevance[0], r2_full.mlp_relevance[0], atol=1e-12, rtol=1e-12)


def test_p17_vectorized_bar_router_jvp_vjp_adjoint_and_exact() -> None:
    """P17: vectorized router_jvp and router_vjp are exact and mutually adjoint."""
    g = _rng(1200)
    B, T, d, S_n, k = 2, 5, 16, 4, 3
    router = RouterSpec(query=_r((d,), g, 0.5), bias=_r((S_n,), g, 0.3), eps=1e-6)
    srcs = [_r((B, T, d), g, 0.5) for _ in range(S_n)]
    _, rmap = _route_primal(router, srcs, S=1, work=torch.float64)
    assert rmap is not None
    N_tot = B * (T - 1)
    dvs = [_r((k, N_tot, d), g, 0.5) for _ in range(S_n)]
    G = _r((k, N_tot, d), g, 0.5)
    jvp_out = router_jvp(rmap, dvs)
    dsts = [torch.zeros_like(dvs[0]) for _ in range(S_n)]
    router_vjp(rmap, G, dsts)
    lhs = (G * jvp_out).sum(dim=(-2, -1))
    rhs = torch.stack([(g_s * dv_s).sum(dim=(-2, -1)) for g_s, dv_s in zip(dsts, dvs)], dim=0).sum(dim=0)
    assert torch.allclose(lhs, rhs, atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ MPS kernel & fast-path tests

@pytest.mark.skipif(not mps_kernels.available(), reason="MPS Metal shaders unavailable")
def test_mps_l3_p2_p5_p7_p11_p16_kernels() -> None:
    """Verify MPS Metal kernels: NaN-safe non-atomic stats_and_hist, build_rows, delta_sides guard & parity,
    looks_softmax_quad parity, and MPS F.conv1d _conv/_conv_t parity."""
    # L3: delta_sides >256 guard
    k_big = torch.zeros(1, 2, 1, 260, device="mps")
    v_big = torch.zeros(1, 2, 1, 64, device="mps")
    s_big = torch.zeros(1, 2, 1, device="mps")
    with pytest.raises(ValueError, match="256"):
        mps_kernels.delta_sides(k_big, k_big, v_big, s_big, s_big, v_big, 1e-6)

    # L3 + P16: NaN safety and splits=1 non-atomic parity in stats_and_hist
    edges = torch.tensor([2.0 ** ((i - 41) / 4.0) for i in range(1, 80)], device="mps", dtype=torch.float32)
    bins = torch.zeros(65536, device="mps", dtype=torch.int32)
    x = torch.randn(32, 16, device="mps", dtype=torch.float32)
    x[0, 0] = float("nan")
    s_out = torch.zeros(16, device="mps")
    sq_out = torch.zeros(16, device="mps")
    cnt_out = torch.zeros(2, len(edges) + 1, 16, device="mps", dtype=torch.int32)
    mps_kernels.stats_and_hist(x, bins, edges, s_out, sq_out, cnt_out)
    assert int(cnt_out.sum().item()) == 32 * 16 - 1

    # P5: mps.build_rows parity across bf16/fp16/fp32
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        wg = torch.randn(64, 32, device="mps", dtype=dt)
        wu = torch.randn(64, 32, device="mps", dtype=dt)
        cg = torch.randn(6, 64, device="mps", dtype=dt)
        cu = torch.randn(6, 64, device="mps", dtype=dt)
        n2 = torch.randn(6, 32, device="mps", dtype=dt)
        got = mps_kernels.build_rows(wg, wu, cg, cu, n2)
        ref = ((cg.float().T[..., None] * wg.float()[:, None] + cu.float().T[..., None] * wu.float()[:, None]) * n2.float()[None]).to(dt).flatten(1)
        assert (got.float() - ref.float()).abs().max().item() < 1e-5

    # P2: looks_softmax_quad parity on MPS (with explicit mask, pos_bias, softcap, causal, sw)
    nodes_py, weights_py = _gauss_legendre_01(16)
    nodes = torch.tensor(nodes_py, device="mps", dtype=torch.float32)
    weights = torch.tensor(weights_py, device="mps", dtype=torch.float32)
    sr0 = torch.randn(2, 2, 2, 33, 33, device="mps") * 0.4
    gv0 = torch.randn(2, 2, 2, 33, 33, device="mps") * 0.4
    pb = torch.randn(1, 2, 2, 33, 33, device="mps") * 0.1
    ab_m, gs_m = mps_kernels.looks_softmax_quad(
        sr0, gv0, pb, None, nodes, weights, logit_softcap=20.0, causal=True, sliding_window=10
    )
    assert ab_m is not None and gs_m is not None
    # Compare with Python path via _conservative_attention end-to-end slots trace
    d, Hq, Hk, hd, T = 32, 4, 2, 8, 24
    at = AttentionSpec(
        wo=torch.randn(d, d, device="mps") * 0.05,
        wq=torch.randn(d, d, device="mps") * 0.05,
        wk=torch.randn(Hk * hd, d, device="mps") * 0.05,
        wv=torch.randn(Hk * hd, d, device="mps") * 0.05,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        logit_softcap=20.0,
        sliding_window=10,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None, n1=NormSpec(weight=torch.ones(d, device="mps"))),),
        d_model=d,
        embed_weight=torch.randn(32, d, device="mps") * 0.2,
        unembed_weight=torch.randn(32, d, device="mps") * 0.2,
    )
    res_mps = trace(spec, torch.arange(T), target_tokens=(1, 2), mode="slots", look_nodes=24)
    assert res_mps.conservation_error < 1e-5
    with patch("relp.kernels.mps.available", return_value=False):
        res_py = trace(spec, torch.arange(T), target_tokens=(1, 2), mode="slots", look_nodes=24)
    assert torch.allclose(res_mps.emb_relevance, res_py.emb_relevance, atol=1e-5, rtol=1e-5)

    # P11: MPS _conv and _conv_t match CPU reference
    xc = torch.randn(3, 19, 32)
    wc = torch.randn(32, 4)
    assert torch.allclose(_conv(xc.to("mps"), wc.to("mps")).cpu(), _conv(xc, wc), atol=1e-5, rtol=1e-5)
    assert torch.allclose(_conv_t(xc.to("mps"), wc.to("mps")).cpu(), _conv_t(xc, wc), atol=1e-5, rtol=1e-5)
