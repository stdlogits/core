"""Regression tests for downstream contracts, forward-mode AD, and hook safety in relp."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import cast

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

from relp.adapters import probe_norm_kind
from relp.conservative import TraceSession, begin_trace, trace as conservative_trace
from relp.layers.compose import offload, resident
from relp.ops import (
    _grouped_mm_compatible,
    relp_act,
    relp_deltanet,
    relp_half,
    relp_moe,
    relp_silu,
    relp_swiglu,
)
from relp.rules import is_centred, relp_rules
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


def _rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _r(
    shape: tuple[int, ...],
    g: torch.Generator,
    scale: float = 0.25,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=dtype) * scale


def _assert_jvp_matches_reverse(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    v: torch.Tensor,
    g_out: torch.Tensor,
    *,
    atol: float = 1e-11,
    rtol: float = 1e-11,
    check_jacfwd: bool = False,
) -> None:
    """Verify fwAD (requires_grad False/True) and torch.func.jvp match reverse-mode RelP adjoint."""
    # Reverse-mode reference: <g_out, J v> == <J^T g_out, v>
    x_rev = x.detach().clone().requires_grad_(True)
    y_rev = fn(x_rev)
    (gx_rev,) = torch.autograd.grad(y_rev, x_rev, g_out)
    ref_dot = (gx_rev * v).sum()

    # 1. fwAD.dual_level() with requires_grad=False and requires_grad=True
    for req_grad in (False, True):
        x_in = x.detach().clone().requires_grad_(req_grad)
        with fwAD.dual_level():
            dx = fwAD.make_dual(x_in, v)
            dy = fn(dx)
            primal, tangent = fwAD.unpack_dual(dy)
        assert tangent is not None, f"fwAD tangent was None (requires_grad={req_grad})"
        assert torch.allclose(primal, y_rev.detach(), atol=atol, rtol=rtol)
        fwd_dot = (g_out * tangent).sum()
        assert torch.allclose(fwd_dot, ref_dot, atol=atol, rtol=rtol), (
            f"fwAD (requires_grad={req_grad}) mismatch: {fwd_dot.item()} vs {ref_dot.item()}"
        )

    # 2. torch.func.jvp with requires_grad=False and requires_grad=True
    for req_grad in (False, True):
        x_in = x.detach().clone().requires_grad_(req_grad)
        primal, tangent = cast(tuple[torch.Tensor, torch.Tensor], torch.func.jvp(fn, (x_in,), (v,)))
        assert torch.allclose(primal, y_rev.detach(), atol=atol, rtol=rtol)
        fwd_dot = (g_out * tangent).sum()
        assert torch.allclose(fwd_dot, ref_dot, atol=atol, rtol=rtol), (
            f"torch.func.jvp (requires_grad={req_grad}) mismatch: {fwd_dot.item()} vs {ref_dot.item()}"
        )

    # 3. Optional torch.func.jacfwd check
    if check_jacfwd:
        jac = torch.func.jacfwd(fn)(x.detach())
        flat_jvp = jac.reshape(y_rev.numel(), x.numel()) @ v.reshape(-1)
        fwd_dot = (g_out.reshape(-1) * flat_jvp).sum()
        assert torch.allclose(fwd_dot, ref_dot, atol=atol, rtol=rtol)


# ------------------------------------------------------------------ Fix 1: conservative retain_grad & _zero_grads


def _make_stack_spec(seed: int, *, bar: bool) -> StackSpec:
    g = _rng(seed)
    V, d, H, hd, I = 16, 8, 2, 4, 12

    def _blk(idx: int) -> BlockSpec:
        at = AttentionSpec(
            wo=_r((d, d), g),
            wq=_r((d, d), g),
            wk=_r((d, d), g),
            wv=_r((d, d), g),
            n_heads=H,
            n_kv_heads=H,
            head_dim=hd,
            scaling=hd**-0.5,
        )
        mlp = DenseMLPSpec(wg=_r((I, d), g), wu=_r((I, d), g), wd=_r((d, I), g))
        if bar:
            return BlockSpec(
                layer_idx=idx,
                mixer=at,
                mlp=mlp,
                n1=NormSpec(weight=_r((d,), g, 0.2) + 1.0),
                n2=NormSpec(weight=_r((d,), g, 0.2) + 1.0),
                attn_router=RouterSpec(query=_r((d,), g), bias=_r((idx + 2,), g, 0.1)[: (1 if idx == 0 else 2)]),
                mlp_router=RouterSpec(query=_r((d,), g), bias=_r((2,), g, 0.1)),
                opens_cell=(idx == 0),
                closes_cell=(idx == 0),
            )
        return BlockSpec(
            layer_idx=idx,
            mixer=at,
            mlp=mlp,
            n1=NormSpec(weight=_r((d,), g, 0.2) + 1.0),
            n2=NormSpec(weight=_r((d,), g, 0.2) + 1.0),
        )

    blocks = (_blk(0), _blk(1))
    if bar:
        # Block 0 opens & closes cell -> bank grows to [h0, cell0]; block 1 starts new cell -> attn_router sees 2 srcs,
        # mlp_router sees 3 srcs ([h0, cell0, partial]), readout_router sees 3 srcs.
        blocks = (
            BlockSpec(
                layer_idx=0,
                mixer=blocks[0].mixer,
                mlp=blocks[0].mlp,
                n1=blocks[0].n1,
                n2=blocks[0].n2,
                attn_router=RouterSpec(query=_r((d,), g), bias=_r((1,), g, 0.1)),
                mlp_router=RouterSpec(query=_r((d,), g), bias=_r((2,), g, 0.1)),
                opens_cell=True,
                closes_cell=True,
            ),
            BlockSpec(
                layer_idx=1,
                mixer=blocks[1].mixer,
                mlp=blocks[1].mlp,
                n1=blocks[1].n1,
                n2=blocks[1].n2,
                attn_router=RouterSpec(query=_r((d,), g), bias=_r((2,), g, 0.1)),
                mlp_router=RouterSpec(query=_r((d,), g), bias=_r((3,), g, 0.1)),
                opens_cell=False,
                closes_cell=False,
            ),
        )
    return StackSpec(
        blocks=blocks,
        d_model=d,
        embed_weight=_r((V, d), g),
        final_norm=NormSpec(weight=_r((d,), g, 0.2) + 1.0),
        unembed_weight=_r((V, d), g),
        readout_router=RouterSpec(query=_r((d,), g), bias=_r((3,), g, 0.1)) if bar else None,
    )


@pytest.mark.parametrize("bar", [False, True])
@pytest.mark.parametrize("flag", ["capture_internals", "capture_grads"])
def test_begin_trace_retain_grad_manual_backward_and_zero_grads(bar: bool, flag: str) -> None:
    """begin_trace with capture_internals/capture_grads retains grad on all resid_cuts, h_pre_final, hf; _zero_grads clears them."""
    spec = _make_stack_spec(401 + int(bar) * 10, bar=bar)
    ids = torch.tensor([1, 3, 5, 7, 2])
    kwargs = {flag: True}
    session = begin_trace(spec, ids, mode="freeze_routing", **kwargs)

    # 2 layers + final cut = 3 cuts
    assert len(session.resid_cuts) == 3
    for cut in session.resid_cuts:
        assert len(cut) >= 1
        for t in cut:
            assert t.retains_grad
    assert session.h_pre_final.retains_grad
    assert session.hf.retains_grad

    # Manual backward populates every cut tensor's .grad without warnings
    w0 = spec.unembed_weight[4].detach()  # type: ignore[index]
    w1 = spec.unembed_weight[9].detach()  # type: ignore[index]
    target0 = (session.hf[:, -1, :] * w0).sum()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        target0.backward(retain_graph=True)
        for cut in session.resid_cuts:
            cut_rel = 0.0
            for t in cut:
                assert t.grad is not None
                cut_rel += float((t.detach() * t.grad).sum().item())
            assert abs(cut_rel - float(target0.item())) < 1e-11
        assert session.h_pre_final.grad is not None
        assert session.hf.grad is not None
    assert not any("non-leaf" in str(w.message) for w in caught)

    # _zero_grads clears all cut grads, h_pre_final.grad, hf.grad cleanly
    session._zero_grads()
    assert session.emb.grad is None
    assert session.h_pre_final.grad is None
    assert session.hf.grad is None
    for cut in session.resid_cuts:
        for t in cut:
            assert t.grad is None

    # Second manual backward yields exact fresh gradients (not accumulated from first)
    target1 = (session.hf[:, -1, :] * w1).sum()
    target1.backward(retain_graph=True)
    for cut in session.resid_cuts:
        cut_rel = sum(float((t.detach() * t.grad).sum().item()) for t in cut if t.grad is not None)
        assert abs(cut_rel - float(target1.item())) < 1e-11

    # Repeated session.backward_target calls match fresh single-shot traces
    res_a = session.backward_target(target_token=4, retain_graph=True)
    res_b = session.backward_target(target_token=9, retain_graph=False)
    fresh_b = begin_trace(spec, ids, mode="freeze_routing", **kwargs).backward_target(
        target_token=9, retain_graph=False
    )
    assert torch.allclose(res_b.layer_resid_relevance, fresh_b.layer_resid_relevance, atol=1e-12, rtol=1e-12)
    assert res_a.conservation_error < 1e-11 and res_b.conservation_error < 1e-11


def test_zero_grads_clears_resid_cuts_even_when_resid_hook_rels_present() -> None:
    """TraceSession._zero_grads always clears retaining resid_cuts tensors regardless of _resid_hook_rels."""
    spec = _make_stack_spec(405, bar=False)
    ids = torch.tensor([1, 2, 3, 4])
    session = begin_trace(spec, ids, mode="freeze_routing", capture_grads=True)
    # Simulate a session that has BOTH _resid_hook_rels and retaining resid_cuts
    hook_rels: list[torch.Tensor | None] = [None for _ in session.resid_cuts]
    session._resid_hook_rels = hook_rels
    assert isinstance(session, TraceSession)

    w0 = spec.unembed_weight[2].detach()  # type: ignore[index]
    ((session.hf[:, -1, :] * w0).sum()).backward(retain_graph=True)
    assert all(t.grad is not None for cut in session.resid_cuts for t in cut)

    session._zero_grads()
    assert all(t.grad is None for cut in session.resid_cuts for t in cut)
    assert session.h_pre_final.grad is None
    assert session.hf.grad is None

    # Lean path stays hook-only with no retained grads
    lean = begin_trace(spec, ids, mode="freeze_routing", capture_grads=False, capture_internals=False)
    assert lean.resid_cuts == []
    assert not lean.h_pre_final.retains_grad
    assert not lean.hf.retains_grad


# ------------------------------------------------------------------ Fix 2: forward-mode AD in ops.py & rules.py


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh", "relu"])
def test_forward_ad_relp_act_and_silu(act: str) -> None:
    g = _rng(410)
    x = _r((2, 5, 8), g, scale=1.2)
    v = _r((2, 5, 8), g, scale=0.7)
    g_out = _r((2, 5, 8), g, scale=0.6)
    fn = (lambda z: relp_silu(z, rules="relp")) if act == "silu" else (lambda z: relp_act(z, act, rules="relp"))
    _assert_jvp_matches_reverse(fn, x, v, g_out, check_jacfwd=True)


@pytest.mark.parametrize("betas", [(0.5, 0.5), (0.5, 1.0)])
def test_forward_ad_relp_half(betas: tuple[float, float]) -> None:
    g = _rng(411)
    x = _r((2, 4, 12), g, scale=0.8)
    v = _r((2, 4, 12), g, scale=0.5)
    g_out = _r((2, 4, 6), g, scale=0.5)
    ba, bb = betas

    def fn(z: torch.Tensor) -> torch.Tensor:
        a, b = z.chunk(2, dim=-1)
        return relp_half(a, b, beta_a=ba, beta_b=bb, rules="relp")

    _assert_jvp_matches_reverse(fn, x, v, g_out, check_jacfwd=True)


@pytest.mark.parametrize("gated", [True, False])
def test_forward_ad_relp_swiglu(gated: bool) -> None:
    g = _rng(412 + int(gated))
    d, I = 8, 12
    spec = DenseMLPSpec(
        wg=_r((I, d), g),
        wu=_r((I, d), g) if gated else None,
        wd=_r((d, I), g),
        bg=_r((I,), g, 0.1),
        bu=_r((I,), g, 0.1) if gated else None,
        bd=_r((d,), g, 0.1),
        act_name="silu" if gated else "gelu_tanh",
    )
    x = _r((2, 4, d), g, scale=0.6)
    v = _r((2, 4, d), g, scale=0.5)
    g_out = _r((2, 4, d), g, scale=0.5)
    _assert_jvp_matches_reverse(lambda z: relp_swiglu(z, spec, rules="relp"), x, v, g_out, check_jacfwd=True)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_forward_ad_relp_moe(dtype: torch.dtype) -> None:
    """relp_moe supports fwAD & torch.func.jvp for both fp64 and fp32 (grouped_mm-compatible) shapes."""
    g = _rng(414 + (1 if dtype == torch.float32 else 0))
    B, T, D, I, E, k = 2, 4, 16, 16, 4, 2
    spec = MoESpec(
        router_w=_r((E, D), g, dtype=dtype),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=_r((E, 2 * I, D), g, dtype=dtype),
        down_proj=_r((E, D, I), g, dtype=dtype),
        shared_expert=DenseMLPSpec(
            wg=_r((8, D), g, dtype=dtype),
            wu=_r((8, D), g, dtype=dtype),
            wd=_r((D, 8), g, dtype=dtype),
        ),
        shared_expert_gate_w=_r((1, D), g, dtype=dtype),
    )
    x = _r((B, T, D), g, scale=0.5, dtype=dtype)
    v = _r((B, T, D), g, scale=0.4, dtype=dtype)
    g_out = _r((B, T, D), g, scale=0.4, dtype=dtype)
    if dtype == torch.float32:
        # Ensure we actually exercise the grouped_mm-eligible shapes on CPU/MPS
        assert _grouped_mm_compatible(x.reshape(-1, D), spec.gate_up_proj, spec.down_proj)
    tol = 1e-4 if dtype == torch.float32 else 1e-11
    _assert_jvp_matches_reverse(lambda z: relp_moe(z, spec, rules="relp"), x, v, g_out, atol=tol, rtol=tol)


def test_forward_ad_relp_deltanet_t20() -> None:
    """relp_deltanet with T=20 (> _DELTA_CHUNK_THRESHOLD=16) computes exact RelP JVP under fwAD, jvp, and jacfwd."""
    g = _rng(416)
    B, T = 1, 20
    hk, hv, dk, dv = 2, 2, 4, 4
    d = hv * dv
    conv_dim = 2 * hk * dk + hv * dv
    spec = DeltaNetSpec(
        w_qkv=_r((conv_dim, d), g),
        w_z=_r((hv * dv, d), g),
        w_a=_r((hv, d), g),
        w_b=_r((hv, d), g),
        w_out=_r((d, hv * dv), g),
        conv_w=_r((conv_dim, 4), g),
        A_log=_r((hv,), g, 0.3),
        dt_bias=_r((hv,), g, 0.3),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=_r((dv,), g, 0.2) + 1.0),
    )
    x = _r((B, T, d), g, scale=0.4)
    v = _r((B, T, d), g, scale=0.3)
    g_out = _r((B, T, d), g, scale=0.3)
    _assert_jvp_matches_reverse(lambda z: relp_deltanet(z, spec, rules="relp"), x, v, g_out, check_jacfwd=True)


class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.promote_types(x.dtype, torch.float32))
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * r * self.weight.to(xf.dtype)).to(x.dtype)


class _TinyDeltaNet(nn.Module):
    def __init__(self, d: int, h: int, dh: int, g: torch.Generator) -> None:
        super().__init__()
        self.num_k_heads = h
        self.num_v_heads = h
        self.head_k_dim = dh
        self.head_v_dim = dh
        self.eps = 1e-6
        self.activation = "silu"
        conv_dim = 3 * h * dh
        self.in_proj_qkv = nn.Linear(d, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, h * dh, bias=False)
        self.in_proj_b = nn.Linear(d, h, bias=False)
        self.in_proj_a = nn.Linear(d, h, bias=False)
        self.out_proj = nn.Linear(h * dh, d, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, bias=False)
        self.A_log = nn.Parameter(_r((h,), g, 0.3, dtype=torch.float32))
        self.dt_bias = nn.Parameter(_r((h,), g, 0.3, dtype=torch.float32))
        self.norm = _TinyRMSNorm(dh)
        with torch.no_grad():
            for p in (
                self.in_proj_qkv.weight,
                self.in_proj_z.weight,
                self.in_proj_b.weight,
                self.in_proj_a.weight,
                self.out_proj.weight,
                self.conv1d.weight,
            ):
                p.copy_(_r(tuple(p.shape), g, 0.25, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Always called under relp_rules")


class _TinyMoEGate(nn.Module):
    def __init__(self, d: int, E: int, k: int, g: torch.Generator) -> None:
        super().__init__()
        self.weight = nn.Parameter(_r((E, d), g, 0.3, dtype=torch.float32))
        self.top_k = k

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(x, self.weight)
        probs = torch.softmax(logits, dim=-1)
        w, idx = torch.topk(probs, k=self.top_k, dim=-1)
        w = w / w.sum(dim=-1, keepdim=True)
        return logits, w, idx


class _TinyMoEExperts(nn.Module):
    def __init__(self, E: int, d: int, I: int, g: torch.Generator) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(_r((E, 2 * I, d), g, 0.25, dtype=torch.float32))
        self.down_proj = nn.Parameter(_r((E, d, I), g, 0.25, dtype=torch.float32))
        self.act_fn = nn.SiLU()


class _TinyMoE(nn.Module):
    def __init__(self, d: int, I: int, E: int, k: int, g: torch.Generator) -> None:
        super().__init__()
        self.gate = _TinyMoEGate(d, E, k, g)
        self.experts = _TinyMoEExperts(E, d, I, g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Always called under relp_rules")


class _TinyDeltaMoELayer(nn.Module):
    def __init__(self, d: int, h: int, dh: int, I: int, E: int, k: int, g: torch.Generator) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d)
        self.linear_attn = _TinyDeltaNet(d, h, dh, g)
        self.post_attention_layernorm = _TinyRMSNorm(d)
        self.mlp = _TinyMoE(d, I, E, k, g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.linear_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyDeltaMoEModel(nn.Module):
    def __init__(self, d: int, h: int, dh: int, I: int, E: int, k: int, g: torch.Generator) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyDeltaMoELayer(d, h, dh, I, E, k, g)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_forward_ad_relp_rules_deltanet_t20_and_moe_patch(dtype: torch.dtype) -> None:
    """relp_rules (_delta_rule_inline with T=20 and _moe_patch) matches reverse-mode RelP JVP under fwAD and jvp."""
    g = _rng(420 + (1 if dtype == torch.float32 else 0))
    B, T, d, h, dh, I, E, k = 1, 20, 16, 2, 8, 16, 4, 2
    model = _TinyDeltaMoEModel(d, h, dh, I, E, k, g).to(dtype=dtype)
    x = _r((B, T, d), g, scale=0.4, dtype=dtype)
    v = _r((B, T, d), g, scale=0.3, dtype=dtype)
    g_out = _r((B, T, d), g, scale=0.3, dtype=dtype)
    tol = 1e-4 if dtype == torch.float32 else 1e-11
    with relp_rules(model, rules="relp"):
        _assert_jvp_matches_reverse(model, x, v, g_out, atol=tol, rtol=tol)


# ------------------------------------------------------------------ Fix 3: probe_norm_kind hook safety on composites


def test_is_centred_composite_module_never_fires_child_hooks() -> None:
    """is_centred / probe_norm_kind returns False / (False, 0.0) on composite modules without calling child hooks."""
    hook_calls: list[str] = []

    class _CompositeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(8)
            self.lin = nn.Linear(8, 8)
            self.weight = nn.Parameter(torch.ones(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(self.norm(x))

    blk = _CompositeBlock()
    handles = [
        blk.norm.register_forward_pre_hook(lambda _m, _inp: hook_calls.append("norm_pre")),
        blk.norm.register_forward_hook(lambda _m, _inp, _out: hook_calls.append("norm_post")),
        blk.lin.register_forward_pre_hook(lambda _m, _inp: hook_calls.append("lin_pre")),
        blk.lin.register_forward_hook(lambda _m, _inp, _out: hook_calls.append("lin_post")),
        blk.register_forward_pre_hook(lambda _m, _inp: hook_calls.append("blk_pre")),
        blk.register_forward_hook(lambda _m, _inp, _out: hook_calls.append("blk_post")),
    ]
    try:
        assert probe_norm_kind(blk) == (False, 0.0)
        assert is_centred(blk) is False
        assert hook_calls == []
    finally:
        for h in handles:
            h.remove()


# ------------------------------------------------------------------ Final surgical regression fixes


class _CountingRMSNorm(_TinyRMSNorm):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__(d, eps=eps)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return super().forward(x)


class _TinyLlamaAttn(nn.Module):
    def __init__(self, d: int, h: int, dh: int, g: torch.Generator) -> None:
        super().__init__()
        self.head_dim = dh
        self.num_heads = h
        self.q_proj = nn.Linear(d, h * dh, bias=False)
        self.k_proj = nn.Linear(d, h * dh, bias=False)
        self.v_proj = nn.Linear(d, h * dh, bias=False)
        self.o_proj = nn.Linear(h * dh, d, bias=False)
        with torch.no_grad():
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                proj.weight.copy_(_r(tuple(proj.weight.shape), g, 0.25, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim**-0.5)
        w = torch.softmax(scores, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out)


class _TinyLlamaMLP(nn.Module):
    def __init__(self, d: int, I: int, g: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, I, bias=False)
        self.up_proj = nn.Linear(d, I, bias=False)
        self.down_proj = nn.Linear(I, d, bias=False)
        self.act_fn = nn.SiLU()
        with torch.no_grad():
            for proj in (self.gate_proj, self.up_proj, self.down_proj):
                proj.weight.copy_(_r(tuple(proj.weight.shape), g, 0.25, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyLlamaLayer(nn.Module):
    def __init__(self, d: int, h: int, dh: int, I: int, g: torch.Generator) -> None:
        super().__init__()
        self.input_layernorm = _CountingRMSNorm(d)
        self.self_attn = _TinyLlamaAttn(d, h, dh, g)
        self.post_attention_layernorm = _CountingRMSNorm(d)
        self.mlp = _TinyLlamaMLP(d, I, g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyLlamaModel(nn.Module):
    def __init__(self, d: int, h: int, dh: int, I: int, g: torch.Generator, *, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_norm: nn.Module = _CountingRMSNorm(d)
        self.layers = nn.ModuleList([_TinyLlamaLayer(d, h, dh, I, g) for _ in range(n_layers)])
        self.norm: nn.Module = _CountingRMSNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed_norm(x)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


def _snapshot_module_tree(
    model: nn.Module,
) -> tuple[list[str], list[tuple[str, type]], dict[str, dict[str, nn.Module | None]]]:
    sd_keys = list(model.state_dict().keys())
    named = [(name, type(m)) for name, m in model.named_modules()]
    submods = {name: dict(m._modules) for name, m in model.named_modules()}
    return sd_keys, named, submods


def test_relp_rules_module_hygiene_exception_and_duplicate_norms() -> None:
    """relp_rules never leaks _modules/state_dict on normal or error exit and handles shared norms cleanly."""
    g = _rng(430)
    model = _TinyLlamaModel(d=8, h=2, dh=4, I=12, g=g, n_layers=2)
    orig_sd_keys, orig_named, orig_submods = _snapshot_module_tree(model)
    x = _r((1, 4, 8), g, scale=0.4, dtype=torch.float32).requires_grad_(True)

    # 1. Normal exit (also verify zero _modules leakage inside context and single _scores_norm_patch primal call)
    with relp_rules(model, rules="relp", patch_final_norm=True):
        assert _snapshot_module_tree(model) == (orig_sd_keys, orig_named, orig_submods)
        for layer in model.layers:
            cast(_TinyLlamaLayer, layer).input_layernorm.calls = 0
        y = model(x)
        y.sum().backward()
        for layer in model.layers:
            assert cast(_TinyLlamaLayer, layer).input_layernorm.calls == 1
    assert _snapshot_module_tree(model) == (orig_sd_keys, orig_named, orig_submods)
    for mod in model.modules():
        for leaked in ("forward", "_rules_orig_forward", "_scores_norm", "_scores_in", "_returns_tuple"):
            assert leaked not in mod.__dict__

    # 2. Exception exit inside context body
    with pytest.raises(RuntimeError, match="boom"):
        with relp_rules(model, rules="relp", patch_final_norm=True):
            _ = model(x.detach())
            raise RuntimeError("boom")
    assert _snapshot_module_tree(model) == (orig_sd_keys, orig_named, orig_submods)
    for mod in model.modules():
        for leaked in ("forward", "_rules_orig_forward", "_scores_norm", "_scores_in", "_returns_tuple"):
            assert leaked not in mod.__dict__

    # 3. Pre-try validation failure (instance-level forward on layer 1) must not mutate layer 0
    l1_mlp = cast(_TinyLlamaLayer, model.layers[1]).mlp
    l1_mlp.__dict__["forward"] = l1_mlp.forward
    try:
        with pytest.raises(ValueError, match="already has an instance-level forward"):
            with relp_rules(model, rules="relp", patch_final_norm=True):
                pass
        assert _snapshot_module_tree(model) == (orig_sd_keys, orig_named, orig_submods)
        l0_attn = cast(_TinyLlamaLayer, model.layers[0]).self_attn
        assert "_scores_norm" not in l0_attn.q_proj.__dict__
        assert "_scores_norm" not in l0_attn.q_proj._modules
    finally:
        l1_mlp.__dict__.pop("forward", None)

    # 4. Duplicate norm: embed_norm is final_norm (and also embed_norm is layer0.input_layernorm)
    model.embed_norm = model.norm
    dup_snap = _snapshot_module_tree(model)
    with relp_rules(model, rules="relp", patch_final_norm=True):
        out_dup = model(x.detach().requires_grad_(True))
        out_dup.sum().backward()
    assert _snapshot_module_tree(model) == dup_snap

    model.embed_norm = cast(_TinyLlamaLayer, model.layers[0]).input_layernorm
    shared_l0_snap = _snapshot_module_tree(model)
    with relp_rules(model, rules="relp", patch_final_norm=True):
        out_shared = model(x.detach().requires_grad_(True))
        out_shared.sum().backward()
    assert _snapshot_module_tree(model) == shared_l0_snap


def test_forward_ad_relp_moe_bf16_16b_aligned_weights() -> None:
    """ops.relp_moe on BF16 16B-aligned weights matches fwAD.dual_level() and torch.func.jvp to <1e-5."""
    g = _rng(431)
    B, T, D, I, E, k = 2, 4, 16, 16, 4, 2
    spec = MoESpec(
        router_w=_r((E, D), g, dtype=torch.bfloat16),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=_r((E, 2 * I, D), g, dtype=torch.bfloat16),
        down_proj=_r((E, D, I), g, dtype=torch.bfloat16),
        shared_expert=DenseMLPSpec(
            wg=_r((8, D), g, dtype=torch.bfloat16),
            wu=_r((8, D), g, dtype=torch.bfloat16),
            wd=_r((D, 8), g, dtype=torch.bfloat16),
        ),
        shared_expert_gate_w=_r((1, D), g, dtype=torch.bfloat16),
    )
    x = _r((B, T, D), g, scale=0.5, dtype=torch.float32)
    v = _r((B, T, D), g, scale=0.4, dtype=torch.float32)
    g_out = _r((B, T, D), g, scale=0.4, dtype=torch.float32)
    assert _grouped_mm_compatible(x.reshape(-1, D), spec.gate_up_proj, spec.down_proj)
    _assert_jvp_matches_reverse(lambda z: relp_moe(z, spec, rules="relp"), x, v, g_out, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_offload_mps_model_moves_offloaded_layers_to_cpu() -> None:
    """offload() on an MPS-resident model moves layers >= keep to CPU host RAM and streams them back."""
    g = _rng(432)
    model = _TinyLlamaModel(d=8, h=2, dh=4, I=12, g=g, n_layers=2).to("mps")
    assert all(p.device.type == "mps" for p in model.parameters())

    offload(model, "mps", keep=1)
    assert all(p.device.type == "mps" for p in model.layers[0].parameters())
    assert all(p.device.type == "cpu" for p in model.layers[1].parameters())
    assert all(p.device.type == "mps" for p in model.norm.parameters())
    offload_state = getattr(model, "_offload")
    assert all(h.device.type == "cpu" for _, h in offload_state.host[1])

    resident(model, 1)
    assert all(p.device.type == "mps" for p in model.layers[1].parameters())


@pytest.mark.parametrize("with_shared", [False, True])
def test_conservative_moe_empty_seq_capture_grads_parity(with_shared: bool) -> None:
    """T == 0 (and B == 0) MoE conservative tracing matches capture_grads=True and capture_grads=False shapes."""
    g = _rng(433 + int(with_shared))
    D, I, E, k = 8, 6, 4, 2
    sh = (
        DenseMLPSpec(
            wg=_r((4, D), g, dtype=torch.float32),
            wu=_r((4, D), g, dtype=torch.float32),
            wd=_r((D, 4), g, dtype=torch.float32),
        )
        if with_shared
        else None
    )
    moe = MoESpec(
        router_w=_r((E, D), g, dtype=torch.float32),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=_r((E, 2 * I, D), g, dtype=torch.float32),
        down_proj=_r((E, D, I), g, dtype=torch.float32),
        shared_expert=sh,
        shared_expert_gate_w=_r((1, D), g, dtype=torch.float32) if with_shared else None,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=None, mlp=moe, n2=NormSpec(weight=torch.ones(D))),),
        d_model=D,
        final_norm=NormSpec(weight=torch.ones(D)),
    )
    expected_w = k * I + (4 if with_shared else 0)

    # T == 0 via begin_trace + backward (including repeated backward with retain_graph=True)
    x_t0 = torch.empty(2, 0, D, dtype=torch.float32)
    sess_true = begin_trace(spec, x_t0, is_embeds=True, capture_grads=True)
    sess_false = begin_trace(spec, x_t0, is_embeds=True, capture_grads=False)
    for retain in (True, False):
        res_true = sess_true.backward(sess_true.hf.sum(), retain_graph=retain)
        res_false = sess_false.backward(sess_false.hf.sum(), retain_graph=retain)
        assert res_true.mlp_relevance[0] is not None
        assert res_false.mlp_relevance[0] is not None
        assert res_false.mlp_relevance[0].shape == res_true.mlp_relevance[0].shape == (2, 0, expected_w)
        assert res_false.emb_relevance.shape == res_true.emb_relevance.shape == (2, 0)
        assert res_false.layer_resid_relevance.shape == res_true.layer_resid_relevance.shape == (2, 2, 0)

    # B == 0 via conservative.trace
    x_b0 = torch.empty(0, 3, D, dtype=torch.float32)
    tvec = torch.ones(D, dtype=torch.float32)
    tr_true = conservative_trace(spec, x_b0, target_vec=tvec, is_embeds=True, capture_grads=True)
    tr_false = conservative_trace(spec, x_b0, target_vec=tvec, is_embeds=True, capture_grads=False)
    assert tr_true.mlp_relevance[0] is not None
    assert tr_false.mlp_relevance[0] is not None
    assert tr_false.mlp_relevance[0].shape == tr_true.mlp_relevance[0].shape == (0, 3, expected_w)


def test_relp_attention_3d_mask_when_hq_equals_hk() -> None:
    """relp_attention broadcasts 3D [B, T, T] masks identically to [B, 1, T, T] when Hq == Hk."""
    from relp.ops import relp_attention
    from relp.spec import AttentionSpec

    torch.manual_seed(77)
    d, H, hd, T = 8, 2, 4, 5
    spec = AttentionSpec(
        wq=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wk=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wv=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
    )
    for B in (2, 3):  # B == H (silent corruption case) and B != H (crash case)
        x = torch.randn(B, T, d, dtype=torch.float64)
        tril = torch.tril(torch.ones(T, T, dtype=torch.bool))
        m3 = tril.unsqueeze(0).expand(B, T, T).clone()
        m3[1, 1:, 0] = False
        y3 = relp_attention(x, spec, mask=m3)
        y4 = relp_attention(x, spec, mask=m3[:, None])
        assert torch.allclose(y3, y4, atol=1e-12, rtol=1e-12)


def test_probe_norm_kind_inside_relp_rules_parameterless_layer() -> None:
    """probe_norm_kind calls _rules_orig_forward when patched, avoiding recursion / _scores_in clobber."""
    from relp.adapters import probe_norm_kind

    class _CustomRMSNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.register_buffer("weight", torch.ones(d))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = cast(torch.Tensor, self.weight)
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    class _BufLinear(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.register_buffer("weight", torch.eye(d))
            self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, cast(torch.Tensor, self.weight))

    class _ParamlessAttn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.num_heads = 2
            self.head_dim = d // 2
            self.q_proj = _BufLinear(d)
            self.k_proj = _BufLinear(d)
            self.v_proj = _BufLinear(d)
            self.o_proj = _BufLinear(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            return self.o_proj(q + k + v)

    class _ParamlessLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.input_layernorm = _CustomRMSNorm(d)
            self.self_attn = _ParamlessAttn(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.self_attn(self.input_layernorm(x))

    class _ParamlessModel(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_ParamlessLayer(d)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layers[0](x)

    m = _ParamlessModel(8)
    x = torch.randn(1, 5, 8)
    layer0 = cast(_ParamlessLayer, m.layers[0])
    with relp_rules(m):
        # Probing even on a freshly constructed uncached patched norm must not recurse or clobber _scores_in.
        assert probe_norm_kind(layer0.input_layernorm) == (False, 0.0)
        y = m(x)
        assert y.shape == (1, 5, 8)

