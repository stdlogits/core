"""Regression and parity tests for Round 3 polish fixes in relp."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from relp.kernels import cuda as cuda_kernels
from relp.layers import linearize, stack_jvp, stack_vjp
from relp.ops import relp_forward_spec
from relp.rules import relp_rules
from relp.spec import AttentionSpec, BlockSpec, DeltaNetSpec, NormSpec, StackSpec


def _rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _r(
    shape: tuple[int, ...],
    g: torch.Generator,
    scale: float = 0.25,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=dtype) * scale


# ------------------------------------------------------------------ Fix 1: attention.py reshape for B>1, S>0, rules="relp"


@pytest.mark.parametrize("variant", ["gate_in_q_no_qnorm", "gate_in_q_with_qnorm", "interleaved_wqkv"])
def test_r3_1_attention_primal_batched_skip_first_relp_rmsnorm(variant: str) -> None:
    """B>1, skip_first>0, rules='relp' on bias-free RMSNorm models works with gate_in_q and interleaved wqkv."""
    g = _rng(301)
    B, T, S = 2, 6, 2
    N = T - S
    d, H, hd = 16, 4, 4

    if variant == "interleaved_wqkv":
        at = AttentionSpec(
            wo=_r((d, d), g),
            wqkv=_r((3 * d, d), g),
            wqkv_layout="interleaved",
            n_heads=H,
            n_kv_heads=H,
            head_dim=hd,
            scaling=hd**-0.5,
        )
    else:
        q_norm = NormSpec(weight=torch.ones(hd, dtype=torch.float64)) if variant == "gate_in_q_with_qnorm" else None
        at = AttentionSpec(
            wo=_r((d, d), g),
            wq=_r((2 * d, d), g),
            wk=_r((d, d), g),
            wv=_r((d, d), g),
            n_heads=H,
            n_kv_heads=H,
            head_dim=hd,
            scaling=hd**-0.5,
            gate_in_q=True,
            q_norm=q_norm,
        )

    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=at, mlp=None, n1=NormSpec(weight=torch.ones(d, dtype=torch.float64))),),
        d_model=d,
    )
    x = _r((B, T, d), g, scale=0.4)
    maps = linearize(spec, x, skip_first=S, drop_last=False, rules="relp")

    k_dir = 3
    U = _r((k_dir, B * N, d), g, scale=0.3)
    G = _r((k_dir, B * N, d), g, scale=0.3)
    jvp_out = stack_jvp(maps, U)
    vjp_out = stack_vjp(maps, G)

    # Adjoint identity: <G, J U> == <J^T G, U>
    lhs = (G * jvp_out).sum(dim=(-2, -1))
    rhs = (vjp_out * U).sum(dim=(-2, -1))
    assert torch.allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

    # Exact parity against relp_forward_spec autograd VJP on the active suffix [:, S:]
    x_req = x.clone().requires_grad_(True)
    y = relp_forward_spec(spec, x_req, rules="relp")
    (gx,) = torch.autograd.grad(y[:, S:], x_req, G[0].view(B, N, d))
    assert torch.allclose(vjp_out[0], gx[:, S:].reshape(B * N, d), atol=1e-11, rtol=1e-11)


# ------------------------------------------------------------------ Fix 2: _delta_vjp rep=1/rep=2 and post-sum m.B


@pytest.mark.parametrize("rep", [1, 2])
@pytest.mark.parametrize("use_B", [False, True])
@pytest.mark.parametrize("B_doc", [1, 2])
def test_r3_2_delta_vjp_rep_and_bilinear_parity_cpu(rep: int, use_B: bool, B_doc: int) -> None:
    """_delta_vjp matches JVP adjoint and autograd for rep=1 & rep=2, with/without m.B, B_doc=1 & B_doc=2."""
    g = _rng(302 + rep * 17 + int(use_B) * 5 + B_doc)
    hk = 2
    hv = hk * rep
    dk, dv = 4, 4
    d = hv * dv
    T, S = 7, 2
    N = T - S
    conv_dim = 2 * hk * dk + hv * dv

    B_mat = _r((hk, dk, dk), g, scale=0.5) if use_B else None
    dn = DeltaNetSpec(
        w_qkv=_r((conv_dim, d), g),
        w_z=_r((hv * dv, d), g),
        w_a=_r((hv, d), g),
        w_b=_r((hv, d), g),
        w_out=_r((d, hv * dv), g),
        conv_w=_r((conv_dim, 4), g),
        A_log=_r((hv,), g, scale=0.3),
        dt_bias=_r((hv,), g, scale=0.3),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=torch.ones(dv, dtype=torch.float64)),
        B=B_mat,
    )
    spec = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=dn, mlp=None, n1=NormSpec(weight=torch.ones(d, dtype=torch.float64))),),
        d_model=d,
    )
    x = _r((B_doc, T, d), g, scale=0.35)
    maps = linearize(spec, x, skip_first=S, drop_last=False, rules="relp")

    k_dir = 3
    U = _r((k_dir, B_doc * N, d), g, scale=0.3)
    G = _r((k_dir, B_doc * N, d), g, scale=0.3)
    jvp_out = stack_jvp(maps, U)
    vjp_out = stack_vjp(maps, G)

    # Adjoint identity
    lhs = (G * jvp_out).sum(dim=(-2, -1))
    rhs = (vjp_out * U).sum(dim=(-2, -1))
    assert torch.allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

    # Autograd parity
    x_req = x.clone().requires_grad_(True)
    y = relp_forward_spec(spec, x_req, rules="relp")
    (gx,) = torch.autograd.grad(y[:, S:], x_req, G[0].view(B_doc, N, d))
    assert torch.allclose(vjp_out[0], gx[:, S:].reshape(B_doc * N, d), atol=1e-11, rtol=1e-11)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize("rep", [1, 2])
@pytest.mark.parametrize("use_B", [False, True])
def test_r3_2_delta_vjp_rep_and_bilinear_parity_mps(rep: int, use_B: bool) -> None:
    """_delta_vjp on MPS matches CPU reference for rep=1 & rep=2 with/without m.B (both B_doc=1 and B_doc=2)."""
    g = _rng(350 + rep * 13 + int(use_B) * 7)
    hk = 2
    hv = hk * rep
    dk, dv = 4, 4
    d = hv * dv
    T, S = 7, 1
    N = T - S
    conv_dim = 2 * hk * dk + hv * dv

    B_mat_cpu = _r((hk, dk, dk), g, scale=0.5, dtype=torch.float32) if use_B else None
    dn_cpu = DeltaNetSpec(
        w_qkv=_r((conv_dim, d), g, dtype=torch.float32),
        w_z=_r((hv * dv, d), g, dtype=torch.float32),
        w_a=_r((hv, d), g, dtype=torch.float32),
        w_b=_r((hv, d), g, dtype=torch.float32),
        w_out=_r((d, hv * dv), g, dtype=torch.float32),
        conv_w=_r((conv_dim, 4), g, dtype=torch.float32),
        A_log=_r((hv,), g, scale=0.3, dtype=torch.float32),
        dt_bias=_r((hv,), g, scale=0.3, dtype=torch.float32),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=torch.ones(dv, dtype=torch.float32)),
        B=B_mat_cpu,
    )
    dn_mps = DeltaNetSpec(
        w_qkv=dn_cpu.w_qkv.to("mps"),
        w_z=dn_cpu.w_z.to("mps"),
        w_a=dn_cpu.w_a.to("mps"),
        w_b=dn_cpu.w_b.to("mps"),
        w_out=dn_cpu.w_out.to("mps"),
        conv_w=dn_cpu.conv_w.to("mps"),
        A_log=dn_cpu.A_log.to("mps"),
        dt_bias=dn_cpu.dt_bias.to("mps"),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=torch.ones(dv, device="mps", dtype=torch.float32)),
        B=None if B_mat_cpu is None else B_mat_cpu.to("mps"),
    )
    spec_cpu = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=dn_cpu, mlp=None, n1=NormSpec(weight=torch.ones(d))),),
        d_model=d,
    )
    spec_mps = StackSpec(
        blocks=(BlockSpec(layer_idx=0, mixer=dn_mps, mlp=None, n1=NormSpec(weight=torch.ones(d, device="mps"))),),
        d_model=d,
    )

    for B_doc in (1, 2):
        x_cpu = _r((B_doc, T, d), g, scale=0.35, dtype=torch.float32)
        G_cpu = _r((2, B_doc * N, d), g, scale=0.3, dtype=torch.float32)
        U_cpu = _r((2, B_doc * N, d), g, scale=0.3, dtype=torch.float32)

        maps_cpu = linearize(spec_cpu, x_cpu, skip_first=S, drop_last=False, rules="relp")
        maps_mps = linearize(spec_mps, x_cpu.to("mps"), skip_first=S, drop_last=False, rules="relp")

        vjp_cpu = stack_vjp(maps_cpu, G_cpu)
        vjp_mps = stack_vjp(maps_mps, G_cpu.to("mps")).cpu()
        jvp_mps = stack_jvp(maps_mps, U_cpu.to("mps")).cpu()

        assert torch.allclose(vjp_mps, vjp_cpu, atol=1e-4, rtol=1e-4)
        lhs = (G_cpu * jvp_mps).sum(dim=(-2, -1))
        rhs = (vjp_mps * U_cpu).sum(dim=(-2, -1))
        assert torch.allclose(lhs, rhs, atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------ Fix 3: static CUDA _looks_quad_tiled_kernel check


def test_r3_3_looks_quad_tiled_kernel_static_triton_types() -> None:
    """_looks_quad_tiled_kernel avoids Python ternary on runtime sw and keeps range() bounds int32."""
    src_cuda = inspect.getsource(cuda_kernels)
    start = src_cuda.index("def _looks_quad_tiled_kernel(")
    end = src_cuda.index("def _attn_softmax_jvp_kernel(")
    tiled_src = src_cuda[start:end]

    assert "if sw > 0 else" not in tiled_src
    assert "tl.where(sw > 0, tl.maximum(t32 - sw + 1, 0), tl.full((), 0, tl.int32))" in tiled_src
    assert "s_start = tl.full((), 0, tl.int32)" in tiled_src
    assert "s_end = tl.full((), 0, tl.int32) + T" in tiled_src
    assert "so = tl.arange(0, BLOCK_S).to(tl.int64)" in tiled_src
    assert "row_base = row * T" in tiled_src


# ------------------------------------------------------------------ Fix 4: rules.py _moe_patch reshape & _gated_attn_patch softcap fallback


def test_r3_4_moe_patch_non_contiguous_input() -> None:
    """_moe_patch accepts non-contiguous hidden_states and scores_in via .reshape(BT, D)."""
    torch.manual_seed(304)
    B, T, D, I, E, k = 2, 5, 8, 6, 4, 2

    class _MiniGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(E, D) * 0.2)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = F.linear(x, self.weight)
            probs = F.softmax(logits, dim=-1)
            w, idx = probs.topk(k, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            return logits, w, idx

    class _MiniExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D) * 0.2)
            self.down_proj = nn.Parameter(torch.randn(E, D, I) * 0.2)
            self.act_fn = nn.SiLU()

    class _MiniMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _MiniGate()
            self.experts = _MiniExperts()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states

    class _MoEBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(D)
            self.mlp = _MiniMoE()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(self.post_attention_layernorm(x))

    class _MoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MoEBlock()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layers[0](x)

    m = _MoEModel().double()
    x_full = torch.randn(B, T + 2, D, dtype=torch.float64)
    # Sliced view across B>1 is non-contiguous
    x_nc = x_full[:, 1 : T + 1, :]
    assert not x_nc.is_contiguous()
    x_c = x_nc.contiguous()

    with relp_rules(m, rules="relp"):
        base = x_full.clone().requires_grad_(True)
        view_nc = base[:, 1 : T + 1, :]
        assert not view_nc.is_contiguous()
        y_nc = m(view_nc)
        g_out = torch.randn_like(y_nc)
        (g_base,) = torch.autograd.grad(y_nc, base, g_out)

        x_c_req = x_c.clone().requires_grad_(True)
        y_c = m(x_c_req)
        (g_c,) = torch.autograd.grad(y_c, x_c_req, g_out)

    assert torch.allclose(y_nc, y_c, atol=1e-12, rtol=1e-12)
    assert torch.allclose(g_base[:, 1 : T + 1, :], g_c, atol=1e-12, rtol=1e-12)


def test_r3_4_gated_attn_patch_softcap_config_fallback() -> None:
    """_gated_attn_patch falls back to self.config.attn_logit_softcapping, normalizes 0.0->None, respects attr override."""
    torch.manual_seed(305)
    d, H, hd, T = 8, 2, 4, 5

    class _MiniAttn(nn.Module):
        def __init__(self, *, cfg_softcap: float | None, set_attr: bool = False, attr_softcap: float | None = None) -> None:
            super().__init__()
            self.head_dim = hd
            self.scaling = hd**-0.5
            self.is_causal = True
            self.config = SimpleNamespace(attn_logit_softcapping=cfg_softcap)
            if set_attr:
                self.attn_logit_softcapping = attr_softcap
            self.q_proj = nn.Linear(d, 2 * d, bias=False)  # gate_in_q triggers _gated_attn_patch
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, None]:
            return x, None

    class _AttnBlock(nn.Module):
        def __init__(self, attn: _MiniAttn) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(d, eps=1e-6)
            self.self_attn = attn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.self_attn(self.input_layernorm(x))
            return x + out

    class _AttnModel(nn.Module):
        def __init__(self, attn: _MiniAttn) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_AttnBlock(attn)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layers[0](x)

    def _run_model(m: _AttnModel, x: torch.Tensor, g_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_req = x.clone().requires_grad_(True)
        with relp_rules(m, rules="relp"):
            y = m(x_req)
            (gx,) = torch.autograd.grad(y, x_req, g_out)
        return y.detach(), gx.detach()

    # Build base model with config.attn_logit_softcapping = 1.5 (small cap so effect is clearly visible)
    attn_cfg = _MiniAttn(cfg_softcap=1.5)
    m_cfg = _AttnModel(attn_cfg).double()
    m_zero = _AttnModel(_MiniAttn(cfg_softcap=0.0)).double()
    m_none = _AttnModel(_MiniAttn(cfg_softcap=None)).double()
    m_override_none = _AttnModel(_MiniAttn(cfg_softcap=1.5, set_attr=True, attr_softcap=None)).double()

    state = m_cfg.state_dict()
    for m_other in (m_zero, m_none, m_override_none):
        m_other.load_state_dict(state)

    x = torch.randn(1, T, d, dtype=torch.float64) * 1.5
    g_out = torch.randn(1, T, d, dtype=torch.float64)

    y_cfg, gx_cfg = _run_model(m_cfg, x, g_out)
    y_zero, gx_zero = _run_model(m_zero, x, g_out)
    y_none, gx_none = _run_model(m_none, x, g_out)
    y_ovr, gx_ovr = _run_model(m_override_none, x, g_out)

    # Compare m_cfg against StackSpec(logit_softcap=1.5)
    blk_cfg = m_cfg.layers[0]
    assert isinstance(blk_cfg, _AttnBlock)
    at_spec = AttentionSpec(
        wo=attn_cfg.o_proj.weight.detach(),
        wq=attn_cfg.q_proj.weight.detach(),
        wk=attn_cfg.k_proj.weight.detach(),
        wv=attn_cfg.v_proj.weight.detach(),
        n_heads=H,
        n_kv_heads=H,
        head_dim=hd,
        scaling=hd**-0.5,
        gate_in_q=True,
        logit_softcap=1.5,
    )
    spec = StackSpec(
        blocks=(
            BlockSpec(
                layer_idx=0,
                mixer=at_spec,
                mlp=None,
                n1=NormSpec(weight=blk_cfg.input_layernorm.weight.detach()),
            ),
        ),
        d_model=d,
    )
    x_spec = x.clone().requires_grad_(True)
    y_spec = relp_forward_spec(spec, x_spec, rules="relp")
    (gx_spec,) = torch.autograd.grad(y_spec, x_spec, g_out)

    assert torch.allclose(y_cfg, y_spec, atol=1e-12, rtol=1e-12)
    assert torch.allclose(gx_cfg, gx_spec, atol=1e-12, rtol=1e-12)
    # Softcap actually changed the output relative to uncapped
    assert not torch.allclose(y_cfg, y_none, atol=1e-3)
    # config softcap == 0.0 normalizes to None (finite, identical to None)
    assert torch.isfinite(y_zero).all() and torch.isfinite(gx_zero).all()
    assert torch.allclose(y_zero, y_none, atol=1e-12, rtol=1e-12)
    assert torch.allclose(gx_zero, gx_none, atol=1e-12, rtol=1e-12)
    # Explicit module attribute None overrides config softcap (matching adapters.py:851)
    assert torch.allclose(y_ovr, y_none, atol=1e-12, rtol=1e-12)
    assert torch.allclose(gx_ovr, gx_none, atol=1e-12, rtol=1e-12)
