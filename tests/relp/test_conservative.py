"""Exact Euler conservation tests for prompt-level conservative RelP tracing."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from relp.conservative import TraceMode, trace
from relp.spec import (
    AttentionSpec,
    BlockSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    MoESpec,
    NormSpec,
    StackSpec,
)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(shape: tuple[int, ...], g: torch.Generator, dtype: torch.dtype, scale: float = 0.25) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=dtype) * scale


def _make_rope(T: int, rd: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(T, dtype=dtype)[:, None]
    inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, dtype=dtype) / rd))
    ang = pos * inv[None, :]
    emb = torch.cat((ang, ang), dim=-1)
    return emb.cos(), emb.sin()


def _make_norm(d: int, g: torch.Generator, dtype: torch.dtype) -> NormSpec:
    return NormSpec(weight=1.0 + _randn((d,), g, dtype, 0.2), eps=1e-6, centred=False)


def _make_mlp(d: int, d_ff: int, g: torch.Generator, dtype: torch.dtype, act: str = "silu") -> DenseMLPSpec:
    return DenseMLPSpec(
        wg=_randn((d_ff, d), g, dtype),
        wu=_randn((d_ff, d), g, dtype),
        wd=_randn((d, d_ff), g, dtype),
        act_name=act,
    )


def _make_dense_attn(
    d: int,
    Hq: int,
    Hk: int,
    hd: int,
    T: int,
    g: torch.Generator,
    dtype: torch.dtype,
    *,
    gate_in_q: bool = False,
    separate_gate: bool = False,
    qk_silu: bool = False,
    bilinear: bool = False,
) -> AttentionSpec:
    wq_rows = 2 * Hq * hd if gate_in_q else Hq * hd
    B_mat = (
        torch.eye(hd, dtype=dtype).unsqueeze(0).expand(Hq, hd, hd).clone() + _randn((Hq, hd, hd), g, dtype, 0.15)
        if bilinear
        else None
    )
    return AttentionSpec(
        wo=_randn((d, Hq * hd), g, dtype),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=_randn((wq_rows, d), g, dtype),
        wk=_randn((Hk * hd, d), g, dtype),
        wv=_randn((Hk * hd, d), g, dtype),
        w_gate=_randn((Hq * hd, d), g, dtype) if separate_gate else None,
        gate_in_q=gate_in_q,
        q_norm=_make_norm(hd, g, dtype),
        k_norm=_make_norm(hd, g, dtype),
        qk_silu=qk_silu,
        B=B_mat,
        causal=True,
        rope_tables=_make_rope(T, hd, dtype),
    )


def _make_deltanet(
    d: int,
    Hk: int,
    Hv: int,
    dk: int,
    dv: int,
    K: int,
    g: torch.Generator,
    dtype: torch.dtype,
    *,
    gate_act: str = "silu",
    beta_scale: float = 1.0,
    bilinear: bool = False,
    weightless_out_norm: bool = False,
) -> DeltaNetSpec:
    C = 2 * Hk * dk + Hv * dv
    B_mat = (
        torch.eye(dk, dtype=dtype).unsqueeze(0).expand(Hk, dk, dk).clone() + _randn((Hk, dk, dk), g, dtype, 0.15)
        if bilinear
        else None
    )
    return DeltaNetSpec(
        w_qkv=_randn((C, d), g, dtype),
        w_z=_randn((Hv * dv, d), g, dtype),
        w_a=_randn((Hv, d), g, dtype),
        w_b=_randn((Hv, d), g, dtype),
        w_out=_randn((d, Hv * dv), g, dtype),
        conv_w=_randn((C, K), g, dtype, 0.3),
        A_log=_randn((Hv,), g, dtype, 0.2),
        dt_bias=_randn((Hv,), g, dtype, 0.2),
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=None if weightless_out_norm else _make_norm(dv, g, dtype),
        B=B_mat,
        gate_act="sigmoid" if gate_act == "sigmoid" else "silu",
        beta_scale=beta_scale,
        eps=1e-6,
    )


def _make_stacks(dtype: torch.dtype) -> list[tuple[str, StackSpec]]:
    d, T, V = 12, 8, 32
    stacks: list[tuple[str, StackSpec]] = []

    # 1. Dense attention stack (Qwen3-style)
    g = _gen(10)
    stacks.append(
        (
            "dense_attn",
            StackSpec(
                blocks=(
                    BlockSpec(0, _make_dense_attn(d, 3, 1, 4, T, g, dtype), _make_mlp(d, 16, g, dtype), n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                    BlockSpec(1, _make_dense_attn(d, 3, 1, 4, T, g, dtype), _make_mlp(d, 16, g, dtype), n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                ),
                d_model=d,
                embed_weight=_randn((V, d), g, dtype, 0.8),
                final_norm=_make_norm(d, g, dtype),
                unembed_weight=_randn((V, d), g, dtype, 0.5),
            ),
        )
    )

    # 2. Gated attention stack (Qwen3.5 gate_in_q + separate w_gate bTGA)
    g = _gen(11)
    stacks.append(
        (
            "gated_attn",
            StackSpec(
                blocks=(
                    BlockSpec(0, _make_dense_attn(d, 3, 3, 4, T, g, dtype, gate_in_q=True), _make_mlp(d, 16, g, dtype, act="gelu_tanh"), n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                    BlockSpec(1, _make_dense_attn(d, 3, 3, 4, T, g, dtype, separate_gate=True, qk_silu=True, bilinear=True), _make_mlp(d, 16, g, dtype), n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                ),
                d_model=d,
                embed_weight=_randn((V, d), g, dtype, 0.8),
                final_norm=_make_norm(d, g, dtype),
                unembed_weight=_randn((V, d), g, dtype, 0.5),
            ),
        )
    )

    # 3. Gated DeltaNet stack (silu output gate -> enforces LN-rule on o_norm + beta_o=0.5, beta_z=0.5!)
    g = _gen(12)
    stacks.append(
        (
            "deltanet_silu",
            StackSpec(
                blocks=(
                    BlockSpec(0, _make_deltanet(d, 2, 4, 4, 4, 3, g, dtype, gate_act="silu", beta_scale=1.0), _make_mlp(d, 16, g, dtype), n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                    BlockSpec(1, _make_deltanet(d, 2, 4, 4, 4, 4, g, dtype, gate_act="silu", beta_scale=2.0, bilinear=True), _make_mlp(d, 16, g, dtype), n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                ),
                d_model=d,
                embed_weight=_randn((V, d), g, dtype, 0.8),
                final_norm=_make_norm(d, g, dtype),
                unembed_weight=_randn((V, d), g, dtype, 0.5),
            ),
        )
    )

    # 4. Hybrid stack: bGDN (sigmoid, weightless out_norm) + Gated Attention + MoE
    g = _gen(13)
    moe = MoESpec(
        router_w=_randn((4, d), g, dtype, 0.5),
        top_k=2,
        norm_topk_prob=True,
        gate_up_proj=_randn((4, 16, d), g, dtype),
        down_proj=_randn((4, d, 8), g, dtype),
        act_name="silu",
        shared_expert=_make_mlp(d, 8, g, dtype),
        shared_expert_gate_w=_randn((1, d), g, dtype),
    )
    stacks.append(
        (
            "hybrid_bgdn_moe",
            StackSpec(
                blocks=(
                    BlockSpec(0, _make_deltanet(d, 2, 2, 4, 4, 3, g, dtype, gate_act="sigmoid", beta_scale=2.0, bilinear=True, weightless_out_norm=True), moe, n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                    BlockSpec(1, _make_dense_attn(d, 3, 3, 4, T, g, dtype, gate_in_q=True), _make_mlp(d, 16, g, dtype), n1=_make_norm(d, g, dtype), n2=_make_norm(d, g, dtype)),
                ),
                d_model=d,
                embed_weight=_randn((V, d), g, dtype, 0.8),
                final_norm=_make_norm(d, g, dtype),
                unembed_weight=_randn((V, d), g, dtype, 0.5),
            ),
        )
    )

    return stacks


_FP32_STACKS = _make_stacks(torch.float32)


@pytest.mark.parametrize("name,spec", _FP32_STACKS, ids=[s[0] for s in _FP32_STACKS])
@pytest.mark.parametrize("mode", ["freeze_routing", "slots"])
def test_exact_euler_conservation_fp32(name: str, spec: StackSpec, mode: TraceMode) -> None:
    ids = torch.tensor([1, 4, 7, 2, 9, 5, 11, 3], dtype=torch.long)
    res = trace(spec, ids, target_tokens=(5, 12), mode=mode, look_nodes=48)

    assert abs(res.target) > 1e-6, f"{name}: degenerate zero target"
    assert res.emb_relevance.shape == (8,)
    assert res.layer_resid_relevance.shape == (spec.n_layers + 1, 8)
    assert len(res.mlp_relevance) == spec.n_layers
    assert len(res.attn_ov_relevance) == spec.n_layers

    emb_err = abs(float(res.emb_relevance.sum().item()) - res.target)
    resid_errs = (res.layer_resid_relevance.sum(dim=-1) - res.target).abs()
    assert emb_err < 1e-5, f"{name} ({mode}): emb conservation error {emb_err:.3e}"
    assert float(resid_errs.max().item()) < 1e-5, f"{name} ({mode}): resid conservation error {resid_errs.max().item():.3e}"
    assert res.conservation_error < 1e-5

    if name == "hybrid_bgdn_moe":
        # MoE relevance stores only active top_k * I + shared_dim (2 * 8 + 8 = 24), not dense E * I + shared_dim (40)
        assert res.mlp_relevance[0] is not None and res.mlp_relevance[0].shape == (8, 24)

    if mode == "slots" and name in ("deltanet_silu", "hybrid_bgdn_moe"):
        assert 0 in res.query_relevance and 0 in res.key_relevance
        assert float(res.query_relevance[0].abs().sum().item()) > 0.0
        assert float(res.key_relevance[0].abs().sum().item()) > 0.0


def test_conservative_trace_from_nn_module_zero_monkeypatch() -> None:
    """trace() accepts an nn.Module directly without monkey-patching any module or global."""

    class _RMSNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class _Attn(nn.Module):
        def __init__(self, d: int, h: int) -> None:
            super().__init__()
            self.head_dim = d // h
            self.scaling = self.head_dim**-0.5
            self.is_causal = True
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

    class _MLP(nn.Module):
        def __init__(self, d: int, f: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, f, bias=False)
            self.up_proj = nn.Linear(d, f, bias=False)
            self.down_proj = nn.Linear(f, d, bias=False)
            self.act_fn = nn.SiLU()

    class _Layer(nn.Module):
        def __init__(self, d: int, f: int, h: int) -> None:
            super().__init__()
            self.input_layernorm = _RMSNorm(d)
            self.self_attn = _Attn(d, h)
            self.post_attention_layernorm = _RMSNorm(d)
            self.mlp = _MLP(d, f)

    class _LM(nn.Module):
        def __init__(self, v: int, d: int, f: int, h: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.layers = nn.ModuleList([_Layer(d, f, h), _Layer(d, f, h)])
            self.norm = _RMSNorm(d)
            self.lm_head = nn.Linear(d, v, bias=False)

    torch.manual_seed(2026)
    lm = _LM(v=24, d=12, f=16, h=3)
    ids = torch.tensor([0, 3, 5, 7, 2, 9])
    for mode in ("freeze_routing", "slots"):
        res = trace(lm, ids, target_tokens=(1, 2), mode=mode)
        assert res.conservation_error < 1e-5
    for m in lm.modules():
        assert "forward" not in m.__dict__
