"""Tests for structural 1+w norm probing, GPT-2 Conv1D, and from_module() adapters."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from relp.adapters import (
    decoder_stack,
    from_module,
    mlp_reads,
    mlp_writes,
    parts,
    probe_norm_offset,
    proj_weight,
)
from relp.ops import relp_forward_spec
from relp.rules import norm_weight
from relp.spec import AttentionSpec, DeltaNetSpec, DenseMLPSpec, MoESpec


class _PlainRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, init: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), init))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return y.to(x.dtype)


class _ZeroCentredRMSNorm(nn.Module):
    """Custom class name (not in any allowlist!) implementing Gemma 2/3 & Qwen3.5 1+w scaling."""

    def __init__(self, shape: tuple[int, ...] | int, eps: float = 1e-6, init: float = 0.0) -> None:
        super().__init__()
        sh = (shape,) if isinstance(shape, int) else shape
        self.weight = nn.Parameter(torch.full(sh, init))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * (1.0 + self.weight.float())
        return y.to(x.dtype)


class _WeightlessRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class Conv1D(nn.Module):
    """Duck-typed GPT-2 Conv1D (weight stored [in, out], x @ W + b) without importing transformers."""

    def __init__(self, nf: int, nx: int) -> None:
        super().__init__()
        self.nf = nf
        self.weight = nn.Parameter(torch.randn(nx, nf) * 0.2)
        self.bias = nn.Parameter(torch.randn(nf) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


def test_structural_norm_probing_all_variants() -> None:
    plain = _PlainRMSNorm(16, init=1.2)
    assert probe_norm_offset(plain) == 0.0
    assert torch.allclose(norm_weight(plain), plain.weight)  # type: ignore[arg-type]

    # Zero-initialized 1+w norm with arbitrary custom class name
    zc_zero = _ZeroCentredRMSNorm(16, init=0.0)
    assert probe_norm_offset(zc_zero) == 1.0
    assert torch.allclose(norm_weight(zc_zero), torch.ones(16))  # type: ignore[arg-type]

    # Negative weights on 1+w norm
    zc_neg = _ZeroCentredRMSNorm(16, init=-0.4)
    assert probe_norm_offset(zc_neg) == 1.0
    assert torch.allclose(norm_weight(zc_neg), torch.full((16,), 0.6))  # type: ignore[arg-type]

    # Huge gain (1000.0) where bf16 rounding fits both w and 1+w -> tests _zero_weight_offset disambiguation!
    zc_huge = _ZeroCentredRMSNorm(16, init=1000.0).to(torch.bfloat16)
    plain_huge = _PlainRMSNorm(16, init=1000.0).to(torch.bfloat16)
    assert probe_norm_offset(zc_huge) == 1.0
    assert probe_norm_offset(plain_huge) == 0.0

    # 2D per-head 1+w norm
    zc_2d = _ZeroCentredRMSNorm((4, 8), init=0.25)
    assert probe_norm_offset(zc_2d) == 1.0

    # Weightless norm & LayerNorm
    wl = _WeightlessRMSNorm()
    assert probe_norm_offset(wl) == 0.0
    assert norm_weight(wl) is None
    ln = nn.LayerNorm(16)
    assert probe_norm_offset(ln) == 0.0


def test_gpt2_conv1d_and_chunked_qkv_adapter() -> None:
    d, h, f, V = 12, 3, 24, 32
    hd = d // h

    class _GPT2Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = hd
            self.scaling = hd**-0.5
            self.c_attn = Conv1D(3 * d, d)
            self.c_proj = Conv1D(d, d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, S, D = x.shape
            q, k, v = self.c_attn(x).chunk(3, dim=-1)
            q = q.view(B, S, h, hd).transpose(1, 2)
            k = k.view(B, S, h, hd).transpose(1, 2)
            v = v.view(B, S, h, hd).transpose(1, 2)
            sc = (q @ k.transpose(-1, -2)) * self.scaling
            mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=x.device), 1)
            o = (torch.softmax(sc.masked_fill(mask, float("-inf")), dim=-1) @ v).transpose(1, 2).reshape(B, S, D)
            return self.c_proj(o)

    class _GPT2MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_fc = Conv1D(f, d)
            self.c_proj = Conv1D(d, f)
            self.act = nn.GELU(approximate="tanh")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c_proj(self.act(self.c_fc(x)))

    class _GPT2Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln_1 = nn.LayerNorm(d)
            self.attn = _GPT2Attn()
            self.ln_2 = nn.LayerNorm(d)
            self.mlp = _GPT2MLP()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))

    class _GPT2Transformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(V, d)
            self.wpe = nn.Embedding(32, d)
            self.h = nn.ModuleList([_GPT2Block()])
            self.ln_f = nn.LayerNorm(d)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.wte(ids) + self.wpe(torch.arange(ids.shape[1], device=ids.device))
            for blk in self.h:
                x = blk(x)
            return x

    class _GPT2LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = _GPT2Transformer()
            self.lm_head = nn.Linear(d, V, bias=False)

    torch.manual_seed(7)
    lm = _GPT2LM()
    assert decoder_stack(lm) is lm.transformer
    blk0 = lm.transformer.h[0]
    assert isinstance(blk0, _GPT2Block)
    assert proj_weight(blk0.attn.c_proj).shape == (d, d)

    spec = from_module(lm)
    blk = spec.blocks[0]
    assert isinstance(blk.mixer, AttentionSpec)
    assert blk.mixer.wqkv_layout == "chunked"
    assert isinstance(blk.mlp, DenseMLPSpec) and blk.mlp.wu is None and blk.mlp.act_name == "gelu_tanh"
    assert blk.n1 is not None and blk.n1.centred
    assert spec.final_norm is not None and spec.final_norm.centred

    ids = torch.tensor([[1, 5, 2, 8, 3, 4]])
    with torch.no_grad():
        y_mod = lm.transformer(ids)
        y_spec = relp_forward_spec(spec, ids, rules="standard")
    assert torch.allclose(y_mod, y_spec, atol=1e-5, rtol=1e-5)


def test_sandwich_gemma_outputs_only_parallel_deltanet_moe_bar_adapters() -> None:
    d, f, V = 8, 12, 16

    class _ScaledEmb(nn.Embedding):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return super().forward(input) * math.sqrt(self.embedding_dim)

    class _SandwichLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = _ZeroCentredRMSNorm(d, init=0.1)
            self.post_attention_layernorm = _ZeroCentredRMSNorm(d, init=-0.1)
            self.pre_feedforward_layernorm = _ZeroCentredRMSNorm(d, init=0.2)
            self.post_feedforward_layernorm = _ZeroCentredRMSNorm(d, init=0.0)
            self.layer_scalar = nn.Parameter(torch.tensor(0.75))

            class _A(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_dim = 4
                    self.scaling = 0.5
                    self.attn_logit_softcapping = 30.0
                    self.q_proj = nn.Linear(d, d, bias=False)
                    self.k_proj = nn.Linear(d, d, bias=False)
                    self.o_proj = nn.Linear(d, d, bias=False)
                    self.q_norm = _ZeroCentredRMSNorm(4)
                    self.k_norm = _ZeroCentredRMSNorm(4)
                    self.v_norm = _WeightlessRMSNorm()

            class _M(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.gate_proj = nn.Linear(d, f, bias=False)
                    self.up_proj = nn.Linear(d, f, bias=False)
                    self.down_proj = nn.Linear(f, d, bias=False)
                    self.act_fn = nn.GELU(approximate="tanh")

            self.self_attn = _A()
            self.mlp = _M()

    class _OutputsOnlyDeltaMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.post_attention_layernorm = _PlainRMSNorm(d)
            self.post_feedforward_layernorm = _PlainRMSNorm(d)

            class _GDN(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.n_heads = 2
                    self.head_dim = 4
                    self.eps = 1e-6
                    self.q_proj = nn.Linear(d, d, bias=False)
                    self.k_proj = nn.Linear(d, d, bias=False)
                    self.v_proj = nn.Linear(d, d, bias=False)
                    self.q_conv = nn.Conv1d(d, d, 3, groups=d, bias=False)
                    self.k_conv = nn.Conv1d(d, d, 3, groups=d, bias=False)
                    self.v_conv = nn.Conv1d(d, d, 3, groups=d, bias=False)
                    self.a_proj = nn.Linear(d, 2, bias=False)
                    self.b_proj = nn.Linear(d, 2, bias=False)
                    self.g_proj = nn.Linear(d, d, bias=False)
                    self.o_proj = nn.Linear(d, d, bias=False)
                    self.A_log = nn.Parameter(torch.zeros(2))
                    self.dt_bias = nn.Parameter(torch.zeros(2))
                    self.output_norm = nn.Parameter(torch.ones(4))
                    self.qk_bilinear = nn.ParameterList([nn.Parameter(torch.eye(4)) for _ in range(2)])

            class _Router(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.weight = nn.Parameter(torch.randn(4, d) * 0.2)
                    self.top_k = 2
                    self.norm_topk_prob = True

            class _Experts(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.gate_up_proj = nn.Parameter(torch.randn(4, 12, d) * 0.2)
                    self.down_proj = nn.Parameter(torch.randn(4, d, 6) * 0.2)
                    self.act_fn = nn.SiLU()

            class _Shared(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.gate_proj = nn.Linear(d, 6, bias=False)
                    self.up_proj = nn.Linear(d, 6, bias=False)
                    self.down_proj = nn.Linear(6, d, bias=False)
                    self.act_fn = nn.SiLU()

            class _MoE(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.gate = _Router()
                    self.experts = _Experts()
                    self.shared_expert = _Shared()
                    self.shared_expert_gate = nn.Linear(d, 1, bias=False)

            self.linear_attn = _GDN()
            self.mlp = _MoE()

    class _ParallelLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_parallel_residual = True
            self.input_layernorm = nn.LayerNorm(d)
            self.post_attention_layernorm = nn.LayerNorm(d)

            class _NeoXAttn(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_size = 4
                    self.scaling = 0.5
                    self.query_key_value = nn.Linear(d, 3 * d)
                    self.dense = nn.Linear(d, d)

            class _NeoXMLP(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.dense_h_to_4h = nn.Linear(d, f)
                    self.dense_4h_to_h = nn.Linear(f, d)
                    self.act = nn.GELU()

            self.attention = _NeoXAttn()
            self.mlp = _NeoXMLP()

    class _CompositeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = _ScaledEmb(V, d)
            self.layers = nn.ModuleList([_SandwichLayer(), _OutputsOnlyDeltaMoELayer(), _ParallelLayer()])
            self.norm = _ZeroCentredRMSNorm(d)

    torch.manual_seed(99)
    m = _CompositeModel()
    spec = from_module(m)
    assert abs(spec.embed_scale - math.sqrt(d)) < 1e-4

    # Layer 0: sandwich Gemma + 1+w + softcap + k_eq_v + weightless v_norm + layer_scalar
    b0 = spec.blocks[0]
    p0 = parts(m.layers[0])
    assert p0.n1 == "input_layernorm" and p0.post1 == "post_attention_layernorm"
    assert p0.n2 == "pre_feedforward_layernorm" and p0.post2 == "post_feedforward_layernorm"
    assert mlp_reads(m.layers[0]) is m.layers[0].pre_feedforward_layernorm
    w0, s0 = mlp_writes(m.layers[0])
    assert w0 is m.layers[0].post_feedforward_layernorm and s0 is m.layers[0].layer_scalar
    ln0 = m.layers[0].input_layernorm
    assert isinstance(ln0, _ZeroCentredRMSNorm)
    assert b0.n1 is not None and b0.n1.weight is ln0.weight
    assert b0.n1.offset == 1.0
    eff_w = b0.n1.effective_weight(torch.float32)
    assert eff_w is not None and torch.allclose(eff_w, torch.full((d,), 1.1))
    assert isinstance(b0.mixer, AttentionSpec)
    assert b0.mixer.wv is None and b0.mixer.logit_softcap == 30.0
    assert b0.mixer.v_norm is not None and b0.mixer.v_norm.weight is None
    assert isinstance(b0.scalar, torch.Tensor) and float(b0.scalar.item()) == 0.75

    # Layer 1: outputs-only + Sprout bGDN + MoE with shared expert & shared gate
    b1 = spec.blocks[1]
    assert b1.n1 is None and b1.post1 is not None and b1.n2 is None and b1.post2 is not None
    assert isinstance(b1.mixer, DeltaNetSpec)
    assert b1.mixer.gate_act == "sigmoid" and b1.mixer.beta_scale == 2.0
    assert b1.mixer.B is not None and b1.mixer.B.shape == (2, 4, 4)
    assert b1.mixer.conv_w.shape == (3 * d, 3)
    assert isinstance(b1.mlp, MoESpec)
    assert b1.mlp.shared_expert is not None and b1.mlp.shared_expert_gate_w is not None

    # Layer 2: parallel GPT-NeoX + LayerNorm + fused interleaved QKV + ungated GELU
    b2 = spec.blocks[2]
    assert b2.parallel is True
    assert b2.n1 is not None and b2.n1.centred and b2.n2 is not None and b2.n2.centred
    assert isinstance(b2.mixer, AttentionSpec) and b2.mixer.wqkv_layout == "interleaved"
    assert isinstance(b2.mlp, DenseMLPSpec) and b2.mlp.wu is None and b2.mlp.act_name == "gelu"

    # End-to-end forward runs cleanly on the heterogeneous composite StackSpec!
    out = relp_forward_spec(spec, torch.tensor([1, 2, 3, 4]), rules="relp")
    assert out.shape == (4, d) and torch.isfinite(out).all()


def test_probe_norm_offset_does_not_fire_forward_hooks() -> None:
    """Proves probe_norm_offset never fires registered forward_pre_hooks or forward_hooks."""
    from relp.adapters import probe_norm_offset

    class _ZeroCentredNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.full((d,), 500.0, dtype=torch.bfloat16))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return (xf * r * (1.0 + self.weight.float())).to(x.dtype)

    norm = _ZeroCentredNorm(8)
    fired: list[str] = []
    h1 = norm.register_forward_pre_hook(lambda _m, _inp: fired.append("pre"))  # type: ignore[arg-type]
    h2 = norm.register_forward_hook(lambda _m, _inp, _out: fired.append("post"))  # type: ignore[arg-type]
    try:
        assert probe_norm_offset(norm) == 1.0
        assert fired == []
    finally:
        h1.remove()
        h2.remove()
