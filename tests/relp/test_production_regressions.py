"""Targeted regression tests for production-scale memory, throughput, sync, offload, and correctness fixes."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import relp.ops as relp_ops
from relp import (
    AttentionSpec,
    BlockSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    MoESpec,
    NormSpec,
    StackSpec,
    begin_trace,
    block_to_spec,
    from_module,
    jvp,
    linearize,
    offload,
    relp_attention,
    relp_deltanet,
    relp_forward_spec,
    relp_moe,
    relp_norm,
    relp_rules,
    rows,
    stack_jvp,
    stack_vjp,
    trace,
    vjp,
)
from relp.adapters import _EMBED_SCALE_CACHE, _probe_embed_scale, attention_to_spec, deltanet_to_spec
from relp.conservative import (
    _conservative_attention,
    _conservative_mlp,
    _ConservativeDeltaNetFn,
    _detach_spec,
    _gauss_legendre_01,
    _looks_softmax,
)
from relp.kernels import cuda as cuda_kernels
from relp.layers.attention import _attention_primal
from relp.layers.deltanet import _delta_primal, _unit_tril_inv, delta_pattern
from relp.layers.mlp import _combine, mlp_chunk_jvp, mlp_chunk_vjp, slice_mlp
from relp.layers.norms import MoE, _nj, _nt
from relp.ops import _ChunkedDeltaRuleFn, _linear_work
from relp.rules import _CHECKED_NORMS, _check_norm, _eager_attn_inline, norm_weight


class _ZeroCentredRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6, init: float = 0.25) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((d,), init))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (xf * r * (1.0 + self.weight.float())).to(x.dtype)


class _WeightlessRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class _PlainRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * r * self.weight.float()).to(x.dtype)


# ------------------------------------------------------------------ 1. Zero-copy NormSpec & StackSpec


def test_norm_spec_offset_and_unembed_scale_are_zero_copy() -> None:
    torch.manual_seed(0)
    d, f, V = 8, 12, 16

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = _ZeroCentredRMSNorm(d, init=0.2)
            self.post_attention_layernorm = _ZeroCentredRMSNorm(d, init=-0.15)

            class _Attn(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_dim = 4
                    self.scaling = 0.5
                    self.q_proj = nn.Linear(d, d, bias=False)
                    self.k_proj = nn.Linear(d, d, bias=False)
                    self.v_proj = nn.Linear(d, d, bias=False)
                    self.o_proj = nn.Linear(d, d, bias=False)
                    self.q_norm = _ZeroCentredRMSNorm(4, init=0.3)
                    self.k_norm = _ZeroCentredRMSNorm(4, init=-0.1)

            class _MLP(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.gate_proj = nn.Linear(d, f, bias=False)
                    self.up_proj = nn.Linear(d, f, bias=False)
                    self.down_proj = nn.Linear(f, d, bias=False)
                    self.act_fn = nn.SiLU()

            self.self_attn = _Attn()
            self.mlp = _MLP()

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(mup_ratio=0.375)
            self.embed_tokens = nn.Embedding(V, d)
            self.layers = nn.ModuleList([_Block()])
            self.norm = _ZeroCentredRMSNorm(d, init=0.1)
            self.lm_head = nn.Linear(d, V, bias=False)

    m = _Model().to(torch.bfloat16)
    spec = from_module(m)

    # Zero-copy NormSpec with offset=1.0
    layer0 = m.layers[0]
    assert isinstance(layer0, _Block)
    n1 = spec.blocks[0].n1
    assert n1 is not None
    assert n1.weight is layer0.input_layernorm.weight
    assert n1.offset == 1.0
    eff = n1.effective_weight(torch.float32)
    assert eff is not None
    assert torch.allclose(eff, layer0.input_layernorm.weight.float() + 1.0)
    nw = norm_weight(n1)
    assert nw is not None and torch.allclose(nw, eff)

    # Zero-copy unembed_weight with unembed_scale
    assert spec.unembed_weight is m.lm_head.weight
    assert spec.unembed_scale == pytest.approx(0.375)

    # Verify ops.relp_norm, relp_forward_spec, linearize, and conservative.trace all apply offset & unembed_scale
    x = torch.randn(2, 6, d, dtype=torch.float32)
    y_spec = relp_norm(x, n1, rules="standard")
    y_mod = layer0.input_layernorm(x.to(torch.bfloat16)).float()
    assert torch.allclose(y_spec, y_mod, atol=2e-2, rtol=2e-2)

    ids = torch.tensor([1, 2, 3, 4, 5, 6])
    logits = relp_forward_spec(spec, ids, rules="relp", return_logits=True)
    h_pre = relp_forward_spec(spec, ids, rules="relp", return_logits=False)
    hf = relp_norm(h_pre, spec.final_norm, rules="relp")
    assert spec.unembed_weight is not None
    want_logits = F.linear(hf, spec.unembed_weight.float()) * 0.375
    assert torch.allclose(logits, want_logits, atol=1e-5, rtol=1e-5)

    res = trace(spec, ids, target_tokens=(2, 5), mode="freeze_routing")
    assert res.conservation_error < 1e-3  # BF16 _RelpGatedHalfFn saves (cg, cu) in BF16
    assert abs(res.target - float((logits[-1, 2] - logits[-1, 5]).item())) < 1e-4


# ------------------------------------------------------------------ 2. _probe_embed_scale


def test_probe_embed_scale_buffer_chunking_and_caching() -> None:
    d = 8

    # 2a. 0-D nn.Buffer embed_scale (Gemma 3/4 style): no forward call, cached
    class _BufferEmb(nn.Embedding):
        embed_scale: torch.Tensor

        def __init__(self) -> None:
            super().__init__(32, d)
            self.register_buffer("embed_scale", torch.tensor(math.sqrt(d)))
            self.fwd_calls = 0

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            self.fwd_calls += 1
            return super().forward(input) * self.embed_scale

    emb_buf = _BufferEmb()
    stack_dummy = nn.Module()
    s1 = _probe_embed_scale(emb_buf, stack_dummy)
    s2 = _probe_embed_scale(emb_buf, stack_dummy)
    assert abs(s1 - math.sqrt(d)) < 1e-5
    assert s1 == s2
    assert emb_buf.fwd_calls == 0
    assert emb_buf in _EMBED_SCALE_CACHE

    # 2b. scalar_embed_scale fallback when embed_scale is absent
    class _ScalarAttrEmb(nn.Embedding):
        def __init__(self) -> None:
            super().__init__(16, d)
            self.scalar_embed_scale = 3.5

    assert _probe_embed_scale(_ScalarAttrEmb(), stack_dummy) == pytest.approx(3.5)

    # 2c. Chunked probe finds non-zero row past chunk 0 (row 70) and caches result
    class _ChunkedCustomEmb(nn.Embedding):
        def __init__(self) -> None:
            super().__init__(100, d)
            with torch.no_grad():
                self.weight.zero_()
                self.weight[70].fill_(0.5)
            self.fwd_calls = 0

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            self.fwd_calls += 1
            return super().forward(input) * 2.5

    emb_custom = _ChunkedCustomEmb()
    assert _probe_embed_scale(emb_custom, stack_dummy) == pytest.approx(2.5, rel=1e-4)
    assert emb_custom.fwd_calls == 1
    assert _probe_embed_scale(emb_custom, stack_dummy) == pytest.approx(2.5, rel=1e-4)
    assert emb_custom.fwd_calls == 1

    # 2d. stack.cfg (not stack.config) with embed_norm
    class _CfgStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(embed_scale=4.25)
            self.embed_norm = _PlainRMSNorm(d)
            self.embed_tokens = nn.Embedding(16, d)

    cfg_stack = _CfgStack()
    assert _probe_embed_scale(cfg_stack.embed_tokens, cfg_stack) == pytest.approx(4.25)


# ------------------------------------------------------------------ 3. Safety checks & adapter edge cases


def test_unsupported_config_and_deltanet_safety_checks() -> None:
    d = 8

    def _minimal_model(**cfg_kwargs: object) -> nn.Module:
        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(**cfg_kwargs)
                self.embed_tokens = nn.Embedding(16, d)
                self.layers = nn.ModuleList([nn.Module()])

        return _M()

    with pytest.raises(ValueError, match="hidden_size_per_layer_input"):
        from_module(_minimal_model(hidden_size_per_layer_input=256))
    with pytest.raises(ValueError, match="enable_moe_block"):
        from_module(_minimal_model(enable_moe_block=True))
    with pytest.raises(ValueError, match="num_kv_shared_layers"):
        from_module(_minimal_model(num_kv_shared_layers=4))

    # Fused Qwen3-Next DeltaNet (no in_proj_qkv / q_proj)
    class _FusedDN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkvz = nn.Linear(d, 4 * d, bias=False)

    with pytest.raises(ValueError, match="fused DeltaNet"):
        deltanet_to_spec(_FusedDN())

    # DeltaNet with conv1d.bias != None
    class _BiasedConvDN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_k_heads = 2
            self.num_v_heads = 2
            self.head_k_dim = 4
            self.head_v_dim = 4
            self.in_proj_qkv = nn.Linear(d, 3 * d, bias=False)
            self.in_proj_z = nn.Linear(d, d, bias=False)
            self.in_proj_b = nn.Linear(d, 2, bias=False)
            self.in_proj_a = nn.Linear(d, 2, bias=False)
            self.out_proj = nn.Linear(d, d, bias=False)
            self.conv1d = nn.Conv1d(3 * d, 3 * d, 3, groups=3 * d, bias=True)
            self.A_log = nn.Parameter(torch.zeros(2))
            self.dt_bias = nn.Parameter(torch.zeros(2))

    with pytest.raises(ValueError, match="bias is not supported"):
        deltanet_to_spec(_BiasedConvDN())

    # attention_to_spec: softcap=0.0 -> None, and explicit None on module overrides config
    class _AttnEdge(nn.Module):
        def __init__(self, cap: float | None, set_attr: bool) -> None:
            super().__init__()
            self.head_dim = 4
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            if set_attr:
                self.attn_logit_softcapping = cap

    cfg_cap = SimpleNamespace(attn_logit_softcapping=30.0)
    assert attention_to_spec(_AttnEdge(0.0, True), config=cfg_cap).logit_softcap is None
    assert attention_to_spec(_AttnEdge(None, True), config=cfg_cap).logit_softcap is None
    assert attention_to_spec(_AttnEdge(None, False), config=cfg_cap).logit_softcap == pytest.approx(30.0)

    # block_to_spec: picks up mix_mod.attention_type (Olmo 3)
    seen_types: list[str | None] = []

    class _TypedRoPE(nn.Module):
        def forward(
            self, x: torch.Tensor, pos: torch.Tensor, layer_type: str | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            seen_types.append(layer_type)
            T = int(pos.shape[-1])
            return torch.ones(1, T, 4), torch.zeros(1, T, 4)

    class _Olmo3Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _AttnEdge(None, False)
            self.self_attn.attention_type = "sliding_attention"  # type: ignore[attr-defined]

    blk = block_to_spec(_Olmo3Block(), 0, rotary_emb=_TypedRoPE())
    assert isinstance(blk.mixer, AttentionSpec) and blk.mixer.rotary_fn is not None
    blk.mixer.rotary_fn(torch.zeros(1, 4, d), torch.arange(4)[None])
    assert seen_types == ["sliding_attention"]


# ------------------------------------------------------------------ 4. Branch gains, skip_blocks offload, RoPE cache


def test_branch_gain_tensor_offload_skip_blocks_and_rope_cache() -> None:
    torch.manual_seed(1)
    d, f, V = 8, 12, 16
    rope_calls: list[str | None] = []

    class _CountedRoPE(nn.Module):
        def forward(
            self, x: torch.Tensor, pos: torch.Tensor, layer_type: str | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rope_calls.append(layer_type)
            T = int(pos.shape[-1])
            return torch.ones(1, T, 4, device=x.device), torch.zeros(1, T, 4, device=x.device)

    class _GainedBlock(nn.Module):
        def __init__(self, lt: str) -> None:
            super().__init__()
            self.input_layernorm = _PlainRMSNorm(d)
            self.post_attention_layernorm = _PlainRMSNorm(d)
            self.branch_scale = 0.7
            self.attn_scale = nn.Parameter(torch.tensor(0.9))
            self.mlp_scale = nn.Parameter(torch.tensor(1.1))

            class _A(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_dim = 4
                    self.scaling = 0.5
                    self.layer_type = lt
                    self.q_proj = nn.Linear(d, d, bias=False)
                    self.k_proj = nn.Linear(d, d, bias=False)
                    self.v_proj = nn.Linear(d, d, bias=False)
                    self.o_proj = nn.Linear(d, d, bias=False)

            class _M(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.gate_proj = nn.Linear(d, f, bias=False)
                    self.up_proj = nn.Linear(d, f, bias=False)
                    self.down_proj = nn.Linear(f, d, bias=False)
                    self.act_fn = nn.SiLU()

            self.self_attn = _A()
            self.mlp = _M()

        def attn_gain(self) -> torch.Tensor:
            return self.branch_scale * self.attn_scale

        def mlp_gain(self) -> torch.Tensor:
            return self.branch_scale * self.mlp_scale

    class _Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(layer_types=["full", "sliding", "full", "sliding"])
            self.embed_tokens = nn.Embedding(V, d)
            self.rotary_emb = _CountedRoPE()
            self.layers = nn.ModuleList([_GainedBlock(lt) for lt in self.config.layer_types])
            self.norm = _PlainRMSNorm(d)

    model = _Stack().eval()
    spec = from_module(model)
    # 0-D tensor gains preserved (no .item() sync!)
    assert isinstance(spec.blocks[0].attn_gain, torch.Tensor) and spec.blocks[0].attn_gain.ndim == 0
    assert isinstance(spec.blocks[0].mlp_gain, torch.Tensor) and spec.blocks[0].mlp_gain.ndim == 0

    # skip_blocks=True builds header only without touching layers
    header = from_module(model, skip_blocks=True)
    assert header.blocks == () and header.d_model == d

    # RoPE table cached per (id(rot), layer_type): 4 layers with 2 types -> only 2 RoPE calls!
    ids = torch.randint(0, V, (10,))
    rope_calls.clear()
    maps_ref = linearize(model, ids, skip_first=2)
    assert len(rope_calls) == 2

    # Offloaded linearize builds each layer once (never double-converting!) and matches reference
    import relp.layers.compose as compose_mod

    offload(model, "cpu", keep=2)
    rope_calls.clear()
    orig_b2s = compose_mod.block_to_spec
    b2s_calls: list[int] = []

    def _counted_b2s(layer: nn.Module, layer_idx: int, **kwargs: object) -> BlockSpec:
        b2s_calls.append(layer_idx)
        return orig_b2s(layer, layer_idx, **kwargs)  # type: ignore[arg-type]

    with patch.object(compose_mod, "block_to_spec", side_effect=_counted_b2s):
        maps_off = linearize(model, ids, skip_first=2)
    assert b2s_calls == [0, 1, 2, 3]
    assert len(rope_calls) == 2

    u = torch.randn(2, 7, d)
    assert torch.allclose(stack_jvp(maps_ref, u), stack_jvp(maps_off, u), atol=1e-5, rtol=1e-5)
    assert torch.allclose(stack_vjp(maps_ref, u), stack_vjp(maps_off, u), atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ 5. _combine(w_gu=None) & weightless Norm [N, 1]


def test_moe_combine_w_gu_none_and_weightless_norm_shape() -> None:
    torch.manual_seed(2)
    N, k, b, d = 12, 3, 2, 8
    inv = torch.randperm(N * k).view(N, k)
    w = torch.rand(N, k).softmax(-1)
    y = torch.randn(N * k, b, d, dtype=torch.bfloat16)
    m = MoE(*[None] * len(MoE._fields))._replace(inv=inv, slot_w=w)  # type: ignore[arg-type]
    got = _combine(m, y)
    want = (y[inv].float() * w[..., None, None]).sum(dim=1).transpose(0, 1)
    assert torch.allclose(got, want, atol=1e-6)

    # Weightless NormSpec produces [N, 1] Norm.a and works everywhere
    f = 12
    blk = BlockSpec(
        layer_idx=0,
        mixer=AttentionSpec(
            wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wq=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wk=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wv=torch.randn(d, d, dtype=torch.float64) * 0.2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=4,
            scaling=0.5,
            v_norm=NormSpec(weight=None, eps=1e-6),
        ),
        mlp=DenseMLPSpec(
            wg=torch.randn(f, d, dtype=torch.float64) * 0.2,
            wu=torch.randn(f, d, dtype=torch.float64) * 0.2,
            wd=torch.randn(d, f, dtype=torch.float64) * 0.2,
        ),
        n1=NormSpec(weight=None, eps=1e-6),
        n2=NormSpec(weight=None, eps=1e-6),
    )
    spec = StackSpec(blocks=(blk,), d_model=d, embed_weight=torch.randn(16, d, dtype=torch.float64))
    ids = torch.arange(1, 10)
    maps = linearize(spec, ids, skip_first=2, rules="relp")
    assert maps[0].n1 is not None and maps[0].n1.a.shape == (6, 1)
    assert maps[0].n2 is not None and maps[0].n2.a.shape == (6, 1)
    assert rows(maps) == (6, d, torch.device("cpu"))

    X = torch.randn(2, 6, d, dtype=torch.float64)
    G = torch.randn(2, 6, d, dtype=torch.float64)
    assert _nj(maps[0].n1, X).shape == X.shape
    assert _nt(maps[0].n1, G).shape == G.shape
    out_jvp, mid_jvp = jvp(maps[0], X)
    out_vjp, _, _ = vjp(maps[0], G)
    assert torch.allclose((out_jvp * G).sum(), (X * out_vjp).sum(), atol=1e-11)
    sub = slice_mlp(maps[0], 0, 6)
    z_chunk = mlp_chunk_jvp(sub, mid_jvp)
    g_chunk = mlp_chunk_vjp(sub, G)
    assert torch.allclose((z_chunk * G).sum(), (mid_jvp * g_chunk).sum(), atol=1e-11)


# ------------------------------------------------------------------ 6. _linear_work zero fp32 saved weights


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_linear_work_grad_parity_and_no_fp32_weight_copy(dtype: torch.dtype) -> None:
    torch.manual_seed(3)
    work = torch.float64 if dtype == torch.float64 else torch.float32
    x = torch.randn(2, 5, 16, dtype=work, requires_grad=True)
    w = torch.randn(24, 16, dtype=dtype, requires_grad=False)
    b = torch.randn(24, dtype=dtype, requires_grad=False)

    y = _linear_work(x, w, b, work)
    # When w is frozen, saved_tensors holds ONLY native-dtype w (zero fp32 weight copies, no x saved!)
    assert y.grad_fn is not None
    saved: tuple[torch.Tensor, ...] = getattr(y.grad_fn, "saved_tensors")
    assert len(saved) == 1 and saved[0] is w and saved[0].dtype == dtype

    g_out = torch.randn_like(y)
    (gx,) = torch.autograd.grad(y, x, g_out)
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = F.linear(x_ref.to(work), w.to(work), b.to(work))
    (gx_ref,) = torch.autograd.grad(y_ref, x_ref, g_out)
    assert torch.allclose(y, y_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(gx, gx_ref, atol=1e-6, rtol=1e-6)

    # Also verify trainable w & b grad parity and dtype preservation
    w_tr = w.detach().clone().requires_grad_(True)
    b_tr = b.detach().clone().requires_grad_(True)
    x_tr = x.detach().clone().requires_grad_(True)
    y2 = _linear_work(x_tr, w_tr, b_tr, work)
    assert y2.grad_fn is not None and getattr(y2.grad_fn, "saved_tensors")[0] is w_tr
    gx2, gw2, gb2 = torch.autograd.grad(y2, (x_tr, w_tr, b_tr), g_out)

    w_r = w.detach().clone().requires_grad_(True)
    b_r = b.detach().clone().requires_grad_(True)
    x_r = x.detach().clone().requires_grad_(True)
    y2_r = F.linear(x_r.to(work), w_r.to(work), b_r.to(work))
    gx2_r, gw2_r, gb2_r = torch.autograd.grad(y2_r, (x_r, w_r, b_r), g_out)
    assert gw2.dtype == dtype and gb2.dtype == dtype
    assert torch.allclose(gx2, gx2_r, atol=1e-6, rtol=1e-6)
    assert torch.allclose(gw2.float(), gw2_r.float(), atol=1e-3 if dtype == torch.bfloat16 else 1e-6)
    assert torch.allclose(gb2.float(), gb2_r.float(), atol=1e-3 if dtype == torch.bfloat16 else 1e-6)


# ------------------------------------------------------------------ 7. _looks_softmax custom autograd


def _looks_softmax_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s_raw: torch.Tensor,
    o_actual: torch.Tensor,
    scaling: float,
    look_nodes: int,
    *,
    logit_softcap: float | None = None,
    pos_bias: torch.Tensor | None = None,
    mask_add: torch.Tensor | None = None,
) -> torch.Tensor:
    q0, k0, v0, sr0 = q.detach(), k.detach(), v.detach(), s_raw.detach()
    s_lin = scaling * (torch.matmul(q, k0.transpose(-1, -2)) + torch.matmul(q0, k.transpose(-1, -2)))
    nodes, weights = _gauss_legendre_01(look_nodes)
    a_bar = torch.zeros_like(sr0)
    pat = torch.zeros_like(o_actual)
    for alpha, wn in zip(nodes, weights):
        a2 = alpha * alpha
        s_a = a2 * sr0
        if logit_softcap is not None:
            t = torch.tanh(s_a / logit_softcap)
            s_eff = logit_softcap * t
            ds_factor: torch.Tensor | float = 1.0 - t * t
        else:
            s_eff = s_a
            ds_factor = 1.0
        if pos_bias is not None:
            s_eff = s_eff + pos_bias
        if mask_add is not None:
            s_eff = s_eff + mask_add
        A = torch.softmax(s_eff, dim=-1)
        AS = A * (ds_factor * s_lin)
        pat = pat + (wn * a2) * (torch.matmul(AS, v0) - AS.sum(dim=-1, keepdim=True) * torch.matmul(A, v0))
        a_bar = a_bar + wn * A
    lin = torch.matmul(a_bar, v) + pat
    return o_actual.detach() + (lin - lin.detach())


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("softcap", [None, 20.0])
def test_looks_softmax_exact_grad_parity_conservation_and_no_saved_tt(
    dtype: torch.dtype, softcap: float | None
) -> None:
    torch.manual_seed(4)
    B, H, T, hd = 2, 3, 14, 8
    scaling = hd**-0.5
    q = torch.randn(B, H, T, hd, dtype=dtype, requires_grad=True)
    k = torch.randn(B, H, T, hd, dtype=dtype, requires_grad=True)
    v = torch.randn(B, H, T, hd, dtype=dtype, requires_grad=True)
    pb = torch.randn(1, H, T, T, dtype=dtype) * 0.3

    t_idx = torch.arange(T)[:, None]
    s_idx = torch.arange(T)[None, :]
    blocked = (s_idx > t_idx) | (s_idx <= t_idx - 6)
    mask_add = torch.zeros(1, 1, T, T, dtype=dtype).masked_fill(blocked, float("-inf"))

    s_raw = torch.matmul(q, k.transpose(-1, -2)) * scaling
    scores = s_raw if softcap is None else softcap * torch.tanh(s_raw / softcap)
    probs = torch.softmax(scores + pb + mask_add, dim=-1)
    o_actual = torch.matmul(probs.detach(), v)

    o_got = _looks_softmax(
        q, k, v, s_raw, o_actual, scaling, 48,
        logit_softcap=softcap, pos_bias=pb, mask_add=None, causal=True, sliding_window=6,
    )
    # Zero [B, H, T, T] saved in autograd ctx (only q0, k0, v0, and optional pos_bias [1, H, T, T])
    assert o_got.grad_fn is not None
    saved: tuple[torch.Tensor, ...] = getattr(o_got.grad_fn, "saved_tensors")
    assert len(saved) == 4
    assert all(t.shape != (B, H, T, T) for t in saved)
    # Defense-in-depth: o_actual (arg 3) and any trailing tensor args (pos_bias, mask_add) never link grad_fn
    assert len(o_got.grad_fn.next_functions) >= 4
    assert all(nxt is None for nxt, _ in o_got.grad_fn.next_functions[3:])

    G = torch.randn_like(o_actual)
    dq, dk, dv = torch.autograd.grad(o_got, (q, k, v), G)

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    sr_r = torch.matmul(q_r, k_r.transpose(-1, -2)) * scaling
    o_ref = _looks_softmax_ref(
        q_r, k_r, v_r, sr_r, o_actual.detach(), scaling, 48,
        logit_softcap=softcap, pos_bias=pb, mask_add=mask_add,
    )
    dq_r, dk_r, dv_r = torch.autograd.grad(o_ref, (q_r, k_r, v_r), G)

    tol = 1e-11 if dtype == torch.float64 else 1e-5
    assert torch.allclose(o_got, o_ref, atol=tol, rtol=tol)
    assert torch.allclose(dq, dq_r, atol=tol, rtol=tol)
    assert torch.allclose(dk, dk_r, atol=tol, rtol=tol)
    assert torch.allclose(dv, dv_r, atol=tol, rtol=tol)

    # Exact Euler conservation: <q, dq> + <k, dk> + <v, dv> == <o_actual, G>
    target = float((o_actual.detach() * G).sum().item())
    euler_sum = float(((q.detach() * dq).sum() + (k.detach() * dk).sum() + (v.detach() * dv).sum()).item())
    assert abs(euler_sum - target) < (1e-10 if dtype == torch.float64 else 1e-5)


# ------------------------------------------------------------------ 8. Chunked DeltaNet (ops + conservative)


@pytest.mark.parametrize("T", [70, 160])
def test_chunked_deltanet_ops_exact_grad_parity(T: int) -> None:
    torch.manual_seed(5)
    B, hv, dk, dv = 2, 2, 6, 8
    q = torch.randn(B, hv, T, dk, dtype=torch.float64, requires_grad=True)
    k = F.normalize(torch.randn(B, hv, T, dk, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    v = torch.randn(B, hv, T, dv, dtype=torch.float64, requires_grad=True)
    g = (-F.softplus(torch.randn(B, hv, T, dtype=torch.float64)) * 0.3).detach().requires_grad_(True)
    beta = (torch.sigmoid(torch.randn(B, hv, T, dtype=torch.float64)) * 1.2).detach().requires_grad_(True)

    o_chunk = _ChunkedDeltaRuleFn.apply(q, k, v, g, beta)
    assert isinstance(o_chunk, torch.Tensor)
    G = torch.randn_like(o_chunk)
    gq, gk, gv, gg, gb = torch.autograd.grad(o_chunk, (q, k, v, g, beta), G)

    # Step-by-step reference
    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    g_r = g.detach().clone().requires_grad_(True)
    b_r = beta.detach().clone().requires_grad_(True)
    state = q_r.new_zeros(B, hv, dk, dv)
    outs = []
    for t in range(T):
        state = state * g_r[:, :, t].exp()[:, :, None, None]
        kt, vt, qt = k_r[:, :, t], v_r[:, :, t], q_r[:, :, t]
        res = vt - torch.einsum("bhkv,bhk->bhv", state, kt)
        state = state + torch.einsum("bhk,bhv->bhkv", b_r[:, :, t, None] * kt, res)
        outs.append(torch.einsum("bhk,bhkv->bhv", qt, state))
    o_ref = torch.stack(outs, dim=2)
    gq_r, gk_r, gv_r, gg_r, gb_r = torch.autograd.grad(o_ref, (q_r, k_r, v_r, g_r, b_r), G)

    assert torch.allclose(o_chunk, o_ref, atol=1e-10, rtol=1e-10)
    assert torch.allclose(gq, gq_r, atol=1e-10, rtol=1e-10)
    assert torch.allclose(gk, gk_r, atol=1e-10, rtol=1e-10)
    assert torch.allclose(gv, gv_r, atol=1e-10, rtol=1e-10)
    assert torch.allclose(gg, gg_r, atol=1e-10, rtol=1e-10)
    assert torch.allclose(gb, gb_r, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("slots", [False, True])
@pytest.mark.parametrize("T", [70, 160])
def test_chunked_conservative_deltanet_exact_parity_and_conservation(slots: bool, T: int) -> None:
    torch.manual_seed(6)
    B, hv, dk, dv = 2, 2, 6, 8
    Q = torch.randn(B, hv, T, dk, dtype=torch.float64, requires_grad=True)
    K = F.normalize(torch.randn(B, hv, T, dk, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    V = torch.randn(B, hv, T, dv, dtype=torch.float64, requires_grad=True)
    beta = (torch.sigmoid(torch.randn(B, hv, T, dtype=torch.float64)) * 1.2).detach()
    g = (-F.softplus(torch.randn(B, hv, T, dtype=torch.float64)) * 0.3).detach()

    o_chunk = _ConservativeDeltaNetFn.apply(Q, K, V, beta, g, slots)
    assert isinstance(o_chunk, torch.Tensor)
    G = torch.randn_like(o_chunk)

    # Dense reference
    Q_r = Q.detach().clone().requires_grad_(True)
    K_r = K.detach().clone().requires_grad_(True)
    V_r = V.detach().clone().requires_grad_(True)
    Q0, K0 = Q_r.detach(), K_r.detach()
    gc = g.cumsum(dim=-1)
    ar = torch.arange(T)
    gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(ar[None, :] > ar[:, None], float("-inf")).exp()
    eye = torch.eye(T, dtype=torch.float64)
    Lm = eye + beta[..., None] * torch.matmul(K0, K0.transpose(-1, -2)) * gam * (ar[None, :] < ar[:, None])
    M = _unit_tril_inv(Lm) * beta[..., None, :]
    U = torch.matmul(M, V_r)
    W0 = torch.matmul(Q0, K0.transpose(-1, -2)) * gam
    o_actual = torch.matmul(W0, U)
    if slots:
        U0 = U.detach()
        o_lin = (
            torch.matmul(torch.matmul(Q_r, K0.transpose(-1, -2)) * gam, U0)
            + torch.matmul(torch.matmul(Q0, K_r.transpose(-1, -2)) * gam, U0)
            + torch.matmul(W0, U)
        ) / 3.0
        o_ref = o_actual.detach() + (o_lin - o_lin.detach())
    else:
        o_ref = o_actual

    assert torch.allclose(o_chunk, o_ref, atol=1e-10, rtol=1e-10)
    if slots:
        gq, gk, gv = torch.autograd.grad(o_chunk, (Q, K, V), G)
        gq_r, gk_r, gv_r = torch.autograd.grad(o_ref, (Q_r, K_r, V_r), G)
        assert torch.allclose(gq, gq_r, atol=1e-10, rtol=1e-10)
        assert torch.allclose(gk, gk_r, atol=1e-10, rtol=1e-10)
        assert torch.allclose(gv, gv_r, atol=1e-10, rtol=1e-10)
        euler = float(((Q.detach() * gq).sum() + (K.detach() * gk).sum() + (V.detach() * gv).sum()).item())
    else:
        (gv,) = torch.autograd.grad(o_chunk, (V,), G)
        (gv_r,) = torch.autograd.grad(o_ref, (V_r,), G)
        assert torch.allclose(gv, gv_r, atol=1e-10, rtol=1e-10)
        euler = float((V.detach() * gv).sum().item())
    target = float((o_chunk.detach() * G).sum().item())
    assert abs(euler - target) < 1e-10


@pytest.mark.parametrize("mode", ["freeze_routing", "slots"])
def test_end_to_end_deltanet_chunked_trace_conservation_and_capture_grads(mode: str) -> None:
    torch.manual_seed(7)
    d, f, V, T = 8, 12, 32, 140  # T > 128 exercises chunked _ConservativeDeltaNetFn
    hk, hv, dk, dv, K = 2, 2, 4, 4, 3
    C = 2 * hk * dk + hv * dv
    dn = DeltaNetSpec(
        w_qkv=torch.randn(C, d) * 0.15,
        w_z=torch.randn(hv * dv, d) * 0.15,
        w_a=torch.randn(hv, d) * 0.15,
        w_b=torch.randn(hv, d) * 0.15,
        w_out=torch.randn(d, hv * dv) * 0.15,
        conv_w=torch.randn(C, K) * 0.3,
        A_log=torch.zeros(hv) - 1.0,
        dt_bias=torch.zeros(hv),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=torch.zeros(dv), offset=1.0),
    )
    mlp = DenseMLPSpec(wg=torch.randn(f, d) * 0.2, wu=torch.randn(f, d) * 0.2, wd=torch.randn(d, f) * 0.2)
    blk = BlockSpec(
        layer_idx=0,
        mixer=dn,
        mlp=mlp,
        n1=NormSpec(weight=torch.zeros(d), offset=1.0),
        n2=NormSpec(weight=torch.zeros(d), offset=1.0),
    )
    spec = StackSpec(
        blocks=(blk,),
        d_model=d,
        embed_weight=torch.randn(V, d) * 0.3,
        final_norm=NormSpec(weight=torch.zeros(d), offset=1.0),
        unembed_weight=torch.randn(V, d) * 0.3,
    )
    ids = torch.randint(0, V, (T,))
    # capture_grads=True populates mlp_grad & ov_grad without building [B, Hv, T, T] C_mat in captures
    res = trace(spec, ids, target_tokens=(1, 2), mode=mode, capture_grads=True)  # type: ignore[arg-type]
    assert res.conservation_error < 1e-4
    assert len(res.mlp_grad) == 1 and res.mlp_grad[0] is not None
    assert len(res.ov_grad) == 1 and res.ov_grad[0] is not None
    assert res.captures == {}

    # Also verify relp_deltanet works cleanly at T = 140 (> 128)
    x = torch.randn(1, T, d, requires_grad=True)
    y = relp_deltanet(x, dn, rules="relp")
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# ------------------------------------------------------------------ 9. _detach_spec, offload guard, MoE parity


def test_detach_spec_offload_guard_and_moe_parity() -> None:
    torch.manual_seed(8)
    d, E, I, k = 8, 4, 6, 2
    norm = NormSpec(
        weight=torch.randn(d, requires_grad=True),
        bias=torch.randn(d, requires_grad=True),
        centred=True,
    )
    moe = MoESpec(
        router_w=torch.randn(E, d, requires_grad=True) * 0.3,
        router_b=torch.randn(E, requires_grad=True) * 0.1,
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=torch.randn(E, 2 * I, d, requires_grad=True) * 0.2,
        down_proj=torch.randn(E, d, I, requires_grad=True) * 0.2,
        shared_expert=DenseMLPSpec(
            wg=torch.randn(I, d, requires_grad=True) * 0.2,
            wu=torch.randn(I, d, requires_grad=True) * 0.2,
            wd=torch.randn(d, I, requires_grad=True) * 0.2,
        ),
        shared_expert_gate_w=torch.randn(1, d, requires_grad=True) * 0.2,
    )
    blk = BlockSpec(
        layer_idx=0,
        mixer=None,
        mlp=moe,
        n2=norm,
        attn_gain=torch.tensor(0.9, requires_grad=True),
        mlp_gain=torch.tensor(1.1, requires_grad=True),
    )
    spec = StackSpec(blocks=(blk,), d_model=d, embed_weight=torch.randn(16, d, requires_grad=True))
    det = _detach_spec(spec)
    assert det.blocks[0].n2 is not None
    assert det.blocks[0].n2.weight is not None and not det.blocks[0].n2.weight.requires_grad
    assert det.blocks[0].n2.bias is not None and not det.blocks[0].n2.bias.requires_grad
    assert isinstance(det.blocks[0].mlp, MoESpec)
    assert det.blocks[0].mlp.router_b is not None and not det.blocks[0].mlp.router_b.requires_grad
    assert isinstance(det.blocks[0].attn_gain, torch.Tensor) and not det.blocks[0].attn_gain.requires_grad
    assert isinstance(det.blocks[0].mlp_gain, torch.Tensor) and not det.blocks[0].mlp_gain.requires_grad

    # begin_trace refuses offloaded model
    fake_offloaded = nn.Module()
    setattr(fake_offloaded, "_offload", object())
    with pytest.raises(ValueError, match="offload"):
        begin_trace(fake_offloaded, torch.tensor([0, 1]))

    # MoE conservation with bias-free router/norm (and unused expert coverage)
    moe_nobias = MoESpec(
        router_w=moe.router_w.detach(),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=moe.gate_up_proj.detach(),
        down_proj=moe.down_proj.detach(),
        shared_expert=DenseMLPSpec(
            wg=moe.shared_expert.wg.detach(),  # type: ignore[union-attr]
            wu=moe.shared_expert.wu.detach(),  # type: ignore[union-attr]
            wd=moe.shared_expert.wd.detach(),  # type: ignore[union-attr]
        ),
        shared_expert_gate_w=moe.shared_expert_gate_w.detach(),  # type: ignore[union-attr]
    )
    blk_nb = BlockSpec(layer_idx=0, mixer=None, mlp=moe_nobias, n2=NormSpec(weight=torch.ones(d)))
    spec_nb = StackSpec(
        blocks=(blk_nb,),
        d_model=d,
        embed_weight=torch.randn(16, d),
        unembed_weight=torch.randn(16, d),
    )
    res = trace(spec_nb, torch.tensor([1, 2, 3, 4]), target_tokens=(0, 3))
    assert res.conservation_error < 1e-5

    # ops.relp_moe matches naive per-expert loop in FP64
    x = torch.randn(2, 5, d, dtype=torch.float64, requires_grad=True)
    moe64 = MoESpec(
        router_w=moe_nobias.router_w.double(),
        top_k=k,
        norm_topk_prob=True,
        gate_up_proj=moe_nobias.gate_up_proj.double(),
        down_proj=moe_nobias.down_proj.double(),
    )
    y_moe = relp_moe(x, moe64, rules="standard")
    with torch.no_grad():
        xf = x.reshape(-1, d)
        probs = torch.softmax(F.linear(xf, moe64.router_w), dim=-1)
        tw, ti = torch.topk(probs, k=k, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        ref = torch.zeros_like(xf)
        for t_i in range(xf.shape[0]):
            for s_i in range(k):
                e = int(ti[t_i, s_i].item())
                g_e, u_e = F.linear(xf[t_i : t_i + 1], moe64.gate_up_proj[e]).chunk(2, dim=-1)
                ref[t_i] += F.linear(F.silu(g_e) * u_e, moe64.down_proj[e])[0] * tw[t_i, s_i]
    assert torch.allclose(y_moe, ref.view_as(x), atol=1e-12, rtol=1e-12)


# ------------------------------------------------------------------ 10. rules._check_norm, sliding_window, ops dedup


def test_check_norm_no_hooks_sliding_window_and_relp_attention_dedup() -> None:
    torch.manual_seed(9)
    d = 8
    norm = _PlainRMSNorm(d)
    hook_fired = False

    def _hook(_m: nn.Module, _inp: object, _out: object) -> None:
        nonlocal hook_fired
        hook_fired = True

    handle = norm.register_forward_hook(_hook)
    try:
        # Passing a ref of DIFFERENT dtype (bfloat16) verifies _check_norm uses norm.weight's own dtype (fp32)
        _check_norm(norm, torch.zeros(1, dtype=torch.bfloat16))
        assert not hook_fired
        assert _CHECKED_NORMS.get(norm) is True
    finally:
        handle.remove()

    # _eager_attn_inline enforces sliding_window when attention_mask is None
    q = torch.randn(1, 2, 6, 4)
    k = torch.randn(1, 2, 6, 4)
    v = torch.randn(1, 2, 6, 4)
    _, w = _eager_attn_inline(q, k, v, None, scaling=0.5, is_causal=True, sliding_window=2)
    # Position 5 with sliding_window=2 can only attend to positions 4 and 5 (j > 5 - 2 = 3)
    assert torch.allclose(w[0, :, 5, :4], torch.zeros(2, 4), atol=1e-7)
    assert float(w[0, 0, 5, 4:].sum().item()) == pytest.approx(1.0, abs=1e-6)

    # relp_attention deduplicates wqkv, gate_in_q, and k_eq_v linear calls
    orig_lw = relp_ops._linear_work
    calls = 0

    def _count_lw(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return orig_lw(*args, **kwargs)  # type: ignore[arg-type]

    x = torch.randn(1, 5, d)
    at_wqkv = AttentionSpec(
        wo=torch.randn(d, d) * 0.2,
        wqkv=torch.randn(3 * d, d) * 0.2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=4,
        scaling=0.5,
    )
    with patch.object(relp_ops, "_linear_work", side_effect=_count_lw):
        calls = 0
        relp_attention(x, at_wqkv, rules="standard")
        assert calls == 2  # 1 wqkv + 1 wo (not 3 wqkv + 1 wo!)

    at_gate_q = AttentionSpec(
        wo=torch.randn(d, d) * 0.2,
        wq=torch.randn(2 * d, d) * 0.2,
        wk=torch.randn(d, d) * 0.2,
        wv=torch.randn(d, d) * 0.2,
        gate_in_q=True,
        n_heads=2,
        n_kv_heads=2,
        head_dim=4,
        scaling=0.5,
    )
    with patch.object(relp_ops, "_linear_work", side_effect=_count_lw):
        calls = 0
        relp_attention(x, at_gate_q, rules="standard")
        assert calls == 4  # 1 wq (shared with gate!) + 1 wk + 1 wv + 1 wo

    at_keqv = AttentionSpec(
        wo=torch.randn(d, d) * 0.2,
        wq=torch.randn(d, d) * 0.2,
        wk=torch.randn(d, d) * 0.2,
        wv=None,
        k_norm=NormSpec(weight=torch.ones(4)),
        n_heads=2,
        n_kv_heads=2,
        head_dim=4,
        scaling=0.5,
    )
    with patch.object(relp_ops, "_linear_work", side_effect=_count_lw):
        calls = 0
        relp_attention(x, at_keqv, scores_x=torch.randn_like(x), rules="relp")
        assert calls == 3  # 1 wq + 1 wk (reused as v!) + 1 wo


# ------------------------------------------------------------------ 11. BF16 DeltaNet & Attention score_factor dtype


def test_bf16_deltanet_primal_pattern_and_attention_score_factor_dtype() -> None:
    torch.manual_seed(10)
    d, T = 8, 12
    hk, hv, dk, dv, K = 2, 2, 4, 4, 3
    C = 2 * hk * dk + hv * dv
    dn = DeltaNetSpec(
        w_qkv=torch.randn(C, d, dtype=torch.bfloat16) * 0.2,
        w_z=torch.randn(hv * dv, d, dtype=torch.bfloat16) * 0.2,
        w_a=torch.randn(hv, d, dtype=torch.bfloat16) * 0.2,
        w_b=torch.randn(hv, d, dtype=torch.bfloat16) * 0.2,
        w_out=torch.randn(d, hv * dv, dtype=torch.bfloat16) * 0.2,
        conv_w=torch.randn(C, K, dtype=torch.bfloat16) * 0.3,
        A_log=torch.zeros(hv, dtype=torch.bfloat16),
        dt_bias=torch.zeros(hv, dtype=torch.bfloat16),
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=torch.zeros(dv, dtype=torch.bfloat16), offset=1.0),
    )
    x = torch.randn(1, T, d, dtype=torch.float32)
    out, m = _delta_primal(dn, x, S=2, exact=False)
    pat = delta_pattern(dn, x)
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    assert pat.A.shape == (1, hv, T, T) and torch.isfinite(pat.A).all()
    assert m.w_qkv is not None and m.w_qkv.dtype == torch.bfloat16

    # Attention score_factor stored in dt (bf16) when logit_softcap is set
    at = AttentionSpec(
        wo=torch.randn(d, d, dtype=torch.bfloat16) * 0.2,
        wq=torch.randn(d, d, dtype=torch.bfloat16) * 0.2,
        wk=torch.randn(d, d, dtype=torch.bfloat16) * 0.2,
        wv=torch.randn(d, d, dtype=torch.bfloat16) * 0.2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=4,
        scaling=0.5,
        logit_softcap=30.0,
    )
    tp = -(-T // 8) * 8
    mask = torch.full((1, 1, T, tp), float("-inf")).triu(1)
    cos = torch.ones(T, 1, 0)
    _, am = _attention_primal(at, x, cos, cos, mask, S=2, exact=False)
    assert isinstance(am.score_factor, torch.Tensor)
    assert am.score_factor.dtype == torch.bfloat16

    # rules._gated_mlp_patch bit-for-bit primal parity with callable act_fn
    class _CustomMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, 12, bias=False)
            self.up_proj = nn.Linear(d, 12, bias=False)
            self.down_proj = nn.Linear(12, d, bias=False)
            self.act_fn = nn.GELU(approximate="tanh")

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(inp)) * self.up_proj(inp))

    class _MinStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layer = nn.Module()
            layer.input_layernorm = _PlainRMSNorm(d)  # type: ignore[attr-defined]
            layer.post_attention_layernorm = _PlainRMSNorm(d)  # type: ignore[attr-defined]
            layer.mlp = _CustomMLP()  # type: ignore[attr-defined]
            self.layers = nn.ModuleList([layer])

    ms = _MinStack().to(torch.bfloat16)
    mlp0 = ms.layers[0].mlp
    assert isinstance(mlp0, _CustomMLP)
    xb = torch.randn(2, 4, d, dtype=torch.bfloat16)
    with torch.no_grad():
        y_plain = mlp0(xb)
        with relp_rules(ms, rules="relp"):
            y_patched = mlp0(xb)
    assert torch.equal(y_plain, y_patched)


# ------------------------------------------------------------------ 12. Round 2 diff audit regressions


def _collect_autograd_graph_tensors(root: torch.Tensor) -> tuple[list[torch.Tensor], list[object]]:
    """BFS over root.grad_fn.next_functions collecting every saved tensor and visited node."""
    tensors: list[torch.Tensor] = []
    nodes: list[object] = []
    seen: set[int] = set()
    stack: list[object] = []
    if root.grad_fn is not None:
        stack.append(root.grad_fn)
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        nodes.append(fn)
        saved = getattr(fn, "saved_tensors", None)
        if isinstance(saved, tuple):
            for t in saved:
                if isinstance(t, torch.Tensor):
                    tensors.append(t)
        for attr in dir(fn):
            if attr.startswith("_saved_"):
                val = getattr(fn, attr, None)
                if isinstance(val, torch.Tensor):
                    tensors.append(val)
        for nxt, _ in getattr(fn, "next_functions", ()):
            if nxt is not None and id(nxt) not in seen:
                stack.append(nxt)
    return tensors, nodes


@pytest.mark.parametrize("softcap", [None, 20.0])
def test_conservative_attention_slots_pins_no_tt_in_autograd_graph(softcap: float | None) -> None:
    """In mode='slots', neither forward nor out.grad_fn/next_functions ever pins a [B, Hq, T, T] tensor."""
    torch.manual_seed(12)
    B, Hq, Hk, T, hd = 2, 3, 1, 17, 4
    d = Hq * hd
    spec = AttentionSpec(
        wo=torch.randn(d, d) * 0.2,
        wq=torch.randn(d, d) * 0.2,
        wk=torch.randn(Hk * hd, d) * 0.2,
        wv=torch.randn(Hk * hd, d) * 0.2,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        causal=True,
        logit_softcap=softcap,
    )
    x = torch.randn(B, T, d, requires_grad=True)

    packed_shapes: list[tuple[int, ...]] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        packed_shapes.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        out, _ov, _ql, _kl, _info = _conservative_attention(
            x, spec, mode="slots", look_nodes=16, mask=None, capture_internals=False
        )

    # Zero [B, Hq, T, T] tensors packed during forward (catches s_raw/scores/probs autograd nodes too)
    assert all(s != (B, Hq, T, T) for s in packed_shapes), f"Found [B,Hq,T,T] packed in forward: {packed_shapes}"

    pinned, nodes = _collect_autograd_graph_tensors(out)
    assert all(tuple(t.shape) != (B, Hq, T, T) for t in pinned), (
        f"Found [B,Hq,T,T] pinned in out.grad_fn graph: {[tuple(t.shape) for t in pinned]}"
    )

    looks_nodes = [n for n in nodes if type(n).__name__ == "_LooksSoftmaxFnBackward"]
    assert len(looks_nodes) == 1
    next_fns = getattr(looks_nodes[0], "next_functions")
    assert len(next_fns) >= 4
    assert all(nxt is None for nxt, _ in next_fns[3:])  # o_actual/pos_bias/mask_add never link a grad_fn holding probs

    # Verify gradients & Euler conservation still work cleanly
    G = torch.randn_like(out)
    (gx,) = torch.autograd.grad(out, (x,), G)
    euler_err = abs(float((x.detach() * gx).sum().item()) - float((out.detach() * G).sum().item()))
    assert euler_err < 1e-4

    # Also check a 2-layer begin_trace(..., mode="slots") pins zero [1, Hq, T, T] across all layers
    V = 32
    stack = StackSpec(
        blocks=(
            BlockSpec(0, spec, DenseMLPSpec(torch.randn(16, d) * 0.2, torch.randn(16, d) * 0.2, torch.randn(d, 16) * 0.2)),
            BlockSpec(1, spec, DenseMLPSpec(torch.randn(16, d) * 0.2, torch.randn(16, d) * 0.2, torch.randn(d, 16) * 0.2)),
        ),
        d_model=d,
        embed_weight=torch.randn(V, d) * 0.5,
        unembed_weight=torch.randn(V, d) * 0.5,
    )
    packed_stack: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (packed_stack.append(tuple(t.shape)), t)[1], lambda t: t):
        sess = begin_trace(stack, torch.arange(T, dtype=torch.long), mode="slots", look_nodes=16)
    assert all(s != (1, Hq, T, T) for s in packed_stack)
    res = sess.backward_target(target_tokens=(3, 7))
    assert res.conservation_error < 1e-4


def test_contract_fp8_sr_expands_weightless_n2_a() -> None:
    """contract_fp8_sr expands [n, 1] weightless n2_a to contiguous [n, D] matching build_rows_bf16."""
    n, F_dim, D = 3, 16, 32
    wg = torch.randn(F_dim, D, dtype=torch.bfloat16)
    wu = torch.randn(F_dim, D, dtype=torch.bfloat16)
    wd = torch.randn(D, F_dim, dtype=torch.bfloat16)
    cg = torch.randn(n, F_dim, dtype=torch.bfloat16)
    cu = torch.randn(n, F_dim, dtype=torch.bfloat16)
    wd8 = (torch.zeros(D, F_dim, dtype=torch.float8_e4m3fn), torch.tensor(1.0))
    seed = torch.tensor(0, dtype=torch.int64)

    captured: list[tuple[torch.Tensor, bool]] = []

    class _FakeKernel:
        def __getitem__(self, grid: tuple[int, ...]) -> object:
            def _launch(
                _wg: torch.Tensor,
                _wu: torch.Tensor,
                _cg: torch.Tensor,
                _cu: torch.Tensor,
                n2_arg: torch.Tensor,
                _rows8: torch.Tensor,
                _inv_s: torch.Tensor,
                _F: int,
                _n: int,
                _D: int,
                *,
                HAS_U: bool,
                HAS_N2: bool,
                **kwargs: object,
            ) -> None:
                captured.append((n2_arg, HAS_N2))

            return _launch

    def _fake_scaled_mm(
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        out_dtype: torch.dtype,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        return torch.zeros(a.shape[0], b.shape[1], dtype=out_dtype)

    fake_triton = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)

    with (
        patch.object(cuda_kernels, "_require_triton", lambda: None),
        patch.object(cuda_kernels, "triton", fake_triton, create=True),
        patch.object(cuda_kernels, "_build_rows_fp8_sr", _FakeKernel(), create=True),
        patch.object(torch, "_scaled_mm", _fake_scaled_mm),
    ):
        # 1. Weightless n2_a [n, 1] -> expanded to contiguous [n, D]
        n2_weightless = torch.tensor([[1.5], [2.5], [3.5]], dtype=torch.bfloat16)
        out1 = cuda_kernels.contract_fp8_sr(wg, wu, wd, cg, cu, n2_weightless, None, seed, wd8=wd8)
        assert out1.shape == (n, D, D)
        n2_passed, has_n2 = captured[-1]
        assert has_n2 is True
        assert n2_passed.shape == (n, D)
        assert n2_passed.is_contiguous()
        assert torch.equal(n2_passed, n2_weightless.expand(n, D))

        # 2. Full n2_a [n, D] -> passed as contiguous [n, D]
        n2_full = torch.randn(D, n, dtype=torch.bfloat16).T  # non-contiguous [n, D]
        out2 = cuda_kernels.contract_fp8_sr(wg, wu, wd, cg, cu, n2_full, None, seed, wd8=wd8)
        assert out2.shape == (n, D, D)
        n2_passed2, has_n2_2 = captured[-1]
        assert has_n2_2 is True
        assert n2_passed2.shape == (n, D)
        assert n2_passed2.is_contiguous()
        assert torch.equal(n2_passed2, n2_full)

        # 3. n2_a is None -> HAS_N2=False
        out3 = cuda_kernels.contract_fp8_sr(wg, wu, wd, cg, cu, None, None, seed, wd8=wd8)
        assert out3.shape == (n, D, D)
        _, has_n2_3 = captured[-1]
        assert has_n2_3 is False


@pytest.mark.parametrize("shape", [(2, 0), (0, 3)])
@pytest.mark.parametrize("with_shared", [False, True])
def test_conservative_mlp_moe_bt_zero(shape: tuple[int, int], with_shared: bool) -> None:
    """_conservative_mlp handles BT == 0 MoE inputs without reshape(-1) RuntimeError."""
    torch.manual_seed(13)
    B, T = shape
    D, I, E, top_k = 8, 6, 4, 2
    shared = (
        DenseMLPSpec(
            wg=torch.randn(4, D) * 0.2,
            wu=torch.randn(4, D) * 0.2,
            wd=torch.randn(D, 4) * 0.2,
            act_name="silu",
        )
        if with_shared
        else None
    )
    spec = MoESpec(
        router_w=torch.randn(E, D) * 0.3,
        top_k=top_k,
        norm_topk_prob=True,
        gate_up_proj=torch.randn(E, 2 * I, D) * 0.2,
        down_proj=torch.randn(E, D, I) * 0.2,
        act_name="silu",
        shared_expert=shared,
        shared_expert_gate_w=torch.randn(1, D) * 0.2 if with_shared else None,
    )
    x = torch.randn(B, T, D, requires_grad=True)
    out, h_active, top_idx = _conservative_mlp(x, spec)

    w_act = top_k * I + (4 if with_shared else 0)
    assert out.shape == (B, T, D)
    assert h_active.shape == (B, T, w_act)
    assert top_idx is not None and top_idx.shape == (B, T, top_k)
    if out.requires_grad:
        out.sum().backward()
        assert x.grad is not None and x.grad.shape == (B, T, D)


@pytest.mark.parametrize("mode", ["freeze_routing", "slots"])
def test_conservative_attention_batched_bool_mask(mode: str) -> None:
    """_conservative_attention handles B > 1 boolean masks [B, 1, T, T] with exact parity and conservation."""
    torch.manual_seed(14)
    B, Hq, Hk, T, hd = 3, 2, 2, 6, 4
    d = Hq * hd
    spec = AttentionSpec(
        wo=torch.randn(d, d) * 0.2,
        wq=torch.randn(d, d) * 0.2,
        wk=torch.randn(Hk * hd, d) * 0.2,
        wv=torch.randn(Hk * hd, d) * 0.2,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        causal=False,
    )
    # Distinct per-batch boolean masks [B, 1, T, T]:
    # batch 0: causal; batch 1: causal with last 2 keys masked out; batch 2: sliding window 2
    t_idx = torch.arange(T)[:, None]
    s_idx = torch.arange(T)[None, :]
    m0 = s_idx <= t_idx
    m1 = (s_idx <= t_idx) & (s_idx < T - 2)
    m2 = (s_idx <= t_idx) & (s_idx > t_idx - 2)
    mask = torch.stack((m0, m1, m2), dim=0).unsqueeze(1)  # [3, 1, T, T], bool

    x = torch.randn(B, T, d, requires_grad=True)
    out, _ov, _ql, _kl, info = _conservative_attention(
        x,
        spec,
        mode=mode,  # type: ignore[arg-type]
        look_nodes=48,
        mask=mask,
        capture_internals=True,
    )
    assert out.shape == (B, T, d)

    # Forward parity against independent single-item reference
    with torch.no_grad():
        for b in range(B):
            out_b, _, _, _, _ = _conservative_attention(
                x[b : b + 1].detach(),
                spec,
                mode="freeze_routing",
                look_nodes=48,
                mask=mask[b : b + 1],
            )
            assert torch.allclose(out[b : b + 1].detach(), out_b, atol=1e-6, rtol=1e-6)
        # Masked-out attention weights must be strictly zero
        assert float(info["A"][~mask.expand_as(info["A"])].abs().max().item()) == 0.0

    # Exact Euler conservation per batch element
    G = torch.randn_like(out)
    (gx,) = torch.autograd.grad(out, (x,), G)
    for b in range(B):
        target_b = float((out[b].detach() * G[b]).sum().item())
        euler_b = float((x[b].detach() * gx[b]).sum().item())
        assert abs(euler_b - target_b) < 1e-5, f"mode={mode} batch={b}: err={abs(euler_b - target_b):.3e}"

    # Verify masked-out keys in batch 1 (indices T-2, T-1) have zero gradient from any query
    x2 = x.detach().clone().requires_grad_(True)
    out2, _, _, _, _ = _conservative_attention(x2, spec, mode=mode, look_nodes=48, mask=mask)  # type: ignore[arg-type]
    G2 = torch.zeros_like(out2)
    G2[1, : T - 2] = torch.randn(T - 2, d)
    (gx2,) = torch.autograd.grad(out2, (x2,), G2)
    assert float(gx2[1, T - 2 :].abs().max().item()) == 0.0
