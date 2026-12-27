"""FP64 brute-force autograd Jacobian parity and exact JVP/VJP transpose tests across all architectures."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import relp
from relp.layers import (
    DenseMLP,
    jvp,
    linearize,
    mlp_bmm_jvp,
    mlp_bmm_vjp,
    mlp_chunk_jvp,
    mlp_chunk_vjp,
    rows,
    slice_mlp,
    stack_jvp,
    stack_vjp,
)
from relp.layers.deltanet import delta_pattern
from relp.layers.mlp import _contract_rows
from relp.ops import relp_forward_spec
from relp.rules import Rules, relp_rules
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


def _make_norm(d: int, g: torch.Generator, *, centred: bool = False, weightless: bool = False, bias: bool = False) -> NormSpec:
    w = None if weightless else (1.0 + _randn((d,), g, 0.2))
    b = _randn((d,), g, 0.1) if (centred and bias) else None
    return NormSpec(weight=w, eps=1e-6, centred=centred, bias=b)


def _make_dense_mlp(d: int, d_ff: int, g: torch.Generator, *, act: str = "silu", gated: bool = True, bias: bool = False) -> DenseMLPSpec:
    return DenseMLPSpec(
        wg=_randn((d_ff, d), g),
        wu=_randn((d_ff, d), g) if gated else None,
        wd=_randn((d, d_ff), g),
        act_name=act,
        bg=_randn((d_ff,), g, 0.1) if bias else None,
        bu=_randn((d_ff,), g, 0.1) if (gated and bias) else None,
        bd=_randn((d,), g, 0.1) if bias else None,
    )


def _make_moe(d: int, d_ff: int, E: int, k: int, g: torch.Generator, *, norm_topk: bool = True, shared: bool = True, shared_gate: bool = True) -> MoESpec:
    sh = _make_dense_mlp(d, d_ff, g) if shared else None
    sg = _randn((1, d), g) if (shared and shared_gate) else None
    return MoESpec(
        router_w=_randn((E, d), g, 0.5),
        top_k=k,
        norm_topk_prob=norm_topk,
        gate_up_proj=_randn((E, 2 * d_ff, d), g),
        down_proj=_randn((E, d, d_ff), g),
        act_name="silu",
        shared_expert=sh,
        shared_expert_gate_w=sg,
    )


def _make_attn(
    d: int,
    Hq: int,
    Hk: int,
    hd: int,
    T_max: int,
    g: torch.Generator,
    *,
    fused: str | None = None,
    k_eq_v: bool = False,
    gate_in_q: bool = False,
    separate_gate: bool = False,
    q_norm: bool = False,
    k_norm: bool = False,
    whole_proj_qk_norm: bool = False,
    v_norm_weightless: bool = False,
    qk_silu: bool = False,
    bilinear: bool = False,
    causal: bool = True,
    sliding_window: int | None = None,
    logit_softcap: float | None = None,
    key_shift_dims: int = 0,
    pos_bias: bool = False,
    rope_dim: int | None = None,
    bias: bool = False,
) -> AttentionSpec:
    rd = hd if rope_dim is None else rope_dim
    rope_tables = _make_rope(T_max, rd) if rd > 0 else None
    wo = _randn((d, Hq * hd), g)
    bo = _randn((d,), g, 0.1) if bias else None
    if fused is not None:
        assert Hq == Hk
        wqkv = _randn((3 * Hq * hd, d), g)
        bqkv = _randn((3 * Hq * hd,), g, 0.1) if bias else None
        wq = wk = wv = w_gate = bq = bk = bv = b_gate = None
        layout = "chunked" if fused == "chunked" else "interleaved"
    else:
        wqkv = bqkv = None
        layout = "interleaved"
        wq_rows = 2 * Hq * hd if gate_in_q else Hq * hd
        wq = _randn((wq_rows, d), g)
        wk = _randn((Hk * hd, d), g)
        wv = None if k_eq_v else _randn((Hk * hd, d), g)
        w_gate = _randn((Hq * hd, d), g) if separate_gate else None
        bq = _randn((wq_rows,), g, 0.1) if bias else None
        bk = _randn((Hk * hd,), g, 0.1) if bias else None
        bv = None if (k_eq_v or not bias) else _randn((Hk * hd,), g, 0.1)
        b_gate = _randn((Hq * hd,), g, 0.1) if (separate_gate and bias) else None

    qn = _make_norm(Hq * hd if whole_proj_qk_norm else hd, g) if q_norm else None
    kn = _make_norm(Hk * hd if whole_proj_qk_norm else hd, g) if k_norm else None
    vn = NormSpec(weight=None, eps=1e-6) if v_norm_weightless else None
    B_mat = (torch.eye(hd, dtype=DTYPE).unsqueeze(0).expand(Hq, hd, hd).clone() + _randn((Hq, hd, hd), g, 0.15)) if bilinear else None
    pb = _randn((Hq, T_max, T_max), g, 0.2) if pos_bias else None

    return AttentionSpec(
        wo=wo,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        wq=wq,
        wk=wk,
        wv=wv,
        wqkv=wqkv,
        wqkv_layout=layout,
        bq=bq,
        bk=bk,
        bv=bv,
        bqkv=bqkv,
        bo=bo,
        w_gate=w_gate,
        b_gate=b_gate,
        gate_in_q=gate_in_q,
        q_norm=qn,
        k_norm=kn,
        v_norm=vn,
        qk_silu=qk_silu,
        B=B_mat,
        causal=causal,
        sliding_window=sliding_window,
        logit_softcap=logit_softcap,
        key_shift_dims=key_shift_dims,
        pos_bias=pb,
        rope_tables=rope_tables,
    )


def _make_deltanet(
    d: int,
    Hk: int,
    Hv: int,
    dk: int,
    dv: int,
    K_conv: int,
    g: torch.Generator,
    *,
    gate_act: str = "silu",
    beta_scale: float = 1.0,
    bilinear: bool = False,
    weightless_out_norm: bool = False,
) -> DeltaNetSpec:
    C = 2 * Hk * dk + Hv * dv
    out_norm = None if weightless_out_norm else _make_norm(dv, g)
    B_mat = (torch.eye(dk, dtype=DTYPE).unsqueeze(0).expand(Hk, dk, dk).clone() + _randn((Hk, dk, dk), g, 0.15)) if bilinear else None
    return DeltaNetSpec(
        w_qkv=_randn((C, d), g),
        w_z=_randn((Hv * dv, d), g),
        w_a=_randn((Hv, d), g),
        w_b=_randn((Hv, d), g),
        w_out=_randn((d, Hv * dv), g),
        conv_w=_randn((C, K_conv), g, 0.3),
        A_log=_randn((Hv,), g, 0.2),
        dt_bias=_randn((Hv,), g, 0.2),
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=out_norm,
        B=B_mat,
        gate_act="sigmoid" if gate_act == "sigmoid" else "silu",
        beta_scale=beta_scale,
        eps=1e-6,
    )


def _make_router(d: int, n_src: int, g: torch.Generator) -> RouterSpec:
    return RouterSpec(query=_randn((d,), g, 0.4), bias=_randn((n_src,), g, 0.2), eps=1e-6)


def _autograd_jvp_vjp(
    spec: StackSpec,
    emb: torch.Tensor,
    tangent_valid: torch.Tensor,
    cotangent_valid: torch.Tensor,
    *,
    skip_first: int,
    drop_last: bool,
    rules: Rules,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Brute-force autograd JVP (via finite-directional reverse or jacfwd/vjp) at valid positions."""
    emb_eff = emb[:-1] if (drop_last and emb.ndim == 2) else (emb[:, :-1] if drop_last else emb)
    unbatched = emb_eff.ndim == 2
    B = 1 if unbatched else emb_eff.shape[0]
    T = emb_eff.shape[0] if unbatched else emb_eff.shape[1]
    d = emb_eff.shape[-1]
    N = T - skip_first

    # Build full perturbation tensor [B, T, d] nonzero only at S:
    k_dir = tangent_valid.shape[0]
    emb_b = emb_eff.unsqueeze(0) if unbatched else emb_eff

    # Compute exact JVP via directional reverse-mode Jacobian or per-output grad?
    # Using exact full Jacobian over valid positions [B*N*d, B*N*d] is fast for small (B*N*d <= 128)!
    x_leaf = emb_b.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        y = relp_forward_spec(
            spec,
            x_leaf,
            rules=rules,
            is_embeds=True,
            inject_resid=inject_resid,
        )  # [B, T, d]
        y_valid = y[:, skip_first:].reshape(B * N, d)

        # VJP for each cotangent direction [k_dir, B*N, d]:
        vjp_rows: list[torch.Tensor] = []
        for idx in range(k_dir):
            scalar = (y_valid * cotangent_valid[idx]).sum()
            grad_x = torch.autograd.grad(scalar, x_leaf, retain_graph=True)[0]
            vjp_rows.append(grad_x[:, skip_first:].reshape(B * N, d))
        ag_vjp = torch.stack(vjp_rows, dim=0)

        # Exact JVP via full Jacobian rows (or dual-number / double-vjp):
        # Compute every coordinate of y_valid's gradient wrt x_valid -> full J [M, M]
        M = B * N * d
        y_flat = y_valid.reshape(M)
        J_rows: list[torch.Tensor] = []
        for m_i in range(M):
            grad_x = torch.autograd.grad(y_flat[m_i], x_leaf, retain_graph=(m_i + 1 < M))[0]
            J_rows.append(grad_x[:, skip_first:].reshape(M))
        J = torch.stack(J_rows, dim=0)  # [M, M]
        ag_jvp = (tangent_valid.reshape(k_dir, M) @ J.T).reshape(k_dir, B * N, d)

    return ag_jvp, ag_vjp


def _assert_parity(
    spec: StackSpec,
    emb: torch.Tensor,
    *,
    rules: Rules,
    skip_first: int = 2,
    drop_last: bool = True,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    atol: float = 1e-10,
) -> None:
    g = _gen(999)
    maps = linearize(
        spec,
        emb,
        skip_first=skip_first,
        drop_last=drop_last,
        rules=rules,
        inject_resid=inject_resid,
    )
    N_tot, d, _ = rows(maps)
    k_dir = 3
    X = _randn((k_dir, N_tot, d), g, 1.0)
    G = _randn((k_dir, N_tot, d), g, 1.0)

    out_jvp = stack_jvp(maps, X)
    out_vjp = stack_vjp(maps, G)

    # 1. Exact transpose identity: <jvp(X), G> == <X, vjp(G)>
    lhs = (out_jvp * G).sum(dim=(1, 2))
    rhs = (X * out_vjp).sum(dim=(1, 2))
    assert torch.allclose(lhs, rhs, atol=atol, rtol=1e-10), f"transpose mismatch: {(lhs - rhs).abs().max().item()}"

    # 2. Exact match against brute-force autograd Jacobian of relp_forward_spec!
    ag_jvp, ag_vjp = _autograd_jvp_vjp(
        spec,
        emb,
        X,
        G,
        skip_first=skip_first,
        drop_last=drop_last,
        rules=rules,
        inject_resid=inject_resid,
    )
    assert torch.allclose(out_jvp, ag_jvp, atol=atol, rtol=1e-10), (
        f"JVP mismatch ({rules}): max diff {(out_jvp - ag_jvp).abs().max().item():.3e}"
    )
    assert torch.allclose(out_vjp, ag_vjp, atol=atol, rtol=1e-10), (
        f"VJP mismatch ({rules}): max diff {(out_vjp - ag_vjp).abs().max().item():.3e}"
    )


def _build_architectures() -> list[tuple[str, StackSpec, torch.Tensor, int, bool]]:
    cases: list[tuple[str, StackSpec, torch.Tensor, int, bool]] = []
    d = 8
    T = 7

    # 1. Pre-norm dense with q/k norms + GQA + RoPE (Qwen3-style)
    g = _gen(1)
    spec_qwen3 = StackSpec(
        blocks=(
            BlockSpec(0, _make_attn(d, 4, 2, 2, T, g, q_norm=True, k_norm=True), _make_dense_mlp(d, 12, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
            BlockSpec(1, _make_attn(d, 4, 2, 2, T, g, q_norm=True, k_norm=True), _make_dense_mlp(d, 12, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
        ),
        d_model=d,
    )
    cases.append(("prenorm_qwen3_qknorm", spec_qwen3, _randn((T, d), g, 1.0), 2, True))

    # 2. Pre-norm dense WITHOUT q/k norms (Llama-style -> exercises _scores_norm!)
    g = _gen(2)
    spec_llama = StackSpec(
        blocks=(
            BlockSpec(0, _make_attn(d, 4, 2, 2, T, g, q_norm=False, k_norm=False), _make_dense_mlp(d, 12, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
            BlockSpec(1, _make_attn(d, 4, 2, 2, T, g, q_norm=False, k_norm=False), _make_dense_mlp(d, 12, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
        ),
        d_model=d,
    )
    cases.append(("prenorm_llama_scores_norm", spec_llama, _randn((T, d), g, 1.0), 2, True))

    # 3. Sandwich norms + layer_scalar + weightless v_norm + k_eq_v + gelu_tanh (Gemma 4-style)
    g = _gen(3)
    spec_gemma4 = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 4, 2, 2, T, g, q_norm=True, k_norm=True, v_norm_weightless=True, k_eq_v=True, sliding_window=3),
                _make_dense_mlp(d, 12, g, act="gelu_tanh"),
                n1=_make_norm(d, g),
                post1=_make_norm(d, g),
                n2=_make_norm(d, g),
                post2=_make_norm(d, g),
                scalar=torch.tensor(0.85, dtype=DTYPE),
            ),
            BlockSpec(
                1,
                _make_attn(d, 4, 2, 2, T, g, q_norm=True, k_norm=True, v_norm_weightless=True),
                _make_dense_mlp(d, 12, g, act="gelu_tanh"),
                n1=_make_norm(d, g),
                post1=_make_norm(d, g),
                n2=_make_norm(d, g),
                post2=_make_norm(d, g),
                scalar=torch.tensor(1.15, dtype=DTYPE),
            ),
        ),
        d_model=d,
    )
    cases.append(("sandwich_gemma4", spec_gemma4, _randn((T, d), g, 1.0), 2, True))

    # 4. Gemma 2 attn_logit_softcapping + zero-centred 1+w weights
    g = _gen(4)
    spec_gemma2 = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, logit_softcap=5.0, sliding_window=4),
                _make_dense_mlp(d, 12, g, act="gelu_tanh"),
                n1=_make_norm(d, g),
                post1=_make_norm(d, g),
                n2=_make_norm(d, g),
                post2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    cases.append(("gemma2_softcap", spec_gemma2, _randn((T, d), g, 1.0), 1, True))

    # 5. Outputs-only norms + whole-projection q/k norms (OLMo 3-style)
    g = _gen(5)
    spec_olmo3 = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True, whole_proj_qk_norm=True),
                _make_dense_mlp(d, 12, g),
                n1=None,
                post1=_make_norm(d, g),
                n2=None,
                post2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    cases.append(("outputs_only_olmo3", spec_olmo3, _randn((T, d), g, 1.0), 1, True))

    # 6. Parallel residual + LayerNorm + fused interleaved wqkv + ungated GELU MLP (GPT-NeoX-style)
    g = _gen(6)
    spec_neox = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, fused="interleaved", rope_dim=2, bias=True),
                _make_dense_mlp(d, 12, g, act="gelu", gated=False, bias=True),
                n1=_make_norm(d, g, centred=True, bias=True),
                n2=_make_norm(d, g, centred=True, bias=True),
                parallel=True,
            ),
        ),
        d_model=d,
    )
    cases.append(("parallel_neox_layernorm", spec_neox, _randn((T, d), g, 1.0), 1, True))

    # 7. GPT-2 chunked fused wqkv + LayerNorm + ungated gelu_tanh
    g = _gen(7)
    spec_gpt2 = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, fused="chunked", rope_dim=0, bias=True),
                _make_dense_mlp(d, 12, g, act="gelu_tanh", gated=False, bias=True),
                n1=_make_norm(d, g, centred=True, bias=True),
                n2=_make_norm(d, g, centred=True, bias=True),
            ),
        ),
        d_model=d,
    )
    cases.append(("gpt2_chunked_qkv", spec_gpt2, _randn((T, d), g, 1.0), 1, True))

    # 8. Gated attention (gate_in_q Qwen3.5 + separate w_gate Olmicro) + Daughter key_shift & pos_bias
    g = _gen(8)
    spec_gated = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, gate_in_q=True, q_norm=True, k_norm=True, rope_dim=2),
                _make_dense_mlp(d, 12, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
            BlockSpec(
                1,
                _make_attn(d, 2, 2, 4, T, g, separate_gate=True, key_shift_dims=2, pos_bias=True, rope_dim=0),
                _make_dense_mlp(d, 12, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    cases.append(("gated_attn_and_daughter", spec_gated, _randn((T, d), g, 1.0), 0, True))

    # 9. bTGA (qk_silu, B_h, bidirectional causal=False, mlp=None, plus mixer=None block)
    g = _gen(9)
    spec_btga = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, separate_gate=True, q_norm=True, k_norm=True, qk_silu=True, bilinear=True, causal=False, rope_dim=0),
                None,
                n1=_make_norm(d, g),
            ),
            BlockSpec(
                1,
                None,
                _make_dense_mlp(d, 12, g, act="relu"),
                n2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    cases.append(("btga_bidir_mlp_none", spec_btga, _randn((T, d), g, 1.0), 0, False))

    # 10. Gated DeltaNet (SiLU gate, weighted out_norm, GQA Hv > Hk)
    g = _gen(10)
    spec_gdn = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_deltanet(d, Hk=2, Hv=4, dk=4, dv=4, K_conv=3, g=g, gate_act="silu", beta_scale=1.0),
                _make_dense_mlp(d, 12, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    cases.append(("deltanet_silu", spec_gdn, _randn((T, d), g, 1.0), 2, True))

    # 11. Sprout bGDN (sigmoid gate, beta_scale=2.0, B_h, weightless out_norm=None)
    g = _gen(11)
    spec_bgdn = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_deltanet(d, Hk=2, Hv=2, dk=4, dv=4, K_conv=4, g=g, gate_act="sigmoid", beta_scale=2.0, bilinear=True, weightless_out_norm=True),
                _make_dense_mlp(d, 12, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    cases.append(("bgdn_sigmoid_negeig_weightless", spec_bgdn, _randn((T, d), g, 1.0), 2, True))

    # 12. Sparse MoE (with shared expert + shared gate, and OLMoE norm_topk_prob=False)
    g = _gen(12)
    spec_moe = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True),
                _make_moe(d, 6, E=4, k=2, g=g, norm_topk=True, shared=True, shared_gate=True),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
            BlockSpec(
                1,
                _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True),
                _make_moe(d, 6, E=4, k=2, g=g, norm_topk=False, shared=False, shared_gate=False),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    cases.append(("sparse_moe", spec_moe, _randn((T, d), g, 1.0), 2, True))

    # 13. BAR (Block Attention Residuals across 2 cells of 2 layers each + readout_router)
    g = _gen(13)
    spec_bar = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_deltanet(d, Hk=2, Hv=2, dk=4, dv=4, K_conv=3, g=g, gate_act="sigmoid", beta_scale=2.0, bilinear=True),
                _make_dense_mlp(d, 10, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
                attn_router=None,
                mlp_router=_make_router(d, 2, g),
                attn_gain=0.8,
                mlp_gain=0.9,
                opens_cell=True,
                closes_cell=False,
            ),
            BlockSpec(
                1,
                _make_attn(d, 2, 2, 4, T, g, separate_gate=True, q_norm=True, k_norm=True, qk_silu=True, bilinear=True, rope_dim=0),
                _make_dense_mlp(d, 10, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
                attn_router=_make_router(d, 2, g),
                mlp_router=_make_router(d, 2, g),
                attn_gain=0.7,
                mlp_gain=1.1,
                opens_cell=False,
                closes_cell=True,
            ),
            BlockSpec(
                2,
                _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True),
                _make_dense_mlp(d, 10, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
                attn_router=_make_router(d, 2, g),
                mlp_router=_make_router(d, 3, g),
                attn_gain=0.9,
                mlp_gain=0.85,
                opens_cell=True,
                closes_cell=True,
            ),
        ),
        d_model=d,
        readout_router=_make_router(d, 3, g),
        routing_block_size=2,
    )
    cases.append(("bar_multicell", spec_bar, _randn((T, d), g, 1.0), 1, True))

    return cases


_CASES = _build_architectures()


@pytest.mark.parametrize("name,spec,emb,skip_first,drop_last", _CASES, ids=[c[0] for c in _CASES])
@pytest.mark.parametrize("rules", ["relp", "standard"])
def test_jacobian_parity_all_architectures(
    name: str,
    spec: StackSpec,
    emb: torch.Tensor,
    skip_first: int,
    drop_last: bool,
    rules: Rules,
) -> None:
    _ = name
    _assert_parity(spec, emb, rules=rules, skip_first=skip_first, drop_last=drop_last)


@pytest.mark.parametrize("rules", ["relp", "standard"])
def test_batched_parity_against_single_doc(rules: Rules) -> None:
    """B > 1 batched [B, T, d] matches per-doc B = 1 bit-for-bit (zero cross-doc bleed)."""
    g = _gen(42)
    B, T, d = 3, 6, 8
    spec = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_deltanet(d, Hk=2, Hv=4, dk=4, dv=4, K_conv=3, g=g, gate_act="silu", beta_scale=2.0, bilinear=True),
                _make_moe(d, 6, E=4, k=2, g=g, norm_topk=True, shared=True, shared_gate=True),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
            BlockSpec(
                1,
                _make_attn(d, 2, 2, 4, T, g, separate_gate=True, key_shift_dims=2, logit_softcap=6.0),
                _make_dense_mlp(d, 12, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    emb_b = _randn((B, T, d), g, 1.0)
    skip = 1
    maps_b = linearize(spec, emb_b, skip_first=skip, drop_last=True, rules=rules)
    N_tot, _, _ = rows(maps_b)
    N_doc = N_tot // B
    X_b = _randn((2, N_tot, d), g, 1.0)
    G_b = _randn((2, N_tot, d), g, 1.0)

    jvp_b = stack_jvp(maps_b, X_b).view(2, B, N_doc, d)
    vjp_b = stack_vjp(maps_b, G_b).view(2, B, N_doc, d)

    for b in range(B):
        maps_1 = linearize(spec, emb_b[b], skip_first=skip, drop_last=True, rules=rules)
        jvp_1 = stack_jvp(maps_1, X_b.view(2, B, N_doc, d)[:, b])
        vjp_1 = stack_vjp(maps_1, G_b.view(2, B, N_doc, d)[:, b])
        assert torch.allclose(jvp_b[:, b], jvp_1, atol=1e-11, rtol=1e-11)
        assert torch.allclose(vjp_b[:, b], vjp_1, atol=1e-11, rtol=1e-11)

    # Also verify batched autograd Jacobian parity directly!
    _assert_parity(spec, emb_b, rules=rules, skip_first=skip, drop_last=True)


def test_short_sequence_skip_first_zero() -> None:
    """Short sequence T=5 with skip_first=0 works for both drop_last=True and drop_last=False."""
    g = _gen(77)
    T, d = 5, 8
    spec = StackSpec(
        blocks=(
            BlockSpec(0, _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True), _make_dense_mlp(d, 10, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
        ),
        d_model=d,
    )
    emb = _randn((T, d), g, 1.0)
    _assert_parity(spec, emb, rules="relp", skip_first=0, drop_last=True)
    _assert_parity(spec, emb, rules="relp", skip_first=0, drop_last=False)
    _assert_parity(spec, emb, rules="standard", skip_first=0, drop_last=False)


@pytest.mark.parametrize("rules", ["relp", "standard"])
def test_inject_resid_detached_bridge_parity(rules: Rules) -> None:
    """inject_resid shifts the primal trajectory while staying strictly detached in JVP/VJP."""
    g = _gen(88)
    T, d = 6, 8
    spec = StackSpec(
        blocks=(
            BlockSpec(0, _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True), _make_dense_mlp(d, 10, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
            BlockSpec(1, _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True), _make_dense_mlp(d, 10, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
        ),
        d_model=d,
    )
    emb = _randn((T, d), g, 1.0)
    inj = {
        (0, "attn"): _randn((T, d), g, 0.5),
        (0, "mlp"): _randn((T, d), g, 0.5),
        (1, "attn"): _randn((T, d), g, 0.5),
    }
    # Confirm injection actually changes the linearized Jacobian relative to uninjected primal
    m_plain = linearize(spec, emb, skip_first=1, drop_last=True, rules=rules)
    m_inj = linearize(spec, emb, skip_first=1, drop_last=True, rules=rules, inject_resid=inj)
    X = _randn((2, rows(m_plain)[0], d), g, 1.0)
    assert not torch.allclose(stack_jvp(m_plain, X), stack_jvp(m_inj, X), atol=1e-4)
    # Confirm exact parity with autograd relp_forward_spec!
    _assert_parity(spec, emb, rules=rules, skip_first=1, drop_last=True, inject_resid=inj)


def test_mlp_chunk_and_bmm_parity() -> None:
    """Tiled contracted MLP JVP/VJP (mlp_chunk_* and mlp_bmm_*) match uncontracted layer maps."""
    g = _gen(101)
    T, d = 7, 8
    spec = StackSpec(
        blocks=(
            BlockSpec(
                0,
                _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True),
                _make_dense_mlp(d, 14, g),
                n1=_make_norm(d, g),
                n2=_make_norm(d, g),
                post2=_make_norm(d, g),
            ),
        ),
        d_model=d,
    )
    emb = _randn((T, d), g, 1.0)
    for rules_mode in ("relp", "standard"):
        maps = linearize(spec, emb, skip_first=1, drop_last=True, rules=rules_mode)
        m = maps[0]
        N, _, _ = rows(maps)
        X = _randn((d, N, d), g, 1.0)
        G = _randn((d, N, d), g, 1.0)
        out_ref, mid_ref = jvp(m, X)
        z_ref = out_ref - mid_ref
        chunk = slice_mlp(m, 0, N)
        z_chunk = mlp_chunk_jvp(chunk, mid_ref)
        assert torch.allclose(z_chunk, z_ref, atol=1e-11, rtol=1e-11)

        assert isinstance(m.mlp, DenseMLP)
        fold_in = rules_mode == "relp" and m.n2 is not None and not m.n2.c
        M = _contract_rows(m.mlp, m.n2.a if (fold_in and m.n2 is not None) else None)
        assert torch.allclose(mlp_bmm_jvp(chunk, M, mid_ref), z_ref, atol=1e-11, rtol=1e-11)

        # Transpose check for chunk VJP
        gm_chunk = mlp_chunk_vjp(chunk, G)
        gm_bmm = mlp_bmm_vjp(chunk, M, G)
        assert torch.allclose(gm_chunk, gm_bmm, atol=1e-11, rtol=1e-11)
        lhs = (z_chunk * G).sum()
        rhs = (mid_ref * gm_chunk).sum()
        assert torch.allclose(lhs, rhs, atol=1e-11, rtol=1e-11)


def test_cov_callback_sites_and_shapes() -> None:
    """cov_callback receives (site, layer_idx, hidden [B*N, d], centred) for every norm site."""
    g = _gen(102)
    B, T, d = 2, 6, 8
    spec = StackSpec(
        blocks=(
            BlockSpec(0, _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True), _make_dense_mlp(d, 10, g), n1=_make_norm(d, g, centred=True), n2=_make_norm(d, g)),
            BlockSpec(1, _make_attn(d, 2, 2, 4, T, g, q_norm=True, k_norm=True), _make_dense_mlp(d, 10, g), n1=_make_norm(d, g), n2=_make_norm(d, g)),
        ),
        d_model=d,
        final_norm=_make_norm(d, g, centred=True),
    )
    seen: list[tuple[str, int, tuple[int, ...], bool]] = []

    def cb(site: str, layer_idx: int, hidden: torch.Tensor, centred: bool) -> None:
        seen.append((site, layer_idx, tuple(hidden.shape), centred))

    linearize(spec, _randn((B, T, d), g), skip_first=1, drop_last=True, cov_callback=cb)
    expected_rows = B * (T - 1 - 1)
    assert seen == [
        ("in", 0, (expected_rows, d), True),
        ("mid", 0, (expected_rows, d), False),
        ("in", 1, (expected_rows, d), False),
        ("mid", 1, (expected_rows, d), False),
        ("in", 2, (expected_rows, d), True),
    ]


def test_delta_pattern_matches_primal() -> None:
    """delta_pattern unrolled mixing matrix A reproduces DeltaNet primal output exactly."""
    g = _gen(103)
    B, T, d = 2, 6, 8
    spec = _make_deltanet(d, Hk=2, Hv=4, dk=4, dv=4, K_conv=3, g=g, gate_act="sigmoid", beta_scale=2.0, bilinear=True, weightless_out_norm=True)
    x = _randn((B, T, d), g, 1.0)
    pat = delta_pattern(spec, x, need_gate=True, need_u=True)
    assert pat.gate is not None and pat.u is not None
    v = F.silu(pat.c).split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)[2].view(B, T, 4, 4)
    o = torch.einsum("bhts,bshd->bthd", pat.A, v)
    out_pat = F.linear((o * pat.gate).reshape(B, T, -1), spec.w_out)
    out_op = relp.relp_deltanet(x, spec, rules="standard")
    assert torch.allclose(out_pat, out_op, atol=1e-12, rtol=1e-12)


def test_relp_rules_context_manager_parity() -> None:
    """relp_rules(model, rules=...) context manager matches hand-written linearize on nn.Module."""

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=DTYPE))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return x * r * self.weight

    class _SwiGLU(nn.Module):
        def __init__(self, d: int, f: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, f, bias=False, dtype=DTYPE)
            self.up_proj = nn.Linear(d, f, bias=False, dtype=DTYPE)
            self.down_proj = nn.Linear(f, d, bias=False, dtype=DTYPE)
            self.act_fn = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _Attn(nn.Module):
        def __init__(self, d: int, h: int) -> None:
            super().__init__()
            self.head_dim = d // h
            self.scaling = self.head_dim**-0.5
            self.num_key_value_groups = 1
            self.is_causal = True
            self.q_proj = nn.Linear(d, d, bias=False, dtype=DTYPE)
            self.k_proj = nn.Linear(d, d, bias=False, dtype=DTYPE)
            self.v_proj = nn.Linear(d, d, bias=False, dtype=DTYPE)
            self.o_proj = nn.Linear(d, d, bias=False, dtype=DTYPE)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            H, hd = D // self.head_dim, self.head_dim
            q = self.q_proj(x).view(B, T, H, hd).transpose(1, 2)
            k = self.k_proj(x).view(B, T, H, hd).transpose(1, 2)
            v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)
            scores = (q @ k.transpose(-1, -2)) * self.scaling
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            scores = scores.masked_fill(mask, float("-inf"))
            o = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, D)
            return self.o_proj(o)

    class _Layer(nn.Module):
        def __init__(self, d: int, f: int, h: int) -> None:
            super().__init__()
            self.input_layernorm = _RMSNorm(d)
            self.self_attn = _Attn(d, h)
            self.post_attention_layernorm = _RMSNorm(d)
            self.mlp = _SwiGLU(d, f)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.self_attn(self.input_layernorm(x))
            return h + self.mlp(self.post_attention_layernorm(h))

    class _Stack(nn.Module):
        def __init__(self, d: int, f: int, h: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, d, dtype=DTYPE)
            self.layers = nn.ModuleList([_Layer(d, f, h), _Layer(d, f, h)])
            self.norm = _RMSNorm(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for lay in self.layers:
                x = lay(x)
            return x

    torch.manual_seed(123)
    model = _Stack(d=8, f=12, h=2)
    T = 6
    emb = torch.randn(1, T, 8, dtype=DTYPE)
    G = torch.randn(2, T - 1, 8, dtype=DTYPE)

    for mode in ("relp", "standard"):
        maps = linearize(model, emb[0], skip_first=0, drop_last=True, rules=mode)
        vjp_hand = stack_vjp(maps, G)
        x_in = emb[:, :-1].detach().clone().requires_grad_(True)
        with relp_rules(model, rules=mode), torch.enable_grad():
            y = model(x_in)[0]  # [T-1, d]
            g0 = torch.autograd.grad((y * G[0]).sum(), x_in, retain_graph=True)[0][0]
            g1 = torch.autograd.grad((y * G[1]).sum(), x_in)[0][0]
        vjp_ctx = torch.stack((g0, g1), dim=0)
        assert torch.allclose(vjp_hand, vjp_ctx, atol=1e-11, rtol=1e-11)
        # Ensure clean unpatching after exiting context manager
        for m in model.modules():
            assert "forward" not in m.__dict__
