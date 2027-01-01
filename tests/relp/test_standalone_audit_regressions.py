"""Regression tests for the Standalone Performance & Correctness Audit findings in ``relp``."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from relp.adapters import from_module
from relp.conservative import (
    _FreezeRoutingAttnFn,
    _GroupedLinearWorkFn,
    _RelpGatedHalfFn,
    _conservative_attention,
    _conservative_mlp,
    _looks_softmax,
    begin_trace,
)
from relp.layers.attention import _attention_primal, _attn_jvp, _attn_vjp
from relp.layers.compose import _run, jvp, linearize, mix_jvp, mix_vjp, offload, resident, stack_jvp, stack_vjp, vjp
from relp.layers.deltanet import _chunks, _decay_mask, _delta_jvp, _delta_primal, _delta_vjp
from relp.layers.norms import Attention, DeltaNet, DenseMLP
from relp.ops import relp_act, relp_forward_spec, relp_half
from relp.rules import relp_rules
from relp.spec import (
    AttentionSpec,
    BlockSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    NormSpec,
    RouterSpec,
    StackSpec,
)


def _walk_saved_tensors(root: torch.Tensor) -> tuple[list[Any], list[torch.Tensor]]:
    """Collect all autograd ``Node``s and saved tensors reachable from ``root``."""
    nodes: list[Any] = []
    saved: list[torch.Tensor] = []
    if root.grad_fn is None:
        return nodes, saved
    seen: set[int] = set()
    stack: list[Any] = [root.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        nodes.append(fn)
        st = getattr(fn, "saved_tensors", None)
        if isinstance(st, tuple):
            for t in st:
                if isinstance(t, torch.Tensor):
                    saved.append(t)
        for attr in dir(fn):
            if attr.startswith("_saved_"):
                val = getattr(fn, attr, None)
                if isinstance(val, torch.Tensor):
                    saved.append(val)
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                stack.append(nxt)
    return nodes, saved


# ------------------------------------------------------------------ 1. Attention: p_valid=None + B>1, N_doc==1


def test_attention_no_p_valid_duplicate_and_zero_diff() -> None:
    """_attention_primal sets p_valid=None and matches materialized p_valid to exact 0.0 diff."""
    torch.manual_seed(101)
    B, T, S, Hq, Hk, hd = 2, 7, 2, 4, 2, 8
    N = T - S
    d = Hq * hd
    spec = AttentionSpec(
        wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wq=torch.randn(2 * d, d, dtype=torch.float64) * 0.2,
        wk=torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
        wv=torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        gate_in_q=True,
        logit_softcap=25.0,
        q_norm=NormSpec(weight=torch.ones(hd, dtype=torch.float64) + 0.1),
        k_norm=NormSpec(weight=torch.ones(hd, dtype=torch.float64) + 0.1),
        B=torch.eye(hd, dtype=torch.float64).unsqueeze(0).repeat(Hq, 1, 1)
        + 0.1 * torch.randn(Hq, hd, hd, dtype=torch.float64),
    )
    x = torch.randn(B, T, d, dtype=torch.float64)
    pos = torch.arange(T, dtype=torch.float64)[:, None]
    ang = pos * (1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)))[None, :]
    cos = torch.cat((ang, ang), dim=-1).cos().unsqueeze(1)
    sin = torch.cat((ang, ang), dim=-1).sin().unsqueeze(1)
    tp = 8
    mask = torch.full((1, 1, T, tp), float("-inf"), dtype=torch.float64).triu(1)

    _out, m = _attention_primal(spec, x, cos, sin, mask, S, exact=False)
    assert m.p_valid is None

    m_dup = m._replace(p_valid=m.p[..., m.s0 : m.s0 + N].contiguous())
    X = torch.randn(3, B * N, d, dtype=torch.float64)
    G = torch.randn(3, B * N, d, dtype=torch.float64)
    j1, j2 = _attn_jvp(m, X), _attn_jvp(m_dup, X)
    v1, v2 = _attn_vjp(m, G), _attn_vjp(m_dup, G)
    assert isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor)
    assert float((j1 - j2).abs().max().item()) == 0.0
    assert float((v1 - v2).abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "variant",
    ["gqa", "mha", "wqkv_chunked", "wqkv_interleaved", "gate_in_q", "key_shift"],
)
def test_attention_b_gt_1_n_doc_1_jvp_vjp_parity(variant: str) -> None:
    """B > 1, N_doc == 1 runs cleanly without view() RuntimeError and satisfies exact JVP/VJP adjointness."""
    torch.manual_seed(102)
    B, T, S, hd = 2, 5, 4, 8
    Hq = 4 if variant in ("gqa", "gate_in_q") else 2
    Hk = 2
    d = Hq * hd

    if variant == "wqkv_chunked":
        spec = AttentionSpec(
            wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wqkv=torch.randn(3 * d, d, dtype=torch.float64) * 0.2,
            wqkv_layout="chunked",
            n_heads=Hq,
            n_kv_heads=Hk,
            head_dim=hd,
            scaling=hd**-0.5,
        )
    elif variant == "wqkv_interleaved":
        spec = AttentionSpec(
            wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wqkv=torch.randn(3 * d, d, dtype=torch.float64) * 0.2,
            wqkv_layout="interleaved",
            n_heads=Hq,
            n_kv_heads=Hk,
            head_dim=hd,
            scaling=hd**-0.5,
        )
    else:
        gate_in_q = variant == "gate_in_q"
        spec = AttentionSpec(
            wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wq=torch.randn((2 if gate_in_q else 1) * d, d, dtype=torch.float64) * 0.2,
            wk=torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
            wv=torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
            n_heads=Hq,
            n_kv_heads=Hk,
            head_dim=hd,
            scaling=hd**-0.5,
            gate_in_q=gate_in_q,
            key_shift_dims=2 if variant == "key_shift" else 0,
            q_norm=NormSpec(weight=torch.ones(hd, dtype=torch.float64)),
            k_norm=NormSpec(weight=torch.ones(hd, dtype=torch.float64)),
        )

    x = torch.randn(B, T, d, dtype=torch.float64)
    pos = torch.arange(T, dtype=torch.float64)[:, None]
    ang = pos * (1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)))[None, :]
    cos = torch.cat((ang, ang), dim=-1).cos().unsqueeze(1)
    sin = torch.cat((ang, ang), dim=-1).sin().unsqueeze(1)
    mask = torch.full((1, 1, T, 8), float("-inf"), dtype=torch.float64).triu(1)

    _out, m = _attention_primal(spec, x, cos, sin, mask, S, exact=False)
    for k_dir in (1, 3):
        X = torch.randn(k_dir, B * (T - S), d, dtype=torch.float64)
        G = torch.randn(k_dir, B * (T - S), d, dtype=torch.float64)
        jx = _attn_jvp(m, X)
        vtg = _attn_vjp(m, G)
        assert isinstance(vtg, torch.Tensor)
        lhs = (jx * G).sum()
        rhs = (X * vtg).sum()
        assert float((lhs - rhs).abs().item()) < 1e-12


# ------------------------------------------------------------------ 2. Chunked _delta_primal


def _dense_delta_primal_ref(
    spec: DeltaNetSpec,
    x: torch.Tensor,
    S: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Pre-optimization dense [BHv, T, T] reference for _delta_primal."""
    B, T, _ = x.shape
    dt = spec.w_qkv.dtype
    work = torch.float64 if dt == torch.float64 else torch.float32
    hk, hv, dk, dv = spec.num_k_heads, spec.num_v_heads, spec.head_k_dim, spec.head_v_dim
    rep = hv // hk
    xdt = x.to(dt)
    wc = spec.conv_w.to(work)
    mixed = F.linear(xdt, spec.w_qkv).to(work)
    K = int(wc.shape[-1])
    xp = F.pad(mixed, (0, 0, K - 1, 0))
    c = sum((wc[:, j] * xp[:, j : j + T] for j in range(1, K)), wc[:, 0] * xp[:, :T])
    q0, k0, v = F.silu(c).split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0, k0, v = q0.view(B, T, hk, dk), k0.view(B, T, hk, dk), v.view(B, T, hv, dv)
    beta = spec.beta_scale * torch.sigmoid(F.linear(xdt, spec.w_b).to(work))
    g = -spec.A_log.to(work).exp() * F.softplus(F.linear(xdt, spec.w_a).to(work) + spec.dt_bias.to(work))
    qn = q0 * torch.rsqrt(q0.pow(2).sum(-1, keepdim=True) + spec.eps)
    kn = k0 * torch.rsqrt(k0.pow(2).sum(-1, keepdim=True) + spec.eps)
    if spec.B is not None:
        qn = torch.einsum("bthk,hke->bthe", qn, spec.B.to(work))
    BHv = B * hv
    qh = (qn * (dk**-0.5)).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3).reshape(BHv, T, dk)
    kh = kn.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3).reshape(BHv, T, dk)
    vh = v.permute(0, 2, 1, 3).reshape(BHv, T, dv)
    beta_h = beta.permute(0, 2, 1).reshape(BHv, T)
    gc = g.permute(0, 2, 1).reshape(BHv, T).cumsum(dim=-1)
    gam, strict = _decay_mask(gc, gc, 0)
    W = (qh @ kh.mT) * gam
    Cm = (kh @ kh.mT) * gam * strict
    L = torch.eye(T, device=x.device, dtype=work) + beta_h[..., None] * Cm
    u = torch.linalg.solve_triangular(L, beta_h[..., None] * vh, upper=False, unitriangular=True)
    o = W @ u
    tp = -(-T // 32) * 32
    pad_t = tp - T
    q_pad = F.pad(qh, (0, 0, 0, pad_t))
    k_pad = F.pad(kh, (0, 0, 0, pad_t))
    u_pad = F.pad(u, (0, 0, 0, pad_t))
    vmc_pad = F.pad(vh - Cm @ u, (0, 0, 0, pad_t))
    gp = torch.cat((gc, gc[:, -1:].expand(BHv, pad_t)), dim=-1)
    bp = F.pad(beta_h, (0, pad_t))
    chunks = _chunks(gp, q_pad, k_pad, u_pad, bp)
    return o, u_pad, vmc_pad, chunks


@pytest.mark.parametrize("T", [1, 7, 32, 33, 64, 131])
@pytest.mark.parametrize("beta_scale", [1.0, 2.0])
@pytest.mark.parametrize("with_B", [False, True])
def test_deltanet_chunked_primal_exact_parity_fp64(T: int, beta_scale: float, with_B: bool) -> None:
    """Chunked _delta_primal matches dense [BHv, T, T] reference to <1e-12 in FP64 across all lengths."""
    torch.manual_seed(200 + T)
    B, d, Hk, Hv, dk, dv, K = 2, 12, 2, 4, 4, 4, 3
    C = 2 * Hk * dk + Hv * dv
    B_mat = (
        torch.eye(dk, dtype=torch.float64).unsqueeze(0).repeat(Hk, 1, 1)
        + 0.1 * torch.randn(Hk, dk, dk, dtype=torch.float64)
        if with_B
        else None
    )
    spec = DeltaNetSpec(
        w_qkv=torch.randn(C, d, dtype=torch.float64) * 0.2,
        w_z=torch.randn(Hv * dv, d, dtype=torch.float64) * 0.2,
        w_a=torch.randn(Hv, d, dtype=torch.float64) * 0.2,
        w_b=torch.randn(Hv, d, dtype=torch.float64) * 0.2,
        w_out=torch.randn(d, Hv * dv, dtype=torch.float64) * 0.2,
        conv_w=torch.randn(C, K, dtype=torch.float64) * 0.2,
        A_log=torch.randn(Hv, dtype=torch.float64) * 0.2,
        dt_bias=torch.randn(Hv, dtype=torch.float64) * 0.2,
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=dk,
        head_v_dim=dv,
        out_norm=NormSpec(weight=torch.ones(dv, dtype=torch.float64) + 0.1),
        B=B_mat,
        beta_scale=beta_scale,
    )
    x = torch.randn(B, T, d, dtype=torch.float64)
    S = min(2, T - 1)

    orig_eye = torch.eye
    max_eye_size = 0

    def _tracked_eye(n: int, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal max_eye_size
        max_eye_size = max(max_eye_size, int(n))
        return orig_eye(n, *args, **kwargs)

    with patch("torch.eye", side_effect=_tracked_eye):
        _out, m = _delta_primal(spec, x, S, exact=False)

    assert max_eye_size <= 32, f"_delta_primal allocated eye({max_eye_size}) > CHUNK=32"

    _o_ref, u_ref, vmc_ref, (hku_ref, tinv_ref, qkd_ref, kkd_ref, qh_ref, kh_ref) = _dense_delta_primal_ref(
        spec, x, S
    )
    assert float((m.u - u_ref).abs().max().item()) < 1e-12
    assert float((m.vmc - vmc_ref).abs().max().item()) < 1e-12
    assert float((m.hku - hku_ref).abs().max().item()) < 1e-12
    assert float((m.tinv - tinv_ref).abs().max().item()) < 1e-12
    assert float((m.qkd - qkd_ref).abs().max().item()) < 1e-12
    assert float((m.kkd - kkd_ref).abs().max().item()) < 1e-12
    assert float((m.qh - qh_ref).abs().max().item()) < 1e-12
    assert float((m.kh - kh_ref).abs().max().item()) < 1e-12

    if T == 131 and beta_scale == 2.0 and with_B:
        N = T - S
        X = torch.randn(2, B * N, d, dtype=torch.float64)
        G = torch.randn(2, B * N, d, dtype=torch.float64)
        jx = _delta_jvp(m, X)
        vtg = _delta_vjp(m, G)
        assert isinstance(vtg, torch.Tensor)
        assert float(((jx * G).sum() - (X * vtg).sum()).abs().item()) < 1e-11


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-5)])
def test_deltanet_chunked_primal_parity_fp32_bf16(dtype: torch.dtype, tol: float) -> None:
    """Chunked _delta_primal matches dense formula to <1e-5 in FP32 work precision for FP32/BF16 weights."""
    torch.manual_seed(299)
    B, T, d, Hk, Hv, dk, dv, K = 2, 70, 12, 2, 4, 4, 4, 3
    C = 2 * Hk * dk + Hv * dv
    spec = DeltaNetSpec(
        w_qkv=(torch.randn(C, d) * 0.2).to(dtype),
        w_z=(torch.randn(Hv * dv, d) * 0.2).to(dtype),
        w_a=(torch.randn(Hv, d) * 0.2).to(dtype),
        w_b=(torch.randn(Hv, d) * 0.2).to(dtype),
        w_out=(torch.randn(d, Hv * dv) * 0.2).to(dtype),
        conv_w=(torch.randn(C, K) * 0.2).to(dtype),
        A_log=(torch.randn(Hv) * 0.2).to(dtype),
        dt_bias=(torch.randn(Hv) * 0.2).to(dtype),
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=dk,
        head_v_dim=dv,
        beta_scale=2.0,
    )
    x = torch.randn(B, T, d, dtype=torch.float32)
    _out, m = _delta_primal(spec, x, S=4, exact=False)
    _o_ref, u_ref, vmc_ref, (hku_ref, tinv_ref, qkd_ref, kkd_ref, qh_ref, kh_ref) = _dense_delta_primal_ref(
        spec, x, S=4
    )
    assert float((m.u - u_ref).abs().max().item()) < tol
    assert float((m.vmc - vmc_ref).abs().max().item()) < tol
    assert float((m.hku - hku_ref).abs().max().item()) < tol
    assert float((m.tinv - tinv_ref).abs().max().item()) < tol
    assert float((m.qkd - qkd_ref).abs().max().item()) < tol
    assert float((m.kkd - kkd_ref).abs().max().item()) < tol
    assert float((m.qh - qh_ref).abs().max().item()) < tol
    assert float((m.kh - kh_ref).abs().max().item()) < tol


# ------------------------------------------------------------------ 3. Freeze-routing & head-chunked slots attention


@pytest.mark.parametrize("k_eq_v", [False, True])
@pytest.mark.parametrize("capture_internals", [False, True])
def test_freeze_routing_attn_zero_saved_tt_no_qk_grad_and_exact_parity(
    k_eq_v: bool,
    capture_internals: bool,
) -> None:
    """mode='freeze_routing' saves zero [B, Hq, T, T] tensors, wraps Q/K/gate in no_grad, and matches FP64 reference."""
    torch.manual_seed(301)
    B, T, Hq, Hk, hd = 2, 12, 6, 2, 4
    d = Hq * hd
    spec = AttentionSpec(
        wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wq=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wk=torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
        wv=None if k_eq_v else torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
        w_gate=torch.randn(d, d, dtype=torch.float64) * 0.2,
        q_norm=NormSpec(weight=torch.ones(hd, dtype=torch.float64) + 0.1),
        k_norm=NormSpec(weight=torch.ones(hd, dtype=torch.float64) + 0.1),
        v_norm=NormSpec(weight=None, eps=1e-6),
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        logit_softcap=20.0,
        causal=True,
    )
    x = torch.randn(B, T, d, dtype=torch.float64, requires_grad=True)
    out, _ov, ql, kl, info = _conservative_attention(
        x, spec, mode="freeze_routing", look_nodes=16, mask=None, capture_internals=capture_internals
    )
    assert ql is None and kl is None
    if capture_internals:
        assert "A" in info and info["A"].shape == (B, Hq, T, T) and not info["A"].requires_grad

    nodes, saved = _walk_saved_tensors(out)
    node_names = [type(n).__name__ for n in nodes]
    assert "_FreezeRoutingAttnFnBackward" in node_names
    # Only V (or K when k_eq_v) and O projections enter autograd: Q, K (when wv!=None), and w_gate are under no_grad!
    assert node_names.count("_LinearWorkFnBackward") == 2
    tt_saved = [t for t in saved if t.ndim >= 2 and t.shape[-1] == T and t.shape[-2] == T]
    if capture_internals:
        # When capture_internals=True, info["A"] is already materialized and reused in backward (zero extra alloc).
        assert len(tt_saved) == 1 and tt_saved[0].data_ptr() == info["A"].data_ptr()
    else:
        assert tt_saved == [], f"Found pinned [..., T, T] tensor in freeze_routing graph: {[t.shape for t in tt_saved]}"

    # Verify exact FP64 gradient parity & Euler conservation against naive matmul(probs, v_exp)
    g_out = torch.randn_like(out)
    (gx_got,) = torch.autograd.grad(out, x, g_out)
    euler_err = float(((x * gx_got).sum() - (out * g_out).sum()).abs().item())
    assert euler_err < 1e-12

    # Reference via direct forward using detached probs
    x_ref = x.detach().clone().requires_grad_(True)
    with torch.no_grad():
        q = F.linear(x_ref, spec.wq).view(B, T, Hq, hd)  # type: ignore[arg-type]
        k = F.linear(x_ref, spec.wk).view(B, T, Hk, hd)  # type: ignore[arg-type]
        gate = F.linear(x_ref, spec.w_gate)  # type: ignore[arg-type]
        qn = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * spec.q_norm.weight  # type: ignore[union-attr]
        kn = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * spec.k_norm.weight  # type: ignore[union-attr]
        k_exp = kn.transpose(1, 2).repeat_interleave(Hq // Hk, dim=1)
        sc = torch.matmul(qn.transpose(1, 2), k_exp.transpose(-1, -2)) * spec.scaling
        sc = 20.0 * torch.tanh(sc / 20.0)
        sc = sc.masked_fill(torch.arange(T)[None, :] > torch.arange(T)[:, None], float("-inf"))
        probs = torch.softmax(sc, dim=-1)
    v_w = spec.wk if k_eq_v else spec.wv
    assert v_w is not None
    v_ref = F.linear(x_ref, v_w).view(B, T, Hk, hd)
    rv0 = torch.rsqrt(v_ref.detach().pow(2).mean(-1, keepdim=True) + 1e-6).detach()
    v_ref = v_ref * rv0
    v_exp = v_ref.transpose(1, 2).repeat_interleave(Hq // Hk, dim=1)
    o_ref = torch.matmul(probs, v_exp).transpose(1, 2).reshape(B, T, d)
    out_ref = F.linear(o_ref * torch.sigmoid(gate).detach(), spec.wo)
    (gx_ref,) = torch.autograd.grad(out_ref, x_ref, g_out)
    assert float((out - out_ref).abs().max().item()) < 1e-12
    assert float((gx_got - gx_ref).abs().max().item()) < 1e-12


def test_looks_softmax_head_chunked_gqa_parity_and_conservation() -> None:
    """Head-chunked _LooksSoftmaxFn and _conservative_attention(mode='slots') match unchunked FP64 to <1e-12."""
    torch.manual_seed(302)
    B, T, Hq, Hk, hd = 2, 10, 8, 1, 4  # g = 8 > hc = 4 exercises multi-subchunk dk/dv accumulation!
    d = Hq * hd
    pos_bias = torch.randn(1, Hq, T, T, dtype=torch.float64) * 0.1
    spec = AttentionSpec(
        wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wq=torch.randn(d, d, dtype=torch.float64) * 0.2,
        wk=torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
        wv=torch.randn(Hk * hd, d, dtype=torch.float64) * 0.2,
        n_heads=Hq,
        n_kv_heads=Hk,
        head_dim=hd,
        scaling=hd**-0.5,
        logit_softcap=15.0,
        pos_bias=pos_bias,
        causal=True,
    )
    x = torch.randn(B, T, d, dtype=torch.float64, requires_grad=True)
    g_out = torch.randn(B, T, d, dtype=torch.float64)

    # Compare head_chunk=1 vs head_chunk=4 vs unexpanded direct _looks_softmax with expanded k, v
    with patch("relp.conservative._attn_head_chunk", return_value=1):
        out_hc1, _, _, _, _ = _conservative_attention(x, spec, mode="slots", look_nodes=32, mask=None)
        (gx_hc1,) = torch.autograd.grad(out_hc1, x, g_out)

    with patch("relp.conservative._attn_head_chunk", return_value=4):
        out_hc4, _, _, _, _ = _conservative_attention(x, spec, mode="slots", look_nodes=32, mask=None)
        (gx_hc4,) = torch.autograd.grad(out_hc4, x, g_out)

    assert float((out_hc1 - out_hc4).abs().max().item()) < 1e-13
    assert float((gx_hc1 - gx_hc4).abs().max().item()) < 1e-12
    # Exact Euler conservation in FP64
    assert float(((x * gx_hc1).sum() - (out_hc1 * g_out).sum()).abs().item()) < 1e-11

    # Verify _FreezeRoutingAttnFn direct call with o_actual=None and head_chunk=1 vs 4
    q0 = torch.randn(B, Hq, T, hd, dtype=torch.float64)
    k0 = torch.randn(B, Hk, T, hd, dtype=torch.float64)
    v1 = torch.randn(B, Hk, T, hd, dtype=torch.float64, requires_grad=True)
    v4 = v1.detach().clone().requires_grad_(True)
    go_h = torch.randn(B, Hq, T, hd, dtype=torch.float64)
    with patch("relp.conservative._attn_head_chunk", return_value=1):
        o1 = _FreezeRoutingAttnFn.apply(v1, q0, k0, None, pos_bias, None, hd**-0.5, 15.0, True, None)
        assert isinstance(o1, torch.Tensor)
        (dv1,) = torch.autograd.grad(o1, v1, go_h)
    with patch("relp.conservative._attn_head_chunk", return_value=4):
        o4 = _FreezeRoutingAttnFn.apply(v4, q0, k0, None, pos_bias, None, hd**-0.5, 15.0, True, None)
        assert isinstance(o4, torch.Tensor)
        (dv4,) = torch.autograd.grad(o4, v4, go_h)
    assert float((o1 - o4).abs().max().item()) < 1e-13
    assert float((dv1 - dv4).abs().max().item()) < 1e-13

    # Verify direct _looks_softmax call with unexpanded k/v vs expanded k/v
    q_a = torch.randn(B, Hq, T, hd, dtype=torch.float64, requires_grad=True)
    k_a = torch.randn(B, Hk, T, hd, dtype=torch.float64, requires_grad=True)
    v_a = torch.randn(B, Hk, T, hd, dtype=torch.float64, requires_grad=True)
    q_b = q_a.detach().clone().requires_grad_(True)
    k_b = k_a.detach().clone().requires_grad_(True)
    v_b = v_a.detach().clone().requires_grad_(True)
    o_a = _looks_softmax(
        q_a, k_a, v_a, None, o1.detach(), hd**-0.5, 24, logit_softcap=15.0, pos_bias=pos_bias, causal=True
    )
    o_b = _looks_softmax(
        q_b,
        k_b.repeat_interleave(Hq // Hk, dim=1),
        v_b.repeat_interleave(Hq // Hk, dim=1),
        None,
        o1.detach(),
        hd**-0.5,
        24,
        logit_softcap=15.0,
        pos_bias=pos_bias,
        causal=True,
    )
    gqa = torch.autograd.grad(o_a, (q_a, k_a, v_a), go_h)
    gqb = torch.autograd.grad(o_b, (q_b, k_b, v_b), go_h)
    for ga, gb in zip(gqa, gqb):
        assert float((ga - gb).abs().max().item()) < 1e-12


# ------------------------------------------------------------------ 4. _RelpGatedHalfFn, hook-based rel, _GroupedLinearWorkFn


@pytest.mark.parametrize("act_name", ["silu", "gelu", "gelu_tanh", "relu"])
def test_relp_gated_half_fn_fp64_parity_and_bf16_saved_state(act_name: str) -> None:
    """_RelpGatedHalfFn matches relp_act+relp_half to <1e-12 in FP64 and saves 2 BF16 tensors for BF16 MLP."""
    torch.manual_seed(401)
    g = torch.randn(2, 6, 16, dtype=torch.float64, requires_grad=True)
    u = torch.randn(2, 6, 16, dtype=torch.float64, requires_grad=True)
    go = torch.randn(2, 6, 16, dtype=torch.float64)

    out_fused = _RelpGatedHalfFn.apply(g, u, act_name, torch.float64)
    assert isinstance(out_fused, torch.Tensor)
    gg_f, gu_f = torch.autograd.grad(out_fused, (g, u), go)

    g2 = g.detach().clone().requires_grad_(True)
    u2 = u.detach().clone().requires_grad_(True)
    out_ref = relp_half(relp_act(g2, act_name, rules="relp"), u2, beta=0.5, rules="relp")
    gg_r, gu_r = torch.autograd.grad(out_ref, (g2, u2), go)

    assert float((out_fused - out_ref).abs().max().item()) < 1e-13
    assert float((gg_f - gg_r).abs().max().item()) < 1e-13
    assert float((gu_f - gu_r).abs().max().item()) < 1e-13
    # Exact Euler conservation
    assert float(((g * gg_f + u * gu_f).sum() - (out_fused * go).sum()).abs().item()) < 1e-12

    # BF16 dense MLP saves ONLY 2 BF16 tensors in _RelpGatedHalfFnBackward
    d, f = 8, 16
    spec_bf16 = DenseMLPSpec(
        wg=torch.randn(f, d, dtype=torch.bfloat16) * 0.2,
        wu=torch.randn(f, d, dtype=torch.bfloat16) * 0.2,
        wd=torch.randn(d, f, dtype=torch.bfloat16) * 0.2,
        act_name=act_name,
    )
    x = torch.randn(1, 5, d, dtype=torch.float32, requires_grad=True)
    out_m, _h_m, _ = _conservative_mlp(x, spec_bf16)
    nodes, _ = _walk_saved_tensors(out_m)
    gated_nodes = [n for n in nodes if type(n).__name__ == "_RelpGatedHalfFnBackward"]
    assert len(gated_nodes) == 1
    st = gated_nodes[0].saved_tensors
    assert len(st) == 2
    assert all(t.dtype == torch.bfloat16 and t.shape == (1, 5, f) for t in st)


def test_begin_trace_hook_based_rel_without_retain_grad_bit_identical() -> None:
    """capture_grads=False computes bit-identical mlp_rel/ov_rel via hooks without calling retain_grad()."""
    torch.manual_seed(402)
    d, f, V, T = 12, 16, 24, 6

    def _blk(idx: int) -> BlockSpec:
        return BlockSpec(
            layer_idx=idx,
            mixer=AttentionSpec(
                wo=torch.randn(d, d) * 0.2,
                wq=torch.randn(d, d) * 0.2,
                wk=torch.randn(d, d) * 0.2,
                wv=torch.randn(d, d) * 0.2,
                n_heads=3,
                n_kv_heads=3,
                head_dim=4,
                scaling=0.5,
            ),
            mlp=DenseMLPSpec(
                wg=torch.randn(f, d) * 0.2,
                wu=torch.randn(f, d) * 0.2,
                wd=torch.randn(d, f) * 0.2,
                act_name="silu",
            ),
            n1=NormSpec(weight=torch.ones(d)),
            n2=NormSpec(weight=torch.ones(d)),
        )

    spec = StackSpec(
        blocks=(_blk(0), _blk(1)),
        d_model=d,
        embed_weight=torch.randn(V, d) * 0.5,
        final_norm=NormSpec(weight=torch.ones(d)),
        unembed_weight=torch.randn(V, d) * 0.5,
    )
    ids = torch.arange(T, dtype=torch.long)

    s_lean = begin_trace(spec, ids, mode="freeze_routing", capture_grads=False)
    s_full = begin_trace(spec, ids, mode="freeze_routing", capture_grads=True)

    # Lean session must NOT call retain_grad() on h_mlp or ov
    for m in s_lean.mlp_caps:
        assert m is not None and not m.retains_grad
    for o in s_lean.ov_caps:
        assert o is not None and not o.retains_grad

    # Multiple backward_target(..., retain_graph=True) calls stay clean and bit-identical
    r1_lean = s_lean.backward_target(target_token=3, retain_graph=True)
    r1_full = s_full.backward_target(target_token=3, retain_graph=True)
    r2_lean = s_lean.backward_target(target_token=7, retain_graph=True)
    r2_full = s_full.backward_target(target_token=7, retain_graph=True)
    rd_lean = s_lean.backward_target(target_tokens=(3, 7), retain_graph=False)
    rd_full = s_full.backward_target(target_tokens=(3, 7), retain_graph=False)

    # After backward, lean caps still hold NO .grad tensor
    for m in s_lean.mlp_caps:
        assert m is not None and m.grad is None
    for o in s_lean.ov_caps:
        assert o is not None and o.grad is None

    for r_l, r_f in ((r1_lean, r1_full), (r2_lean, r2_full), (rd_lean, rd_full)):
        assert r_l.conservation_error < 1e-5
        assert torch.equal(r_l.emb_relevance, r_f.emb_relevance)
        for ml, mf in zip(r_l.mlp_relevance, r_f.mlp_relevance):
            assert ml is not None and mf is not None and torch.equal(ml, mf)
        for ol, of in zip(r_l.attn_ov_relevance, r_f.attn_ov_relevance):
            assert ol is not None and of is not None and torch.equal(ol, of)

    # Verify linearity across the two retained-graph calls
    assert rd_lean.mlp_relevance[0] is not None
    assert r1_lean.mlp_relevance[0] is not None and r2_lean.mlp_relevance[0] is not None
    assert torch.allclose(
        r1_lean.mlp_relevance[0] - r2_lean.mlp_relevance[0],
        rd_lean.mlp_relevance[0],
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("w_dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_grouped_linear_work_fn_parity_and_saved_weight_dtype(w_dtype: torch.dtype, tol: float) -> None:
    """_GroupedLinearWorkFn matches per-expert F.linear in forward & backward and saves native-dtype 3D weight."""
    if not hasattr(F, "grouped_mm"):
        pytest.skip("F.grouped_mm unavailable")
    torch.manual_seed(403)
    E, M, K, N = 4, 10, 16, 32
    x = torch.randn(M, K, dtype=torch.float32, requires_grad=True)
    w = (torch.randn(E, N, K) * 0.2).to(w_dtype)  # detached native weight
    offs = torch.tensor([3, 3, 7, 10], dtype=torch.int32)
    go = torch.randn(M, N, dtype=torch.float32)

    out = _GroupedLinearWorkFn.apply(x, w, offs, torch.float32)
    assert isinstance(out, torch.Tensor)
    nodes, _ = _walk_saved_tensors(out)
    gmm_nodes = [n for n in nodes if type(n).__name__ == "_GroupedLinearWorkFnBackward"]
    assert len(gmm_nodes) == 1
    assert gmm_nodes[0].saved_tensors[0].dtype == w_dtype
    (gx,) = torch.autograd.grad(out, x, go)

    x_ref = x.detach().clone().requires_grad_(True)
    parts_out: list[torch.Tensor] = []
    s = 0
    for e, end in enumerate(offs.tolist()):
        if end > s:
            parts_out.append(F.linear(x_ref[s:end], w[e].float()))
        s = end
    out_ref = torch.cat(parts_out, dim=0)
    (gx_ref,) = torch.autograd.grad(out_ref, x_ref, go)

    assert float((out - out_ref).abs().max().item()) < tol
    assert float((gx - gx_ref).abs().max().item()) < tol


# ------------------------------------------------------------------ 5. CUDA Triton launches wrapped in torch.cuda.device


def test_cuda_triton_launches_wrapped_in_cuda_device_ast() -> None:
    """Every @triton.jit kernel launch in relp/kernels/cuda.py is lexically enclosed in torch.cuda.device(...)."""
    cuda_py = Path(__file__).resolve().parents[2] / "packages" / "relp" / "relp" / "kernels" / "cuda.py"
    tree = ast.parse(cuda_py.read_text())

    jit_kernels: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if "triton.jit" in ast.unparse(dec):
                    jit_kernels.add(node.name)
    assert len(jit_kernels) >= 15

    launches: list[tuple[int, str, bool]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.in_cuda_dev = 0

        def visit_With(self, node: ast.With) -> None:
            has_dev = any("torch.cuda.device(" in ast.unparse(item.context_expr) for item in node.items)
            if has_dev:
                self.in_cuda_dev += 1
            self.generic_visit(node)
            if has_dev:
                self.in_cuda_dev -= 1

        def visit_Call(self, node: ast.Call) -> None:
            if (
                isinstance(node.func, ast.Subscript)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in jit_kernels
            ):
                launches.append((node.lineno, node.func.value.id, self.in_cuda_dev > 0))
            self.generic_visit(node)

    _Visitor().visit(tree)
    assert len(launches) >= 19, f"Expected >= 19 Triton launch sites, found {len(launches)}"
    unwrapped = [(ln, name) for ln, name, ok in launches if not ok]
    assert unwrapped == [], f"Triton launches missing `with torch.cuda.device(...)`: {unwrapped}"


# ------------------------------------------------------------------ 6. BAR truncated max_layer, stack_vjp opens=False, gain normalization, offload leaks


def _make_bar_block(
    idx: int,
    d: int,
    f: int,
    n_attn_src: int,
    n_mlp_src: int,
    *,
    opens: bool,
    closes: bool,
    attn_gain: float = 1.0,
    mlp_gain: float = 1.0,
) -> BlockSpec:
    return BlockSpec(
        layer_idx=idx,
        mixer=AttentionSpec(
            wo=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wq=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wk=torch.randn(d, d, dtype=torch.float64) * 0.2,
            wv=torch.randn(d, d, dtype=torch.float64) * 0.2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=d // 2,
            scaling=(d // 2) ** -0.5,
        ),
        mlp=DenseMLPSpec(
            wg=torch.randn(f, d, dtype=torch.float64) * 0.2,
            wu=torch.randn(f, d, dtype=torch.float64) * 0.2,
            wd=torch.randn(d, f, dtype=torch.float64) * 0.2,
            act_name="silu",
        ),
        n1=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
        n2=NormSpec(weight=torch.ones(d, dtype=torch.float64)),
        attn_router=RouterSpec(
            query=torch.randn(d, dtype=torch.float64) * 0.2,
            bias=torch.randn(n_attn_src, dtype=torch.float64) * 0.1,
        )
        if n_attn_src > 1
        else None,
        mlp_router=RouterSpec(
            query=torch.randn(d, dtype=torch.float64) * 0.2,
            bias=torch.randn(n_mlp_src, dtype=torch.float64) * 0.1,
        ),
        opens_cell=opens,
        closes_cell=closes,
        attn_gain=attn_gain,
        mlp_gain=mlp_gain,
    )


def test_bar_truncated_max_layer_h_out_and_cov_callback() -> None:
    """Truncated BAR (_run(..., max_layer=0)) returns bank[-1]/partial (not h_mid) and passes it to cov_callback."""
    torch.manual_seed(601)
    d, f, T = 8, 12, 6
    b0 = _make_bar_block(0, d, f, n_attn_src=1, n_mlp_src=2, opens=True, closes=False)
    b1 = _make_bar_block(1, d, f, n_attn_src=2, n_mlp_src=2, opens=False, closes=True)
    spec = StackSpec(
        blocks=(b0, b1),
        d_model=d,
        readout_router=RouterSpec(query=torch.randn(d, dtype=torch.float64), bias=torch.zeros(2, dtype=torch.float64)),
    )
    x = torch.randn(1, T, d, dtype=torch.float64)

    cov_seen: dict[tuple[str, int], torch.Tensor] = {}

    def _cb(kind: str, layer_idx: int, t: torch.Tensor, centred: bool) -> None:
        cov_seen[(kind, layer_idx)] = t.clone()

    maps, h_trunc = _run(spec, x, first=0, drop_last=False, max_layer=0, cov_callback=_cb)
    assert len(maps) == 1
    assert ("mid", 0) in cov_seen and ("in", 1) in cov_seen
    # Post-layer output must NOT equal pre-MLP h_mid!
    assert float((cov_seen[("in", 1)] - cov_seen[("mid", 0)]).abs().max().item()) > 1e-3
    assert torch.equal(cov_seen[("in", 1)], h_trunc[0])

    # Matches exact 1-layer BAR forward (no readout router -> last source = partial_0)
    spec_1 = StackSpec(blocks=(b0,), d_model=d, readout_router=None)
    h_ref = relp_forward_spec(spec_1, x, rules="relp")
    assert float((h_trunc - h_ref).abs().max().item()) < 1e-12


def test_bar_stack_vjp_opens_false_adjointness_and_autograd_parity() -> None:
    """stack_vjp replays eff_opens when opens_cell=False at cell starts and matches stack_jvp & autograd to <1e-12."""
    torch.manual_seed(602)
    d, f, T = 8, 12, 6
    # Layer 0 has opens=False, closes=True -> layer 1 starts a new cell with opens=False too!
    b0 = _make_bar_block(0, d, f, n_attn_src=1, n_mlp_src=2, opens=False, closes=True)
    b1 = _make_bar_block(1, d, f, n_attn_src=2, n_mlp_src=3, opens=False, closes=False)
    b2 = _make_bar_block(2, d, f, n_attn_src=3, n_mlp_src=3, opens=False, closes=True)
    spec = StackSpec(
        blocks=(b0, b1, b2),
        d_model=d,
        readout_router=RouterSpec(
            query=torch.randn(d, dtype=torch.float64) * 0.2,
            bias=torch.randn(3, dtype=torch.float64) * 0.1,
        ),
    )
    x = torch.randn(1, T, d, dtype=torch.float64)
    maps = linearize(spec, x, first=0, drop_last=False, rules="relp")
    X = torch.randn(2, T, d, dtype=torch.float64)
    G = torch.randn(2, T, d, dtype=torch.float64)

    jx = stack_jvp(maps, X)
    vtg = stack_vjp(maps, G)
    assert float(((jx * G).sum() - (X * vtg).sum()).abs().item()) < 1e-12

    # Compare stack_vjp against exact autograd on relp_forward_spec
    x_ag = x.clone().requires_grad_(True)
    y_ag = relp_forward_spec(spec, x_ag, rules="relp")
    (g_ag,) = torch.autograd.grad(y_ag, x_ag, G[0:1])
    assert float((vtg[0] - g_ag[0]).abs().max().item()) < 1e-12


def test_layer_gain_normalization_preserves_unit_sentinel_and_tensorizes_non_unit() -> None:
    """Non-1.0 float attn_gain/mlp_gain are normalized to 0-D tensors on dev while 1.0 stays Python float."""
    torch.manual_seed(603)
    d, f, T = 8, 12, 5
    b0 = BlockSpec(
        layer_idx=0,
        mixer=AttentionSpec(
            wo=torch.randn(d, d) * 0.2,
            wq=torch.randn(d, d) * 0.2,
            wk=torch.randn(d, d) * 0.2,
            wv=torch.randn(d, d) * 0.2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=4,
            scaling=0.5,
        ),
        mlp=DenseMLPSpec(wg=torch.randn(f, d) * 0.2, wu=None, wd=torch.randn(d, f) * 0.2, act_name="gelu"),
        attn_gain=1.0,
        mlp_gain=0.5,
    )
    b1 = BlockSpec(
        layer_idx=1,
        mixer=b0.mixer,
        mlp=b0.mlp,
        attn_gain=0.75,
        mlp_gain=1.0,
    )
    spec = StackSpec(blocks=(b0, b1), d_model=d)
    maps = linearize(spec, torch.randn(1, T, d), first=0, drop_last=False)

    assert isinstance(maps[0].attn_gain, float) and maps[0].attn_gain == 1.0
    assert isinstance(maps[0].mlp_gain, torch.Tensor) and maps[0].mlp_gain.ndim == 0
    assert float(maps[0].mlp_gain.item()) == pytest.approx(0.5)

    assert isinstance(maps[1].attn_gain, torch.Tensor) and maps[1].attn_gain.ndim == 0
    assert float(maps[1].attn_gain.item()) == pytest.approx(0.75)
    assert isinstance(maps[1].mlp_gain, float) and maps[1].mlp_gain == 1.0


def test_offload_deltanet_separate_qkv_and_conv1d_no_pinned_stale_storage() -> None:
    """Offloaded separate-QKV DeltaNet and GPT-2 Conv1D do not pin stale evicted storage across resident()."""
    torch.manual_seed(604)
    d, Hk, Hv, dk, dv, K, T = 8, 2, 2, 4, 4, 3, 6

    class _SepDeltaNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_k_heads = Hk
            self.num_v_heads = Hv
            self.head_k_dim = dk
            self.head_v_dim = dv
            self.eps = 1e-6
            self.q_proj = nn.Linear(d, Hk * dk, bias=False)
            self.k_proj = nn.Linear(d, Hk * dk, bias=False)
            self.v_proj = nn.Linear(d, Hv * dv, bias=False)
            self.g_proj = nn.Linear(d, Hv * dv, bias=False)
            self.b_proj = nn.Linear(d, Hv, bias=False)
            self.a_proj = nn.Linear(d, Hv, bias=False)
            self.o_proj = nn.Linear(Hv * dv, d, bias=False)
            self.q_conv = nn.Conv1d(Hk * dk, Hk * dk, K, groups=Hk * dk, bias=False)
            self.k_conv = nn.Conv1d(Hk * dk, Hk * dk, K, groups=Hk * dk, bias=False)
            self.v_conv = nn.Conv1d(Hv * dv, Hv * dv, K, groups=Hv * dv, bias=False)
            self.A_log = nn.Parameter(torch.randn(Hv) * 0.2)
            self.dt_bias = nn.Parameter(torch.randn(Hv) * 0.2)

    class _DNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_attn = _SepDeltaNet()

    class _DNModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, d)
            self.layers = nn.ModuleList([_DNBlock(), _DNBlock()])

    m_ref = _DNModel().double()
    m_off = _DNModel().double()
    m_off.load_state_dict(m_ref.state_dict())
    offload(m_off, "cpu", keep=0)

    ids = torch.arange(T, dtype=torch.long)
    maps_ref = linearize(m_ref, ids, first=0, drop_last=False)
    maps_off = linearize(m_off, ids, first=0, drop_last=False)

    dn0 = maps_off[0].mix
    assert isinstance(dn0, DeltaNet)
    assert dn0.w_qkv is None
    assert dn0.w_qkv_parts is not None
    la0 = m_off.layers[0].linear_attn
    assert isinstance(la0, _SepDeltaNet)
    assert dn0.w_qkv_parts[0] is la0.q_proj.weight
    assert dn0.w_qkv_parts[1] is la0.k_proj.weight
    assert dn0.w_qkv_parts[2] is la0.v_proj.weight
    assert not hasattr(la0, "_qkv_cat_cache")

    # JVP and VJP parity between separate-parts offloaded DeltaNet and standard DeltaNet
    X = torch.randn(2, T, d, dtype=torch.float64)
    G = torch.randn(2, T, d, dtype=torch.float64)
    resident(m_off, 0)
    assert float((mix_jvp(maps_off[0], X) - mix_jvp(maps_ref[0], X)).abs().max().item()) < 1e-12
    assert float((mix_vjp(maps_off[0], G) - mix_vjp(maps_ref[0], G)).abs().max().item()) < 1e-12

    # Simulate eviction: replace layer 0 q_proj.weight.data with a fresh tensor, then evict to host via resident(1)
    host_q_ptr = next(h.data_ptr() for t, h in m_off._offload.host[0] if t is la0.q_proj.weight)  # type: ignore[union-attr]
    la0.q_proj.weight.data = la0.q_proj.weight.data.clone()
    assert dn0.w_qkv_parts[0].data_ptr() != host_q_ptr
    resident(m_off, 1)
    assert dn0.w_qkv_parts[0].data_ptr() == host_q_ptr

    # Now verify GPT-2 Conv1D offload frees evicted storage cleanly
    class Conv1D(nn.Module):
        def __init__(self, nf: int, nx: int) -> None:
            super().__init__()
            self.nf = nf
            self.weight = nn.Parameter(torch.randn(nx, nf) * 0.2)
            self.bias = nn.Parameter(torch.zeros(nf))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.weight + self.bias

    class _GPT2Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 4
            self.c_attn = Conv1D(3 * d, d)
            self.c_proj = Conv1D(d, d)

    class _GPT2MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_fc = Conv1D(2 * d, d)
            self.c_proj = Conv1D(d, 2 * d)
            self.act = nn.GELU(approximate="tanh")

    class _GPT2Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln_1 = nn.LayerNorm(d)
            self.attn = _GPT2Attn()
            self.ln_2 = nn.LayerNorm(d)
            self.mlp = _GPT2MLP()

    class _GPT2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(16, d)
            self.h = nn.ModuleList([_GPT2Block(), _GPT2Block()])

    g_ref = _GPT2().double()
    g_off = _GPT2().double()
    g_off.load_state_dict(g_ref.state_dict())
    offload(g_off, "cpu", keep=0)

    gmaps_ref = linearize(g_ref, ids, first=0, drop_last=False)
    gmaps_off = linearize(g_off, ids, first=0, drop_last=False)
    att0 = gmaps_off[0].mix
    mlp0 = gmaps_off[0].mlp
    assert isinstance(att0, Attention) and att0.wqkv is not None
    assert isinstance(mlp0, DenseMLP)

    # Load layer 0 onto simulated distinct storage, then evict via resident(g_off, 1)
    resident(g_off, 0)
    blk0 = g_off.h[0]
    assert isinstance(blk0, _GPT2Block)
    c_attn_host_ptr = next(h.data_ptr() for t, h in g_off._offload.host[0] if t is blk0.attn.c_attn.weight)  # type: ignore[union-attr]
    c_fc_host_ptr = next(h.data_ptr() for t, h in g_off._offload.host[0] if t is blk0.mlp.c_fc.weight)  # type: ignore[union-attr]

    # Parity on resident layer 0
    j_off, _ = jvp(gmaps_off[0], X)
    j_ref, _ = jvp(gmaps_ref[0], X)
    v_off, _, _ = vjp(gmaps_off[0], G)
    v_ref, _, _ = vjp(gmaps_ref[0], G)
    assert float((j_off - j_ref).abs().max().item()) < 1e-12
    assert float((v_off - v_ref).abs().max().item()) < 1e-12

    # Mutate resident .data to simulate GPU copy, verify Conv1D transposed container updates on load & eviction
    gpu_sim_attn = blk0.attn.c_attn.weight.data.clone()
    gpu_sim_fc = blk0.mlp.c_fc.weight.data.clone()
    blk0.attn.c_attn.weight.data = gpu_sim_attn
    blk0.mlp.c_fc.weight.data = gpu_sim_fc
    for wt, t, _ in g_off._offload.conv1d_t[0]:  # type: ignore[union-attr]
        wt.data = t.data.T
    assert att0.wqkv.data_ptr() == gpu_sim_attn.data_ptr()
    assert mlp0.wg.data_ptr() == gpu_sim_fc.data_ptr()

    resident(g_off, 1)
    assert att0.wqkv.data_ptr() == c_attn_host_ptr
    assert mlp0.wg.data_ptr() == c_fc_host_ptr


# ------------------------------------------------------------------ 7. relp_rules: k_eq_v + v_norm & ungated qk_silu


@pytest.mark.parametrize(
    "gated,k_eq_v,with_v_norm,with_qk_norm,qk_silu",
    [
        (True, True, True, False, False),   # gated + k_eq_v + v_norm + no k_norm
        (False, True, True, False, False),  # ungated + k_eq_v + no k_norm + v_norm
        (False, False, False, True, True),  # ungated + qk_silu + q_norm/k_norm
        (False, False, False, False, True), # ungated + qk_silu + no q_norm/k_norm
    ],
)
def test_relp_rules_k_eq_v_v_norm_and_ungated_qk_silu_parity(
    gated: bool,
    k_eq_v: bool,
    with_v_norm: bool,
    with_qk_norm: bool,
    qk_silu: bool,
) -> None:
    """relp_rules matches relp_forward_spec & linearize Jacobians to <1e-12 on k_eq_v+v_norm and ungated qk_silu."""
    torch.manual_seed(701)
    d, Hq, Hk, hd, T = 8, 2, 2, 4, 5

    class _RMS(nn.Module):
        def __init__(self, dim: int, weighted: bool = True) -> None:
            super().__init__()
            self.eps = 1e-6
            self.weight = nn.Parameter(torch.ones(dim) + 0.1 * torch.randn(dim)) if weighted else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return y if self.weight is None else y * self.weight

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = hd
            self.scaling = hd**-0.5
            self.is_causal = True
            self.qk_silu = qk_silu
            self.q_proj = nn.Linear(d, Hq * hd, bias=False)
            self.k_proj = nn.Linear(d, Hk * hd, bias=False)
            if not k_eq_v:
                self.v_proj = nn.Linear(d, Hk * hd, bias=False)
            if gated:
                self.g_proj = nn.Linear(d, Hq * hd, bias=False)
            self.o_proj = nn.Linear(Hq * hd, d, bias=False)
            if with_qk_norm:
                self.q_norm = _RMS(hd, weighted=True)
                self.k_norm = _RMS(hd, weighted=True)
            if with_v_norm:
                self.v_norm = _RMS(hd, weighted=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            B, S_len, _ = hidden_states.shape
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = k if not hasattr(self, "v_proj") else self.v_proj(hidden_states)
            if self.qk_silu:
                q, k = F.silu(q), F.silu(k)
            q = q.view(B, S_len, Hq, hd)
            k = k.view(B, S_len, Hk, hd)
            v = v.view(B, S_len, Hk, hd)
            if hasattr(self, "q_norm"):
                q = self.q_norm(q)
            if hasattr(self, "k_norm"):
                k = self.k_norm(k)
            if hasattr(self, "v_norm"):
                v = self.v_norm(v)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
            sc = sc.masked_fill(torch.arange(S_len)[None, :] > torch.arange(S_len)[:, None], float("-inf"))
            o = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).reshape(B, S_len, -1)
            if hasattr(self, "g_proj"):
                o = o * torch.sigmoid(self.g_proj(hidden_states))
            return self.o_proj(o)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = _RMS(d, weighted=True)
            self.self_attn = _Attn()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.self_attn(self.input_layernorm(x))

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    model = _Model().double()
    spec = from_module(model)
    x0 = torch.randn(1, T, d, dtype=torch.float64)
    g_out = torch.randn(1, T, d, dtype=torch.float64)

    x_rules = x0.clone().requires_grad_(True)
    with relp_rules(model, rules="relp"):
        y_rules = model(x_rules)
    (gx_rules,) = torch.autograd.grad(y_rules, x_rules, g_out)

    x_spec = x0.clone().requires_grad_(True)
    y_spec = relp_forward_spec(spec, x_spec, rules="relp")
    (gx_spec,) = torch.autograd.grad(y_spec, x_spec, g_out)

    maps = linearize(spec, x0, first=0, drop_last=False, rules="relp")
    gx_lin = stack_vjp(maps, g_out)

    assert float((y_rules - y_spec).abs().max().item()) < 1e-12
    assert float((gx_rules - gx_spec).abs().max().item()) < 1e-12
    assert float((gx_rules[0] - gx_lin[0]).abs().max().item()) < 1e-12


def test_check_norm_weightless_rmsnorm_and_nn_rmsnorm_default_eps() -> None:
    """_check_norm infers dim for weightless RMSNorm (dim != 8) and norm_eps handles nn.RMSNorm(eps=None)."""
    from relp.adapters import norm_to_spec
    from relp.rules import _check_norm, norm_eps
    from sprout.blocks import RMSNorm

    # Weightless RMSNorm with dim != 8
    _check_norm(RMSNorm(64, elementwise_affine=False), torch.zeros(1))
    _check_norm(nn.RMSNorm(32, elementwise_affine=False, eps=1e-6), torch.zeros(1))

    # Standard PyTorch nn.RMSNorm(d) defaults to eps=None and uses opmath finfo(promote_work_dtype).eps
    for dt, expected_eps in (
        (torch.float32, float(torch.finfo(torch.float32).eps)),
        (torch.bfloat16, float(torch.finfo(torch.float32).eps)),
        (torch.float16, float(torch.finfo(torch.float32).eps)),
        (torch.float64, float(torch.finfo(torch.float64).eps)),
    ):
        n_default = nn.RMSNorm(16, dtype=dt)
        assert n_default.eps is None
        assert norm_eps(n_default) == pytest.approx(expected_eps)
        spec = norm_to_spec(n_default)
        assert spec is not None and spec.eps == pytest.approx(expected_eps)
        _check_norm(n_default, torch.zeros(1, dtype=dt))


def test_gated_attn_patch_bf16_fp32_rope_and_key_shift_pos_bias() -> None:
    """_gated_attn_patch handles BF16 + FP32 RoPE tables without dtype crash, and matches key_shift_dims + pos_bias."""
    torch.manual_seed(709)
    d, Hq, Hk, hd, T = 8, 2, 2, 4, 6

    class _Attn(nn.Module):
        def __init__(self, *, ks: int = 0, use_pb: bool = False) -> None:
            super().__init__()
            self.head_dim = hd
            self.scaling = hd**-0.5
            self.is_causal = True
            self.qk_silu = True
            self.key_shift_dims = ks
            self.q_proj = nn.Linear(d, Hq * hd, bias=False)
            self.k_proj = nn.Linear(d, Hk * hd, bias=False)
            self.v_proj = nn.Linear(d, Hk * hd, bias=False)
            self.g_proj = nn.Linear(d, Hq * hd, bias=False)
            self.o_proj = nn.Linear(Hq * hd, d, bias=False)
            if use_pb:
                self.pos_bias = nn.Parameter(torch.randn(Hq, T, T) * 0.2)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            B, S_len, _ = hidden_states.shape
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
            if self.key_shift_dims > 0:
                ks_i = self.key_shift_dims
                kh = k.view(B, S_len, Hk, hd)
                k = torch.cat((F.pad(kh[:, :-1, :, :ks_i], (0, 0, 0, 0, 1, 0)), kh[:, :, :, ks_i:]), dim=-1)
            q, k = F.silu(q).view(B, S_len, Hq, hd), F.silu(k).view(B, S_len, Hk, hd)
            v = v.view(B, S_len, Hk, hd)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                cos = cos.to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
                sin = sin.to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
                half = hd // 2
                q = q * cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin
                k = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin
            sc = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
            if hasattr(self, "pos_bias"):
                sc = sc + self.pos_bias.unsqueeze(0)[:, :, :S_len, :S_len]
            sc = sc.masked_fill(torch.arange(S_len)[None, :] > torch.arange(S_len)[:, None], float("-inf"))
            o = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).reshape(B, S_len, -1)
            o = o * torch.sigmoid(self.g_proj(hidden_states))
            return self.o_proj(o)

    class _Block(nn.Module):
        def __init__(self, *, ks: int = 0, use_pb: bool = False) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(d, eps=1e-6)
            self.self_attn = _Attn(ks=ks, use_pb=use_pb)

        def forward(
            self,
            x: torch.Tensor,
            pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            out = self.self_attn(self.input_layernorm(x), position_embeddings=pos_emb)
            return x + out

    class _Model(nn.Module):
        def __init__(self, *, ks: int = 0, use_pb: bool = False) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block(ks=ks, use_pb=use_pb)])

        def forward(
            self,
            x: torch.Tensor,
            pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x, pos_emb=pos_emb)
            return x

    # 1. BF16 model + FP32 RoPE tables must not raise dtype mismatch.
    m_bf16 = _Model().to(torch.bfloat16)
    x_bf16 = torch.randn(1, T, d, dtype=torch.bfloat16, requires_grad=True)
    cos_f32 = torch.ones(T, hd, dtype=torch.float32)
    sin_f32 = torch.zeros(T, hd, dtype=torch.float32)
    with relp_rules(m_bf16, rules="relp"):
        y_bf16 = m_bf16(x_bf16, pos_emb=(cos_f32, sin_f32))
    assert y_bf16.dtype == torch.bfloat16
    y_bf16.sum().backward()
    assert x_bf16.grad is not None and torch.isfinite(x_bf16.grad).all()

    # 2. key_shift_dims=2 + pos_bias FP64 exact forward & backward parity vs relp_forward_spec & linearize.
    m_ks = _Model(ks=2, use_pb=True).double()
    spec_ks = from_module(m_ks)
    x0 = torch.randn(1, T, d, dtype=torch.float64)
    g_out = torch.randn(1, T, d, dtype=torch.float64)

    xr = x0.clone().requires_grad_(True)
    with relp_rules(m_ks, rules="relp"):
        yr = m_ks(xr)
    (gxr,) = torch.autograd.grad(yr, xr, g_out)

    xs = x0.clone().requires_grad_(True)
    ys = relp_forward_spec(spec_ks, xs, rules="relp")
    (gxs,) = torch.autograd.grad(ys, xs, g_out)

    maps = linearize(spec_ks, x0, first=0, drop_last=False, rules="relp")
    gxl = stack_vjp(maps, g_out)

    assert float((yr - ys).abs().max().item()) < 1e-12
    assert float((gxr - gxs).abs().max().item()) < 1e-12
    assert float((gxr[0] - gxl[0]).abs().max().item()) < 1e-12


def test_grouped_linear_work_fn_backward_odd_m_no_unaligned_contiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    """_GroupedLinearWorkFn.backward passes non-contiguous go_g.transpose(0, 1) preserving 16-byte row stride."""
    from relp.conservative import _GroupedLinearWorkFn

    seen_grad_w_strides: list[tuple[int, ...]] = []

    def _fake_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        if a.ndim == 2 and b.ndim == 2:
            # grad_w path: a is [N, M] (transposed from [M, N]), b is [M, K]
            seen_grad_w_strides.append(tuple(a.stride()))
            assert (a.stride(1) * a.element_size()) % 16 == 0
            out = []
            prev = 0
            for end in offs.tolist():
                out.append(a[:, prev:end] @ b[prev:end, :])
                prev = end
            return torch.stack(out, dim=0)
        # forward / grad_x path: a is [M, K], b is [E, K, N]
        out_rows = []
        prev = 0
        for e, end in enumerate(offs.tolist()):
            if end > prev:
                out_rows.append(a[prev:end] @ b[e])
            prev = end
        return torch.cat(out_rows, dim=0)

    monkeypatch.setattr(F, "grouped_mm", _fake_grouped_mm, raising=False)
    x = torch.randn(6, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(3, 16, 16, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([2, 2, 6], dtype=torch.int32)
    y = _GroupedLinearWorkFn.apply(x, w, offs, torch.float32)
    assert isinstance(y, torch.Tensor)
    gx, gw = torch.autograd.grad(y.sum(), (x, w))
    assert seen_grad_w_strides == [(1, 16)]
    assert torch.isfinite(gx).all() and torch.isfinite(gw).all()


def test_delta_cfg_vjp_r_respects_shared_memory_optin(monkeypatch: pytest.MonkeyPatch) -> None:
    """_delta_cfg defaults vjp_r to (64, 64, num_stages=2) so SM80/SM89 stay pipelined, and lowers
    num_stages to 1 if overridden to 128x128 on <192 KB GPUs (e.g. RTX 4090/A100)."""
    from types import SimpleNamespace

    from relp.kernels import cuda as ck

    fake_cuda = torch.device("cuda", 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(shared_memory_per_block=49152, shared_memory_per_block_optin=101376),
    )
    # Default (64, 64, num_stages=1) avoids Triton 3.9's >232 KB double-buffered SMEM overflow
    bk, bv, launch = ck._delta_cfg("vjp_r", 128, 128, fake_cuda)
    assert (bk, bv, launch["num_stages"]) == (64, 64, 1)

    # If explicitly overridden to (128, 128, 8, 2), smem guard still lowers num_stages to 1 on <192 KB GPUs
    monkeypatch.setitem(ck.DELTA_CFG, "vjp_r", (128, 128, 8, 2))
    bk, bv, launch = ck._delta_cfg("vjp_r", 128, 128, fake_cuda)
    assert (bk, bv, launch["num_stages"]) == (128, 128, 1)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(shared_memory_per_block=49152, shared_memory_per_block_optin=232448),
    )
    bk, bv, launch = ck._delta_cfg("vjp_r", 128, 128, fake_cuda)
    assert (bk, bv, launch["num_stages"]) == (128, 128, 2)
