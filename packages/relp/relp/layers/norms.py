"""Layer map dataclasses, norm derivatives, RoPE helpers, BAR router maps, and linear primitives."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.kernels import cuda as cuda_kernels
from relp.kernels import mps as mps_kernels
from relp.spec import NormSpec, QKVLayout, RouterSpec

CHUNK: int = 32
MLP_CHUNK: int = 16


class Norm(NamedTuple):
    """A norm's linear map at valid rows: ``a`` ``[N, d]`` (or ``[N, 1]`` when weightless; ``w * r``
    for LN rule), plus centred input ``x`` and ``r`` when using the true derivative (``rules="standard"``)."""

    a: torch.Tensor
    x: torch.Tensor | None
    r: torch.Tensor | None
    c: bool


class RouterMap(NamedTuple):
    """Exact linearization map of a BAR router at valid rows: ``w`` ``[N, S_n]``, ``vals``
    ``[N, S_n, d]``, and key-norm logit derivatives ``u`` ``[N, S_n, d]``."""

    w: torch.Tensor
    vals: torch.Tensor
    u: torch.Tensor


class Attention(NamedTuple):
    """Softmax-attention linear map (supports ``B >= 1``, GQA, softcap, gated, bTGA, Daughter)."""

    wq: torch.Tensor | None
    wk: torch.Tensor | None
    wv: torch.Tensor | None
    wqkv: torch.Tensor | None
    wo: torch.Tensor
    q: torch.Tensor | None
    rq: torch.Tensor | None
    wqn: torch.Tensor | None
    k: torch.Tensor | None
    rk: torch.Tensor | None
    wkn: torch.Tensor | None
    v: torch.Tensor | None
    rv: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    qr: torch.Tensor
    kc: torch.Tensor
    vc: torch.Tensor
    p: torch.Tensor
    o: torch.Tensor | None
    sg: torch.Tensor | None
    dsg: torch.Tensor | None
    scale: float
    s0: int
    score_factor: torch.Tensor | float = 1.0
    w_gate: torch.Tensor | None = None
    gate_in_q: bool = False
    wqkv_layout: QKVLayout = "interleaved"
    rx: torch.Tensor | None = None
    qu: torch.Tensor | None = None
    ku: torch.Tensor | None = None
    gu: torch.Tensor | None = None
    key_shift: int = 0
    p_valid: torch.Tensor | None = None
    q_silu_d: torch.Tensor | None = None
    k_silu_d: torch.Tensor | None = None
    B: torch.Tensor | None = None
    v_norm_w: torch.Tensor | None = None
    batch_size: int = 1
    q_centred: bool = False
    k_centred: bool = False
    v_centred: bool = False


class DeltaNet(NamedTuple):
    """Gated DeltaNet / bGDN / bKDA linear map (supports ``B >= 1``, SiLU/sigmoid gate, ``B_h``, neg-eig, vector decay)."""

    w_qkv: torch.Tensor | None
    w_z: torch.Tensor
    w_b: torch.Tensor
    w_a: torch.Tensor
    w_out: torch.Tensor
    wc: torch.Tensor
    sc: torch.Tensor
    q0: torch.Tensor
    rq0: torch.Tensor
    k0: torch.Tensor
    rk0: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    u: torch.Tensor
    vmc: torch.Tensor
    beta: torch.Tensor
    gc: torch.Tensor
    hku: torch.Tensor
    tinv: torch.Tensor
    qkd: torch.Tensor
    kkd: torch.Tensor
    qh: torch.Tensor
    kh: torch.Tensor
    db: torch.Tensor
    dga: torch.Tensor
    oh: torch.Tensor
    zo: torch.Tensor
    zg: torch.Tensor
    s0: int
    rx: torch.Tensor | None = None
    bu: torch.Tensor | None = None
    au: torch.Tensor | None = None
    B: torch.Tensor | None = None
    zu: torch.Tensor | None = None
    gate_sigmoid: bool = False
    batch_size: int = 1
    w_qkv_parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    decays: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    vector_decay: bool = False
    vec_leaf: int = CHUNK


class MoE(NamedTuple):
    """Sparse MoE MLP linear map with optional shared expert and sigmoid shared gate."""

    w_gu: torch.Tensor
    w_dn: torch.Tensor
    w_r: torch.Tensor
    pos: torch.Tensor
    inv: torch.Tensor
    offs: torch.Tensor
    slot_w: torch.Tensor
    idx: torch.Tensor
    cg: torch.Tensor
    cu: torch.Tensor
    eo: torch.Tensor
    sh: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None] | None
    ws: torch.Tensor | None
    sg: torch.Tensor | None
    dsg: torch.Tensor | None
    so: torch.Tensor | None
    p_all: torch.Tensor | None
    rx: torch.Tensor | None = None
    ru: torch.Tensor | None = None
    su: torch.Tensor | None = None


class DenseMLP(NamedTuple):
    """Dense MLP linear map: ``W_d (cg * W_g x + cu * W_u x)`` (or ungated when ``wu`` is ``None``)."""

    wg: torch.Tensor
    wu: torch.Tensor | None
    wd: torch.Tensor
    cg: torch.Tensor
    cu: torch.Tensor | None


class MLPChunk(NamedTuple):
    """Row slice of a dense MLP and its surrounding norms for tiled contracted sweeps."""

    mlp: DenseMLP
    n2: Norm | None
    post2: Norm | None
    s: torch.Tensor | None
    fp8: bool = False


class Layer(NamedTuple):
    """One decoder layer's complete linear map."""

    n1: Norm | None
    mix: Attention | DeltaNet | None
    post1: Norm | None
    n2: Norm | None
    mlp: DenseMLP | MoE | None
    post2: Norm | None
    s: torch.Tensor | None
    parallel: bool
    fp8: bool = False
    r_attn: RouterMap | None = None
    r_mlp: RouterMap | None = None
    opens: bool = False
    closes: bool = False
    attn_gain: float | torch.Tensor = 1.0
    mlp_gain: float | torch.Tensor = 1.0
    r_readout: RouterMap | None = None
    n_rows: int = 0
    d_model: int = 0
    device: torch.device | None = None
    dtype: torch.dtype = torch.float32


# ------------------------------------------------------------------ BAR router primal / JVP / VJP

def _route_primal(
    router: RouterSpec | None,
    srcs: list[torch.Tensor],
    S: int,
    work: torch.dtype,
) -> tuple[torch.Tensor, RouterMap | None]:
    """Primal BAR router on ``srcs`` (each ``[B, T, d]``) plus exact :class:`RouterMap` at ``S:``."""
    if router is None:
        return srcs[-1], None
    vals = torch.stack(srcs, dim=0).to(work)  # [S_n, B, T, d]
    q = router.query.to(work)
    b = router.bias.to(work)
    dots = (vals * q).sum(dim=-1)  # [S_n, B, T]
    inv_r = torch.rsqrt(vals.square().mean(dim=-1) + router.eps)
    w = (dots * inv_r + b[:, None, None]).softmax(dim=0)  # [S_n, B, T]
    out = (w.unsqueeze(-1) * vals).sum(dim=0)  # [B, T, d]

    vs = vals[:, :, S:]  # [S_n, B, N, d]
    ds = dots[:, :, S:]
    ir = inv_r[:, :, S:]
    ws = w[:, :, S:]
    u = ir.unsqueeze(-1) * q - ((ir.pow(3) * ds) / vs.shape[-1]).unsqueeze(-1) * vs
    S_n, B, N, d = vs.shape
    w_flat = ws.permute(1, 2, 0).reshape(B * N, S_n).contiguous()
    v_flat = vs.permute(1, 2, 0, 3).reshape(B * N, S_n, d).contiguous()
    u_flat = u.permute(1, 2, 0, 3).reshape(B * N, S_n, d).contiguous()
    return out, RouterMap(w=w_flat, vals=v_flat, u=u_flat)


def router_jvp(rmap: RouterMap | None, dv_list: list[torch.Tensor]) -> torch.Tensor:
    """Exact forward derivative through a BAR router over ``dv_list`` (each ``[k, N, d]``)."""
    work = promote_work_dtype(dv_list[0].dtype)
    if rmap is None or len(dv_list) == 1:
        return dv_list[-1].to(work)
    w = rmap.w.to(work)
    vals = rmap.vals.to(work)
    u = rmap.u.to(work)
    dv = torch.stack([t.to(work) for t in dv_list], dim=2)  # [k, N, S_n, d]
    dl = (dv * u[None]).sum(dim=-1)  # [k, N, S_n]
    wdl = (dl * w[None]).sum(dim=-1, keepdim=True)  # [k, N, 1]
    coeff = w[None] * (dl - wdl)  # [k, N, S_n]
    out = (w[None, :, :, None] * dv).sum(dim=2)
    return out + torch.bmm(coeff.transpose(0, 1), vals).transpose(0, 1)


def router_vjp(
    rmap: RouterMap | None,
    g: torch.Tensor,
    dst_list: list[torch.Tensor],
    sl: slice | None = None,
) -> None:
    """Exact reverse derivative through a BAR router, accumulating into ``dst_list[s][sl]``."""
    work = promote_work_dtype(g.dtype)
    gf = g.to(work)
    if rmap is None:
        if sl is None:
            dst_list[-1] = (dst_list[-1].to(work) + gf).to(dst_list[-1].dtype)
        else:
            dst_list[-1][sl] = (dst_list[-1][sl].to(work) + gf).to(dst_list[-1].dtype)
        return
    w = rmap.w.to(work)
    vals = rmap.vals.to(work)
    u = rmap.u.to(work)
    gw = torch.bmm(gf.transpose(0, 1), vals.transpose(1, 2)).transpose(0, 1)  # [k, N, S_n]
    wgw = (gw * w[None]).sum(dim=-1, keepdim=True)  # [k, N, 1]
    coeff = w[None] * (gw - wgw)  # [k, N, S_n]
    for s in range(w.shape[1]):
        delta = w[:, s][None, :, None] * gf + coeff[:, :, s : s + 1] * u[:, s][None]
        if sl is None:
            dst_list[s] = (dst_list[s].to(work) + delta).to(dst_list[s].dtype)
        else:
            dst_list[s][sl] = (dst_list[s][sl].to(work) + delta).to(dst_list[s].dtype)


_router_jvp = router_jvp
_router_vjp = router_vjp


# ------------------------------------------------------------------ norm & RoPE primitives

def _normed_spec(
    norm: NormSpec | None,
    x: torch.Tensor,
    work: torch.dtype,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply :class:`NormSpec` in ``work`` precision; return ``(y, rsqrt)``."""
    if norm is None:
        return x if out_dtype is None else x.to(out_dtype), None
    xf = x.to(work)
    if norm.centred:
        xf = xf - xf.mean(dim=-1, keepdim=True)
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    y = xf * r
    w = norm.effective_weight(work)
    if w is not None:
        y = y * w
    if norm.bias is not None:
        y = y + norm.bias.to(work)
    return (y if out_dtype is None else y.to(out_dtype)), r


def _norm_map_spec(
    norm: NormSpec | None,
    x: torch.Tensor,
    r: torch.Tensor | None,
    S: int,
    exact: bool,
    work: torch.dtype,
) -> Norm | None:
    """Build a flattened ``[B*N, d]`` (or ``[B*N, 1]`` when weightless) :class:`Norm` map."""
    if norm is None or r is None:
        return None
    r_v = r[:, S:].reshape(-1, 1).to(work)
    w = norm.effective_weight(work)
    a = r_v.contiguous() if w is None else (w * r_v).contiguous()
    if not exact:
        return Norm(a=a, x=None, r=None, c=norm.centred)
    xs = x[:, S:].reshape(-1, x.shape[-1]).to(work)
    if norm.centred:
        xs = xs - xs.mean(dim=-1, keepdim=True)
    return Norm(a=a, x=xs.contiguous(), r=r_v.contiguous(), c=norm.centred)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rd = int(cos.shape[-1])
    if rd == 0:
        return x
    if rd == x.shape[-1]:
        return x * cos + _rotate_half(x) * sin
    return torch.cat((x[..., :rd] * cos + _rotate_half(x[..., :rd]) * sin, x[..., rd:]), dim=-1)


def _norm_jvp(
    dx: torch.Tensor,
    x: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor | float,
    centred: bool = False,
) -> torch.Tensor:
    if centred:
        dx = dx - dx.mean(dim=-1, keepdim=True)
    return w * r * (dx - x * r.square() * (x * dx).mean(dim=-1, keepdim=True))


def _norm_vjp(
    gy: torch.Tensor,
    x: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor | float,
    centred: bool = False,
) -> torch.Tensor:
    a = w * gy
    g = r * (a - x * r.square() * (x * a).mean(dim=-1, keepdim=True))
    return g - g.mean(dim=-1, keepdim=True) if centred else g


def _linear_w(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    work: torch.dtype,
) -> torch.Tensor:
    return F.linear(x.to(work), w.to(work), None if b is None else b.to(work))


def _qk_normed_spec(
    norm: NormSpec | None,
    t: torch.Tensor,
    work: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Apply Q/K/V norm over ``t`` ``[B, T, H, hd]`` (per-head or whole-projection)."""
    if norm is None:
        return t, None, t
    B, T, H, hd = t.shape
    w = norm.weight
    if w is not None and w.ndim == 1 and H > 1 and int(w.numel()) == H * hd:
        flat = t.reshape(B, T, H * hd)
        y, r = _normed_spec(norm, flat, work)
        pre = flat.to(work)
        if norm.centred:
            pre = pre - pre.mean(dim=-1, keepdim=True)
        return y.view(B, T, H, hd), r, pre
    y, r = _normed_spec(norm, t, work)
    pre = t.to(work)
    if norm.centred:
        pre = pre - pre.mean(dim=-1, keepdim=True)
    return y, r, pre


def _qk_jvp(
    d: torch.Tensor,
    x: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor | float,
    centred: bool = False,
) -> torch.Tensor:
    return _norm_jvp(d.flatten(-2), x, r, w, centred).view_as(d) if x.dim() == 2 else _norm_jvp(d, x, r, w, centred)


def _qk_vjp(
    g: torch.Tensor,
    x: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor | float,
    centred: bool = False,
) -> torch.Tensor:
    return _norm_vjp(g.flatten(-2), x, r, w, centred).view_as(g) if x.dim() == 2 else _norm_vjp(g, x, r, w, centred)


def _lin(
    x: torch.Tensor,
    w: torch.Tensor,
    w8: tuple[torch.Tensor, torch.Tensor] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    if w8 is not None:
        assert seed is not None
        return cuda_kernels.linear_fp8_sr(x, w8[0], w8[1], seed)
    if x.device.type == "cpu" and w.dtype in (torch.bfloat16, torch.float16):
        return F.linear(x.float(), w.float()).to(x.dtype)
    return F.linear(x, w)


def _lin_t(
    x: torch.Tensor,
    w: torch.Tensor,
    w8: tuple[torch.Tensor, torch.Tensor] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x @ w`` without materializing ``w.T`` for ``F.linear`` (using ``w8`` when FP8)."""
    if w8 is not None:
        assert seed is not None
        return cuda_kernels.linear_fp8_sr(x, w8[0], w8[1], seed)
    if x.device.type == "cpu" and w.dtype in (torch.bfloat16, torch.float16):
        return torch.matmul(x.float(), w.float()).to(x.dtype)
    return torch.matmul(x, w)


def _lin8(
    x8: torch.Tensor,
    sx: torch.Tensor,
    w8: tuple[torch.Tensor, torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return cuda_kernels.scaled_linear_fp8(x8, sx, w8[0], w8[1], out_dtype)


def _nj(n: Norm | None, dx: torch.Tensor) -> torch.Tensor:
    if n is None:
        return dx
    if n.c:
        dx = dx - dx.mean(dim=-1, keepdim=True)
    if n.x is None or n.r is None:
        return dx * n.a
    return n.a * (dx - n.x * n.r.square() * (n.x * dx).mean(dim=-1, keepdim=True))


def _nt(n: Norm | None, gy: torch.Tensor) -> torch.Tensor:
    if n is None:
        return gy
    g = gy * n.a
    if n.x is not None and n.r is not None:
        g = g - n.x * n.r.square() * (n.x * g).mean(dim=-1, keepdim=True)
    return g - g.mean(dim=-1, keepdim=True) if n.c else g


def _dtype(m: Layer) -> torch.dtype:
    if isinstance(m.mix, Attention):
        return m.mix.wo.dtype
    if isinstance(m.mix, DeltaNet):
        return m.mix.w_out.dtype
    if isinstance(m.mlp, DenseMLP):
        return m.mlp.wd.dtype
    if isinstance(m.mlp, MoE):
        return m.mlp.w_gu.dtype
    return m.dtype


def _scaled(
    f: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    dt: torch.dtype | None = None,
    *,
    rescale: bool = True,
) -> torch.Tensor:
    if not rescale:
        return f(x if dt is None else x.to(dt))
    s = x.abs().amax(dim=tuple(range(1, x.dim())), keepdim=True).clamp_min(1e-30)
    x_norm = x / s
    return f(x_norm if dt is None else x_norm.to(dt)) * s


def _pure_scale(n: Norm | None, rescale: bool) -> bool:
    return n is not None and n.x is None and not n.c and not rescale and n.a.shape[-1] > 1


__all__ = [
    "CHUNK",
    "MLP_CHUNK",
    "Attention",
    "DeltaNet",
    "DenseMLP",
    "Layer",
    "MLPChunk",
    "MoE",
    "Norm",
    "RouterMap",
    "_dtype",
    "_lin",
    "_lin8",
    "_lin_t",
    "_linear_w",
    "_nj",
    "_norm_jvp",
    "_norm_map_spec",
    "_norm_vjp",
    "_normed_spec",
    "_nt",
    "_pure_scale",
    "_qk_jvp",
    "_qk_normed_spec",
    "_qk_vjp",
    "_rope",
    "_rotate_half",
    "_route_primal",
    "_router_jvp",
    "_router_vjp",
    "_scaled",
    "cuda_kernels",
    "mps_kernels",
    "router_jvp",
    "router_vjp",
]
