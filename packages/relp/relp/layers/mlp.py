"""Dense and sparse (MoE) MLP linear maps, tiled contractions, JVP, and VJP."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from relp._device import _cuda_sm_major, promote_work_dtype
from relp.layers.norms import (
    DenseMLP,
    Layer,
    MLPChunk,
    MoE,
    Norm,
    _lin,
    _linear_w,
    _nj,
    _nt,
    _pure_scale,
    cuda_kernels,
    mps_kernels,
)
from relp.rules import HALF_RULE_BETA, act_derivative, act_factor, apply_act
from relp.spec import DenseMLPSpec, MoESpec, NormSpec

_CONTRACT_ROWS_BUDGET_BYTES: int = 256 * 1024 * 1024


def _gmm_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    if not hasattr(F, "grouped_mm"):
        return False
    if x.dtype != w.dtype or x.device != w.device:
        return False
    if x.is_cuda:
        if x.dtype != torch.bfloat16:
            return False
        dev_idx = 0 if x.device.index is None else int(x.device.index)
        if _cuda_sm_major(dev_idx) < 8:
            return False
    elif x.is_mps or x.device.type == "cpu":
        if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return False
    else:
        return False
    elem = w.element_size()
    return (
        x.stride(-1) == 1
        and (w.stride(1) == 1 or w.stride(2) == 1)
        and (int(x.stride(0)) * elem) % 16 == 0
        and (int(w.stride(0)) * elem) % 16 == 0
        and (int(w.shape[1]) * elem) % 16 == 0
        and (int(w.shape[2]) * elem) % 16 == 0
    )


def _expert_offs(flat_idx: torch.Tensor, E: int) -> torch.Tensor:
    """Sync-free, Dynamo-safe cumulative expert offsets ``[E]`` (int32) via ``scatter_add_``."""
    counts = torch.zeros(E, device=flat_idx.device, dtype=torch.int32)
    counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))
    return counts.cumsum(0, dtype=torch.int32)


def _gmm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Grouped matrix multiply ``x`` ``[S, in]`` against expert weights ``w`` ``[E, out, in]``.

    Uses ``F.grouped_mm`` when dtype, device, SM version, and 16-byte stride alignment are
    satisfied, falling back cleanly to an exact per-expert loop otherwise.
    On CPU with BF16/FP16 weights, promotes to FP32 to avoid PyTorch's scalar CPU fallback.
    """
    if x.device.type == "cpu" and w.dtype in (torch.bfloat16, torch.float16):
        xf, wf = x.float(), w.float()
        if _gmm_supported(xf, wf):
            return F.grouped_mm(xf, wf.transpose(1, 2), offs=offs).to(x.dtype)
        out = xf.new_empty((xf.shape[0], wf.shape[1]))
        ends: list[int] = offs.detach().cpu().tolist()
        s = 0
        for e, e_end in enumerate(ends):
            if e_end > s:
                out[s:e_end] = F.linear(xf[s:e_end], wf[e])
            s = e_end
        return out.to(x.dtype)
    if _gmm_supported(x, w):
        return F.grouped_mm(x, w.transpose(1, 2), offs=offs)
    out = x.new_empty((x.shape[0], w.shape[1]))
    ends_n: list[int] = offs.detach().cpu().tolist()
    s = 0
    for e, e_end in enumerate(ends_n):
        if e_end > s:
            out[s:e_end] = F.linear(x[s:e_end], w[e])
        s = e_end
    return out


def _dense_primal(
    spec: DenseMLPSpec,
    x: torch.Tensor,
    S: int,
    exact: bool,
) -> tuple[torch.Tensor, DenseMLP]:
    """Primal dense MLP on ``x`` ``[B, T, d]`` in ``work`` precision; returns ``(out [B, T, d], map)``."""
    B, T, _ = x.shape
    N = T - S
    dt = spec.wd.dtype
    work = promote_work_dtype(dt)

    gate = _linear_w(x, spec.wg, spec.bg, work)
    up = None if spec.wu is None else _linear_w(x, spec.wu, spec.bu, work)
    act_g = apply_act(spec.act_name, gate)
    out = _linear_w(act_g if up is None else (act_g * up), spec.wd, spec.bd, work)

    g = gate[:, S:].reshape(B * N, -1)
    u = None if up is None else up[:, S:].reshape(B * N, -1)
    if exact:
        dact = act_derivative(spec.act_name, g)
        if u is None:
            cg, cu = dact, None
        else:
            cg, cu = dact * u, apply_act(spec.act_name, g)
    elif u is None:
        cg, cu = act_factor(spec.act_name, g), None
    else:
        cg = HALF_RULE_BETA * act_factor(spec.act_name, g) * u
        cu = HALF_RULE_BETA * apply_act(spec.act_name, g)

    return out, DenseMLP(
        wg=spec.wg,
        wu=spec.wu,
        wd=spec.wd,
        cg=cg.detach().to(dt).contiguous(),
        cu=None if cu is None else cu.detach().to(dt).contiguous(),
    )


def _moe_primal(
    spec: MoESpec,
    x: torch.Tensor,
    S: int,
    exact: bool,
    *,
    save_scores_u: bool = False,
) -> tuple[torch.Tensor, MoE]:
    """Primal sparse MoE MLP on ``x`` ``[B, T, d]``; returns ``(out [B, T, d], map)``."""
    B, T, d = x.shape
    N = T - S
    dt = spec.gate_up_proj.dtype
    work = promote_work_dtype(dt)
    BT = B * T
    x_flat = x.reshape(BT, d)
    x_dt = x_flat.to(dt)
    x_w = x_flat.to(work)

    if save_scores_u and spec.router_b is not None:
        logits_nb = F.linear(x_w, spec.router_w.to(work))
        logits = logits_nb + spec.router_b.to(work)
    else:
        logits = F.linear(x_w, spec.router_w.to(work), None if spec.router_b is None else spec.router_b.to(work))
        logits_nb = logits
    ru_pre = logits_nb.view(B, T, -1)[:, S:].reshape(B * N, -1) if save_scores_u else None
    probs = torch.softmax(logits, dim=-1)
    w_slot, idx = torch.topk(probs, k=spec.top_k, dim=-1)
    if spec.norm_topk_prob:
        w_slot = w_slot / w_slot.sum(dim=-1, keepdim=True)

    I = spec.intermediate_dim
    k = spec.top_k
    E = spec.num_experts

    flat_idx = idx.flatten()
    order = torch.argsort(flat_idx, stable=True)
    pos_all = order // k
    offs_all = _expert_offs(flat_idx, E)
    gu = _gmm(x_dt.index_select(0, pos_all), spec.gate_up_proj, offs_all)
    gate, up = gu[:, :I], gu[:, I:]
    eo = _gmm((apply_act(spec.act_name, gate) * up).to(dt), spec.down_proj, offs_all)
    w_all = w_slot.flatten().index_select(0, order)
    out_flat = torch.zeros(BT, d, device=x.device, dtype=work)
    out_flat.index_add_(0, pos_all, eo.to(work) * w_all[:, None])

    sh: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
    ws: torch.Tensor | None = None
    sg1: torch.Tensor | None = None
    dsg: torch.Tensor | None = None
    so1: torch.Tensor | None = None
    su_pre: torch.Tensor | None = None
    if spec.shared_expert is not None:
        so, sm = _dense_primal(spec.shared_expert, x, S, exact)
        if spec.shared_expert_gate_w is None:
            sg = torch.ones((B, T, 1), device=x.device, dtype=work)
            ws = None
        else:
            sg_lin = F.linear(x.to(work), spec.shared_expert_gate_w.to(work))
            if save_scores_u:
                su_pre = sg_lin[:, S:].reshape(B * N, -1)
            sg = torch.sigmoid(sg_lin)
            ws = spec.shared_expert_gate_w
        out_flat = out_flat + (sg * so).reshape(BT, d)
        sh = (sm.wg, sm.wu, sm.wd, sm.cg, sm.cu)
        sg1 = sg[:, S:].reshape(B * N, 1).contiguous()
        dsg = (sg1 * (1.0 - sg1)).contiguous()
        so1 = so[:, S:].reshape(B * N, d).contiguous()

    # Keep only valid rows (t >= S within each batch document b in 0..B-1) without boolean-mask syncs.
    if S == 0:
        new_pos = pos_all
        g_v, u_v = gate.to(work), up.to(work)
        valid_pair_id = order
        offs_valid = offs_all
    else:
        t_of_pos = pos_all % T
        b_of_pos = pos_all // T
        keep = t_of_pos >= S
        keep_idx = torch.argsort((~keep).to(torch.int8), stable=True)[: B * N * k]
        new_pos = b_of_pos.index_select(0, keep_idx) * N + (t_of_pos.index_select(0, keep_idx) - S)
        g_v = gate.index_select(0, keep_idx).to(work)
        u_v = up.index_select(0, keep_idx).to(work)
        order_keep = order.index_select(0, keep_idx)
        slot_of_keep = order_keep % k
        valid_pair_id = new_pos * k + slot_of_keep
        offs_valid = _expert_offs(flat_idx.index_select(0, order_keep), E)

    if exact:
        cg_v = act_derivative(spec.act_name, g_v) * u_v
        cu_v = apply_act(spec.act_name, g_v)
    else:
        cg_v = HALF_RULE_BETA * act_factor(spec.act_name, g_v) * u_v
        cu_v = HALF_RULE_BETA * apply_act(spec.act_name, g_v)

    eo_slot = torch.empty(BT * k, d, device=x.device, dtype=work)
    eo_slot.index_copy_(0, order, eo.to(work))
    eo_valid = eo_slot.view(B, T, k, d)[:, S:].reshape(B * N, k, d).contiguous()

    # Build inverse mapping from (valid_row, slot) -> sorted valid pair index.
    inv = torch.empty(B * N * k, dtype=torch.long, device=x.device)
    inv.index_copy_(0, valid_pair_id, torch.arange(B * N * k, device=x.device))

    w_slot_v = w_slot.view(B, T, k)[:, S:].reshape(B * N, k).contiguous()
    idx_v = idx.view(B, T, k)[:, S:].reshape(B * N, k).contiguous()
    p_all_v = None if spec.norm_topk_prob else probs.view(B, T, E)[:, S:].reshape(B * N, E).contiguous()

    m = MoE(
        w_gu=spec.gate_up_proj,
        w_dn=spec.down_proj,
        w_r=spec.router_w,
        pos=new_pos.contiguous(),
        inv=inv.view(B * N, k).contiguous(),
        offs=offs_valid,
        slot_w=w_slot_v,
        idx=idx_v,
        cg=cg_v.to(dt).contiguous(),
        cu=cu_v.to(dt).contiguous(),
        eo=eo_valid,
        sh=sh,
        ws=ws,
        sg=sg1,
        dsg=dsg,
        so=so1,
        p_all=p_all_v,
        ru=ru_pre,
        su=su_pre,
    )
    return out_flat.view(B, T, d), m


def _moe_scores_norm(
    m: MoE,
    norm: NormSpec,
    h: torch.Tensor,
    r: torch.Tensor,
    S: int,
    work: torch.dtype,
    *,
    reuse_pre_u: bool = False,
) -> MoE:
    """Attach radial scores-norm correction for sparse MLP router & shared-expert gate."""
    x = h[:, S:].reshape(-1, h.shape[-1]).to(work)
    if norm.centred:
        x = x - x.mean(dim=-1, keepdim=True)
    rr = r[:, S:].reshape(-1, 1).to(work)
    rx = x * rr.square()
    if reuse_pre_u and norm.bias is None:
        return m._replace(rx=rx)
    nw = norm.effective_weight(work)
    u = x * rr if nw is None else nw * x * rr
    su = None if m.ws is None else F.linear(u, m.ws.to(work))
    return m._replace(rx=rx, ru=F.linear(u, m.w_r.to(work)), su=su)


def _slice_norm(n: Norm | None, s: int, e: int) -> Norm | None:
    if n is None:
        return None
    return Norm(n.a[s:e], None if n.x is None else n.x[s:e], None if n.r is None else n.r[s:e], n.c)


def slice_mlp(m: Layer, s: int, e: int) -> MLPChunk:
    """Views of a dense MLP's per-row constants and surrounding norms for rows ``s:e``."""
    if not isinstance(m.mlp, DenseMLP):
        raise TypeError(f"slice_mlp requires a DenseMLP layer, got {type(m.mlp).__name__}")
    g = m.mlp
    sub = DenseMLP(g.wg, g.wu, g.wd, g.cg[s:e], None if g.cu is None else g.cu[s:e])
    return MLPChunk(sub, _slice_norm(m.n2, s, e), _slice_norm(m.post2, s, e), m.s, m.fp8)


@torch.library.custom_op("relp::contract_rows_chunked", mutates_args=())
def _contract_rows_chunked(
    wg: torch.Tensor,
    wu: torch.Tensor | None,
    wd: torch.Tensor,
    cg: torch.Tensor,
    cu: torch.Tensor | None,
    n2_a: torch.Tensor | None,
    f_step: int,
    backend: str,
) -> torch.Tensor:
    """Chunked dense MLP row contraction kept opaque to TorchInductor so multi-chunk loops never unroll."""
    n, (d_ff, d) = int(cg.shape[0]), (int(wg.shape[0]), int(wg.shape[1]))
    dt = wd.dtype
    work = promote_work_dtype(dt)
    acc = wd.new_zeros((int(wd.shape[0]), n * d), dtype=work)
    if backend in ("cuda", "mps"):
        build_fn = cuda_kernels.build_rows_bf16 if backend == "cuda" else mps_kernels.build_rows
        for f0 in range(0, d_ff, f_step):
            f1 = min(f0 + f_step, d_ff)
            rows = build_fn(
                wg[f0:f1],
                None if wu is None else wu[f0:f1],
                cg[:, f0:f1],
                None if cu is None else cu[:, f0:f1],
                n2_a,
            )
            acc.add_(wd[:, f0:f1] @ rows)
    elif backend == "cpu_low":
        n2_w = None if n2_a is None else n2_a.to(work)
        for f0 in range(0, d_ff, f_step):
            f1 = min(f0 + f_step, d_ff)
            rows_f = cg[:, f0:f1].to(work).T[..., None] * wg[f0:f1].to(work)[:, None]
            if wu is not None and cu is not None:
                rows_f.addcmul_(cu[:, f0:f1].to(work).T[..., None], wu[f0:f1].to(work)[:, None])
            if n2_w is not None:
                rows_f.mul_(n2_w[None])
            acc.add_(wd[:, f0:f1].to(work) @ rows_f.flatten(1))
    else:
        for f0 in range(0, d_ff, f_step):
            f1 = min(f0 + f_step, d_ff)
            rows_f = cg[:, f0:f1].T[..., None] * wg[f0:f1, None]
            if wu is not None and cu is not None:
                rows_f.addcmul_(cu[:, f0:f1].T[..., None], wu[f0:f1, None])
            if n2_a is not None:
                rows_f.mul_(n2_a[None])
            acc.add_(wd[:, f0:f1] @ rows_f.flatten(1))
    return acc.to(dt).unflatten(1, (n, d)).transpose(0, 1).contiguous()


@_contract_rows_chunked.register_fake
def _contract_rows_chunked_fake(
    wg: torch.Tensor,
    wu: torch.Tensor | None,
    wd: torch.Tensor,
    cg: torch.Tensor,
    cu: torch.Tensor | None,
    n2_a: torch.Tensor | None,
    f_step: int,
    backend: str,
) -> torch.Tensor:
    return wd.new_empty(cg.shape[0], wd.shape[0], wg.shape[1])


def _contract_rows(g: DenseMLP, n2_a: torch.Tensor | None = None) -> torch.Tensor:
    """Contract a dense MLP's map for ``n`` rows into ``[n, d_out, d_in]``."""
    n, (d_ff, d) = int(g.cg.shape[0]), (int(g.wg.shape[0]), int(g.wg.shape[1]))
    dt = g.wd.dtype
    work = promote_work_dtype(dt)
    elem = g.wg.element_size()
    row_bytes = max(1, n * d * elem)

    use_cuda_rows = cuda_kernels.available() and g.wd.is_cuda and dt in (torch.bfloat16, torch.float16)
    use_mps_rows = (
        not use_cuda_rows
        and g.wd.is_mps
        and mps_kernels.available()
        and dt in (torch.bfloat16, torch.float16, torch.float32)
    )
    if use_cuda_rows or use_mps_rows:
        raw_step = max(1, _CONTRACT_ROWS_BUDGET_BYTES // row_bytes)
        f_step = d_ff if raw_step >= d_ff else max(64, (raw_step // 64) * 64)
        build_fn = cuda_kernels.build_rows_bf16 if use_cuda_rows else mps_kernels.build_rows
        if f_step >= d_ff:
            rows = build_fn(g.wg, g.wu, g.cg, g.cu, n2_a)
            return (g.wd @ rows).unflatten(1, (n, d)).transpose(0, 1)
        return _contract_rows_chunked(
            g.wg, g.wu, g.wd, g.cg, g.cu, n2_a, f_step, "cuda" if use_cuda_rows else "mps"
        )

    cpu_low = g.wd.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)
    row_bytes_fb = max(1, n * d * (4 if cpu_low else elem))
    f_step = max(1, min(d_ff, (64 * 1024 * 1024) // row_bytes_fb))
    if cpu_low:
        n2_w = None if n2_a is None else n2_a.to(work)
        if f_step >= d_ff:
            rows_f = g.cg.to(work).T[..., None] * g.wg.to(work)[:, None]
            if g.wu is not None and g.cu is not None:
                rows_f.addcmul_(g.cu.to(work).T[..., None], g.wu.to(work)[:, None])
            if n2_w is not None:
                rows_f.mul_(n2_w[None])
            return (g.wd.to(work) @ rows_f.flatten(1)).to(dt).unflatten(1, (n, d)).transpose(0, 1)
        return _contract_rows_chunked(g.wg, g.wu, g.wd, g.cg, g.cu, n2_a, f_step, "cpu_low")
    if f_step >= d_ff:
        rows_f = g.cg.T[..., None] * g.wg[:, None]
        if g.wu is not None and g.cu is not None:
            rows_f.addcmul_(g.cu.T[..., None], g.wu[:, None])
        if n2_a is not None:
            rows_f.mul_(n2_a[None])
        return (g.wd @ rows_f.flatten(1)).unflatten(1, (n, d)).transpose(0, 1)
    return _contract_rows_chunked(g.wg, g.wu, g.wd, g.cg, g.cu, n2_a, f_step, "fallback")


def contract_chunk_fp8(
    c: MLPChunk,
    seed: torch.Tensor,
    wd8: tuple[torch.Tensor, torch.Tensor],
    w_max: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Build ``M`` ``[n, d, d]`` for ``c`` via unbiased stochastically rounded FP8."""
    return cuda_kernels.contract_fp8_sr(
        c.mlp.wg,
        c.mlp.wu,
        c.mlp.wd,
        c.mlp.cg,
        c.mlp.cu,
        None,
        None,
        seed,
        wd8=wd8,
        w_max=w_max,
    )


def mlp_bmm_jvp(c: MLPChunk, M: torch.Tensor, Xc: torch.Tensor) -> torch.Tensor:
    """Apply pre-contracted ``M`` ``[n, d, d]`` in JVP mode."""
    dt = M.dtype
    work = promote_work_dtype(dt)
    cpu_low = M.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)
    rescale = dt == torch.float16
    fold_in = (not c.fp8) and _pure_scale(c.n2, rescale)
    xm = Xc if fold_in else _nj(c.n2, Xc.to(work))
    xt = xm.transpose(0, 1)
    if cpu_low:
        z = torch.bmm(xt if xt.dtype == work else xt.to(work), M.to(work).mT)
    elif rescale:
        xt = xt.to(work)
        sc = xt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        z = torch.bmm((xt / sc).to(dt), M.mT).to(work) * sc
    else:
        z = torch.bmm(xt if xt.dtype == dt else xt.to(dt), M.mT).to(work)
    return _nj(c.post2, z.transpose(0, 1))


def mlp_bmm_vjp(c: MLPChunk, M: torch.Tensor, Gc: torch.Tensor) -> torch.Tensor:
    """Apply pre-contracted ``M`` ``[n, d, d]`` in VJP mode."""
    dt = M.dtype
    work = promote_work_dtype(dt)
    cpu_low = M.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)
    rescale = dt == torch.float16
    fold_in = (not c.fp8) and _pure_scale(c.n2, rescale)
    gz = Gc if c.post2 is None else _nt(c.post2, Gc.to(work))
    gt = gz.transpose(0, 1)
    if cpu_low:
        gm = torch.bmm(gt if gt.dtype == work else gt.to(work), M.to(work))
    elif rescale:
        gt = gt.to(work)
        sc = gt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        gm = torch.bmm((gt / sc).to(dt), M).to(work) * sc
    else:
        gm = torch.bmm(gt if gt.dtype == dt else gt.to(dt), M).to(work)
    gm = gm.transpose(0, 1)
    return gm if fold_in else _nt(c.n2, gm)


def _mlp_jvp(m: DenseMLP, xn: torch.Tensor) -> torch.Tensor:
    dt = m.wd.dtype
    work = promote_work_dtype(dt)
    if xn.device.type == "cpu" and dt in (torch.bfloat16, torch.float16):
        xf = xn.to(work)
        h = m.cg.to(work) * F.linear(xf, m.wg.to(work))
        if m.wu is not None and m.cu is not None:
            h = h + m.cu.to(work) * F.linear(xf, m.wu.to(work))
        return F.linear(h, m.wd.to(work))
    h = m.cg * F.linear(xn, m.wg)
    if m.wu is not None and m.cu is not None:
        h = h + m.cu * F.linear(xn, m.wu)
    return F.linear(h, m.wd).to(work)


def _mlp_vjp(m: DenseMLP, G: torch.Tensor) -> torch.Tensor:
    dt = m.wd.dtype
    work = promote_work_dtype(dt)
    if G.device.type == "cpu" and dt in (torch.bfloat16, torch.float16):
        gp = G.to(work) @ m.wd.to(work)
        gx = (m.cg.to(work) * gp) @ m.wg.to(work)
        if m.wu is not None and m.cu is not None:
            gx = gx + (m.cu.to(work) * gp) @ m.wu.to(work)
        return gx
    gp = G.to(dt) @ m.wd
    gx = (m.cg * gp) @ m.wg
    if m.wu is not None and m.cu is not None:
        gx = gx + (m.cu * gp) @ m.wu
    return gx.to(work)


def mlp_chunk_jvp(c: MLPChunk, Xc: torch.Tensor) -> torch.Tensor:
    """Tiled contracted dense MLP JVP over ``Xc`` ``[k, n, d]``."""
    dt = c.mlp.wd.dtype
    work = promote_work_dtype(dt)
    cpu_low = c.mlp.wd.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    M = _contract_rows(c.mlp, c.n2.a.to(dt) if (fold_in and c.n2 is not None) else None)
    xm = Xc if fold_in else _nj(c.n2, Xc.to(work))
    xt = xm.transpose(0, 1)
    if cpu_low:
        z = torch.bmm(xt if xt.dtype == work else xt.to(work), M.to(work).mT)
    elif rescale:
        xt = xt.to(work)
        sc = xt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        z = torch.bmm((xt / sc).to(dt), M.mT).to(work) * sc
    else:
        z = torch.bmm(xt if xt.dtype == dt else xt.to(dt), M.mT).to(work)
    return _nj(c.post2, z.transpose(0, 1))


def mlp_chunk_vjp(c: MLPChunk, Gc: torch.Tensor) -> torch.Tensor:
    """Tiled contracted dense MLP VJP over ``Gc`` ``[k, n, d]``."""
    dt = c.mlp.wd.dtype
    work = promote_work_dtype(dt)
    cpu_low = c.mlp.wd.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    M = _contract_rows(c.mlp, c.n2.a.to(dt) if (fold_in and c.n2 is not None) else None)
    gz = Gc if c.post2 is None else _nt(c.post2, Gc.to(work))
    gt = gz.transpose(0, 1)
    if cpu_low:
        gm = torch.bmm(gt if gt.dtype == work else gt.to(work), M.to(work))
    elif rescale:
        gt = gt.to(work)
        sc = gt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        gm = torch.bmm((gt / sc).to(dt), M).to(work) * sc
    else:
        gm = torch.bmm(gt if gt.dtype == dt else gt.to(dt), M).to(work)
    gm = gm.transpose(0, 1)
    return gm if fold_in else _nt(c.n2, gm)


def _combine(m: MoE, y: torch.Tensor) -> torch.Tensor:
    work = promote_work_dtype(y.dtype if m.w_gu is None else m.w_gu.dtype)
    if work == torch.float32 and cuda_kernels.available() and y.is_cuda:
        return cuda_kernels.moe_combine(m.inv, m.slot_w, y)
    if (
        work == torch.float32
        and y.is_mps
        and mps_kernels.available()
        and y.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return mps_kernels.moe_combine(m.inv, m.slot_w, y)
    n_tok, k_slots = int(m.inv.shape[0]), int(m.inv.shape[1])
    b_dir, d_out = int(y.shape[1]), int(y.shape[2])
    out = y.new_zeros((n_tok, b_dir, d_out), dtype=work)
    sw = m.slot_w.to(work)
    for s in range(k_slots):
        out.addcmul_(y[m.inv[:, s]].to(work), sw[:, s, None, None])
    return out.transpose(0, 1)


def _experts_fwd(m: MoE, x: torch.Tensor) -> torch.Tensor:
    b, _, d = x.shape
    I = int(m.cg.shape[-1])
    offs = m.offs * b
    work = promote_work_dtype(m.w_gu.dtype)
    if work == torch.float32 and cuda_kernels.available() and x.is_cuda and I % 16 == 0 and d % 16 == 0:
        h = cuda_kernels.moe_up(m.pos, m.offs, m.cg, m.cu, x, m.w_gu, jvp=True)
    else:
        xt = x.transpose(0, 1).contiguous().index_select(0, m.pos).reshape(-1, d)
        gu = _gmm(xt, m.w_gu, offs).view(-1, b, 2 * I)
        h = (m.cg[:, None] * gu[..., :I] + m.cu[:, None] * gu[..., I:]).reshape(-1, I)
    return _combine(m, _gmm(h, m.w_dn, offs).view(-1, b, d))


def _experts_bwd(m: MoE, g: torch.Tensor) -> torch.Tensor:
    b, _, d = g.shape
    I = int(m.cg.shape[-1])
    offs = m.offs * b
    work = promote_work_dtype(m.w_gu.dtype)
    if work == torch.float32 and cuda_kernels.available() and g.is_cuda and I % 16 == 0 and d % 16 == 0:
        h = cuda_kernels.moe_up(m.pos, m.offs, m.cg, m.cu, g, m.w_dn, jvp=False)
    else:
        gt = g.transpose(0, 1).contiguous().index_select(0, m.pos).reshape(-1, d)
        gp = _gmm(gt, m.w_dn.transpose(1, 2), offs).view(-1, b, I)
        h = torch.cat((m.cg[:, None] * gp, m.cu[:, None] * gp), dim=-1).reshape(-1, 2 * I)
    return _combine(m, _gmm(h, m.w_gu.transpose(1, 2), offs).view(-1, b, d))


def _moe_jvp(m: MoE, xn: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
    work = promote_work_dtype(m.w_gu.dtype)
    if m.rx is not None and c is None:
        xn, c = xn[..., :-1], xn[..., -1:].to(work)
    b, _, _ = xn.shape
    out = _experts_fwd(m, xn)
    dl = _lin(xn, m.w_r).to(work)
    if c is not None and m.ru is not None:
        dl = dl - c * m.ru
    ds = dl.gather(-1, m.idx.expand(b, -1, -1))
    mean = (m.slot_w * ds if m.p_all is None else m.p_all * dl).sum(dim=-1, keepdim=True)
    dw = m.slot_w * (ds - mean)
    out = out + torch.einsum("bnk,nkd->bnd", dw, m.eo)
    if m.sh is not None and m.sg is not None:
        wg, wu, wd, scg, scu = m.sh
        if xn.device.type == "cpu" and wd.dtype in (torch.bfloat16, torch.float16):
            xf = xn.to(work)
            h_sh = scg.to(work) * F.linear(xf, wg.to(work))
            if wu is not None and scu is not None:
                h_sh = h_sh + scu.to(work) * F.linear(xf, wu.to(work))
            out = out + m.sg * F.linear(h_sh, wd.to(work))
        else:
            h_sh = scg * F.linear(xn, wg)
            if wu is not None and scu is not None:
                h_sh = h_sh + scu * F.linear(xn, wu)
            out = out + m.sg * F.linear(h_sh, wd).to(work)
        if m.ws is not None and m.dsg is not None and m.so is not None:
            ds_g = _lin(xn, m.ws).to(work)
            if c is not None and m.su is not None:
                ds_g = ds_g - c * m.su
            out = out + m.dsg * ds_g * m.so
    return out


def _moe_vjp(
    m: MoE,
    G: torch.Tensor,
    split_rx: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    dt = m.w_gu.dtype
    work = promote_work_dtype(dt)
    b, N, _ = G.shape
    gw = m.slot_w * torch.einsum("bnd,nkd->bnk", G, m.eo)
    gl = torch.zeros(b, N, m.w_r.shape[0], device=G.device, dtype=work).scatter_add(
        -1,
        m.idx.expand(b, -1, -1),
        gw if m.p_all is not None else gw - m.slot_w * gw.sum(dim=-1, keepdim=True),
    )
    if m.p_all is not None:
        gl = gl - m.p_all * gw.sum(dim=-1, keepdim=True)
    cpu_low = G.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)
    gx = (gl @ m.w_r.to(work)) if cpu_low else (gl.to(dt) @ m.w_r).to(work)
    e: torch.Tensor | None = None if (m.rx is None or m.ru is None) else -(gl * m.ru).sum(dim=-1, keepdim=True)
    if m.sh is not None and m.sg is not None:
        wg, wu, wd, scg, scu = m.sh
        if cpu_low:
            gp = (m.sg * G) @ wd.to(work)
            gx_sh = (scg.to(work) * gp) @ wg.to(work)
            if wu is not None and scu is not None:
                gx_sh = gx_sh + (scu.to(work) * gp) @ wu.to(work)
            gx = gx + gx_sh
        else:
            gp = (m.sg * G).to(dt) @ wd
            gx_sh = (scg * gp) @ wg
            if wu is not None and scu is not None:
                gx_sh = gx_sh + (scu * gp) @ wu
            gx = gx + gx_sh.to(work)
        if m.ws is not None and m.dsg is not None and m.so is not None:
            gs = m.dsg * (G * m.so).sum(dim=-1, keepdim=True)
            gx = gx + ((gs @ m.ws.to(work)) if cpu_low else (gs.to(dt) @ m.ws).to(work))
            if e is not None and m.su is not None:
                e = e - gs * m.su
    gx = gx + _experts_bwd(m, G.to(dt))
    if split_rx:
        return gx, e
    return gx if e is None else torch.cat((gx, e), dim=-1)


__all__ = [
    "_combine",
    "_contract_rows",
    "_dense_primal",
    "_experts_bwd",
    "_experts_fwd",
    "_gmm",
    "_mlp_jvp",
    "_mlp_vjp",
    "_moe_jvp",
    "_moe_primal",
    "_moe_scores_norm",
    "_moe_vjp",
    "_slice_norm",
    "contract_chunk_fp8",
    "mlp_bmm_jvp",
    "mlp_bmm_vjp",
    "mlp_chunk_jvp",
    "mlp_chunk_vjp",
    "slice_mlp",
]
