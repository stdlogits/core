"""Softmax attention linear map, primal, JVP, and VJP on :class:`AttentionSpec`."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.layers.norms import (
    Attention,
    _lin,
    _lin8,
    _lin_t,
    _linear_w,
    _qk_jvp,
    _qk_normed_spec,
    _qk_vjp,
    _rope,
    cuda_kernels,
    mps_kernels,
)
from relp.rules import act_derivative
from relp.spec import AttentionSpec, NormSpec

_ATTN_WORK_BUDGET_BYTES: int = 128 * 1024 * 1024


def _attn_tile_steps(BHk: int, k_dir: int, gn: int, tp: int, work: torch.dtype) -> tuple[int, int]:
    elem = 8 if work == torch.float64 else 4
    slice_bytes = max(1, gn * tp * elem)
    max_hk = max(1, _ATTN_WORK_BUDGET_BYTES // slice_bytes)
    if BHk * k_dir <= max_hk:
        return BHk, k_dir
    k_step = min(k_dir, max(1, max_hk))
    h_step = min(BHk, max(1, max_hk // k_step))
    return h_step, k_step


@torch.library.custom_op("relp::attn_core_jvp", mutates_args=())
def _attn_core_jvp_op(
    dq_4d: torch.Tensor,
    dk_4d: torch.Tensor,
    dv_4d: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    qr: torch.Tensor,
    p: torch.Tensor,
    pv: torch.Tensor,
    sf_t: torch.Tensor | None,
    sf_scalar: float,
    s0: int,
    use_cuda_sm: bool,
    use_mps_sm: bool,
) -> torch.Tensor:
    """Tiled softmax-attention JVP core kept opaque to TorchInductor so head/dir loops never unroll symbolically."""
    BHk, k_dir, gn, hd = (int(x) for x in dq_4d.shape)
    N_doc = int(dk_4d.shape[-1])
    tp = int(kc.shape[1])
    mm_dt = dq_4d.dtype
    work = promote_work_dtype(mm_dt)
    keys = slice(s0, s0 + N_doc)
    use_fused_sm = use_cuda_sm or use_mps_sm
    h_step, k_step = _attn_tile_steps(BHk, k_dir, gn, tp, work)
    do_h = dq_4d.new_empty((BHk, k_dir, gn, hd))
    for h0 in range(0, BHk, h_step):
        h1 = min(h0 + h_step, BHk)
        hc = h1 - h0
        kc_h = kc[h0:h1] if kc.dtype == mm_dt else kc[h0:h1].to(mm_dt)
        vc_h = vc[h0:h1] if vc.dtype == mm_dt else vc[h0:h1].to(mm_dt)
        qr_h = qr[h0:h1] if qr.dtype == mm_dt else qr[h0:h1].to(mm_dt)
        p_h3 = p[h0:h1]
        p_h = p_h3[:, None]
        pv_h = pv[h0:h1] if pv.dtype == mm_dt else pv[h0:h1].to(mm_dt)
        sf_h = None if sf_t is None else sf_t[h0:h1]
        for k0 in range(0, k_dir, k_step):
            k1 = min(k0 + k_step, k_dir)
            kc_ = k1 - k0
            dq_t = dq_4d[h0:h1, k0:k1].reshape(hc, kc_ * gn, hd)
            dk_t = dk_4d[h0:h1, :, k0:k1].reshape(hc, hd, kc_ * N_doc)
            dv_t = dv_4d[h0:h1, :, k0:k1].reshape(hc, N_doc, kc_ * hd)
            ds1 = torch.bmm(dq_t, kc_h.mT).view(hc, kc_, gn, tp)
            ds2 = torch.bmm(qr_h, dk_t).view(hc, gn, kc_, N_doc)
            if use_fused_sm:
                sm_fn = cuda_kernels.attn_softmax_jvp if use_cuda_sm else mps_kernels.attn_softmax_jvp
                dp = sm_fn(ds1, ds2, p_h3, sf_h, sf_scalar, s0)
            else:
                ds = ds1.to(work)
                ds[..., keys].add_(ds2.transpose(1, 2))
                if sf_h is not None:
                    ds.mul_(sf_h[:, None])
                ds.mul_(p_h)
                ds.addcmul_(p_h, ds.sum(dim=-1, keepdim=True), value=-1.0)
                dp = ds.to(mm_dt)
                del ds
            do_tile = torch.bmm(dp.reshape(hc, kc_ * gn, tp), vc_h).view(hc, kc_, gn, hd)
            do_tile.add_(torch.bmm(pv_h, dv_t).view(hc, gn, kc_, hd).transpose(1, 2))
            do_h[h0:h1, k0:k1] = do_tile
    return do_h


@_attn_core_jvp_op.register_fake
def _attn_core_jvp_fake(
    dq_4d: torch.Tensor,
    dk_4d: torch.Tensor,
    dv_4d: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    qr: torch.Tensor,
    p: torch.Tensor,
    pv: torch.Tensor,
    sf_t: torch.Tensor | None,
    sf_scalar: float,
    s0: int,
    use_cuda_sm: bool,
    use_mps_sm: bool,
) -> torch.Tensor:
    return dq_4d.new_empty(dq_4d.shape)


@torch.library.custom_op("relp::attn_core_vjp", mutates_args=())
def _attn_core_vjp_op(
    go_4d: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    qr: torch.Tensor,
    p: torch.Tensor,
    sf_t: torch.Tensor | None,
    sf_scalar: float,
    s0: int,
    n_doc: int,
    use_cuda_sm: bool,
    use_mps_sm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiled softmax-attention VJP core kept opaque to TorchInductor so head/dir loops never unroll symbolically."""
    BHk, k_dir, gn, hd = (int(x) for x in go_4d.shape)
    tp = int(kc.shape[1])
    mm_dt = go_4d.dtype
    work = promote_work_dtype(mm_dt)
    keys = slice(s0, s0 + n_doc)
    use_fused_sm = use_cuda_sm or use_mps_sm
    h_step, k_step = _attn_tile_steps(BHk, k_dir, gn, tp, work)
    gq_h = go_4d.new_empty((BHk, k_dir, gn, hd))
    gk_h = go_4d.new_empty((BHk, k_dir, n_doc, hd))
    for h0 in range(0, BHk, h_step):
        h1 = min(h0 + h_step, BHk)
        hc = h1 - h0
        kc_h = kc[h0:h1] if kc.dtype == mm_dt else kc[h0:h1].to(mm_dt)
        vc_h = vc[h0:h1] if vc.dtype == mm_dt else vc[h0:h1].to(mm_dt)
        qr_h = qr[h0:h1] if qr.dtype == mm_dt else qr[h0:h1].to(mm_dt)
        p_h3 = p[h0:h1]
        p_h = p_h3[:, None]
        sf_h = None if sf_t is None else sf_t[h0:h1]
        for k0 in range(0, k_dir, k_step):
            k1 = min(k0 + k_step, k_dir)
            kc_ = k1 - k0
            go_t = go_4d[h0:h1, k0:k1].reshape(hc, kc_ * gn, hd)
            gp_in = torch.bmm(go_t, vc_h.mT).view(hc, kc_, gn, tp)
            if use_fused_sm:
                sm_fn = cuda_kernels.attn_softmax_vjp if use_cuda_sm else mps_kernels.attn_softmax_vjp
                gs = sm_fn(gp_in, p_h3, sf_h, sf_scalar)
            else:
                gp = gp_in.to(work)
                gp.mul_(p_h)
                gp.addcmul_(p_h, gp.sum(dim=-1, keepdim=True), value=-1.0)
                if sf_h is not None:
                    gp.mul_(sf_h[:, None])
                gs = gp.to(mm_dt)
                del gp
            gq_h[h0:h1, k0:k1] = torch.bmm(gs.reshape(hc, kc_ * gn, tp), kc_h).view(hc, kc_, gn, hd)
            gk_h[h0:h1, k0:k1] = torch.matmul(gs[..., keys].mT, qr_h[:, None])
    return gq_h, gk_h


@_attn_core_vjp_op.register_fake
def _attn_core_vjp_fake(
    go_4d: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    qr: torch.Tensor,
    p: torch.Tensor,
    sf_t: torch.Tensor | None,
    sf_scalar: float,
    s0: int,
    n_doc: int,
    use_cuda_sm: bool,
    use_mps_sm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    BHk, k_dir, _, hd = go_4d.shape
    return go_4d.new_empty(go_4d.shape), go_4d.new_empty((BHk, k_dir, n_doc, hd))


def _attention_primal(
    spec: AttentionSpec,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor,
    S: int,
    exact: bool,
    *,
    save_scores_u: bool = False,
) -> tuple[torch.Tensor, Attention]:
    """Primal softmax attention on ``x`` ``[B, T, d]`` in ``work`` precision; returns ``(out [B, T, d], map)``.

    ``cos``/``sin`` have shape ``[T, 1, rd]``; ``mask`` has shape ``[B, 1, T, Tp]`` or ``[1, 1, T, Tp]``.
    """
    B, T, _ = x.shape
    tp = int(mask.shape[-1])
    N = T - S
    dt = spec.wo.dtype
    work = promote_work_dtype(dt)
    Hq, Hk, hd = spec.n_heads, spec.n_kv_heads, spec.head_dim
    g = spec.group_size
    gated = spec.is_gated
    gate: torch.Tensor | None = None
    qu_pre: torch.Tensor | None = None
    ku_pre: torch.Tensor | None = None
    gu_pre: torch.Tensor | None = None

    if spec.wqkv is not None:
        if save_scores_u and spec.bqkv is not None:
            qkv_nb = F.linear(x.to(work), spec.wqkv.to(work))
            qkv = qkv_nb + spec.bqkv.to(work)
        else:
            qkv = _linear_w(x, spec.wqkv, spec.bqkv, work)
            qkv_nb = qkv
        if spec.wqkv_layout == "chunked":
            q_all, k_all, v_all = qkv.split([Hq * hd, Hk * hd, Hk * hd], dim=-1)
            q = q_all.view(B, T, Hq, hd)
            k = k_all.view(B, T, Hk, hd)
            v = v_all.view(B, T, Hk, hd)
            if save_scores_u:
                qn_all, kn_all, _ = qkv_nb[:, S:].split([Hq * hd, Hk * hd, Hk * hd], dim=-1)
                if spec.q_norm is None:
                    qu_pre = qn_all.reshape(B * N, Hq, hd)
                if spec.k_norm is None:
                    ku_pre = kn_all.reshape(B * N, Hk, hd)
        else:
            q, k, v = qkv.view(B, T, Hk, 3, hd).unbind(dim=3)
            if save_scores_u:
                qn_v, kn_v, _ = qkv_nb[:, S:].reshape(B * N, Hk, 3, hd).unbind(dim=2)
                if spec.q_norm is None:
                    qu_pre = qn_v
                if spec.k_norm is None:
                    ku_pre = kn_v
    else:
        assert spec.wq is not None and spec.wk is not None
        if save_scores_u and spec.bq is not None and (spec.q_norm is None or spec.gate_in_q):
            qp_nb = F.linear(x.to(work), spec.wq.to(work))
            qp = qp_nb + spec.bq.to(work)
        else:
            qp = _linear_w(x, spec.wq, spec.bq, work)
            qp_nb = qp
        if spec.gate_in_q:
            qp = qp.view(B, T, Hq, 2 * hd)
            q = qp[..., :hd]
            gate = qp[..., hd:].reshape(B, T, Hq * hd)
            if save_scores_u:
                qpn_v = qp_nb[:, S:].reshape(B * N, Hq, 2 * hd)
                if spec.q_norm is None:
                    qu_pre = qpn_v[..., :hd]
                if gated:
                    gu_pre = qpn_v[..., hd:].reshape(B * N, Hq * hd)
        else:
            q = qp.view(B, T, Hq, hd)
            if save_scores_u and spec.q_norm is None:
                qu_pre = qp_nb[:, S:].reshape(B * N, Hq, hd)
            if spec.w_gate is not None:
                if save_scores_u and spec.b_gate is not None:
                    g_nb = F.linear(x.to(work), spec.w_gate.to(work))
                    gate = g_nb + spec.b_gate.to(work)
                    gu_pre = g_nb[:, S:].reshape(B * N, -1)
                else:
                    gate = _linear_w(x, spec.w_gate, spec.b_gate, work)
                    if save_scores_u:
                        gu_pre = gate[:, S:].reshape(B * N, -1)
        if save_scores_u and spec.bk is not None and spec.k_norm is None:
            k_nb = F.linear(x.to(work), spec.wk.to(work))
            k = (k_nb + spec.bk.to(work)).view(B, T, Hk, hd)
            ku_pre = k_nb[:, S:].reshape(B * N, Hk, hd)
        else:
            k = _linear_w(x, spec.wk, spec.bk, work).view(B, T, Hk, hd)
            if save_scores_u and spec.k_norm is None:
                ku_pre = k[:, S:].reshape(B * N, Hk, hd)
        v = k if spec.wv is None else _linear_w(x, spec.wv, spec.bv, work).view(B, T, Hk, hd)

    ks = spec.key_shift_dims
    if ks > 0:
        k = torch.cat((F.pad(k[:, :-1, :, :ks], (0, 0, 0, 0, 1, 0)), k[:, :, :, ks:]), dim=-1)

    q_silu_d: torch.Tensor | None = None
    k_silu_d: torch.Tensor | None = None
    if spec.qk_silu:
        q_v = q[:, S:].reshape(B * N, Hq, hd)
        k_v = k[:, S:].reshape(B * N, Hk, hd)
        if exact:
            q_silu_d = act_derivative("silu", q_v).contiguous()
            k_silu_d = act_derivative("silu", k_v).contiguous()
        else:
            q_silu_d = torch.sigmoid(q_v).contiguous()
            k_silu_d = torch.sigmoid(k_v).contiguous()
        q = F.silu(q)
        k = F.silu(k)

    qn, rq, q_pre = _qk_normed_spec(spec.q_norm, q, work)
    kn, rk, k_pre = _qk_normed_spec(spec.k_norm, k, work)
    vn, rv, v_pre = _qk_normed_spec(spec.v_norm, v, work)

    B_f = None if spec.B is None else spec.B.to(work)
    if B_f is not None:
        qn = torch.einsum("bthk,hke->bthe", qn, B_f)

    cos_w, sin_w = cos.to(work), sin.to(work)  # [T, 1, rd]
    qr_all = _rope(qn, cos_w.unsqueeze(0), sin_w.unsqueeze(0))  # [B, T, Hq, hd]
    kr_all = _rope(kn, cos_w.unsqueeze(0), sin_w.unsqueeze(0))  # [B, T, Hk, hd]

    # Fold B into Hk: BHk = B * Hk
    BHk = B * Hk
    qr_g = qr_all.view(B, T, Hk, g, hd).permute(0, 2, 3, 1, 4).reshape(BHk, g, T, hd)
    kt = kr_all.permute(0, 2, 1, 3).reshape(BHk, T, hd)
    vt = vn.permute(0, 2, 1, 3).reshape(BHk, T, hd)

    pad_t = tp - T
    kt_pad = F.pad(kt, (0, 0, 0, pad_t))
    vt_pad = F.pad(vt, (0, 0, 0, pad_t))
    vc = F.pad(vt - vt.mean(dim=1, keepdim=True), (0, 0, 0, pad_t))

    # With logit_softcap, shifting keys by their mean does NOT cancel inside tanh(s/cap).
    if spec.logit_softcap is None:
        kc = F.pad(kt - kt.mean(dim=1, keepdim=True), (0, 0, 0, pad_t))
    else:
        kc = kt_pad

    scores = torch.matmul(qr_g, kc[:, None].mT) * spec.scaling  # [BHk, g, T, Tp]
    capped: torch.Tensor | None = None
    if spec.logit_softcap is not None:
        cap = spec.logit_softcap
        scores = cap * torch.tanh(scores / cap)
        capped = scores

    if spec.pos_bias is not None:
        pb = spec.pos_bias.to(work)
        if pb.ndim == 3:
            pb = pb.unsqueeze(0)
        pb_pad = F.pad(pb[:, :, :T, :T], (0, pad_t))  # [B_pb, H_pb, T, Tp]
        pb_5d = pb_pad.unsqueeze(2) if pb_pad.shape[1] == 1 else pb_pad.view(pb_pad.shape[0], Hk, g, T, tp)
        scores = (scores.view(B, Hk, g, T, tp) + pb_5d).view(BHk, g, T, tp)

    if mask.shape[0] == 1:
        scores = scores + mask
    else:
        scores = (scores.view(B, Hk, g, T, tp) + mask[:, None]).view(BHk, g, T, tp)

    p = torch.softmax(scores, dim=-1)  # [BHk, g, T, Tp]
    o_heads = torch.matmul(p, vt_pad[:, None])  # [BHk, g, T, hd]
    o_flat = o_heads.view(B, Hk, g, T, hd).permute(0, 3, 1, 2, 4).reshape(B, T, Hq * hd)

    sg = torch.sigmoid(gate) if (gated and gate is not None) else None
    out = _linear_w(o_flat if sg is None else (o_flat * sg), spec.wo, spec.bo, work)

    if capped is None:
        score_factor: torch.Tensor | float = float(spec.scaling)
    else:
        cap = float(spec.logit_softcap or 1.0)
        c_rows = capped[:, :, S:].reshape(BHk, g * N, tp)
        score_factor = (float(spec.scaling) * (1.0 - (c_rows / cap).square())).to(dt).contiguous()

    def _norm_w(ns: NormSpec | None) -> torch.Tensor | None:
        if ns is None:
            return None
        w = ns.effective_weight(work)
        return torch.ones(hd, device=x.device, dtype=work) if w is None else w

    def _flat_valid(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        sl = t[:, S:]
        return sl.reshape(B * N, *sl.shape[2:]).contiguous()

    v_norm_w: torch.Tensor | None = None
    if spec.v_norm is not None:
        v_norm_w = spec.v_norm.effective_weight(work)

    sg_v = _flat_valid(sg)
    dsg_v = None if sg_v is None else (sg_v * (1.0 - sg_v))

    m = Attention(
        wq=spec.wq,
        wk=spec.wk,
        wv=spec.wv,
        wqkv=spec.wqkv,
        wo=spec.wo,
        q=None if rq is None else _flat_valid(q_pre),
        rq=_flat_valid(rq),
        wqn=_norm_w(spec.q_norm),
        k=None if rk is None else _flat_valid(k_pre),
        rk=_flat_valid(rk),
        wkn=_norm_w(spec.k_norm),
        v=None if rv is None else _flat_valid(v_pre),
        rv=_flat_valid(rv),
        cos=cos_w[S:].contiguous(),
        sin=sin_w[S:].contiguous(),
        qr=qr_g[:, :, S:].reshape(BHk, g * N, hd).to(dt).contiguous(),
        kc=kc.to(dt).contiguous(),
        vc=vc.to(dt).contiguous(),
        p=p[:, :, S:].reshape(BHk, g * N, tp).to(dt).contiguous(),
        o=None if sg_v is None else _flat_valid(o_flat),
        sg=sg_v,
        dsg=dsg_v,
        scale=float(spec.scaling),
        s0=S,
        score_factor=score_factor,
        w_gate=spec.w_gate,
        gate_in_q=spec.gate_in_q,
        wqkv_layout=spec.wqkv_layout,
        qu=qu_pre,
        ku=ku_pre,
        gu=gu_pre,
        key_shift=ks,
        p_valid=None,
        q_silu_d=q_silu_d,
        k_silu_d=k_silu_d,
        B=B_f,
        v_norm_w=v_norm_w,
        batch_size=B,
        q_centred=bool(spec.q_norm is not None and spec.q_norm.centred),
        k_centred=bool(spec.k_norm is not None and spec.k_norm.centred),
        v_centred=bool(spec.v_norm is not None and spec.v_norm.centred),
    )
    return out, m


def _scores_norm(
    m: Attention,
    norm: NormSpec,
    h: torch.Tensor,
    r: torch.Tensor,
    S: int,
    work: torch.dtype,
    *,
    reuse_pre_u: bool = False,
) -> Attention:
    """Attach the radial scores-norm correction for un-normed Q/K and/or gated attention's gate."""
    x = h[:, S:].reshape(-1, h.shape[-1]).to(work)
    if norm.centred:
        x = x - x.mean(dim=-1, keepdim=True)
    rr = r[:, S:].reshape(-1, 1).to(work)
    rx = x * rr.square()
    if reuse_pre_u and norm.bias is None:
        return m._replace(rx=rx)
    nw = norm.effective_weight(work)
    u = x * rr if nw is None else nw * x * rr
    N_tot = int(x.shape[0])
    BHk, gn, hd = m.qr.shape
    Hk = BHk // m.batch_size
    N_doc = N_tot // m.batch_size
    Hq = Hk * (gn // N_doc)
    qu: torch.Tensor | None = None
    ku: torch.Tensor | None = None
    gu: torch.Tensor | None = None

    if m.wqkv is not None:
        qkv_u = F.linear(u, m.wqkv.to(work))
        if m.wqkv_layout == "chunked":
            q_u, k_u, _ = qkv_u.split([Hq * hd, Hk * hd, Hk * hd], dim=-1)
            q_u, k_u = q_u.view(N_tot, Hq, hd), k_u.view(N_tot, Hk, hd)
        else:
            q_u, k_u, _ = qkv_u.view(N_tot, Hk, 3, hd).unbind(dim=2)
        if m.wqn is None:
            qu = q_u
        if m.wkn is None:
            ku = k_u
    else:
        assert m.wq is not None and m.wk is not None
        if m.gate_in_q:
            qgu = F.linear(u, m.wq.to(work)).view(N_tot, -1, 2 * hd)
            if m.wqn is None:
                qu = qgu[..., :hd]
            if m.sg is not None:
                gu = qgu[..., hd:].reshape(N_tot, -1)
        else:
            if m.wqn is None:
                qu = F.linear(u, m.wq.to(work)).view(N_tot, -1, hd)
            if m.sg is not None and m.w_gate is not None:
                gu = F.linear(u, m.w_gate.to(work))
        if m.wkn is None:
            ku = F.linear(u, m.wk.to(work)).view(N_tot, Hk, hd)
    return m._replace(rx=rx, qu=qu, ku=ku, gu=gu)


def _attn_jvp(
    m: Attention,
    xn: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    """Push tangents ``xn`` ``[k, B*N, d]`` through softmax attention; returns ``[k, B*N, d]`` in ``work``."""
    dt = m.wo.dtype
    work = promote_work_dtype(dt)
    if m.rx is not None and c is None:
        xn, c = xn[..., :-1], xn[..., -1:].to(work)
    k_dir, N_tot, _ = xn.shape
    B_doc = m.batch_size
    N_doc = N_tot // B_doc
    BHk, gn, hd = m.qr.shape
    Hk = BHk // B_doc
    g = gn // N_doc
    Hq = Hk * g

    def w8(name: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        return None if fp8_w is None else fp8_w.get(name)

    if fp8_w is not None:
        assert seed is not None
        x8, sx = cuda_kernels.sr_fp8_quant(xn, seed)
    else:
        x8 = sx = None

    dgate: torch.Tensor | None = None
    if m.wqkv is not None:
        qkv_p = (
            _lin8(x8, sx, fp8_w["wqkv"], dt)
            if (fp8_w is not None and x8 is not None and sx is not None)
            else _lin(xn, m.wqkv)
        ).to(work)
        if m.wqkv_layout == "chunked":
            dq_f, dk_f, dv_f = qkv_p.split([Hq * hd, Hk * hd, Hk * hd], dim=-1)
            dq, dk, dv = dq_f.view(k_dir, N_tot, Hq, hd), dk_f.view(k_dir, N_tot, Hk, hd), dv_f.view(k_dir, N_tot, Hk, hd)
        else:
            dq, dk, dv = qkv_p.view(k_dir, N_tot, Hk, 3, hd).unbind(dim=3)
    else:
        assert m.wq is not None and m.wk is not None
        qp = (
            _lin8(x8, sx, fp8_w["wq"], dt)
            if (fp8_w is not None and x8 is not None and sx is not None)
            else _lin(xn, m.wq)
        ).to(work)
        if m.gate_in_q:
            qp = qp.view(k_dir, N_tot, Hq, 2 * hd)
            dq, dgate = qp[..., :hd], qp[..., hd:].reshape(k_dir, N_tot, Hq * hd)
        else:
            dq = qp.view(k_dir, N_tot, Hq, hd)
            if m.w_gate is not None:
                dgate = (
                    _lin8(x8, sx, fp8_w["w_gate"], dt)
                    if (fp8_w is not None and "w_gate" in fp8_w and x8 is not None and sx is not None)
                    else _lin(xn, m.w_gate)
                ).to(work)
        dk = (
            _lin8(x8, sx, fp8_w["wk"], dt)
            if (fp8_w is not None and x8 is not None and sx is not None)
            else _lin(xn, m.wk)
        ).view(k_dir, N_tot, Hk, hd).to(work)
        if m.wv is None:
            dv = dk
        else:
            dv_raw = (
                _lin8(x8, sx, fp8_w["wv"], dt)
                if (fp8_w is not None and x8 is not None and sx is not None)
                else _lin(xn, m.wv)
            ).view(k_dir, N_tot, Hk, hd)
            dv = dv_raw.to(work) if m.rv is not None else dv_raw

    if c is not None:
        if m.qu is not None:
            dq = dq - c[..., None] * m.qu
        if m.ku is not None:
            dk = dk - c[..., None] * m.ku
        if m.gu is not None and dgate is not None:
            dgate = dgate - c * m.gu

    if m.key_shift > 0:
        dk_b = dk.reshape(k_dir, B_doc, N_doc, Hk, hd)
        dk = torch.cat(
            (F.pad(dk_b[:, :, :-1, :, : m.key_shift], (0, 0, 0, 0, 1, 0)), dk_b[:, :, :, :, m.key_shift :]),
            dim=-1,
        ).reshape(k_dir, N_tot, Hk, hd)

    if m.q_silu_d is not None:
        dq = dq * m.q_silu_d
    if m.wqn is not None and m.q is not None and m.rq is not None:
        dq = _qk_jvp(dq, m.q, m.rq, m.wqn, m.q_centred)
    if m.B is not None:
        dq = torch.einsum("bnhk,hke->bnhe", dq, m.B)

    mm_dt = work if (xn.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)) else dt
    dq_r = _rope(dq.reshape(k_dir * B_doc, N_doc, Hq, hd), m.cos, m.sin).to(mm_dt)
    dq_4d = dq_r.reshape(k_dir, B_doc, N_doc, Hk, g, hd).permute(1, 3, 0, 4, 2, 5).reshape(BHk, k_dir, gn, hd)

    if m.k_silu_d is not None:
        dk = dk * m.k_silu_d
    if m.wkn is not None and m.k is not None and m.rk is not None:
        dk = _qk_jvp(dk, m.k, m.rk, m.wkn, m.k_centred)
    dk_r = _rope(dk.reshape(k_dir * B_doc, N_doc, Hk, hd), m.cos, m.sin).to(mm_dt)
    dk_4d = dk_r.reshape(k_dir, B_doc, N_doc, Hk, hd).permute(1, 3, 4, 0, 2).reshape(BHk, hd, k_dir, N_doc)

    if m.rv is not None and m.v is not None:
        vw: torch.Tensor | float = 1.0 if m.v_norm_w is None else m.v_norm_w
        dv = _qk_jvp(dv, m.v, m.rv, vw, m.v_centred)
    dv_4d = dv.to(mm_dt).reshape(k_dir, B_doc, N_doc, Hk, hd).permute(1, 3, 2, 0, 4).reshape(BHk, N_doc, k_dir, hd)

    keys = slice(m.s0, m.s0 + N_doc)
    pv = m.p[..., keys] if m.p_valid is None else m.p_valid
    sf_is_tensor = isinstance(m.score_factor, torch.Tensor)
    sf_scalar = 1.0 if sf_is_tensor else float(m.score_factor)
    use_cuda_sm = cuda_kernels.available() and dq_4d.is_cuda and mm_dt in (torch.bfloat16, torch.float16, torch.float32)
    use_mps_sm = (
        not use_cuda_sm
        and dq_4d.is_mps
        and mps_kernels.available()
        and mm_dt in (torch.bfloat16, torch.float16, torch.float32)
    )
    use_fused_sm = use_cuda_sm or use_mps_sm
    if not use_fused_sm and not sf_is_tensor and sf_scalar != 1.0:
        dq_4d = (dq_4d.to(work) * sf_scalar).to(mm_dt)
        dk_4d = (dk_4d.to(work) * sf_scalar).to(mm_dt)
    sf_all = m.score_factor if sf_is_tensor else None
    do_h = _attn_core_jvp_op(
        dq_4d, dk_4d, dv_4d, m.kc, m.vc, m.qr, m.p, pv, sf_all, sf_scalar, m.s0, use_cuda_sm, use_mps_sm
    )

    do = do_h.view(B_doc, Hk, k_dir, g, N_doc, hd).permute(2, 0, 4, 1, 3, 5).reshape(k_dir, N_tot, Hq * hd)
    if m.sg is not None and m.o is not None and m.dsg is not None and dgate is not None:
        do = do.to(work) * m.sg + m.o * m.dsg * dgate
    return _lin(do.to(dt), m.wo, w8("wo"), seed).to(work)


def _attn_vjp(
    m: Attention,
    G: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
    split_rx: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Pull cotangents ``G`` ``[k, B*N, d]`` back through softmax attention."""
    dt = m.wo.dtype
    work = promote_work_dtype(dt)
    k_dir, N_tot, _ = G.shape
    B_doc = m.batch_size
    N_doc = N_tot // B_doc
    BHk, gn, hd = m.qr.shape
    Hk = BHk // B_doc
    g = gn // N_doc
    Hq = Hk * g

    def w8(name: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        return None if fp8_w is None else fp8_w.get(name)

    mm_dt = work if (G.device.type == "cpu" and dt in (torch.bfloat16, torch.float16)) else dt
    gy = _lin_t(G.to(dt), m.wo, w8("wo_t"), seed)
    ggate: torch.Tensor | None = None
    if m.sg is not None and m.o is not None and m.dsg is not None:
        gy_w = gy.to(work)
        ggate = gy_w * m.o * m.dsg
        gy = gy_w * m.sg
    go_4d = gy.to(mm_dt).view(k_dir, B_doc, N_doc, Hk, g, hd).permute(1, 3, 0, 4, 2, 5).reshape(BHk, k_dir, gn, hd)

    keys = slice(m.s0, m.s0 + N_doc)
    pv = m.p[..., keys] if m.p_valid is None else m.p_valid
    sf_is_tensor = isinstance(m.score_factor, torch.Tensor)
    sf_scalar = 1.0 if sf_is_tensor else float(m.score_factor)
    use_cuda_sm = cuda_kernels.available() and go_4d.is_cuda and mm_dt in (torch.bfloat16, torch.float16, torch.float32)
    use_mps_sm = (
        not use_cuda_sm
        and go_4d.is_mps
        and mps_kernels.available()
        and mm_dt in (torch.bfloat16, torch.float16, torch.float32)
    )
    use_fused_sm = use_cuda_sm or use_mps_sm
    sf_all = m.score_factor if sf_is_tensor else None
    gq_h, gk_h = _attn_core_vjp_op(
        go_4d, m.kc, m.vc, m.qr, m.p, sf_all, sf_scalar, m.s0, N_doc, use_cuda_sm, use_mps_sm
    )

    need_scale_post = not use_fused_sm and not sf_is_tensor and sf_scalar != 1.0
    gq_raw = gq_h.view(B_doc, Hk, k_dir, g, N_doc, hd).permute(2, 0, 4, 1, 3, 5).reshape(k_dir, N_tot, Hq, hd)
    gq_need_work = (
        need_scale_post
        or int(m.cos.shape[-1]) > 0
        or m.B is not None
        or m.wqn is not None
        or m.q_silu_d is not None
        or (m.rx is not None and m.qu is not None)
    )
    gq = gq_raw.to(work) if gq_need_work else gq_raw
    gk_raw = gk_h.view(B_doc, Hk, k_dir, N_doc, hd).permute(2, 0, 3, 1, 4).reshape(k_dir, N_tot, Hk, hd)
    gk_need_work = (
        need_scale_post
        or int(m.cos.shape[-1]) > 0
        or m.wkn is not None
        or m.k_silu_d is not None
        or (m.rx is not None and m.ku is not None)
        or m.wv is None
    )
    gk = gk_raw.to(work) if gk_need_work else gk_raw
    if need_scale_post:
        gq.mul_(sf_scalar)
        gk.mul_(sf_scalar)
    go_t_all = go_4d.transpose(1, 2).reshape(BHk, gn, k_dir * hd)
    pv_mm = pv if pv.dtype == mm_dt else pv.to(mm_dt)
    gv_raw = (
        torch.bmm(pv_mm.mT, go_t_all)
        .view(B_doc, Hk, N_doc, k_dir, hd)
        .permute(3, 0, 2, 1, 4)
        .reshape(k_dir, N_tot, Hk, hd)
    )
    gv = gv_raw.to(work) if (m.rv is not None or m.wv is None) else gv_raw

    gq = _rope(gq.reshape(k_dir * B_doc, N_doc, Hq, hd), m.cos, -m.sin).reshape(k_dir, N_tot, Hq, hd)
    if m.B is not None:
        gq = torch.einsum("bnhe,hke->bnhk", gq, m.B)
    if m.wqn is not None and m.q is not None and m.rq is not None:
        gq = _qk_vjp(gq, m.q, m.rq, m.wqn, m.q_centred)
    if m.q_silu_d is not None:
        gq = gq * m.q_silu_d

    gk = _rope(gk.reshape(k_dir * B_doc, N_doc, Hk, hd), m.cos, -m.sin).reshape(k_dir, N_tot, Hk, hd)
    if m.wkn is not None and m.k is not None and m.rk is not None:
        gk = _qk_vjp(gk, m.k, m.rk, m.wkn, m.k_centred)
    if m.k_silu_d is not None:
        gk = gk * m.k_silu_d
    if m.key_shift > 0:
        gk_b = gk.reshape(k_dir, B_doc, N_doc, Hk, hd)
        gk = torch.cat(
            (F.pad(gk_b[:, :, 1:, :, : m.key_shift], (0, 0, 0, 0, 0, 1)), gk_b[:, :, :, :, m.key_shift :]),
            dim=-1,
        ).reshape(k_dir, N_tot, Hk, hd)

    if m.rv is not None and m.v is not None:
        vw: torch.Tensor | float = 1.0 if m.v_norm_w is None else m.v_norm_w
        gv = _qk_vjp(gv, m.v, m.rv, vw, m.v_centred)

    e: torch.Tensor | None = None
    if m.rx is not None:
        e_acc = G.new_zeros((k_dir, N_tot, 1), dtype=work)
        if m.qu is not None:
            e_acc = e_acc - (gq * m.qu).sum(dim=(-2, -1), keepdim=False).unsqueeze(-1)
        if m.ku is not None:
            e_acc = e_acc - (gk * m.ku).sum(dim=(-2, -1), keepdim=False).unsqueeze(-1)
        if m.gu is not None and ggate is not None:
            e_acc = e_acc - (ggate * m.gu).sum(dim=-1, keepdim=True)
        e = e_acc

    if m.wqkv is not None:
        gq_dt = gq if gq.dtype == dt else gq.to(dt)
        gk_dt = gk if gk.dtype == dt else gk.to(dt)
        gv_dt = gv if gv.dtype == dt else gv.to(dt)
        if m.wqkv_layout == "chunked":
            g_qkv = torch.cat((gq_dt.reshape(k_dir, N_tot, -1), gk_dt.reshape(k_dir, N_tot, -1), gv_dt.reshape(k_dir, N_tot, -1)), dim=-1)
        else:
            g_qkv = torch.stack((gq_dt, gk_dt, gv_dt), dim=3).reshape(k_dir, N_tot, -1)
        gx = _lin_t(g_qkv, m.wqkv, w8("wqkv_t"), seed).to(work)
    else:
        assert m.wq is not None and m.wk is not None
        gq_dt = gq if gq.dtype == dt else gq.to(dt)
        if m.gate_in_q and ggate is not None:
            gq_full = torch.cat((gq_dt, ggate.to(dt).view(k_dir, N_tot, Hq, hd)), dim=-1)
            gx = _lin_t(gq_full.reshape(k_dir, N_tot, -1), m.wq, w8("wq_t"), seed).to(work)
        else:
            gx = _lin_t(gq_dt.reshape(k_dir, N_tot, -1), m.wq, w8("wq_t"), seed).to(work)
            if m.w_gate is not None and ggate is not None:
                gx = gx + _lin_t(ggate.to(dt), m.w_gate, w8("w_gate_t"), seed).to(work)
        if m.wv is None:
            gx = gx + _lin_t((gk + gv).to(dt).reshape(k_dir, N_tot, -1), m.wk, w8("wk_t"), seed).to(work)
        else:
            gk_dt = gk if gk.dtype == dt else gk.to(dt)
            gv_dt = gv if gv.dtype == dt else gv.to(dt)
            gx = (
                gx
                + _lin_t(gk_dt.reshape(k_dir, N_tot, -1), m.wk, w8("wk_t"), seed).to(work)
                + _lin_t(gv_dt.reshape(k_dir, N_tot, -1), m.wv, w8("wv_t"), seed).to(work)
            )

    if split_rx:
        return gx, e
    return gx if e is None else torch.cat((gx, e), dim=-1)


__all__ = ["_attention_primal", "_attn_jvp", "_attn_vjp", "_scores_norm"]
