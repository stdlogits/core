"""Softmax attention linear map, primal, JVP, and VJP on :class:`AttentionSpec`."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.layers.norms import (
    Attention,
    _lin,
    _lin8,
    _linear_w,
    _norm_jvp,
    _norm_vjp,
    _normed_spec,
    _qk_jvp,
    _qk_normed_spec,
    _qk_vjp,
    _rope,
    cuda_kernels,
)
from relp.rules import act_derivative
from relp.spec import AttentionSpec, NormSpec


def _attention_primal(
    spec: AttentionSpec,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor,
    S: int,
    exact: bool,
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

    if spec.wqkv is not None:
        qkv = _linear_w(x, spec.wqkv, spec.bqkv, work)
        if spec.wqkv_layout == "chunked":
            q_all, k_all, v_all = qkv.chunk(3, dim=-1)
            q = q_all.view(B, T, Hq, hd)
            k = k_all.view(B, T, Hk, hd)
            v = v_all.view(B, T, Hk, hd)
        else:
            q, k, v = qkv.view(B, T, Hk, 3, hd).unbind(dim=3)
    else:
        assert spec.wq is not None and spec.wk is not None
        qp = _linear_w(x, spec.wq, spec.bq, work)
        if spec.gate_in_q:
            qp = qp.view(B, T, Hq, 2 * hd)
            q = qp[..., :hd]
            gate = qp[..., hd:].reshape(B, T, Hq * hd)
        else:
            q = qp.view(B, T, Hq, hd)
            if spec.w_gate is not None:
                gate = _linear_w(x, spec.w_gate, spec.b_gate, work)
        k = _linear_w(x, spec.wk, spec.bk, work).view(B, T, Hk, hd)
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
    vn, rv = (v, None) if spec.v_norm is None else _normed_spec(spec.v_norm, v, work)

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
        if pb.ndim == 4:
            pb = pb[0]
        pb_pad = F.pad(pb[:, :T, :T].reshape(Hk, g, T, T), (0, pad_t))
        scores = scores + pb_pad.repeat(B, 1, 1, 1)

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
        score_factor = (float(spec.scaling) * (1.0 - (c_rows / cap).square())).contiguous()

    def _norm_w(ns: NormSpec | None) -> torch.Tensor | None:
        if ns is None:
            return None
        return torch.ones(hd, device=x.device, dtype=work) if ns.weight is None else ns.weight.to(work)

    def _flat_valid(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        sl = t[:, S:]
        return sl.reshape(B * N, *sl.shape[2:]).contiguous()

    v_norm_w: torch.Tensor | None = None
    if spec.v_norm is not None and spec.v_norm.weight is not None:
        v_norm_w = spec.v_norm.weight.to(work)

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
        v=None if rv is None else _flat_valid(v),
        rv=_flat_valid(rv),
        cos=cos_w[S:].contiguous(),
        sin=sin_w[S:].contiguous(),
        qr=qr_g[:, :, S:].reshape(BHk, g * N, hd).to(dt).contiguous(),
        kr=kt_pad.to(dt).contiguous(),
        vn=vt_pad.to(dt).contiguous(),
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
        key_shift=ks,
        p_valid=p[:, :, S:, S:T].reshape(BHk, g * N, N).to(dt).contiguous(),
        q_silu_d=q_silu_d,
        k_silu_d=k_silu_d,
        B=B_f,
        v_norm_w=v_norm_w,
        batch_size=B,
    )
    return out, m


def _scores_norm(
    m: Attention,
    norm: NormSpec,
    h: torch.Tensor,
    r: torch.Tensor,
    S: int,
    work: torch.dtype,
) -> Attention:
    """Attach the radial scores-norm correction for un-normed Q/K and/or gated attention's gate."""
    x = h[:, S:].reshape(-1, h.shape[-1]).to(work)
    if norm.centred:
        x = x - x.mean(dim=-1, keepdim=True)
    rr = r[:, S:].reshape(-1, 1).to(work)
    u = x * rr if norm.weight is None else norm.weight.to(work) * x * rr
    rx = x * rr.square()
    N_tot = int(x.shape[0])
    BHk, _, hd = m.qr.shape
    Hk = BHk // m.batch_size
    qu: torch.Tensor | None = None
    ku: torch.Tensor | None = None
    gu: torch.Tensor | None = None

    if m.wqkv is not None:
        qkv_u = F.linear(u, m.wqkv.to(work))
        if m.wqkv_layout == "chunked":
            q_u, k_u, _ = qkv_u.chunk(3, dim=-1)
            q_u, k_u = q_u.view(N_tot, Hk, hd), k_u.view(N_tot, Hk, hd)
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
            else F.linear(xn, m.wqkv)
        ).to(work)
        if m.wqkv_layout == "chunked":
            dq_f, dk_f, dv_f = qkv_p.chunk(3, dim=-1)
            dq, dk, dv = dq_f.view(k_dir, N_tot, Hq, hd), dk_f.view(k_dir, N_tot, Hk, hd), dv_f.view(k_dir, N_tot, Hk, hd)
        else:
            dq, dk, dv = qkv_p.view(k_dir, N_tot, Hk, 3, hd).unbind(dim=3)
    else:
        assert m.wq is not None and m.wk is not None
        qp = (
            _lin8(x8, sx, fp8_w["wq"], dt)
            if (fp8_w is not None and x8 is not None and sx is not None)
            else F.linear(xn, m.wq)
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
                    else F.linear(xn, m.w_gate)
                ).to(work)
        dk = (
            _lin8(x8, sx, fp8_w["wk"], dt)
            if (fp8_w is not None and x8 is not None and sx is not None)
            else F.linear(xn, m.wk)
        ).view(k_dir, N_tot, Hk, hd).to(work)
        if m.wv is None:
            dv = dk
        else:
            dv = (
                _lin8(x8, sx, fp8_w["wv"], dt)
                if (fp8_w is not None and x8 is not None and sx is not None)
                else F.linear(xn, m.wv)
            ).view(k_dir, N_tot, Hk, hd).to(work)

    if c is not None:
        if m.qu is not None:
            dq = dq - c[..., None] * m.qu
        if m.ku is not None:
            dk = dk - c[..., None] * m.ku
        if m.gu is not None and dgate is not None:
            dgate = dgate - c * m.gu

    if m.key_shift > 0:
        dk_b = dk.view(k_dir, B_doc, N_doc, Hk, hd)
        dk = torch.cat(
            (F.pad(dk_b[:, :, :-1, :, : m.key_shift], (0, 0, 0, 0, 1, 0)), dk_b[:, :, :, :, m.key_shift :]),
            dim=-1,
        ).reshape(k_dir, N_tot, Hk, hd)

    if m.q_silu_d is not None:
        dq = dq * m.q_silu_d
    if m.wqn is not None and m.q is not None and m.rq is not None:
        dq = _qk_jvp(dq, m.q, m.rq, m.wqn)
    if m.B is not None:
        dq = torch.einsum("bnhk,hke->bnhe", dq, m.B)

    dq_r = _rope(dq.view(k_dir * B_doc, N_doc, Hq, hd), m.cos, m.sin).to(dt)
    dq_m = dq_r.view(k_dir, B_doc, N_doc, Hk, g, hd).permute(1, 3, 0, 4, 2, 5).reshape(BHk, k_dir * gn, hd)

    if m.k_silu_d is not None:
        dk = dk * m.k_silu_d
    if m.wkn is not None and m.k is not None and m.rk is not None:
        dk = _qk_jvp(dk, m.k, m.rk, m.wkn)
    dk_r = _rope(dk.view(k_dir * B_doc, N_doc, Hk, hd), m.cos, m.sin).to(dt)
    dk_t = dk_r.view(k_dir, B_doc, N_doc, Hk, hd).permute(1, 3, 4, 0, 2).reshape(BHk, hd, k_dir * N_doc)

    if m.rv is not None and m.v is not None:
        vw: torch.Tensor | float = 1.0 if m.v_norm_w is None else m.v_norm_w
        dv = _norm_jvp(dv, m.v, m.rv, vw)
    dv_t = dv.to(dt).view(k_dir, B_doc, N_doc, Hk, hd).permute(1, 3, 2, 0, 4).reshape(BHk, N_doc, k_dir * hd)

    keys = slice(m.s0, m.s0 + N_doc)
    tp = int(m.kr.shape[1])
    pv = m.p[..., keys] if m.p_valid is None else m.p_valid
    ds = torch.bmm(dq_m, m.kc.mT).view(BHk, k_dir, gn, tp).to(work)
    ds[..., keys] += torch.bmm(m.qr, dk_t).view(BHk, gn, k_dir, N_doc).transpose(1, 2).to(work)

    sf = m.score_factor[:, None] if isinstance(m.score_factor, torch.Tensor) else float(m.score_factor)
    ds = ds * sf
    p = m.p[:, None]
    p_ds = p * ds
    dp = (p_ds - p * p_ds.sum(dim=-1, keepdim=True)).to(dt)
    do_h = (
        torch.bmm(dp.reshape(BHk, k_dir * gn, tp), m.vc).view(BHk, k_dir, gn, hd)
        + torch.bmm(pv, dv_t).view(BHk, gn, k_dir, hd).transpose(1, 2)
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

    gy = _lin(G.to(dt), m.wo.T, w8("wo_t"), seed)
    ggate: torch.Tensor | None = None
    if m.sg is not None and m.o is not None and m.dsg is not None:
        gy_w = gy.to(work)
        ggate = gy_w * m.o * m.dsg
        gy = gy_w * m.sg
    go = gy.to(dt).view(k_dir, B_doc, N_doc, Hk, g, hd).permute(1, 3, 0, 4, 2, 5).reshape(BHk, k_dir * gn, hd)

    keys = slice(m.s0, m.s0 + N_doc)
    tp = int(m.kr.shape[1])
    pv = m.p[..., keys] if m.p_valid is None else m.p_valid
    gp = torch.bmm(go, m.vc.mT).view(BHk, k_dir, gn, tp).to(work)
    p = m.p[:, None]
    sf = m.score_factor[:, None] if isinstance(m.score_factor, torch.Tensor) else float(m.score_factor)
    p_gp = p * gp
    gs = ((p_gp - p * p_gp.sum(dim=-1, keepdim=True)) * sf).to(dt)

    gq = (
        torch.bmm(gs.reshape(BHk, k_dir * gn, tp), m.kc)
        .view(B_doc, Hk, k_dir, g, N_doc, hd)
        .permute(2, 0, 4, 1, 3, 5)
        .reshape(k_dir, N_tot, Hq, hd)
    )
    gs_k = gs[..., keys].transpose(2, 3).reshape(BHk, k_dir * N_doc, gn)
    gk = (
        torch.bmm(gs_k, m.qr)
        .view(B_doc, Hk, k_dir, N_doc, hd)
        .permute(2, 0, 3, 1, 4)
        .reshape(k_dir, N_tot, Hk, hd)
    )
    go_t = go.view(BHk, k_dir, gn, hd).transpose(1, 2).reshape(BHk, gn, k_dir * hd)
    gv = (
        torch.bmm(pv.mT, go_t)
        .view(B_doc, Hk, N_doc, k_dir, hd)
        .permute(3, 0, 2, 1, 4)
        .reshape(k_dir, N_tot, Hk, hd)
        .to(work)
    )

    gq = _rope(gq.to(work).view(k_dir * B_doc, N_doc, Hq, hd), m.cos, -m.sin).view(k_dir, N_tot, Hq, hd)
    if m.B is not None:
        gq = torch.einsum("bnhe,hke->bnhk", gq, m.B)
    if m.wqn is not None and m.q is not None and m.rq is not None:
        gq = _qk_vjp(gq, m.q, m.rq, m.wqn)
    if m.q_silu_d is not None:
        gq = gq * m.q_silu_d

    gk = _rope(gk.to(work).view(k_dir * B_doc, N_doc, Hk, hd), m.cos, -m.sin).view(k_dir, N_tot, Hk, hd)
    if m.wkn is not None and m.k is not None and m.rk is not None:
        gk = _qk_vjp(gk, m.k, m.rk, m.wkn)
    if m.k_silu_d is not None:
        gk = gk * m.k_silu_d
    if m.key_shift > 0:
        gk_b = gk.view(k_dir, B_doc, N_doc, Hk, hd)
        gk = torch.cat(
            (F.pad(gk_b[:, :, 1:, :, : m.key_shift], (0, 0, 0, 0, 0, 1)), gk_b[:, :, :, :, m.key_shift :]),
            dim=-1,
        ).reshape(k_dir, N_tot, Hk, hd)

    if m.rv is not None and m.v is not None:
        vw: torch.Tensor | float = 1.0 if m.v_norm_w is None else m.v_norm_w
        gv = _norm_vjp(gv, m.v, m.rv, vw)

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
        if m.wqkv_layout == "chunked":
            g_qkv = torch.cat((gq.reshape(k_dir, N_tot, -1), gk.reshape(k_dir, N_tot, -1), gv.reshape(k_dir, N_tot, -1)), dim=-1)
        else:
            g_qkv = torch.stack((gq, gk, gv), dim=3).reshape(k_dir, N_tot, -1)
        gx = _lin(g_qkv.to(dt), m.wqkv.T, w8("wqkv_t"), seed).to(work)
    else:
        assert m.wq is not None and m.wk is not None
        if m.gate_in_q and ggate is not None:
            gq_full = torch.cat((gq, ggate.view(k_dir, N_tot, Hq, hd)), dim=-1)
            gx = _lin(gq_full.to(dt).reshape(k_dir, N_tot, -1), m.wq.T, w8("wq_t"), seed).to(work)
        else:
            gx = _lin(gq.to(dt).reshape(k_dir, N_tot, -1), m.wq.T, w8("wq_t"), seed).to(work)
            if m.w_gate is not None and ggate is not None:
                gx = gx + _lin(ggate.to(dt), m.w_gate.T, w8("w_gate_t"), seed).to(work)
        if m.wv is None:
            gx = gx + _lin((gk + gv).to(dt).reshape(k_dir, N_tot, -1), m.wk.T, w8("wk_t"), seed).to(work)
        else:
            gx = (
                gx
                + _lin(gk.to(dt).reshape(k_dir, N_tot, -1), m.wk.T, w8("wk_t"), seed).to(work)
                + _lin(gv.to(dt).reshape(k_dir, N_tot, -1), m.wv.T, w8("wv_t"), seed).to(work)
            )

    if split_rx:
        return gx, e
    return gx if e is None else torch.cat((gx, e), dim=-1)


__all__ = ["_attention_primal", "_attn_jvp", "_attn_vjp", "_scores_norm"]
