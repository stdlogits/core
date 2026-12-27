# pyright: reportInvalidTypeForm=false, reportMissingParameterType=false, reportIndexIssue=false, reportPossiblyUnboundVariable=false
"""Optional CUDA Triton kernels for RelP layer maps, DeltaNet, MoE, FP8 contraction, and depthwise conv.

Importing this module on CPU/MPS machines without Triton installed is safe: ``available()`` returns
``False`` and kernel definitions are skipped cleanly.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch

try:
    import triton as _triton  # type: ignore[import-not-found]
    import triton.language as _tl  # type: ignore[import-not-found]

    triton: Any = _triton
    tl: Any = _tl
    HAS_TRITON: bool = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def available() -> bool:
    """Whether Triton is installed and CUDA is available."""
    return bool(HAS_TRITON and torch.cuda.is_available())


def supports(dk: int, dv: int) -> bool:
    """Whether the chunked DeltaNet Triton kernels support head sizes ``(dk, dv)``."""
    bk, bv = dk & -dk, dv & -dv
    return dk > 0 and dv > 0 and bk >= 16 and bv >= 16 and dk // min(32, bk) <= 4


MOE_CFG: dict[str, tuple[int, int, int, int, int]] = {
    "jvp": (64, 256, 64, 8, 3),
    "vjp": (128, 256, 64, 8, 4),
}
DELTA_CFG: dict[str, tuple[int, int, int, int]] = {
    "jvp": (32, 128, 4, 1),
    "vjp_r": (128, 128, 8, 2),
    "vjp_k": (64, 64, 4, 1),
}
VJPK_COPIES: int = 16
CONV_CFG: dict[str, tuple[int, int, int]] = {"in": (16, 4, 8), "out": (16, 4, 16)}
SIDES_CFG: tuple[int, int] = (32, 4)


def _require_triton() -> None:
    if not HAS_TRITON:
        raise RuntimeError("CUDA Triton kernels require `triton` to be installed")


if HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _tril_inv_16(L_ptr, out_ptr, stride_m, stride_r, T, NB, C: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        m = pid // NB
        blk = pid % NB
        oc = tl.arange(0, C)
        r = (blk * C + oc).to(tl.int64)
        in_b = (r[:, None] < T) & (r[None, :] < T)
        base = m * stride_m + r[:, None] * stride_r + r[None, :]
        L = tl.load(L_ptr + base, mask=in_b, other=0.0).to(tl.float32)
        L = tl.where(oc[:, None] > oc[None, :], L, tl.where(oc[:, None] == oc[None, :], 1.0, 0.0))
        inv = tl.where(oc[:, None] == oc[None, :], 1.0, 0.0)
        for i in tl.static_range(1, C):
            l_i = tl.sum(tl.where((oc[:, None] == i) & (oc[None, :] < i), L, 0.0), axis=0)
            row_i = -tl.sum(l_i[:, None] * inv, axis=0)
            row_i = tl.where(oc == i, 1.0, row_i)
            inv = tl.where(oc[:, None] == i, row_i[None, :], inv)
        tl.store(out_ptr + base, inv, mask=in_b)

    @triton.jit
    def _causal_conv1d_ntc(
        x_ptr,
        tail_ptr,
        wc_ptr,
        out_ptr,
        B,
        T,
        C,
        TAIL_REP,
        K: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        i_t, i_c, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
        t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        c = (i_c * BC + tl.arange(0, BC)).to(tl.int64)
        tm, cm = t < T, c < C
        acc = tl.zeros([BT, BC], dtype=tl.float32)
        tb = i_b // TAIL_REP
        for j in tl.static_range(K):
            w = tl.load(wc_ptr + c * K + j, mask=cm, other=0.0).to(tl.float32)
            src = t - (K - 1) + j
            in_x = (src >= 0) & (src < T) & tm
            xv = tl.load(
                x_ptr + (i_b * T + src[:, None]) * C + c[None, :],
                mask=in_x[:, None] & cm[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_TAIL:
                in_tail = (src < 0) & tm
                tsrc = src + (K - 1)
                tv = tl.load(
                    tail_ptr + (tb * (K - 1) + tsrc[:, None]) * C + c[None, :],
                    mask=in_tail[:, None] & cm[None, :],
                    other=0.0,
                ).to(tl.float32)
                xv = tl.where(in_tail[:, None], tv, xv)
            acc += xv * w[None, :]
        tl.store(out_ptr + (i_b * T + t[:, None]) * C + c[None, :], acc, mask=tm[:, None] & cm[None, :])

    @triton.jit
    def _conv1d_dw_causal_kernel(
        X_ptr,
        W_ptr,
        O_ptr,
        T,
        C,
        K_dir,
        stride_xb,
        stride_xt,
        stride_xk,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_ob,
        stride_ot,
        stride_ok,
        stride_oc,
        K_SIZE: tl.constexpr,
        IS_TRANSPOSE: tl.constexpr,
        IS_FP64: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_bk = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int64)

        b = pid_bk // K_dir
        k_idx = pid_bk % K_dir

        t_offs = (pid_t * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        c_offs = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        t_in = t_offs < T
        c_in = c_offs < C

        x_base = X_ptr + b * stride_xb + k_idx * stride_xk
        acc_dt = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=acc_dt)

        for lag in tl.static_range(K_SIZE):
            w_lag = tl.load(
                W_ptr + c_offs * stride_wc + (K_SIZE - 1 - lag) * stride_wk,
                mask=c_in,
                other=0.0,
            ).to(acc_dt)
            if IS_TRANSPOSE:
                t_src = t_offs + lag
                valid = t_in & (t_src < T)
            else:
                t_src = t_offs - lag
                valid = t_in & (t_src >= 0)
            x_val = tl.load(
                x_base + t_src[:, None] * stride_xt + c_offs[None, :] * stride_xc,
                mask=valid[:, None] & c_in[None, :],
                other=0.0,
            ).to(acc_dt)
            acc += x_val * w_lag[None, :]

        o_base = O_ptr + b * stride_ob + k_idx * stride_ok
        tl.store(
            o_base + t_offs[:, None] * stride_ot + c_offs[None, :] * stride_oc,
            acc.to(O_ptr.dtype.element_ty),
            mask=t_in[:, None] & c_in[None, :],
        )

    @triton.jit
    def _delta_lw(
        qk_ptr,
        kk_ptr,
        gc_ptr,
        beta_ptr,
        L_ptr,
        W_ptr,
        T,
        HK: tl.constexpr,
        HV: tl.constexpr,
        REP: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
    ):
        i_s, i_t, bhv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        bhv64 = bhv.to(tl.int64)
        t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        s = (i_s * BS + tl.arange(0, BS)).to(tl.int64)
        tm, sm = t < T, s < T
        in_b = tm[:, None] & sm[None, :]
        out_off = bhv64 * T * T + t[:, None] * T + s[None, :]
        if i_s * BS > (i_t + 1) * BT - 1:
            z = tl.zeros([BT, BS], dtype=tl.float32)
            tl.store(L_ptr + out_off, z, mask=in_b)
            tl.store(W_ptr + out_off, z.to(W_ptr.dtype.element_ty), mask=in_b)
            return
        b = bhv64 // HV
        hv = bhv64 % HV
        bhk = b * HK + (hv // REP)
        gc_t = tl.load(gc_ptr + bhv64 * T + t, mask=tm, other=0.0).to(tl.float32)
        beta_t = tl.load(beta_ptr + bhv64 * T + t, mask=tm, other=0.0).to(tl.float32)
        gc_s = tl.load(gc_ptr + bhv64 * T + s, mask=sm, other=0.0).to(tl.float32)
        causal = (s[None, :] <= t[:, None]) & in_b
        strict = (s[None, :] < t[:, None]) & in_b
        diag = (s[None, :] == t[:, None]) & in_b
        diff = tl.where(causal, gc_t[:, None] - gc_s[None, :], -1e9)
        gam = tl.where(causal, tl.exp(diff), 0.0)
        in_off = bhk * T * T + t[:, None] * T + s[None, :]
        qk = tl.load(qk_ptr + in_off, mask=causal, other=0.0).to(tl.float32)
        kk = tl.load(kk_ptr + in_off, mask=strict, other=0.0).to(tl.float32)
        W_val = qk * gam
        L_val = tl.where(diag, 1.0, tl.where(strict, beta_t[:, None] * kk * gam, 0.0))
        tl.store(L_ptr + out_off, L_val, mask=in_b)
        tl.store(W_ptr + out_off, W_val.to(W_ptr.dtype.element_ty), mask=in_b)

    @triton.jit
    def _jvp(
        q,
        k,
        u,
        vmc,
        beta,
        gc,
        hku,
        tinv,
        qkd,
        kkd,
        qh,
        kh,
        dq,
        dk,
        dv,
        db,
        dg,
        out,
        sqb,
        sqn,
        sqh,
        skb,
        skn,
        skh,
        svb,
        svn,
        svh,
        sbb,
        sbn,
        sgb,
        sgn,
        sob,
        son,
        soh,
        S,
        N,
        HV: tl.constexpr,
        REP: tl.constexpr,
        NT: tl.constexpr,
        C: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b, i_h = i_bh // HV, i_bh % HV
        i_hk = i_h // REP
        NK: tl.constexpr = DK // BK
        TP: tl.constexpr = NT * C
        oc = tl.arange(0, C).to(tl.int64)
        obk = tl.arange(0, BK).to(tl.int64)
        ov = i_v * BV + tl.arange(0, BV).to(tl.int64)
        lower = oc[:, None] >= oc[None, :]
        strict = oc[:, None] > oc[None, :]
        h0 = tl.zeros([BK, BV], dtype=tl.float32)
        if NK > 1:
            h1 = tl.zeros([BK, BV], dtype=tl.float32)
        if NK > 2:
            h2 = tl.zeros([BK, BV], dtype=tl.float32)
        if NK > 3:
            h3 = tl.zeros([BK, BV], dtype=tl.float32)
        for c in range(NT):
            t = c * C + oc
            r = t - S
            ok = (r >= 0) & (r < N)
            g = tl.load(gc + i_h * TP + t)
            g_end = tl.load(gc + i_h * TP + c * C + C - 1)
            g_prev = tl.load(gc + i_h * TP + c * C - 1, mask=c > 0, other=0.0)
            qd = tl.exp(g - g_prev)
            kd = tl.exp(g_end - g)
            cd = tl.exp(g_end - g_prev)
            dec = tl.exp(tl.where(lower, g[:, None] - g[None, :], float("-inf")))
            dgv = tl.load(dg + i_b * sgb + r * sgn + i_h, mask=ok, other=0.0)
            dbv = tl.load(db + i_b * sbb + r * sbn + i_h, mask=ok, other=0.0)
            a0 = tl.zeros([C, C], dtype=tl.float32)
            a1 = tl.zeros([C, C], dtype=tl.float32)
            o = tl.zeros([C, BV], dtype=tl.float32)
            dcu = tl.zeros([C, BV], dtype=tl.float32)
            for kb in tl.static_range(NK):
                ck = kb * BK + obk
                qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :])
                kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])
                dqq = tl.load(dq + i_b * sqb + r[:, None] * sqn + i_hk * sqh + ck[None, :], mask=ok[:, None], other=0.0)
                dkk = tl.load(dk + i_b * skb + r[:, None] * skn + i_hk * skh + ck[None, :], mask=ok[:, None], other=0.0)
                a0 += tl.dot(dqq, tl.trans(kk)) + tl.dot(qq, tl.trans(dkk))
                dk_kt = tl.dot(dkk, tl.trans(kk))
                a1 += dk_kt + tl.trans(dk_kt)
                hs = tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + ov[None, :])
                o += tl.dot(dqq * qd[:, None], hs)
                dcu += tl.dot(dkk * qd[:, None], hs)
                if kb == 0:
                    hb = h0
                elif kb == 1:
                    hb = h1
                elif kb == 2:
                    hb = h2
                else:
                    hb = h3
                o += tl.dot(qq * qd[:, None], hb)
                dcu += tl.dot(kk * qd[:, None], hb)
            sq = (i_h * NT + c) * C * C + oc[:, None] * C + oc[None, :]
            e = dgv[:, None] - dgv[None, :]
            qk = tl.load(qkd + sq)
            a0 = a0 * dec + e * qk
            a1 = tl.where(strict, a1 * dec, 0.0) + e * tl.load(kkd + sq)
            fv = (i_h * TP + t[:, None]) * DV + ov[None, :]
            uu = tl.load(u + fv)
            o += dgv[:, None] * tl.load(qh + fv) + tl.dot(a0, uu)
            dcu += dgv[:, None] * tl.load(kh + fv) + tl.dot(a1, uu)
            dvv = tl.load(dv + i_b * svb + r[:, None] * svn + i_h * svh + ov[None, :], mask=ok[:, None], other=0.0)
            bt = tl.load(beta + i_h * TP + t)
            x = tl.dot(tl.load(tinv + sq), dbv[:, None] * tl.load(vmc + fv) + bt[:, None] * (dvv - dcu))
            o += tl.dot(qk, x)
            tl.store(out + i_b * sob + r[:, None] * son + i_h * soh + ov[None, :], o, mask=ok[:, None])
            for kb in tl.static_range(NK):
                ck = kb * BK + obk
                kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :]) * kd[:, None]
                dkk = tl.load(dk + i_b * skb + r[:, None] * skn + i_hk * skh + ck[None, :], mask=ok[:, None], other=0.0)
                upd = tl.dot(tl.trans(dkk * kd[:, None] - dgv[:, None] * kk), uu) + tl.dot(tl.trans(kk), x)
                if kb == 0:
                    h0 = h0 * cd + upd
                elif kb == 1:
                    h1 = h1 * cd + upd
                elif kb == 2:
                    h2 = h2 * cd + upd
                else:
                    h3 = h3 * cd + upd

    @triton.jit
    def _vjp_r(
        q,
        k,
        u,
        vmc,
        beta,
        gc,
        tinv,
        qkd,
        go,
        gdv,
        gbp,
        gks,
        sgb,
        sgn,
        sgh,
        sdb,
        sdn,
        sdh,
        spv,
        spb,
        spn,
        ssv,
        ssb,
        ssn,
        ssh,
        S,
        N,
        HV: tl.constexpr,
        NT: tl.constexpr,
        C: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b, i_h = i_bh // HV, i_bh % HV
        NK: tl.constexpr = DK // BK
        TP: tl.constexpr = NT * C
        oc = tl.arange(0, C).to(tl.int64)
        obk = tl.arange(0, BK).to(tl.int64)
        ov = i_v * BV + tl.arange(0, BV).to(tl.int64)
        a0 = tl.zeros([BK, BV], dtype=tl.float32)
        if NK > 1:
            a1 = tl.zeros([BK, BV], dtype=tl.float32)
        if NK > 2:
            a2 = tl.zeros([BK, BV], dtype=tl.float32)
        if NK > 3:
            a3 = tl.zeros([BK, BV], dtype=tl.float32)
        for i in range(NT):
            c = NT - 1 - i
            t = c * C + oc
            r = t - S
            ok = (r >= 0) & (r < N)
            g = tl.load(gc + i_h * TP + t)
            g_end = tl.load(gc + i_h * TP + c * C + C - 1)
            g_prev = tl.load(gc + i_h * TP + c * C - 1, mask=c > 0, other=0.0)
            qd = tl.exp(g - g_prev)
            kd = tl.exp(g_end - g)
            cd = tl.exp(g_end - g_prev)
            goc = tl.load(go + i_b * sgb + r[:, None] * sgn + i_h * sgh + ov[None, :], mask=ok[:, None], other=0.0)
            sq = (i_h * NT + c) * C * C + oc[:, None] * C + oc[None, :]
            rhs = tl.dot(tl.trans(tl.load(qkd + sq)), goc)
            fv = (i_h * TP + t[:, None]) * DV + ov[None, :]
            uu = tl.load(u + fv) * kd[:, None]
            for kb in tl.static_range(NK):
                ck = kb * BK + obk
                kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :]) * kd[:, None]
                if kb == 0:
                    ab = a0
                elif kb == 1:
                    ab = a1
                elif kb == 2:
                    ab = a2
                else:
                    ab = a3
                rhs = tl.dot(kk, ab, rhs)
                gs = gks + i_v * ssv + i_b * ssb + r[:, None] * ssn + i_h * ssh + ck[None, :]
                tl.store(gs, tl.dot(uu, tl.trans(ab)), mask=ok[:, None])
            x = tl.where(ok[:, None], tl.dot(tl.trans(tl.load(tinv + sq)), rhs), 0.0)
            bt = tl.load(beta + i_h * TP + t)
            tl.store(gdv + i_b * sdb + r[:, None] * sdn + i_h * sdh + ov[None, :], bt[:, None] * x, mask=ok[:, None])
            tl.store(gbp + i_v * spv + i_b * spb + r * spn + i_h, tl.sum(x * tl.load(vmc + fv), 1), mask=ok)
            xb = bt[:, None] * x
            for kb in tl.static_range(NK):
                ck = kb * BK + obk
                qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :]) * qd[:, None]
                kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :]) * qd[:, None]
                upd = tl.dot(tl.trans(kk), -xb, tl.dot(tl.trans(qq), goc))
                if kb == 0:
                    a0 = a0 * cd + upd
                elif kb == 1:
                    a1 = a1 * cd + upd
                elif kb == 2:
                    a2 = a2 * cd + upd
                else:
                    a3 = a3 * cd + upd

    @triton.jit
    def _vjp_k(
        q,
        k,
        u,
        gc,
        hku,
        go,
        gdv,
        gks,
        gq,
        gk,
        gcp,
        sgb,
        sgn,
        sgh,
        sdb,
        sdn,
        sdh,
        ssb,
        ssn,
        ssh,
        sqb,
        sqn,
        sqh,
        spk,
        spb,
        spn,
        S,
        N,
        HV: tl.constexpr,
        NT: tl.constexpr,
        C: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        B,
        CB: tl.constexpr,
    ):
        i_k = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        i_bh_32 = tl.program_id(2)
        i_bb = i_bh_32 // HV
        i_h = (i_bh_32 % HV).to(tl.int64)
        TP: tl.constexpr = NT * C
        oc = tl.arange(0, C).to(tl.int64)
        obv = tl.arange(0, BV).to(tl.int64)
        ck = i_k * BK + tl.arange(0, BK).to(tl.int64)
        t = c * C + oc
        r = t - S
        ok = (r >= 0) & (r < N)
        g = tl.load(gc + i_h * TP + t)
        g_prev = tl.load(gc + i_h * TP + c * C - 1, mask=c > 0, other=0.0)
        qd = tl.exp(g - g_prev)
        dec = tl.exp(tl.where(oc[:, None] >= oc[None, :], g[:, None] - g[None, :], float("-inf")))
        qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :])
        kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])
        for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):
            i_b64 = tl.full((), 0, tl.int64) + i_b
            p = tl.zeros([C, C], dtype=tl.float32)
            pb = tl.zeros([C, C], dtype=tl.float32)
            gqc = tl.zeros([C, BK], dtype=tl.float32)
            gkh = tl.zeros([C, BK], dtype=tl.float32)
            for vb in tl.static_range(DV // BV):
                cv = vb * BV + obv
                goc = tl.load(go + i_b64 * sgb + r[:, None] * sgn + i_h * sgh + cv[None, :], mask=ok[:, None], other=0.0)
                gbl = -tl.load(gdv + i_b64 * sdb + r[:, None] * sdn + i_h * sdh + cv[None, :], mask=ok[:, None], other=0.0)
                uu = tl.load(u + (i_h * TP + t[:, None]) * DV + cv[None, :])
                hs = tl.load(hku + ((i_h * NT + c) * DK + ck[None, :]) * DV + cv[:, None])
                p = tl.dot(goc, tl.trans(uu), p)
                pb = tl.dot(gbl, tl.trans(uu), pb)
                gqc = tl.dot(goc * qd[:, None], hs, gqc)
                gkh = tl.dot(gbl * qd[:, None], hs, gkh)
            p = p * dec
            pb = tl.where(oc[:, None] > oc[None, :], pb * dec, 0.0)
            gqc = tl.dot(p, kk, gqc)
            gkh = tl.dot(pb, kk, gkh)
            gkt = tl.load(gks + i_b64 * ssb + r[:, None] * ssn + i_h * ssh + ck[None, :], mask=ok[:, None], other=0.0)
            gkt = tl.dot(tl.trans(pb), kk, tl.dot(tl.trans(p), qq, gkt))
            rows = i_b64 * sqb + r[:, None] * sqn + i_h * sqh + ck[None, :]
            tl.store(gq + rows, gqc, mask=ok[:, None])
            tl.store(gk + rows, gkh + gkt, mask=ok[:, None])
            tl.store(gcp + i_k * spk + i_b64 * spb + r * spn + i_h, tl.sum(gqc * qq + (gkh - gkt) * kk, 1), mask=ok)

    @triton.jit
    def _conv_rows(x, wc, sc, i_b, t, ch, okc, N, CH: tl.constexpr, K: tl.constexpr):
        acc = tl.zeros([t.shape[0], ch.shape[0]], dtype=tl.float32)
        for j in tl.static_range(K):
            src = t - (K - 1) + j
            xs = tl.load(
                x + (i_b * N + src[:, None]) * CH + ch[None, :],
                mask=((src >= 0) & (src < N))[:, None] & okc[None, :],
                other=0.0,
            )
            acc += xs.to(tl.float32) * tl.load(wc + ch * K + j, mask=okc, other=0.0)[None, :]
        return acc * tl.load(sc + t[:, None] * CH + ch[None, :], mask=(t < N)[:, None] & okc[None, :], other=0.0)

    @triton.jit
    def _l2_tl(g, x0, r):
        return r * (g - x0 * r * r * tl.sum(x0 * g, 1)[:, None])

    @triton.jit
    def _conv_in(
        x,
        wc,
        sc,
        q0,
        rq0,
        k0,
        rk0,
        oq,
        okk,
        ov,
        N,
        SCALE: tl.constexpr,
        CH: tl.constexpr,
        HK: tl.constexpr,
        HV: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        PK: tl.constexpr,
        PV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        B,
        CB: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_c = tl.program_id(1).to(tl.int64)
        i_bb = tl.program_id(2)
        t = i_t * BT + tl.arange(0, BT).to(tl.int64)
        okr = (t < N)[:, None]
        for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):
            i_b64 = tl.full((), 0, tl.int64) + i_b
            if i_c < 2 * HK:
                h = i_c % HK
                od = tl.arange(0, PK).to(tl.int64)
                okd = od < DK
                m = okr & okd[None, :]
                g = _conv_rows(x, wc, sc, i_b64, t, i_c * DK + od, okd, N, CH, K)
                rows = (t[:, None] * HK + h) * DK + od[None, :]
                out = ((i_b64 * N + t[:, None]) * HK + h) * DK + od[None, :]
                if i_c < HK:
                    y = _l2_tl(
                        g,
                        tl.load(q0 + rows, mask=m, other=0.0),
                        tl.load(rq0 + t * HK + h, mask=t < N, other=0.0)[:, None],
                    )
                    tl.store(oq + out, y * SCALE, mask=m)
                else:
                    y = _l2_tl(
                        g,
                        tl.load(k0 + rows, mask=m, other=0.0),
                        tl.load(rk0 + t * HK + h, mask=t < N, other=0.0)[:, None],
                    )
                    tl.store(okk + out, y, mask=m)
            else:
                hv_ = i_c - 2 * HK
                odv = tl.arange(0, PV).to(tl.int64)
                okdv = odv < DV
                mv = okr & okdv[None, :]
                gv_ = _conv_rows(x, wc, sc, i_b64, t, 2 * HK * DK + hv_ * DV + odv, okdv, N, CH, K)
                tl.store(ov + ((i_b64 * N + t[:, None]) * HV + hv_) * DV + odv[None, :], gv_, mask=mv)

    @triton.jit
    def _conv_out(
        gq,
        gk,
        gv,
        wc,
        sc,
        q0,
        rq0,
        k0,
        rk0,
        out,
        N,
        SCALE: tl.constexpr,
        CH: tl.constexpr,
        HK: tl.constexpr,
        HV: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        PK: tl.constexpr,
        PV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        B,
        CB: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_c = tl.program_id(1).to(tl.int64)
        i_bb = tl.program_id(2)
        REP: tl.constexpr = HV // HK
        t = i_t * BT + tl.arange(0, BT).to(tl.int64)
        for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):
            i_b64 = tl.full((), 0, tl.int64) + i_b
            if i_c < 2 * HK:
                h = i_c % HK
                od = tl.arange(0, PK).to(tl.int64)
                okd = od < DK
                ch = i_c * DK + od
                acc = tl.zeros([BT, PK], dtype=tl.float32)
                for j in tl.static_range(K):
                    src = t + (K - 1) - j
                    oks = (src < N)[:, None] & okd[None, :]
                    g = tl.zeros([BT, PK], dtype=tl.float32)
                    for rr in tl.static_range(REP):
                        vrows = ((i_b64 * N + src[:, None]) * HV + h * REP + rr) * DK + od[None, :]
                        if i_c < HK:
                            g += tl.load(gq + vrows, mask=oks, other=0.0)
                        else:
                            g += tl.load(gk + vrows, mask=oks, other=0.0)
                    rows = (src[:, None] * HK + h) * DK + od[None, :]
                    if i_c < HK:
                        g = (
                            _l2_tl(
                                g,
                                tl.load(q0 + rows, mask=oks, other=0.0),
                                tl.load(rq0 + src * HK + h, mask=src < N, other=0.0)[:, None],
                            )
                            * SCALE
                        )
                    else:
                        g = _l2_tl(
                            g,
                            tl.load(k0 + rows, mask=oks, other=0.0),
                            tl.load(rk0 + src * HK + h, mask=src < N, other=0.0)[:, None],
                        )
                    g *= tl.load(sc + src[:, None] * CH + ch[None, :], mask=oks, other=0.0)
                    acc += g * tl.load(wc + ch * K + j, mask=okd, other=0.0)[None, :]
                tl.store(
                    out + (i_b64 * N + t[:, None]) * CH + ch[None, :],
                    acc.to(out.dtype.element_ty),
                    mask=(t < N)[:, None] & okd[None, :],
                )
            else:
                hv_ = i_c - 2 * HK
                odv = tl.arange(0, PV).to(tl.int64)
                okdv = odv < DV
                chv = 2 * HK * DK + hv_ * DV + odv
                accv = tl.zeros([BT, PV], dtype=tl.float32)
                for j in tl.static_range(K):
                    src = t + (K - 1) - j
                    oksv = (src < N)[:, None] & okdv[None, :]
                    gv_ = tl.load(gv + ((i_b64 * N + src[:, None]) * HV + hv_) * DV + odv[None, :], mask=oksv, other=0.0)
                    gv_ *= tl.load(sc + src[:, None] * CH + chv[None, :], mask=oksv, other=0.0)
                    accv += gv_ * tl.load(wc + chv * K + j, mask=okdv, other=0.0)[None, :]
                tl.store(
                    out + (i_b64 * N + t[:, None]) * CH + chv[None, :],
                    accv.to(out.dtype.element_ty),
                    mask=(t < N)[:, None] & okdv[None, :],
                )

    @triton.jit
    def _sides(
        k,
        q,
        v,
        beta,
        decay,
        s0,
        gr,
        o,
        u,
        sT,
        rsq,
        T,
        S0_REP,
        HV: tl.constexpr,
        REP: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        INIT: tl.constexpr,
        READ: tl.constexpr,
        KEEP: tl.constexpr,
        FINAL: tl.constexpr,
    ):
        i_bh, i_v = tl.program_id(0), tl.program_id(1)
        b, h = (i_bh // HV).to(tl.int64), i_bh % HV
        HK: tl.constexpr = HV // REP
        hk = h // REP
        c, j = tl.arange(0, BK), i_v * BV + tl.arange(0, BV)
        mc, mj = c < DK, j < DV
        at = ((b * HV + h) * DK + c[:, None]) * DV + j[None, :]
        if INIT:
            b0 = b // S0_REP
            at0 = ((b0 * HV + h) * DK + c[:, None]) * DV + j[None, :]
            S = tl.load(s0 + at0, mask=mc[:, None] & mj[None, :], other=0.0)
        else:
            S = tl.zeros([BK, BV], dtype=tl.float32)
        for t in range(T):
            kq, hv = (b * T + t) * HK + hk, (b * T + t) * HV + h
            kk = tl.load(k + kq * DK + c, mask=mc, other=0.0)
            S = S * tl.load(decay + hv)
            uu = (tl.load(v + hv * DV + j, mask=mj, other=0.0) - tl.sum(kk[:, None] * S, 0)) * tl.load(beta + hv)
            S += kk[:, None] * uu[None, :]
            qq = tl.load(q + kq * DK + c, mask=mc, other=0.0)
            if READ:
                x = S * tl.load(gr + hv * DV + j, mask=mj, other=0.0)[None, :]
                tl.atomic_add(rsq + kq * DK + c, qq * qq * tl.sum(x * x, 1), mask=mc)
            else:
                tl.store(o + hv * DV + j, tl.sum(qq[:, None] * S, 0), mask=mj)
                if KEEP:
                    tl.store(u + hv * DV + j, uu, mask=mj)
        if FINAL:
            tl.store(sT + at, S, mask=mc[:, None] & mj[None, :])

    @triton.jit
    def _combine(y, inv, w, out, N, B: tl.constexpr, D: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, BD: tl.constexpr):
        n = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1).to(tl.int64)
        os_ = tl.arange(0, KP).to(tl.int64)
        on = os_ < K
        pairs = tl.load(inv + n * K + os_, mask=on, other=0).to(tl.int64)
        ws = tl.load(w + n * K + os_, mask=on, other=0.0)
        for d0 in tl.static_range(0, D, BD):
            od = (d0 + tl.arange(0, BD)).to(tl.int64)
            ys = tl.load(y + (pairs[:, None] * B + j) * D + od[None, :], mask=on[:, None], other=0.0)
            tl.store(out + (j * N + n) * D + od, tl.sum(ys.to(tl.float32) * ws[:, None], 0))

    @triton.jit
    def _moe_up(
        x,
        w,
        tile_e,
        tile_r0,
        rend,
        pos,
        cg,
        cu,
        h,
        sxb,
        sxn,
        swe,
        swr,
        swc,
        B,
        D: tl.constexpr,
        I: tl.constexpr,
        JVP: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        i_n = tl.program_id(1).to(tl.int64)
        e = tl.load(tile_e + t).to(tl.int64)
        live = e >= 0
        e = tl.maximum(e, 0)
        r = tl.load(tile_r0 + t).to(tl.int64) + tl.arange(0, BM).to(tl.int64)
        okm = live & (r < tl.load(rend + e).to(tl.int64))
        p, j = r // B, r % B
        pos_p = tl.load(pos + p, mask=okm, other=0).to(tl.int64)
        a_row = x + j * sxb + pos_p * sxn
        on = i_n * BN + tl.arange(0, BN).to(tl.int64)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        if JVP:
            acc_u = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, D, BK):
            ok_ = (k0 + tl.arange(0, BK)).to(tl.int64)
            a = tl.load(a_row[:, None] + ok_[None, :], mask=okm[:, None], other=0.0)
            if JVP:
                acc = tl.dot(a, tl.load(w + e * swe + on[None, :] * swr + ok_[:, None] * swc), acc)
                acc_u = tl.dot(a, tl.load(w + e * swe + (I + on)[None, :] * swr + ok_[:, None] * swc), acc_u)
            else:
                acc = tl.dot(a, tl.load(w + e * swe + ok_[:, None] * swr + on[None, :] * swc), acc)
        f = p[:, None] * I + on[None, :]
        g_ = tl.load(cg + f, mask=okm[:, None], other=0.0).to(tl.float32)
        u_ = tl.load(cu + f, mask=okm[:, None], other=0.0).to(tl.float32)
        if JVP:
            tl.store(h + r[:, None] * I + on[None, :], (g_ * acc + u_ * acc_u).to(h.dtype.element_ty), mask=okm[:, None])
        else:
            tl.store(h + r[:, None] * (2 * I) + on[None, :], (g_ * acc).to(h.dtype.element_ty), mask=okm[:, None])
            tl.store(h + r[:, None] * (2 * I) + I + on[None, :], (u_ * acc).to(h.dtype.element_ty), mask=okm[:, None])

    @triton.jit
    def _build_rows_bf16(
        wg_ptr,
        wu_ptr,
        cg_ptr,
        cu_ptr,
        n2_ptr,
        out_ptr,
        F,
        N,
        D,
        HAS_U: tl.constexpr,
        HAS_N2: tl.constexpr,
        BF: tl.constexpr,
        BD: tl.constexpr,
    ):
        od = (tl.program_id(0) * BD + tl.arange(0, BD)).to(tl.int64)
        of = (tl.program_id(1) * BF + tl.arange(0, BF)).to(tl.int64)
        dm, fm = od < D, of < F
        mask = fm[:, None] & dm[None, :]
        wg = tl.load(wg_ptr + of[:, None] * D + od[None, :], mask=mask, other=0.0).to(tl.float32)
        if HAS_U:
            wu = tl.load(wu_ptr + of[:, None] * D + od[None, :], mask=mask, other=0.0).to(tl.float32)
        for r in range(N):
            r64 = tl.full((), 0, tl.int64) + r
            cg = tl.load(cg_ptr + r64 * F + of, mask=fm, other=0.0).to(tl.float32)
            val = wg * cg[:, None]
            if HAS_U:
                cu = tl.load(cu_ptr + r64 * F + of, mask=fm, other=0.0).to(tl.float32)
                val = val + wu * cu[:, None]
            if HAS_N2:
                n2 = tl.load(n2_ptr + r64 * D + od, mask=dm, other=0.0).to(tl.float32)
                val = val * n2[None, :]
            tl.store(out_ptr + (of[:, None] * N + r64) * D + od[None, :], val.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _sr_fp8_1d(x_ptr, y_ptr, inv_s_ptr, n_elements, seed_ptr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        inv_s = tl.load(inv_s_ptr)
        seed = tl.load(seed_ptr).to(tl.uint32)
        x = tl.clamp(tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_s, -448.0, 448.0)
        sign = tl.where(x < 0.0, -1.0, 1.0)
        ax = tl.abs(x)
        h = ((offs.to(tl.uint32) * 2654435761) ^ seed) * 2246822519
        h = (h ^ (h >> 16)) * 3266489917
        rv = h & 0xFFFFF
        bits = ax.to(tl.uint32, bitcast=True)
        rn = ((bits + rv) & 0xFFF00000).to(tl.float32, bitcast=True)
        u = rv.to(tl.float32) * (1.0 / 1048576.0)
        rs = tl.floor(ax * 512.0 + u) * (1.0 / 512.0)
        q = tl.minimum(tl.where(ax >= 0.015625, rn, rs), 448.0) * sign
        tl.store(y_ptr + offs, q.to(tl.float8e4nv), mask=mask)

    @triton.jit
    def _build_rows_fp8_sr(
        wg_ptr,
        wu_ptr,
        cg_ptr,
        cu_ptr,
        n2_ptr,
        out_ptr,
        inv_s_ptr,
        F,
        N,
        D,
        HAS_U: tl.constexpr,
        HAS_N2: tl.constexpr,
        seed_ptr,
        BF: tl.constexpr,
        BD: tl.constexpr,
    ):
        od = (tl.program_id(0) * BD + tl.arange(0, BD)).to(tl.int64)
        of = (tl.program_id(1) * BF + tl.arange(0, BF)).to(tl.int64)
        dm, fm = od < D, of < F
        m_fd = fm[:, None] & dm[None, :]
        m_df = dm[:, None] & fm[None, :]
        inv_s = tl.load(inv_s_ptr)
        seed = tl.load(seed_ptr).to(tl.uint32)
        wg = tl.load(wg_ptr + of[:, None] * D + od[None, :], mask=m_fd, other=0.0).to(tl.float32)
        if HAS_U:
            wu = tl.load(wu_ptr + of[:, None] * D + od[None, :], mask=m_fd, other=0.0).to(tl.float32)
        base_h = (of[:, None].to(tl.uint32) * 2654435761) ^ (od[None, :].to(tl.uint32) * 2246822519) ^ seed
        for r in range(N):
            r64 = tl.full((), 0, tl.int64) + r
            cg = tl.load(cg_ptr + r64 * F + of, mask=fm, other=0.0).to(tl.float32)
            val = wg * cg[:, None]
            if HAS_U:
                cu = tl.load(cu_ptr + r64 * F + of, mask=fm, other=0.0).to(tl.float32)
                val = val + wu * cu[:, None]
            if HAS_N2:
                n2 = tl.load(n2_ptr + r64 * D + od, mask=dm, other=0.0).to(tl.float32)
                val = val * n2[None, :]
            x = tl.clamp(val * inv_s, -448.0, 448.0)
            sign = tl.where(x < 0.0, -1.0, 1.0)
            ax = tl.abs(x)
            h = (base_h ^ (r64.to(tl.uint32) * 3266489917)) * 2246822519
            h = (h ^ (h >> 16)) * 3266489917
            rv = h & 0xFFFFF
            bits = ax.to(tl.uint32, bitcast=True)
            rn = ((bits + rv) & 0xFFF00000).to(tl.float32, bitcast=True)
            u = rv.to(tl.float32) * (1.0 / 1048576.0)
            rs = tl.floor(ax * 512.0 + u) * (1.0 / 512.0)
            q = tl.minimum(tl.where(ax >= 0.015625, rn, rs), 448.0) * sign
            qt = tl.trans(q.to(tl.float8e4nv))
            tl.store(out_ptr + (r64 * D + od[:, None]) * F + of[None, :], qt, mask=m_df)

    @triton.jit
    def _bf16_stats_hist(
        x_ptr,
        bins_ptr,
        sum_ptr,
        sumsq_ptr,
        cnt_ptr,
        P,
        N,
        P_PER_CTA,
        BP: tl.constexpr,
        BN: tl.constexpr,
        SPLIT: tl.constexpr,
    ):
        c0 = tl.program_id(0) * BN
        p_start = tl.program_id(1) * P_PER_CTA
        p_end = tl.minimum(p_start + P_PER_CTA, P)
        col = c0 + tl.arange(0, BN)
        cm = col < N
        s = tl.zeros([BN], dtype=tl.float32)
        sq = tl.zeros([BN], dtype=tl.float32)
        po = tl.arange(0, BP)
        for p0 in range(p_start, p_end, BP):
            p = (p0 + po).to(tl.int64)
            mask = (p[:, None] < p_end) & cm[None, :]
            xv = tl.load(x_ptr + p[:, None] * N + col[None, :], mask=mask, other=0.0)
            xf = xv.to(tl.float32)
            s += tl.sum(xf, 0)
            sq += tl.sum(xf * xf, 0)
            bits = xv.to(tl.uint16, bitcast=True).to(tl.int32)
            b = tl.load(bins_ptr + bits, mask=mask, other=0).to(tl.int64)
            tl.atomic_add(cnt_ptr + b * N + col[None, :], 1, mask=mask)
        if SPLIT:
            tl.atomic_add(sum_ptr + col, s, mask=cm)
            tl.atomic_add(sumsq_ptr + col, sq, mask=cm)
        else:
            tl.store(sum_ptr + col, tl.load(sum_ptr + col, mask=cm) + s, mask=cm)
            tl.store(sumsq_ptr + col, tl.load(sumsq_ptr + col, mask=cm) + sq, mask=cm)

    @triton.jit
    def _float_stats_hist(
        x_ptr,
        edges_ptr,
        sum_ptr,
        sumsq_ptr,
        cnt_ptr,
        P,
        N,
        P_PER_CTA,
        NB: tl.constexpr,
        OFFSET: tl.constexpr,
        SIGNED: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        SPLIT: tl.constexpr,
    ):
        c0 = tl.program_id(0) * BN
        p_start = tl.program_id(1) * P_PER_CTA
        p_end = tl.minimum(p_start + P_PER_CTA, P)
        col = c0 + tl.arange(0, BN)
        cm = col < N
        s = tl.zeros([BN], dtype=tl.float32)
        sq = tl.zeros([BN], dtype=tl.float32)
        po = tl.arange(0, BP)
        n_edges: tl.constexpr = NB - 1
        for p0 in range(p_start, p_end, BP):
            p = (p0 + po).to(tl.int64)
            mask = (p[:, None] < p_end) & cm[None, :]
            xf = tl.load(x_ptr + p[:, None] * N + col[None, :], mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(xf, 0)
            sq += tl.sum(xf * xf, 0)
            ax = tl.abs(xf)
            est = tl.ceil(tl.log2(tl.maximum(ax, 1e-30)) * 4.0 + OFFSET)
            b = tl.minimum(tl.maximum(est, 1.0), float(n_edges)).to(tl.int32)
            e_hi = tl.load(edges_ptr + b, mask=mask & (b < n_edges), other=float("inf"))
            b = tl.where((b < n_edges) & (ax > e_hi), b + 1, b)
            e_lo = tl.load(edges_ptr + b - 1, mask=mask & (b > 1), other=0.0)
            b = tl.where((b > 1) & (ax <= e_lo), b - 1, b)
            b = tl.where(ax == 0.0, 0, b)
            if SIGNED:
                b = tl.where(xf < 0.0, b + NB, b)
            tl.atomic_add(cnt_ptr + b.to(tl.int64) * N + col[None, :], 1, mask=mask)
        if SPLIT:
            tl.atomic_add(sum_ptr + col, s, mask=cm)
            tl.atomic_add(sumsq_ptr + col, sq, mask=cm)
        else:
            tl.store(sum_ptr + col, tl.load(sum_ptr + col, mask=cm) + s, mask=cm)
            tl.store(sumsq_ptr + col, tl.load(sumsq_ptr + col, mask=cm) + sq, mask=cm)


# ------------------------------------------------------------------ Python launch wrappers

def unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Invert batched unit lower-triangular matrices ``L`` ``[..., T, T]`` on CUDA."""
    _require_triton()
    shape = L.shape
    T = shape[-1]
    if T <= 1:
        return torch.ones_like(L) if T == 1 else L.clone()
    Lc = L.contiguous().view(-1, T, T)
    M = Lc.shape[0]
    if M == 0:
        return L.clone()
    C = 16
    nb = (T + C - 1) // C
    out = torch.zeros_like(Lc)
    with torch.cuda.device(Lc.device) if Lc.is_cuda else contextlib.nullcontext():
        _tril_inv_16[(M * nb,)](Lc, out, T * T, T, T, nb, C=C, num_warps=2)
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        s = C
        while s < T:
            n_pairs = T // (2 * s)
            if n_pairs > 0:
                st = (T * T, 2 * s * (T + 1), T, 1)
                A11 = out.as_strided((M, n_pairs, s, s), st, 0)
                A22 = out.as_strided((M, n_pairs, s, s), st, s * (T + 1))
                L21 = Lc.as_strided((M, n_pairs, s, s), st, s * T)
                out21 = out.as_strided((M, n_pairs, s, s), st, s * T)
                out21.copy_(-(A22 @ (L21 @ A11)))
            rem0 = n_pairs * 2 * s
            rem1 = rem0 + s
            if rem1 < T:
                A11 = out[:, rem0:rem1, rem0:rem1]
                A22 = out[:, rem1:T, rem1:T]
                L21 = Lc[:, rem1:T, rem0:rem1]
                out[:, rem1:T, rem0:rem1] = -(A22 @ (L21 @ A11))
            s *= 2
    finally:
        torch.set_float32_matmul_precision(was)
    return out.view(shape)


def causal_conv1d_ntc(
    x: torch.Tensor,
    wc: torch.Tensor,
    tail: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast CUDA causal depthwise conv on ``x`` ``[B, T, C]`` with weights ``wc`` ``[C, K]``."""
    _require_triton()
    xc = x.contiguous()
    B, T, C = xc.shape
    K = wc.shape[-1]
    out = torch.empty(B, T, C, device=xc.device, dtype=torch.float32)
    tc = xc if tail is None else tail.contiguous()
    tail_rep = 1 if tail is None else B // tc.shape[0]
    BT, BC = 32, 64
    with torch.cuda.device(xc.device) if xc.is_cuda else contextlib.nullcontext():
        _causal_conv1d_ntc[(triton.cdiv(T, BT), triton.cdiv(C, BC), B)](
            xc,
            tc,
            wc.contiguous(),
            out,
            B,
            T,
            C,
            tail_rep,
            K=K,
            HAS_TAIL=(tail is not None),
            BT=BT,
            BC=BC,
            num_warps=4,
        )
    return out


@torch.library.custom_op("relp::apply_conv_triton", mutates_args=())
def apply_conv_triton(
    x: torch.Tensor,
    conv_w: torch.Tensor,
    is_transpose: bool = False,
) -> torch.Tensor:
    """Fused CUDA Triton depthwise causal or transpose 1D conv on ``[B, T, C]`` or ``[B, T, K_dir, C]``."""
    _require_triton()
    x = x.contiguous()
    conv_w = conv_w.contiguous()
    K = int(conv_w.shape[-1])
    if x.ndim == 4:
        B_x, T_x, K_d, C_x = x.shape
        out = torch.empty((B_x, T_x, K_d, C_x), dtype=x.dtype, device=x.device)
        sxb, sxt, sxk, sxc = x.stride(0), x.stride(1), x.stride(2), x.stride(3)
        sob, sot, sok, soc = out.stride(0), out.stride(1), out.stride(2), out.stride(3)
    else:
        B_x, T_x, C_x = x.shape
        K_d = 1
        out = torch.empty((B_x, T_x, C_x), dtype=x.dtype, device=x.device)
        sxb, sxt, sxk, sxc = x.stride(0), x.stride(1), 0, x.stride(2)
        sob, sot, sok, soc = out.stride(0), out.stride(1), 0, out.stride(2)
    if x.numel() == 0:
        return out
    BLOCK_T = 32 if T_x >= 32 else max(8, int(triton.next_power_of_2(max(1, T_x))))
    BLOCK_C = 64 if C_x >= 64 else max(16, int(triton.next_power_of_2(max(1, C_x))))
    grid = (B_x * K_d, triton.cdiv(T_x, BLOCK_T), triton.cdiv(C_x, BLOCK_C))
    with torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext():
        _conv1d_dw_causal_kernel[grid](
            x,
            conv_w,
            out,
            T_x,
            C_x,
            K_d,
            sxb,
            sxt,
            sxk,
            sxc,
            conv_w.stride(0),
            conv_w.stride(1),
            sob,
            sot,
            sok,
            soc,
            K_SIZE=K,
            IS_TRANSPOSE=is_transpose,
            IS_FP64=(x.dtype == torch.float64),
            BLOCK_T=BLOCK_T,
            BLOCK_C=BLOCK_C,
        )
    return out


@apply_conv_triton.register_fake
def _apply_conv_triton_fake(
    x: torch.Tensor,
    conv_w: torch.Tensor,
    is_transpose: bool = False,
) -> torch.Tensor:
    return x.new_empty(x.shape)


def delta_lw(
    qk_k: torch.Tensor,
    kk_k: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
    w_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA builder for DeltaNet's ``L`` (fp32) and ``W = qk * gam``."""
    _require_triton()
    B, hk, T, _ = qk_k.shape
    hv = gc.shape[1]
    L = torch.empty(B, hv, T, T, device=qk_k.device, dtype=torch.float32)
    W = torch.empty(B, hv, T, T, device=qk_k.device, dtype=qk_k.dtype if w_dtype is None else w_dtype)
    BT, BS = 32, 64
    with torch.cuda.device(qk_k.device) if qk_k.is_cuda else contextlib.nullcontext():
        _delta_lw[(triton.cdiv(T, BS), triton.cdiv(T, BT), B * hv)](
            qk_k.contiguous(),
            kk_k.contiguous(),
            gc.contiguous(),
            beta.contiguous(),
            L,
            W,
            T,
            HK=hk,
            HV=hv,
            REP=hv // hk,
            BT=BT,
            BS=BS,
            num_warps=4,
        )
    return L, W


def _rows(x: torch.Tensor) -> torch.Tensor:
    """``x`` with unit stride along features (the kernels' loads assume it)."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _delta_cfg(
    name: str, dk: int, dv: int, device: torch.device | None = None
) -> tuple[int, int, dict[str, int]]:
    BK, BV, nw, ns = DELTA_CFG[name]
    BK, BV = min(BK, dk & -dk), min(BV, dv & -dv)
    if (
        name == "vjp_r"
        and ns > 1
        and BK >= 128
        and BV >= 128
        and device is not None
        and device.type == "cuda"
    ):
        # _vjp_r at BK=128, BV=128, num_stages=2 needs ~172 KB shared memory (> 101 KB on RTX 4090
        # and > 164 KB on A100); fall back to num_stages=1 (~82 KB) on GPUs under 192 KB opt-in.
        props = torch.cuda.get_device_properties(device)
        max_smem = int(
            getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
        )
        if max_smem < 196608:
            ns = 1
    return BK, BV, {"num_warps": nw, "num_stages": ns}


@torch.library.custom_op("relp::delta_conv_in", mutates_args=())
def _delta_conv_in_op(
    x: torch.Tensor,
    wc: torch.Tensor,
    sc: torch.Tensor,
    q0: torch.Tensor,
    rq0: torch.Tensor,
    k0: torch.Tensor,
    rk0: torch.Tensor,
    hv: int,
    dv: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_triton()
    x = x.contiguous()
    wc, sc = wc.contiguous(), sc.contiguous()
    q0, rq0, k0, rk0 = q0.contiguous(), rq0.contiguous(), k0.contiguous(), rk0.contiguous()
    b, N, CH = x.shape
    _, hk, DK = q0.shape
    oq = torch.empty(b, N, hk, DK, device=x.device, dtype=torch.float32)
    ok_ = torch.empty(b, N, hk, DK, device=x.device, dtype=torch.float32)
    ov = torch.empty(b, N, hv, dv, device=x.device, dtype=torch.float32)
    BT, nw, CB = CONV_CFG["in"]
    with torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext():
        _conv_in[(triton.cdiv(N, BT), 2 * hk + hv, triton.cdiv(b, CB))](
            x,
            wc,
            sc,
            q0,
            rq0,
            k0,
            rk0,
            oq,
            ok_,
            ov,
            N,
            SCALE=DK**-0.5,
            CH=CH,
            HK=hk,
            HV=hv,
            DK=DK,
            DV=dv,
            PK=triton.next_power_of_2(DK),
            PV=triton.next_power_of_2(dv),
            K=wc.shape[-1],
            BT=BT,
            B=b,
            CB=CB,
            num_warps=nw,
        )
    return oq, ok_, ov


@_delta_conv_in_op.register_fake
def _delta_conv_in_fake(
    x: torch.Tensor,
    wc: torch.Tensor,
    sc: torch.Tensor,
    q0: torch.Tensor,
    rq0: torch.Tensor,
    k0: torch.Tensor,
    rk0: torch.Tensor,
    hv: int,
    dv: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, N, _ = x.shape
    _, hk, dk = q0.shape
    return (
        x.new_empty(b, N, hk, dk, dtype=torch.float32),
        x.new_empty(b, N, hk, dk, dtype=torch.float32),
        x.new_empty(b, N, hv, dv, dtype=torch.float32),
    )


def delta_conv_in(m: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused CUDA convolution + SiLU identity rule + L2 norms for DeltaNet JVP."""
    return _delta_conv_in_op(x, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0, int(m.u.shape[0]), int(m.u.shape[-1]))


@torch.library.custom_op("relp::delta_conv_out", mutates_args=())
def _delta_conv_out_op(
    gq: torch.Tensor,
    gk: torch.Tensor,
    gv: torch.Tensor,
    wc: torch.Tensor,
    sc: torch.Tensor,
    q0: torch.Tensor,
    rq0: torch.Tensor,
    k0: torch.Tensor,
    rk0: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    _require_triton()
    gq, gk, gv = gq.contiguous(), gk.contiguous(), gv.contiguous()
    wc, sc = wc.contiguous(), sc.contiguous()
    q0, rq0, k0, rk0 = q0.contiguous(), rq0.contiguous(), k0.contiguous(), rk0.contiguous()
    b, N, hv, DV = gv.shape
    _, hk, DK = q0.shape
    CH = 2 * hk * DK + hv * DV
    out = torch.empty(b, N, CH, device=gv.device, dtype=dtype)
    BT, nw, CB = CONV_CFG["out"]
    with torch.cuda.device(gv.device) if gv.is_cuda else contextlib.nullcontext():
        _conv_out[(triton.cdiv(N, BT), 2 * hk + hv, triton.cdiv(b, CB))](
            gq,
            gk,
            gv,
            wc,
            sc,
            q0,
            rq0,
            k0,
            rk0,
            out,
            N,
            SCALE=DK**-0.5,
            CH=CH,
            HK=hk,
            HV=hv,
            DK=DK,
            DV=DV,
            PK=triton.next_power_of_2(DK),
            PV=triton.next_power_of_2(DV),
            K=wc.shape[-1],
            BT=BT,
            B=b,
            CB=CB,
            num_warps=nw,
        )
    return out


@_delta_conv_out_op.register_fake
def _delta_conv_out_fake(
    gq: torch.Tensor,
    gk: torch.Tensor,
    gv: torch.Tensor,
    wc: torch.Tensor,
    sc: torch.Tensor,
    q0: torch.Tensor,
    rq0: torch.Tensor,
    k0: torch.Tensor,
    rk0: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    b, N, hv, dv = gv.shape
    _, hk, dk = q0.shape
    return gv.new_empty(b, N, 2 * hk * dk + hv * dv, dtype=dtype)


def delta_conv_out(
    m: Any,
    gq: torch.Tensor,
    gk: torch.Tensor,
    gv: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Transpose of :func:`delta_conv_in` on CUDA."""
    return _delta_conv_out_op(gq, gk, gv, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0, dtype)


@torch.library.custom_op("relp::delta_jvp", mutates_args=())
def _delta_jvp_op(
    q: torch.Tensor,
    k: torch.Tensor,
    u: torch.Tensor,
    vmc: torch.Tensor,
    beta: torch.Tensor,
    gc: torch.Tensor,
    hku: torch.Tensor,
    tinv: torch.Tensor,
    qkd: torch.Tensor,
    kkd: torch.Tensor,
    qh: torch.Tensor,
    kh: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    s0: int,
) -> torch.Tensor:
    _require_triton()
    dq, dk, dv, db, dg = map(_rows, (dq, dk, dv, db, dg))
    b, N, hv, DV = dv.shape
    _, tp, DK = q.shape
    C = int(tinv.shape[-1])
    NT = tp // C
    BK, BV, launch = _delta_cfg("jvp", DK, DV)
    out = torch.empty(b, N, hv, DV, device=dv.device, dtype=torch.float32)
    with torch.cuda.device(dv.device) if dv.is_cuda else contextlib.nullcontext():
        _jvp[(DV // BV, b * hv)](
            q,
            k,
            u,
            vmc,
            beta,
            gc,
            hku,
            tinv,
            qkd,
            kkd,
            qh,
            kh,
            dq,
            dk,
            dv,
            db,
            dg,
            out,
            *dq.stride()[:3],
            *dk.stride()[:3],
            *dv.stride()[:3],
            *db.stride()[:2],
            *dg.stride()[:2],
            *out.stride()[:3],
            s0,
            N,
            HV=hv,
            REP=hv // dq.shape[2],
            NT=NT,
            C=C,
            DK=DK,
            DV=DV,
            BK=BK,
            BV=BV,
            **launch,
        )
    return out


@_delta_jvp_op.register_fake
def _delta_jvp_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    u: torch.Tensor,
    vmc: torch.Tensor,
    beta: torch.Tensor,
    gc: torch.Tensor,
    hku: torch.Tensor,
    tinv: torch.Tensor,
    qkd: torch.Tensor,
    kkd: torch.Tensor,
    qh: torch.Tensor,
    kh: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    s0: int,
) -> torch.Tensor:
    return dv.new_empty(dv.shape, dtype=torch.float32)


def delta_jvp(
    m: Any,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
) -> torch.Tensor:
    """Chunked DeltaNet core JVP on CUDA."""
    return _delta_jvp_op(
        m.q,
        m.k,
        m.u,
        m.vmc,
        m.beta,
        m.gc,
        m.hku,
        m.tinv,
        m.qkd,
        m.kkd,
        m.qh,
        m.kh,
        dq,
        dk,
        dv,
        db,
        dg,
        int(m.s0),
    )


@torch.library.custom_op("relp::delta_vjp", mutates_args=())
def _delta_vjp_op(
    q: torch.Tensor,
    k: torch.Tensor,
    u: torch.Tensor,
    vmc: torch.Tensor,
    beta: torch.Tensor,
    gc: torch.Tensor,
    hku: torch.Tensor,
    tinv: torch.Tensor,
    qkd: torch.Tensor,
    go: torch.Tensor,
    s0: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_triton()
    go = _rows(go)
    b, N, hv, DV = go.shape
    _, tp, DK = q.shape
    C = int(tinv.shape[-1])
    NT = tp // C
    BK, BV, launch = _delta_cfg("vjp_r", DK, DV, go.device)
    nv = DV // BV
    gdv = torch.empty(b, N, hv, DV, device=go.device, dtype=torch.float32)
    gbp = torch.empty(nv, b, N, hv, device=go.device, dtype=torch.float32)
    gks_p = torch.empty(nv, b, N, hv, DK, device=go.device, dtype=torch.float32)
    with torch.cuda.device(go.device) if go.is_cuda else contextlib.nullcontext():
        _vjp_r[(nv, b * hv)](
            q,
            k,
            u,
            vmc,
            beta,
            gc,
            tinv,
            qkd,
            go,
            gdv,
            gbp,
            gks_p,
            *go.stride()[:3],
            *gdv.stride()[:3],
            *gbp.stride()[:3],
            *gks_p.stride()[:4],
            s0,
            N,
            HV=hv,
            NT=NT,
            C=C,
            DK=DK,
            DV=DV,
            BK=BK,
            BV=BV,
            **launch,
        )
    gks = gks_p[0] if nv == 1 else gks_p.sum(0)
    BK, BV, launch = _delta_cfg("vjp_k", DK, DV)
    gq = torch.empty(b, N, hv, DK, device=go.device, dtype=torch.float32)
    gk = torch.empty(b, N, hv, DK, device=go.device, dtype=torch.float32)
    gcp = torch.empty(DK // BK, b, N, hv, device=go.device, dtype=torch.float32)
    CB = VJPK_COPIES
    with torch.cuda.device(go.device) if go.is_cuda else contextlib.nullcontext():
        _vjp_k[(DK // BK, NT, triton.cdiv(b, CB) * hv)](
            q,
            k,
            u,
            gc,
            hku,
            go,
            gdv,
            gks,
            gq,
            gk,
            gcp,
            *go.stride()[:3],
            *gdv.stride()[:3],
            *gks.stride()[:3],
            *gq.stride()[:3],
            *gcp.stride()[:3],
            s0,
            N,
            HV=hv,
            NT=NT,
            C=C,
            DK=DK,
            DV=DV,
            BK=BK,
            BV=BV,
            B=b,
            CB=CB,
            **launch,
        )
    return gq, gk, gdv, gbp.sum(0), gcp.sum(0)


@_delta_vjp_op.register_fake
def _delta_vjp_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    u: torch.Tensor,
    vmc: torch.Tensor,
    beta: torch.Tensor,
    gc: torch.Tensor,
    hku: torch.Tensor,
    tinv: torch.Tensor,
    qkd: torch.Tensor,
    go: torch.Tensor,
    s0: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, N, hv, dv = go.shape
    dk = int(q.shape[-1])
    return (
        go.new_empty(b, N, hv, dk, dtype=torch.float32),
        go.new_empty(b, N, hv, dk, dtype=torch.float32),
        go.new_empty(b, N, hv, dv, dtype=torch.float32),
        go.new_empty(b, N, hv, dtype=torch.float32),
        go.new_empty(b, N, hv, dtype=torch.float32),
    )


def delta_vjp(
    m: Any,
    go: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked DeltaNet core VJP on CUDA."""
    return _delta_vjp_op(m.q, m.k, m.u, m.vmc, m.beta, m.gc, m.hku, m.tinv, m.qkd, go, int(m.s0))


def delta_sides(
    k: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
    s0: torch.Tensor | None = None,
    keep: bool = False,
    final: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Two-pass DeltaNet recurrence on CUDA."""
    _require_triton()
    k, q, v, beta, decay, gate = (x.float().contiguous() for x in (k, q, v, beta, decay, gate))
    B, T, HK, DK = k.shape
    HV, DV = v.shape[2:]
    if B == 0 or T == 0:
        o_empty = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
        rsq_empty = torch.empty(B, T, HK * DK, device=v.device, dtype=torch.float32)
        u_empty = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32) if keep else None
        gr_empty = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
        if not final:
            sT_empty: torch.Tensor | None = None
        elif B == 0:
            sT_empty = torch.empty(0, HV, DK, DV, device=v.device, dtype=torch.float32)
        elif s0 is not None:
            s0_f = s0.float().contiguous()
            sT_empty = s0_f.repeat_interleave(B // s0_f.shape[0], dim=0).clone()
        else:
            sT_empty = torch.zeros(B, HV, DK, DV, device=v.device, dtype=torch.float32)
        return o_empty, rsq_empty, u_empty, gr_empty, sT_empty
    BV, nw = SIDES_CFG
    BV = min(BV, triton.next_power_of_2(DV))
    o = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
    u = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32) if keep else o
    sT = torch.empty(B, HV, DK, DV, device=v.device, dtype=torch.float32) if final else o
    init = s0 is not None
    s0_c = s0.float().contiguous() if s0 is not None else o
    s0_rep = (B // s0_c.shape[0]) if init else 1
    grid = (B * HV, triton.cdiv(DV, BV))
    meta = dict(HV=HV, REP=HV // HK, DK=DK, DV=DV, BK=triton.next_power_of_2(DK), BV=BV, INIT=init, num_warps=nw)
    with torch.cuda.device(v.device) if v.is_cuda else contextlib.nullcontext():
        _sides[grid](k, q, v, beta, decay, s0_c, o, o, u, sT, o, T, s0_rep, READ=False, KEEP=keep, FINAL=final, **meta)
        gr = (gate * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).contiguous()
        rsq = torch.zeros(B, T, HK, DK, device=v.device, dtype=torch.float32)
        _sides[grid](k, q, v, beta, decay, s0_c, gr, o, o, o, rsq, T, s0_rep, READ=True, KEEP=False, FINAL=False, **meta)
    return o, rsq.view(B, T, HK * DK).sqrt(), u if keep else None, gr, sT if final else None


@torch.library.custom_op("relp::moe_combine", mutates_args=())
def moe_combine(inv: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Weighted gather-sum over MoE slots on CUDA."""
    _require_triton()
    N, K = inv.shape
    _, b, D = y.shape
    y, inv, w = y.contiguous(), inv.contiguous(), w.contiguous()
    out = torch.empty(b, N, D, device=y.device, dtype=torch.float32)
    with torch.cuda.device(y.device) if y.is_cuda else contextlib.nullcontext():
        _combine[(N, b)](
            y, inv, w, out, N, B=b, D=D, K=K, KP=triton.next_power_of_2(K), BD=math.gcd(D, 1024), num_warps=4
        )
    return out


@moe_combine.register_fake
def _moe_combine_fake(inv: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return y.new_empty(y.shape[1], inv.shape[0], y.shape[2], dtype=torch.float32)


@torch.library.custom_op("relp::moe_up", mutates_args=())
def moe_up(
    pos: torch.Tensor,
    offs: torch.Tensor,
    cg: torch.Tensor,
    cu: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    jvp: bool,
) -> torch.Tensor:
    """Fused MoE gather + first matmul + RelP factors on CUDA."""
    _require_triton()
    pos, offs, cg, cu, x = pos.contiguous(), offs.contiguous(), cg.contiguous(), cu.contiguous(), _rows(x)
    b, _, D = x.shape
    M, I = cg.shape
    if I % 16 != 0 or D % 16 != 0:
        raise ValueError(f"moe_up requires I and D divisible by 16, got I={I}, D={D}")
    E = offs.shape[0]
    BM, BN, BK, nw, ns = MOE_CFG["jvp" if jvp else "vjp"]
    BN, BK = math.gcd(BN, I), math.gcd(BK, D)
    rend = offs.long() * b
    rstart = torch.cat((rend.new_zeros(1), rend[:-1]))
    nt = (rend - rstart + BM - 1) // BM
    cum = nt.cumsum(0)
    T = -(-M * b // BM) + E
    t = torch.arange(T, device=x.device)
    te = torch.searchsorted(cum, t, right=True)
    ec = te.clamp(max=E - 1)
    tile_r0 = (rstart[ec] + (t - cum[ec] + nt[ec]) * BM).to(torch.int32)
    tile_e = torch.where(te < E, ec, -1).to(torch.int32)
    h = torch.empty(M * b, I if jvp else 2 * I, device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext():
        _moe_up[(T, I // BN)](
            x,
            w,
            tile_e,
            tile_r0,
            rend.to(torch.int32),
            pos,
            cg,
            cu,
            h,
            x.stride(0),
            x.stride(1),
            *w.stride(),
            b,
            D=D,
            I=I,
            JVP=jvp,
            BM=BM,
            BN=BN,
            BK=BK,
            num_warps=nw,
            num_stages=ns,
        )
    return h


@moe_up.register_fake
def _moe_up_fake(
    pos: torch.Tensor,
    offs: torch.Tensor,
    cg: torch.Tensor,
    cu: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    jvp: bool,
) -> torch.Tensor:
    return x.new_empty(cg.shape[0] * x.shape[0], cg.shape[1] if jvp else 2 * cg.shape[1])


@torch.library.custom_op("relp::build_rows_bf16", mutates_args=())
def build_rows_bf16(
    wg: torch.Tensor,
    wu: torch.Tensor | None,
    cg: torch.Tensor,
    cu: torch.Tensor | None,
    n2_a: torch.Tensor | None,
) -> torch.Tensor:
    """Coalesced CUDA kernel building ``[F, n*D]`` bf16 for dense MLP row contraction."""
    _require_triton()
    wg_c = wg.contiguous()
    wu_c = wg_c if wu is None else wu.contiguous()
    cg_c = cg.contiguous()
    cu_c = cg_c if cu is None else cu.contiguous()
    n, (F, D) = cg_c.shape[0], wg_c.shape
    if n2_a is None:
        n2_c = cg_c
    elif n2_a.shape[-1] == 1:
        n2_c = n2_a.expand(n, D).contiguous()
    else:
        n2_c = n2_a.contiguous()
    out = torch.empty(F, n * D, device=wg_c.device, dtype=torch.bfloat16)
    BD, BF = 64, 64
    with torch.cuda.device(wg_c.device) if wg_c.is_cuda else contextlib.nullcontext():
        _build_rows_bf16[(triton.cdiv(D, BD), triton.cdiv(F, BF))](
            wg_c,
            wu_c,
            cg_c,
            cu_c,
            n2_c,
            out,
            F,
            n,
            D,
            HAS_U=(wu is not None),
            HAS_N2=(n2_a is not None),
            BF=BF,
            BD=BD,
            num_warps=4,
        )
    return out


@build_rows_bf16.register_fake
def _build_rows_bf16_fake(
    wg: torch.Tensor,
    wu: torch.Tensor | None,
    cg: torch.Tensor,
    cu: torch.Tensor | None,
    n2_a: torch.Tensor | None,
) -> torch.Tensor:
    return wg.new_empty(wg.shape[0], cg.shape[0] * wg.shape[1], dtype=torch.bfloat16)


def sr_fp8(
    x: torch.Tensor,
    seed: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased stochastic rounding of ``x`` to ``float8_e4m3fn`` with per-tensor scale."""
    _require_triton()
    seed.add_(1)
    xc = x.contiguous()
    s = (xc.abs().amax().float().clamp_min(1e-12) / 448.0) if scale is None else scale
    y = torch.empty(xc.shape, device=xc.device, dtype=torch.float8_e4m3fn)
    with torch.cuda.device(xc.device) if xc.is_cuda else contextlib.nullcontext():
        _sr_fp8_1d[(triton.cdiv(xc.numel(), 4096),)](xc, y, 1.0 / s, xc.numel(), seed, BLOCK=4096, num_warps=8)
    return y, s


@torch.library.custom_op("relp::sr_fp8_quant", mutates_args=("seed",))
def sr_fp8_quant(x: torch.Tensor, seed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom-op wrapper for :func:`sr_fp8`."""
    return sr_fp8(x, seed)


@sr_fp8_quant.register_fake
def _sr_fp8_quant_fake(x: torch.Tensor, seed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((), dtype=torch.float32)


def _mm_fp8_pad(
    x2: torch.Tensor,
    w8_t: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    K, N = int(x2.shape[1]), int(w8_t.shape[1])
    if K % 16 != 0 or N % 16 != 0:
        raise ValueError(f"FP8 scaled_mm requires K and N divisible by 16, got K={K}, N={N}")
    scaled_mm: Any = getattr(torch, "_scaled_mm")
    M = x2.shape[0]
    rem = M & 15
    if rem == 0:
        return scaled_mm(x2, w8_t, scale_a=sx, scale_b=sw, out_dtype=out_dtype, use_fast_accum=False)
    pad = 16 - rem
    xp = torch.cat((x2, x2.new_zeros((pad, x2.shape[1]))), 0)
    return scaled_mm(xp, w8_t, scale_a=sx, scale_b=sw, out_dtype=out_dtype, use_fast_accum=False)[:M]


@torch.library.custom_op("relp::scaled_linear_fp8", mutates_args=())
def scaled_linear_fp8(
    x8: torch.Tensor,
    sx: torch.Tensor,
    w8: torch.Tensor,
    sw: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Pre-quantized FP8 ``F.linear`` with ``use_fast_accum=False``."""
    shape = x8.shape[:-1]
    return _mm_fp8_pad(x8.reshape(-1, x8.shape[-1]), w8.T, sx, sw, out_dtype).view(*shape, w8.shape[0])


@scaled_linear_fp8.register_fake
def _scaled_linear_fp8_fake(
    x8: torch.Tensor,
    sx: torch.Tensor,
    w8: torch.Tensor,
    sw: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return x8.new_empty(*x8.shape[:-1], w8.shape[0], dtype=out_dtype)


def contract_fp8_sr(
    wg: torch.Tensor,
    wu: torch.Tensor | None,
    wd: torch.Tensor,
    cg: torch.Tensor,
    cu: torch.Tensor | None,
    n2_a: torch.Tensor | None,
    post2_a: torch.Tensor | None,
    seed: torch.Tensor,
    wd8: tuple[torch.Tensor, torch.Tensor] | None = None,
    w_max: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Unbiased stochastically rounded FP8 dense MLP row contraction."""
    _require_triton()
    wg_c = wg.contiguous()
    wu_c = None if wu is None else wu.contiguous()
    wd_c = wd.contiguous()
    cg_c = cg.contiguous()
    cu_c = None if cu is None else cu.contiguous()
    n, (F, D) = cg_c.shape[0], wg_c.shape
    if n2_a is None:
        n2_c = None
    elif n2_a.shape[-1] == 1:
        n2_c = n2_a.expand(n, D).contiguous()
    else:
        n2_c = n2_a.contiguous()
    if D % 16 != 0 or F % 16 != 0:
        raise ValueError(f"contract_fp8_sr requires D and F divisible by 16, got D={D}, F={F}")
    wg_m = wg_c.abs().amax(1).float() if w_max is None else w_max[0]
    bound = cg_c.abs().float() * wg_m
    if wu_c is not None and cu_c is not None:
        wu_m = wu_c.abs().amax(1).float() if (w_max is None or w_max[1] is None) else w_max[1]
        bound = bound + cu_c.abs().float() * wu_m
    s_row = bound.amax()
    if n2_c is not None:
        s_row = s_row * n2_c.abs().amax().float()
    s_row = s_row.clamp_min(1e-12) / 448.0
    seed.add_(1)
    rows8 = torch.empty(n * D, F, device=wd_c.device, dtype=torch.float8_e4m3fn)
    BD, BF = 64, 64
    with torch.cuda.device(wd_c.device) if wd_c.is_cuda else contextlib.nullcontext():
        _build_rows_fp8_sr[(triton.cdiv(D, BD), triton.cdiv(F, BF))](
            wg_c,
            wg_c if wu_c is None else wu_c,
            cg_c,
            cg_c if cu_c is None else cu_c,
            cg_c if n2_c is None else n2_c,
            rows8,
            1.0 / s_row,
            F,
            n,
            D,
            HAS_U=(wu_c is not None),
            HAS_N2=(n2_c is not None),
            seed_ptr=seed,
            BF=BF,
            BD=BD,
            num_warps=8,
        )
    w8, sw = sr_fp8(wd_c, seed) if wd8 is None else wd8
    scaled_mm: Any = getattr(torch, "_scaled_mm")
    M = scaled_mm(w8, rows8.T, scale_a=sw, scale_b=s_row, out_dtype=wd_c.dtype, use_fast_accum=False)
    M = M.unflatten(1, (n, D)).transpose(0, 1)
    if post2_a is not None:
        M = M * post2_a[:, :, None]
    return M


@torch.library.custom_op("relp::linear_fp8_sr", mutates_args=("seed",))
def linear_fp8_sr(x: torch.Tensor, w8: torch.Tensor, sw: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """``F.linear(x, w)`` using pre-quantized ``(w8, sw)`` and unbiased SR-FP8 on ``x``."""
    shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    x8, sx = sr_fp8(x2, seed)
    return _mm_fp8_pad(x8, w8.T, sx, sw, x.dtype).view(*shape, w8.shape[0])


@linear_fp8_sr.register_fake
def _linear_fp8_sr_fake(x: torch.Tensor, w8: torch.Tensor, sw: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    return x.new_empty(*x.shape[:-1], w8.shape[0])


def stats_and_hist(
    x: torch.Tensor,
    bins: torch.Tensor,
    edges: torch.Tensor,
    sum_out: torch.Tensor,
    sumsq_out: torch.Tensor,
    cnt_out: torch.Tensor,
    offset: float = 41.0,
) -> None:
    """Fused CUDA one-pass column sum, sum-of-squares, and quarter-octave histogram."""
    _require_triton()
    x = x.contiguous()
    P, N = x.shape
    if P == 0 or N == 0:
        return
    BN, BP = 32, 64
    n_blocks = triton.cdiv(N, BN)
    split_p = max(1, min(triton.cdiv(P, 256), 256 // max(1, n_blocks)))
    p_per_cta = triton.cdiv(P, split_p)
    grid = (n_blocks, split_p)
    with torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext():
        if x.dtype == torch.bfloat16 and cnt_out.dim() == 3:
            _bf16_stats_hist[grid](
                x,
                bins,
                sum_out,
                sumsq_out,
                cnt_out.view(-1),
                P,
                N,
                p_per_cta,
                BP=BP,
                BN=BN,
                SPLIT=(split_p > 1),
                num_warps=4,
            )
        else:
            _float_stats_hist[grid](
                x,
                edges.contiguous(),
                sum_out,
                sumsq_out,
                cnt_out.view(-1),
                P,
                N,
                p_per_cta,
                NB=len(edges) + 1,
                OFFSET=offset,
                SIGNED=(cnt_out.dim() == 3),
                BP=BP,
                BN=BN,
                SPLIT=(split_p > 1),
                num_warps=4,
            )


def bf16_stats_and_hist(
    x: torch.Tensor,
    bins: torch.Tensor,
    sum_out: torch.Tensor,
    sumsq_out: torch.Tensor,
    cnt_out: torch.Tensor,
) -> None:
    """Fused CUDA pass for bf16 ``x`` ``[P, N]``."""
    _require_triton()
    x = x.contiguous()
    P, N = x.shape
    if P == 0 or N == 0:
        return
    BN, BP = 32, 64
    n_blocks = triton.cdiv(N, BN)
    split_p = max(1, min(triton.cdiv(P, 256), 256 // max(1, n_blocks)))
    with torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext():
        _bf16_stats_hist[(n_blocks, split_p)](
            x,
            bins,
            sum_out,
            sumsq_out,
            cnt_out.view(-1),
            P,
            N,
            triton.cdiv(P, split_p),
            BP=BP,
            BN=BN,
            SPLIT=(split_p > 1),
            num_warps=4,
        )


__all__ = [
    "HAS_TRITON",
    "apply_conv_triton",
    "available",
    "bf16_stats_and_hist",
    "build_rows_bf16",
    "causal_conv1d_ntc",
    "contract_fp8_sr",
    "delta_conv_in",
    "delta_conv_out",
    "delta_jvp",
    "delta_lw",
    "delta_sides",
    "delta_vjp",
    "linear_fp8_sr",
    "moe_combine",
    "moe_up",
    "scaled_linear_fp8",
    "sr_fp8",
    "sr_fp8_quant",
    "stats_and_hist",
    "supports",
    "unit_tril_inv",
]
