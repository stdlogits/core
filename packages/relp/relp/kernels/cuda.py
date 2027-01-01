# pyright: reportInvalidTypeForm=false, reportMissingParameterType=false, reportIndexIssue=false, reportPossiblyUnboundVariable=false
"""Optional CUDA Triton kernels for RelP layer maps, DeltaNet, MoE, FP8 contraction, and depthwise conv.

Importing this module on CPU/MPS machines without Triton installed is safe: ``available()`` returns
``False`` and kernel definitions are skipped cleanly.
"""

from __future__ import annotations

import contextlib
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
    return dk >= 16 and dv >= 16 and dk <= 256


MOE_CFG: dict[str, tuple[int, int, int, int, int]] = {
    "jvp": (64, 256, 64, 8, 3),
    "vjp": (128, 256, 64, 8, 4),
}
DELTA_CFG: dict[str, tuple[int, int, int, int]] = {
    "jvp": (32, 64, 4, 1),
    "vjp_r": (64, 64, 4, 1),
    "vjp_k": (64, 64, 4, 1),
}
VJPK_COPIES: int = 16
CONV_CFG: dict[str, tuple[int, int, int]] = {"in": (16, 4, 8), "out": (16, 4, 16)}
SIDES_CFG: tuple[int, int] = (32, 4)


def _require_triton() -> None:
    if not HAS_TRITON:
        raise RuntimeError("CUDA Triton kernels require `triton` to be installed")


def _delta_prec() -> str:
    """Use TF32 Tensor Cores in DeltaNet sweeps when TF32 matmuls are enabled, else IEEE FP32."""
    return "tf32" if torch.get_float32_matmul_precision() != "highest" else "ieee"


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
        B_PROBES,
        HV: tl.constexpr,
        REP: tl.constexpr,
        NT: tl.constexpr,
        C: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        PREC: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_h, i_b = i_bh // B_PROBES, i_bh % B_PROBES
        i_hk = i_h // REP
        NK: tl.constexpr = (DK + BK - 1) // BK
        MASK_K: tl.constexpr = NK * BK != DK
        MASK_V: tl.constexpr = ((DV + BV - 1) // BV) * BV != DV
        TP: tl.constexpr = NT * C
        oc = tl.arange(0, C).to(tl.int64)
        obk = tl.arange(0, BK).to(tl.int64)
        ov = i_v * BV + tl.arange(0, BV).to(tl.int64)
        ok_v = ov < DV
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
            ok_rv = (ok[:, None] & ok_v[None, :]) if MASK_V else ok[:, None]
            g = tl.load(gc + i_h * TP + t)
            g_end = tl.load(gc + i_h * TP + c * C + C - 1)
            qd = tl.exp(g)
            kd = tl.exp(g_end - g)
            cd = tl.exp(g_end)
            dec = tl.exp(tl.where(lower, g[:, None] - g[None, :], float("-inf")))
            dgv = tl.load(dg + i_b * sgb + r * sgn + i_h, mask=ok, other=0.0)
            dbv = tl.load(db + i_b * sbb + r * sbn + i_h, mask=ok, other=0.0)
            a0 = tl.zeros([C, C], dtype=tl.float32)
            a1 = tl.zeros([C, C], dtype=tl.float32)
            o = tl.zeros([C, BV], dtype=tl.float32)
            dcu = tl.zeros([C, BV], dtype=tl.float32)
            for kb in tl.static_range(NK):
                ck = kb * BK + obk
                ok_k = ck < DK
                ok_rk = (ok[:, None] & ok_k[None, :]) if MASK_K else ok[:, None]
                if MASK_K:
                    qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0)
                    kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0)
                else:
                    qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :])
                    kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])
                dqq = tl.load(dq + i_b * sqb + r[:, None] * sqn + i_hk * sqh + ck[None, :], mask=ok_rk, other=0.0)
                dkk = tl.load(dk + i_b * skb + r[:, None] * skn + i_hk * skh + ck[None, :], mask=ok_rk, other=0.0)
                if NK == 1:
                    kk_saved = kk
                    dkk_saved = dkk
                a0 += tl.dot(dqq, tl.trans(kk), input_precision=PREC) + tl.dot(qq, tl.trans(dkk), input_precision=PREC)
                dk_kt = tl.dot(dkk, tl.trans(kk), input_precision=PREC)
                a1 += dk_kt + tl.trans(dk_kt)
                if MASK_K or MASK_V:
                    hs_m = (ok_k[:, None] & ok_v[None, :]) if (MASK_K and MASK_V) else (ok_k[:, None] if MASK_K else ok_v[None, :])
                    hs = tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + ov[None, :], mask=hs_m, other=0.0)
                else:
                    hs = tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + ov[None, :])
                o += tl.dot(dqq * qd[:, None], hs, input_precision=PREC)
                dcu += tl.dot(dkk * qd[:, None], hs, input_precision=PREC)
                if kb == 0:
                    hb = h0
                elif kb == 1:
                    hb = h1
                elif kb == 2:
                    hb = h2
                else:
                    hb = h3
                o += tl.dot(qq * qd[:, None], hb, input_precision=PREC)
                dcu += tl.dot(kk * qd[:, None], hb, input_precision=PREC)
            sq = (i_h * NT + c) * C * C + oc[:, None] * C + oc[None, :]
            e = dgv[:, None] - dgv[None, :]
            qk = tl.load(qkd + sq)
            a0 = a0 * dec + e * qk
            a1 = tl.where(strict, a1 * dec, 0.0) + e * tl.load(kkd + sq)
            fv = (i_h * TP + t[:, None]) * DV + ov[None, :]
            if MASK_V:
                uu = tl.load(u + fv, mask=ok_v[None, :], other=0.0)
                qhv = tl.load(qh + fv, mask=ok_v[None, :], other=0.0)
                khv = tl.load(kh + fv, mask=ok_v[None, :], other=0.0)
                vmcv = tl.load(vmc + fv, mask=ok_v[None, :], other=0.0)
            else:
                uu = tl.load(u + fv)
                qhv = tl.load(qh + fv)
                khv = tl.load(kh + fv)
                vmcv = tl.load(vmc + fv)
            o += dgv[:, None] * qhv + tl.dot(a0, uu, input_precision=PREC)
            dcu += dgv[:, None] * khv + tl.dot(a1, uu, input_precision=PREC)
            dvv = tl.load(dv + i_b * svb + r[:, None] * svn + i_h * svh + ov[None, :], mask=ok_rv, other=0.0)
            bt = tl.load(beta + i_h * TP + t)
            x = tl.dot(tl.load(tinv + sq), dbv[:, None] * vmcv + bt[:, None] * (dvv - dcu), input_precision=PREC)
            o += tl.dot(qk, x, input_precision=PREC)
            tl.store(out + i_b * sob + r[:, None] * son + i_h * soh + ov[None, :], o, mask=ok_rv)
            for kb in tl.static_range(NK):
                if NK == 1:
                    kk = kk_saved * kd[:, None]
                    dkk = dkk_saved
                else:
                    ck = kb * BK + obk
                    ok_k = ck < DK
                    ok_rk = (ok[:, None] & ok_k[None, :]) if MASK_K else ok[:, None]
                    if MASK_K:
                        kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0) * kd[:, None]
                    else:
                        kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :]) * kd[:, None]
                    dkk = tl.load(dk + i_b * skb + r[:, None] * skn + i_hk * skh + ck[None, :], mask=ok_rk, other=0.0)
                upd = tl.dot(tl.trans(dkk * kd[:, None] - dgv[:, None] * kk), uu, input_precision=PREC) + tl.dot(
                    tl.trans(kk), x, input_precision=PREC
                )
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
        B_PROBES,
        HV: tl.constexpr,
        NT: tl.constexpr,
        C: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        PREC: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_h, i_b = i_bh // B_PROBES, i_bh % B_PROBES
        NK: tl.constexpr = (DK + BK - 1) // BK
        MASK_K: tl.constexpr = NK * BK != DK
        MASK_V: tl.constexpr = ((DV + BV - 1) // BV) * BV != DV
        TP: tl.constexpr = NT * C
        oc = tl.arange(0, C).to(tl.int64)
        obk = tl.arange(0, BK).to(tl.int64)
        ov = i_v * BV + tl.arange(0, BV).to(tl.int64)
        ok_v = ov < DV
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
            ok_rv = (ok[:, None] & ok_v[None, :]) if MASK_V else ok[:, None]
            g = tl.load(gc + i_h * TP + t)
            g_end = tl.load(gc + i_h * TP + c * C + C - 1)
            qd = tl.exp(g)
            kd = tl.exp(g_end - g)
            cd = tl.exp(g_end)
            goc = tl.load(go + i_b * sgb + r[:, None] * sgn + i_h * sgh + ov[None, :], mask=ok_rv, other=0.0)
            sq = (i_h * NT + c) * C * C + oc[:, None] * C + oc[None, :]
            rhs = tl.dot(tl.trans(tl.load(qkd + sq)), goc, input_precision=PREC)
            fv = (i_h * TP + t[:, None]) * DV + ov[None, :]
            if MASK_V:
                uu = tl.load(u + fv, mask=ok_v[None, :], other=0.0) * kd[:, None]
                vmcv = tl.load(vmc + fv, mask=ok_v[None, :], other=0.0)
            else:
                uu = tl.load(u + fv) * kd[:, None]
                vmcv = tl.load(vmc + fv)
            for kb in tl.static_range(NK):
                ck = kb * BK + obk
                ok_k = ck < DK
                ok_rk = (ok[:, None] & ok_k[None, :]) if MASK_K else ok[:, None]
                if MASK_K:
                    kk_raw = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0)
                else:
                    kk_raw = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])
                if NK == 1:
                    kk_saved = kk_raw
                kk = kk_raw * kd[:, None]
                if kb == 0:
                    ab = a0
                elif kb == 1:
                    ab = a1
                elif kb == 2:
                    ab = a2
                else:
                    ab = a3
                rhs = tl.dot(kk, ab, rhs, input_precision=PREC)
                gs = gks + i_v * ssv + i_b * ssb + r[:, None] * ssn + i_h * ssh + ck[None, :]
                tl.store(gs, tl.dot(uu, tl.trans(ab), input_precision=PREC), mask=ok_rk)
            x = tl.where(ok[:, None], tl.dot(tl.trans(tl.load(tinv + sq)), rhs, input_precision=PREC), 0.0)
            bt = tl.load(beta + i_h * TP + t)
            tl.store(gdv + i_b * sdb + r[:, None] * sdn + i_h * sdh + ov[None, :], bt[:, None] * x, mask=ok_rv)
            tl.store(gbp + i_v * spv + i_b * spb + r * spn + i_h, tl.sum(x * vmcv, 1), mask=ok)
            xb = bt[:, None] * x
            for kb in tl.static_range(NK):
                ck = kb * BK + obk
                ok_k = ck < DK
                if MASK_K:
                    qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0) * qd[:, None]
                    kk = (kk_saved if NK == 1 else tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0)) * qd[:, None]
                else:
                    qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :]) * qd[:, None]
                    kk = (kk_saved if NK == 1 else tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])) * qd[:, None]
                upd = tl.dot(
                    tl.trans(kk), -xb, tl.dot(tl.trans(qq), goc, input_precision=PREC), input_precision=PREC
                )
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
        PREC: tl.constexpr,
    ):
        i_k = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        i_bh_32 = tl.program_id(2)
        i_bb = i_bh_32 // HV
        i_h = (i_bh_32 % HV).to(tl.int64)
        TP: tl.constexpr = NT * C
        NV: tl.constexpr = (DV + BV - 1) // BV
        MASK_K: tl.constexpr = ((DK + BK - 1) // BK) * BK != DK
        MASK_V: tl.constexpr = NV * BV != DV
        oc = tl.arange(0, C).to(tl.int64)
        obv = tl.arange(0, BV).to(tl.int64)
        ck = i_k * BK + tl.arange(0, BK).to(tl.int64)
        ok_k = ck < DK
        t = c * C + oc
        r = t - S
        ok = (r >= 0) & (r < N)
        ok_rk = (ok[:, None] & ok_k[None, :]) if MASK_K else ok[:, None]
        g = tl.load(gc + i_h * TP + t)
        qd = tl.exp(g)
        dec = tl.exp(tl.where(oc[:, None] >= oc[None, :], g[:, None] - g[None, :], float("-inf")))
        if MASK_K:
            qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0)
            kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :], mask=ok_k[None, :], other=0.0)
        else:
            qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :])
            kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])
        if NV == 1:
            ok_v0 = obv < DV
            if MASK_V:
                uu_hoist = tl.load(u + (i_h * TP + t[:, None]) * DV + obv[None, :], mask=ok_v0[None, :], other=0.0)
            else:
                uu_hoist = tl.load(u + (i_h * TP + t[:, None]) * DV + obv[None, :])
            if MASK_K or MASK_V:
                hm0 = (ok_k[:, None] & ok_v0[None, :]) if (MASK_K and MASK_V) else (ok_k[:, None] if MASK_K else ok_v0[None, :])
                hs_hoist = tl.trans(tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + obv[None, :], mask=hm0, other=0.0))
            else:
                hs_hoist = tl.trans(tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + obv[None, :]))
        for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):
            i_b64 = tl.full((), 0, tl.int64) + i_b
            p = tl.zeros([C, C], dtype=tl.float32)
            pb = tl.zeros([C, C], dtype=tl.float32)
            gqc = tl.zeros([C, BK], dtype=tl.float32)
            gkh = tl.zeros([C, BK], dtype=tl.float32)
            if NV == 1:
                ok_rv0 = (ok[:, None] & (obv < DV)[None, :]) if MASK_V else ok[:, None]
                goc = tl.load(go + i_b64 * sgb + r[:, None] * sgn + i_h * sgh + obv[None, :], mask=ok_rv0, other=0.0)
                gbl = -tl.load(gdv + i_b64 * sdb + r[:, None] * sdn + i_h * sdh + obv[None, :], mask=ok_rv0, other=0.0)
                p = tl.dot(goc, tl.trans(uu_hoist), p, input_precision=PREC)
                pb = tl.dot(gbl, tl.trans(uu_hoist), pb, input_precision=PREC)
                gqc = tl.dot(goc * qd[:, None], hs_hoist, gqc, input_precision=PREC)
                gkh = tl.dot(gbl * qd[:, None], hs_hoist, gkh, input_precision=PREC)
            else:
                for vb in tl.static_range(NV):
                    cv = vb * BV + obv
                    ok_v = cv < DV
                    ok_rv = (ok[:, None] & ok_v[None, :]) if MASK_V else ok[:, None]
                    goc = tl.load(go + i_b64 * sgb + r[:, None] * sgn + i_h * sgh + cv[None, :], mask=ok_rv, other=0.0)
                    gbl = -tl.load(gdv + i_b64 * sdb + r[:, None] * sdn + i_h * sdh + cv[None, :], mask=ok_rv, other=0.0)
                    if MASK_V:
                        uu = tl.load(u + (i_h * TP + t[:, None]) * DV + cv[None, :], mask=ok_v[None, :], other=0.0)
                    else:
                        uu = tl.load(u + (i_h * TP + t[:, None]) * DV + cv[None, :])
                    if MASK_K or MASK_V:
                        hm = (ok_k[:, None] & ok_v[None, :]) if (MASK_K and MASK_V) else (ok_k[:, None] if MASK_K else ok_v[None, :])
                        hs = tl.trans(tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + cv[None, :], mask=hm, other=0.0))
                    else:
                        hs = tl.trans(tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + cv[None, :]))
                    p = tl.dot(goc, tl.trans(uu), p, input_precision=PREC)
                    pb = tl.dot(gbl, tl.trans(uu), pb, input_precision=PREC)
                    gqc = tl.dot(goc * qd[:, None], hs, gqc, input_precision=PREC)
                    gkh = tl.dot(gbl * qd[:, None], hs, gkh, input_precision=PREC)
            p = p * dec
            pb = tl.where(oc[:, None] > oc[None, :], pb * dec, 0.0)
            gqc = tl.dot(p, kk, gqc, input_precision=PREC)
            gkh = tl.dot(pb, kk, gkh, input_precision=PREC)
            gkt = tl.load(gks + i_b64 * ssb + r[:, None] * ssn + i_h * ssh + ck[None, :], mask=ok_rk, other=0.0)
            gkt = tl.dot(tl.trans(pb), kk, tl.dot(tl.trans(p), qq, gkt, input_precision=PREC), input_precision=PREC)
            rows = i_b64 * sqb + r[:, None] * sqn + i_h * sqh + ck[None, :]
            tl.store(gq + rows, gqc, mask=ok_rk)
            tl.store(gk + rows, gkh + gkt, mask=ok_rk)
            tl.store(gcp + i_k * spk + i_b64 * spb + r * spn + i_h, tl.sum(gqc * qq + (gkh - gkt) * kk, 1), mask=ok)

    @triton.jit
    def _conv_rows(x, wc, sc, x_row_base, sc_row_base, t, ch, okc, N, CH: tl.constexpr, K: tl.constexpr):
        acc = tl.zeros([t.shape[0], ch.shape[0]], dtype=tl.float32)
        for j in tl.static_range(K):
            src = t - (K - 1) + j
            xs = tl.load(
                x + (x_row_base + src[:, None]) * CH + ch[None, :],
                mask=((src >= 0) & (src < N))[:, None] & okc[None, :],
                other=0.0,
            )
            acc += xs.to(tl.float32) * tl.load(wc + ch * K + j, mask=okc, other=0.0)[None, :]
        return acc * tl.load(sc + (sc_row_base + t[:, None]) * CH + ch[None, :], mask=(t < N)[:, None] & okc[None, :], other=0.0)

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
        B_DOC,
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
        i_c_all = tl.program_id(1).to(tl.int64)
        i_bb = tl.program_id(2)
        n_ch_groups: tl.constexpr = 2 * HK + HV
        d_idx = i_c_all // n_ch_groups
        i_c = i_c_all % n_ch_groups
        t = i_t * BT + tl.arange(0, BT).to(tl.int64)
        okr = (t < N)[:, None]
        sc_row_base = d_idx * N
        b_doc64 = tl.full((), 0, tl.int64) + B_DOC
        for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):
            i_b64 = tl.full((), 0, tl.int64) + i_b
            x_row_base = (i_b64 * b_doc64 + d_idx) * N
            if i_c < 2 * HK:
                h = i_c % HK
                od = tl.arange(0, PK).to(tl.int64)
                okd = od < DK
                m = okr & okd[None, :]
                g = _conv_rows(x, wc, sc, x_row_base, sc_row_base, t, i_c * DK + od, okd, N, CH, K)
                rows = ((sc_row_base + t[:, None]) * HK + h) * DK + od[None, :]
                out = ((i_b64 * N + t[:, None]) * (b_doc64 * HK) + (d_idx * HK + h)) * DK + od[None, :]
                if i_c < HK:
                    y = _l2_tl(
                        g,
                        tl.load(q0 + rows, mask=m, other=0.0),
                        tl.load(rq0 + (sc_row_base + t) * HK + h, mask=t < N, other=0.0)[:, None],
                    )
                    tl.store(oq + out, y * SCALE, mask=m)
                else:
                    y = _l2_tl(
                        g,
                        tl.load(k0 + rows, mask=m, other=0.0),
                        tl.load(rk0 + (sc_row_base + t) * HK + h, mask=t < N, other=0.0)[:, None],
                    )
                    tl.store(okk + out, y, mask=m)
            else:
                hv_ = i_c - 2 * HK
                odv = tl.arange(0, PV).to(tl.int64)
                okdv = odv < DV
                mv = okr & okdv[None, :]
                gv_ = _conv_rows(x, wc, sc, x_row_base, sc_row_base, t, 2 * HK * DK + hv_ * DV + odv, okdv, N, CH, K)
                tl.store(
                    ov + ((i_b64 * N + t[:, None]) * (b_doc64 * HV) + (d_idx * HV + hv_)) * DV + odv[None, :],
                    gv_,
                    mask=mv,
                )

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
        B_DOC,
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
        i_c_all = tl.program_id(1).to(tl.int64)
        i_bb = tl.program_id(2)
        n_ch_groups: tl.constexpr = 2 * HK + HV
        d_idx = i_c_all // n_ch_groups
        i_c = i_c_all % n_ch_groups
        REP: tl.constexpr = HV // HK
        t = i_t * BT + tl.arange(0, BT).to(tl.int64)
        sc_row_base = d_idx * N
        b_doc64 = tl.full((), 0, tl.int64) + B_DOC
        for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):
            i_b64 = tl.full((), 0, tl.int64) + i_b
            out_row_base = (i_b64 * b_doc64 + d_idx) * N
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
                        vrows = ((i_b64 * N + src[:, None]) * (b_doc64 * HV) + (d_idx * HV + h * REP + rr)) * DK + od[None, :]
                        if i_c < HK:
                            g += tl.load(gq + vrows, mask=oks, other=0.0)
                        else:
                            g += tl.load(gk + vrows, mask=oks, other=0.0)
                    rows = ((sc_row_base + src[:, None]) * HK + h) * DK + od[None, :]
                    if i_c < HK:
                        g = (
                            _l2_tl(
                                g,
                                tl.load(q0 + rows, mask=oks, other=0.0),
                                tl.load(rq0 + (sc_row_base + src) * HK + h, mask=src < N, other=0.0)[:, None],
                            )
                            * SCALE
                        )
                    else:
                        g = _l2_tl(
                            g,
                            tl.load(k0 + rows, mask=oks, other=0.0),
                            tl.load(rk0 + (sc_row_base + src) * HK + h, mask=src < N, other=0.0)[:, None],
                        )
                    g *= tl.load(sc + (sc_row_base + src[:, None]) * CH + ch[None, :], mask=oks, other=0.0)
                    acc += g * tl.load(wc + ch * K + j, mask=okd, other=0.0)[None, :]
                tl.store(
                    out + (out_row_base + t[:, None]) * CH + ch[None, :],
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
                    gv_ = tl.load(
                        gv + ((i_b64 * N + src[:, None]) * (b_doc64 * HV) + (d_idx * HV + hv_)) * DV + odv[None, :],
                        mask=oksv,
                        other=0.0,
                    )
                    gv_ *= tl.load(sc + (sc_row_base + src[:, None]) * CH + chv[None, :], mask=oksv, other=0.0)
                    accv += gv_ * tl.load(wc + chv * K + j, mask=okdv, other=0.0)[None, :]
                tl.store(
                    out + (out_row_base + t[:, None]) * CH + chv[None, :],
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
    def _sides_p2(
        k,
        q,
        u,
        decay,
        s0,
        gr,
        rsq_vh,
        T,
        S0_REP,
        HV: tl.constexpr,
        REP: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        INIT: tl.constexpr,
    ):
        i_bh, i_k = tl.program_id(0), tl.program_id(1)
        b, h = (i_bh // HV).to(tl.int64), i_bh % HV
        HK: tl.constexpr = HV // REP
        hk = h // REP
        c = i_k * BK + tl.arange(0, BK)
        j = tl.arange(0, BV)
        mc, mj = c < DK, j < DV
        if INIT:
            b0 = b // S0_REP
            at0 = ((b0 * HV + h) * DK + c[:, None]) * DV + j[None, :]
            S = tl.load(s0 + at0, mask=mc[:, None] & mj[None, :], other=0.0)
        else:
            S = tl.zeros([BK, BV], dtype=tl.float32)
        for t in range(T):
            kq, hv = (b * T + t) * HK + hk, (b * T + t) * HV + h
            kk = tl.load(k + kq * DK + c, mask=mc, other=0.0)
            uu = tl.load(u + hv * DV + j, mask=mj, other=0.0)
            S = S * tl.load(decay + hv) + kk[:, None] * uu[None, :]
            qq = tl.load(q + kq * DK + c, mask=mc, other=0.0)
            x = S * tl.load(gr + hv * DV + j, mask=mj, other=0.0)[None, :]
            tl.store(rsq_vh + hv * DK + c, qq * qq * tl.sum(x * x, 1), mask=mc)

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
            dm = od < D
            ys = tl.load(y + (pairs[:, None] * B + j) * D + od[None, :], mask=on[:, None] & dm[None, :], other=0.0)
            tl.store(out + (j * N + n) * D + od, tl.sum(ys.to(tl.float32) * ws[:, None], 0), mask=dm)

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
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        i_n = tl.program_id(1).to(tl.int64)
        e = tl.load(tile_e + t).to(tl.int64)
        if e < 0:
            return
        r = tl.load(tile_r0 + t).to(tl.int64) + tl.arange(0, BM).to(tl.int64)
        okm = r < tl.load(rend + e).to(tl.int64)
        p, j = r // B, r % B
        pos_p = tl.load(pos + p, mask=okm, other=0).to(tl.int64)
        a_row = x + j * sxb + pos_p * sxn
        on = i_n * BN + tl.arange(0, BN).to(tl.int64)
        okn = on < I
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        if JVP:
            acc_u = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, D, BK):
            ok_ = (k0 + tl.arange(0, BK)).to(tl.int64)
            okk = ok_ < D
            a = tl.load(a_row[:, None] + ok_[None, :], mask=okm[:, None] & okk[None, :], other=0.0)
            if JVP:
                wg = tl.load(
                    w + e * swe + on[None, :] * swr + ok_[:, None] * swc,
                    mask=okk[:, None] & okn[None, :],
                    other=0.0,
                )
                wu = tl.load(
                    w + e * swe + (I + on)[None, :] * swr + ok_[:, None] * swc,
                    mask=okk[:, None] & okn[None, :],
                    other=0.0,
                )
                if IS_FP32:
                    acc = tl.dot(a, wg, acc, input_precision="ieee")
                    acc_u = tl.dot(a, wu, acc_u, input_precision="ieee")
                else:
                    acc = tl.dot(a, wg, acc)
                    acc_u = tl.dot(a, wu, acc_u)
            else:
                wd = tl.load(
                    w + e * swe + ok_[:, None] * swr + on[None, :] * swc,
                    mask=okk[:, None] & okn[None, :],
                    other=0.0,
                )
                if IS_FP32:
                    acc = tl.dot(a, wd, acc, input_precision="ieee")
                else:
                    acc = tl.dot(a, wd, acc)
        f = p[:, None] * I + on[None, :]
        okmn = okm[:, None] & okn[None, :]
        g_ = tl.load(cg + f, mask=okmn, other=0.0).to(tl.float32)
        u_ = tl.load(cu + f, mask=okmn, other=0.0).to(tl.float32)
        if JVP:
            tl.store(h + r[:, None] * I + on[None, :], (g_ * acc + u_ * acc_u).to(h.dtype.element_ty), mask=okmn)
        else:
            tl.store(h + r[:, None] * (2 * I) + on[None, :], (g_ * acc).to(h.dtype.element_ty), mask=okmn)
            tl.store(h + r[:, None] * (2 * I) + I + on[None, :], (u_ * acc).to(h.dtype.element_ty), mask=okmn)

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
            tl.store(out_ptr + (of[:, None] * N + r64) * D + od[None, :], val.to(out_ptr.dtype.element_ty), mask=mask)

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
        if SPLIT:
            po = tl.arange(0, BP)
            for p0 in range(p_start, p_end, BP):
                p = (p0 + po).to(tl.int64)
                mask = (p[:, None] < p_end) & cm[None, :]
                xv = tl.load(x_ptr + p[:, None] * N + col[None, :], mask=mask, other=0.0)
                xf = xv.to(tl.float32)
                s += tl.sum(xf, 0)
                sq += tl.sum(xf * xf, 0)
                valid_h = mask & (xf == xf)
                bits = xv.to(tl.uint16, bitcast=True).to(tl.int32)
                b = tl.load(bins_ptr + bits, mask=valid_h, other=0).to(tl.int64)
                valid_h = valid_h & (b >= 0)
                tl.atomic_add(cnt_ptr + b * N + col[None, :], 1, mask=valid_h)
            tl.atomic_add(sum_ptr + col, s, mask=cm)
            tl.atomic_add(sumsq_ptr + col, sq, mask=cm)
        else:
            for p_i in range(p_start, p_end):
                p64 = tl.full((), 0, tl.int64) + p_i
                xv = tl.load(x_ptr + p64 * N + col, mask=cm, other=0.0)
                xf = xv.to(tl.float32)
                s += xf
                sq += xf * xf
                valid_h = cm & (xf == xf)
                bits = xv.to(tl.uint16, bitcast=True).to(tl.int32)
                b = tl.load(bins_ptr + bits, mask=valid_h, other=0).to(tl.int64)
                valid_h = valid_h & (b >= 0)
                c_off = b * N + col
                tl.store(cnt_ptr + c_off, tl.load(cnt_ptr + c_off, mask=valid_h, other=0) + 1, mask=valid_h)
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
        n_edges: tl.constexpr = NB - 1
        if SPLIT:
            po = tl.arange(0, BP)
            for p0 in range(p_start, p_end, BP):
                p = (p0 + po).to(tl.int64)
                mask = (p[:, None] < p_end) & cm[None, :]
                xf = tl.load(x_ptr + p[:, None] * N + col[None, :], mask=mask, other=0.0).to(tl.float32)
                s += tl.sum(xf, 0)
                sq += tl.sum(xf * xf, 0)
                is_nan = xf != xf
                valid_h = mask & (~is_nan)
                ax = tl.where(is_nan, 0.0, tl.abs(xf))
                est = tl.ceil(tl.log2(tl.maximum(ax, 1e-30)) * 4.0 + OFFSET)
                b = tl.minimum(tl.maximum(est, 1.0), float(n_edges)).to(tl.int32)
                e_hi = tl.load(edges_ptr + b, mask=valid_h & (b < n_edges), other=float("inf"))
                b = tl.where((b < n_edges) & (ax > e_hi), b + 1, b)
                e_lo = tl.load(edges_ptr + b - 1, mask=valid_h & (b > 1), other=0.0)
                b = tl.where((b > 1) & (ax <= e_lo), b - 1, b)
                b = tl.where(ax == 0.0, 0, b)
                if SIGNED:
                    b = tl.where(xf < 0.0, b + NB, b)
                tl.atomic_add(cnt_ptr + b.to(tl.int64) * N + col[None, :], 1, mask=valid_h)
            tl.atomic_add(sum_ptr + col, s, mask=cm)
            tl.atomic_add(sumsq_ptr + col, sq, mask=cm)
        else:
            for p_i in range(p_start, p_end):
                p64 = tl.full((), 0, tl.int64) + p_i
                xf = tl.load(x_ptr + p64 * N + col, mask=cm, other=0.0).to(tl.float32)
                s += xf
                sq += xf * xf
                is_nan = xf != xf
                valid_h = cm & (~is_nan)
                ax = tl.where(is_nan, 0.0, tl.abs(xf))
                est = tl.ceil(tl.log2(tl.maximum(ax, 1e-30)) * 4.0 + OFFSET)
                b = tl.minimum(tl.maximum(est, 1.0), float(n_edges)).to(tl.int32)
                e_hi = tl.load(edges_ptr + b, mask=valid_h & (b < n_edges), other=float("inf"))
                b = tl.where((b < n_edges) & (ax > e_hi), b + 1, b)
                e_lo = tl.load(edges_ptr + b - 1, mask=valid_h & (b > 1), other=0.0)
                b = tl.where((b > 1) & (ax <= e_lo), b - 1, b)
                b = tl.where(ax == 0.0, 0, b)
                if SIGNED:
                    b = tl.where(xf < 0.0, b + NB, b)
                c_off = b.to(tl.int64) * N + col
                tl.store(cnt_ptr + c_off, tl.load(cnt_ptr + c_off, mask=valid_h, other=0) + 1, mask=valid_h)
            tl.store(sum_ptr + col, tl.load(sum_ptr + col, mask=cm) + s, mask=cm)
            tl.store(sumsq_ptr + col, tl.load(sumsq_ptr + col, mask=cm) + sq, mask=cm)

    @triton.jit
    def _looks_quad_kernel(
        sr0_ptr,
        gv0_ptr,
        pb_ptr,
        mask_ptr,
        nodes_ptr,
        weights_ptr,
        abar_ptr,
        gs_ptr,
        K_cnt,
        G_cnt,
        T,
        M_nodes,
        sw,
        softcap,
        pb_sb,
        pb_sk,
        pb_sg,
        pb_st,
        m_sb,
        m_sk,
        m_sg,
        m_st,
        NEED_V: tl.constexpr,
        NEED_QK: tl.constexpr,
        HAS_PB: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_CAP: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        t = row % T
        tmp = row // T
        gi = tmp % G_cnt
        tmp = tmp // G_cnt
        ki = tmp % K_cnt
        bi = tmp // K_cnt

        s = tl.arange(0, BLOCK_S).to(tl.int64)
        in_t = s < T
        row_base = row * T

        if HAS_MASK:
            m_base = bi * m_sb + ki * m_sk + gi * m_sg + t * m_st
            m_val = tl.load(mask_ptr + m_base + s, mask=in_t, other=float("-inf")).to(tl.float32)
            valid = in_t
        else:
            valid = in_t
            if CAUSAL:
                valid = valid & (s <= t)
            if sw > 0:
                valid = valid & (s > t - sw)
            m_val = tl.where(valid, 0.0, float("-inf"))

        sr = tl.load(sr0_ptr + row_base + s, mask=valid, other=0.0).to(tl.float32)
        if NEED_QK:
            gv = tl.load(gv0_ptr + row_base + s, mask=valid, other=0.0).to(tl.float32)
        else:
            gv = tl.zeros([BLOCK_S], dtype=tl.float32)

        if HAS_PB:
            pb_base = bi * pb_sb + ki * pb_sk + gi * pb_sg + t * pb_st
            pb_val = tl.load(pb_ptr + pb_base + s, mask=valid, other=0.0).to(tl.float32)
            off = pb_val + m_val
        else:
            off = m_val

        ab = tl.zeros([BLOCK_S], dtype=tl.float32)
        gs = tl.zeros([BLOCK_S], dtype=tl.float32)
        inv_cap = 1.0 / softcap if HAS_CAP else 0.0

        for n in range(M_nodes):
            alpha = tl.load(nodes_ptr + n).to(tl.float32)
            wn = tl.load(weights_ptr + n).to(tl.float32)
            a2 = alpha * alpha
            s_a = a2 * sr
            if HAS_CAP:
                x_cap = s_a * inv_cap
                e2 = tl.exp(-2.0 * tl.abs(x_cap))
                th = tl.where(x_cap >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
                se = softcap * th + off
                dsf = 1.0 - th * th
            else:
                se = s_a + off
                dsf = 1.0
            se = tl.where(valid, se, float("-inf"))
            row_max = tl.max(se, axis=0)
            ex = tl.where(valid, tl.exp(se - row_max), 0.0)
            inv_sum = 1.0 / tl.sum(ex, axis=0)
            A = ex * inv_sum
            if NEED_V:
                ab += wn * A
            if NEED_QK:
                dot_mean = tl.sum(A * gv, axis=0)
                gs += (wn * a2) * A * (gv - dot_mean) * dsf

        if NEED_V:
            tl.store(abar_ptr + row_base + s, tl.where(valid, ab, 0.0), mask=in_t)
        if NEED_QK:
            tl.store(gs_ptr + row_base + s, tl.where(valid, gs, 0.0), mask=in_t)

    @triton.jit
    def _looks_quad_tiled_kernel(
        sr0_ptr,
        gv0_ptr,
        pb_ptr,
        mask_ptr,
        nodes_ptr,
        weights_ptr,
        abar_ptr,
        gs_ptr,
        K_cnt,
        G_cnt,
        T,
        M_nodes,
        sw,
        softcap,
        pb_sb,
        pb_sk,
        pb_sg,
        pb_st,
        m_sb,
        m_sk,
        m_sg,
        m_st,
        NEED_V: tl.constexpr,
        NEED_QK: tl.constexpr,
        HAS_PB: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_CAP: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        t = row % T
        tmp = row // T
        gi = tmp % G_cnt
        tmp = tmp // G_cnt
        ki = tmp % K_cnt
        bi = tmp // K_cnt
        row_base = row * T
        t32 = t.to(tl.int32)

        if HAS_MASK:
            s_start = tl.full((), 0, tl.int32)
            s_end = tl.full((), 0, tl.int32) + T
            m_base = bi * m_sb + ki * m_sk + gi * m_sg + t * m_st
        else:
            s_start = tl.where(sw > 0, tl.maximum(t32 - sw + 1, 0), tl.full((), 0, tl.int32))
            s_end = (t32 + 1) if CAUSAL else (tl.full((), 0, tl.int32) + T)
            m_base = tl.full((), 0, tl.int64)

        if HAS_PB:
            pb_base = bi * pb_sb + ki * pb_sk + gi * pb_sg + t * pb_st
        else:
            pb_base = tl.full((), 0, tl.int64)

        so = tl.arange(0, BLOCK_S).to(tl.int64)
        zero_s = tl.zeros([BLOCK_S], dtype=tl.float32)

        if s_start >= s_end:
            for s0 in range(0, T, BLOCK_S):
                s = s0 + so
                in_t = s < T
                if NEED_V:
                    tl.store(abar_ptr + row_base + s, zero_s, mask=in_t)
                if NEED_QK:
                    tl.store(gs_ptr + row_base + s, zero_s, mask=in_t)
            return

        for s0 in range(0, s_start, BLOCK_S):
            s = s0 + so
            zm = s < s_start
            if NEED_V:
                tl.store(abar_ptr + row_base + s, zero_s, mask=zm)
            if NEED_QK:
                tl.store(gs_ptr + row_base + s, zero_s, mask=zm)
        for s0 in range(s_end, T, BLOCK_S):
            s = s0 + so
            zm = s < T
            if NEED_V:
                tl.store(abar_ptr + row_base + s, zero_s, mask=zm)
            if NEED_QK:
                tl.store(gs_ptr + row_base + s, zero_s, mask=zm)

        inv_cap = 1.0 / softcap if HAS_CAP else 0.0
        no = tl.arange(0, BLOCK_M)

        for n0 in range(0, M_nodes, BLOCK_M):
            n = n0 + no
            n_mask = n < M_nodes
            alpha = tl.load(nodes_ptr + n, mask=n_mask, other=0.0).to(tl.float32)
            wn = tl.load(weights_ptr + n, mask=n_mask, other=0.0).to(tl.float32)
            a2 = alpha * alpha

            m_acc = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
            l_acc = tl.zeros([BLOCK_M], dtype=tl.float32)
            d_acc = tl.zeros([BLOCK_M], dtype=tl.float32)

            # Phase 1: online-softmax merge across tiles of s
            for s0 in range(s_start, s_end, BLOCK_S):
                s = s0 + so
                valid_s = s < s_end
                sr = tl.load(sr0_ptr + row_base + s, mask=valid_s, other=0.0).to(tl.float32)
                if NEED_QK:
                    gv = tl.load(gv0_ptr + row_base + s, mask=valid_s, other=0.0).to(tl.float32)
                else:
                    gv = zero_s
                if HAS_MASK:
                    m_val = tl.load(mask_ptr + m_base + s, mask=valid_s, other=float("-inf")).to(tl.float32)
                else:
                    m_val = tl.where(valid_s, 0.0, float("-inf"))
                if HAS_PB:
                    pb_val = tl.load(pb_ptr + pb_base + s, mask=valid_s, other=0.0).to(tl.float32)
                    off = pb_val + m_val
                else:
                    off = m_val

                s_a = a2[:, None] * sr[None, :]
                if HAS_CAP:
                    x_cap = s_a * inv_cap
                    e2 = tl.exp(-2.0 * tl.abs(x_cap))
                    th = tl.where(x_cap >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
                    se = softcap * th + off[None, :]
                else:
                    se = s_a + off[None, :]
                se = tl.where(valid_s[None, :], se, float("-inf"))

                tile_max = tl.max(se, axis=1)
                has_fin = tile_max > float("-inf")
                m_new = tl.maximum(m_acc, tile_max)
                sc_old = tl.where(has_fin & (m_acc > float("-inf")), tl.exp(m_acc - m_new), tl.where(has_fin, 0.0, 1.0))
                ex = tl.where(has_fin[:, None] & valid_s[None, :], tl.exp(se - m_new[:, None]), 0.0)
                l_acc = l_acc * sc_old + tl.sum(ex, axis=1)
                if NEED_QK:
                    d_acc = d_acc * sc_old + tl.sum(ex * gv[None, :], axis=1)
                m_acc = m_new

            inv_l = tl.where(n_mask & (l_acc > 0.0), 1.0 / l_acc, 0.0)
            dot_mean = d_acc * inv_l

            # Phase 2: recompute A with finalized (m, inv_l, dot_mean) and write once per tile
            for s0 in range(s_start, s_end, BLOCK_S):
                s = s0 + so
                valid_s = s < s_end
                sr = tl.load(sr0_ptr + row_base + s, mask=valid_s, other=0.0).to(tl.float32)
                if NEED_QK:
                    gv = tl.load(gv0_ptr + row_base + s, mask=valid_s, other=0.0).to(tl.float32)
                else:
                    gv = zero_s
                if HAS_MASK:
                    m_val = tl.load(mask_ptr + m_base + s, mask=valid_s, other=float("-inf")).to(tl.float32)
                else:
                    m_val = tl.where(valid_s, 0.0, float("-inf"))
                if HAS_PB:
                    pb_val = tl.load(pb_ptr + pb_base + s, mask=valid_s, other=0.0).to(tl.float32)
                    off = pb_val + m_val
                else:
                    off = m_val

                s_a = a2[:, None] * sr[None, :]
                if HAS_CAP:
                    x_cap = s_a * inv_cap
                    e2 = tl.exp(-2.0 * tl.abs(x_cap))
                    th = tl.where(x_cap >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
                    se = softcap * th + off[None, :]
                    dsf = 1.0 - th * th
                else:
                    se = s_a + off[None, :]
                    dsf = 1.0
                se = tl.where(valid_s[None, :], se, float("-inf"))
                A = tl.where(n_mask[:, None] & valid_s[None, :], tl.exp(se - m_acc[:, None]) * inv_l[:, None], 0.0)
                if NEED_V:
                    ab_t = tl.sum(wn[:, None] * A, axis=0)
                    if n0 > 0:
                        ab_t = ab_t + tl.load(abar_ptr + row_base + s, mask=valid_s, other=0.0).to(tl.float32)
                    tl.store(abar_ptr + row_base + s, ab_t, mask=valid_s)
                if NEED_QK:
                    gs_t = tl.sum((wn * a2)[:, None] * A * (gv[None, :] - dot_mean[:, None]) * dsf, axis=0)
                    if n0 > 0:
                        gs_t = gs_t + tl.load(gs_ptr + row_base + s, mask=valid_s, other=0.0).to(tl.float32)
                    tl.store(gs_ptr + row_base + s, gs_t, mask=valid_s)

    @triton.jit
    def _attn_softmax_jvp_kernel(
        ds1_ptr,
        ds2_ptr,
        p_ptr,
        sf_ptr,
        out_ptr,
        kc,
        gn,
        tp,
        n_doc,
        s0,
        sf_scalar,
        HAS_SF: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q = row % gn
        tmp = row // gn
        k = tmp % kc
        h = tmp // kc

        s = tl.arange(0, BLOCK_S).to(tl.int64)
        in_t = s < tp
        hq = h * gn + q
        ds1_base = row * tp
        p_base = hq * tp
        ds2_base = (hq * kc + k) * n_doc

        v = tl.load(ds1_ptr + ds1_base + s, mask=in_t, other=0.0).to(tl.float32)
        in_k = (s >= s0) & (s < s0 + n_doc)
        v2 = tl.load(ds2_ptr + ds2_base + (s - s0), mask=in_k, other=0.0).to(tl.float32)
        v = v + v2
        if HAS_SF:
            sfv = tl.load(sf_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
        else:
            sfv = sf_scalar
        p_el = tl.load(p_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
        prod = v * sfv * p_el
        row_sum = tl.sum(tl.where(in_t, prod, 0.0), axis=0)
        dp = prod - p_el * row_sum
        tl.store(out_ptr + ds1_base + s, dp.to(out_ptr.dtype.element_ty), mask=in_t)

    @triton.jit
    def _attn_softmax_jvp_stream_kernel(
        ds1_ptr,
        ds2_ptr,
        p_ptr,
        sf_ptr,
        out_ptr,
        kc,
        gn,
        tp,
        n_doc,
        s0,
        sf_scalar,
        HAS_SF: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q = row % gn
        tmp = row // gn
        k = tmp % kc
        h = tmp // kc

        so = tl.arange(0, BLOCK_S).to(tl.int64)
        hq = h * gn + q
        ds1_base = row * tp
        p_base = hq * tp
        ds2_base = (hq * kc + k) * n_doc

        row_sum = tl.full((), 0.0, tl.float32)
        for col0 in range(0, tp, BLOCK_S):
            s = col0 + so
            in_t = s < tp
            v = tl.load(ds1_ptr + ds1_base + s, mask=in_t, other=0.0).to(tl.float32)
            in_k = (s >= s0) & (s < s0 + n_doc)
            v = v + tl.load(ds2_ptr + ds2_base + (s - s0), mask=in_k, other=0.0).to(tl.float32)
            sfv = tl.load(sf_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32) if HAS_SF else sf_scalar
            p_el = tl.load(p_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
            row_sum += tl.sum(tl.where(in_t, v * sfv * p_el, 0.0), axis=0)

        for col0 in range(0, tp, BLOCK_S):
            s = col0 + so
            in_t = s < tp
            v = tl.load(ds1_ptr + ds1_base + s, mask=in_t, other=0.0).to(tl.float32)
            in_k = (s >= s0) & (s < s0 + n_doc)
            v = v + tl.load(ds2_ptr + ds2_base + (s - s0), mask=in_k, other=0.0).to(tl.float32)
            sfv = tl.load(sf_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32) if HAS_SF else sf_scalar
            p_el = tl.load(p_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
            dp = p_el * (v * sfv - row_sum)
            tl.store(out_ptr + ds1_base + s, dp.to(out_ptr.dtype.element_ty), mask=in_t)

    @triton.jit
    def _attn_softmax_vjp_kernel(
        gp_ptr,
        p_ptr,
        sf_ptr,
        out_ptr,
        kc,
        gn,
        tp,
        sf_scalar,
        HAS_SF: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q = row % gn
        h = row // (kc * gn)

        s = tl.arange(0, BLOCK_S).to(tl.int64)
        in_t = s < tp
        gp_base = row * tp
        p_base = (h * gn + q) * tp

        g = tl.load(gp_ptr + gp_base + s, mask=in_t, other=0.0).to(tl.float32)
        p_el = tl.load(p_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
        prod = g * p_el
        row_sum = tl.sum(tl.where(in_t, prod, 0.0), axis=0)
        if HAS_SF:
            sfv = tl.load(sf_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
        else:
            sfv = sf_scalar
        gs = (prod - p_el * row_sum) * sfv
        tl.store(out_ptr + gp_base + s, gs.to(out_ptr.dtype.element_ty), mask=in_t)

    @triton.jit
    def _attn_softmax_vjp_stream_kernel(
        gp_ptr,
        p_ptr,
        sf_ptr,
        out_ptr,
        kc,
        gn,
        tp,
        sf_scalar,
        HAS_SF: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q = row % gn
        h = row // (kc * gn)

        so = tl.arange(0, BLOCK_S).to(tl.int64)
        gp_base = row * tp
        p_base = (h * gn + q) * tp

        row_sum = tl.full((), 0.0, tl.float32)
        for col0 in range(0, tp, BLOCK_S):
            s = col0 + so
            in_t = s < tp
            g = tl.load(gp_ptr + gp_base + s, mask=in_t, other=0.0).to(tl.float32)
            p_el = tl.load(p_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
            row_sum += tl.sum(tl.where(in_t, g * p_el, 0.0), axis=0)

        for col0 in range(0, tp, BLOCK_S):
            s = col0 + so
            in_t = s < tp
            g = tl.load(gp_ptr + gp_base + s, mask=in_t, other=0.0).to(tl.float32)
            p_el = tl.load(p_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32)
            sfv = tl.load(sf_ptr + p_base + s, mask=in_t, other=0.0).to(tl.float32) if HAS_SF else sf_scalar
            gs = p_el * (g - row_sum) * sfv
            tl.store(out_ptr + gp_base + s, gs.to(out_ptr.dtype.element_ty), mask=in_t)


# ------------------------------------------------------------------ Python launch wrappers

@torch.library.custom_op("relp::cuda_unit_tril_inv", mutates_args=())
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


@unit_tril_inv.register_fake
def _unit_tril_inv_fake(L: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(L)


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
    if tail is not None and int(tail.shape[1]) != K - 1:
        raise ValueError(f"causal_conv1d_ntc requires tail.shape[1] == K - 1 ({K - 1}), got {int(tail.shape[1])}")
    out = torch.empty(B, T, C, device=xc.device, dtype=torch.float32)
    if B == 0 or T == 0 or C == 0:
        return out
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


@torch.library.custom_op("relp::cuda_delta_lw", mutates_args=())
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
    if B == 0 or T == 0 or hv == 0:
        return L, W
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


@delta_lw.register_fake
def _delta_lw_fake(
    qk_k: torch.Tensor,
    kk_k: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
    w_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, _, T, _ = qk_k.shape
    hv = gc.shape[1]
    return (
        qk_k.new_empty((B, hv, T, T), dtype=torch.float32),
        qk_k.new_empty((B, hv, T, T), dtype=qk_k.dtype if w_dtype is None else w_dtype),
    )


def _rows(x: torch.Tensor) -> torch.Tensor:
    """``x`` with unit stride along features (the kernels' loads assume it)."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _delta_cfg(
    name: str,
    dk: int,
    dv: int,
    device: torch.device | None = None,
) -> tuple[int, int, dict[str, int]]:
    BK, BV, nw, ns = DELTA_CFG[name]
    pk = 1 << (max(16, dk) - 1).bit_length()
    pv = 1 << (max(16, dv) - 1).bit_length()
    BK = max(16, min(BK, pk))
    BV = max(16, min(BV, pv))
    if (
        name == "vjp_r"
        and ns > 1
        and BK >= 128
        and BV >= 128
        and device is not None
        and device.type == "cuda"
    ):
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
    b_doc: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_triton()
    x = x.contiguous()
    wc, sc = wc.contiguous(), sc.contiguous()
    q0, rq0, k0, rk0 = q0.contiguous(), rq0.contiguous(), k0.contiguous(), rk0.contiguous()
    b, N_tot, CH = x.shape
    N_doc = N_tot // b_doc
    _, hk, DK = q0.shape
    oq = torch.empty(b, N_doc, b_doc * hk, DK, device=x.device, dtype=torch.float32)
    ok_ = torch.empty(b, N_doc, b_doc * hk, DK, device=x.device, dtype=torch.float32)
    ov = torch.empty(b, N_doc, b_doc * hv, dv, device=x.device, dtype=torch.float32)
    BT, nw, CB = CONV_CFG["in"]
    with torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext():
        _conv_in[(triton.cdiv(N_doc, BT), b_doc * (2 * hk + hv), triton.cdiv(b, CB))](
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
            N_doc,
            b_doc,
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
    b_doc: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, N_tot, _ = x.shape
    N_doc = N_tot // b_doc
    _, hk, dk = q0.shape
    return (
        x.new_empty(b, N_doc, b_doc * hk, dk, dtype=torch.float32),
        x.new_empty(b, N_doc, b_doc * hk, dk, dtype=torch.float32),
        x.new_empty(b, N_doc, b_doc * hv, dv, dtype=torch.float32),
    )


def delta_conv_in(m: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused CUDA convolution + SiLU identity rule + L2 norms for DeltaNet JVP."""
    b_doc = int(getattr(m, "batch_size", 1))
    hv = int(m.u.shape[0]) // b_doc
    return _delta_conv_in_op(x, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0, hv, int(m.u.shape[-1]), b_doc)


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
    b_doc: int = 1,
) -> torch.Tensor:
    _require_triton()
    gq, gk, gv = gq.contiguous(), gk.contiguous(), gv.contiguous()
    wc, sc = wc.contiguous(), sc.contiguous()
    q0, rq0, k0, rk0 = q0.contiguous(), rq0.contiguous(), k0.contiguous(), rk0.contiguous()
    b, N_doc, BHv, DV = gv.shape
    hv = BHv // b_doc
    _, hk, DK = q0.shape
    CH = 2 * hk * DK + hv * DV
    out = torch.empty(b, b_doc * N_doc, CH, device=gv.device, dtype=dtype)
    BT, nw, CB = CONV_CFG["out"]
    with torch.cuda.device(gv.device) if gv.is_cuda else contextlib.nullcontext():
        _conv_out[(triton.cdiv(N_doc, BT), b_doc * (2 * hk + hv), triton.cdiv(b, CB))](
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
            N_doc,
            b_doc,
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
    b_doc: int = 1,
) -> torch.Tensor:
    b, N_doc, BHv, dv = gv.shape
    hv = BHv // b_doc
    _, hk, dk = q0.shape
    return gv.new_empty(b, b_doc * N_doc, 2 * hk * dk + hv * dv, dtype=dtype)


def delta_conv_out(
    m: Any,
    gq: torch.Tensor,
    gk: torch.Tensor,
    gv: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Transpose of :func:`delta_conv_in` on CUDA."""
    b_doc = int(getattr(m, "batch_size", 1))
    return _delta_conv_out_op(gq, gk, gv, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0, dtype, b_doc)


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
    prec = _delta_prec()
    BK, BV, launch = _delta_cfg("jvp", DK, DV, dv.device)
    nv = triton.cdiv(DV, BV)
    out = torch.empty(b, N, hv, DV, device=dv.device, dtype=torch.float32)
    with torch.cuda.device(dv.device) if dv.is_cuda else contextlib.nullcontext():
        _jvp[(nv, b * hv)](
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
            b,
            HV=hv,
            REP=hv // dq.shape[2],
            NT=NT,
            C=C,
            DK=DK,
            DV=DV,
            BK=BK,
            BV=BV,
            PREC=prec,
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
    prec = _delta_prec()
    BK, BV, launch = _delta_cfg("vjp_r", DK, DV, go.device)
    nv = triton.cdiv(DV, BV)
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
            b,
            HV=hv,
            NT=NT,
            C=C,
            DK=DK,
            DV=DV,
            BK=BK,
            BV=BV,
            PREC=prec,
            **launch,
        )
    gks = gks_p[0] if nv == 1 else gks_p.sum(0)
    BK, BV, launch = _delta_cfg("vjp_k", DK, DV, go.device)
    nk = triton.cdiv(DK, BK)
    gq = torch.empty(b, N, hv, DK, device=go.device, dtype=torch.float32)
    gk = torch.empty(b, N, hv, DK, device=go.device, dtype=torch.float32)
    gcp = torch.empty(nk, b, N, hv, device=go.device, dtype=torch.float32)
    CB = VJPK_COPIES
    with torch.cuda.device(go.device) if go.is_cuda else contextlib.nullcontext():
        _vjp_k[(nk, NT, triton.cdiv(b, CB) * hv)](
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
            PREC=prec,
            **launch,
        )
    return gq, gk, gdv, gbp[0] if nv == 1 else gbp.sum(0), gcp[0] if nk == 1 else gcp.sum(0)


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
    use_p2 = DV <= 256
    u = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32) if (keep or use_p2) else o
    sT = torch.empty(B, HV, DK, DV, device=v.device, dtype=torch.float32) if final else o
    init = s0 is not None
    s0_c = s0.float().contiguous() if s0 is not None else o
    s0_rep = (B // s0_c.shape[0]) if init else 1
    grid = (B * HV, triton.cdiv(DV, BV))
    meta = dict(HV=HV, REP=HV // HK, DK=DK, DV=DV, BK=triton.next_power_of_2(DK), BV=BV, INIT=init, num_warps=nw)
    with torch.cuda.device(v.device) if v.is_cuda else contextlib.nullcontext():
        _sides[grid](
            k, q, v, beta, decay, s0_c, o, o, u, sT, o, T, s0_rep, READ=False, KEEP=(keep or use_p2), FINAL=final, **meta
        )
        gr = (gate * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).contiguous()
        if use_p2:
            bk_p2 = min(32, triton.next_power_of_2(DK))
            bv_full = triton.next_power_of_2(DV)
            rsq_vh = torch.empty(B, T, HV, DK, device=v.device, dtype=torch.float32)
            _sides_p2[(B * HV, triton.cdiv(DK, bk_p2))](
                k,
                q,
                u,
                decay,
                s0_c,
                gr,
                rsq_vh,
                T,
                s0_rep,
                HV=HV,
                REP=HV // HK,
                DK=DK,
                DV=DV,
                BK=bk_p2,
                BV=bv_full,
                INIT=init,
                num_warps=nw,
            )
            rsq = rsq_vh.view(B, T, HK, HV // HK, DK).sum(3)
        else:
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
    if N == 0 or b == 0 or D == 0:
        return out
    if K == 0:
        out.zero_()
        return out
    BD = min(1024, triton.next_power_of_2(D))
    with torch.cuda.device(y.device) if y.is_cuda else contextlib.nullcontext():
        _combine[(N, b)](
            y, inv, w, out, N, B=b, D=D, K=K, KP=triton.next_power_of_2(K), BD=BD, num_warps=4
        )
    return out


@moe_combine.register_fake
def _moe_combine_fake(inv: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return y.new_empty(y.shape[1], inv.shape[0], y.shape[2], dtype=torch.float32)


def _moe_tile_table(offs: torch.Tensor, M: int, b: int, BM: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    can_cache = (not torch.compiler.is_compiling()) and (not offs.is_inference())
    key = (offs._version, M, b, BM, offs.device) if can_cache else None
    if can_cache:
        cached = getattr(offs, "_moe_tile_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
    E = offs.shape[0]
    rend = offs.long() * b
    rstart = torch.cat((rend.new_zeros(1), rend[:-1]))
    nt = (rend - rstart + BM - 1) // BM
    cum = nt.cumsum(0)
    T = -(-M * b // BM) + E
    t = torch.arange(T, device=offs.device)
    te = torch.searchsorted(cum, t, right=True)
    ec = te.clamp(max=E - 1)
    tile_r0 = (rstart[ec] + (t - cum[ec] + nt[ec]) * BM).to(torch.int32)
    tile_e = torch.where(te < E, ec, -1).to(torch.int32)
    res = (tile_e, tile_r0, rend.to(torch.int32), T)
    if can_cache:
        setattr(offs, "_moe_tile_cache", (key, res))
    return res


def _moe_cfg(
    jvp: bool,
    I: int,
    D: int,
    elem_bytes: int,
    device: torch.device,
) -> tuple[int, int, int, int, int]:
    """Select ``(BM, BN, BK, num_warps, num_stages)`` for ``_moe_up`` within GPU shared-memory limits."""
    BM, BN, BK, nw, ns = MOE_CFG["jvp" if jvp else "vjp"]
    BN = min(BN, 1 << max(0, I - 1).bit_length())
    BK = min(BK, 1 << max(0, D - 1).bit_length())
    if device.type != "cuda":
        return BM, BN, BK, nw, ns
    props = torch.cuda.get_device_properties(device)
    max_smem = int(getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block))
    limit = max(16384, max_smem - 8192)
    w_tiles = 2 if jvp else 1

    def _est_smem(bm: int, bn: int, bk: int, stages: int) -> int:
        return (bm * bk + w_tiles * bk * bn) * elem_bytes * stages

    while _est_smem(BM, BN, BK, ns) > limit:
        if ns > 2:
            ns -= 1
        elif BN > 128:
            BN //= 2
        elif BK > 32:
            BK //= 2
        elif BM > 32:
            BM //= 2
        elif BN > 32:
            BN //= 2
        elif ns > 1:
            ns = 1
        elif BK > 16:
            BK //= 2
        elif BM > 16:
            BM //= 2
        else:
            break
    return BM, BN, BK, nw, ns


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
    BM, BN, BK, nw, ns = _moe_cfg(jvp, I, D, int(x.element_size()), x.device)
    tile_e, tile_r0, rend_i32, T = _moe_tile_table(offs, M, b, BM)
    h = torch.empty(M * b, I if jvp else 2 * I, device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext():
        _moe_up[(T, triton.cdiv(I, BN))](
            x,
            w,
            tile_e,
            tile_r0,
            rend_i32,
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
            IS_FP32=(x.dtype == torch.float32),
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
    """Coalesced CUDA kernel building ``[F, n*D]`` bf16/fp16 for dense MLP row contraction."""
    _require_triton()
    wg_c = wg.contiguous()
    wu_c = wg_c if wu is None else wu.contiguous()
    cg_c = cg.contiguous()
    cu_c = cg_c if cu is None else cu.contiguous()
    n, (F, D) = cg_c.shape[0], wg_c.shape
    out = torch.empty(F, n * D, device=wg_c.device, dtype=wg_c.dtype)
    if F == 0 or n == 0 or D == 0:
        return out
    if n2_a is None:
        n2_c = cg_c
    elif n2_a.shape[-1] == 1:
        n2_c = n2_a.expand(n, D).contiguous()
    else:
        n2_c = n2_a.contiguous()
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
            HAS_U=(wu is not None and cu is not None),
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
    return wg.new_empty(wg.shape[0], cg.shape[0] * wg.shape[1], dtype=wg.dtype)


def sr_fp8(
    x: torch.Tensor,
    seed: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased stochastic rounding of ``x`` to ``float8_e4m3fn`` with per-tensor scale."""
    _require_triton()
    seed.add_(1)
    xc = x.contiguous()
    y = torch.empty(xc.shape, device=xc.device, dtype=torch.float8_e4m3fn)
    if xc.numel() == 0:
        s = torch.tensor(1e-12 / 448.0, device=xc.device, dtype=torch.float32) if scale is None else scale
        return y, s
    s = (xc.abs().amax().float().clamp_min(1e-12) / 448.0) if scale is None else scale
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
    if D % 16 != 0 or F % 16 != 0 or wd_c.shape[0] % 16 != 0:
        raise ValueError(
            f"contract_fp8_sr requires d_out, D, and F divisible by 16, got d_out={wd_c.shape[0]}, D={D}, F={F}"
        )
    if n == 0 or F == 0 or D == 0:
        out = wd_c.new_zeros((n, wd_c.shape[0], D))
        return out if post2_a is None else out * post2_a[:, :, None]
    wg_m = wg_c.abs().amax(1).float() if w_max is None else w_max[0]
    bound = cg_c.abs().float() * wg_m
    if wu_c is not None and cu_c is not None:
        wu_m = wu_c.abs().amax(1).float() if (w_max is None or w_max[1] is None) else w_max[1]
        bound = bound + cu_c.abs().float() * wu_m
    s_row = bound.amax()
    if n2_c is not None:
        s_row = s_row * n2_c.abs().amax().float()
    s_row = s_row.clamp_min(1e-12) / 448.0
    w8, sw = sr_fp8(wd_c, seed) if wd8 is None else wd8
    scaled_mm: Any = getattr(torch, "_scaled_mm")
    has_u = wu_c is not None and cu_c is not None
    row_bytes = max(1, n * D)
    raw_step = max(64, (256 * 1024 * 1024) // row_bytes)
    f_step = F if raw_step >= F else max(64, (raw_step // 64) * 64)
    BD, BF = 64, 64
    if f_step >= F:
        seed.add_(1)
        rows8 = torch.empty(n * D, F, device=wd_c.device, dtype=torch.float8_e4m3fn)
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
                HAS_U=has_u,
                HAS_N2=(n2_c is not None),
                seed_ptr=seed,
                BF=BF,
                BD=BD,
                num_warps=8,
            )
        M = scaled_mm(w8, rows8.T, scale_a=sw, scale_b=s_row, out_dtype=wd_c.dtype, use_fast_accum=False)
    else:
        M_acc: torch.Tensor | None = None
        for f0 in range(0, F, f_step):
            f1 = min(f0 + f_step, F)
            fc = f1 - f0
            seed.add_(1)
            rows8 = torch.empty(n * D, fc, device=wd_c.device, dtype=torch.float8_e4m3fn)
            wg_s = wg_c[f0:f1].contiguous()
            wu_s = wg_s if wu_c is None else wu_c[f0:f1].contiguous()
            cg_s = cg_c[:, f0:f1].contiguous()
            cu_s = cg_s if cu_c is None else cu_c[:, f0:f1].contiguous()
            with torch.cuda.device(wd_c.device) if wd_c.is_cuda else contextlib.nullcontext():
                _build_rows_fp8_sr[(triton.cdiv(D, BD), triton.cdiv(fc, BF))](
                    wg_s,
                    wu_s,
                    cg_s,
                    cu_s,
                    cg_s if n2_c is None else n2_c,
                    rows8,
                    1.0 / s_row,
                    fc,
                    n,
                    D,
                    HAS_U=has_u,
                    HAS_N2=(n2_c is not None),
                    seed_ptr=seed,
                    BF=BF,
                    BD=BD,
                    num_warps=8,
                )
            prod = scaled_mm(
                w8[:, f0:f1].contiguous(),
                rows8.T,
                scale_a=sw,
                scale_b=s_row,
                out_dtype=torch.float32,
                use_fast_accum=False,
            )
            M_acc = prod if M_acc is None else M_acc.add_(prod)
        assert M_acc is not None
        M = M_acc.to(wd_c.dtype)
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


def _broadcast_5d_strides(t: torch.Tensor | None) -> tuple[torch.Tensor | None, int, int, int, int]:
    if t is None:
        return None, 0, 0, 0, 0
    tc = t.float().contiguous()
    sb = int(tc.stride(0)) if tc.shape[0] > 1 else 0
    sk = int(tc.stride(1)) if tc.shape[1] > 1 else 0
    sg = int(tc.stride(2)) if tc.shape[2] > 1 else 0
    st = int(tc.stride(3)) if tc.shape[3] > 1 else 0
    return tc, sb, sk, sg, st


def looks_softmax_quad(
    sr0: torch.Tensor,
    gv0: torch.Tensor | None,
    pb: torch.Tensor | None,
    mask: torch.Tensor | None,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    *,
    logit_softcap: float | None = None,
    causal: bool = False,
    sliding_window: int | None = None,
    need_v: bool = True,
    need_qk: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fused CUDA Triton row-wise Gauss-Legendre quadrature reduction for ``_LooksSoftmaxFn.backward``."""
    _require_triton()
    sr0_c = sr0.float().contiguous()
    B, K_cnt, G_cnt, T, _ = sr0_c.shape
    a_bar = torch.empty_like(sr0_c) if need_v else None
    g_s = torch.empty_like(sr0_c) if need_qk else None
    R = B * K_cnt * G_cnt * T
    if R == 0 or T == 0 or (not need_v and not need_qk):
        return a_bar, g_s
    gv0_c = sr0_c if gv0 is None else gv0.float().contiguous()
    pb_c, pb_sb, pb_sk, pb_sg, pb_st = _broadcast_5d_strides(pb)
    m_c, m_sb, m_sk, m_sg, m_st = _broadcast_5d_strides(mask)
    pb_buf = sr0_c if pb_c is None else pb_c
    m_buf = sr0_c if m_c is None else m_c
    ab_buf = sr0_c if a_bar is None else a_bar
    gs_buf = sr0_c if g_s is None else g_s
    sw = 0 if sliding_window is None else int(sliding_window)
    cap_val = 1.0 if logit_softcap is None else float(logit_softcap)
    m_nodes = int(nodes.numel())
    nodes_c = nodes.float().contiguous()
    weights_c = weights.float().contiguous()
    with torch.cuda.device(sr0_c.device) if sr0_c.is_cuda else contextlib.nullcontext():
        if T <= 2048:
            block_s = max(16, int(triton.next_power_of_2(T)))
            nw = 4 if block_s <= 512 else 8
            _looks_quad_kernel[(R,)](
                sr0_c,
                gv0_c,
                pb_buf,
                m_buf,
                nodes_c,
                weights_c,
                ab_buf,
                gs_buf,
                K_cnt,
                G_cnt,
                T,
                m_nodes,
                sw,
                cap_val,
                pb_sb,
                pb_sk,
                pb_sg,
                pb_st,
                m_sb,
                m_sk,
                m_sg,
                m_st,
                NEED_V=need_v,
                NEED_QK=need_qk,
                HAS_PB=(pb_c is not None),
                HAS_MASK=(m_c is not None),
                HAS_CAP=(logit_softcap is not None),
                CAUSAL=causal,
                BLOCK_S=block_s,
                num_warps=nw,
            )
        else:
            block_m = min(64, max(16, int(triton.next_power_of_2(m_nodes))))
            _looks_quad_tiled_kernel[(R,)](
                sr0_c,
                gv0_c,
                pb_buf,
                m_buf,
                nodes_c,
                weights_c,
                ab_buf,
                gs_buf,
                K_cnt,
                G_cnt,
                T,
                m_nodes,
                sw,
                cap_val,
                pb_sb,
                pb_sk,
                pb_sg,
                pb_st,
                m_sb,
                m_sk,
                m_sg,
                m_st,
                NEED_V=need_v,
                NEED_QK=need_qk,
                HAS_PB=(pb_c is not None),
                HAS_MASK=(m_c is not None),
                HAS_CAP=(logit_softcap is not None),
                CAUSAL=causal,
                BLOCK_M=block_m,
                BLOCK_S=64,
                num_warps=8,
            )
    return a_bar, g_s


@torch.library.custom_op("relp::cuda_attn_softmax_jvp", mutates_args=())
def attn_softmax_jvp(
    ds1: torch.Tensor,
    ds2: torch.Tensor,
    p: torch.Tensor,
    sf: torch.Tensor | None,
    sf_scalar: float,
    s0: int,
) -> torch.Tensor:
    """Fused CUDA Triton softmax-Jacobian JVP kernel reading native ``dt`` and reducing in FP32."""
    _require_triton()
    ds1_c = ds1.contiguous()
    ds2_c = ds2.contiguous()
    p_c = p.contiguous()
    sf_c = p_c if sf is None else sf.contiguous()
    hc, kc, gn, tp = (int(s) for s in ds1_c.shape)
    n_doc = int(ds2_c.shape[-1])
    out = torch.empty_like(ds1_c)
    R = hc * kc * gn
    if R == 0 or tp == 0:
        return out
    with torch.cuda.device(ds1_c.device) if ds1_c.is_cuda else contextlib.nullcontext():
        if tp <= 4096:
            block_s = max(32, int(triton.next_power_of_2(tp)))
            nw = 4 if block_s <= 1024 else 8
            _attn_softmax_jvp_kernel[(R,)](
                ds1_c,
                ds2_c,
                p_c,
                sf_c,
                out,
                kc,
                gn,
                tp,
                n_doc,
                int(s0),
                float(sf_scalar),
                HAS_SF=(sf is not None),
                BLOCK_S=block_s,
                num_warps=nw,
            )
        else:
            _attn_softmax_jvp_stream_kernel[(R,)](
                ds1_c,
                ds2_c,
                p_c,
                sf_c,
                out,
                kc,
                gn,
                tp,
                n_doc,
                int(s0),
                float(sf_scalar),
                HAS_SF=(sf is not None),
                BLOCK_S=1024,
                num_warps=8,
            )
    return out


@attn_softmax_jvp.register_fake
def _attn_softmax_jvp_fake(
    ds1: torch.Tensor,
    ds2: torch.Tensor,
    p: torch.Tensor,
    sf: torch.Tensor | None,
    sf_scalar: float,
    s0: int,
) -> torch.Tensor:
    return torch.empty_like(ds1)


@torch.library.custom_op("relp::cuda_attn_softmax_vjp", mutates_args=())
def attn_softmax_vjp(
    gp_in: torch.Tensor,
    p: torch.Tensor,
    sf: torch.Tensor | None,
    sf_scalar: float,
) -> torch.Tensor:
    """Fused CUDA Triton softmax-Jacobian VJP kernel reading native ``dt`` and reducing in FP32."""
    _require_triton()
    gp_c = gp_in.contiguous()
    p_c = p.contiguous()
    sf_c = p_c if sf is None else sf.contiguous()
    hc, kc, gn, tp = (int(s) for s in gp_c.shape)
    out = torch.empty_like(gp_c)
    R = hc * kc * gn
    if R == 0 or tp == 0:
        return out
    with torch.cuda.device(gp_c.device) if gp_c.is_cuda else contextlib.nullcontext():
        if tp <= 4096:
            block_s = max(32, int(triton.next_power_of_2(tp)))
            nw = 4 if block_s <= 1024 else 8
            _attn_softmax_vjp_kernel[(R,)](
                gp_c,
                p_c,
                sf_c,
                out,
                kc,
                gn,
                tp,
                float(sf_scalar),
                HAS_SF=(sf is not None),
                BLOCK_S=block_s,
                num_warps=nw,
            )
        else:
            _attn_softmax_vjp_stream_kernel[(R,)](
                gp_c,
                p_c,
                sf_c,
                out,
                kc,
                gn,
                tp,
                float(sf_scalar),
                HAS_SF=(sf is not None),
                BLOCK_S=1024,
                num_warps=8,
            )
    return out


@attn_softmax_vjp.register_fake
def _attn_softmax_vjp_fake(
    gp_in: torch.Tensor,
    p: torch.Tensor,
    sf: torch.Tensor | None,
    sf_scalar: float,
) -> torch.Tensor:
    return torch.empty_like(gp_in)


__all__ = [
    "HAS_TRITON",
    "apply_conv_triton",
    "attn_softmax_jvp",
    "attn_softmax_vjp",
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
    "looks_softmax_quad",
    "moe_combine",
    "moe_up",
    "scaled_linear_fp8",
    "sr_fp8",
    "sr_fp8_quant",
    "stats_and_hist",
    "supports",
    "unit_tril_inv",
]
