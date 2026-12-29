"""Metal kernels for Apple Silicon MPS (``torch.mps.compile_shader``):

- ``stats_and_hist``: fused one-pass column sum, sum-of-squares, and quarter-octave histogram;
- ``unit_tril_inv``: exact ``16 x 16`` diagonal-block inverse in threadgroup memory plus block
  doubling for DeltaNet mixing matrices;
- ``delta_lw``: fused builder of DeltaNet's ``L`` and ``W`` matrices;
- ``delta_sides``: two-pass Gated DeltaNet recurrence keeping state columns/rows in registers
  with zero atomics.

Shaders compile lazily on first use, so importing this module on non-MPS machines has zero cost.
"""

from __future__ import annotations

import functools
from typing import Any

import torch


def available() -> bool:
    """Whether MPS and ``torch.mps.compile_shader`` are available."""
    return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))


# ------------------------------------------------------------ fused activation statistics & histogram

_STATS_HIST_SRC = r"""
#include <metal_stdlib>
using namespace metal;

inline void atomic_add_f32(device float* ptr, float val) {
    device atomic_uint* a = (device atomic_uint*)ptr;
    uint old = atomic_load_explicit(a, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        a, &old, as_type<uint>(as_type<float>(old) + val),
        memory_order_relaxed, memory_order_relaxed)) {}
}

kernel void stats_hist_bf16(
    device const ushort* x        [[buffer(0)]],
    device const int*    bins     [[buffer(1)]],
    device float*        sum_out  [[buffer(2)]],
    device float*        sumsq    [[buffer(3)]],
    device int*          cnt_out  [[buffer(4)]],
    constant uint&       P        [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       p_chunk  [[buffer(7)]],
    constant uint&       use_atom [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint split = gid.y;
    if (col >= N) return;
    uint p0 = split * p_chunk;
    uint p1 = min(p0 + p_chunk, P);
    if (p0 >= p1) return;
    ulong uN = ulong(N);
    ulong ucol = ulong(col);
    float s = 0.0f;
    float s2 = 0.0f;
    if (use_atom != 0) {
        for (uint p = p0; p < p1; ++p) {
            ushort bits = x[ulong(p) * uN + ucol];
            float val = as_type<float>(uint(bits) << 16);
            s += val;
            s2 += val * val;
            if (!isnan(val)) {
                int b = bins[bits];
                if (b >= 0) {
                    atomic_fetch_add_explicit((device atomic_int*)&cnt_out[ulong(uint(b)) * uN + ucol], 1, memory_order_relaxed);
                }
            }
        }
        atomic_add_f32(&sum_out[ucol], s);
        atomic_add_f32(&sumsq[ucol], s2);
    } else {
        for (uint p = p0; p < p1; ++p) {
            ushort bits = x[ulong(p) * uN + ucol];
            float val = as_type<float>(uint(bits) << 16);
            s += val;
            s2 += val * val;
            if (!isnan(val)) {
                int b = bins[bits];
                if (b >= 0) {
                    cnt_out[ulong(uint(b)) * uN + ucol] += 1;
                }
            }
        }
        sum_out[ucol] += s;
        sumsq[ucol] += s2;
    }
}

inline int exact_bin(float xf, device const float* edges, uint n_edges, float offset, uint nb, bool is_signed) {
    float ax = fabs(xf);
    int b;
    if (ax == 0.0f) {
        b = 0;
    } else {
        float est = ceil(log2(max(ax, 1e-30f)) * 4.0f + offset);
        b = int(clamp(est, 1.0f, float(n_edges)));
        if (uint(b) < n_edges && ax > edges[b]) b += 1;
        if (b > 1 && ax <= edges[b - 1]) b -= 1;
    }
    if (is_signed && xf < 0.0f) b += int(nb);
    return b;
}

template <typename T>
inline void stats_hist_float_impl(
    device const T*      x,
    device const float*  edges,
    device float*        sum_out,
    device float*        sumsq,
    device int*          cnt_out,
    uint P, uint N, uint nb, float offset, uint p_chunk, uint flags,
    uint2 gid)
{
    uint col = gid.x;
    uint split = gid.y;
    if (col >= N) return;
    uint p0 = split * p_chunk;
    uint p1 = min(p0 + p_chunk, P);
    if (p0 >= p1) return;
    bool is_signed = (flags & 1u) != 0;
    bool use_atom  = (flags & 2u) != 0;
    uint n_edges = nb - 1;
    ulong uN = ulong(N);
    ulong ucol = ulong(col);
    float s = 0.0f;
    float s2 = 0.0f;
    if (use_atom) {
        for (uint p = p0; p < p1; ++p) {
            float xf = float(x[ulong(p) * uN + ucol]);
            s += xf;
            s2 += xf * xf;
            if (!isnan(xf)) {
                int b = exact_bin(xf, edges, n_edges, offset, nb, is_signed);
                atomic_fetch_add_explicit((device atomic_int*)&cnt_out[ulong(uint(b)) * uN + ucol], 1, memory_order_relaxed);
            }
        }
        atomic_add_f32(&sum_out[ucol], s);
        atomic_add_f32(&sumsq[ucol], s2);
    } else {
        for (uint p = p0; p < p1; ++p) {
            float xf = float(x[ulong(p) * uN + ucol]);
            s += xf;
            s2 += xf * xf;
            if (!isnan(xf)) {
                int b = exact_bin(xf, edges, n_edges, offset, nb, is_signed);
                cnt_out[ulong(uint(b)) * uN + ucol] += 1;
            }
        }
        sum_out[ucol] += s;
        sumsq[ucol] += s2;
    }
}

kernel void stats_hist_fp32(
    device const float*  x       [[buffer(0)]],
    device const float*  edges   [[buffer(1)]],
    device float*        sum_out [[buffer(2)]],
    device float*        sumsq   [[buffer(3)]],
    device int*          cnt_out [[buffer(4)]],
    constant uint&       P       [[buffer(5)]],
    constant uint&       N       [[buffer(6)]],
    constant uint&       nb      [[buffer(7)]],
    constant float&      offset  [[buffer(8)]],
    constant uint&       p_chunk [[buffer(9)]],
    constant uint&       flags   [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    stats_hist_float_impl<float>(x, edges, sum_out, sumsq, cnt_out, P, N, nb, offset, p_chunk, flags, gid);
}

kernel void stats_hist_fp16(
    device const half*   x       [[buffer(0)]],
    device const float*  edges   [[buffer(1)]],
    device float*        sum_out [[buffer(2)]],
    device float*        sumsq   [[buffer(3)]],
    device int*          cnt_out [[buffer(4)]],
    constant uint&       P       [[buffer(5)]],
    constant uint&       N       [[buffer(6)]],
    constant uint&       nb      [[buffer(7)]],
    constant float&      offset  [[buffer(8)]],
    constant uint&       p_chunk [[buffer(9)]],
    constant uint&       flags   [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    stats_hist_float_impl<half>(x, edges, sum_out, sumsq, cnt_out, P, N, nb, offset, p_chunk, flags, gid);
}

kernel void stats_hist_bf16_unsigned(
    device const ushort* x       [[buffer(0)]],
    device const float*  edges   [[buffer(1)]],
    device float*        sum_out [[buffer(2)]],
    device float*        sumsq   [[buffer(3)]],
    device int*          cnt_out [[buffer(4)]],
    constant uint&       P       [[buffer(5)]],
    constant uint&       N       [[buffer(6)]],
    constant uint&       nb      [[buffer(7)]],
    constant float&      offset  [[buffer(8)]],
    constant uint&       p_chunk [[buffer(9)]],
    constant uint&       flags   [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint split = gid.y;
    if (col >= N) return;
    uint p0 = split * p_chunk;
    uint p1 = min(p0 + p_chunk, P);
    if (p0 >= p1) return;
    bool is_signed = (flags & 1u) != 0;
    bool use_atom  = (flags & 2u) != 0;
    uint n_edges = nb - 1;
    ulong uN = ulong(N);
    ulong ucol = ulong(col);
    float s = 0.0f;
    float s2 = 0.0f;
    if (use_atom) {
        for (uint p = p0; p < p1; ++p) {
            ushort bits = x[ulong(p) * uN + ucol];
            float xf = as_type<float>(uint(bits) << 16);
            s += xf;
            s2 += xf * xf;
            if (!isnan(xf)) {
                int b = exact_bin(xf, edges, n_edges, offset, nb, is_signed);
                atomic_fetch_add_explicit((device atomic_int*)&cnt_out[ulong(uint(b)) * uN + ucol], 1, memory_order_relaxed);
            }
        }
        atomic_add_f32(&sum_out[ucol], s);
        atomic_add_f32(&sumsq[ucol], s2);
    } else {
        for (uint p = p0; p < p1; ++p) {
            ushort bits = x[ulong(p) * uN + ucol];
            float xf = as_type<float>(uint(bits) << 16);
            s += xf;
            s2 += xf * xf;
            if (!isnan(xf)) {
                int b = exact_bin(xf, edges, n_edges, offset, nb, is_signed);
                cnt_out[ulong(uint(b)) * uN + ucol] += 1;
            }
        }
        sum_out[ucol] += s;
        sumsq[ucol] += s2;
    }
}
"""


@functools.cache
def _stats_lib() -> Any:
    return torch.mps.compile_shader(_STATS_HIST_SRC)


@torch.library.custom_op("relp::mps_stats_and_hist", mutates_args=("sum_out", "sumsq_out", "cnt_out"))
def _mps_stats_and_hist_op(
    x: torch.Tensor,
    bins: torch.Tensor,
    edges: torch.Tensor,
    sum_out: torch.Tensor,
    sumsq_out: torch.Tensor,
    cnt_out: torch.Tensor,
    offset: float = 41.0,
) -> None:
    x = x.contiguous()
    P, N = x.shape
    if P == 0 or N == 0:
        return
    splits = max(1, min(8, (P + 255) // 256))
    p_chunk = (P + splits - 1) // splits
    lib = _stats_lib()
    cnt_flat = cnt_out.view(-1)
    if x.dtype == torch.bfloat16 and cnt_out.dim() == 3:
        lib.stats_hist_bf16(
            x,
            bins.contiguous(),
            sum_out,
            sumsq_out,
            cnt_flat,
            P,
            N,
            p_chunk,
            1 if splits > 1 else 0,
            threads=(N, splits),
        )
    else:
        nb = len(edges) + 1
        flags = (1 if cnt_out.dim() == 3 else 0) | (2 if splits > 1 else 0)
        fn = {
            torch.float32: lib.stats_hist_fp32,
            torch.float16: lib.stats_hist_fp16,
            torch.bfloat16: lib.stats_hist_bf16_unsigned,
        }[x.dtype]
        fn(
            x,
            edges.contiguous(),
            sum_out,
            sumsq_out,
            cnt_flat,
            P,
            N,
            nb,
            float(offset),
            p_chunk,
            flags,
            threads=(N, splits),
        )


@_mps_stats_and_hist_op.register_fake
def _mps_stats_and_hist_fake(
    x: torch.Tensor,
    bins: torch.Tensor,
    edges: torch.Tensor,
    sum_out: torch.Tensor,
    sumsq_out: torch.Tensor,
    cnt_out: torch.Tensor,
    offset: float = 41.0,
) -> None:
    return None


def stats_and_hist(
    x: torch.Tensor,
    bins: torch.Tensor,
    edges: torch.Tensor,
    sum_out: torch.Tensor,
    sumsq_out: torch.Tensor,
    cnt_out: torch.Tensor,
    offset: float = 41.0,
) -> None:
    """Fused MPS one-pass column sum, sum-of-squares, and quarter-octave histogram."""
    _mps_stats_and_hist_op(x, bins, edges, sum_out, sumsq_out, cnt_out, float(offset))


# ------------------------------------------------------------ fast unit lower-triangular inverse & delta_lw

_DELTA_PATTERN_SRC = r"""
#include <metal_stdlib>
using namespace metal;

kernel void tril_inv_16(
    device const float* L   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant uint&      T   [[buffer(2)]],
    constant uint&      NB  [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]])
{
    uint m = tg / NB;
    uint blk = tg % NB;
    uint r0 = blk * 16;
    ulong uT = ulong(T);
    ulong base = ulong(m) * uT * uT;
    threadgroup float l_blk[16][16];
    for (uint r = 0; r < 16; ++r) {
        uint gr = r0 + r;
        uint gc = r0 + tid;
        float v = (gr < T && gc < T) ? L[base + ulong(gr) * uT + ulong(gc)] : 0.0f;
        l_blk[r][tid] = (r > tid) ? v : ((r == tid) ? 1.0f : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float col[16];
    for (uint r = 0; r < 16; ++r) col[r] = (r == tid) ? 1.0f : 0.0f;
    for (uint r = tid + 1; r < 16; ++r) {
        float acc = 0.0f;
        for (uint k = tid; k < r; ++k) acc += l_blk[r][k] * col[k];
        col[r] = -acc;
    }
    uint gc = r0 + tid;
    if (gc < T) {
        for (uint r = 0; r < 16; ++r) {
            uint gr = r0 + r;
            if (gr < T) out[base + ulong(gr) * uT + ulong(gc)] = col[r];
        }
    }
}

kernel void delta_lw_f32(
    device const float* qk   [[buffer(0)]],
    device const float* kk   [[buffer(1)]],
    device const float* gc   [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device float*       L    [[buffer(4)]],
    device float*       W    [[buffer(5)]],
    constant uint&      T    [[buffer(6)]],
    constant uint&      HV   [[buffer(7)]],
    constant uint&      HK   [[buffer(8)]],
    constant uint&      REP  [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint s = gid.x;
    uint t = gid.y;
    uint bh = gid.z;
    if (s >= T || t >= T) return;
    uint b = bh / HV;
    uint h = bh % HV;
    uint hk = h / REP;
    ulong uT = ulong(T);
    ulong ubh = ulong(bh);
    ulong out_idx = (ubh * uT + ulong(t)) * uT + ulong(s);
    if (s > t) {
        L[out_idx] = 0.0f;
        W[out_idx] = 0.0f;
        return;
    }
    ulong k_idx = ((ulong(b) * ulong(HK) + ulong(hk)) * uT + ulong(t)) * uT + ulong(s);
    float gam = exp(gc[ubh * uT + ulong(t)] - gc[ubh * uT + ulong(s)]);
    W[out_idx] = qk[k_idx] * gam;
    L[out_idx] = (s == t) ? 1.0f : (beta[ubh * uT + ulong(t)] * kk[k_idx] * gam);
}
"""


@functools.cache
def _delta_pattern_lib() -> Any:
    return torch.mps.compile_shader(_DELTA_PATTERN_SRC)


@torch.library.custom_op("relp::mps_unit_tril_inv", mutates_args=())
def unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Invert batched unit lower-triangular matrices ``L`` ``[..., T, T]`` on MPS."""
    shape = L.shape
    T = shape[-1]
    if T <= 1:
        return torch.ones_like(L) if T == 1 else L.clone()
    Lc = L.float().contiguous().view(-1, T, T)
    M = Lc.shape[0]
    if M == 0:
        return L.clone()
    C = 16
    nb = (T + C - 1) // C
    out = torch.zeros_like(Lc)
    _delta_pattern_lib().tril_inv_16(Lc, out, T, nb, threads=(M * nb * 16,), group_size=(16,))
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
            out[:, rem1:T, rem0:rem1] = -(
                out[:, rem1:T, rem1:T] @ (Lc[:, rem1:T, rem0:rem1] @ out[:, rem0:rem1, rem0:rem1])
            )
        s *= 2
    return out.to(L.dtype).view(shape)


@unit_tril_inv.register_fake
def _unit_tril_inv_fake(L: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(L)


@torch.library.custom_op("relp::mps_delta_lw", mutates_args=())
def delta_lw(
    qk: torch.Tensor,
    kk: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MPS builder of ``L`` and ``W`` (``[B, Hv, T, T]`` fp32)."""
    B, HK, T, _ = qk.shape
    HV = gc.shape[1]
    L = torch.empty(B, HV, T, T, device=qk.device, dtype=torch.float32)
    W = torch.empty(B, HV, T, T, device=qk.device, dtype=torch.float32)
    if B == 0 or T == 0:
        return L, W
    _delta_pattern_lib().delta_lw_f32(
        qk.float().contiguous(),
        kk.float().contiguous(),
        gc.float().contiguous(),
        beta.float().contiguous(),
        L,
        W,
        T,
        HV,
        HK,
        HV // HK,
        threads=(T, T, B * HV),
    )
    return L, W


@delta_lw.register_fake
def _delta_lw_fake(
    qk: torch.Tensor,
    kk: torch.Tensor,
    gc: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, _, T, _ = qk.shape
    HV = gc.shape[1]
    return (
        qk.new_empty((B, HV, T, T), dtype=torch.float32),
        qk.new_empty((B, HV, T, T), dtype=torch.float32),
    )


# ------------------------------------------------------------ QK neurons' delta rule

def _delta_sides_src(dk: int, dv: int) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

#define DK {dk}u
#define DV {dv}u

kernel void delta_sides_p1(
    device const float* k      [[buffer(0)]],
    device const float* q      [[buffer(1)]],
    device const float* v      [[buffer(2)]],
    device const float* beta   [[buffer(3)]],
    device const float* decay  [[buffer(4)]],
    device const float* s0     [[buffer(5)]],
    device float*       o      [[buffer(6)]],
    device float*       u_out  [[buffer(7)]],
    device float*       sT     [[buffer(8)]],
    constant uint&      T      [[buffer(9)]],
    constant uint&      HV     [[buffer(10)]],
    constant uint&      HK     [[buffer(11)]],
    constant uint&      REP    [[buffer(12)]],
    constant uint&      S0_REP [[buffer(13)]],
    constant uint&      FLAGS  [[buffer(14)]],
    uint j   [[thread_position_in_threadgroup]],
    uint bh  [[threadgroup_position_in_grid]])
{{
    uint b = bh / HV;
    uint h = bh % HV;
    uint hk = h / REP;
    bool init = (FLAGS & 1u) != 0;
    bool fin  = (FLAGS & 4u) != 0;
    ulong uT = ulong(T);
    ulong uHV = ulong(HV);
    ulong uHK = ulong(HK);
    ulong uDK = ulong(DK);
    ulong uDV = ulong(DV);
    ulong ub = ulong(b);
    ulong uh = ulong(h);
    ulong uhk = ulong(hk);
    ulong uj = ulong(j);
    threadgroup float sh_k[DK];
    threadgroup float sh_q[DK];
    float S[DK];
    if (j < DV) {{
        if (init) {{
            ulong b0 = ulong(b / S0_REP);
            ulong base0 = (b0 * uHV + uh) * uDK * uDV + uj;
            for (uint c = 0; c < DK; ++c) S[c] = s0[base0 + ulong(c) * uDV];
        }} else {{
            for (uint c = 0; c < DK; ++c) S[c] = 0.0f;
        }}
    }}
    for (uint t = 0; t < T; ++t) {{
        ulong ut = ulong(t);
        ulong kq_base = ((ub * uT + ut) * uHK + uhk) * uDK;
        for (uint c = j; c < DK; c += DV) {{
            sh_k[c] = k[kq_base + ulong(c)];
            sh_q[c] = q[kq_base + ulong(c)];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < DV) {{
            ulong hv_idx = (ub * uT + ut) * uHV + uh;
            float dec = decay[hv_idx];
            float bet = beta[hv_idx];
            float ks = 0.0f;
            for (uint c = 0; c < DK; ++c) {{
                float sc = S[c] * dec;
                S[c] = sc;
                ks += sh_k[c] * sc;
            }}
            float uu = (v[hv_idx * uDV + uj] - ks) * bet;
            float ot = 0.0f;
            for (uint c = 0; c < DK; ++c) {{
                float sc = S[c] + sh_k[c] * uu;
                S[c] = sc;
                ot += sh_q[c] * sc;
            }}
            o[hv_idx * uDV + uj] = ot;
            u_out[hv_idx * uDV + uj] = uu;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (fin && j < DV) {{
        ulong baseT = (ub * uHV + uh) * uDK * uDV + uj;
        for (uint c = 0; c < DK; ++c) sT[baseT + ulong(c) * uDV] = S[c];
    }}
}}

kernel void delta_sides_p2(
    device const float* k      [[buffer(0)]],
    device const float* q      [[buffer(1)]],
    device const float* u      [[buffer(2)]],
    device const float* decay  [[buffer(3)]],
    device const float* s0     [[buffer(4)]],
    device const float* gr     [[buffer(5)]],
    device float*       rsq_vh [[buffer(6)]],
    constant uint&      T      [[buffer(7)]],
    constant uint&      HV     [[buffer(8)]],
    constant uint&      HK     [[buffer(9)]],
    constant uint&      REP    [[buffer(10)]],
    constant uint&      S0_REP [[buffer(11)]],
    constant uint&      INIT   [[buffer(12)]],
    uint c   [[thread_position_in_threadgroup]],
    uint bh  [[threadgroup_position_in_grid]])
{{
    uint b = bh / HV;
    uint h = bh % HV;
    uint hk = h / REP;
    ulong uT = ulong(T);
    ulong uHV = ulong(HV);
    ulong uHK = ulong(HK);
    ulong uDK = ulong(DK);
    ulong uDV = ulong(DV);
    ulong ub = ulong(b);
    ulong uh = ulong(h);
    ulong uhk = ulong(hk);
    ulong uc = ulong(c);
    threadgroup float sh_u[DV];
    threadgroup float sh_gr[DV];
    float S[DV];
    if (c < DK) {{
        if (INIT != 0) {{
            ulong b0 = ulong(b / S0_REP);
            ulong base0 = ((b0 * uHV + uh) * uDK + uc) * uDV;
            for (uint j = 0; j < DV; ++j) S[j] = s0[base0 + ulong(j)];
        }} else {{
            for (uint j = 0; j < DV; ++j) S[j] = 0.0f;
        }}
    }}
    for (uint t = 0; t < T; ++t) {{
        ulong ut = ulong(t);
        ulong hv_idx = (ub * uT + ut) * uHV + uh;
        ulong base_v = hv_idx * uDV;
        for (uint j = c; j < DV; j += DK) {{
            sh_u[j] = u[base_v + ulong(j)];
            sh_gr[j] = gr[base_v + ulong(j)];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c < DK) {{
            ulong kq_idx = ((ub * uT + ut) * uHK + uhk) * uDK + uc;
            float dec = decay[hv_idx];
            float kc = k[kq_idx];
            float qc = q[kq_idx];
            float acc = 0.0f;
            for (uint j = 0; j < DV; ++j) {{
                float sc = S[j] * dec + kc * sh_u[j];
                S[j] = sc;
                float g = sc * sh_gr[j];
                acc += g * g;
            }}
            rsq_vh[hv_idx * uDK + uc] = qc * qc * acc;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}
"""


@functools.cache
def _delta_sides_lib(dk: int, dv: int) -> Any:
    return torch.mps.compile_shader(_delta_sides_src(dk, dv))


def supports_delta_sides(dk: int, dv: int) -> bool:
    """Whether ``delta_sides`` Metal shader supports head sizes ``(dk, dv)``."""
    return 0 < dk <= 256 and 0 < dv <= 256


@torch.library.custom_op("relp::mps_delta_sides", mutates_args=())
def _mps_delta_sides_op(
    k: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
    s0: torch.Tensor | None,
    keep: bool,
    final: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    k, q, v, beta, decay, gate = (x.float().contiguous() for x in (k, q, v, beta, decay, gate))
    B, T, HK, DK = k.shape
    HV, DV = v.shape[2:]
    if not supports_delta_sides(DK, DV):
        raise ValueError(f"MPS delta_sides requires 0 < DK, DV <= 256, got DK={DK}, DV={DV}")
    if B == 0 or T == 0:
        o_empty = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
        rsq_empty = torch.empty(B, T, HK * DK, device=v.device, dtype=torch.float32)
        u_empty = (
            torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
            if keep
            else v.new_empty(0, dtype=torch.float32)
        )
        gr_empty = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
        if not final:
            sT_empty = v.new_empty(0, dtype=torch.float32)
        elif B == 0:
            sT_empty = torch.empty(0, HV, DK, DV, device=v.device, dtype=torch.float32)
        elif s0 is not None:
            s0_f = s0.float().contiguous()
            sT_empty = s0_f.repeat_interleave(B // s0_f.shape[0], dim=0).clone()
        else:
            sT_empty = torch.zeros(B, HV, DK, DV, device=v.device, dtype=torch.float32)
        return o_empty, rsq_empty, u_empty, gr_empty, sT_empty

    lib = _delta_sides_lib(DK, DV)
    o = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
    u = torch.empty(B, T, HV, DV, device=v.device, dtype=torch.float32)
    sT = torch.empty(B, HV, DK, DV, device=v.device, dtype=torch.float32) if final else o
    init = s0 is not None
    s0_c = s0.float().contiguous() if s0 is not None else o
    s0_rep = (B // s0_c.shape[0]) if init else 1
    flags = (1 if init else 0) | 2 | (4 if final else 0)
    lib.delta_sides_p1(
        k,
        q,
        v,
        beta,
        decay,
        s0_c,
        o,
        u,
        sT,
        T,
        HV,
        HK,
        HV // HK,
        s0_rep,
        flags,
        threads=(B * HV * DV,),
        group_size=(DV,),
    )
    gr = (gate * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).contiguous()
    rsq_vh = torch.empty(B, T, HV, DK, device=v.device, dtype=torch.float32)
    lib.delta_sides_p2(
        k,
        q,
        u,
        decay,
        s0_c,
        gr,
        rsq_vh,
        T,
        HV,
        HK,
        HV // HK,
        s0_rep,
        1 if init else 0,
        threads=(B * HV * DK,),
        group_size=(DK,),
    )
    rsq = rsq_vh.view(B, T, HK, HV // HK, DK).sum(3)
    return (
        o,
        rsq.view(B, T, HK * DK).sqrt(),
        u if keep else v.new_empty(0, dtype=torch.float32),
        gr,
        sT if final else v.new_empty(0, dtype=torch.float32),
    )


@_mps_delta_sides_op.register_fake
def _mps_delta_sides_fake(
    k: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
    s0: torch.Tensor | None,
    keep: bool,
    final: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, HK, DK = k.shape
    HV, DV = v.shape[2:]
    return (
        v.new_empty((B, T, HV, DV), dtype=torch.float32),
        v.new_empty((B, T, HK * DK), dtype=torch.float32),
        v.new_empty((B, T, HV, DV), dtype=torch.float32) if keep else v.new_empty(0, dtype=torch.float32),
        v.new_empty((B, T, HV, DV), dtype=torch.float32),
        v.new_empty((B, HV, DK, DV), dtype=torch.float32) if final else v.new_empty(0, dtype=torch.float32),
    )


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
    """Two-pass Metal Gated DeltaNet recurrence (zero atomics, deterministic)."""
    o, rsq, u, gr, sT = _mps_delta_sides_op(k, q, v, beta, decay, gate, float(eps), s0, bool(keep), bool(final))
    return o, rsq, u if keep else None, gr, sT if final else None


# ------------------------------------------------------------ dense MLP build_rows

_BUILD_ROWS_SRC = r"""
#include <metal_stdlib>
using namespace metal;

inline ushort f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    uint bias = 0x00007FFFu + ((u >> 16) & 1u);
    return ushort((u + bias) >> 16);
}

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

kernel void build_rows_bf16(
    device const ushort* wg    [[buffer(0)]],
    device const ushort* wu    [[buffer(1)]],
    device const ushort* cg    [[buffer(2)]],
    device const ushort* cu    [[buffer(3)]],
    device const ushort* n2    [[buffer(4)]],
    device ushort*       out   [[buffer(5)]],
    constant uint&       F     [[buffer(6)]],
    constant uint&       N     [[buffer(7)]],
    constant uint&       D     [[buffer(8)]],
    constant uint&       flags [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint f = gid.y;
    if (d >= D || f >= F) return;
    bool has_u = (flags & 1u) != 0;
    bool has_n2 = (flags & 2u) != 0;
    bool n2_bcast = (flags & 4u) != 0;
    ulong uF = ulong(F);
    ulong uN = ulong(N);
    ulong uD = ulong(D);
    ulong uf = ulong(f);
    ulong ud = ulong(d);
    float wgv = bf16_to_f32(wg[uf * uD + ud]);
    float wuv = has_u ? bf16_to_f32(wu[uf * uD + ud]) : 0.0f;
    ulong out_base = uf * uN * uD + ud;
    for (uint r = 0; r < N; ++r) {
        ulong ur = ulong(r);
        float val = wgv * bf16_to_f32(cg[ur * uF + uf]);
        if (has_u) {
            val += wuv * bf16_to_f32(cu[ur * uF + uf]);
        }
        if (has_n2) {
            float n2v = bf16_to_f32(n2[n2_bcast ? ur : (ur * uD + ud)]);
            val *= n2v;
        }
        out[out_base + ur * uD] = f32_to_bf16(val);
    }
}

template <typename T>
inline void build_rows_typed(
    device const T* wg,
    device const T* wu,
    device const T* cg,
    device const T* cu,
    device const T* n2,
    device T*       out,
    uint F, uint N, uint D, uint flags,
    uint2 gid)
{
    uint d = gid.x;
    uint f = gid.y;
    if (d >= D || f >= F) return;
    bool has_u = (flags & 1u) != 0;
    bool has_n2 = (flags & 2u) != 0;
    bool n2_bcast = (flags & 4u) != 0;
    ulong uF = ulong(F);
    ulong uN = ulong(N);
    ulong uD = ulong(D);
    ulong uf = ulong(f);
    ulong ud = ulong(d);
    float wgv = float(wg[uf * uD + ud]);
    float wuv = has_u ? float(wu[uf * uD + ud]) : 0.0f;
    ulong out_base = uf * uN * uD + ud;
    for (uint r = 0; r < N; ++r) {
        ulong ur = ulong(r);
        float val = wgv * float(cg[ur * uF + uf]);
        if (has_u) {
            val += wuv * float(cu[ur * uF + uf]);
        }
        if (has_n2) {
            float n2v = float(n2[n2_bcast ? ur : (ur * uD + ud)]);
            val *= n2v;
        }
        out[out_base + ur * uD] = T(val);
    }
}

kernel void build_rows_fp16(
    device const half* wg    [[buffer(0)]],
    device const half* wu    [[buffer(1)]],
    device const half* cg    [[buffer(2)]],
    device const half* cu    [[buffer(3)]],
    device const half* n2    [[buffer(4)]],
    device half*       out   [[buffer(5)]],
    constant uint&     F     [[buffer(6)]],
    constant uint&     N     [[buffer(7)]],
    constant uint&     D     [[buffer(8)]],
    constant uint&     flags [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    build_rows_typed<half>(wg, wu, cg, cu, n2, out, F, N, D, flags, gid);
}

kernel void build_rows_fp32(
    device const float* wg    [[buffer(0)]],
    device const float* wu    [[buffer(1)]],
    device const float* cg    [[buffer(2)]],
    device const float* cu    [[buffer(3)]],
    device const float* n2    [[buffer(4)]],
    device float*       out   [[buffer(5)]],
    constant uint&      F     [[buffer(6)]],
    constant uint&      N     [[buffer(7)]],
    constant uint&      D     [[buffer(8)]],
    constant uint&      flags [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    build_rows_typed<float>(wg, wu, cg, cu, n2, out, F, N, D, flags, gid);
}
"""


@functools.cache
def _build_rows_lib() -> Any:
    return torch.mps.compile_shader(_BUILD_ROWS_SRC)


@torch.library.custom_op("relp::mps_build_rows", mutates_args=())
def build_rows(
    wg: torch.Tensor,
    wu: torch.Tensor | None,
    cg: torch.Tensor,
    cu: torch.Tensor | None,
    n2_a: torch.Tensor | None,
) -> torch.Tensor:
    """Coalesced Metal kernel building ``[F, n*D]`` for dense MLP row contraction (bf16/fp16/fp32)."""
    dt = wg.dtype
    wg_c = wg.contiguous()
    wu_c = wg_c if wu is None else wu.to(dt).contiguous()
    cg_c = cg.to(dt).contiguous()
    cu_c = cg_c if cu is None else cu.to(dt).contiguous()
    n, (F, D) = int(cg_c.shape[0]), (int(wg_c.shape[0]), int(wg_c.shape[1]))
    out = torch.empty(F, n * D, device=wg_c.device, dtype=dt)
    if F == 0 or n == 0 or D == 0:
        return out
    has_n2 = n2_a is not None
    n2_bcast = has_n2 and int(n2_a.shape[-1]) == 1
    n2_c = cg_c if n2_a is None else n2_a.to(dt).contiguous()
    flags = (1 if (wu is not None and cu is not None) else 0) | (2 if has_n2 else 0) | (4 if n2_bcast else 0)
    lib = _build_rows_lib()
    fn = {
        torch.bfloat16: lib.build_rows_bf16,
        torch.float16: lib.build_rows_fp16,
        torch.float32: lib.build_rows_fp32,
    }[dt]
    fn(wg_c, wu_c, cg_c, cu_c, n2_c, out, F, n, D, flags, threads=(D, F))
    return out


@build_rows.register_fake
def _build_rows_fake(
    wg: torch.Tensor,
    wu: torch.Tensor | None,
    cg: torch.Tensor,
    cu: torch.Tensor | None,
    n2_a: torch.Tensor | None,
) -> torch.Tensor:
    return wg.new_empty(wg.shape[0], cg.shape[0] * wg.shape[1])


# ------------------------------------------------------------ fused _LooksSoftmaxFn quadrature reduction

def _looks_quad_reg_src(tg: int, max_e: int) -> str:
    n_simd = tg // 32
    if n_simd == 1:
        tg_decls = ""
        reduce_max = "float row_max = simd_max(lmax);"
        reduce_sum_dot = (
            "float row_sum = simd_sum(lsum);\n"
            "        float row_dot = need_qk ? simd_sum(ldot) : 0.0f;"
        )
    else:
        tg_decls = (
            f"threadgroup float tg_max[{n_simd}];\n"
            f"    threadgroup float tg_sum[{n_simd}];\n"
            f"    threadgroup float tg_dot[{n_simd}];"
        )
        reduce_max = f"""float smax = simd_max(lmax);
        if (simd_lane == 0u) tg_max[simd_id] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = tg_max[0];
        for (uint i = 1u; i < {n_simd}u; ++i) row_max = max(row_max, tg_max[i]);"""
        reduce_sum_dot = f"""float ssum = simd_sum(lsum);
        float sdot = need_qk ? simd_sum(ldot) : 0.0f;
        if (simd_lane == 0u) {{
            tg_sum[simd_id] = ssum;
            tg_dot[simd_id] = sdot;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_sum = tg_sum[0];
        float row_dot = tg_dot[0];
        for (uint i = 1u; i < {n_simd}u; ++i) {{
            row_sum += tg_sum[i];
            row_dot += tg_dot[i];
        }}"""
    return f"""
#include <metal_stdlib>
using namespace metal;

#define TG {tg}u
#define MAX_E {max_e}u

kernel void looks_quad_reg(
    device const float* sr0     [[buffer(0)]],
    device const float* gv0     [[buffer(1)]],
    device const float* pb      [[buffer(2)]],
    device const float* mask    [[buffer(3)]],
    device const float* nodes   [[buffer(4)]],
    device const float* weights [[buffer(5)]],
    device float*       a_bar   [[buffer(6)]],
    device float*       g_s     [[buffer(7)]],
    constant uint&      K_cnt   [[buffer(8)]],
    constant uint&      G_cnt   [[buffer(9)]],
    constant uint&      T       [[buffer(10)]],
    constant uint&      M_nodes [[buffer(11)]],
    constant uint&      sw      [[buffer(12)]],
    constant uint&      flags   [[buffer(13)]],
    constant float&     softcap [[buffer(14)]],
    constant uint&      pb_sb   [[buffer(15)]],
    constant uint&      pb_sk   [[buffer(16)]],
    constant uint&      pb_sg   [[buffer(17)]],
    constant uint&      pb_st   [[buffer(18)]],
    constant uint&      m_sb    [[buffer(19)]],
    constant uint&      m_sk    [[buffer(20)]],
    constant uint&      m_sg    [[buffer(21)]],
    constant uint&      m_st    [[buffer(22)]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint row       [[threadgroup_position_in_grid]])
{{
    bool need_v   = (flags & 1u) != 0;
    bool need_qk  = (flags & 2u) != 0;
    bool has_pb   = (flags & 4u) != 0;
    bool has_mask = (flags & 8u) != 0;
    bool has_cap  = (flags & 16u) != 0;
    bool causal   = (flags & 32u) != 0;

    uint t = row % T;
    uint tmp = row / T;
    uint gi = tmp % G_cnt;
    tmp /= G_cnt;
    uint ki = tmp % K_cnt;
    uint bi = tmp / K_cnt;

    ulong uT = ulong(T);
    ulong row_base = ulong(row) * uT;

    uint s_start = 0u;
    uint s_end = T;
    if (!has_mask) {{
        if (sw > 0u && t >= sw) s_start = t - sw + 1u;
        if (causal) s_end = t + 1u;
    }}

    if (s_start >= s_end) {{
        for (uint s = tid; s < T; s += TG) {{
            if (need_v)  a_bar[row_base + ulong(s)] = 0.0f;
            if (need_qk) g_s[row_base + ulong(s)] = 0.0f;
        }}
        return;
    }}
    for (uint s = tid; s < s_start; s += TG) {{
        if (need_v)  a_bar[row_base + ulong(s)] = 0.0f;
        if (need_qk) g_s[row_base + ulong(s)] = 0.0f;
    }}
    for (uint s = s_end + tid; s < T; s += TG) {{
        if (need_v)  a_bar[row_base + ulong(s)] = 0.0f;
        if (need_qk) g_s[row_base + ulong(s)] = 0.0f;
    }}

    ulong pb_base = ulong(bi) * ulong(pb_sb) + ulong(ki) * ulong(pb_sk) + ulong(gi) * ulong(pb_sg) + ulong(t) * ulong(pb_st);
    ulong m_base  = ulong(bi) * ulong(m_sb)  + ulong(ki) * ulong(m_sk)  + ulong(gi) * ulong(m_sg)  + ulong(t) * ulong(m_st);

    float sr[MAX_E];
    float gv[MAX_E];
    float off[MAX_E];
    float ab[MAX_E];
    float gs[MAX_E];
    bool  ok[MAX_E];

    for (uint e = 0u; e < MAX_E; ++e) {{
        uint s = s_start + tid + e * TG;
        ok[e] = (s < s_end);
        if (ok[e]) {{
            sr[e] = sr0[row_base + ulong(s)];
            gv[e] = need_qk ? gv0[row_base + ulong(s)] : 0.0f;
            float ov = 0.0f;
            if (has_pb)   ov += pb[pb_base + ulong(s)];
            if (has_mask) ov += mask[m_base + ulong(s)];
            off[e] = ov;
        }} else {{
            sr[e] = 0.0f;
            gv[e] = 0.0f;
            off[e] = -INFINITY;
        }}
        ab[e] = 0.0f;
        gs[e] = 0.0f;
    }}

    {tg_decls}

    float inv_cap = has_cap ? (1.0f / softcap) : 0.0f;

    for (uint n = 0u; n < M_nodes; ++n) {{
        float alpha = nodes[n];
        float wn = weights[n];
        float a2 = alpha * alpha;
        float se[MAX_E];
        float dsf[MAX_E];
        float lmax = -INFINITY;
        for (uint e = 0u; e < MAX_E; ++e) {{
            if (ok[e]) {{
                float s_a = a2 * sr[e];
                if (has_cap) {{
                    float th = tanh(s_a * inv_cap);
                    se[e] = softcap * th + off[e];
                    dsf[e] = 1.0f - th * th;
                }} else {{
                    se[e] = s_a + off[e];
                    dsf[e] = 1.0f;
                }}
                lmax = max(lmax, se[e]);
            }} else {{
                se[e] = -INFINITY;
                dsf[e] = 0.0f;
            }}
        }}
        {reduce_max}

        float lsum = 0.0f;
        float ldot = 0.0f;
        float ex[MAX_E];
        for (uint e = 0u; e < MAX_E; ++e) {{
            if (ok[e]) {{
                float ev = exp(se[e] - row_max);
                ex[e] = ev;
                lsum += ev;
                if (need_qk) ldot += ev * gv[e];
            }} else {{
                ex[e] = 0.0f;
            }}
        }}
        {reduce_sum_dot}
        float inv_sum = 1.0f / row_sum;
        float dot_mean = row_dot * inv_sum;
        float wa2 = wn * a2;
        for (uint e = 0u; e < MAX_E; ++e) {{
            if (ok[e]) {{
                float A = ex[e] * inv_sum;
                if (need_v) ab[e] += wn * A;
                if (need_qk) gs[e] += wa2 * A * (gv[e] - dot_mean) * dsf[e];
            }}
        }}
    }}

    for (uint e = 0u; e < MAX_E; ++e) {{
        if (ok[e]) {{
            uint s = s_start + tid + e * TG;
            if (need_v)  a_bar[row_base + ulong(s)] = ab[e];
            if (need_qk) g_s[row_base + ulong(s)] = gs[e];
        }}
    }}
}}
"""


_LOOKS_QUAD_TILED_SRC = r"""
#include <metal_stdlib>
using namespace metal;

#define TG 256u
#define TILE_E 4u
#define TILE_S (TG * TILE_E)
#define MN_TILE 64u

kernel void looks_quad_tiled(
    device const float* sr0     [[buffer(0)]],
    device const float* gv0     [[buffer(1)]],
    device const float* pb      [[buffer(2)]],
    device const float* mask    [[buffer(3)]],
    device const float* nodes   [[buffer(4)]],
    device const float* weights [[buffer(5)]],
    device float*       a_bar   [[buffer(6)]],
    device float*       g_s     [[buffer(7)]],
    constant uint&      K_cnt   [[buffer(8)]],
    constant uint&      G_cnt   [[buffer(9)]],
    constant uint&      T       [[buffer(10)]],
    constant uint&      M_nodes [[buffer(11)]],
    constant uint&      sw      [[buffer(12)]],
    constant uint&      flags   [[buffer(13)]],
    constant float&     softcap [[buffer(14)]],
    constant uint&      pb_sb   [[buffer(15)]],
    constant uint&      pb_sk   [[buffer(16)]],
    constant uint&      pb_sg   [[buffer(17)]],
    constant uint&      pb_st   [[buffer(18)]],
    constant uint&      m_sb    [[buffer(19)]],
    constant uint&      m_sk    [[buffer(20)]],
    constant uint&      m_sg    [[buffer(21)]],
    constant uint&      m_st    [[buffer(22)]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint row       [[threadgroup_position_in_grid]])
{
    bool need_v   = (flags & 1u) != 0;
    bool need_qk  = (flags & 2u) != 0;
    bool has_pb   = (flags & 4u) != 0;
    bool has_mask = (flags & 8u) != 0;
    bool has_cap  = (flags & 16u) != 0;
    bool causal   = (flags & 32u) != 0;

    uint t = row % T;
    uint tmp = row / T;
    uint gi = tmp % G_cnt;
    tmp /= G_cnt;
    uint ki = tmp % K_cnt;
    uint bi = tmp / K_cnt;

    ulong uT = ulong(T);
    ulong row_base = ulong(row) * uT;

    uint s_start = 0u;
    uint s_end = T;
    if (!has_mask) {
        if (sw > 0u && t >= sw) s_start = t - sw + 1u;
        if (causal) s_end = t + 1u;
    }

    if (s_start >= s_end) {
        for (uint s = tid; s < T; s += TG) {
            if (need_v)  a_bar[row_base + ulong(s)] = 0.0f;
            if (need_qk) g_s[row_base + ulong(s)] = 0.0f;
        }
        return;
    }
    for (uint s = tid; s < s_start; s += TG) {
        if (need_v)  a_bar[row_base + ulong(s)] = 0.0f;
        if (need_qk) g_s[row_base + ulong(s)] = 0.0f;
    }
    for (uint s = s_end + tid; s < T; s += TG) {
        if (need_v)  a_bar[row_base + ulong(s)] = 0.0f;
        if (need_qk) g_s[row_base + ulong(s)] = 0.0f;
    }

    ulong pb_base = ulong(bi) * ulong(pb_sb) + ulong(ki) * ulong(pb_sk) + ulong(gi) * ulong(pb_sg) + ulong(t) * ulong(pb_st);
    ulong m_base  = ulong(bi) * ulong(m_sb)  + ulong(ki) * ulong(m_sk)  + ulong(gi) * ulong(m_sg)  + ulong(t) * ulong(m_st);

    threadgroup float tg_m[MN_TILE];
    threadgroup float tg_l[MN_TILE];
    threadgroup float tg_d[MN_TILE];
    threadgroup float tg_red_max[8];
    threadgroup float tg_red_sum[8];
    threadgroup float tg_red_dot[8];

    float inv_cap = has_cap ? (1.0f / softcap) : 0.0f;

    for (uint n_base = 0u; n_base < M_nodes; n_base += MN_TILE) {
        uint n_cnt = min(MN_TILE, M_nodes - n_base);
        if (tid < n_cnt) {
            tg_m[tid] = -INFINITY;
            tg_l[tid] = 0.0f;
            tg_d[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: online-softmax reduction over tiles of s (1 read of sr0/gv0/pb/mask per tile)
        for (uint s0 = s_start; s0 < s_end; s0 += TILE_S) {
            float sr[TILE_E];
            float gv[TILE_E];
            float off[TILE_E];
            bool  ok[TILE_E];
            for (uint e = 0u; e < TILE_E; ++e) {
                uint s = s0 + tid + e * TG;
                ok[e] = (s < s_end);
                if (ok[e]) {
                    sr[e] = sr0[row_base + ulong(s)];
                    gv[e] = need_qk ? gv0[row_base + ulong(s)] : 0.0f;
                    float ov = 0.0f;
                    if (has_pb)   ov += pb[pb_base + ulong(s)];
                    if (has_mask) ov += mask[m_base + ulong(s)];
                    off[e] = ov;
                } else {
                    sr[e] = 0.0f;
                    gv[e] = 0.0f;
                    off[e] = -INFINITY;
                }
            }

            for (uint j = 0u; j < n_cnt; ++j) {
                float alpha = nodes[n_base + j];
                float a2 = alpha * alpha;
                float se[TILE_E];
                float lmax = -INFINITY;
                for (uint e = 0u; e < TILE_E; ++e) {
                    if (ok[e]) {
                        float s_a = a2 * sr[e];
                        se[e] = (has_cap ? (softcap * tanh(s_a * inv_cap)) : s_a) + off[e];
                        lmax = max(lmax, se[e]);
                    } else {
                        se[e] = -INFINITY;
                    }
                }
                float smax = simd_max(lmax);
                if (simd_lane == 0u) tg_red_max[simd_id] = smax;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tile_max = tg_red_max[0];
                for (uint i = 1u; i < 8u; ++i) tile_max = max(tile_max, tg_red_max[i]);

                float lsum = 0.0f;
                float ldot = 0.0f;
                if (tile_max > -INFINITY) {
                    for (uint e = 0u; e < TILE_E; ++e) {
                        if (ok[e]) {
                            float ev = exp(se[e] - tile_max);
                            lsum += ev;
                            if (need_qk) ldot += ev * gv[e];
                        }
                    }
                }
                float ssum = simd_sum(lsum);
                float sdot = need_qk ? simd_sum(ldot) : 0.0f;
                if (simd_lane == 0u) {
                    tg_red_sum[simd_id] = ssum;
                    tg_red_dot[simd_id] = sdot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u && tile_max > -INFINITY) {
                    float tile_sum = tg_red_sum[0];
                    float tile_dot = tg_red_dot[0];
                    for (uint i = 1u; i < 8u; ++i) {
                        tile_sum += tg_red_sum[i];
                        tile_dot += tg_red_dot[i];
                    }
                    float m_old = tg_m[j];
                    float m_new = max(m_old, tile_max);
                    float sc_old = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    float sc_cur = exp(tile_max - m_new);
                    tg_m[j] = m_new;
                    tg_l[j] = tg_l[j] * sc_old + tile_sum * sc_cur;
                    if (need_qk) {
                        tg_d[j] = tg_d[j] * sc_old + tile_dot * sc_cur;
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n_cnt) {
            float inv_l = 1.0f / tg_l[tid];
            tg_l[tid] = inv_l;
            tg_d[tid] = tg_d[tid] * inv_l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: accumulate quadrature weights in registers and write a_bar/g_s once per tile
        for (uint s0 = s_start; s0 < s_end; s0 += TILE_S) {
            float sr[TILE_E];
            float gv[TILE_E];
            float off[TILE_E];
            float ab[TILE_E];
            float gs[TILE_E];
            bool  ok[TILE_E];
            for (uint e = 0u; e < TILE_E; ++e) {
                uint s = s0 + tid + e * TG;
                ok[e] = (s < s_end);
                if (ok[e]) {
                    sr[e] = sr0[row_base + ulong(s)];
                    gv[e] = need_qk ? gv0[row_base + ulong(s)] : 0.0f;
                    float ov = 0.0f;
                    if (has_pb)   ov += pb[pb_base + ulong(s)];
                    if (has_mask) ov += mask[m_base + ulong(s)];
                    off[e] = ov;
                } else {
                    sr[e] = 0.0f;
                    gv[e] = 0.0f;
                    off[e] = -INFINITY;
                }
                ab[e] = 0.0f;
                gs[e] = 0.0f;
            }

            for (uint j = 0u; j < n_cnt; ++j) {
                float alpha = nodes[n_base + j];
                float wn = weights[n_base + j];
                float a2 = alpha * alpha;
                float wa2 = wn * a2;
                float row_max = tg_m[j];
                float inv_sum = tg_l[j];
                float dot_mean = tg_d[j];
                for (uint e = 0u; e < TILE_E; ++e) {
                    if (ok[e]) {
                        float s_a = a2 * sr[e];
                        float se;
                        float dsf;
                        if (has_cap) {
                            float th = tanh(s_a * inv_cap);
                            se = softcap * th + off[e];
                            dsf = 1.0f - th * th;
                        } else {
                            se = s_a + off[e];
                            dsf = 1.0f;
                        }
                        float A = exp(se - row_max) * inv_sum;
                        if (need_v)  ab[e] += wn * A;
                        if (need_qk) gs[e] += wa2 * A * (gv[e] - dot_mean) * dsf;
                    }
                }
            }

            for (uint e = 0u; e < TILE_E; ++e) {
                if (ok[e]) {
                    uint s = s0 + tid + e * TG;
                    if (n_base == 0u) {
                        if (need_v)  a_bar[row_base + ulong(s)] = ab[e];
                        if (need_qk) g_s[row_base + ulong(s)] = gs[e];
                    } else {
                        if (need_v)  a_bar[row_base + ulong(s)] += ab[e];
                        if (need_qk) g_s[row_base + ulong(s)] += gs[e];
                    }
                }
            }
        }
        if (n_base + MN_TILE < M_nodes) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""


@functools.cache
def _looks_quad_reg_lib(tg: int, max_e: int) -> Any:
    return torch.mps.compile_shader(_looks_quad_reg_src(tg, max_e))


@functools.cache
def _looks_quad_tiled_lib() -> Any:
    return torch.mps.compile_shader(_LOOKS_QUAD_TILED_SRC)


def _broadcast_5d_strides(t: torch.Tensor | None) -> tuple[torch.Tensor | None, int, int, int, int]:
    if t is None:
        return None, 0, 0, 0, 0
    tc = t.float().contiguous()
    sb = int(tc.stride(0)) if tc.shape[0] > 1 else 0
    sk = int(tc.stride(1)) if tc.shape[1] > 1 else 0
    sg = int(tc.stride(2)) if tc.shape[2] > 1 else 0
    st = int(tc.stride(3)) if tc.shape[3] > 1 else 0
    return tc, sb, sk, sg, st


@torch.library.custom_op("relp::mps_looks_softmax_quad", mutates_args=())
def _mps_looks_softmax_quad_op(
    sr0: torch.Tensor,
    gv0: torch.Tensor | None,
    pb: torch.Tensor | None,
    mask: torch.Tensor | None,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    logit_softcap: float | None,
    causal: bool,
    sliding_window: int | None,
    need_v: bool,
    need_qk: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sr0_c = sr0.float().contiguous()
    B, K_cnt, G_cnt, T, _ = sr0_c.shape
    a_bar = torch.empty_like(sr0_c) if need_v else sr0_c.new_empty(0)
    g_s = torch.empty_like(sr0_c) if need_qk else sr0_c.new_empty(0)
    R = B * K_cnt * G_cnt * T
    if R == 0 or T == 0 or (not need_v and not need_qk):
        return a_bar, g_s

    gv0_c = sr0_c if gv0 is None else gv0.float().contiguous()
    pb_c, pb_sb, pb_sk, pb_sg, pb_st = _broadcast_5d_strides(pb)
    m_c, m_sb, m_sk, m_sg, m_st = _broadcast_5d_strides(mask)
    pb_buf = sr0_c if pb_c is None else pb_c
    m_buf = sr0_c if m_c is None else m_c
    ab_buf = sr0_c if not need_v else a_bar
    gs_buf = sr0_c if not need_qk else g_s

    sw = 0 if sliding_window is None else int(sliding_window)
    flags = (
        (1 if need_v else 0)
        | (2 if need_qk else 0)
        | (4 if pb_c is not None else 0)
        | (8 if m_c is not None else 0)
        | (16 if logit_softcap is not None else 0)
        | (32 if causal else 0)
    )
    cap_val = 1.0 if logit_softcap is None else float(logit_softcap)
    M_nodes = int(nodes.numel())

    if T <= 2048:
        tg = max(32, 1 << (min(T, 256) - 1).bit_length())
        max_e = 1 if T <= tg else (2 if T <= 2 * tg else (4 if T <= 4 * tg else 8))
        fn = _looks_quad_reg_lib(tg, max_e).looks_quad_reg
    else:
        tg = 256
        fn = _looks_quad_tiled_lib().looks_quad_tiled

    fn(
        sr0_c,
        gv0_c,
        pb_buf,
        m_buf,
        nodes.float().contiguous(),
        weights.float().contiguous(),
        ab_buf,
        gs_buf,
        K_cnt,
        G_cnt,
        T,
        M_nodes,
        sw,
        flags,
        cap_val,
        pb_sb,
        pb_sk,
        pb_sg,
        pb_st,
        m_sb,
        m_sk,
        m_sg,
        m_st,
        threads=(R * tg,),
        group_size=(tg,),
    )
    return a_bar, g_s


@_mps_looks_softmax_quad_op.register_fake
def _mps_looks_softmax_quad_fake(
    sr0: torch.Tensor,
    gv0: torch.Tensor | None,
    pb: torch.Tensor | None,
    mask: torch.Tensor | None,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    logit_softcap: float | None,
    causal: bool,
    sliding_window: int | None,
    need_v: bool,
    need_qk: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        sr0.new_empty(sr0.shape, dtype=torch.float32) if need_v else sr0.new_empty(0, dtype=torch.float32),
        sr0.new_empty(sr0.shape, dtype=torch.float32) if need_qk else sr0.new_empty(0, dtype=torch.float32),
    )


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
    """Fused MPS row-wise Gauss-Legendre quadrature reduction for ``_LooksSoftmaxFn.backward``."""
    a_bar, g_s = _mps_looks_softmax_quad_op(
        sr0,
        gv0,
        pb,
        mask,
        nodes,
        weights,
        logit_softcap,
        bool(causal),
        sliding_window,
        bool(need_v),
        bool(need_qk),
    )
    return (a_bar if need_v else None), (g_s if need_qk else None)


# ------------------------------------------------------------ fused attention softmax JVP / VJP

_ATTN_FMT_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <typename T> struct Fmt {
    static inline float load(T v) { return float(v); }
    static inline T store(float v) { return T(v); }
};
template <> struct Fmt<ushort> {
    static inline float load(ushort b) { return as_type<float>(uint(b) << 16); }
    static inline ushort store(float f) {
        uint u = as_type<uint>(f);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
        uint bias = 0x00007FFFu + ((u >> 16) & 1u);
        return ushort((u + bias) >> 16);
    }
};
"""


def _attn_softmax_reg_src(tg: int, max_e: int) -> str:
    n_simd = tg // 32
    if n_simd == 1:
        red = "float row_sum = simd_sum(lsum);"
        tg_param = ""
        tg_decl = ""
        tg_arg = ""
    else:
        red = f"""float ssum = simd_sum(lsum);
    if (simd_lane == 0u) tg_sum[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_sum = tg_sum[0];
    for (uint i = 1u; i < {n_simd}u; ++i) row_sum += tg_sum[i];"""
        tg_param = ", threadgroup float* tg_sum"
        tg_decl = f"threadgroup float tg_sum[{n_simd}];"
        tg_arg = ", tg_sum"
    return (
        _ATTN_FMT_HEADER
        + f"""
#define TG {tg}u
#define MAX_E {max_e}u

template <typename T>
inline void attn_softmax_jvp_reg_impl(
    device const T* ds1,
    device const T* ds2,
    device const T* p,
    device const T* sf,
    device T*       out,
    uint kc, uint gn, uint tp, uint n_doc, uint s0, uint flags, float sf_scalar,
    uint tid, uint simd_lane, uint simd_id, uint row{tg_param})
{{
    bool has_sf = (flags & 1u) != 0;
    uint q = row % gn;
    uint tmp = row / gn;
    uint k = tmp % kc;
    uint h = tmp / kc;

    ulong utp = ulong(tp);
    ulong hq = ulong(h) * ulong(gn) + ulong(q);
    ulong ds1_base = ulong(row) * utp;
    ulong p_base = hq * utp;
    ulong ds2_base = (hq * ulong(kc) + ulong(k)) * ulong(n_doc);
    uint s1 = s0 + n_doc;

    float prod[MAX_E];
    float pv[MAX_E];
    float lsum = 0.0f;
    for (uint e = 0u; e < MAX_E; ++e) {{
        uint s = tid + e * TG;
        if (s < tp) {{
            float v = Fmt<T>::load(ds1[ds1_base + ulong(s)]);
            if (s >= s0 && s < s1) {{
                v += Fmt<T>::load(ds2[ds2_base + ulong(s - s0)]);
            }}
            float sfv = has_sf ? Fmt<T>::load(sf[p_base + ulong(s)]) : sf_scalar;
            float p_el = Fmt<T>::load(p[p_base + ulong(s)]);
            float pr = v * sfv * p_el;
            prod[e] = pr;
            pv[e] = p_el;
            lsum += pr;
        }} else {{
            prod[e] = 0.0f;
            pv[e] = 0.0f;
        }}
    }}
    {red}
    for (uint e = 0u; e < MAX_E; ++e) {{
        uint s = tid + e * TG;
        if (s < tp) {{
            out[ds1_base + ulong(s)] = Fmt<T>::store(prod[e] - pv[e] * row_sum);
        }}
    }}
}}

template <typename T>
inline void attn_softmax_vjp_reg_impl(
    device const T* gp_in,
    device const T* p,
    device const T* sf,
    device T*       out,
    uint kc, uint gn, uint tp, uint flags, float sf_scalar,
    uint tid, uint simd_lane, uint simd_id, uint row{tg_param})
{{
    bool has_sf = (flags & 1u) != 0;
    uint q = row % gn;
    uint h = row / (kc * gn);

    ulong utp = ulong(tp);
    ulong gp_base = ulong(row) * utp;
    ulong p_base = (ulong(h) * ulong(gn) + ulong(q)) * utp;

    float prod[MAX_E];
    float pv[MAX_E];
    float lsum = 0.0f;
    for (uint e = 0u; e < MAX_E; ++e) {{
        uint s = tid + e * TG;
        if (s < tp) {{
            float g = Fmt<T>::load(gp_in[gp_base + ulong(s)]);
            float p_el = Fmt<T>::load(p[p_base + ulong(s)]);
            float pr = g * p_el;
            prod[e] = pr;
            pv[e] = p_el;
            lsum += pr;
        }} else {{
            prod[e] = 0.0f;
            pv[e] = 0.0f;
        }}
    }}
    {red}
    for (uint e = 0u; e < MAX_E; ++e) {{
        uint s = tid + e * TG;
        if (s < tp) {{
            float sfv = has_sf ? Fmt<T>::load(sf[p_base + ulong(s)]) : sf_scalar;
            out[gp_base + ulong(s)] = Fmt<T>::store((prod[e] - pv[e] * row_sum) * sfv);
        }}
    }}
}}

#define DEFINE_JVP_KERNEL(NAME, T) \\
kernel void NAME( \\
    device const T* ds1 [[buffer(0)]], device const T* ds2 [[buffer(1)]], \\
    device const T* p [[buffer(2)]], device const T* sf [[buffer(3)]], \\
    device T* out [[buffer(4)]], constant uint& kc [[buffer(5)]], \\
    constant uint& gn [[buffer(6)]], constant uint& tp [[buffer(7)]], \\
    constant uint& n_doc [[buffer(8)]], constant uint& s0 [[buffer(9)]], \\
    constant uint& flags [[buffer(10)]], constant float& sf_scalar [[buffer(11)]], \\
    uint tid [[thread_position_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], \\
    uint simd_id [[simdgroup_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {{ \\
    {tg_decl} \\
    attn_softmax_jvp_reg_impl<T>(ds1, ds2, p, sf, out, kc, gn, tp, n_doc, s0, flags, sf_scalar, tid, simd_lane, simd_id, row{tg_arg}); \\
}}

#define DEFINE_VJP_KERNEL(NAME, T) \\
kernel void NAME( \\
    device const T* gp_in [[buffer(0)]], device const T* p [[buffer(1)]], \\
    device const T* sf [[buffer(2)]], device T* out [[buffer(3)]], \\
    constant uint& kc [[buffer(4)]], constant uint& gn [[buffer(5)]], \\
    constant uint& tp [[buffer(6)]], constant uint& flags [[buffer(7)]], \\
    constant float& sf_scalar [[buffer(8)]], \\
    uint tid [[thread_position_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], \\
    uint simd_id [[simdgroup_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {{ \\
    {tg_decl} \\
    attn_softmax_vjp_reg_impl<T>(gp_in, p, sf, out, kc, gn, tp, flags, sf_scalar, tid, simd_lane, simd_id, row{tg_arg}); \\
}}

DEFINE_JVP_KERNEL(attn_sm_jvp_bf16, ushort)
DEFINE_JVP_KERNEL(attn_sm_jvp_fp16, half)
DEFINE_JVP_KERNEL(attn_sm_jvp_fp32, float)
DEFINE_VJP_KERNEL(attn_sm_vjp_bf16, ushort)
DEFINE_VJP_KERNEL(attn_sm_vjp_fp16, half)
DEFINE_VJP_KERNEL(attn_sm_vjp_fp32, float)
"""
    )


_ATTN_SOFTMAX_STREAM_SRC = (
    _ATTN_FMT_HEADER
    + r"""
#define TG 256u

template <typename T>
inline void attn_softmax_jvp_stream_impl(
    device const T* ds1,
    device const T* ds2,
    device const T* p,
    device const T* sf,
    device T*       out,
    uint kc, uint gn, uint tp, uint n_doc, uint s0, uint flags, float sf_scalar,
    uint tid, uint simd_lane, uint simd_id, uint row,
    threadgroup float* tg_sum)
{
    bool has_sf = (flags & 1u) != 0;
    uint q = row % gn;
    uint tmp = row / gn;
    uint k = tmp % kc;
    uint h = tmp / kc;

    ulong utp = ulong(tp);
    ulong hq = ulong(h) * ulong(gn) + ulong(q);
    ulong ds1_base = ulong(row) * utp;
    ulong p_base = hq * utp;
    ulong ds2_base = (hq * ulong(kc) + ulong(k)) * ulong(n_doc);
    uint s1 = s0 + n_doc;

    float lsum = 0.0f;
    for (uint s = tid; s < tp; s += TG) {
        float v = Fmt<T>::load(ds1[ds1_base + ulong(s)]);
        if (s >= s0 && s < s1) {
            v += Fmt<T>::load(ds2[ds2_base + ulong(s - s0)]);
        }
        float sfv = has_sf ? Fmt<T>::load(sf[p_base + ulong(s)]) : sf_scalar;
        float p_el = Fmt<T>::load(p[p_base + ulong(s)]);
        lsum += v * sfv * p_el;
    }
    float ssum = simd_sum(lsum);
    if (simd_lane == 0u) tg_sum[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_sum = tg_sum[0];
    for (uint i = 1u; i < 8u; ++i) row_sum += tg_sum[i];

    for (uint s = tid; s < tp; s += TG) {
        float v = Fmt<T>::load(ds1[ds1_base + ulong(s)]);
        if (s >= s0 && s < s1) {
            v += Fmt<T>::load(ds2[ds2_base + ulong(s - s0)]);
        }
        float sfv = has_sf ? Fmt<T>::load(sf[p_base + ulong(s)]) : sf_scalar;
        float p_el = Fmt<T>::load(p[p_base + ulong(s)]);
        out[ds1_base + ulong(s)] = Fmt<T>::store(p_el * (v * sfv - row_sum));
    }
}

template <typename T>
inline void attn_softmax_vjp_stream_impl(
    device const T* gp_in,
    device const T* p,
    device const T* sf,
    device T*       out,
    uint kc, uint gn, uint tp, uint flags, float sf_scalar,
    uint tid, uint simd_lane, uint simd_id, uint row,
    threadgroup float* tg_sum)
{
    bool has_sf = (flags & 1u) != 0;
    uint q = row % gn;
    uint h = row / (kc * gn);

    ulong utp = ulong(tp);
    ulong gp_base = ulong(row) * utp;
    ulong p_base = (ulong(h) * ulong(gn) + ulong(q)) * utp;

    float lsum = 0.0f;
    for (uint s = tid; s < tp; s += TG) {
        float g = Fmt<T>::load(gp_in[gp_base + ulong(s)]);
        float p_el = Fmt<T>::load(p[p_base + ulong(s)]);
        lsum += g * p_el;
    }
    float ssum = simd_sum(lsum);
    if (simd_lane == 0u) tg_sum[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_sum = tg_sum[0];
    for (uint i = 1u; i < 8u; ++i) row_sum += tg_sum[i];

    for (uint s = tid; s < tp; s += TG) {
        float g = Fmt<T>::load(gp_in[gp_base + ulong(s)]);
        float p_el = Fmt<T>::load(p[p_base + ulong(s)]);
        float sfv = has_sf ? Fmt<T>::load(sf[p_base + ulong(s)]) : sf_scalar;
        out[gp_base + ulong(s)] = Fmt<T>::store(p_el * (g - row_sum) * sfv);
    }
}

#define DEFINE_JVP_STREAM(NAME, T) \
kernel void NAME( \
    device const T* ds1 [[buffer(0)]], device const T* ds2 [[buffer(1)]], \
    device const T* p [[buffer(2)]], device const T* sf [[buffer(3)]], \
    device T* out [[buffer(4)]], constant uint& kc [[buffer(5)]], \
    constant uint& gn [[buffer(6)]], constant uint& tp [[buffer(7)]], \
    constant uint& n_doc [[buffer(8)]], constant uint& s0 [[buffer(9)]], \
    constant uint& flags [[buffer(10)]], constant float& sf_scalar [[buffer(11)]], \
    uint tid [[thread_position_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) { \
    threadgroup float tg_sum[8]; \
    attn_softmax_jvp_stream_impl<T>(ds1, ds2, p, sf, out, kc, gn, tp, n_doc, s0, flags, sf_scalar, tid, simd_lane, simd_id, row, tg_sum); \
}

#define DEFINE_VJP_STREAM(NAME, T) \
kernel void NAME( \
    device const T* gp_in [[buffer(0)]], device const T* p [[buffer(1)]], \
    device const T* sf [[buffer(2)]], device T* out [[buffer(3)]], \
    constant uint& kc [[buffer(4)]], constant uint& gn [[buffer(5)]], \
    constant uint& tp [[buffer(6)]], constant uint& flags [[buffer(7)]], \
    constant float& sf_scalar [[buffer(8)]], \
    uint tid [[thread_position_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) { \
    threadgroup float tg_sum[8]; \
    attn_softmax_vjp_stream_impl<T>(gp_in, p, sf, out, kc, gn, tp, flags, sf_scalar, tid, simd_lane, simd_id, row, tg_sum); \
}

DEFINE_JVP_STREAM(attn_sm_jvp_bf16, ushort)
DEFINE_JVP_STREAM(attn_sm_jvp_fp16, half)
DEFINE_JVP_STREAM(attn_sm_jvp_fp32, float)
DEFINE_VJP_STREAM(attn_sm_vjp_bf16, ushort)
DEFINE_VJP_STREAM(attn_sm_vjp_fp16, half)
DEFINE_VJP_STREAM(attn_sm_vjp_fp32, float)
"""
)


@functools.cache
def _attn_softmax_reg_lib(tg: int, max_e: int) -> Any:
    return torch.mps.compile_shader(_attn_softmax_reg_src(tg, max_e))


@functools.cache
def _attn_softmax_stream_lib() -> Any:
    return torch.mps.compile_shader(_ATTN_SOFTMAX_STREAM_SRC)


@torch.library.custom_op("relp::mps_attn_softmax_jvp", mutates_args=())
def attn_softmax_jvp(
    ds1: torch.Tensor,
    ds2: torch.Tensor,
    p: torch.Tensor,
    sf: torch.Tensor | None,
    sf_scalar: float,
    s0: int,
) -> torch.Tensor:
    """Fused MPS softmax-Jacobian JVP kernel reading native ``dt`` and reducing in FP32."""
    dt = ds1.dtype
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
    flags = 1 if sf is not None else 0
    if tp <= 2048:
        tg = max(32, 1 << (min(tp, 256) - 1).bit_length())
        max_e = 1 if tp <= tg else (2 if tp <= 2 * tg else (4 if tp <= 4 * tg else 8))
        lib = _attn_softmax_reg_lib(tg, max_e)
    else:
        tg = 256
        lib = _attn_softmax_stream_lib()
    fn = {
        torch.bfloat16: lib.attn_sm_jvp_bf16,
        torch.float16: lib.attn_sm_jvp_fp16,
        torch.float32: lib.attn_sm_jvp_fp32,
    }[dt]
    fn(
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
        flags,
        float(sf_scalar),
        threads=(R * tg,),
        group_size=(tg,),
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


@torch.library.custom_op("relp::mps_attn_softmax_vjp", mutates_args=())
def attn_softmax_vjp(
    gp_in: torch.Tensor,
    p: torch.Tensor,
    sf: torch.Tensor | None,
    sf_scalar: float,
) -> torch.Tensor:
    """Fused MPS softmax-Jacobian VJP kernel reading native ``dt`` and reducing in FP32."""
    dt = gp_in.dtype
    gp_c = gp_in.contiguous()
    p_c = p.contiguous()
    sf_c = p_c if sf is None else sf.contiguous()
    hc, kc, gn, tp = (int(s) for s in gp_c.shape)
    out = torch.empty_like(gp_c)
    R = hc * kc * gn
    if R == 0 or tp == 0:
        return out
    flags = 1 if sf is not None else 0
    if tp <= 2048:
        tg = max(32, 1 << (min(tp, 256) - 1).bit_length())
        max_e = 1 if tp <= tg else (2 if tp <= 2 * tg else (4 if tp <= 4 * tg else 8))
        lib = _attn_softmax_reg_lib(tg, max_e)
    else:
        tg = 256
        lib = _attn_softmax_stream_lib()
    fn = {
        torch.bfloat16: lib.attn_sm_vjp_bf16,
        torch.float16: lib.attn_sm_vjp_fp16,
        torch.float32: lib.attn_sm_vjp_fp32,
    }[dt]
    fn(
        gp_c,
        p_c,
        sf_c,
        out,
        kc,
        gn,
        tp,
        flags,
        float(sf_scalar),
        threads=(R * tg,),
        group_size=(tg,),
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


# ------------------------------------------------------------ MoE weighted gather-sum combine

_MOE_COMBINE_SRC = (
    _ATTN_FMT_HEADER
    + r"""
template <typename T>
inline void moe_combine_impl(
    device const int*   inv,
    device const float* w,
    device const T*     y,
    device float*       out,
    uint N, uint B, uint D, uint K,
    uint3 gid)
{
    uint d = gid.x;
    uint n = gid.y;
    uint b = gid.z;
    if (d >= D || n >= N || b >= B) return;
    ulong uB = ulong(B);
    ulong uD = ulong(D);
    ulong uN = ulong(N);
    ulong inv_base = ulong(n) * ulong(K);
    ulong bd_off = ulong(b) * uD + ulong(d);
    float acc = 0.0f;
    for (uint s = 0u; s < K; ++s) {
        ulong row = ulong(uint(inv[inv_base + ulong(s)]));
        acc += Fmt<T>::load(y[row * uB * uD + bd_off]) * w[inv_base + ulong(s)];
    }
    out[(ulong(b) * uN + ulong(n)) * uD + ulong(d)] = acc;
}

#define DEFINE_MOE_COMBINE(NAME, T) \
kernel void NAME( \
    device const int* inv [[buffer(0)]], device const float* w [[buffer(1)]], \
    device const T* y [[buffer(2)]], device float* out [[buffer(3)]], \
    constant uint& N [[buffer(4)]], constant uint& B [[buffer(5)]], \
    constant uint& D [[buffer(6)]], constant uint& K [[buffer(7)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    moe_combine_impl<T>(inv, w, y, out, N, B, D, K, gid); \
}

DEFINE_MOE_COMBINE(moe_combine_bf16, ushort)
DEFINE_MOE_COMBINE(moe_combine_fp16, half)
DEFINE_MOE_COMBINE(moe_combine_fp32, float)
"""
)


@functools.cache
def _moe_combine_lib() -> Any:
    return torch.mps.compile_shader(_MOE_COMBINE_SRC)


@torch.library.custom_op("relp::mps_moe_combine", mutates_args=())
def moe_combine(inv: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Weighted gather-sum over MoE slots on MPS, returning ``[b, N, D]`` FP32."""
    N, K = int(inv.shape[0]), int(inv.shape[1])
    b, D = int(y.shape[1]), int(y.shape[2])
    out = torch.empty((b, N, D), device=y.device, dtype=torch.float32)
    if N == 0 or b == 0 or D == 0:
        return out
    if K == 0:
        out.zero_()
        return out
    inv_c = inv.to(torch.int32).contiguous()
    w_c = w.float().contiguous()
    y_c = y.contiguous()
    lib = _moe_combine_lib()
    fn = {
        torch.bfloat16: lib.moe_combine_bf16,
        torch.float16: lib.moe_combine_fp16,
        torch.float32: lib.moe_combine_fp32,
    }[y_c.dtype]
    fn(inv_c, w_c, y_c, out, N, b, D, K, threads=(D, N, b))
    return out


@moe_combine.register_fake
def _moe_combine_fake(inv: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return y.new_empty((y.shape[1], inv.shape[0], y.shape[2]), dtype=torch.float32)


__all__ = [
    "attn_softmax_jvp",
    "attn_softmax_vjp",
    "available",
    "build_rows",
    "delta_lw",
    "delta_sides",
    "looks_softmax_quad",
    "moe_combine",
    "stats_and_hist",
    "supports_delta_sides",
    "unit_tril_inv",
]
