"""KL divergence, zero-allocation hidden-state KL, and scalar R^2 metrics (pure PyTorch + optional Triton).

All functions handle 2D ``[N, d]`` / ``[N, V]`` and 3D ``[B, T, d]`` / ``[B, T, V]`` tensors cleanly
across CPU, MPS, and CUDA in fp32, bf16, fp16, and fp64 (CPU/CUDA) without ever materializing
full ``[N, V]`` logits simultaneously in the hidden-state KL path.
"""

from __future__ import annotations

import math
import weakref
from collections import OrderedDict
from typing import Any

import torch
import torch.nn.functional as F
from relp._device import f64_device, no_tf32

from rslens.hessian import _safe_to

_READS_F32_CACHE_MAX: int = 2
_READS_F32_CACHE_MAX_BYTES: int = 512 * (1 << 20)
_VOCAB_CHUNK_BYTES: int = 256 * (1 << 20)
_LOGIT_CHUNK_BYTES: int = 256 * (1 << 20)
_READS_F32_CACHE: OrderedDict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], torch.Tensor, int]] = OrderedDict()

_triton: Any = None
_tl: Any = None
_HAS_TRITON: bool = False
try:
    import triton as _triton  # type: ignore[import-not-found]
    import triton.language as _tl  # type: ignore[import-not-found]

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    pass


def _default_pos_chunk(vocab: int, pos_chunk: int | None, *, elem_bytes: int = 4) -> int:
    """Resolve position chunk size, scaling inversely with ``vocab`` to cap per-chunk logit temp at ~256 MiB."""
    if pos_chunk is not None:
        return max(1, int(pos_chunk))
    if vocab <= 0:
        return 1024
    return max(1, min(1024, _LOGIT_CHUNK_BYTES // max(1, vocab * elem_bytes)))


def _reads_f32_cached(reads: torch.Tensor) -> torch.Tensor:
    """Return a float32 view/copy of ``reads``, caching up to 2 recent matrices within a 512 MiB budget."""
    if reads.dtype == torch.float32:
        return reads.detach()
    if reads.is_inference():
        return reads.detach().float()
    key = (
        id(reads),
        int(reads.data_ptr()),
        tuple(reads.shape),
        tuple(reads.stride()),
        reads.device,
        reads.dtype,
        int(reads._version),
    )
    entry = _READS_F32_CACHE.get(key)
    if entry is not None:
        ref, cached, _nbytes = entry
        if ref() is reads:
            _READS_F32_CACHE.move_to_end(key)
            return cached
        _READS_F32_CACHE.pop(key, None)

    with torch.inference_mode(False), torch.no_grad():
        out = reads.detach().float()
    nbytes = int(out.numel()) * int(out.element_size())
    if nbytes > _READS_F32_CACHE_MAX_BYTES:
        return out
    try:
        ref = weakref.ref(reads, lambda _r, k=key: _READS_F32_CACHE.pop(k, None))
    except TypeError:
        return out
    _READS_F32_CACHE[key] = (ref, out, nbytes)
    _READS_F32_CACHE.move_to_end(key)
    total_bytes = sum(item[2] for item in _READS_F32_CACHE.values())
    while len(_READS_F32_CACHE) > _READS_F32_CACHE_MAX or (
        len(_READS_F32_CACHE) > 1 and total_bytes > _READS_F32_CACHE_MAX_BYTES
    ):
        _, (_, _, dropped_bytes) = _READS_F32_CACHE.popitem(last=False)
        total_bytes -= dropped_bytes
    return out


_logsumexp_row_kernel: Any = None
if _HAS_TRITON:  # pragma: no cover (CUDA-only Triton kernel)

    @_triton.jit
    def _logsumexp_row_kernel(
        X_ptr,  # pyright: ignore[reportMissingParameterType]
        out_ptr,  # pyright: ignore[reportMissingParameterType]
        stride_m,  # pyright: ignore[reportMissingParameterType]
        V,  # pyright: ignore[reportMissingParameterType]
        BLOCK_V: _tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]
    ) -> None:
        row = _tl.program_id(0).to(_tl.int64)
        row_ptr = X_ptr + row * stride_m
        m_i = _tl.full((), float("-inf"), _tl.float32)
        s_i = _tl.full((), 0.0, _tl.float32)
        offs_base = _tl.arange(0, BLOCK_V)
        for start in range(0, V, BLOCK_V):
            offs = start + offs_base
            mask = offs < V
            x = _tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(_tl.float32)
            m_blk = _tl.max(x, axis=0)
            m_new = _tl.maximum(m_i, m_blk)
            m_safe = _tl.where(m_new == -float("inf"), 0.0, m_new)
            diff_m = _tl.where((m_safe == float("inf")) & (m_i == float("inf")), 0.0, m_i - m_safe)
            diff_x = _tl.where((m_safe == float("inf")) & (x == float("inf")), 0.0, x - m_safe)
            s_i = s_i * _tl.exp(diff_m) + _tl.sum(
                _tl.where(mask, _tl.exp(diff_x), 0.0), axis=0
            )
            m_i = m_new
        _tl.store(out_ptr + row, m_i + _tl.log(s_i))


def logsumexp_f32(lc: torch.Tensor) -> torch.Tensor:
    """Row-wise FP32 logsumexp without materializing an FP32 copy of BF16/FP16 on CUDA+Triton."""
    if (
        _HAS_TRITON
        and _triton is not None
        and lc.device.type == "cuda"
        and lc.dtype in (torch.bfloat16, torch.float16)
        and lc.ndim == 2
        and lc.is_contiguous()
    ):
        m_rows, vocab = int(lc.shape[0]), int(lc.shape[1])
        if m_rows == 0 or vocab == 0:
            return torch.logsumexp(lc.float(), dim=-1)
        out = torch.empty(m_rows, dtype=torch.float32, device=lc.device)
        block_v = 4096 if vocab >= 4096 else max(128, int(_triton.next_power_of_2(vocab)))
        with torch.cuda.device(lc.device):
            _logsumexp_row_kernel[(m_rows,)](lc, out, lc.stride(0), vocab, BLOCK_V=block_v)
        return out
    return torch.logsumexp(lc.float(), dim=-1)


def _clamp_nonneg(x: float) -> float:
    """Clamp negative rounding dust to ``0.0`` while preserving ``NaN``."""
    return float("nan") if math.isnan(x) else max(0.0, x)


def _tail_k(n_tok: int, tail_q: float) -> int:
    """Count of worst positions in the upper ``(1 - tail_q)`` tail (CVaR)."""
    frac = max(0.0, min(1.0, round(1.0 - float(tail_q), 12)))
    return max(1, min(n_tok, int(math.ceil(frac * n_tok))))


def _select_mask_indices(
    tensor: torch.Tensor,
    pos_mask: torch.Tensor | None,
    *,
    last_dim_size: int | None = None,
) -> torch.Tensor | None:
    """Return a validated 1D boolean mask on ``tensor.device`` (preserving all-False masks)."""
    if pos_mask is None:
        return None
    m = pos_mask.detach().to(device=tensor.device, dtype=torch.bool)
    n_pos = int(tensor.shape[:-1].numel()) if last_dim_size is not None else int(tensor.numel())
    m_flat = m.reshape(-1)
    if int(m_flat.numel()) != n_pos:
        raise ValueError(
            f"pos_mask size {int(m_flat.numel())} does not match leading position count {n_pos}"
        )
    return m_flat


@torch.no_grad()
def scalar_r2(
    ref: torch.Tensor,
    pred: torch.Tensor,
    *,
    pos_mask: torch.Tensor | None = None,
) -> float:
    """Exact scalar regression R^2 (``1 - SS_res / SS_tot``) across CPU, MPS, and CUDA."""
    yt = ref.detach().reshape(-1)
    yp = pred.detach().reshape(-1)
    if int(yt.numel()) != int(yp.numel()):
        raise ValueError(f"scalar_r2 size mismatch: ref has {int(yt.numel())}, pred has {int(yp.numel())}")
    if pos_mask is not None:
        m = _select_mask_indices(yt, pos_mask)
        if m is not None:
            yt = yt[m]
            yp = yp[m.to(device=yp.device)]
    if int(yt.numel()) == 0:
        return 1.0
    work = f64_device(yt.device)
    yt64 = _safe_to(yt, work, torch.float64)
    yp64 = _safe_to(yp, work, torch.float64)
    ss_tot_t = ((yt64 - yt64.mean()) ** 2).sum()
    ss_res_t = ((yt64 - yp64) ** 2).sum()
    if work.type != "cpu":
        ss_tot, ss_res = torch.stack((ss_tot_t, ss_res_t)).cpu().tolist()
    else:
        ss_tot = float(ss_tot_t.item())
        ss_res = float(ss_res_t.item())
    if ss_tot <= 1e-30:
        return 1.0 if ss_res <= 1e-30 else 0.0
    return float(1.0 - ss_res / ss_tot)


@torch.no_grad()
def precompute_lse(
    logits: torch.Tensor,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Precompute row-wise ``logsumexp(logits, dim=-1, keepdim=True)`` in FP32 (or FP64 on CPU/CUDA FP64).

    Preserves leading shape: ``[N, V] -> [N, 1]``, ``[B, T, V] -> [B, T, 1]``.
    """
    lg = logits.detach()
    lead_shape = lg.shape[:-1]
    vocab = int(lg.shape[-1])
    flat = lg.reshape(int(lead_shape.numel()), vocab)
    n_tok = int(flat.shape[0])
    dev = lg.device
    use_f64 = dev.type != "mps" and flat.dtype == torch.float64
    out_dt = torch.float64 if use_f64 else torch.float32
    if n_tok == 0:
        return torch.empty((*lead_shape, 1), dtype=out_dt, device=dev)
    if chunk_size is None:
        use_triton = (
            _HAS_TRITON
            and _triton is not None
            and dev.type == "cuda"
            and flat.dtype in (torch.bfloat16, torch.float16)
            and flat.is_contiguous()
        )
        if use_triton:
            step = 256
        elif dev.type == "mps":
            step = 32
        else:
            step = _default_pos_chunk(vocab, None, elem_bytes=8 if use_f64 else 4)
    else:
        step = max(1, int(chunk_size))
    out = torch.empty((n_tok, 1), dtype=out_dt, device=dev)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        chunk = flat[s:e]
        if use_f64:
            out[s:e, 0] = torch.logsumexp(chunk, dim=-1)
        else:
            out[s:e, 0] = logsumexp_f32(chunk)
    return out.reshape(*lead_shape, 1)


@torch.no_grad()
def _kl_vec_impl(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    *,
    ref_lse: torch.Tensor | None = None,
    pos_chunk: int | None = None,
    pos_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    ref_t = ref_logits.detach()
    cand_t = cand_logits.detach()
    vocab = int(ref_t.shape[-1])
    if int(cand_t.shape[-1]) != vocab:
        raise ValueError(f"vocab mismatch: ref {vocab} vs cand {int(cand_t.shape[-1])}")
    dev = ref_t.device
    ref_flat = ref_t.reshape(int(ref_t.shape[:-1].numel()), vocab)
    cand_flat = cand_t.reshape(int(cand_t.shape[:-1].numel()), vocab)
    n_total = int(ref_flat.shape[0])
    if int(cand_flat.shape[0]) != n_total:
        raise ValueError(f"position count mismatch: ref {n_total} vs cand {int(cand_flat.shape[0])}")
    use_f64 = dev.type != "mps" and ref_flat.dtype == torch.float64 and cand_flat.dtype == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32

    lse_flat: torch.Tensor | None = None
    if ref_lse is not None:
        lse_flat = ref_lse.detach().reshape(n_total, 1)

    if pos_idx is not None:
        idx_ref = pos_idx.to(device=dev, dtype=torch.long)
        idx_cand: torch.Tensor | None = idx_ref if cand_flat.device == dev else idx_ref.to(device=cand_flat.device)
        idx_lse: torch.Tensor | None = (
            None if lse_flat is None else (idx_ref if lse_flat.device == dev else idx_ref.to(device=lse_flat.device))
        )
        n_tok = int(idx_ref.numel())
    else:
        idx_ref = None
        idx_cand = None
        idx_lse = None
        n_tok = n_total

    if n_tok == 0:
        return torch.empty(0, dtype=calc_dt, device=dev)

    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=(8 if use_f64 else 4) * 3)
    out = torch.empty(n_tok, dtype=calc_dt, device=dev)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        if idx_ref is not None:
            assert idx_cand is not None
            rc = _safe_to(ref_flat.index_select(0, idx_ref[s:e]), dev, calc_dt)
            if lse_flat is not None:
                assert idx_lse is not None
                lc_ref = _safe_to(lse_flat.index_select(0, idx_lse[s:e]), dev, calc_dt)
                lp = rc - lc_ref
            else:
                lp = F.log_softmax(rc, dim=-1)
            del rc
            cc = _safe_to(cand_flat.index_select(0, idx_cand[s:e]), dev, calc_dt)
        else:
            rc = _safe_to(ref_flat[s:e], dev, calc_dt)
            if lse_flat is not None:
                lc_ref = _safe_to(lse_flat[s:e], dev, calc_dt)
                lp = rc - lc_ref
            else:
                lp = F.log_softmax(rc, dim=-1)
            del rc
            cc = _safe_to(cand_flat[s:e], dev, calc_dt)
        lq = F.log_softmax(cc, dim=-1)
        del cc
        p = lp.exp()
        lp.sub_(lq)
        del lq
        lp.mul_(p)
        lp.masked_fill_(p == 0.0, 0.0)
        del p
        out[s:e] = lp.sum(dim=-1).clamp_min(0.0)
    return out


@torch.no_grad()
def kl_vec(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    *,
    ref_lse: torch.Tensor | None = None,
    pos_chunk: int | None = None,
) -> torch.Tensor:
    """Exact per-position ``KL(p_ref || p_cand)`` as a 1D ``[N]`` tensor on ``ref_logits.device``."""
    return _kl_vec_impl(ref_logits, cand_logits, ref_lse=ref_lse, pos_chunk=pos_chunk)


@torch.no_grad()
def kl_stats(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    *,
    tail_q: float = 0.99,
    ref_lse: torch.Tensor | None = None,
    pos_mask: torch.Tensor | None = None,
    pos_chunk: int | None = None,
) -> tuple[float, float]:
    """Return ``(mean_kl, tail_kl)`` from logits with at most one device-to-host sync."""
    ref_t = ref_logits.detach()
    cand_t = cand_logits.detach()
    vocab = int(ref_t.shape[-1])
    pos_idx: torch.Tensor | None = None
    if pos_mask is not None:
        m = _select_mask_indices(ref_t, pos_mask, last_dim_size=vocab)
        if m is not None:
            pos_idx = m.nonzero(as_tuple=False).squeeze(1)
    kv = _kl_vec_impl(ref_t, cand_t, ref_lse=ref_lse, pos_chunk=pos_chunk, pos_idx=pos_idx)
    n_tok = int(kv.numel())
    if n_tok == 0:
        return 0.0, 0.0
    k_top = _tail_k(n_tok, tail_q)
    mean_t = kv.mean()
    tail_t = kv.topk(k_top, sorted=False).values.mean()
    if kv.device.type != "cpu":
        m_val, t_val = torch.stack((mean_t, tail_t)).cpu().tolist()
        return _clamp_nonneg(float(m_val)), _clamp_nonneg(float(t_val))
    return _clamp_nonneg(float(mean_t.item())), _clamp_nonneg(float(tail_t.item()))


def _can_cuda_tc_mm(hf: torch.Tensor, reads: torch.Tensor, calc_dt: torch.dtype) -> bool:
    """Whether CUDA Tensor-Core ``torch.mm(hc, reads.T, out_dtype=float32)`` applies losslessly."""
    return (
        reads.device.type == "cuda"
        and calc_dt == torch.float32
        and reads.dtype in (torch.bfloat16, torch.float16)
        and hf.dtype == reads.dtype
    )


def _should_chunk_reads(reads: torch.Tensor, calc_dt: torch.dtype) -> bool:
    """Whether ``reads`` needs vocab-chunked upcasting instead of materializing a full ``calc_dt`` copy."""
    if reads.dtype == calc_dt:
        return False
    if reads.device.type == "mps":
        return True
    elem_bytes = 8 if calc_dt == torch.float64 else 4
    return int(reads.numel()) * elem_bytes > _READS_F32_CACHE_MAX_BYTES


def _reads_vocab_chunk(d: int, calc_dt: torch.dtype) -> int:
    """Vocab rows per chunk keeping cast ``reads`` slices bounded (~256 MiB, <=16384 rows)."""
    elem_bytes = 8 if calc_dt == torch.float64 else 4
    budget = min(_VOCAB_CHUNK_BYTES, max(1, _READS_F32_CACHE_MAX_BYTES // 2))
    return max(1, min(16384, budget // max(1, d * elem_bytes)))


def _online_lse_chunk(
    hc: torch.Tensor,
    reads: torch.Tensor,
    calc_dt: torch.dtype,
    v_step: int,
) -> torch.Tensor:
    """Exact row-wise ``logsumexp(hc @ reads.T, dim=-1)`` chunked along vocab without upcasting all of ``reads``."""
    vocab = int(reads.shape[0])
    m_rows = int(hc.shape[0])
    dev = hc.device
    if vocab == 0:
        return torch.full((m_rows,), float("-inf"), dtype=calc_dt, device=dev)
    lse_acc: torch.Tensor | None = None
    with no_tf32():
        for v0 in range(0, vocab, v_step):
            v1 = min(vocab, v0 + v_step)
            w_blk = _safe_to(reads[v0:v1].detach(), dev, calc_dt)
            blk_lse = torch.logsumexp(hc @ w_blk.T, dim=-1)
            lse_acc = blk_lse if lse_acc is None else torch.logaddexp(lse_acc, blk_lse)
    assert lse_acc is not None
    return lse_acc


def _online_ref_chunk(
    hc: torch.Tensor,
    reads: torch.Tensor,
    cand_reads: torch.Tensor | None,
    calc_dt: torch.dtype,
    v_step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-pass shift-invariant ``(H_ref, E_ref_w)`` chunked along vocab."""
    vocab = int(reads.shape[0])
    m_rows = int(hc.shape[0])
    d_cand = int(reads.shape[1]) if cand_reads is None else int(cand_reads.shape[1])
    dev = hc.device
    if vocab == 0:
        return (
            torch.zeros(m_rows, dtype=calc_dt, device=dev),
            torch.zeros((m_rows, d_cand), dtype=calc_dt, device=dev),
        )
    m_acc: torch.Tensor | None = None
    z_acc: torch.Tensor | None = None
    a_acc: torch.Tensor | None = None
    e_acc: torch.Tensor | None = None
    with no_tf32():
        for v0 in range(0, vocab, v_step):
            v1 = min(vocab, v0 + v_step)
            w_blk = _safe_to(reads[v0:v1].detach(), dev, calc_dt)
            w_cand_blk = (
                w_blk
                if cand_reads is None
                else _safe_to(cand_reads[v0:v1].detach(), dev, calc_dt)
            )
            lc = hc @ w_blk.T
            blk_max = lc.max(dim=-1).values
            if m_acc is None or z_acc is None or a_acc is None or e_acc is None:
                safe = torch.where(torch.isfinite(blk_max), blk_max, torch.zeros_like(blk_max))
                lc.sub_(safe[:, None])
                w = torch.exp(lc)
                lc.mul_(w).masked_fill_(w == 0.0, 0.0)
                m_acc = blk_max
                z_acc = w.sum(dim=-1)
                a_acc = lc.sum(dim=-1)
                e_acc = w @ w_cand_blk
            else:
                new_max = torch.maximum(m_acc, blk_max)
                safe = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
                prev_fin = torch.isfinite(m_acc)
                delta = torch.where(prev_fin, m_acc - safe, torch.zeros_like(safe))
                alpha = torch.where(prev_fin, torch.exp(delta), torch.zeros_like(safe))
                safe_delta = torch.where(alpha > 0.0, delta, torch.zeros_like(delta))
                lc.sub_(safe[:, None])
                w = torch.exp(lc)
                lc.mul_(w).masked_fill_(w == 0.0, 0.0)
                a_acc = alpha * (a_acc + safe_delta * z_acc) + lc.sum(dim=-1)
                z_acc = alpha * z_acc + w.sum(dim=-1)
                e_acc = alpha[:, None] * e_acc + (w @ w_cand_blk)
                m_acc = new_max
    assert z_acc is not None and a_acc is not None and e_acc is not None
    ent = (torch.log(z_acc) - a_acc / z_acc).clamp_min(0.0)
    expw = e_acc / z_acc[:, None]
    return ent, expw


def _online_lse_vocab_outer(
    hf: torch.Tensor,
    reads: torch.Tensor,
    calc_dt: torch.dtype,
    v_step: int,
    pos_step: int,
) -> torch.Tensor:
    """Exact row-wise ``logsumexp(hf @ reads.T, dim=-1)`` casting each vocab slice of ``reads`` once."""
    vocab = int(reads.shape[0])
    n_tok = int(hf.shape[0])
    dev = reads.device
    if n_tok == 0:
        return torch.empty(0, dtype=calc_dt, device=dev)
    if vocab == 0:
        return torch.full((n_tok,), float("-inf"), dtype=calc_dt, device=dev)
    lse_acc = torch.empty(n_tok, dtype=calc_dt, device=dev)
    with no_tf32():
        for v0 in range(0, vocab, v_step):
            v1 = min(vocab, v0 + v_step)
            w_blk_T = _safe_to(reads[v0:v1].detach(), dev, calc_dt).T
            for s in range(0, n_tok, pos_step):
                e = min(n_tok, s + pos_step)
                hc = _safe_to(hf[s:e], dev, calc_dt)
                blk_lse = torch.logsumexp(hc @ w_blk_T, dim=-1)
                if v0 == 0:
                    lse_acc[s:e] = blk_lse
                else:
                    lse_acc[s:e] = torch.logaddexp(lse_acc[s:e], blk_lse)
    return lse_acc


def _online_ref_vocab_outer(
    hf: torch.Tensor,
    reads: torch.Tensor,
    cand_reads: torch.Tensor | None,
    calc_dt: torch.dtype,
    v_step: int,
    pos_step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-pass shift-invariant ``(H_ref, E_ref_w)`` casting each vocab slice of ``reads`` once."""
    vocab = int(reads.shape[0])
    n_tok = int(hf.shape[0])
    d_cand = int(reads.shape[1]) if cand_reads is None else int(cand_reads.shape[1])
    dev = reads.device
    if n_tok == 0:
        return (
            torch.empty(0, dtype=calc_dt, device=dev),
            torch.empty((0, d_cand), dtype=calc_dt, device=dev),
        )
    if vocab == 0:
        return (
            torch.zeros(n_tok, dtype=calc_dt, device=dev),
            torch.zeros((n_tok, d_cand), dtype=calc_dt, device=dev),
        )
    use_tc = _can_cuda_tc_mm(hf, reads, calc_dt)
    m_acc = torch.empty(n_tok, dtype=calc_dt, device=dev)
    z_acc = torch.empty(n_tok, dtype=calc_dt, device=dev)
    a_acc = torch.empty(n_tok, dtype=calc_dt, device=dev)
    e_acc = torch.empty((n_tok, d_cand), dtype=calc_dt, device=dev)
    with no_tf32():
        for v0 in range(0, vocab, v_step):
            v1 = min(vocab, v0 + v_step)
            w_raw = reads[v0:v1].detach()
            if use_tc:
                w_blk_T = w_raw.T
                w_cand_blk = (
                    _safe_to(w_raw, dev, calc_dt)
                    if cand_reads is None
                    else _safe_to(cand_reads[v0:v1].detach(), dev, calc_dt)
                )
            else:
                w_blk = _safe_to(w_raw, dev, calc_dt)
                w_blk_T = w_blk.T
                w_cand_blk = (
                    w_blk
                    if cand_reads is None
                    else _safe_to(cand_reads[v0:v1].detach(), dev, calc_dt)
                )
            for s in range(0, n_tok, pos_step):
                e = min(n_tok, s + pos_step)
                if use_tc:
                    hc_tc = _safe_to(hf[s:e], dev, reads.dtype)
                    lc = torch.mm(hc_tc, w_blk_T, out_dtype=torch.float32)
                else:
                    hc = _safe_to(hf[s:e], dev, calc_dt)
                    lc = hc @ w_blk_T
                blk_max = lc.max(dim=-1).values
                if v0 == 0:
                    safe = torch.where(torch.isfinite(blk_max), blk_max, torch.zeros_like(blk_max))
                    lc.sub_(safe[:, None])
                    w = torch.exp(lc)
                    lc.mul_(w).masked_fill_(w == 0.0, 0.0)
                    m_acc[s:e] = blk_max
                    z_acc[s:e] = w.sum(dim=-1)
                    a_acc[s:e] = lc.sum(dim=-1)
                    e_acc[s:e] = w @ w_cand_blk
                else:
                    m_prev = m_acc[s:e]
                    z_prev = z_acc[s:e]
                    new_max = torch.maximum(m_prev, blk_max)
                    safe = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
                    prev_fin = torch.isfinite(m_prev)
                    delta = torch.where(prev_fin, m_prev - safe, torch.zeros_like(safe))
                    alpha = torch.where(prev_fin, torch.exp(delta), torch.zeros_like(safe))
                    safe_delta = torch.where(alpha > 0.0, delta, torch.zeros_like(delta))
                    lc.sub_(safe[:, None])
                    w = torch.exp(lc)
                    lc.mul_(w).masked_fill_(w == 0.0, 0.0)
                    a_acc[s:e] = alpha * (a_acc[s:e] + safe_delta * z_prev) + lc.sum(dim=-1)
                    z_acc[s:e] = alpha * z_prev + w.sum(dim=-1)
                    e_acc[s:e].mul_(alpha[:, None]).addmm_(w, w_cand_blk)
                    m_acc[s:e] = new_max
    ent = (torch.log(z_acc) - a_acc / z_acc).clamp_min(0.0)
    e_acc.div_(z_acc[:, None])
    return ent, e_acc


@torch.no_grad()
def precompute_hidden_kl_ref(
    ref_logits: torch.Tensor,
    reads: torch.Tensor,
    *,
    pos_chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(H_ref, E_ref_w)`` from ``ref_logits`` where ``H_ref = -sum p log p`` and ``E_ref_w = p @ W_U``.

    Preserves leading shape (``[N]``/``[N, d]`` or ``[B, T]``/``[B, T, d]``).
    """
    lg = ref_logits.detach()
    lead_shape = lg.shape[:-1]
    vocab = int(lg.shape[-1])
    if int(reads.shape[0]) != vocab:
        raise ValueError(f"vocab mismatch: ref_logits {vocab} vs reads {int(reads.shape[0])}")
    d = int(reads.shape[1])
    dev = reads.device
    use_f64 = dev.type != "mps" and reads.dtype == torch.float64 and lg.dtype == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32
    chunk_vocab = _should_chunk_reads(reads, calc_dt)
    wu = None if chunk_vocab else (reads.detach() if use_f64 else _reads_f32_cached(reads))
    v_step = _reads_vocab_chunk(d, calc_dt) if chunk_vocab else vocab
    flat = lg.reshape(int(lead_shape.numel()), vocab)
    n_tok = int(flat.shape[0])
    ref_ent = torch.empty(n_tok, dtype=calc_dt, device=dev)
    ref_expw = torch.empty((n_tok, d), dtype=calc_dt, device=dev)
    if n_tok == 0:
        return ref_ent.reshape(lead_shape), ref_expw.reshape(*lead_shape, d)
    if vocab == 0:
        ref_ent.zero_()
        ref_expw.zero_()
        return ref_ent.reshape(lead_shape), ref_expw.reshape(*lead_shape, d)
    if wu is None:
        # Vocab-outer loop casts each reads slice once instead of ceil(n_tok / step) times.
        lse = _safe_to(precompute_lse(flat).squeeze(-1), dev, calc_dt)
        ref_ent.zero_()
        ref_expw.zero_()
        pos_step = _default_pos_chunk(v_step, pos_chunk, elem_bytes=8 if use_f64 else 4)
        with no_tf32():
            for v0 in range(0, vocab, v_step):
                v1 = min(vocab, v0 + v_step)
                w_blk = _safe_to(reads[v0:v1].detach(), dev, calc_dt)
                for s in range(0, n_tok, pos_step):
                    e = min(n_tok, s + pos_step)
                    lp = _safe_to(flat[s:e, v0:v1], dev, calc_dt) - lse[s:e, None]
                    p = lp.exp()
                    lp.mul_(p).masked_fill_(p == 0.0, 0.0)
                    ref_ent[s:e].sub_(lp.sum(dim=-1))
                    ref_expw[s:e].addmm_(p, w_blk)
        ref_ent.clamp_min_(0.0)
        return ref_ent.reshape(lead_shape), ref_expw.reshape(*lead_shape, d)

    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)
    with no_tf32():
        for s in range(0, n_tok, step):
            e = min(n_tok, s + step)
            rc = _safe_to(flat[s:e], dev, calc_dt)
            lp = F.log_softmax(rc, dim=-1)
            p = lp.exp()
            lp.mul_(p)
            lp.masked_fill_(p == 0.0, 0.0)
            ref_ent[s:e] = -lp.sum(dim=-1)
            ref_expw[s:e] = p @ wu
    return ref_ent.reshape(lead_shape), ref_expw.reshape(*lead_shape, d)


@torch.no_grad()
def precompute_hidden_kl_ref_from_hidden(
    ref_hidden: torch.Tensor,
    reads: torch.Tensor,
    *,
    cand_reads: torch.Tensor | None = None,
    pos_chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(H_ref, E_ref_w)`` directly from post-norm ``ref_hidden`` without full ``[N, V]`` logits.

    ``H_ref = -sum_v p_v log p_v >= 0`` and ``E_ref_w = sum_v p_v W_U_cand[v]``, where
    ``W_U_cand`` defaults to ``reads`` or uses ``cand_reads`` when candidate hidden states live
    in a different frame/width. Preserves leading shape.
    """
    h_t = ref_hidden.detach()
    lead_shape = h_t.shape[:-1]
    vocab = int(reads.shape[0])
    d_ref = int(reads.shape[1])
    if int(h_t.shape[-1]) != d_ref:
        raise ValueError(f"hidden dim mismatch: ref_hidden {int(h_t.shape[-1])} vs reads {d_ref}")
    if cand_reads is not None and int(cand_reads.shape[0]) != vocab:
        raise ValueError(f"vocab mismatch: reads {vocab} vs cand_reads {int(cand_reads.shape[0])}")
    dev = reads.device
    dt = reads.dtype
    use_f64 = dev.type != "mps" and dt == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32
    d_cand = d_ref if cand_reads is None else int(cand_reads.shape[1])

    hf = h_t.reshape(-1, d_ref)
    n_tok = int(hf.shape[0])

    chunk_vocab = _should_chunk_reads(reads, calc_dt) or (
        cand_reads is not None and _should_chunk_reads(cand_reads, calc_dt)
    )
    if chunk_vocab:
        v_step = _reads_vocab_chunk(max(d_ref, d_cand), calc_dt)
        step = _default_pos_chunk(v_step, pos_chunk, elem_bytes=8 if use_f64 else 4)
        ref_ent, ref_expw = _online_ref_vocab_outer(hf, reads, cand_reads, calc_dt, v_step, step)
        return ref_ent.reshape(lead_shape), ref_expw.reshape(*lead_shape, d_cand)

    ref_ent = torch.empty(n_tok, dtype=calc_dt, device=dev)
    ref_expw = torch.empty((n_tok, d_cand), dtype=calc_dt, device=dev)

    use_tc = _can_cuda_tc_mm(hf, reads, calc_dt)
    wu_t = None if use_tc else (reads.detach() if use_f64 else _reads_f32_cached(reads))
    wu_T = reads.detach().T if use_tc else wu_t.T  # type: ignore[union-attr]
    if cand_reads is None:
        wu_cand_acc = _reads_f32_cached(reads) if wu_t is None else wu_t
    elif (not use_f64) and cand_reads.device == dev:
        wu_cand_acc = _reads_f32_cached(cand_reads)
    else:
        wu_cand_acc = _safe_to(cand_reads.detach(), dev, calc_dt)

    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)
    with no_tf32():
        for s in range(0, n_tok, step):
            e = min(n_tok, s + step)
            if use_tc:
                hc_tc = _safe_to(hf[s:e], dev, reads.dtype)
                lc = torch.mm(hc_tc, wu_T, out_dtype=torch.float32)
            else:
                hc = _safe_to(hf[s:e], dev, calc_dt)
                lc = hc @ wu_T
            lp = F.log_softmax(lc, dim=-1)
            p = lp.exp()
            lp.mul_(p)
            lp.masked_fill_(p == 0.0, 0.0)
            ref_ent[s:e] = -lp.sum(dim=-1)
            ref_expw[s:e] = p @ wu_cand_acc
    return ref_ent.reshape(lead_shape), ref_expw.reshape(*lead_shape, d_cand)


@torch.no_grad()
def hidden_lse(
    cand_hidden: torch.Tensor,
    reads: torch.Tensor,
    *,
    pos_chunk: int | None = None,
) -> torch.Tensor:
    """Compute exact 1D ``[N]`` ``logsumexp(h_cand @ W_U^T, dim=-1)`` chunked over ``pos_chunk``."""
    dev = reads.device
    dt = reads.dtype
    vocab, d = int(reads.shape[0]), int(reads.shape[1])
    h_t = cand_hidden.detach()
    if int(h_t.shape[-1]) != d:
        raise ValueError(f"hidden dim mismatch: cand_hidden {int(h_t.shape[-1])} vs reads {d}")
    hf = h_t.reshape(-1, d)
    n_tok = int(hf.shape[0])
    use_f64 = dev.type != "mps" and dt == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32
    if n_tok == 0:
        return torch.empty(0, dtype=calc_dt, device=dev)

    use_tc = _can_cuda_tc_mm(hf, reads, calc_dt)
    if (not use_tc) and _should_chunk_reads(reads, calc_dt):
        v_step = _reads_vocab_chunk(d, calc_dt)
        step = _default_pos_chunk(v_step, pos_chunk, elem_bytes=8 if use_f64 else 4)
        return _online_lse_vocab_outer(hf, reads, calc_dt, v_step, step)

    out = torch.empty(n_tok, dtype=calc_dt, device=dev)
    wu_T = reads.detach().T if use_tc else (reads.detach() if use_f64 else _reads_f32_cached(reads)).T
    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)
    with no_tf32():
        for s in range(0, n_tok, step):
            e = min(n_tok, s + step)
            if use_tc:
                hc_tc = _safe_to(hf[s:e], dev, reads.dtype)
                lc = torch.mm(hc_tc, wu_T, out_dtype=torch.float32)
            else:
                hc = _safe_to(hf[s:e], dev, calc_dt)
                lc = hc @ wu_T
            out[s:e] = torch.logsumexp(lc, dim=-1)
    return out


@torch.no_grad()
def kl_vec_hidden(
    cand_hidden: torch.Tensor,
    ref_ent: torch.Tensor,
    ref_expw: torch.Tensor,
    reads: torch.Tensor,
    *,
    pos_chunk: int | None = None,
    cand_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact per-position ``KL(p_ref || p_cand) = logsumexp(h_cand @ W_U^T) - h_cand . E_ref_w - H_ref``.

    Chunked over ``pos_chunk`` positions with zero full ``[N, V]`` allocation.
    """
    dev = reads.device
    dt = reads.dtype
    vocab, d = int(reads.shape[0]), int(reads.shape[1])
    h_t = cand_hidden.detach()
    if int(h_t.shape[-1]) != d:
        raise ValueError(f"hidden dim mismatch: cand_hidden {int(h_t.shape[-1])} vs reads {d}")
    hf = h_t.reshape(-1, d)
    ent_f = ref_ent.detach().reshape(-1)
    expw_f = ref_expw.detach().reshape(-1, d)
    n_tok = int(hf.shape[0])
    if int(ent_f.numel()) != n_tok or int(expw_f.shape[0]) != n_tok:
        raise ValueError(
            f"position count mismatch: cand_hidden {n_tok}, ref_ent {int(ent_f.numel())}, "
            f"ref_expw {int(expw_f.shape[0])}"
        )
    use_f64 = dev.type != "mps" and dt == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32
    if n_tok == 0:
        return torch.empty(0, dtype=calc_dt, device=dev)

    ent_f = _safe_to(ent_f, dev, calc_dt)
    expw_f = _safe_to(expw_f, dev, calc_dt)

    if cand_lse is not None:
        lse_f = cand_lse.detach().reshape(-1)
        if int(lse_f.numel()) != n_tok:
            raise ValueError(
                f"cand_lse size {int(lse_f.numel())} does not match position count {n_tok}"
            )
        lse_f = _safe_to(lse_f, dev, calc_dt)
        hf_c = _safe_to(hf, dev, calc_dt)
        dot = (expw_f * hf_c).sum(dim=-1)
        return (lse_f - dot - ent_f).clamp_min(0.0)

    kl_out = torch.empty(n_tok, dtype=calc_dt, device=dev)
    use_tc = _can_cuda_tc_mm(hf, reads, calc_dt)
    if (not use_tc) and _should_chunk_reads(reads, calc_dt):
        v_step = _reads_vocab_chunk(d, calc_dt)
        step = _default_pos_chunk(v_step, pos_chunk, elem_bytes=8 if use_f64 else 4)
        lse = _online_lse_vocab_outer(hf, reads, calc_dt, v_step, step)
        for s in range(0, n_tok, step):
            e = min(n_tok, s + step)
            hc = _safe_to(hf[s:e], dev, calc_dt)
            dot = (expw_f[s:e] * hc).sum(dim=-1)
            kl_out[s:e] = (lse[s:e] - dot - ent_f[s:e]).clamp_min(0.0)
        return kl_out

    wu_T = reads.detach().T if use_tc else (reads.detach() if use_f64 else _reads_f32_cached(reads)).T
    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)
    with no_tf32():
        for s in range(0, n_tok, step):
            e = min(n_tok, s + step)
            if use_tc:
                hc_tc = _safe_to(hf[s:e], dev, reads.dtype)
                lse = torch.logsumexp(torch.mm(hc_tc, wu_T, out_dtype=torch.float32), dim=-1)
                hc = hc_tc.to(calc_dt)
            else:
                hc = _safe_to(hf[s:e], dev, calc_dt)
                lse = torch.logsumexp(hc @ wu_T, dim=-1)
            dot = (expw_f[s:e] * hc).sum(dim=-1)
            kl_out[s:e] = (lse - dot - ent_f[s:e]).clamp_min(0.0)
    return kl_out


@torch.no_grad()
def kl_stats_hidden(
    cand_hidden: torch.Tensor,
    ref_ent: torch.Tensor,
    ref_expw: torch.Tensor,
    reads: torch.Tensor,
    *,
    tail_q: float = 0.99,
    pos_mask: torch.Tensor | None = None,
    pos_chunk: int | None = None,
    cand_lse: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Return ``(mean_kl, tail_kl)`` directly from post-norm ``cand_hidden`` (zero ``[N, V]`` alloc)."""
    d = int(reads.shape[1])
    h_t = cand_hidden.detach()
    ent_t = ref_ent.detach()
    expw_t = ref_expw.detach()
    lse_t = None if cand_lse is None else cand_lse.detach()
    if pos_mask is not None:
        m = _select_mask_indices(h_t, pos_mask, last_dim_size=d)
        if m is not None:
            h_t = h_t.reshape(-1, d)[m]
            ent_t = ent_t.reshape(-1)[m.to(device=ent_t.device)]
            expw_t = expw_t.reshape(-1, d)[m.to(device=expw_t.device)]
            if lse_t is not None:
                lse_t = lse_t.reshape(-1)[m.to(device=lse_t.device)]
    kv = kl_vec_hidden(h_t, ent_t, expw_t, reads, pos_chunk=pos_chunk, cand_lse=lse_t)
    n_tok = int(kv.numel())
    if n_tok == 0:
        return 0.0, 0.0
    k_top = _tail_k(n_tok, tail_q)
    mean_t = kv.mean()
    tail_t = kv.topk(k_top, sorted=False).values.mean()
    if kv.device.type != "cpu":
        m_val, t_val = torch.stack((mean_t, tail_t)).cpu().tolist()
        return _clamp_nonneg(float(m_val)), _clamp_nonneg(float(t_val))
    return _clamp_nonneg(float(mean_t.item())), _clamp_nonneg(float(tail_t.item()))


def _summarize_on_off(
    kv: torch.Tensor,
    active_mask: torch.Tensor,
    tail_q: float,
) -> tuple[float, float, float, float]:
    """Compute ``(kl_all, tail_all, kl_on, kl_off)`` from 1D ``[N]`` KL vector in one sync."""
    n_tok = int(kv.numel())
    if n_tok == 0:
        return 0.0, 0.0, 0.0, 0.0
    m = active_mask.detach().to(device=kv.device, dtype=torch.bool).reshape(-1)
    if int(m.numel()) != n_tok:
        raise ValueError(f"active_mask size {int(m.numel())} does not match position count {n_tok}")
    k_top = _tail_k(n_tok, tail_q)
    kl_all_t = kv.mean()
    tail_all_t = kv.topk(k_top, sorted=False).values.mean()
    sum_on_t = torch.where(m, kv, 0.0).sum()
    sum_off_t = torch.where(m, 0.0, kv).sum()
    n_on_i64 = m.sum()
    if kv.device.type == "mps":
        if n_tok < (1 << 24):
            kl_all, tail_all, sum_on, sum_off, n_on_f = torch.stack(
                (kl_all_t, tail_all_t, sum_on_t, sum_off_t, n_on_i64.to(dtype=kv.dtype))
            ).cpu().tolist()
            n_on = int(round(n_on_f))
        else:
            kl_all, tail_all, sum_on, sum_off = torch.stack(
                (kl_all_t, tail_all_t, sum_on_t, sum_off_t)
            ).cpu().tolist()
            n_on = int(n_on_i64.item())
    else:
        kl_all, tail_all, sum_on, sum_off, n_on_f = torch.stack(
            (kl_all_t.double(), tail_all_t.double(), sum_on_t.double(), sum_off_t.double(), n_on_i64.double())
        ).cpu().tolist()
        n_on = int(round(n_on_f))
    kl_all_f = _clamp_nonneg(float(kl_all))
    tail_all_f = _clamp_nonneg(float(tail_all))
    n_off = n_tok - n_on
    if n_on == 0 or n_off == 0:
        return kl_all_f, tail_all_f, kl_all_f, kl_all_f
    return (
        kl_all_f,
        tail_all_f,
        _clamp_nonneg(float(sum_on) / n_on),
        _clamp_nonneg(float(sum_off) / n_off),
    )


@torch.no_grad()
def kl_on_off_masked(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    tail_q: float = 0.99,
    ref_lse: torch.Tensor | None = None,
    pos_chunk: int | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(kl_all, tail_all, kl_on, kl_off)`` on a boolean active mask in one pass."""
    kv = kl_vec(ref_logits, cand_logits, ref_lse=ref_lse, pos_chunk=pos_chunk)
    return _summarize_on_off(kv, active_mask, tail_q)


@torch.no_grad()
def kl_on_off_masked_hidden(
    cand_hidden: torch.Tensor,
    ref_ent: torch.Tensor,
    ref_expw: torch.Tensor,
    reads: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    tail_q: float = 0.99,
    pos_chunk: int | None = None,
    cand_lse: torch.Tensor | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(kl_all, tail_all, kl_on, kl_off)`` directly from post-norm ``cand_hidden`` in one pass."""
    kv = kl_vec_hidden(cand_hidden, ref_ent, ref_expw, reads, pos_chunk=pos_chunk, cand_lse=cand_lse)
    return _summarize_on_off(kv, active_mask, tail_q)


__all__ = [
    "hidden_lse",
    "kl_on_off_masked",
    "kl_on_off_masked_hidden",
    "kl_stats",
    "kl_stats_hidden",
    "kl_vec",
    "kl_vec_hidden",
    "logsumexp_f32",
    "precompute_hidden_kl_ref",
    "precompute_hidden_kl_ref_from_hidden",
    "precompute_lse",
    "scalar_r2",
]
