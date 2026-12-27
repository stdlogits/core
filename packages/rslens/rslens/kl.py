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
from relp._device import f64_device

_READS_F32_CACHE_MAX: int = 2
_READS_F32_CACHE_MAX_BYTES: int = 512 * (1 << 20)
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
            s_i = s_i * _tl.exp(m_i - m_safe) + _tl.sum(
                _tl.where(mask, _tl.exp(x - m_safe), 0.0), axis=0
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
        _logsumexp_row_kernel[(m_rows,)](lc, out, lc.stride(0), vocab, BLOCK_V=block_v)
        return out
    return torch.logsumexp(lc.float(), dim=-1)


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
    yt64 = yt.to(work).double()
    yp64 = yp.to(work).double()
    ss_tot_t = ((yt64 - yt64.mean()) ** 2).sum()
    ss_res_t = ((yt64 - yp64) ** 2).sum()
    if work.type != "cpu":
        ss_tot, ss_res = torch.stack((ss_tot_t, ss_res_t)).cpu().tolist()
    else:
        ss_tot = float(ss_tot_t.item())
        ss_res = float(ss_res_t.item())
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-10 else 0.0
    return float(1.0 - ss_res / ss_tot)


@torch.no_grad()
def precompute_lse(
    logits: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Precompute row-wise ``logsumexp(logits, dim=-1, keepdim=True)`` in FP32 (or FP64 on CPU/CUDA FP64).

    Preserves leading shape: ``[N, V] -> [N, 1]``, ``[B, T, V] -> [B, T, 1]``.
    """
    lg = logits.detach()
    lead_shape = lg.shape[:-1]
    vocab = int(lg.shape[-1])
    flat = lg.reshape(-1, vocab)
    n_tok = int(flat.shape[0])
    dev = lg.device
    use_f64 = dev.type != "mps" and flat.dtype == torch.float64
    out_dt = torch.float64 if use_f64 else torch.float32
    if n_tok == 0:
        return torch.empty((*lead_shape, 1), dtype=out_dt, device=dev)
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
def kl_vec(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    *,
    ref_lse: torch.Tensor | None = None,
    pos_chunk: int | None = None,
) -> torch.Tensor:
    """Exact per-position ``KL(p_ref || p_cand)`` as a 1D ``[N]`` tensor on ``ref_logits.device``."""
    ref_t = ref_logits.detach()
    cand_t = cand_logits.detach()
    vocab = int(ref_t.shape[-1])
    if int(cand_t.shape[-1]) != vocab:
        raise ValueError(f"vocab mismatch: ref {vocab} vs cand {int(cand_t.shape[-1])}")
    dev = ref_t.device
    ref_flat = ref_t.reshape(-1, vocab)
    cand_flat = cand_t.reshape(-1, vocab)
    n_tok = int(ref_flat.shape[0])
    if int(cand_flat.shape[0]) != n_tok:
        raise ValueError(f"position count mismatch: ref {n_tok} vs cand {int(cand_flat.shape[0])}")
    use_f64 = dev.type != "mps" and ref_flat.dtype == torch.float64 and cand_flat.dtype == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32
    if n_tok == 0:
        return torch.empty(0, dtype=calc_dt, device=dev)

    lse_flat: torch.Tensor | None = None
    if ref_lse is not None:
        lse_flat = ref_lse.detach().reshape(n_tok, 1)

    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)
    out = torch.empty(n_tok, dtype=calc_dt, device=dev)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        rc = ref_flat[s:e].to(dtype=calc_dt)
        cc = cand_flat[s:e].to(device=dev, dtype=calc_dt)
        if lse_flat is not None:
            lc_ref = lse_flat[s:e].to(device=dev, dtype=calc_dt)
            lp = rc - lc_ref
        else:
            lp = F.log_softmax(rc, dim=-1)
        lq = F.log_softmax(cc, dim=-1)
        out[s:e] = (lp.exp() * (lp - lq)).sum(dim=-1).clamp_min(0.0)
    return out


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
    if pos_mask is not None:
        m = _select_mask_indices(ref_t, pos_mask, last_dim_size=vocab)
        if m is not None:
            ref_t = ref_t.reshape(-1, vocab)[m]
            cand_t = cand_t.reshape(-1, vocab)[m.to(device=cand_t.device)]
            if ref_lse is not None:
                ref_lse = ref_lse.detach().reshape(-1, 1)[m.to(device=ref_lse.device)]
    kv = kl_vec(ref_t, cand_t, ref_lse=ref_lse, pos_chunk=pos_chunk)
    n_tok = int(kv.numel())
    if n_tok == 0:
        return 0.0, 0.0
    k_top = _tail_k(n_tok, tail_q)
    mean_t = kv.mean()
    tail_t = kv.topk(k_top, sorted=False).values.mean()
    if kv.device.type != "cpu":
        m_val, t_val = torch.stack((mean_t, tail_t)).cpu().tolist()
        return max(0.0, float(m_val)), max(0.0, float(t_val))
    return max(0.0, float(mean_t.item())), max(0.0, float(tail_t.item()))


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
    d = int(reads.shape[1])
    dev = reads.device
    use_f64 = dev.type != "mps" and reads.dtype == torch.float64 and lg.dtype == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32
    wu = reads.detach() if use_f64 else _reads_f32_cached(reads)
    flat = lg.reshape(-1, vocab)
    n_tok = int(flat.shape[0])
    ref_ent = torch.empty(n_tok, dtype=calc_dt, device=dev)
    ref_expw = torch.empty((n_tok, d), dtype=calc_dt, device=dev)
    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        rc = flat[s:e].to(device=dev, dtype=calc_dt)
        lp = F.log_softmax(rc, dim=-1)
        p = lp.exp()
        ref_ent[s:e] = -(p * lp).sum(dim=-1)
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
    dev = reads.device
    dt = reads.dtype
    use_f64 = dev.type != "mps" and dt == torch.float64
    calc_dt = torch.float64 if use_f64 else torch.float32
    wu_t = reads.detach() if use_f64 else _reads_f32_cached(reads)
    wu_T = wu_t.T
    if cand_reads is None:
        wu_cand_acc = wu_t
        d_cand = d_ref
    else:
        if (not use_f64) and cand_reads.device == dev:
            wu_cand_acc = _reads_f32_cached(cand_reads)
        else:
            wc = cand_reads.detach()
            wu_cand_acc = wc if (wc.device == dev and wc.dtype == calc_dt) else wc.to(device=dev, dtype=calc_dt)
        d_cand = int(wu_cand_acc.shape[1])

    hf = h_t.reshape(-1, d_ref)
    n_tok = int(hf.shape[0])
    ref_ent = torch.empty(n_tok, dtype=calc_dt, device=dev)
    ref_expw = torch.empty((n_tok, d_cand), dtype=calc_dt, device=dev)
    step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        hc = hf[s:e]
        if hc.device != dev or hc.dtype != calc_dt:
            hc = hc.to(device=dev, dtype=calc_dt)
        lc = hc @ wu_T
        lp = F.log_softmax(lc, dim=-1)
        p = lp.exp()
        ref_ent[s:e] = -(p * lp).sum(dim=-1)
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

    use_triton_half = _HAS_TRITON and dev.type == "cuda" and dt in (torch.bfloat16, torch.float16)
    if use_triton_half:
        wu_T = reads.detach().T
        mm_dt = dt
        step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=2)
    else:
        wu_T = (reads.detach() if use_f64 else _reads_f32_cached(reads)).T
        mm_dt = calc_dt
        step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)

    out = torch.empty(n_tok, dtype=calc_dt, device=dev)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        hc = hf[s:e]
        if hc.device != dev or hc.dtype != mm_dt:
            hc = hc.to(device=dev, dtype=mm_dt)
        lc = hc @ wu_T
        out[s:e] = torch.logsumexp(lc, dim=-1) if use_f64 else logsumexp_f32(lc)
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

    if ent_f.device != dev:
        ent_f = ent_f.to(dev)
    if expw_f.device != dev:
        expw_f = expw_f.to(dev)

    if cand_lse is not None:
        lse_f = cand_lse.detach().reshape(-1)
        if int(lse_f.numel()) != n_tok:
            raise ValueError(
                f"cand_lse size {int(lse_f.numel())} does not match position count {n_tok}"
            )
        if lse_f.device != dev:
            lse_f = lse_f.to(dev)
        hf_c = hf if (hf.device == dev and hf.dtype == calc_dt) else hf.to(device=dev, dtype=calc_dt)
        dot = (expw_f.to(calc_dt) * hf_c).sum(dim=-1)
        return (lse_f.to(calc_dt) - dot - ent_f.to(calc_dt)).clamp_min(0.0)

    use_triton_half = _HAS_TRITON and dev.type == "cuda" and dt in (torch.bfloat16, torch.float16)
    if use_triton_half:
        wu_T = reads.detach().T
        mm_dt = dt
        step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=2)
    else:
        wu_T = (reads.detach() if use_f64 else _reads_f32_cached(reads)).T
        mm_dt = calc_dt
        step = _default_pos_chunk(vocab, pos_chunk, elem_bytes=8 if use_f64 else 4)

    kl_out = torch.empty(n_tok, dtype=calc_dt, device=dev)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        hc_raw = hf[s:e]
        hc_mm = hc_raw if (hc_raw.device == dev and hc_raw.dtype == mm_dt) else hc_raw.to(device=dev, dtype=mm_dt)
        lc = hc_mm @ wu_T
        lse = torch.logsumexp(lc, dim=-1) if use_f64 else logsumexp_f32(lc)
        hc_acc = hc_mm if mm_dt == calc_dt else hc_raw.to(device=dev, dtype=calc_dt)
        dot = (expw_f[s:e].to(calc_dt) * hc_acc).sum(dim=-1)
        kl_out[s:e] = (lse - dot - ent_f[s:e].to(calc_dt)).clamp_min(0.0)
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
        return max(0.0, float(m_val)), max(0.0, float(t_val))
    return max(0.0, float(mean_t.item())), max(0.0, float(tail_t.item()))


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
    m_f = m.to(dtype=kv.dtype)
    kl_all_t = kv.mean()
    tail_all_t = kv.topk(k_top, sorted=False).values.mean()
    sum_on_t = (kv * m_f).sum()
    sum_off_t = (kv * (1.0 - m_f)).sum()
    n_on_t = m_f.sum()
    kl_all, tail_all, sum_on, sum_off, n_on_f = torch.stack(
        (kl_all_t, tail_all_t, sum_on_t, sum_off_t, n_on_t)
    ).cpu().tolist()
    kl_all_f = max(0.0, float(kl_all))
    tail_all_f = max(0.0, float(tail_all))
    n_on = int(round(n_on_f))
    n_off = n_tok - n_on
    if n_on == 0 or n_off == 0:
        return kl_all_f, tail_all_f, kl_all_f, kl_all_f
    return kl_all_f, tail_all_f, max(0.0, float(sum_on) / n_on), max(0.0, float(sum_off) / n_off)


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
