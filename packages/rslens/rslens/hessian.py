"""Zero-tuning streaming within-document U-statistic Hessian for R- and S-lens conditioning.

Accumulates state-predictable Jacobian variance matrices ``Sigma_out`` and ``Sigma_in``
(``[n_layers, d, d]``) directly inside the normal per-document R-lens and S-lens sweeps
with zero extra forward passes, zero PCA cutoff ``K``, and ``O(d^2)`` persistent memory:

1. From valid-position hidden states ``H_d [N, d]`` captured by ``relp.linearize``'s
   ``cov_callback``, center and coordinate-standardize within the document (invariant to
   per-coordinate scale, e.g. Gemma 4):
       ``X_s = (H_d - mean(H_d)) / rms_pos(H_d - mean(H_d))``
2. Build the tiny ``[N, N]`` linear Gram ``K = X_s X_s^T``, normalize by its top eigenvalue
   ``lam_1 = eigvalsh(K / N)[-1]``, zero the diagonal (unbiased U-statistic removing ``O(1/N)``
   self-noise), and divide by ``N (N - 1)`` to get ``W_d [N, N]``.
3. Center per-position Jacobians within the document (``dG = G - J_d``) and accumulate:
       ``Sigma_out += w_doc * sum_{s != t} W_d[s, t] dG_s dG_t^T``
       ``Sigma_in  += w_doc * sum_{s != t} W_d[s, t] dG_s^T dG_t``
   When ``max_positions`` ``M < N`` is enabled on :class:`HessianAccumulator`, draws a
   deterministic uniform subset ``S`` of ``M`` positions without replacement and rescales
   ``W_d[S, S]`` by ``N(N - 1) / (M(M - 1))`` (exact unbiased Horvitz–Thompson U-statistic
   with ``O(M d^3)`` FLOPs and ``O(M d^2)`` scratch memory instead of ``O(N d^3)``).

At read time, the saved ``(Sigma_out, Sigma_in)`` power the single canonical zero-tuning
readout law (computed in FP64 on :func:`relp._device.f64_device`):
- Natural-handed reads (``R-out``, ``R-residual``, ``S-in``): two-sided ``trace_floor``
  conditioning (``sides="both"``, ``power=0.5``) via :func:`condition_lens`.
- Cross-handed reads (``R-in``, ``S-out``, ``S-residual``): Hessian trace noise floor
  :func:`psd_trace_mean` inside :func:`rslens.metric.read_metric_matrix` and
  :func:`rslens.metric.polar_matrix` on the raw lens (zero ``floor_frac`` constant).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Literal

import torch
from relp._device import f64_device
from relp.layers import CovCallback

DocWeighting = Literal["positions", "equal"]
HessianSide = Literal["out", "in"]
ConditionSides = Literal["out", "both", "in"]

DEFAULT_MAX_POSITIONS: int = 48


def _safe_to(
    t: torch.Tensor,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    *,
    copy: bool = False,
) -> torch.Tensor:
    """Bidirectional MPS-safe device/dtype conversion (handles MPS<->CPU float64 safely)."""
    dev = t.device if device is None else torch.device(device)
    dt = t.dtype if dtype is None else dtype
    if dev.type == "mps" and dt == torch.float64:
        dt = torch.float32
    if t.device == dev and t.dtype == dt:
        return t.clone() if copy else t
    if t.device.type == "mps" and dt == torch.float64:
        return t.to(device=dev, copy=copy).to(dtype=dt)
    if dev.type == "mps" and t.dtype == torch.float64:
        return t.to(dtype=dt).to(device=dev, copy=copy)
    return t.to(device=dev, dtype=dt, copy=copy)


def _mm_out(a: torch.Tensor, b: torch.Tensor, work: torch.dtype) -> torch.Tensor:
    """Matrix multiply ``a @ b`` accumulating directly to ``work`` on CUDA (no bf16 truncation)."""
    if a.dtype == work:
        return torch.mm(a, b)
    if a.device.type == "cuda":
        return torch.mm(a, b, out_dtype=work)
    return torch.mm(a.to(work), b.to(work))


def _avail_cuda_bytes(dev: torch.device) -> int:
    with torch.cuda.device(dev):
        free_b, _ = torch.cuda.mem_get_info(dev)
        cached_free = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    return int(free_b + max(0, cached_free))


def _raw_gram(x: torch.Tensor) -> torch.Tensor | None:
    """Compute the symmetric ``[N, N]`` coordinate-standardized within-doc Gram ``K = X_s X_s^T``."""
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    N = int(x.shape[0])
    if N < 2:
        return None
    work_dt = torch.float64 if (x.device.type == "cpu" or x.dtype == torch.float64) else torch.float32
    xf = x.detach().to(work_dt)
    ht = xf - xf.mean(dim=0, keepdim=True)
    x_scale = xf.abs().amax(dim=0, keepdim=True)
    rms = ht.pow(2).mean(dim=0, keepdim=True).sqrt()
    active = rms > torch.maximum(x_scale * 1e-6, torch.full_like(x_scale, 1e-12))
    xs = torch.where(active, ht / rms.clamp_min(1e-12), torch.zeros_like(ht))
    K = xs @ xs.T
    return (0.5 * (K + K.T)).float()


def _gram_to_kernel(K: torch.Tensor, lam1: torch.Tensor) -> torch.Tensor:
    N = int(K.shape[0])
    denom = float(N * (N - 1))
    inv_scale = torch.where(lam1 > 1e-30, 1.0 / (lam1 * denom), torch.zeros_like(lam1))
    W = K * inv_scale
    W.fill_diagonal_(0.0)
    return W


def doc_kernel(x: torch.Tensor) -> torch.Tensor | None:
    """Build the ``[N, N]`` zero-diagonal coordinate-standardized U-statistic kernel for one doc.

    Returns ``None`` when ``N < 2`` (no off-diagonal position pairs).
    """
    K = _raw_gram(x)
    if K is None:
        return None
    N = int(K.shape[0])
    lam1 = torch.linalg.eigvalsh(K / float(N))[-1]
    return _gram_to_kernel(K, lam1)


class KernelBank(Mapping[tuple[str, int], torch.Tensor | None]):
    """Lazy batched ``K -> W`` kernel bank turning ``2L`` cuSOLVER ``eigvalsh`` syncs into 0 host syncs."""

    def __init__(self) -> None:
        self._grams: dict[tuple[str, int], torch.Tensor | None] = {}
        self._kernels: dict[tuple[str, int], torch.Tensor | None] | None = None

    def put_gram(self, key: tuple[str, int], K: torch.Tensor | None) -> None:
        self._grams[key] = K
        if self._kernels is not None:
            self._kernels.pop(key, None)

    def prepare(self) -> None:
        if not self._grams and self._kernels is not None:
            return
        resolved: dict[tuple[str, int], torch.Tensor | None] = {} if self._kernels is None else dict(self._kernels)
        valid_keys: list[tuple[str, int]] = []
        valid_grams: list[torch.Tensor] = []
        for k, K in self._grams.items():
            if K is None:
                resolved[k] = None
            else:
                valid_keys.append(k)
                valid_grams.append(K)
        if valid_grams:
            # All sites in one doc share N and device; group by (shape, device) defensively.
            groups: dict[tuple[int, torch.device], list[int]] = {}
            for idx, K in enumerate(valid_grams):
                groups.setdefault((int(K.shape[0]), K.device), []).append(idx)
            for (N, _dev), idxs in groups.items():
                stack = torch.stack([valid_grams[i] for i in idxs], dim=0)
                lam1s = torch.linalg.eigvalsh(stack / float(N))[:, -1]
                denom = float(N * (N - 1))
                inv_scale = torch.where(lam1s > 1e-30, 1.0 / (lam1s * denom), torch.zeros_like(lam1s))
                W_stack = stack * inv_scale[:, None, None]
                W_stack.diagonal(dim1=-2, dim2=-1).zero_()
                for pos, i in enumerate(idxs):
                    resolved[valid_keys[i]] = W_stack[pos]
        self._grams.clear()
        self._kernels = resolved

    def __getitem__(self, key: tuple[str, int]) -> torch.Tensor | None:
        self.prepare()
        assert self._kernels is not None
        return self._kernels[key]

    def __iter__(self) -> Iterator[tuple[str, int]]:
        self.prepare()
        assert self._kernels is not None
        return iter(self._kernels)

    def __len__(self) -> int:
        self.prepare()
        assert self._kernels is not None
        return len(self._kernels)


def _upper_tri_products(
    dG: torch.Tensor,
    B: torch.Tensor,
    work: torch.dtype,
    *,
    n_blocks: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute symmetric ``So = dG @ B^T`` and ``Si = dG^T @ B`` via upper-triangular blocks (~1.8x fewer FLOPs)."""
    d, _N, d_in = int(dG.shape[0]), int(dG.shape[1]), int(dG.shape[2])
    dev = dG.device
    if dev.type != "cuda" and dG.dtype != work:
        dG = dG.to(work)
        B = B.to(work)

    dG_o = dG.reshape(d, -1)
    B_o = B.reshape(d, -1)
    i_step = max(512, (d + n_blocks - 1) // n_blocks)
    if i_step >= d:
        So = _mm_out(dG_o, B_o.T, work)
        So = 0.5 * (So + So.T)
    else:
        So = torch.empty(d, d, device=dev, dtype=work)
        for i0 in range(0, d, i_step):
            i1 = min(i0 + i_step, d)
            h = i1 - i0
            blk = _mm_out(dG_o[i0:i1], B_o[i0:].T, work)
            diag = blk[:, :h]
            So[i0:i1, i0:i1] = 0.5 * (diag + diag.T)
            if i1 < d:
                off = blk[:, h:]
                So[i0:i1, i1:] = off
                So[i1:, i0:i1] = off.T

    dG_i = dG.reshape(-1, d_in)
    B_i = B.reshape(-1, d_in)
    j_step = max(512, (d_in + n_blocks - 1) // n_blocks)
    if j_step >= d_in:
        Si = _mm_out(dG_i.T, B_i, work)
        Si = 0.5 * (Si + Si.T)
    else:
        Si = torch.empty(d_in, d_in, device=dev, dtype=work)
        for j0 in range(0, d_in, j_step):
            j1 = min(j0 + j_step, d_in)
            h = j1 - j0
            blk = _mm_out(dG_i[:, j0:j1].T, B_i[:, j0:], work)
            diag = blk[:, :h]
            Si[j0:j1, j0:j1] = 0.5 * (diag + diag.T)
            if j1 < d_in:
                off = blk[:, h:]
                Si[j0:j1, j1:] = off
                Si[j1:, j0:j1] = off.T

    return So, Si


@torch.no_grad()
def doc_hessian(
    G: torch.Tensor,
    Jd: torch.Tensor,
    W: torch.Tensor,
    *,
    idx: torch.Tensor | None = None,
    avail_bytes: int | None = None,
    chunk: int = 512,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute one document's ``(Sigma_out, Sigma_in)`` ``[d, d]`` from ``G [d, N, d_in]``.

    - When ``idx`` (length ``M < N`` distinct position indices) is provided, evaluates the exact
      unbiased Horvitz–Thompson U-statistic over ``G[:, idx, :]`` rescaled by ``N(N-1)/(M(M-1))``.
    - When ``inplace=True`` (and ``idx is None``), centers ``G`` in-place and runs the fast
      upper-triangular product path without duplicating ``G``.
    - Uses a 1-buffer upper-triangular Tensor-Core path with ``out_dtype=work`` on CUDA to avoid
      bf16 output truncation, falling back automatically to a low-VRAM chunked loop (indexing
      ``idx`` per chunk without materializing a full ``[d, M, d_in]`` copy) when VRAM is tight.
    """
    d, N, d_in = int(G.shape[0]), int(G.shape[1]), int(G.shape[2])
    dev = G.device
    work = torch.float64 if (G.dtype == torch.float64 and dev.type != "mps") else torch.float32
    gdt = G.dtype

    if avail_bytes is None:
        if dev.type == "cuda":
            avail_bytes = _avail_cuda_bytes(dev)
        elif dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "recommended_max_memory"):
            rec = int(torch.mps.recommended_max_memory())
            alloc = int(torch.mps.current_allocated_memory()) if hasattr(torch.mps, "current_allocated_memory") else 0
            avail_bytes = max(512 << 20, rec - alloc)
        else:
            avail_bytes = 512 << 20

    idx_dev: torch.Tensor | None = None
    M_eff = N
    # On non-CUDA, _mm_out runs in `work` dtype (fp32/fp64), so upcasting once before B = W @ dG
    # avoids holding duplicate bf16 + fp32 buffers and prevents bf16 truncation in W @ dG.
    fast_dt = gdt if dev.type == "cuda" else work
    fast_elem_b = torch.empty((), dtype=fast_dt).element_size()
    Jd_f = _safe_to(Jd, dev, fast_dt)
    if idx is not None and int(idx.numel()) < N:
        M_eff = int(idx.numel())
        if M_eff < 2:
            return torch.zeros(d, d, device=dev, dtype=work), torch.zeros(d_in, d_in, device=dev, dtype=work)
        idx_dev = idx if (idx.device == dev and idx.dtype == torch.long) else idx.to(device=dev, dtype=torch.long)
        scale = float(N * (N - 1)) / float(M_eff * (M_eff - 1))
        W_f = (_safe_to(W, dev, work).index_select(0, idx_dev).index_select(1, idx_dev) * scale).to(fast_dt)
        sub_bytes = 2 * d * M_eff * d_in * fast_elem_b
        if sub_bytes <= int(avail_bytes * 0.65):
            # Fresh [d, M, d_in] copy -> center in-place (zero extra buffer)
            dG = G.index_select(1, idx_dev)
            if dG.dtype != fast_dt:
                dG = dG.to(fast_dt)
            dG.sub_(Jd_f.unsqueeze(1))
            B = torch.matmul(W_f, dG)
            So, Si = _upper_tri_products(dG, B, work)
            del dG, B
            return So, Si
    else:
        W_f = _safe_to(W, dev, fast_dt)
        if inplace:
            b_bytes = d * N * d_in * fast_elem_b + (0 if gdt == fast_dt else d * N * d_in * fast_elem_b)
            if b_bytes <= int(avail_bytes * 0.65):
                if gdt == fast_dt:
                    G.sub_(Jd_f.unsqueeze(1))
                    B = torch.matmul(W_f, G)
                    So, Si = _upper_tri_products(G, B, work)
                    del B
                    return So, Si
                dG = G.to(fast_dt)
                dG.sub_(Jd_f.unsqueeze(1))
                B = torch.matmul(W_f, dG)
                So, Si = _upper_tri_products(dG, B, work)
                del dG, B
                return So, Si

    elem_b = G.element_size()
    c_i = min(max(64, int(chunk)), d)
    one_buf_bytes = d * M_eff * d_in * fast_elem_b + c_i * M_eff * d_in * fast_elem_b

    if one_buf_bytes <= int(avail_bytes * 0.65):
        # 1-buffer path: materialize B = W @ dG once, stream contiguous i0:i1 chunks for Si and So.
        B = torch.empty(d, M_eff, d_in, device=dev, dtype=fast_dt)
        Si = torch.zeros(d_in, d_in, device=dev, dtype=work)
        j_step = max(256, (d_in + 7) // 8)
        for i0 in range(0, d, c_i):
            i1 = min(i0 + c_i, d)
            if idx_dev is None:
                dG_c = G[i0:i1].to(fast_dt) - Jd_f[i0:i1, None, :]
            else:
                dG_c = G[i0:i1].index_select(1, idx_dev)
                if dG_c.dtype != fast_dt:
                    dG_c = dG_c.to(fast_dt)
                dG_c.sub_(Jd_f[i0:i1, None, :])
            B_c = torch.matmul(W_f, dG_c, out=B[i0:i1])
            dG_2d = dG_c.reshape(-1, d_in)
            B_2d = B_c.reshape(-1, d_in)
            if j_step >= d_in:
                Si.add_(_mm_out(dG_2d.T, B_2d, work))
            else:
                for j0 in range(0, d_in, j_step):
                    j1 = min(j0 + j_step, d_in)
                    Si[j0:j1, j0:].add_(_mm_out(dG_2d[:, j0:j1].T, B_2d[:, j0:], work))
            del dG_c
        if j_step < d_in:
            for j0 in range(0, d_in, j_step):
                j1 = min(j0 + j_step, d_in)
                if j1 < d_in:
                    Si[j1:, j0:j1] = Si[j0:j1, j1:].T

        So = torch.empty(d, d, device=dev, dtype=work)
        i_step = min(c_i, max(256, (d + 7) // 8))
        for i0 in range(0, d, i_step):
            i1 = min(i0 + i_step, d)
            if idx_dev is None:
                dG_c = (G[i0:i1].to(fast_dt) - Jd_f[i0:i1, None, :]).reshape(i1 - i0, -1)
            else:
                dG_raw = G[i0:i1].index_select(1, idx_dev)
                if dG_raw.dtype != fast_dt:
                    dG_raw = dG_raw.to(fast_dt)
                dG_raw.sub_(Jd_f[i0:i1, None, :])
                dG_c = dG_raw.reshape(i1 - i0, -1)
            B_tail = B[i0:].reshape(d - i0, -1)
            blk = _mm_out(dG_c, B_tail.T, work)
            So[i0:i1, i0:] = blk
            if i1 < d:
                So[i1:, i0:i1] = blk[:, i1 - i0 :].T
            del dG_c
        del B
    else:
        # Low-VRAM fallback: dynamically size chunk from avail_bytes without materializing full [d, M, d_in].
        per_slice = max(1, 2 * M_eff * max(d, d_in) * max(elem_b, fast_elem_b))
        dyn_c = max(32, min(int(chunk), int(avail_bytes * 0.25) // per_slice))
        So = torch.zeros(d, d, device=dev, dtype=work)
        Si = torch.zeros(d_in, d_in, device=dev, dtype=work)
        i_step_o = max(256, (d + 7) // 8)
        for j0 in range(0, d_in, dyn_c):
            j1 = min(j0 + dyn_c, d_in)
            if idx_dev is None:
                dG_c = G[:, :, j0:j1].to(fast_dt) - Jd_f[:, None, j0:j1]
            else:
                dG_c = G[:, :, j0:j1].index_select(1, idx_dev)
                if dG_c.dtype != fast_dt:
                    dG_c = dG_c.to(fast_dt)
                dG_c.sub_(Jd_f[:, None, j0:j1])
            B_c = torch.matmul(W_f, dG_c)
            dG_o = dG_c.reshape(d, -1)
            B_o = B_c.reshape(d, -1)
            if i_step_o >= d:
                So.add_(_mm_out(dG_o, B_o.T, work))
            else:
                for i0 in range(0, d, i_step_o):
                    i1 = min(i0 + i_step_o, d)
                    So[i0:i1, i0:].add_(_mm_out(dG_o[i0:i1], B_o[i0:].T, work))
            del dG_c, B_c
        if i_step_o < d:
            for i0 in range(0, d, i_step_o):
                i1 = min(i0 + i_step_o, d)
                if i1 < d:
                    So[i1:, i0:i1] = So[i0:i1, i1:].T
        j_step = max(256, (d_in + 7) // 8)
        for i0 in range(0, d, dyn_c):
            i1 = min(i0 + dyn_c, d)
            if idx_dev is None:
                dG_c = G[i0:i1, :, :].to(fast_dt) - Jd_f[i0:i1, None, :]
            else:
                dG_c = G[i0:i1, :, :].index_select(1, idx_dev)
                if dG_c.dtype != fast_dt:
                    dG_c = dG_c.to(fast_dt)
                dG_c.sub_(Jd_f[i0:i1, None, :])
            B_c = torch.matmul(W_f, dG_c)
            dG_2d = dG_c.reshape(-1, d_in)
            B_2d = B_c.reshape(-1, d_in)
            if j_step >= d_in:
                Si.add_(_mm_out(dG_2d.T, B_2d, work))
            else:
                for j0 in range(0, d_in, j_step):
                    j1 = min(j0 + j_step, d_in)
                    Si[j0:j1, j0:].add_(_mm_out(dG_2d[:, j0:j1].T, B_2d[:, j0:], work))
            del dG_c, B_c
        if j_step < d_in:
            for j0 in range(0, d_in, j_step):
                j1 = min(j0 + j_step, d_in)
                if j1 < d_in:
                    Si[j1:, j0:j1] = Si[j0:j1, j1:].T

    # Symmetrize cleanly in blocks (off-diagonal blocks are already mirrored in the loops above).
    sym_step = 512
    if d <= sym_step:
        So = 0.5 * (So + So.T)
    else:
        for i0 in range(0, d, sym_step):
            i1 = min(i0 + sym_step, d)
            diag = So[i0:i1, i0:i1]
            diag.copy_(0.5 * (diag + diag.T))
            if i1 < d:
                off = 0.5 * (So[i0:i1, i1:] + So[i1:, i0:i1].T)
                So[i0:i1, i1:].copy_(off)
                So[i1:, i0:i1].copy_(off.T)
    if d_in <= sym_step:
        Si = 0.5 * (Si + Si.T)
    else:
        for j0 in range(0, d_in, sym_step):
            j1 = min(j0 + sym_step, d_in)
            diag = Si[j0:j1, j0:j1]
            diag.copy_(0.5 * (diag + diag.T))
            if j1 < d_in:
                off = 0.5 * (Si[j0:j1, j1:] + Si[j1:, j0:j1].T)
                Si[j0:j1, j1:].copy_(off)
                Si[j1:, j0:j1].copy_(off.T)
    return So, Si


class HessianAccumulator:
    """Split-half accumulator of streaming ``(Sigma_out, Sigma_in)`` matrices ``[layer, d, d]`` per target.

    Set ``max_positions`` (default ``48``; pass ``None`` for full-``N``) to use exact unbiased
    Horvitz–Thompson U-statistic position subsampling whenever a document has ``N > max_positions``.
    """

    def __init__(
        self,
        layers: Mapping[str, int],
        d: int,
        device: torch.device | str = "cpu",
        *,
        doc_weighting: DocWeighting = "positions",
        dtype: torch.dtype = torch.float32,
        max_positions: int | None = DEFAULT_MAX_POSITIONS,
    ) -> None:
        if doc_weighting not in ("positions", "equal"):
            raise ValueError(f"doc_weighting must be 'positions' or 'equal', got {doc_weighting!r}")
        if max_positions is not None and int(max_positions) < 2:
            raise ValueError(f"max_positions must be None or >= 2, got {max_positions!r}")
        dev = torch.device(device)
        if dtype == torch.float64 and dev.type == "mps":
            dtype = torch.float32
        self.sums: dict[tuple[str, HessianSide, int], torch.Tensor] = {
            (t, side, h): torch.zeros(int(n), d, d, device=dev, dtype=dtype)
            for t, n in layers.items()
            for side in ("out", "in")
            for h in (0, 1)
        }
        self.n_docs: list[int] = [0, 0]
        self.weights: list[float] = [0.0, 0.0]
        self.doc_weighting: DocWeighting = doc_weighting
        self.max_positions: int | None = None if max_positions is None else int(max_positions)

    @property
    def targets(self) -> tuple[str, ...]:
        seen: list[str] = []
        for t, _, _ in self.sums:
            if t not in seen:
                seen.append(t)
        return tuple(seen)

    def sample_positions(self, N: int, layer: int, point: str, *, doc_id: int | None = None) -> torch.Tensor | None:
        """Return sorted deterministic ``[M]`` indices for Horvitz–Thompson subsampling, or ``None`` if full-``N``."""
        if self.max_positions is None or N <= self.max_positions:
            return None
        doc_seq = sum(self.n_docs) if doc_id is None else int(doc_id)
        pt_code = {"mid": 1, "in": 2, "out": 3, "attn": 4}.get(point, 5)
        seed = (doc_seq * 1000003 + int(layer) * 9176 + pt_code) & 0x7FFFFFFF
        g = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(N, generator=g)[: self.max_positions].sort().values
        return idx

    def sample_positions_batch(
        self,
        N: int,
        sites: list[tuple[str, int]],
        device: torch.device,
        *,
        doc_id: int | None = None,
    ) -> dict[tuple[str, int], torch.Tensor | None]:
        """Precompute per-site subsample indices and transfer them to ``device`` in a single H2D copy."""
        if not sites or self.max_positions is None or N <= self.max_positions:
            return dict.fromkeys(sites)
        cpu_rows = [self.sample_positions(N, layer, pt, doc_id=doc_id) for pt, layer in sites]
        packed = torch.stack([r for r in cpu_rows if r is not None], dim=0).to(device=device, dtype=torch.long)
        return {sk: packed[i] for i, sk in enumerate(sites)}

    def kernel_callback(
        self,
        base_cb: CovCallback | None = None,
        *,
        max_layer: int | None = None,
        extra_targets: Iterable[str] = (),
    ) -> tuple[CovCallback, KernelBank]:
        """Create a ``relp.linearize`` ``CovCallback`` populating a lazy batched :class:`KernelBank`.

        Collects ``("mid", l)`` and ``("in", l)`` for all emitted layers (up to ``layer <= max_layer``
        when ``max_layer`` is given, inclusive so ``("in", L)`` is captured for final ``S_out`` / BAR).
        """
        bank = KernelBank()
        tgts = set(self.targets) | set(extra_targets)
        want_mid = ("mid" in tgts) or ("attn" in tgts)
        want_in = ("in" in tgts) or ("out" in tgts) or ("mid" in tgts)  # parallel layers use ("in", l) for "mid"

        def _cb(point: str, layer: int, x: torch.Tensor, centre: bool) -> None:
            if base_cb is not None:
                base_cb(point, layer, x, centre)
            if x.numel() == 0:
                return
            if max_layer is not None and layer > max_layer:
                return
            if (point == "mid" and want_mid) or (point == "in" and want_in):
                bank.put_gram((point, layer), _raw_gram(x))

        return _cb, bank

    def add_layer(
        self,
        target: str,
        layer: int,
        So: torch.Tensor,
        Si: torch.Tensor,
        half: int,
        w_doc: float,
    ) -> None:
        dst_o = self.sums[(target, "out", half)]
        dst_i = self.sums[(target, "in", half)]
        dst_o[layer].add_(_safe_to(So, dst_o.device, dst_o.dtype), alpha=w_doc)
        dst_i[layer].add_(_safe_to(Si, dst_i.device, dst_i.dtype), alpha=w_doc)

    def record_doc(self, half: int, w_doc: float) -> None:
        self.n_docs[half] += 1
        self.weights[half] += float(w_doc)

    @staticmethod
    def _sym_inplace(t: torch.Tensor) -> torch.Tensor:
        for l in range(int(t.shape[0])):
            t[l] = 0.5 * (t[l] + t[l].T)
        return t

    def mean(self, target: str, side: HessianSide, half: int | None = None) -> torch.Tensor:
        """Weighted mean ``[n_layers, d, d]`` (symmetrized in-place per layer) across both halves (or one ``half``)."""
        halves = (0, 1) if half is None else (half,)
        w = sum(self.weights[h] for h in halves)
        if w <= 0.0:
            return torch.full_like(self.sums[(target, side, 0)], float("nan"))
        total = self.sums[(target, side, halves[0])].clone()
        for h in halves[1:]:
            total.add_(self.sums[(target, side, h)])
        total.div_(w)
        return self._sym_inplace(total)

    def _pop_mean(self, target: str, side: HessianSide) -> torch.Tensor:
        t0 = self.sums.pop((target, side, 0))
        t1 = self.sums.pop((target, side, 1))
        w = self.weights[0] + self.weights[1]
        if w <= 0.0:
            del t1
            return t0.fill_(float("nan"))
        t0.add_(t1)
        del t1
        t0.div_(w)
        return self._sym_inplace(t0)

    def split_half(self, target: str, side: HessianSide = "out") -> list[float]:
        """Per layer, ``||mean_even - mean_odd||_F / ||mean||_F`` (``nan`` if a half is empty)."""
        a = self.sums[(target, side, 0)]
        b = self.sums[(target, side, 1)]
        w0, w1 = self.weights
        n_l = int(a.shape[0])
        if not (w0 > 0.0 and w1 > 0.0):
            return [float("nan")] * n_l
        out: list[float] = []
        for l in range(n_l):
            m0 = a[l] / w0
            m1 = b[l] / w1
            mm = (a[l] + b[l]) / (w0 + w1)
            denom = float(mm.norm().item())
            out.append(float((m0 - m1).norm().item()) / max(denom, 1e-12))
        return out

    def merge(self, other: HessianAccumulator) -> HessianAccumulator:
        if self.doc_weighting != other.doc_weighting:
            raise ValueError(
                f"Cannot merge HessianAccumulators with different doc_weighting: "
                f"{self.doc_weighting!r} vs {other.doc_weighting!r}"
            )
        for key, tensor in other.sums.items():
            dst = self.sums[key]
            dst.add_(_safe_to(tensor, dst.device, dst.dtype))
        self.n_docs = [a + b for a, b in zip(self.n_docs, other.n_docs, strict=True)]
        self.weights = [a + b for a, b in zip(self.weights, other.weights, strict=True)]
        return self

    def state(
        self,
        device: torch.device | str | None = None,
        *,
        clone: bool = False,
    ) -> dict[str, Any]:
        """Return a plain dict snapshot.

        Default (``device=None, clone=False``) returns zero-copy detached views; passing
        ``device`` (e.g. ``device="cpu"``) or ``clone=True`` returns an isolated snapshot.
        """
        if device is not None:
            dev = torch.device(device)
            sums = {k: _safe_to(v.detach(), dev, copy=True) for k, v in self.sums.items()}
        elif clone:
            sums = {k: v.detach().clone() for k, v in self.sums.items()}
        else:
            sums = {k: v.detach() for k, v in self.sums.items()}
        return {
            "sums": sums,
            "n_docs": list(self.n_docs),
            "weights": list(self.weights),
            "doc_weighting": self.doc_weighting,
            "max_positions": self.max_positions,
        }

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        device: torch.device | str | None = None,
        *,
        clone: bool = False,
    ) -> HessianAccumulator:
        acc = cls.__new__(cls)
        dev = None if device is None else torch.device(device)
        raw_sums: Mapping[tuple[str, HessianSide, int], torch.Tensor] = state["sums"]
        acc.sums = {}
        for k, v in raw_sums.items():
            if dev is None:
                acc.sums[k] = v.detach().clone() if clone else v.detach()
            elif dev.type == "mps" and v.dtype == torch.float64:
                acc.sums[k] = v.detach().float().to(dev)
            else:
                acc.sums[k] = v.detach().to(device=dev, copy=clone)
        acc.n_docs = [int(x) for x in state["n_docs"]]
        acc.weights = [float(w) for w in state["weights"]]
        acc.doc_weighting = state.get("doc_weighting", "positions")
        mp = state.get("max_positions", DEFAULT_MAX_POSITIONS)
        acc.max_positions = None if mp is None else int(mp)
        return acc


def _psd_eigh_f64(S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sym = 0.5 * (S + S.transpose(-1, -2))
    ev, V = torch.linalg.eigh(sym)
    return ev.clamp_min(0.0), V


@torch.no_grad()
def psd_trace_mean(S: torch.Tensor, *, device: torch.device | str | None = None) -> float:
    """Mean positive eigenvalue ``tr(S^+) / d`` of a symmetric ``[d, d]`` matrix in FP64.

    Used by :func:`rslens.metric.read_metric_matrix` and :func:`rslens.metric.polar_matrix`
    to derive a zero-tuning isotropic noise floor from a finite-sample U-statistic Hessian.
    """
    work_dev = f64_device(S.device if device is None else device)
    sd = S.detach().to(work_dev).double()
    sym = 0.5 * (sd + sd.T)
    del sd
    ev = torch.linalg.eigvalsh(sym).clamp_min(0.0)
    return float(ev.mean().item())


def _condition_trace_floor_2d(
    J: torch.Tensor,
    sigma_out: torch.Tensor | None,
    sigma_in: torch.Tensor | None,
    sides: ConditionSides,
    power: float,
    work_dev: torch.device,
) -> torch.Tensor:
    if sides not in ("out", "both", "in"):
        raise ValueError(f"Unknown sides={sides!r}; expected 'out', 'both', or 'in'")
    out = J.detach().to(work_dev).double()
    d_out, d_in = int(out.shape[0]), int(out.shape[1])
    frob2 = float(out.pow(2).sum().item())
    if frob2 <= 0.0:
        return J.clone()
    if sides in ("out", "both"):
        if sigma_out is None:
            raise ValueError(f"sigma_out is required for sides={sides!r}")
        if bool((sigma_out != 0).any().item()):
            p = 0.5 * power if sides == "both" else power
            alpha = frob2 / float(d_out)
            ev, V = _psd_eigh_f64(sigma_out.detach().to(work_dev).double())
            w = (alpha / (ev + alpha)).pow(p)
            out = (V * w.unsqueeze(0)) @ (V.T @ out)
            del ev, V, w
    if sides in ("in", "both"):
        if sigma_in is None:
            raise ValueError(f"sigma_in is required for sides={sides!r}")
        if bool((sigma_in != 0).any().item()):
            p = 0.5 * power if sides == "both" else power
            alpha = frob2 / float(d_in)
            ev, V = _psd_eigh_f64(sigma_in.detach().to(work_dev).double())
            w = (alpha / (ev + alpha)).pow(p)
            out = ((out @ V) * w.unsqueeze(0)) @ V.T
            del ev, V, w
    return out.to(dtype=J.dtype).to(device=J.device)


@torch.no_grad()
def condition_trace_floor(
    J: torch.Tensor,
    sigma_out: torch.Tensor | None = None,
    sigma_in: torch.Tensor | None = None,
    *,
    sides: ConditionSides = "both",
    power: float = 0.5,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Zero-tuning signal-trace-floor conditioning on a ``[d, d]`` or ``[L, d, d]`` R- or S-lens."""
    work_dev = f64_device(J.device if device is None else device)
    if J.ndim == 2:
        return _condition_trace_floor_2d(J, sigma_out, sigma_in, sides, power, work_dev)
    if J.ndim != 3:
        raise ValueError(f"Expected 2D or 3D J tensor, got shape {tuple(J.shape)}")
    L = int(J.shape[0])
    out = torch.empty_like(J)
    for l in range(L):
        so = None if sigma_out is None else sigma_out[l]
        si = None if sigma_in is None else sigma_in[l]
        out[l] = _condition_trace_floor_2d(J[l], so, si, sides, power, work_dev)
    return out


condition_lens = condition_trace_floor


__all__ = [
    "DEFAULT_MAX_POSITIONS",
    "ConditionSides",
    "HessianAccumulator",
    "HessianSide",
    "KernelBank",
    "condition_lens",
    "condition_trace_floor",
    "doc_hessian",
    "doc_kernel",
    "psd_trace_mean",
]
