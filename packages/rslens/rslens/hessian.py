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

import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import torch
from relp._device import f64_device, no_tf32
from relp.layers import CovCallback

DocWeighting = Literal["positions", "equal"]
HessianSide = Literal["out", "in"]
ConditionSides = Literal["out", "both", "in"]
SampledIndicesResolver = Callable[[tuple[str, int], int], torch.Tensor | None]

DEFAULT_MAX_POSITIONS: int = 48
_LANCZOS_THRESHOLD: int = 256
_LANCZOS_STEPS: int = 36


_EIGH_POOL: ThreadPoolExecutor | None = None


def _eigh_pool() -> ThreadPoolExecutor:
    global _EIGH_POOL
    if _EIGH_POOL is None:
        _EIGH_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
    return _EIGH_POOL


def _eigh_fast(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Threaded batched CPU ``eigh`` (PyTorch CPU batched ``eigh`` runs single-threaded across batch)."""
    if M.device.type == "cpu" and M.ndim == 3 and int(M.shape[0]) > 1:
        res = list(_eigh_pool().map(torch.linalg.eigh, M.unbind(0)))
        return torch.stack([r[0] for r in res], dim=0), torch.stack([r[1] for r in res], dim=0)
    return torch.linalg.eigh(M)


def _eigvalsh_fast(M: torch.Tensor) -> torch.Tensor:
    """Fast symmetric eigenvalues: threaded across CPU batch and using ``eigh`` for CPU ``d >= 512``."""
    if M.device.type == "cpu" and M.ndim >= 2:
        d = int(M.shape[-1])
        if M.ndim == 3 and int(M.shape[0]) > 1:
            fn = (lambda x: torch.linalg.eigh(x).eigenvalues) if d >= 512 else torch.linalg.eigvalsh
            return torch.stack(list(_eigh_pool().map(fn, M.unbind(0))), dim=0)
        if d >= 512:
            return torch.linalg.eigh(M).eigenvalues
    return torch.linalg.eigvalsh(M)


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


def _avail_cpu_bytes() -> int:
    """Estimate usable host RAM on CPU (capped at 4 GiB, floor 512 MiB)."""
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        if page > 0:
            try:
                avail_pages = os.sysconf("SC_AVPHYS_PAGES")
                if avail_pages > 0:
                    return max(512 << 20, min(4 << 30, int(page * avail_pages * 0.5)))
            except (ValueError, OSError):
                pass
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if phys_pages > 0:
                return max(512 << 20, min(4 << 30, int(page * phys_pages * 0.25)))
    except (AttributeError, ValueError, OSError):
        pass
    return 512 << 20


def _standardize_rows(x: torch.Tensor) -> torch.Tensor | None:
    """Coordinate-center and standardize rows ``x`` ``[N, d]`` in working precision (``None`` if ``N < 2``)."""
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
    return torch.where(active, ht / rms.clamp_min(1e-12), torch.zeros_like(ht))


def _raw_gram(x: torch.Tensor) -> torch.Tensor | None:
    """Compute the symmetric ``[N, N]`` coordinate-standardized within-doc Gram ``K = X_s X_s^T``."""
    xs = _standardize_rows(x)
    if xs is None:
        return None
    K = xs @ xs.T
    return (0.5 * (K + K.T)).float()


def _gram_to_kernel(
    K: torch.Tensor,
    lam1: torch.Tensor,
    *,
    full_n: int | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    N = int(K.shape[0]) if full_n is None else int(full_n)
    denom = float(N * (N - 1))
    lam1_f = lam1.to(device=K.device, dtype=K.dtype)
    inv_scale = torch.where(lam1_f > 1e-30, 1.0 / (lam1_f * denom), torch.zeros_like(lam1_f))
    W = K.mul_(inv_scale) if inplace else (K * inv_scale)
    W.fill_diagonal_(0.0)
    return W


def _lanczos_top_eig(xs: torch.Tensor, *, steps: int = _LANCZOS_STEPS) -> torch.Tensor:
    """Deterministic Rayleigh-Ritz Lanczos for ``lambda_max(xs @ xs.T) / N`` without forming any Gram."""
    N, d = int(xs.shape[0]), int(xs.shape[1])
    work_dt = torch.float64 if xs.dtype == torch.float64 else torch.float32
    xs_w = xs if xs.dtype == work_dt else xs.to(work_dt)
    dev = xs_w.device
    tol = 1e-11 if work_dt == torch.float64 else 1e-5
    tall = N > d
    m, other = (d, N) if tall else (N, d)
    k_eff = min(int(steps), m)

    with no_tf32():
        # Deterministic range-projected initial vector (never in null(xs^T) like ones(N) on centred xs),
        # with a guaranteed-nonzero max-norm row/column fallback for adversarial orthogonality.
        idx = torch.arange(1, other + 1, device=dev, dtype=work_dt)
        r = torch.cos(idx * 1.618033988749895) + 0.5 * torch.sin(idx * 2.718281828459045)
        v = (xs_w.T @ r) if tall else (xs_w @ r)
        vn = v.norm()
        v_fb = (
            xs_w[(xs_w * xs_w).sum(dim=1).argmax(), :]
            if tall
            else xs_w[:, (xs_w * xs_w).sum(dim=0).argmax()]
        )
        use_main = vn > (v_fb.norm() * 1e-12).clamp_min(1e-30)
        v0 = torch.where(use_main, v, v_fb)
        v0n = v0.norm()
        zeros_m = torch.zeros(m, device=dev, dtype=work_dt)
        active = v0n > 1e-30
        q = torch.where(active, v0 / v0n.clamp_min(1e-30), zeros_m)

        Q = torch.zeros((m, k_eff), device=dev, dtype=work_dt)
        U = torch.zeros((other, k_eff), device=dev, dtype=work_dt)
        scale = torch.zeros((), device=dev, dtype=work_dt)

        for j in range(k_eff):
            Q[:, j] = q
            u = (xs_w @ q) if tall else (xs_w.T @ q)
            U[:, j] = u
            if j + 1 < k_eff:
                w = (xs_w.T @ u) if tall else (xs_w @ u)
                scale = torch.maximum(scale, w.norm())
                Qp = Q[:, : j + 1]
                w = w - Qp @ (Qp.T @ w)
                w = w - Qp @ (Qp.T @ w)
                wn = w.norm()
                active = active & (wn > (scale * tol).clamp_min(1e-30))
                q = torch.where(active, w / wn.clamp_min(1e-30), zeros_m)

        G_proj = U.T @ U
        G_proj = 0.5 * (G_proj + G_proj.T)
        return torch.linalg.eigvalsh(G_proj)[-1].clamp_min(0.0) / float(N)


def _top_eig_scaled(xs: torch.Tensor, *, gram: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``lambda_max(xs @ xs.T) / N`` exactly when ``min(N, d) <= 256``, else via Lanczos."""
    N, d = int(xs.shape[0]), int(xs.shape[1])
    if min(N, d) > _LANCZOS_THRESHOLD:
        return _lanczos_top_eig(xs)
    dev = xs.device
    with no_tf32():
        if N > d:
            G = xs.T @ xs
            M = (0.5 * (G + G.T)).float()
        elif gram is not None:
            M = gram
        else:
            K = xs @ xs.T
            M = (0.5 * (K + K.T)).float()
        if dev.type == "mps" and int(M.shape[-1]) > 64:
            return _eigvalsh_fast(M.cpu())[-1].to(dev).clamp_min(0.0) / float(N)
        return _eigvalsh_fast(M)[-1].clamp_min(0.0) / float(N)


def doc_kernel(x: torch.Tensor) -> torch.Tensor | None:
    """Build the ``[N, N]`` zero-diagonal coordinate-standardized U-statistic kernel for one doc.

    Returns ``None`` when ``N < 2`` (no off-diagonal position pairs).
    """
    xs = _standardize_rows(x)
    if xs is None:
        return None
    N, d = int(xs.shape[0]), int(xs.shape[1])
    if min(N, d) > _LANCZOS_THRESHOLD:
        lam1 = _lanczos_top_eig(xs)
        with no_tf32():
            K = xs @ xs.T
        K = (0.5 * (K + K.T)).float()
        return _gram_to_kernel(K, lam1, full_n=N, inplace=True)
    with no_tf32():
        K = xs @ xs.T
    K = (0.5 * (K + K.T)).float()
    lam1 = _top_eig_scaled(xs, gram=K if N <= d else None)
    return _gram_to_kernel(K, lam1, full_n=N, inplace=True)


class KernelBank(Mapping[tuple[str, int], torch.Tensor | None]):
    """Lazy batched ``K -> W`` kernel bank with Lanczos ``lam1`` and compact sub-kernel retention.

    When constructed with ``sampled_indices`` (returning sorted unique global position indices
    ``U`` with ``|U| < N`` for a site), computes ``lam1`` from full-doc hidden states ``xs``
    (exact full-doc normalization) and retains only the compact ``[|U|, |U|]`` sub-kernel
    together with :meth:`positions`.
    """

    def __init__(self, *, sampled_indices: SampledIndicesResolver | None = None) -> None:
        self._sampled_indices: SampledIndicesResolver | None = sampled_indices
        self._grams: dict[tuple[str, int], torch.Tensor | None] = {}
        self._eig_grams: dict[tuple[str, int], torch.Tensor] = {}
        self._owned_grams: set[tuple[str, int]] = set()
        self._full_ns: dict[tuple[str, int], int] = {}
        self._positions: dict[tuple[str, int], torch.Tensor] = {}
        self._positions_cpu: dict[tuple[str, int], torch.Tensor] = {}
        self._kernels: dict[tuple[str, int], torch.Tensor | None] | None = None

    def _resolve_positions(self, key: tuple[str, int], N: int) -> torch.Tensor | None:
        if self._sampled_indices is None:
            return None
        raw = self._sampled_indices(key, N)
        if raw is None:
            return None
        pos = torch.unique(raw.detach().to(device="cpu", dtype=torch.long).reshape(-1), sorted=True)
        if int(pos.numel()) >= N:
            return None
        return pos

    def _put_ready(
        self,
        key: tuple[str, int],
        W: torch.Tensor | None,
        *,
        positions: torch.Tensor | None = None,
        positions_cpu: torch.Tensor | None = None,
    ) -> None:
        self._grams.pop(key, None)
        self._eig_grams.pop(key, None)
        self._owned_grams.discard(key)
        self._full_ns.pop(key, None)
        if positions is not None and W is not None:
            self._positions[key] = positions
            if positions_cpu is not None:
                self._positions_cpu[key] = positions_cpu
            else:
                self._positions_cpu.pop(key, None)
        else:
            self._positions.pop(key, None)
            self._positions_cpu.pop(key, None)
        if self._kernels is None:
            self._kernels = {}
        self._kernels[key] = W

    def put_gram(
        self,
        key: tuple[str, int],
        K: torch.Tensor | None,
        *,
        eig_gram: torch.Tensor | None = None,
        _owned: bool = False,
        _full_n: int | None = None,
        _positions: torch.Tensor | None = None,
        _positions_cpu: torch.Tensor | None = None,
    ) -> None:
        self._grams[key] = K
        if eig_gram is not None and K is not None:
            self._eig_grams[key] = eig_gram
        else:
            self._eig_grams.pop(key, None)
        if _owned and K is not None:
            self._owned_grams.add(key)
        else:
            self._owned_grams.discard(key)
        if _full_n is not None and K is not None:
            self._full_ns[key] = int(_full_n)
        else:
            self._full_ns.pop(key, None)
        if _positions is not None and K is not None:
            self._positions[key] = _positions
            if _positions_cpu is not None:
                self._positions_cpu[key] = _positions_cpu
            else:
                self._positions_cpu.pop(key, None)
        else:
            self._positions.pop(key, None)
            self._positions_cpu.pop(key, None)
        if self._kernels is not None:
            self._kernels.pop(key, None)

    def put_states(self, key: tuple[str, int], x: torch.Tensor) -> None:
        """Compute and stage standardized kernel (compact ``[|U|, |U|]`` when ``sampled_indices`` applies)."""
        xs = _standardize_rows(x)
        if xs is None:
            self.put_gram(key, None)
            return
        N, d = int(xs.shape[0]), int(xs.shape[1])
        pos_cpu = self._resolve_positions(key, N)
        if pos_cpu is not None and int(pos_cpu.numel()) == 0:
            self.put_gram(key, None)
            return

        if min(N, d) > _LANCZOS_THRESHOLD:
            lam1 = _lanczos_top_eig(xs)
            if pos_cpu is not None:
                pos_dev = pos_cpu.to(device=xs.device, dtype=torch.long)
                xs_sub = xs.index_select(0, pos_dev)
                with no_tf32():
                    K_sub = xs_sub @ xs_sub.T
                K_sub = (0.5 * (K_sub + K_sub.T)).float()
                W = _gram_to_kernel(K_sub, lam1, full_n=N, inplace=True)
                self._put_ready(key, W, positions=pos_dev, positions_cpu=pos_cpu)
            else:
                with no_tf32():
                    K = xs @ xs.T
                K = (0.5 * (K + K.T)).float()
                W = _gram_to_kernel(K, lam1, full_n=N, inplace=True)
                self._put_ready(key, W, positions=None)
            return

        if pos_cpu is not None:
            pos_dev = pos_cpu.to(device=xs.device, dtype=torch.long)
            xs_sub = xs.index_select(0, pos_dev)
            with no_tf32():
                K_sub = xs_sub @ xs_sub.T
                G_eig = (xs.T @ xs) if N > d else (xs @ xs.T)
            K_sub = (0.5 * (K_sub + K_sub.T)).float()
            eig_g = (0.5 * (G_eig + G_eig.T)).float()
            self.put_gram(
                key,
                K_sub,
                eig_gram=eig_g,
                _owned=True,
                _full_n=N,
                _positions=pos_dev,
                _positions_cpu=pos_cpu,
            )
        else:
            with no_tf32():
                K = xs @ xs.T
                eig_g_full = (xs.T @ xs) if N > d else None
            K = (0.5 * (K + K.T)).float()
            if eig_g_full is not None:
                eig_g_full = (0.5 * (eig_g_full + eig_g_full.T)).float()
            self.put_gram(key, K, eig_gram=eig_g_full, _owned=True)

    def positions(self, key: tuple[str, int]) -> torch.Tensor | None:
        """Return sorted global position indices for a compact sub-kernel, or ``None`` if full ``[N, N]``."""
        self.prepare()
        return self._positions.get(key)

    def positions_cpu(self, key: tuple[str, int]) -> torch.Tensor | None:
        """Return CPU ``long`` global position indices for a compact sub-kernel (zero GPU sync)."""
        self.prepare()
        pos_c = self._positions_cpu.get(key)
        if pos_c is not None:
            return pos_c
        pos_d = self._positions.get(key)
        if pos_d is None:
            return None
        pos_c = pos_d.detach().to(device="cpu", dtype=torch.long)
        self._positions_cpu[key] = pos_c
        return pos_c

    def prepare(self) -> None:
        if not self._grams and self._kernels is not None:
            return
        resolved: dict[tuple[str, int], torch.Tensor | None] = {} if self._kernels is None else dict(self._kernels)
        valid_keys: list[tuple[str, int]] = []
        valid_grams: list[torch.Tensor | None] = []
        valid_eigs: list[torch.Tensor | None] = []
        valid_owned: list[bool] = []
        valid_full_ns: list[int] = []
        for k, K in self._grams.items():
            if K is None:
                resolved[k] = None
            else:
                valid_keys.append(k)
                valid_grams.append(K)
                valid_eigs.append(self._eig_grams.get(k))
                valid_owned.append(k in self._owned_grams)
                valid_full_ns.append(self._full_ns.get(k, int(K.shape[0])))
        self._grams.clear()
        self._eig_grams.clear()
        self._owned_grams.clear()
        self._full_ns.clear()
        if valid_grams:
            # All sites in one doc share N and device; group by (full_n, eig_dim, device) defensively.
            groups: dict[tuple[int, int | None, torch.device], list[int]] = {}
            for idx, K in enumerate(valid_grams):
                assert K is not None
                eg = valid_eigs[idx]
                eig_dim = None if eg is None else int(eg.shape[0])
                groups.setdefault((valid_full_ns[idx], eig_dim, K.device), []).append(idx)
            for (N, eig_dim, _dev), idxs in groups.items():
                if N < 2:
                    for i in idxs:
                        K_i = valid_grams[i]
                        assert K_i is not None
                        valid_grams[i] = None
                        valid_eigs[i] = None
                        resolved[valid_keys[i]] = K_i.zero_() if valid_owned[i] else torch.zeros_like(K_i)
                    continue
                denom = float(N * (N - 1))
                if eig_dim is not None:
                    # Exact lam1 from small [eig_dim, eig_dim] eig_gram; scale K (full or sub-kernel) in-place.
                    chunk_b = max(1, (256 << 20) // max(1, eig_dim * eig_dim * 4))
                    for c0 in range(0, len(idxs), chunk_b):
                        sub = idxs[c0 : c0 + chunk_b]
                        e_list: list[torch.Tensor] = []
                        for i in sub:
                            eg_i = valid_eigs[i]
                            assert eg_i is not None
                            e_list.append(eg_i)
                            valid_eigs[i] = None
                        e_stack = torch.stack(e_list, dim=0)
                        del e_list
                        if _dev.type == "mps" and eig_dim > 64:
                            lam1s = _eigvalsh_fast(e_stack.cpu())[:, -1].to(_dev).clamp_min(0.0) / float(N)
                        else:
                            lam1s = _eigvalsh_fast(e_stack)[:, -1].clamp_min(0.0) / float(N)
                        del e_stack
                        inv_scale = torch.where(lam1s > 1e-30, 1.0 / (lam1s * denom), torch.zeros_like(lam1s))
                        for pos, i in enumerate(sub):
                            K_i = valid_grams[i]
                            assert K_i is not None
                            valid_grams[i] = None
                            if valid_owned[i]:
                                K_i.mul_(inv_scale[pos])
                                K_i.fill_diagonal_(0.0)
                                resolved[valid_keys[i]] = K_i
                            else:
                                W_i = K_i * inv_scale[pos]
                                W_i.fill_diagonal_(0.0)
                                resolved[valid_keys[i]] = W_i
                else:
                    # Full [N, N] with N <= d: batch eigvalsh directly on stacked K in <=256 MiB chunks.
                    chunk_b = max(1, (256 << 20) // max(1, N * N * 4))
                    for c0 in range(0, len(idxs), chunk_b):
                        sub = idxs[c0 : c0 + chunk_b]
                        k_list: list[torch.Tensor] = []
                        for i in sub:
                            K_i = valid_grams[i]
                            assert K_i is not None
                            k_list.append(K_i)
                            valid_grams[i] = None
                        stack = torch.stack(k_list, dim=0)
                        del k_list
                        if _dev.type == "mps" and N > 64:
                            lam1s = _eigvalsh_fast(stack.cpu())[:, -1].to(_dev).clamp_min(0.0) / float(N)
                        else:
                            lam1s = _eigvalsh_fast(stack)[:, -1].clamp_min(0.0) / float(N)
                        inv_scale = torch.where(lam1s > 1e-30, 1.0 / (lam1s * denom), torch.zeros_like(lam1s))
                        stack.mul_(inv_scale[:, None, None])
                        stack.diagonal(dim1=-2, dim2=-1).zero_()
                        for pos, i in enumerate(sub):
                            resolved[valid_keys[i]] = stack[pos]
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
    with no_tf32():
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
    w_positions: torch.Tensor | None = None,
    avail_bytes: int | None = None,
    chunk: int = 512,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute one document's ``(Sigma_out, Sigma_in)`` ``[d, d]`` from ``G [d, N, d_in]``.

    - When ``idx`` (length ``M < N`` distinct position indices) is provided, evaluates the exact
      unbiased Horvitz–Thompson U-statistic over ``G[:, idx, :]`` rescaled by ``N(N-1)/(M(M-1))``.
    - When ``w_positions`` is provided, ``W`` is a compact ``[|U|, |U|]`` sub-kernel indexed by
      sorted global positions ``w_positions`` (as returned by :meth:`KernelBank.positions`) and
      global ``idx`` entries are mapped into local ``0..|U|-1`` coordinates automatically.
    - When ``inplace=True`` (and ``idx is None``), centers ``G`` in-place and runs the fast
      upper-triangular product path without duplicating ``G``.
    - Uses a 1-buffer upper-triangular Tensor-Core path with ``out_dtype=work`` on CUDA to avoid
      bf16 output truncation, falling back automatically to a low-VRAM chunked loop (indexing
      ``idx`` per chunk without materializing a full ``[d, M, d_in]`` copy) when VRAM is tight.
    """
    with no_tf32():
        return _doc_hessian_impl(
            G,
            Jd,
            W,
            idx=idx,
            w_positions=w_positions,
            avail_bytes=avail_bytes,
            chunk=chunk,
            inplace=inplace,
        )


def _doc_hessian_impl(
    G: torch.Tensor,
    Jd: torch.Tensor,
    W: torch.Tensor,
    *,
    idx: torch.Tensor | None = None,
    w_positions: torch.Tensor | None = None,
    avail_bytes: int | None = None,
    chunk: int = 512,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    d, N, d_in = int(G.shape[0]), int(G.shape[1]), int(G.shape[2])
    if w_positions is None and int(W.shape[0]) != N:
        raise ValueError(
            f"Kernel W shape {tuple(W.shape)} does not match G position count N={N} (missing w_positions?)"
        )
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
            avail_bytes = _avail_cpu_bytes()

    idx_dev: torch.Tensor | None = None
    M_eff = N
    # On non-CUDA, _mm_out runs in `work` dtype (fp32/fp64), so upcasting once before B = W @ dG
    # avoids holding duplicate bf16 + fp32 buffers and prevents bf16 truncation in W @ dG.
    # On CUDA, exclude float16 because W entries scale as O(1/N^2) and underflow in fp16.
    fast_dt = gdt if (dev.type == "cuda" and gdt != torch.float16) else work
    fast_elem_b = torch.empty((), dtype=fast_dt).element_size()
    Jd_f = _safe_to(Jd, dev, fast_dt)
    if idx is not None and int(idx.numel()) < N:
        M_eff = int(idx.numel())
        if M_eff < 2:
            return torch.zeros(d, d, device=dev, dtype=work), torch.zeros(d_in, d_in, device=dev, dtype=work)
        scale = float(N * (N - 1)) / float(M_eff * (M_eff - 1))
        if w_positions is not None:
            w_pos_1d = w_positions.detach().reshape(-1)
            n_w_pos = int(w_pos_1d.numel())
            if n_w_pos == 0:
                raise ValueError("w_positions is empty and does not cover requested idx entries")
            if int(W.shape[0]) != n_w_pos or int(W.shape[1]) != n_w_pos:
                raise ValueError(
                    f"Kernel W shape {tuple(W.shape)} does not match w_positions length {n_w_pos}"
                )
            if idx.device.type == "cpu" and w_pos_1d.device.type == "cpu":
                idx_cpu = idx.detach().to(dtype=torch.long).reshape(-1)
                w_pos_cpu = w_pos_1d.to(dtype=torch.long)
                w_loc_cpu = torch.searchsorted(w_pos_cpu, idx_cpu)
                in_bounds = w_loc_cpu < n_w_pos
                safe_loc = w_loc_cpu.clamp_max(n_w_pos - 1)
                if not bool((in_bounds & (w_pos_cpu.index_select(0, safe_loc) == idx_cpu)).all()):
                    raise ValueError("w_positions does not cover all requested idx entries")
                if dev.type == "cpu":
                    idx_dev = idx_cpu
                    w_loc = w_loc_cpu
                else:
                    packed = torch.stack((idx_cpu, w_loc_cpu), dim=0).to(device=dev, dtype=torch.long)
                    idx_dev, w_loc = packed[0], packed[1]
            else:
                idx_dev = (
                    idx.detach().reshape(-1)
                    if (idx.device == dev and idx.dtype == torch.long and idx.ndim == 1)
                    else idx.detach().to(device=dev, dtype=torch.long).reshape(-1)
                )
                w_pos_dev = (
                    w_pos_1d
                    if (w_pos_1d.device == dev and w_pos_1d.dtype == torch.long)
                    else w_pos_1d.to(device=dev, dtype=torch.long)
                )
                w_loc = torch.searchsorted(w_pos_dev, idx_dev)
                in_bounds = w_loc < n_w_pos
                safe_loc = w_loc.clamp_max(n_w_pos - 1)
                if not bool((in_bounds & (w_pos_dev.index_select(0, safe_loc) == idx_dev)).all().item()):
                    raise ValueError("w_positions does not cover all requested idx entries")
            W_f = (_safe_to(W, dev, work).index_select(0, w_loc).index_select(1, w_loc) * scale).to(fast_dt)
        else:
            idx_dev = (
                idx.detach().reshape(-1)
                if (idx.device == dev and idx.dtype == torch.long and idx.ndim == 1)
                else idx.detach().to(device=dev, dtype=torch.long).reshape(-1)
            )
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
        if w_positions is not None and int(w_positions.numel()) < N:
            raise ValueError(
                f"Subsampled kernel (len(w_positions)={int(w_positions.numel())} < N={N}) requires explicit idx"
            )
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
        # 1-buffer path: iterate blocks in reverse so B[i0:] is populated on the fly, computing
        # dG_c once per block for both Si and So (zero duplicate G reads / index_selects).
        B = torch.empty(d, M_eff, d_in, device=dev, dtype=fast_dt)
        Si = torch.zeros(d_in, d_in, device=dev, dtype=work)
        So = torch.empty(d, d, device=dev, dtype=work)
        i_step = min(c_i, max(256, (d + 7) // 8))
        j_step = max(256, (d_in + 7) // 8)
        for i0 in reversed(range(0, d, i_step)):
            i1 = min(i0 + i_step, d)
            h = i1 - i0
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
            blk = _mm_out(dG_c.reshape(h, -1), B[i0:].reshape(d - i0, -1).T, work)
            diag = blk[:, :h]
            So[i0:i1, i0:i1] = 0.5 * (diag + diag.T)
            if i1 < d:
                off = blk[:, h:]
                So[i0:i1, i1:] = off
                So[i1:, i0:i1] = off.T
            del dG_c
        del B
        if j_step >= d_in:
            Si = 0.5 * (Si + Si.T)
        else:
            for j0 in range(0, d_in, j_step):
                j1 = min(j0 + j_step, d_in)
                diag = Si[j0:j1, j0:j1]
                diag.copy_(0.5 * (diag + diag.T))
                if j1 < d_in:
                    Si[j1:, j0:j1] = Si[j0:j1, j1:].T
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
        if i_step_o >= d:
            So = 0.5 * (So + So.T)
        else:
            for i0 in range(0, d, i_step_o):
                i1 = min(i0 + i_step_o, d)
                diag = So[i0:i1, i0:i1]
                diag.copy_(0.5 * (diag + diag.T))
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
        if j_step >= d_in:
            Si = 0.5 * (Si + Si.T)
        else:
            for j0 in range(0, d_in, j_step):
                j1 = min(j0 + j_step, d_in)
                diag = Si[j0:j1, j0:j1]
                diag.copy_(0.5 * (diag + diag.T))
                if j1 < d_in:
                    Si[j1:, j0:j1] = Si[j0:j1, j1:].T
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
        extra_accumulators: Iterable[HessianAccumulator] = (),
    ) -> tuple[CovCallback, KernelBank]:
        """Create a ``relp.linearize`` ``CovCallback`` populating a lazy batched :class:`KernelBank`.

        Collects ``("mid", l)`` and ``("in", l)`` for all emitted layers (up to ``layer <= max_layer``
        when ``max_layer`` is given, inclusive so ``("in", L)`` is captured for final ``S_out`` / BAR).
        When every participating accumulator has ``max_positions < N``, builds only compact
        ``[|U|, |U|]`` sub-kernels covering the exact deterministic union of sampled positions.
        """
        extra_acc_list = list(extra_accumulators)
        extra_tgts_set = set(extra_targets)
        acc_specs: list[tuple[HessianAccumulator, int, set[str]]] = [
            (self, sum(self.n_docs), set(self.targets) | extra_tgts_set)
        ]
        for other_acc in extra_acc_list:
            acc_specs.append((other_acc, sum(other_acc.n_docs), set(other_acc.targets)))

        tgts = set(extra_tgts_set)
        for _acc, _did, a_tgts in acc_specs:
            tgts.update(a_tgts)
        want_mid = ("mid" in tgts) or ("attn" in tgts)
        want_in = ("in" in tgts) or ("out" in tgts) or ("mid" in tgts)  # parallel layers use ("in", l) for "mid"

        # Legacy multi-accumulator callers using extra_targets without extra_accumulators cannot
        # know the other accumulator's doc_id / max_positions, so retain full [N, N] kernels.
        can_subsample = (
            (not extra_tgts_set or bool(extra_acc_list))
            and all(acc.max_positions is not None for acc, _did, _a_tgts in acc_specs)
        )

        def _resolve_indices(key: tuple[str, int], N: int) -> torch.Tensor | None:
            k_point, k_layer = key
            parts: list[torch.Tensor] = []
            for acc, doc_seq, a_tgts in acc_specs:
                if acc.max_positions is None or N <= acc.max_positions:
                    return None
                queries: list[tuple[str, int]] = []
                if k_point == "mid":
                    if "mid" in a_tgts:
                        queries.append(("mid", k_layer))
                    if "attn" in a_tgts:
                        queries.append(("attn", k_layer))
                elif k_point == "in":
                    if "in" in a_tgts or "mid" in a_tgts or "out" in a_tgts:
                        queries.append(("in", k_layer))
                    if "mid" in a_tgts:
                        queries.append(("mid", k_layer))
                    if k_layer >= 1 and ("out" in a_tgts or "mid" in a_tgts):
                        queries.append(("out", k_layer - 1))
                for q_pt, q_layer in queries:
                    ix = acc.sample_positions(N, q_layer, q_pt, doc_id=doc_seq)
                    if ix is None:
                        return None
                    parts.append(ix)
            if not parts:
                return None
            if len(parts) == 1:
                return parts[0]
            u = torch.unique(torch.cat(parts), sorted=True)
            return None if int(u.numel()) >= N else u

        bank = KernelBank(sampled_indices=_resolve_indices if can_subsample else None)

        def _cb(point: str, layer: int, x: torch.Tensor, centre: bool) -> None:
            if base_cb is not None:
                base_cb(point, layer, x, centre)
            if x.numel() == 0:
                return
            if max_layer is not None and layer > max_layer:
                return
            if (point == "mid" and want_mid) or (point == "in" and want_in):
                bank.put_states((point, layer), x)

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
        if n_l == 0:
            return []
        if not (w0 > 0.0 and w1 > 0.0):
            return [float("nan")] * n_l
        ratios: list[torch.Tensor] = []
        w_tot = w0 + w1
        for l in range(n_l):
            m0 = a[l] / w0
            m1 = b[l] / w1
            mm = (a[l] + b[l]) / w_tot
            ratios.append((m0 - m1).norm() / mm.norm().clamp_min(1e-12))
        return [float(x) for x in torch.stack(ratios).cpu().tolist()]

    def merge(self, other: HessianAccumulator) -> HessianAccumulator:
        if self.doc_weighting != other.doc_weighting:
            raise ValueError(
                f"Cannot merge HessianAccumulators with different doc_weighting: "
                f"{self.doc_weighting!r} vs {other.doc_weighting!r}"
            )
        if set(self.sums.keys()) != set(other.sums.keys()):
            raise ValueError(
                f"Cannot merge HessianAccumulators with different target keys: "
                f"{sorted(self.sums.keys())!r} vs {sorted(other.sums.keys())!r}"
            )
        for key, tensor in other.sums.items():
            dst = self.sums[key]
            if dst.shape != tensor.shape:
                raise ValueError(
                    f"Cannot merge HessianAccumulators with mismatched shape for {key!r}: "
                    f"{tuple(dst.shape)} vs {tuple(tensor.shape)}"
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
    ev, V = _eigh_fast(sym)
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
    ev = _eigvalsh_fast(sym).clamp_min(0.0)
    return float(ev.mean().item())


def _condition_trace_floor_2d(
    J: torch.Tensor,
    sigma_out: torch.Tensor | None,
    sigma_in: torch.Tensor | None,
    sides: ConditionSides,
    power: float,
    work_dev: torch.device,
    out_dev: torch.device,
) -> torch.Tensor:
    if sides not in ("out", "both", "in"):
        raise ValueError(f"Unknown sides={sides!r}; expected 'out', 'both', or 'in'")
    if sides in ("out", "both") and sigma_out is None:
        raise ValueError(f"sigma_out is required for sides={sides!r}")
    if sides in ("in", "both") and sigma_in is None:
        raise ValueError(f"sigma_in is required for sides={sides!r}")
    out = _safe_to(J.detach(), work_dev, torch.float64)
    d_out, d_in = int(out.shape[0]), int(out.shape[1])
    frob2_t = out.pow(2).sum()
    so_d = _safe_to(sigma_out.detach(), work_dev, torch.float64) if (sides in ("out", "both") and sigma_out is not None) else None
    si_d = _safe_to(sigma_in.detach(), work_dev, torch.float64) if (sides in ("in", "both") and sigma_in is not None) else None
    has_so_t = (so_d != 0).any().to(dtype=torch.float64) if so_d is not None else torch.zeros((), device=work_dev, dtype=torch.float64)
    has_si_t = (si_d != 0).any().to(dtype=torch.float64) if si_d is not None else torch.zeros((), device=work_dev, dtype=torch.float64)
    if work_dev.type != "cpu":
        frob2, has_so_f, has_si_f = torch.stack((frob2_t, has_so_t, has_si_t)).cpu().tolist()
    else:
        frob2 = float(frob2_t.item())
        has_so_f = float(has_so_t.item())
        has_si_f = float(has_si_t.item())
    if not (frob2 > 0.0):
        return _safe_to(J.detach(), out_dev, J.dtype, copy=True)
    if so_d is not None and has_so_f > 0.0:
        p = 0.5 * power if sides == "both" else power
        alpha = frob2 / float(d_out)
        ev, V = _psd_eigh_f64(so_d)
        w = (alpha / (ev + alpha)).pow(p)
        out = (V * w.unsqueeze(0)) @ (V.T @ out)
        del ev, V, w
    if si_d is not None and has_si_f > 0.0:
        p = 0.5 * power if sides == "both" else power
        alpha = frob2 / float(d_in)
        ev, V = _psd_eigh_f64(si_d)
        w = (alpha / (ev + alpha)).pow(p)
        out = ((out @ V) * w.unsqueeze(0)) @ V.T
        del ev, V, w
    return _safe_to(out, out_dev, J.dtype)


@torch.no_grad()
def condition_trace_floor(
    J: torch.Tensor,
    sigma_out: torch.Tensor | None = None,
    sigma_in: torch.Tensor | None = None,
    *,
    sides: ConditionSides = "both",
    power: float = 0.5,
    device: torch.device | str | None = None,
    out_device: torch.device | str | None = None,
) -> torch.Tensor:
    """Zero-tuning signal-trace-floor conditioning on a ``[d, d]`` or ``[L, d, d]`` R- or S-lens."""
    if sides not in ("out", "both", "in"):
        raise ValueError(f"Unknown sides={sides!r}; expected 'out', 'both', or 'in'")
    work_dev = f64_device(J.device if device is None else device)
    out_dev = J.device if out_device is None else torch.device(out_device)
    if J.ndim == 2:
        return _condition_trace_floor_2d(J, sigma_out, sigma_in, sides, power, work_dev, out_dev)
    if J.ndim != 3:
        raise ValueError(f"Expected 2D or 3D J tensor, got shape {tuple(J.shape)}")
    if sides in ("out", "both") and sigma_out is None:
        raise ValueError(f"sigma_out is required for sides={sides!r}")
    if sides in ("in", "both") and sigma_in is None:
        raise ValueError(f"sigma_in is required for sides={sides!r}")
    L, d_out, d_in = int(J.shape[0]), int(J.shape[1]), int(J.shape[2])
    out_dt = torch.float32 if (out_dev.type == "mps" and J.dtype == torch.float64) else J.dtype
    out = torch.empty((L, d_out, d_in), device=out_dev, dtype=out_dt)
    if L == 0:
        return out

    # Process in memory-bounded layer chunks using batched eigh and 1 sync per chunk.
    max_d = max(d_out, d_in)
    if work_dev.type == "cpu":
        chunk_budget = max(256 << 20, min(2 << 30, _avail_cpu_bytes() // 2))
        max_workers = min(8, os.cpu_count() or 4)
        chunk_l = max(1, min(L, max_workers, chunk_budget // max(1, max_d * max_d * 8 * 4)))
    else:
        chunk_budget = 64 << 20
        chunk_l = max(1, min(L, chunk_budget // max(1, max_d * max_d * 8 * 4)))
    p_eff = 0.5 * power if sides == "both" else power
    for l0 in range(0, L, chunk_l):
        l1 = min(L, l0 + chunk_l)
        J_blk = _safe_to(J[l0:l1].detach(), work_dev, torch.float64, copy=True)
        frob2_v = J_blk.pow(2).sum(dim=(-2, -1))
        nz_v = frob2_v > 0.0
        gpu_flags: list[torch.Tensor] = []
        gpu_slots: dict[str, int] = {}
        if work_dev.type != "cpu":
            gpu_slots["nz"] = len(gpu_flags)
            gpu_flags.append(nz_v)
            nz_list: list[bool] = []
        else:
            nz_list = nz_v.tolist()

        so_list: list[bool] = [False] * (l1 - l0)
        if sides in ("out", "both") and sigma_out is not None:
            so_nz = (sigma_out[l0:l1].detach() != 0).any(dim=(-2, -1))
            if so_nz.device == work_dev and work_dev.type != "cpu":
                gpu_slots["so"] = len(gpu_flags)
                gpu_flags.append(so_nz)
            else:
                so_list = so_nz.cpu().tolist()

        si_list: list[bool] = [False] * (l1 - l0)
        if sides in ("in", "both") and sigma_in is not None:
            si_nz = (sigma_in[l0:l1].detach() != 0).any(dim=(-2, -1))
            if si_nz.device == work_dev and work_dev.type != "cpu":
                gpu_slots["si"] = len(gpu_flags)
                gpu_flags.append(si_nz)
            else:
                si_list = si_nz.cpu().tolist()

        if gpu_flags:
            pulled = torch.stack(gpu_flags, dim=0).cpu()
            if "nz" in gpu_slots:
                nz_list = pulled[gpu_slots["nz"]].tolist()
            if "so" in gpu_slots:
                so_list = pulled[gpu_slots["so"]].tolist()
            if "si" in gpu_slots:
                si_list = pulled[gpu_slots["si"]].tolist()

        if sides in ("out", "both") and sigma_out is not None:
            so_idx = [i for i in range(l1 - l0) if nz_list[i] and so_list[i]]
            if so_idx:
                idx_t = torch.tensor(so_idx, device=work_dev, dtype=torch.long)
                idx_src = idx_t if sigma_out.device == work_dev else torch.tensor(
                    so_idx, device=sigma_out.device, dtype=torch.long
                )
                so_sub = _safe_to(sigma_out[l0:l1].detach().index_select(0, idx_src), work_dev, torch.float64)
                ev, V = _psd_eigh_f64(so_sub)
                alpha = (frob2_v.index_select(0, idx_t) / float(d_out)).unsqueeze(-1)
                w = (alpha / (ev + alpha)).pow(p_eff)
                J_sub = J_blk.index_select(0, idx_t)
                J_blk.index_copy_(0, idx_t, torch.bmm(V * w.unsqueeze(1), torch.bmm(V.mT, J_sub)))
                del so_sub, ev, V, w, J_sub

        if sides in ("in", "both") and sigma_in is not None:
            si_idx = [i for i in range(l1 - l0) if nz_list[i] and si_list[i]]
            if si_idx:
                idx_t = torch.tensor(si_idx, device=work_dev, dtype=torch.long)
                idx_src = idx_t if sigma_in.device == work_dev else torch.tensor(
                    si_idx, device=sigma_in.device, dtype=torch.long
                )
                si_sub = _safe_to(sigma_in[l0:l1].detach().index_select(0, idx_src), work_dev, torch.float64)
                ev, V = _psd_eigh_f64(si_sub)
                alpha = (frob2_v.index_select(0, idx_t) / float(d_in)).unsqueeze(-1)
                w = (alpha / (ev + alpha)).pow(p_eff)
                J_sub = J_blk.index_select(0, idx_t)
                J_blk.index_copy_(0, idx_t, torch.bmm(torch.bmm(J_sub, V) * w.unsqueeze(1), V.mT))
                del si_sub, ev, V, w, J_sub

        out[l0:l1] = _safe_to(J_blk, out_dev, out_dt)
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
