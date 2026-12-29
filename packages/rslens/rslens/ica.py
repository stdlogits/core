"""Pure-PyTorch batched symmetric ``logcosh`` FastICA, exact-inverse PCA whitening, and block-split head fitting.

Combines:
- SVD polar decorrelation ``U @ Vh`` in FP64 (strictly orthogonal even on rank-deficient updates),
- Haar-distributed random orthogonal initialization (with exact zero-safe positive-diagonal QR),
- IEEE FP32 (TF32 disabled) matmuls with FP64 decorrelation and memory-bounded head chunking,
- Convergence polling every ``_CHECK_EVERY = 10`` iterations while freezing converged heads on the
  exact iteration they meet ``tol``, giving zero per-iteration CUDA host syncs AND exact parity
  between single and batched solves,
- Block-split ``fit_heads`` (``split_mask``) for RoPE/NoPE QK-ICA and synthetic OV bases.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from relp._device import f64_device, no_tf32

from rslens.hessian import _eigh_fast, _safe_to

_CHECK_EVERY: int = 10


@dataclass(frozen=True, eq=False)
class PCAWhitening:
    """Exact-inverse live-subspace PCA whitening of ``X`` ``[N, d]`` in FP64.

    ``W_white @ A_white == I_d`` to machine precision, with live components occupying rows/cols
    ``0 .. rank - 1`` and the orthogonal null space completing ``rank .. d - 1``.
    """

    mean: torch.Tensor
    scale: torch.Tensor
    eigvecs: torch.Tensor
    rank: int
    Z: torch.Tensor
    W_white: torch.Tensor
    A_white: torch.Tensor


@torch.no_grad()
def moments(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-column excess kurtosis and skewness of ``y`` ``[N, D]`` in FP64 (CPU output)."""
    work = f64_device(y.device)
    yd = _safe_to(y.detach(), work, torch.float64)
    yc = yd - yd.mean(dim=0, keepdim=True)
    yc2 = yc * yc
    v = yc2.mean(dim=0).clamp_min(1e-30)
    kurt = (yc2 * yc2).mean(dim=0) / v.square() - 3.0
    skew = (yc2 * yc).mean(dim=0) / (v * v.sqrt())
    return kurt.cpu(), skew.cpu()


def _decorrelate_eigh(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sync-free FP64 eigh polar step returning ``(polar, well_conditioned_mask)``."""
    G = W @ W.mT
    G = 0.5 * (G + G.mT)
    ev, U = _eigh_fast(G)
    cond = ev[..., 0] > 1e-12 * ev[..., -1].clamp_min(1e-30)
    out = (U * ev.clamp_min(1e-300).rsqrt().unsqueeze(-2)) @ (U.mT @ W)
    return out, cond


def _decorrelate(W: torch.Tensor) -> torch.Tensor:
    """Orthogonal polar factor ``U @ Vh`` in FP64 (supports ``[r, r]`` and ``[B, r, r]``)."""
    G = W @ W.mT
    G = 0.5 * (G + G.mT)
    ev, U = torch.linalg.eigh(G)
    cond = ev[..., 0] > 1e-12 * ev[..., -1].clamp_min(1e-30)
    if bool(cond.all().item()):
        return (U * ev.rsqrt().unsqueeze(-2)) @ (U.mT @ W)
    if W.ndim == 2:
        U_s, _, Vh = torch.linalg.svd(W)
        return U_s @ Vh
    out = torch.empty_like(W)
    if bool(cond.any().item()):
        out[cond] = (U[cond] * ev[cond].rsqrt().unsqueeze(-2)) @ (U[cond].mT @ W[cond])
    bad = ~cond
    U_s, _, Vh = torch.linalg.svd(W[bad])
    out[bad] = U_s @ Vh
    return out


def _stack_or_view_f32(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Return ``[B, N, r]`` FP32, using a zero-copy ``as_strided`` view when slices are consecutive."""
    b = len(tensors)
    t0 = tensors[0].detach()
    if b == 1:
        return t0.float().unsqueeze(0)
    if t0.dtype == torch.float32 and t0.is_contiguous():
        n, r = int(t0.shape[0]), int(t0.shape[1])
        stride0 = n * r
        base_ptr = t0.untyped_storage().data_ptr()
        off0 = int(t0.storage_offset())
        dev = t0.device
        ok = True
        for idx in range(1, b):
            ti = tensors[idx].detach()
            if (
                ti.dtype != torch.float32
                or ti.device != dev
                or not ti.is_contiguous()
                or ti.untyped_storage().data_ptr() != base_ptr
                or int(ti.storage_offset()) != off0 + idx * stride0
            ):
                ok = False
                break
        if ok:
            return t0.as_strided((b, n, r), (stride0, r, 1), storage_offset=off0)
    return torch.stack([t.detach().float() for t in tensors], dim=0)


def _random_rotation(r: int, seed: int) -> torch.Tensor:
    """Haar-distributed random orthogonal matrix ``[r, r]`` in FP64 on CPU."""
    g = torch.Generator().manual_seed(int(seed))
    q, s = torch.linalg.qr(torch.randn(r, r, generator=g, dtype=torch.float64))
    signs = torch.where(torch.diagonal(s) >= 0.0, 1.0, -1.0)
    return q * signs.unsqueeze(0)


def best_cos(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """For each column of ``A``, the largest ``|cos|`` with any column of ``B``."""
    work = f64_device(A.device)
    ad = A.detach().to(work).double()
    bd = B.detach().to(work).double()
    a = ad / ad.norm(dim=0, keepdim=True).clamp_min(1e-30)
    b = bd / bd.norm(dim=0, keepdim=True).clamp_min(1e-30)
    return (a.T @ b).abs().max(dim=1).values


@torch.no_grad()
def fastica(
    Z: torch.Tensor,
    *,
    seed: int = 0,
    max_iter: int = 400,
    tol: float = 1e-4,
    check_every: int = _CHECK_EVERY,
) -> tuple[torch.Tensor, int]:
    """Symmetric ``logcosh`` FastICA on whitened rows ``Z`` ``[N, r]``.

    Returns ``(R, iters)`` where ``R`` is an ``[r, r]`` FP64 orthogonal matrix on CPU.
    Heavy projections run in IEEE FP32 (TF32 disabled), decorrelation in FP64 (on CUDA if ``Z``
    is on CUDA, else CPU), and convergence is polled every ``check_every`` iterations while
    freezing ``R`` at the exact iteration ``tol`` is reached.
    """
    n, r = int(Z.shape[0]), int(Z.shape[1])
    if r == 0:
        return torch.empty(0, 0, dtype=torch.float64), 0
    if n == 0:
        return torch.eye(r, dtype=torch.float64), 0
    step_poll = max(1, int(check_every))
    Zf = Z.detach().float()
    if not bool(torch.isfinite(Zf).all().item()):
        raise ValueError("fastica input Z contains non-finite values")
    zdev = Zf.device
    f64_dev = f64_device(zdev)
    R = _random_rotation(r, seed).to(f64_dev)
    done_t = torch.tensor(False, device=f64_dev, dtype=torch.bool)
    it_t = torch.tensor(max_iter, device=f64_dev, dtype=torch.int32)
    it_cur = torch.zeros((), device=f64_dev, dtype=torch.int32)
    R_snap = R
    done_snap = done_t
    it_snap = it_t
    had_bad = torch.tensor(False, device=f64_dev, dtype=torch.bool)
    win_start = 1

    with no_tf32():
        for it in range(1, max_iter + 1):
            it_cur.add_(1)
            Rf = R.float() if f64_dev == zdev else R.float().to(zdev)
            g = Zf @ Rf.T
            g.tanh_()
            gtz_f = g.T @ Zf
            gp_f = 1.0 - g.norm(dim=0).square() / float(n)
            if f64_dev != zdev:
                packed = torch.cat((gtz_f, gp_f.unsqueeze(-1)), dim=-1).to(f64_dev).double()
                gtz = packed[:, :-1] / float(n)
                gp = packed[:, -1]
            else:
                gtz = gtz_f.double() / float(n)
                gp = gp_f.double()
            R_new, cond = _decorrelate_eigh(gtz - gp[:, None] * R)
            had_bad = had_bad | ((~done_t) & (~cond))
            delta = (1.0 - (R_new * R).sum(dim=1).abs()).max()
            now_done = (~done_t) & (~had_bad) & (delta < tol)
            it_t = torch.where(now_done, it_cur, it_t)
            # Freeze R once converged or flagged for window replay so NaN/ill-conditioned updates never feed into eigh.
            R = torch.where(done_t | had_bad, R, R_new)
            done_t = done_t | now_done
            if it % step_poll == 0 or it == max_iter:
                if f64_dev.type != "cpu":
                    done_flag, bad_flag = torch.stack((done_t, had_bad)).cpu().tolist()
                else:
                    done_flag = bool(done_t.item())
                    bad_flag = bool(had_bad.item())
                if bad_flag:
                    R = R_snap
                    done_t = done_snap
                    it_t = it_snap
                    rep_cur = torch.tensor(win_start - 1, device=f64_dev, dtype=torch.int32)
                    for _ in range(win_start, it + 1):
                        rep_cur.add_(1)
                        Rf = R.float() if f64_dev == zdev else R.float().to(zdev)
                        g = Zf @ Rf.T
                        g.tanh_()
                        gtz_f = g.T @ Zf
                        gp_f = 1.0 - g.norm(dim=0).square() / float(n)
                        if f64_dev != zdev:
                            packed = torch.cat((gtz_f, gp_f.unsqueeze(-1)), dim=-1).to(f64_dev).double()
                            gtz = packed[:, :-1] / float(n)
                            gp = packed[:, -1]
                        else:
                            gtz = gtz_f.double() / float(n)
                            gp = gp_f.double()
                        R_new = _decorrelate(gtz - gp[:, None] * R)
                        delta = (1.0 - (R_new * R).sum(dim=1).abs()).max()
                        now_done = (~done_t) & (delta < tol)
                        it_t = torch.where(now_done, rep_cur, it_t)
                        R = torch.where(done_t, R, R_new)
                        done_t = done_t | now_done
                    done_flag = bool(done_t.item())
                if done_flag:
                    return R.cpu(), int(it_t.item())
                R_snap = R
                done_snap = done_t
                it_snap = it_t
                had_bad = torch.tensor(False, device=f64_dev, dtype=torch.bool)
                win_start = it + 1
    return R.cpu(), int(it_t.item())


@torch.no_grad()
def fastica_batched(
    Zs: Sequence[torch.Tensor],
    seeds: Sequence[int],
    *,
    max_iter: int = 400,
    tol: float = 1e-4,
    check_every: int = _CHECK_EVERY,
) -> list[tuple[torch.Tensor, int]]:
    """Batched symmetric ``logcosh`` FastICA grouping heads sharing ``(N, r, device)``.

    Uses ``torch.bmm`` and batched FP64 SVD polar decorrelation, with memory-bounded chunking
    (~2 GiB peak) and convergence polling every ``check_every`` iterations (freezing converged
    heads at their exact convergence step before compacting them out).
    """
    if len(Zs) != len(seeds):
        raise ValueError(f"Zs length {len(Zs)} != seeds length {len(seeds)}")
    step_poll = max(1, int(check_every))
    out: list[tuple[torch.Tensor, int] | None] = [None] * len(Zs)
    groups: dict[tuple[int, int, torch.device], list[int]] = {}
    for i, Z in enumerate(Zs):
        if int(Z.shape[1]) == 0:
            out[i] = (torch.empty(0, 0, dtype=torch.float64), 0)
        elif int(Z.shape[0]) == 0:
            out[i] = (torch.eye(int(Z.shape[1]), dtype=torch.float64), 0)
        else:
            groups.setdefault((int(Z.shape[0]), int(Z.shape[1]), Z.device), []).append(i)

    with no_tf32():
        for (n, r, zdev), idxs in groups.items():
            if len(idxs) == 1:
                i = idxs[0]
                out[i] = fastica(Zs[i], seed=int(seeds[i]), max_iter=max_iter, tol=tol, check_every=step_poll)
                continue
            f64_dev = f64_device(zdev)
            chunk_h = max(1, (2 * (1 << 30)) // max(1, n * r * 16))
            for s0 in range(0, len(idxs), chunk_h):
                sub = idxs[s0 : s0 + chunk_h]
                Bh = len(sub)
                Za = _stack_or_view_f32([Zs[i] for i in sub])  # [Bh, n, r]
                if not bool(torch.isfinite(Za).all().item()):
                    bad_i = [sub[bi] for bi in range(Bh) if not bool(torch.isfinite(Za[bi]).all().item())]
                    raise ValueError(f"fastica_batched input Zs contains non-finite values at indices {bad_i}")
                Ra = torch.stack([_random_rotation(r, int(seeds[i])) for i in sub], dim=0).to(f64_dev)
                R_final: list[torch.Tensor | None] = [None] * Bh
                it_final: list[int] = [max_iter] * Bh
                live = list(range(Bh))
                done_mask = torch.zeros(Bh, device=f64_dev, dtype=torch.bool)
                first_it = torch.full((Bh,), max_iter, device=f64_dev, dtype=torch.int32)
                it_cur = torch.zeros((), device=f64_dev, dtype=torch.int32)
                Ra_snap = Ra
                done_snap = done_mask
                first_it_snap = first_it
                had_bad = torch.zeros(Bh, device=f64_dev, dtype=torch.bool)
                win_start = 1

                for it in range(1, max_iter + 1):
                    it_cur.add_(1)
                    Rf = Ra.float() if f64_dev == zdev else Ra.float().to(zdev)
                    g = torch.bmm(Za, Rf.mT)
                    g.tanh_()
                    gtz_f = torch.bmm(g.mT, Za)
                    gp_f = 1.0 - g.norm(dim=1).square() / float(n)
                    if f64_dev != zdev:
                        packed = torch.cat((gtz_f, gp_f.unsqueeze(-1)), dim=-1).to(f64_dev).double()
                        gtz = packed[..., :-1] / float(n)
                        gp = packed[..., -1]
                    else:
                        gtz = gtz_f.double() / float(n)
                        gp = gp_f.double()
                    R_new, cond = _decorrelate_eigh(gtz - gp.unsqueeze(-1) * Ra)
                    had_bad = had_bad | ((~done_mask) & (~cond))
                    delta = (1.0 - (R_new * Ra).sum(dim=-1).abs()).amax(dim=-1)
                    now_done = (~done_mask) & (~had_bad) & (delta < tol)
                    first_it = torch.where(now_done, it_cur, first_it)
                    Ra = torch.where((done_mask | had_bad)[:, None, None], Ra, R_new)
                    done_mask = done_mask | now_done

                    if it % step_poll == 0 or it == max_iter:
                        poll_cpu = torch.stack(
                            (done_mask.to(torch.int32), had_bad.to(torch.int32), first_it), dim=0
                        ).cpu()
                        done_list = [bool(x) for x in poll_cpu[0].tolist()]
                        bad_list = [bool(x) for x in poll_cpu[1].tolist()]
                        it_list = [int(x) for x in poll_cpu[2].tolist()]
                        if any(bad_list):
                            bad_pos = [pos for pos, is_bad in enumerate(bad_list) if is_bad]
                            bp_z = torch.tensor(bad_pos, device=zdev, dtype=torch.long)
                            bp_f = bp_z if f64_dev == zdev else bp_z.to(f64_dev)
                            Za_b = Za.index_select(0, bp_z)
                            Ra_b = Ra_snap.index_select(0, bp_f)
                            done_b = done_snap.index_select(0, bp_f)
                            it_b = first_it_snap.index_select(0, bp_f)
                            rep_cur = torch.tensor(win_start - 1, device=f64_dev, dtype=torch.int32)
                            for _ in range(win_start, it + 1):
                                rep_cur.add_(1)
                                Rf_b = Ra_b.float() if f64_dev == zdev else Ra_b.float().to(zdev)
                                g_b = torch.bmm(Za_b, Rf_b.mT)
                                g_b.tanh_()
                                gtz_fb = torch.bmm(g_b.mT, Za_b)
                                gp_fb = 1.0 - g_b.norm(dim=1).square() / float(n)
                                if f64_dev != zdev:
                                    packed_b = torch.cat((gtz_fb, gp_fb.unsqueeze(-1)), dim=-1).to(f64_dev).double()
                                    gtz_b = packed_b[..., :-1] / float(n)
                                    gp_b = packed_b[..., -1]
                                else:
                                    gtz_b = gtz_fb.double() / float(n)
                                    gp_b = gp_fb.double()
                                R_new_b = _decorrelate(gtz_b - gp_b.unsqueeze(-1) * Ra_b)
                                delta_b = (1.0 - (R_new_b * Ra_b).sum(dim=-1).abs()).amax(dim=-1)
                                now_done_b = (~done_b) & (delta_b < tol)
                                it_b = torch.where(now_done_b, rep_cur, it_b)
                                Ra_b = torch.where(done_b[:, None, None], Ra_b, R_new_b)
                                done_b = done_b | now_done_b
                            Ra.index_copy_(0, bp_f, Ra_b)
                            done_mask.index_copy_(0, bp_f, done_b)
                            first_it.index_copy_(0, bp_f, it_b)
                            refreshed = torch.stack((done_mask.to(torch.int32), first_it), dim=0).cpu()
                            done_list = [bool(x) for x in refreshed[0].tolist()]
                            it_list = [int(x) for x in refreshed[1].tolist()]
                        if any(done_list):
                            keep_pos: list[int] = []
                            for pos, is_done in enumerate(done_list):
                                if is_done:
                                    R_final[live[pos]] = Ra[pos].cpu()
                                    it_final[live[pos]] = int(it_list[pos])
                                else:
                                    keep_pos.append(pos)
                            if not keep_pos:
                                live = []
                                break
                            live = [live[p] for p in keep_pos]
                            kp_z = torch.tensor(keep_pos, device=zdev, dtype=torch.long)
                            kp_f = kp_z if f64_dev == zdev else kp_z.to(f64_dev)
                            Za = Za.index_select(0, kp_z)
                            Ra = Ra.index_select(0, kp_f)
                            done_mask = done_mask.index_select(0, kp_f)
                            first_it = first_it.index_select(0, kp_f)
                        Ra_snap = Ra
                        done_snap = done_mask
                        first_it_snap = first_it
                        had_bad = torch.zeros(len(live), device=f64_dev, dtype=torch.bool)
                        win_start = it + 1

                for pos, bi in enumerate(live):
                    if R_final[bi] is None:
                        R_final[bi] = Ra[pos].cpu()
                for bi, orig in enumerate(sub):
                    rf = R_final[bi]
                    assert rf is not None
                    out[orig] = (rf, it_final[bi])

    return [item for item in out if item is not None]


@torch.no_grad()
def _whiten_heads(
    X: torch.Tensor,
    rank_tol: float,
    dev: torch.device,
) -> list[PCAWhitening]:
    """Batched exact-inverse PCA whitening across heads of ``X`` ``[N, H, d]``."""
    f64_dev = f64_device(dev)
    N, H, d = int(X.shape[0]), int(X.shape[1]), int(X.shape[2])
    if N == 0:
        eye = torch.eye(d, dtype=torch.float64)
        return [
            PCAWhitening(
                mean=torch.zeros(d, dtype=torch.float64),
                scale=torch.empty(0, dtype=torch.float64),
                eigvecs=eye.clone(),
                rank=0,
                Z=torch.empty(0, 0, dtype=torch.float32, device=dev),
                W_white=eye.clone(),
                A_white=eye.clone(),
            )
            for _ in range(H)
        ]
    cov_dt = torch.float32 if dev.type == "mps" else torch.float64
    cov_dev = dev if dev.type == "mps" else f64_dev
    elem_b = 4 if cov_dt == torch.float32 else 8
    out: list[PCAWhitening] = []
    with no_tf32():
        bh = H
        mean_acc = torch.zeros((bh, d), dtype=torch.float64, device=f64_dev)
        m2_acc = torch.zeros((bh, d, d), dtype=torch.float64, device=f64_dev)
        n_acc = 0
        n_step = max(1, min(N, (64 << 20) // max(1, bh * d * elem_b)))
        for s in range(0, N, n_step):
            e_n = min(N, s + n_step)
            n_c = e_n - s
            xb = _safe_to(X[s:e_n].detach(), cov_dev, cov_dt).transpose(0, 1).contiguous()
            mu_b = xb.mean(dim=1)
            rc = xb - mu_b[:, None]
            m2_b = torch.bmm(rc.mT, rc)
            mu_b64 = mu_b if (cov_dev == f64_dev and cov_dt == torch.float64) else _safe_to(mu_b, f64_dev, torch.float64)
            m2_b64 = m2_b if (cov_dev == f64_dev and cov_dt == torch.float64) else _safe_to(m2_b, f64_dev, torch.float64)
            if n_acc == 0:
                mean_acc.copy_(mu_b64)
                m2_acc.copy_(m2_b64)
                n_acc = n_c
            else:
                n_new = n_acc + n_c
                delta = mu_b64 - mean_acc
                m2_acc.add_(m2_b64)
                m2_acc.add_(
                    delta.unsqueeze(-1) * delta.unsqueeze(-2),
                    alpha=float(n_acc * n_c) / float(n_new),
                )
                mean_acc.add_(delta, alpha=float(n_c) / float(n_new))
                n_acc = n_new
        mu_c = mean_acc.cpu()
        cov = m2_acc / float(max(N - 1, 1))
        cov = 0.5 * (cov + cov.mT)
        e, U = _eigh_fast(cov)
        e, U = e.flip(-1), U.flip(-1)
        e_c, U_c = e.cpu(), U.cpu()

        ranks: list[int] = []
        for g in range(bh):
            e0 = float(e_c[g, 0].item())
            if e0 <= 1e-24:
                ranks.append(0)
            else:
                ranks.append(max(1, int((e_c[g] > rank_tol * e0).sum().item())))

        mu_dev = _safe_to(mu_c, dev, torch.float32)
        proj_step = max(1, min(N, (64 << 20) // max(1, bh * d * 4)))
        Z_batch: torch.Tensor | None = None
        Z_heads: list[torch.Tensor | None] | None = None
        if bh > 1 and len(set(ranks)) == 1 and ranks[0] > 0:
            r_common = ranks[0]
            s_all = e_c[:, :r_common].clamp_min(1e-30).sqrt()
            proj_all = (U_c[:, :, :r_common] / s_all.unsqueeze(1)).float().to(dev)
            Z_batch = torch.empty((bh, N, r_common), dtype=torch.float32, device=dev)
            for s in range(0, N, proj_step):
                e_n = min(N, s + proj_step)
                xc = _safe_to(X[s:e_n].detach(), dev, torch.float32).transpose(0, 1) - mu_dev[:, None]
                Z_batch[:, s:e_n] = torch.bmm(xc.contiguous(), proj_all)
        elif any(r > 0 for r in ranks):
            Z_heads = [
                None if ranks[g] == 0 else torch.empty((N, ranks[g]), dtype=torch.float32, device=dev)
                for g in range(bh)
            ]
            proj_heads: list[torch.Tensor | None] = [
                None
                if ranks[g] == 0
                else (U_c[g, :, : ranks[g]] / e_c[g, : ranks[g]].clamp_min(1e-30).sqrt()[None]).float().to(dev)
                for g in range(bh)
            ]
            for s in range(0, N, proj_step):
                e_n = min(N, s + proj_step)
                xc = _safe_to(X[s:e_n].detach(), dev, torch.float32).transpose(0, 1) - mu_dev[:, None]
                for g in range(bh):
                    zg = Z_heads[g]
                    pg = proj_heads[g]
                    if zg is not None and pg is not None:
                        zg[s:e_n] = xc[g] @ pg

        for g in range(bh):
            rank = ranks[g]
            if rank == 0:
                eye = torch.eye(d, dtype=torch.float64)
                out.append(
                    PCAWhitening(
                        mean=mu_c[g],
                        scale=torch.empty(0, dtype=torch.float64),
                        eigvecs=eye,
                        rank=0,
                        Z=torch.empty(N, 0, dtype=torch.float32, device=dev),
                        W_white=eye,
                        A_white=eye,
                    )
                )
                continue
            s_c = e_c[g, :rank].clamp_min(1e-30).sqrt()
            u_g = U_c[g]
            if Z_batch is not None:
                Z = Z_batch[g]
            else:
                assert Z_heads is not None
                zg = Z_heads[g]
                assert zg is not None
                Z = zg
            W_white = torch.cat((u_g[:, :rank].T / s_c[:, None], u_g[:, rank:].T), dim=0)
            A_white = torch.cat((u_g[:, :rank] * s_c[None, :], u_g[:, rank:]), dim=1)
            out.append(
                PCAWhitening(
                    mean=mu_c[g],
                    scale=s_c,
                    eigvecs=u_g,
                    rank=rank,
                    Z=Z,
                    W_white=W_white,
                    A_white=A_white,
                )
            )
        del cov, e, U, Z_batch, Z_heads
    return out


@torch.no_grad()
def whiten_pca(
    X: torch.Tensor,
    *,
    rank_tol: float = 1e-4,
    device: torch.device | str | None = None,
) -> PCAWhitening:
    """Exact-inverse live-subspace PCA whitening of ``X`` ``[N, d]`` in FP64."""
    dev = X.device if device is None else torch.device(device)
    return _whiten_heads(X[:, None, :], rank_tol=rank_tol, dev=dev)[0]


@torch.no_grad()
def fit_ica_basis(
    X: torch.Tensor,
    *,
    seed: int = 0,
    rank_tol: float = 1e-4,
    max_iter: int = 400,
    tol: float = 1e-4,
    check_every: int = _CHECK_EVERY,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Fit exact-inverse live-subspace ``logcosh`` FastICA on ``X`` ``[N, d]``.

    Returns ``{"filters": W, "patterns": A, "mean": mu, "rank": rank, "iters": iters}`` in FP64
    on CPU, satisfying ``W @ A == I_d`` to machine precision.
    """
    pca = whiten_pca(X, rank_tol=rank_tol, device=device)
    if pca.rank == 0:
        d = int(X.shape[1])
        eye = torch.eye(d, dtype=torch.float64)
        return {"filters": eye, "patterns": eye.clone(), "mean": pca.mean, "rank": 0, "iters": 0}
    R, iters = fastica(pca.Z, seed=seed, max_iter=max_iter, tol=tol, check_every=check_every)
    U_live = pca.eigvecs[:, : pca.rank]
    U_dead = pca.eigvecs[:, pca.rank :]
    W = torch.cat(((R / pca.scale[None, :]) @ U_live.T, U_dead.T), dim=0)
    A = torch.cat(((U_live * pca.scale[None, :]) @ R.T, U_dead), dim=1)
    return {"filters": W, "patterns": A, "mean": pca.mean, "rank": pca.rank, "iters": iters}


@torch.no_grad()
def finish_basis(
    X: torch.Tensor,
    whole: Mapping[str, Any],
    halves: Sequence[Mapping[str, Any]],
    *,
    device: torch.device | str = "cpu",
    _proj: torch.Tensor | None = None,
    _moments: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Orient (positive skew) and order (by split-half stability) a fitted ICA basis."""
    W = whole["filters"].clone()
    A = whole["patterns"].clone()
    r = int(whole["rank"])
    d = int(W.shape[0])
    if r == 0:
        nan = torch.full((d,), float("nan"), dtype=torch.float64)
        return {
            "filters": W,
            "patterns": A,
            "mean": whole["mean"],
            "live": torch.zeros(d, dtype=torch.bool),
            "stability": nan.clone(),
            "kurtosis": nan.clone(),
            "skew": nan.clone(),
            "rank": 0,
            "iters": whole["iters"],
        }
    if _moments is not None:
        kurt, skew = _moments
    else:
        f64_dev = f64_device(device)
        if _proj is not None:
            proj = _proj
        else:
            proj = (_safe_to(X.detach(), f64_dev, torch.float64) - whole["mean"].to(f64_dev)) @ W[:r].to(f64_dev).T
        kurt, skew = moments(proj)
    sign = torch.where(skew < 0.0, -1.0, 1.0).double()
    live_halves = [h for h in halves if int(h["rank"]) > 0]
    if len(halves) >= 2 and len(live_halves) < 2:
        stab = torch.full((r,), float("nan"), dtype=torch.float64)
        order = torch.arange(d)
    elif live_halves:
        stab = torch.stack([best_cos(A[:, :r], h["patterns"][:, : int(h["rank"])]) for h in live_halves]).mean(dim=0)
        order = torch.cat((stab.argsort(descending=True), torch.arange(r, d)))
    else:
        stab = torch.full((r,), float("nan"), dtype=torch.float64)
        order = torch.arange(d)
    W[:r] *= sign[:, None]
    A[:, :r] *= sign[None, :]
    nan = torch.full((d - r,), float("nan"), dtype=torch.float64)
    return {
        "filters": W[order],
        "patterns": A[:, order],
        "mean": whole["mean"],
        "live": (order < r),
        "stability": torch.cat((stab, nan))[order],
        "kurtosis": torch.cat((kurt, nan))[order],
        "skew": torch.cat((skew * sign, nan))[order],
        "rank": r,
        "iters": whole["iters"],
    }


@torch.no_grad()
def fit_heads(
    X: torch.Tensor,
    parity: torch.Tensor,
    *,
    rank_tol: float = 1e-4,
    max_iter: int = 400,
    tol: float = 1e-4,
    check_every: int = _CHECK_EVERY,
    device: torch.device | str = "cpu",
    dev: torch.device | str | None = None,
    split_mask: torch.Tensor | None = None,
    split_name: str = "rotary",
) -> list[dict[str, Any]]:
    """Fit oriented, stability-ordered ICA bases for all heads of ``X`` ``[N, H, hd]``.

    Runs whole + even/odd halves (selected by ``parity == 0`` / ``parity == 1``) with batched
    FastICA across heads sharing ``(N, rank)``. With a boolean ``split_mask`` ``[hd]`` having both
    True and False coordinates (e.g., partial RoPE / NoPE or shifted half-keys), fits the two
    subspaces separately and assembles block-diagonal ``filters`` / ``patterns`` so the subspaces
    never mix, attaching the ``split_name`` boolean flag per component.
    """
    eff_device = device if dev is None else dev
    if split_mask is not None:
        hd = int(X.shape[2])
        if split_mask.ndim != 1 or int(split_mask.numel()) != hd:
            raise ValueError(
                f"split_mask must be a 1D tensor of length {hd}, got shape {tuple(split_mask.shape)}"
            )
        mask = split_mask.detach().bool().cpu()
        n_a = int(mask.sum().item())
        if 0 < n_a < hd:
            idx_a = mask.nonzero(as_tuple=False).squeeze(1)
            idx_b = (~mask).nonzero(as_tuple=False).squeeze(1)
            lo = fit_heads(
                X[:, :, idx_a.to(X.device)],
                parity,
                rank_tol=rank_tol,
                max_iter=max_iter,
                tol=tol,
                check_every=check_every,
                device=eff_device,
            )
            hi = fit_heads(
                X[:, :, idx_b.to(X.device)],
                parity,
                rank_tol=rank_tol,
                max_iter=max_iter,
                tol=tol,
                check_every=check_every,
                device=eff_device,
            )
            flag = torch.cat((torch.ones(n_a, dtype=torch.bool), torch.zeros(hd - n_a, dtype=torch.bool)))
            out: list[dict[str, Any]] = []
            for a, b in zip(lo, hi, strict=True):
                W = torch.zeros(hd, hd, dtype=a["filters"].dtype)
                A = torch.zeros(hd, hd, dtype=a["patterns"].dtype)
                W[:n_a, idx_a] = a["filters"]
                W[n_a:, idx_b] = b["filters"]
                A[idx_a, :n_a] = a["patterns"]
                A[idx_b, n_a:] = b["patterns"]
                mu = torch.empty(hd, dtype=a["mean"].dtype)
                mu[idx_a] = a["mean"]
                mu[idx_b] = b["mean"]
                out.append(
                    {
                        "filters": W,
                        "patterns": A,
                        "mean": mu,
                        "live": torch.cat((a["live"], b["live"])),
                        "stability": torch.cat((a["stability"], b["stability"])),
                        "kurtosis": torch.cat((a["kurtosis"], b["kurtosis"])),
                        "skew": torch.cat((a["skew"], b["skew"])),
                        split_name: flag.clone(),
                        "rank": int(a["rank"]) + int(b["rank"]),
                        "iters": [max(x, y) for x, y in zip(a["iters"], b["iters"], strict=True)],
                    }
                )
            return out
        out_full = fit_heads(
            X,
            parity,
            rank_tol=rank_tol,
            max_iter=max_iter,
            tol=tol,
            check_every=check_every,
            device=eff_device,
        )
        flag = torch.full((hd,), n_a == hd, dtype=torch.bool)
        for h_dict in out_full:
            h_dict[split_name] = flag.clone()
        return out_full

    work_dev = torch.device(eff_device)
    H = int(X.shape[1])
    par = parity.detach().to(X.device)
    splits: list[list[dict[str, Any]]] = []
    whole_moments: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * H
    for split_idx, (mask_s, seed) in enumerate(((None, 0), (par == 0, 1), (par == 1, 2))):
        Xs = X if mask_s is None else X[mask_s]
        whitened = _whiten_heads(Xs, rank_tol=rank_tol, dev=work_dev)
        ics = fastica_batched(
            [w.Z for w in whitened],
            [seed] * H,
            max_iter=max_iter,
            tol=tol,
            check_every=check_every,
        )
        res: list[dict[str, Any]] = []
        if split_idx == 0:
            # Batch whole-split moments on work_dev in FP32 (under no_tf32) grouped by rank.
            rank_groups: dict[int, list[int]] = {}
            for g, pca in enumerate(whitened):
                if pca.rank > 0:
                    rank_groups.setdefault(pca.rank, []).append(g)
            with no_tf32():
                for r_val, g_idxs in rank_groups.items():
                    n_rows = int(whitened[g_idxs[0]].Z.shape[0])
                    step_g = max(1, (512 << 20) // max(1, n_rows * r_val * 8))
                    for c0 in range(0, len(g_idxs), step_g):
                        sub_g = g_idxs[c0 : c0 + step_g]
                        Zb = _stack_or_view_f32([whitened[gi].Z for gi in sub_g])
                        Rb = torch.stack([ics[gi][0].float() for gi in sub_g], dim=0).to(work_dev)
                        yb = torch.bmm(Zb, Rb.mT)
                        yc = yb - yb.mean(dim=1, keepdim=True)
                        yc2 = yc * yc
                        v = yc2.mean(dim=1).clamp_min(1e-30)
                        kurt_b = ((yc2 * yc2).mean(dim=1) / v.square() - 3.0).cpu().double()
                        skew_b = ((yc2 * yc).mean(dim=1) / (v * v.sqrt())).cpu().double()
                        for bi, gi in enumerate(sub_g):
                            whole_moments[gi] = (kurt_b[bi], skew_b[bi])
                        del Zb, Rb, yb, yc, yc2, v
        for g, (pca, (R, iters)) in enumerate(zip(whitened, ics, strict=True)):
            if pca.rank == 0:
                eye = torch.eye(int(pca.eigvecs.shape[0]), dtype=torch.float64)
                W, A = eye, eye.clone()
            else:
                U_live = pca.eigvecs[:, : pca.rank]
                U_dead = pca.eigvecs[:, pca.rank :]
                W = torch.cat(((R / pca.scale[None, :]) @ U_live.T, U_dead.T), dim=0)
                A = torch.cat(((U_live * pca.scale[None, :]) @ R.T, U_dead), dim=1)
            res.append({"filters": W, "patterns": A, "mean": pca.mean, "rank": pca.rank, "iters": iters})
        del whitened, ics
        splits.append(res)

    whole, h0, h1 = splits
    return [
        finish_basis(X[:, g], whole[g], [h0[g], h1[g]], device=work_dev, _moments=whole_moments[g])
        | {"iters": [whole[g]["iters"], h0[g]["iters"], h1[g]["iters"]]}
        for g in range(H)
    ]


__all__ = [
    "_CHECK_EVERY",
    "PCAWhitening",
    "best_cos",
    "fastica",
    "fastica_batched",
    "finish_basis",
    "fit_heads",
    "fit_ica_basis",
    "moments",
    "whiten_pca",
]
