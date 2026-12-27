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
    yd = y.detach().to(work).double()
    yc = yd - yd.mean(dim=0, keepdim=True)
    v = yc.pow(2).mean(dim=0).clamp_min(1e-30)
    kurt = yc.pow(4).mean(dim=0) / v.pow(2) - 3.0
    skew = yc.pow(3).mean(dim=0) / v.pow(1.5)
    return kurt.cpu(), skew.cpu()


def _decorrelate(W: torch.Tensor) -> torch.Tensor:
    """Orthogonal polar factor ``U @ Vh`` in FP64 (supports ``[r, r]`` and ``[B, r, r]``)."""
    U, _, Vh = torch.linalg.svd(W)
    return U @ Vh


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
    step_poll = max(1, int(check_every))
    Zf = Z.detach().float()
    zdev = Zf.device
    f64_dev = f64_device(zdev)
    R = _random_rotation(r, seed).to(f64_dev)
    done_t = torch.tensor(False, device=f64_dev, dtype=torch.bool)
    it_t = torch.tensor(max_iter, device=f64_dev, dtype=torch.int32)
    it_cur = torch.zeros((), device=f64_dev, dtype=torch.int32)

    with no_tf32():
        for it in range(1, max_iter + 1):
            it_cur.add_(1)
            Rf = R.float() if f64_dev == zdev else R.float().to(zdev)
            g = torch.tanh(Zf @ Rf.T)
            gp = (1.0 - g.square().mean(dim=0)).to(f64_dev).double()
            gtz = (g.T @ Zf).to(f64_dev).double() / float(n)
            R_new = _decorrelate(gtz - gp[:, None] * R)
            delta = (1.0 - (R_new * R).sum(dim=1).abs()).max()
            now_done = (~done_t) & (delta < tol)
            it_t = torch.where(now_done, it_cur, it_t)
            # Freeze R once previously converged; accept R_new on the iteration convergence occurs.
            R = torch.where(done_t, R, R_new)
            done_t = done_t | now_done
            if it % step_poll == 0 or it == max_iter:
                if bool(done_t.item()):
                    return R.cpu(), int(it_t.item())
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
                Za = torch.stack([Zs[i].detach().float() for i in sub], dim=0)  # [Bh, n, r]
                Ra = torch.stack([_random_rotation(r, int(seeds[i])) for i in sub], dim=0).to(f64_dev)
                R_final: list[torch.Tensor | None] = [None] * Bh
                it_final: list[int] = [max_iter] * Bh
                live = list(range(Bh))
                done_mask = torch.zeros(Bh, device=f64_dev, dtype=torch.bool)
                first_it = torch.full((Bh,), max_iter, device=f64_dev, dtype=torch.int32)
                it_cur = torch.zeros((), device=f64_dev, dtype=torch.int32)

                for it in range(1, max_iter + 1):
                    it_cur.add_(1)
                    Rf = Ra.float() if f64_dev == zdev else Ra.float().to(zdev)
                    g = torch.tanh(torch.bmm(Za, Rf.mT))
                    gp = (1.0 - g.square().mean(dim=1)).to(f64_dev).double()
                    gtz = torch.bmm(g.mT, Za).to(f64_dev).double() / float(n)
                    R_new = _decorrelate(gtz - gp.unsqueeze(-1) * Ra)
                    delta = (1.0 - (R_new * Ra).sum(dim=-1).abs()).amax(dim=-1)
                    now_done = (~done_mask) & (delta < tol)
                    first_it = torch.where(now_done, it_cur, first_it)
                    Ra = torch.where(done_mask[:, None, None], Ra, R_new)
                    done_mask = done_mask | now_done

                    if it % step_poll == 0 or it == max_iter:
                        if bool(done_mask.any().item()):
                            done_list = done_mask.cpu().tolist()
                            it_list = first_it.cpu().tolist()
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
    chunk_h = max(1, (2 * (1 << 30)) // max(1, N * d * 8))
    out: list[PCAWhitening] = []
    for h0 in range(0, H, chunk_h):
        h1 = min(h0 + chunk_h, H)
        Xd = X[:, h0:h1].detach().transpose(0, 1).to(f64_dev).to(dtype=torch.float64, copy=True)
        mu = Xd.mean(dim=1)
        Xd.sub_(mu[:, None])
        cov = torch.bmm(Xd.mT, Xd) / float(max(N - 1, 1))
        cov = 0.5 * (cov + cov.mT)
        e, U = torch.linalg.eigh(cov)
        e, U = e.flip(-1), U.flip(-1)
        e_c, mu_c, U_c = e.cpu(), mu.cpu(), U.cpu()
        use_dev_proj = f64_dev != dev
        for g in range(h1 - h0):
            e0 = float(e_c[g, 0].item())
            if e0 <= 1e-24:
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
            rank = max(1, int((e_c[g] > rank_tol * e0).sum().item()))
            s_c = e_c[g, :rank].clamp_min(1e-30).sqrt()
            u_g = U_c[g]
            if use_dev_proj:
                proj_w = (u_g[:, :rank] / s_c[None]).float().to(dev)
                Z = Xd[g].float().to(dev) @ proj_w
            else:
                s = e[g, :rank].clamp_min(1e-30).sqrt()
                Z = (Xd[g] @ (U[g, :, :rank] / s[None])).float().to(dev)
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
        del Xd, cov, e, U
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
    f64_dev = f64_device(device)
    proj = (X.detach().to(f64_dev).double() - whole["mean"].to(f64_dev)) @ W[:r].to(f64_dev).T
    kurt, skew = moments(proj)
    sign = torch.where(skew < 0.0, -1.0, 1.0).double()
    live_halves = [h for h in halves if int(h["rank"]) > 0]
    stab = (
        torch.stack([best_cos(A[:, :r], h["patterns"][:, : int(h["rank"])]) for h in live_halves]).mean(dim=0)
        if live_halves
        else torch.zeros(r, dtype=torch.float64)
    )
    order = torch.cat((stab.argsort(descending=True), torch.arange(r, d)))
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
        mask = split_mask.detach().bool().cpu()
        hd = int(X.shape[2])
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
        if split_name == "rotary":
            flag = torch.full((hd,), n_a == hd, dtype=torch.bool)
            for h_dict in out_full:
                h_dict[split_name] = flag.clone()
        return out_full

    work_dev = torch.device(eff_device)
    H = int(X.shape[1])
    par = parity.detach().to(X.device)
    splits: list[list[dict[str, Any]]] = []
    for mask_s, seed in ((None, 0), (par == 0, 1), (par == 1, 2)):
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
        for pca, (R, iters) in zip(whitened, ics, strict=True):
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
        finish_basis(X[:, g], whole[g], [h0[g], h1[g]], device=work_dev)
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
