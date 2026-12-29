"""Pure-weight unit direction extractors (on ``relp.BlockSpec``) and static readout kernels.

Zero HF/catalog dependency: every weight extractor operates directly on pure-tensor
:class:`relp.BlockSpec` specifications (dense/MoE MLP, softmax/GQA/gated/bTGA attention,
and Gated DeltaNet / bGDN), and every static readout kernel operates on plain PyTorch tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from relp._device import f64_device, no_tf32
from relp.spec import AttentionSpec, BlockSpec, DenseMLPSpec, NormSpec

from rslens.hessian import _safe_to
from rslens.metric import cov_norm

_MIN_VARIANCE: float = 1e-30
_VOCAB_CHUNK: int = 8192
_READ_CHUNK_BYTES: int = 256 * (1 << 20)
_SOFTCAP_LOGITS_CAP: int = 64_000_000


def _default_read_chunk(vocab: int, chunk: int | None, *, factor_bytes: int = 8, cap: int = 2048) -> int:
    """Scale readout chunk size inversely with ``vocab`` to bound peak logit temp at ~256 MiB."""
    if chunk is not None:
        return max(1, int(chunk))
    if vocab <= 0:
        return cap
    return max(1, min(cap, _READ_CHUNK_BYTES // max(1, vocab * factor_bytes)))


@dataclass(frozen=True, eq=False)
class MLPReadDirections:
    """Read directions of a layer's MLP neurons (with ``n2`` gain and centring applied).

    - ``gate``: ``[d_ff, d]`` raw gate (or input) read rows.
    - ``up``: ``[d_ff, d]`` raw up read rows for gated MLPs, or ``None`` for ungated MLPs.
    - ``pos``: ``[d_ff, d]`` normalized ``+`` pole read directions (``a_hat + b_hat`` or ``a_hat``).
    - ``neg``: ``[d_ff, d]`` normalized ``-`` pole read directions (``a_hat - b_hat``) for gated MLPs, else ``None``.
    - ``poles``: ``[2 * d_ff, d]`` (``+`` poles then ``-`` poles, respecting negative ``lobe`` when provided)
      for gated MLPs, or ``[d_ff, d]`` (``pos``) for ungated MLPs.
    """

    gate: torch.Tensor
    up: torch.Tensor | None
    pos: torch.Tensor
    neg: torch.Tensor | None
    poles: torch.Tensor


@dataclass(frozen=True, eq=False)
class EmbeddingStats:
    """Centered token embedding mean and covariance ``Sigma_E`` over a token mask for ``footprint_z``."""

    weight: torch.Tensor
    scale: float
    keep: torch.Tensor
    mean: torch.Tensor
    cov: torch.Tensor
    n_kept: int

    @classmethod
    def build(
        cls,
        embeddings: torch.Tensor,
        *,
        keep: torch.Tensor | None = None,
        scale: float = 1.0,
        chunk: int = _VOCAB_CHUNK,
    ) -> EmbeddingStats:
        """Compute exact mean and covariance of ``scale * embeddings[keep]`` in a single chunked pass."""
        dev = embeddings.device
        V, d = int(embeddings.shape[0]), int(embeddings.shape[1])
        if keep is None:
            mask = torch.ones(V, device=dev, dtype=torch.bool)
            kept_idx: torch.Tensor | None = None
            n_kept = V
        else:
            mask = keep.detach().to(device=dev, dtype=torch.bool).reshape(-1)
            if int(mask.numel()) != V:
                raise ValueError(f"keep mask length {int(mask.numel())} != vocab size {V}")
            kept_idx = mask.nonzero(as_tuple=False).squeeze(1)
            n_kept = int(kept_idx.numel())
        if n_kept < 2:
            raise ValueError(f"token mask must keep at least 2 tokens, got {n_kept}")

        calc_dt = torch.float64 if (embeddings.dtype == torch.float64 and dev.type != "mps") else torch.float32
        acc_dev = f64_device(dev)
        sc = float(scale)
        step = max(1, int(chunk))
        # Chan's parallel chunk-mean merge: single-pass and immune to adversarial sorted/offset chunks.
        mean_acc = torch.zeros(d, dtype=torch.float64, device=acc_dev)
        m2_acc = torch.zeros(d, d, dtype=torch.float64, device=acc_dev)
        n_acc = 0
        with no_tf32():
            for s in range(0, n_kept, step):
                e = min(n_kept, s + step)
                n_c = e - s
                rows = (
                    embeddings[s:e].detach().to(calc_dt)
                    if kept_idx is None
                    else embeddings.index_select(0, kept_idx[s:e]).detach().to(calc_dt)
                )
                mu_c = rows.mean(dim=0)
                if rows.untyped_storage().data_ptr() != embeddings.untyped_storage().data_ptr():
                    rows.sub_(mu_c)
                    rc = rows
                else:
                    rc = rows - mu_c
                m2_c = rc.T @ rc
                mu_c64 = _safe_to(mu_c, acc_dev, torch.float64)
                m2_c64 = _safe_to(m2_c, acc_dev, torch.float64)
                if n_acc == 0:
                    mean_acc.copy_(mu_c64)
                    m2_acc.copy_(m2_c64)
                    n_acc = n_c
                else:
                    n_new = n_acc + n_c
                    delta = mu_c64 - mean_acc
                    m2_acc.add_(m2_c64)
                    m2_acc.add_(torch.outer(delta, delta), alpha=float(n_acc * n_c) / float(n_new))
                    mean_acc.add_(delta, alpha=float(n_c) / float(n_new))
                    n_acc = n_new
        mean = _safe_to(mean_acc * sc, dev, calc_dt)
        cov64 = (m2_acc / float(n_kept)) * (sc * sc)
        cov = _safe_to(0.5 * (cov64 + cov64.T), dev, calc_dt)
        return cls(weight=embeddings, scale=sc, keep=mask, mean=mean, cov=cov, n_kept=n_kept)


def _norm_centred(norm: NormSpec | None) -> bool:
    return bool(norm is not None and norm.centred)


def _norm_weight(norm: NormSpec | None, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    """Extract effective norm weight ``weight + offset`` in ``(device, dtype)``."""
    if norm is None or norm.weight is None:
        return None
    w = _safe_to(norm.weight.detach(), device, dtype)
    off = float(getattr(norm, "offset", 0.0))
    return w + off if off != 0.0 else w


def _apply_write_modifiers(
    W: torch.Tensor,
    post: NormSpec | None,
    *,
    gain: float | torch.Tensor = 1.0,
    scalar: torch.Tensor | float | None = None,
    centred: bool = False,
) -> torch.Tensor:
    """Apply centring, post-norm weight, branch gain, and layer scalar to write columns ``[d, n]``."""
    out = W
    if centred:
        out = out - out.mean(dim=0, keepdim=True)
    pw = _norm_weight(post, device=out.device, dtype=out.dtype)
    if pw is not None:
        out = pw[:, None] * out
    if isinstance(gain, torch.Tensor):
        out = out * _safe_to(gain.detach(), out.device, out.dtype).reshape(())
    elif gain != 1.0:
        out = out * float(gain)
    if scalar is not None:
        sc = (
            _safe_to(scalar.detach(), out.device, out.dtype).reshape(())
            if isinstance(scalar, torch.Tensor)
            else float(scalar)
        )
        out = out * sc
    return out


def _apply_read_modifiers(W: torch.Tensor, pre: NormSpec | None) -> torch.Tensor:
    """Apply input norm gain and LayerNorm centring to read rows ``[n, d]``."""
    out = W
    pw = _norm_weight(pre, device=out.device, dtype=out.dtype)
    if pw is not None:
        out = out * pw[None, :]
    if _norm_centred(pre):
        out = out - out.mean(dim=-1, keepdim=True)
    return out


def _attn_q(attn: AttentionSpec, dtype: torch.dtype) -> torch.Tensor:
    """Extract only the query projection rows ``[Hq * hd, d]`` in ``dtype`` without casting K/V/gate."""
    Hq, Hk, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
    if attn.wqkv is not None:
        wqkv = attn.wqkv.detach()
        if attn.wqkv_layout == "chunked":
            return wqkv.split([Hq * hd, Hk * hd, Hk * hd], dim=0)[0].to(dtype)
        d = int(wqkv.shape[1])
        return wqkv.view(Hk, 3, hd, d)[:, 0].reshape(Hk * hd, d).to(dtype)
    if attn.wq is None:
        raise ValueError("AttentionSpec must provide either wqkv or wq")
    wq_raw = attn.wq.detach()
    if attn.gate_in_q:
        d = int(wq_raw.shape[1])
        return wq_raw.view(Hq, 2 * hd, d)[:, :hd].reshape(Hq * hd, d).to(dtype)
    return wq_raw.to(dtype)


def _attn_k(attn: AttentionSpec, dtype: torch.dtype) -> torch.Tensor:
    """Extract only the key projection rows ``[Hk * hd, d]`` in ``dtype`` without casting Q/V/gate."""
    Hq, Hk, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
    if attn.wqkv is not None:
        wqkv = attn.wqkv.detach()
        if attn.wqkv_layout == "chunked":
            return wqkv.split([Hq * hd, Hk * hd, Hk * hd], dim=0)[1].to(dtype)
        d = int(wqkv.shape[1])
        return wqkv.view(Hk, 3, hd, d)[:, 1].reshape(Hk * hd, d).to(dtype)
    if attn.wk is None:
        raise ValueError("AttentionSpec must provide either wqkv or wk")
    return attn.wk.detach().to(dtype)


def _attn_v(attn: AttentionSpec, dtype: torch.dtype) -> torch.Tensor:
    """Extract only the value projection rows ``[Hk * hd, d]`` in ``dtype`` without casting Q/K/gate."""
    Hq, Hk, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
    if attn.wqkv is not None:
        wqkv = attn.wqkv.detach()
        if attn.wqkv_layout == "chunked":
            return wqkv.split([Hq * hd, Hk * hd, Hk * hd], dim=0)[2].to(dtype)
        d = int(wqkv.shape[1])
        return wqkv.view(Hk, 3, hd, d)[:, 2].reshape(Hk * hd, d).to(dtype)
    if attn.wv is not None:
        return attn.wv.detach().to(dtype)
    if attn.wk is None:
        raise ValueError("AttentionSpec must provide either wqkv or wk/wv")
    return attn.wk.detach().to(dtype)


def _attn_gate(attn: AttentionSpec, dtype: torch.dtype) -> torch.Tensor | None:
    """Extract only the output-gate projection rows ``[Hq * hd, d]`` in ``dtype`` without casting Q/K/V."""
    if attn.wqkv is None and attn.gate_in_q:
        if attn.wq is None:
            raise ValueError("AttentionSpec with gate_in_q=True requires wq")
        Hq, hd = attn.n_heads, attn.head_dim
        wq_raw = attn.wq.detach()
        d = int(wq_raw.shape[1])
        return wq_raw.view(Hq, 2 * hd, d)[:, hd:].reshape(Hq * hd, d).to(dtype)
    return None if attn.w_gate is None else attn.w_gate.detach().to(dtype)


# ---------------------------------------------------------------------------
# Pure-weight BlockSpec unit extractors
# ---------------------------------------------------------------------------

@torch.no_grad()
def mlp_write_directions(block: BlockSpec, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``[d, d_ff]`` MLP neuron write directions as seen by the residual stream.

    For sparse :class:`MoESpec`, experts are laid out side by side (``e * I + i``), followed by
    the optional shared expert.
    """
    mlp = block.mlp
    if mlp is None:
        raise ValueError(f"Block {block.layer_idx} has no MLP")
    if isinstance(mlp, DenseMLPSpec):
        write = mlp.wd.detach().to(dtype)
    else:
        # MoESpec down_proj: [E, d, I] -> [d, E * I]
        dn = mlp.down_proj.detach().to(dtype)
        write = dn.transpose(0, 1).reshape(int(dn.shape[1]), -1)
        if mlp.shared_expert is not None:
            write = torch.cat((write, mlp.shared_expert.wd.detach().to(dtype)), dim=1)
    centred = _norm_centred(block.n2) or _norm_centred(block.post2)
    return _apply_write_modifiers(write, block.post2, gain=block.mlp_gain, scalar=block.scalar, centred=centred)


@torch.no_grad()
def mlp_read_directions(
    block: BlockSpec,
    *,
    metric: torch.Tensor | None = None,
    lobe: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> MLPReadDirections:
    """MLP neuron read directions (``+``/``-`` poles for gated MLPs, single pole for ungated).

    When ``metric`` ``[d, d]`` is provided, gate and up rows are normalized in the SPD metric
    ``sqrt(c S c^T)``; otherwise Euclidean unit length is used. When ``lobe`` ``[2 * d_ff]``
    is provided for a gated MLP, negative-lobe poles follow ``[-b_hat, +b_hat]``.
    """
    mlp = block.mlp
    if mlp is None:
        raise ValueError(f"Block {block.layer_idx} has no MLP")
    if isinstance(mlp, DenseMLPSpec):
        gate = mlp.wg.detach().to(dtype)
        up = None if mlp.wu is None else mlp.wu.detach().to(dtype)
    else:
        gu = mlp.gate_up_proj.detach().to(dtype)
        E, two_i, d = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])
        I = two_i // 2
        gate = gu[:, :I, :].reshape(E * I, d)
        up = gu[:, I:, :].reshape(E * I, d)
        if mlp.shared_expert is not None:
            gate = torch.cat((gate, mlp.shared_expert.wg.detach().to(dtype)), dim=0)
            if mlp.shared_expert.wu is not None:
                up = torch.cat((up, mlp.shared_expert.wu.detach().to(dtype)), dim=0)
            else:
                up = torch.cat((up, torch.zeros_like(mlp.shared_expert.wg, dtype=dtype)), dim=0)

    gate = _apply_read_modifiers(gate, block.n2)
    if up is not None:
        up = _apply_read_modifiers(up, block.n2)

    def _norm_rows(rows: torch.Tensor) -> torch.Tensor:
        if metric is not None:
            denom = cov_norm(rows, metric).clamp_min(1e-30)
        else:
            denom = rows.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        return rows / denom

    a = _norm_rows(gate)
    if up is None:
        return MLPReadDirections(gate=gate, up=None, pos=a, neg=None, poles=a)
    b = _norm_rows(up)
    pos = a + b
    neg = a - b
    poles = torch.cat((pos, neg), dim=0)
    if lobe is not None:
        neg_lobe = (lobe.detach() < 0).to(device=a.device)
        poles = torch.where(neg_lobe[:, None], torch.cat((-b, b), dim=0), poles)
    return MLPReadDirections(gate=gate, up=up, pos=pos, neg=neg, poles=poles)


@torch.no_grad()
def ov_write_directions(block: BlockSpec, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``[d, n_ov]`` OV channel write directions at ``mid`` (softmax attention or Gated DeltaNet)."""
    mixer = block.mixer
    if mixer is None:
        raise ValueError(f"Block {block.layer_idx} has no mixer")
    if isinstance(mixer, AttentionSpec):
        wo = mixer.wo.detach().to(dtype)
    else:
        wo = mixer.w_out.detach().to(dtype)
    centred = _norm_centred(block.n1) or _norm_centred(block.post1)
    return _apply_write_modifiers(
        wo,
        block.post1,
        gain=block.attn_gain,
        scalar=block.scalar if block.parallel else None,
        centred=centred,
    )


@torch.no_grad()
def ov_value_read_directions(block: BlockSpec, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``[n_ov, d]`` OV value read rows at ``in`` (GQA-expanded; DeltaNet scaled by summed conv taps)."""
    mixer = block.mixer
    if mixer is None:
        raise ValueError(f"Block {block.layer_idx} has no mixer")
    if isinstance(mixer, AttentionSpec):
        wv = _apply_read_modifiers(_attn_v(mixer, dtype), block.n1)
        d = int(wv.shape[1])
        wv_h = wv.view(mixer.n_kv_heads, mixer.head_dim, d)
        if mixer.group_size > 1:
            wv_h = wv_h.repeat_interleave(mixer.group_size, dim=0)
        return wv_h.reshape(mixer.n_heads * mixer.head_dim, d)
    kd_tot = mixer.key_dim
    vd_tot = mixer.value_dim
    v_raw = mixer.w_qkv.detach()[2 * kd_tot : 2 * kd_tot + vd_tot].to(dtype)
    taps = mixer.conv_w.detach()[2 * kd_tot : 2 * kd_tot + vd_tot].to(dtype).sum(dim=-1)
    val = v_raw * taps[:, None]
    return _apply_read_modifiers(val, block.n1)


@torch.no_grad()
def ov_gate_read_directions(block: BlockSpec, *, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
    """``[n_ov, d]`` OV output-gate read rows at ``in``, or ``None`` for ungated attention."""
    mixer = block.mixer
    if mixer is None:
        raise ValueError(f"Block {block.layer_idx} has no mixer")
    if isinstance(mixer, AttentionSpec):
        w_gate = _attn_gate(mixer, dtype)
        if w_gate is None:
            return None
        return _apply_read_modifiers(w_gate, block.n1)
    return _apply_read_modifiers(mixer.w_z.detach().to(dtype), block.n1)


@torch.no_grad()
def qk_key_read_directions(block: BlockSpec, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``[n_kv_heads * kd, d]`` key read rows at ``in`` (DeltaNet scaled by summed conv taps)."""
    mixer = block.mixer
    if mixer is None:
        raise ValueError(f"Block {block.layer_idx} has no mixer")
    if isinstance(mixer, AttentionSpec):
        wk = _attn_k(mixer, dtype)
        return _apply_read_modifiers(wk, block.n1)
    kd_tot = mixer.key_dim
    k_raw = mixer.w_qkv.detach()[kd_tot : 2 * kd_tot].to(dtype)
    taps = mixer.conv_w.detach()[kd_tot : 2 * kd_tot].to(dtype).sum(dim=-1)
    return _apply_read_modifiers(k_raw * taps[:, None], block.n1)


@torch.no_grad()
def qk_query_read_directions(
    block: BlockSpec,
    *,
    apply_bilinear: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``[n_q_heads * kd, d]`` query read rows at ``in`` (DeltaNet scaled by summed conv taps).

    When ``apply_bilinear=True`` and ``mixer.B`` is present, right-multiplies per-head queries
    by ``B_h`` (equivalently ``W_q_routed[h] = B_h^T @ W_q[h]``).
    """
    mixer = block.mixer
    if mixer is None:
        raise ValueError(f"Block {block.layer_idx} has no mixer")
    if isinstance(mixer, AttentionSpec):
        wq = _attn_q(mixer, dtype)
        if apply_bilinear and mixer.B is not None:
            d = int(wq.shape[1])
            wq_h = wq.view(mixer.n_heads, mixer.head_dim, d)
            B_h = mixer.B.detach().to(device=wq.device, dtype=dtype)
            wq = torch.einsum("hke,hkd->hed", B_h, wq_h).reshape(mixer.n_heads * mixer.head_dim, d)
        return _apply_read_modifiers(wq, block.n1)
    kd_tot = mixer.key_dim
    q_raw = mixer.w_qkv.detach()[:kd_tot].to(dtype)
    taps = mixer.conv_w.detach()[:kd_tot].to(dtype).sum(dim=-1)
    wq = q_raw * taps[:, None]
    if apply_bilinear and mixer.B is not None:
        d = int(wq.shape[1])
        wq_h = wq.view(mixer.num_k_heads, mixer.head_k_dim, d)
        B_h = mixer.B.detach().to(device=wq.device, dtype=dtype)
        wq = torch.einsum("hke,hkd->hed", B_h, wq_h).reshape(kd_tot, d)
    return _apply_read_modifiers(wq, block.n1)


@torch.no_grad()
def head_write_subspaces(block: BlockSpec, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``[H, d, hd]`` write subspace matrix ``W_O^h`` for each head of ``block``."""
    mixer = block.mixer
    if mixer is None:
        raise ValueError(f"Block {block.layer_idx} has no mixer")
    wo = ov_write_directions(block, dtype=dtype)
    if isinstance(mixer, AttentionSpec):
        H, hd = mixer.n_heads, mixer.head_dim
    else:
        H, hd = mixer.num_v_heads, mixer.head_v_dim
    d = int(wo.shape[0])
    return wo.view(d, H, hd).permute(1, 0, 2).contiguous()


@torch.no_grad()
def head_ov_matrices(block: BlockSpec, *, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(W_V, W_O)`` per head with shapes ``([H, hd, d], [H, d, hd])``."""
    mixer = block.mixer
    if mixer is None:
        raise ValueError(f"Block {block.layer_idx} has no mixer")
    wv = ov_value_read_directions(block, dtype=dtype)
    W_O = head_write_subspaces(block, dtype=dtype)
    H, d, hd = int(W_O.shape[0]), int(W_O.shape[1]), int(W_O.shape[2])
    W_V = wv.view(H, hd, d).contiguous()
    return W_V, W_O


# ---------------------------------------------------------------------------
# Pure-tensor static readout kernels
# ---------------------------------------------------------------------------

def rms_norm_columns(
    t: torch.Tensor,
    gamma: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    centre: bool = False,
) -> torch.Tensor:
    """Apply final RMSNorm (or LayerNorm when ``centre=True``) to each column of ``t`` ``[d, n]``."""
    x = t - t.mean(dim=0, keepdim=True) if centre else t
    out = x * torch.rsqrt(x.pow(2).mean(dim=0, keepdim=True) + eps)
    if gamma is not None:
        out = out * _safe_to(gamma, out.device, out.dtype)[:, None]
    return out


def _transport_cols(vectors: torch.Tensor, jacobian: torch.Tensor | None) -> torch.Tensor:
    calc_dt = torch.float64 if (vectors.dtype == torch.float64 and vectors.device.type != "mps") else torch.float32
    v = vectors.to(calc_dt)
    if jacobian is None:
        return v
    return _safe_to(jacobian, v.device, calc_dt) @ v


@torch.no_grad()
def _fast_topk(
    x: torch.Tensor,
    k: int,
    *,
    largest: bool = True,
    tile: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2-stage tiled ``topk`` over the last dimension of 2D ``[B, V]`` (bit-exact vs ``x.topk``).

    Avoids MPSGraph / CPU full-vocab sorts when ``V`` is large (20-29x faster on MPS, 4x on CPU).
    """
    B, V = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or B == 0 or V <= tile * max(k, 2):
        r = x.topk(k, dim=1, largest=largest)
        return r.values, r.indices
    n_full = V // tile
    v_main = n_full * tile
    tiles = x[:, :v_main].view(B, n_full, tile)
    if largest:
        t_ext = tiles.amax(dim=-1)
    else:
        t_ext = torch.where(torch.isnan(tiles), float("inf"), tiles).amin(dim=-1)
    k_tiles = min(n_full, k)
    top_t = t_ext.topk(k_tiles, dim=1, largest=largest).indices  # [B, k_tiles]
    tile_base = top_t * tile  # [B, k_tiles]
    offsets = torch.arange(tile, device=x.device, dtype=torch.long)
    cand_idx = (tile_base.unsqueeze(-1) + offsets).reshape(B, k_tiles * tile)
    cand_vals = x.gather(1, cand_idx)
    if v_main < V:
        tail_idx = torch.arange(v_main, V, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        cand_idx = torch.cat((cand_idx, tail_idx), dim=1)
        cand_vals = torch.cat((cand_vals, x[:, v_main:]), dim=1)
    sub = cand_vals.topk(k, dim=1, largest=largest)
    return sub.values, cand_idx.gather(1, sub.indices)


@torch.no_grad()
def _matmul_vocab_f32(lhs: torch.Tensor, W: torch.Tensor, *, vchunk: int = 16384) -> torch.Tensor:
    """Compute ``lhs [m, d] @ W.T [d, V]`` as FP32 on ``W.device`` avoiding slow CPU BF16/FP16 GEMM."""
    if W.device.type == "cpu" and W.dtype in (torch.bfloat16, torch.float16):
        lf = _safe_to(lhs, W.device, torch.float32).contiguous()
        V = int(W.shape[0])
        out = torch.empty((int(lf.shape[0]), V), device=W.device, dtype=torch.float32)
        step = max(1, int(vchunk))
        for s in range(0, V, step):
            e = min(V, s + step)
            out[:, s:e] = lf @ W[s:e].detach().float().T
        return out
    return (_safe_to(lhs, W.device, W.dtype).contiguous() @ W.T).float()


@torch.no_grad()
def _linear_stats_from_logits(
    logits: torch.Tensor,
    live: torch.Tensor,
    *,
    floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token mean and std directly from an already-computed ``[n, V]`` FP32 logit matrix."""
    n = int(logits.shape[0])
    V = int(logits.shape[1])
    dev = logits.device
    n_live = int(live.sum().item())
    if n_live == 0:
        return torch.zeros(V, device=dev, dtype=torch.float32), torch.ones(V, device=dev, dtype=torch.float32)
    lg_live = logits if n_live == n else logits[live]
    mean = lg_live.mean(dim=0)
    var = (lg_live - mean).square_().mean(dim=0)
    return mean, var.clamp_min(floor).sqrt()


@torch.no_grad()
def _linear_stats(
    t: torch.Tensor,
    mat: torch.Tensor,
    *,
    vchunk: int = 16384,
    floor: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = mat.device
    calc_dt = torch.float64 if (mat.dtype == torch.float64 and t.dtype == torch.float64 and dev.type != "mps") else torch.float32
    tf = _safe_to(t, dev, calc_dt)
    live = torch.isfinite(tf).all(dim=0) & (tf.norm(dim=0) > 0)
    V, d = int(mat.shape[0]), int(mat.shape[1])
    n_orig = int(tf.shape[1])
    n_live = int(live.sum().item())
    if n_live == 0:
        return torch.zeros(V, device=dev, dtype=calc_dt), torch.ones(V, device=dev, dtype=calc_dt)
    if n_live < n_orig:
        tf = tf[:, live]
    n = int(tf.shape[1])
    t_mean = tf.mean(dim=1)
    mean = torch.empty(V, device=dev, dtype=calc_dt)
    var = torch.empty(V, device=dev, dtype=calc_dt)
    step = max(1, int(vchunk))
    with no_tf32():
        if n < d:
            tc = tf - t_mean[:, None]
            inv_n = 1.0 / float(n)
            for s in range(0, V, step):
                u = mat[s : s + step].detach().to(calc_dt)
                mean[s : s + step] = u @ t_mean
                var[s : s + step] = (u @ tc).square_().sum(dim=-1).mul_(inv_n)
            return mean, var.clamp_min(floor).sqrt()
        G = torch.zeros(d, d, device=dev, dtype=calc_dt)
        for s in range(0, n, 16384):
            tc = tf[:, s : s + 16384] - t_mean[:, None]
            G.addmm_(tc, tc.T)
        G.div_(float(n))
        for s in range(0, V, step):
            u = mat[s : s + step].detach().to(calc_dt)
            mean[s : s + step] = u @ t_mean
            var[s : s + step] = ((u @ G) * u).sum(dim=-1)
    return mean, var.clamp_min(floor).sqrt()


@torch.no_grad()
def layer_logit_stats(
    vectors: torch.Tensor,
    unembed: torch.Tensor,
    gamma: torch.Tensor | None = None,
    jacobian: torch.Tensor | None = None,
    *,
    centre: bool = False,
    vchunk: int = 16384,
    floor: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token mean and std of lens logits across a layer's columns ``[d, n]``."""
    t = rms_norm_columns(_transport_cols(vectors, jacobian), gamma, centre=centre)
    return _linear_stats(t, unembed, vchunk=vchunk, floor=floor)


@torch.no_grad()
def layer_reads(
    vectors: torch.Tensor,
    unembed: torch.Tensor,
    gamma: torch.Tensor | None = None,
    jacobian: torch.Tensor | None = None,
    *,
    signs: tuple[int, ...] = (1, -1),
    k: int = 10,
    kz: int = 8,
    chunk: int | None = None,
    softcap: float | None = None,
    renorm: bool = True,
    centre: bool = False,
    moments: bool = False,
) -> dict[str, Any]:
    """Static R-lens / logit-lens vocab probabilities and layer-contrastive z-scores per column of ``[d, n]``.

    Returns CPU tensors ``{"ids": {s: [n, k]}, "probs": {s: [n, k]}, "zids": {s: [n, kz]},
    "z": {s: [n, kz]}}`` (plus ``"skew"`` and ``"kurt"`` ``[n]`` when ``moments=True``).
    """
    dev = unembed.device
    tr = _transport_cols(_safe_to(vectors, dev), jacobian)
    if renorm:
        t = rms_norm_columns(tr, gamma, centre=centre)
    else:
        tc = tr - tr.mean(dim=0, keepdim=True) if centre else tr
        t = tc if gamma is None else tc * _safe_to(gamma, tc.device, tc.dtype)[:, None]
    n = int(t.shape[1])
    V = int(unembed.shape[0])
    k_eff = min(int(k), V)
    kz_eff = min(int(kz), V)
    if n == 0:
        out_empty: dict[str, Any] = {
            "ids": {s: torch.empty(0, k_eff, dtype=torch.long) for s in signs},
            "probs": {s: torch.empty(0, k_eff) for s in signs},
            "zids": {s: torch.empty(0, kz_eff, dtype=torch.long) for s in signs},
            "z": {s: torch.empty(0, kz_eff) for s in signs},
        }
        if moments:
            out_empty["skew"] = torch.empty(0)
            out_empty["kurt"] = torch.empty(0)
        return out_empty

    step = _default_read_chunk(V, chunk, factor_bytes=8, cap=2048)
    if softcap is None:
        if n <= step:
            lg_single = _matmul_vocab_f32(t.T, unembed)
            live = torch.isfinite(t).all(dim=0) & (t.norm(dim=0) > 0)
            mean, std = _linear_stats_from_logits(lg_single, live, floor=1e-8)

            def _block(s: int, e: int) -> torch.Tensor:
                return lg_single if (s == 0 and e == n) else lg_single[s:e]
        else:
            mean, std = _linear_stats(t, unembed)

            def _block(s: int, e: int) -> torch.Tensor:
                return _matmul_vocab_f32(t[:, s:e].T, unembed)
    else:
        f64 = f64_device(dev)
        live = torch.isfinite(t).all(dim=0) & (t.norm(dim=0) > 0)
        n_live = int(live.sum().item())
        all_live = n_live == n
        cap_entries = min(_SOFTCAP_LOGITS_CAP, _READ_CHUNK_BYTES // 4)
        logits: torch.Tensor | None = (
            torch.empty((n, V), device=dev, dtype=torch.float32) if V * n <= cap_entries else None
        )
        # Chan's parallel chunk-mean variance merge avoids catastrophic FP32 cancellation on MPS.
        mean_acc = torch.zeros(V, device=f64, dtype=torch.float64)
        m2_acc = torch.zeros(V, device=f64, dtype=torch.float64)
        n_acc = 0
        if n_live > 0 or logits is not None:
            for s in range(0, n, step):
                e = min(s + step, n)
                lg = _matmul_vocab_f32(t[:, s:e].T, unembed)
                lg = torch.tanh(lg / softcap) * softcap
                if logits is not None:
                    logits[s:e] = lg
                if n_live == 0:
                    continue
                if all_live:
                    lg_live: torch.Tensor | None = lg
                else:
                    ls = live[s:e]
                    n_ls = int(ls.sum().item())
                    if n_ls > 0:
                        lg_live = lg if n_ls == (e - s) else lg[ls]
                    else:
                        lg_live = None
                if lg_live is not None:
                    n_c = int(lg_live.shape[0])
                    if f64 != dev:
                        mu_c = lg_live.mean(dim=0)
                        m2_c = (lg_live - mu_c).square_().sum(dim=0)
                        mu_c64 = _safe_to(mu_c, f64, torch.float64)
                        m2_c64 = _safe_to(m2_c, f64, torch.float64)
                    else:
                        lgl = lg_live.double()
                        mu_c64 = lgl.mean(dim=0)
                        m2_c64 = (lgl - mu_c64).square_().sum(dim=0)
                    if n_acc == 0:
                        mean_acc.copy_(mu_c64)
                        m2_acc.copy_(m2_c64)
                        n_acc = n_c
                    else:
                        n_new = n_acc + n_c
                        delta = mu_c64 - mean_acc
                        m2_acc.add_(m2_c64)
                        m2_acc.add_(delta.square(), alpha=float(n_acc * n_c) / float(n_new))
                        mean_acc.add_(delta, alpha=float(n_c) / float(n_new))
                        n_acc = n_new
        if n_acc > 0:
            mean = _safe_to(mean_acc, dev, torch.float32)
            std = _safe_to((m2_acc / float(n_acc)).clamp_min(1e-8).sqrt(), dev, torch.float32)
        else:
            mean = torch.zeros(V, device=dev, dtype=torch.float32)
            std = torch.ones(V, device=dev, dtype=torch.float32)

        def _block(s: int, e: int) -> torch.Tensor:
            if logits is not None:
                return logits[s:e]
            lg = _matmul_vocab_f32(t[:, s:e].T, unembed)
            return torch.tanh(lg / softcap) * softcap

    ids_out: dict[int, list[torch.Tensor]] = {s: [] for s in signs}
    probs_out: dict[int, list[torch.Tensor]] = {s: [] for s in signs}
    zids_out: dict[int, list[torch.Tensor]] = {s: [] for s in signs}
    z_out: dict[int, list[torch.Tensor]] = {s: [] for s in signs}
    skew_out: list[torch.Tensor] = []
    kurt_out: list[torch.Tensor] = []

    mean_f = mean.float()
    std_f = std.float()
    for s in range(0, n, step):
        e = min(s + step, n)
        lg = _block(s, e)
        z = (lg - mean_f).div_(std_f)
        for sign in signs:
            zv, zi = _fast_topk(z, kz_eff, largest=(sign == 1))
            zids_out[sign].append(zi)
            z_out[sign].append(zv if sign == 1 else -zv)
        del z
        if moments:
            c = lg - lg.mean(dim=1, keepdim=True)
            sd = c.square().mean(dim=1).clamp_min(1e-30).sqrt()
            c.div_(sd[:, None])
            u2 = c * c
            skew_out.append((u2 * c).mean(dim=1))
            kurt_out.append(u2.square_().mean(dim=1))
            del c, sd, u2
        for si, sign in enumerate(signs):
            slg = (lg.neg_() if si == len(signs) - 1 else -lg) if sign == -1 else lg
            top, idx = _fast_topk(slg, k_eff, largest=True)
            probs_out[sign].append((top - slg.logsumexp(dim=1, keepdim=True)).exp())
            ids_out[sign].append(idx)

    result: dict[str, Any] = {
        "ids": {s: torch.cat(ids_out[s], dim=0).cpu() for s in signs},
        "probs": {s: torch.cat(probs_out[s], dim=0).cpu() for s in signs},
        "zids": {s: torch.cat(zids_out[s], dim=0).cpu() for s in signs},
        "z": {s: torch.cat(z_out[s], dim=0).cpu() for s in signs},
    }
    if moments:
        result["skew"] = torch.cat(skew_out, dim=0).cpu()
        result["kurt"] = torch.cat(kurt_out, dim=0).cpu()
    return result


@torch.no_grad()
def s_tops(
    cov: torch.Tensor,
    emb: torch.Tensor,
    *,
    signs: tuple[int, ...] = (1, -1),
    k: int = 10,
    chunk: int | None = None,
) -> dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]:
    """S-lens top raw scores and layer-contrastive z-scores of covector rows ``cov`` ``[n, d]`` over ``emb`` ``[V, d]``."""
    n = int(cov.shape[0])
    V = int(emb.shape[0])
    k_eff = min(int(k), V)
    if n == 0:
        return {
            (kind, sign): (torch.empty(0, k_eff, dtype=torch.long), torch.empty(0, k_eff))
            for kind in ("raw", "z")
            for sign in signs
        }
    out: dict[tuple[str, int], list[tuple[torch.Tensor, torch.Tensor]]] = {
        (kind, sign): [] for kind in ("raw", "z") for sign in signs
    }
    step = _default_read_chunk(V, chunk, factor_bytes=4, cap=2048)
    if n <= step:
        sc = _matmul_vocab_f32(cov, emb)
        cov_dev = _safe_to(cov.detach(), emb.device, torch.float32)
        live = torch.isfinite(cov_dev).all(dim=1) & (cov_dev.norm(dim=1) > 0)
        mean_f, std_f = _linear_stats_from_logits(sc, live, floor=1e-12)
        for sign in signs:
            rv, ri = _fast_topk(sc, k_eff, largest=(sign == 1))
            out[("raw", sign)].append((ri, rv if sign == 1 else -rv))
        sc.sub_(mean_f).div_(std_f)
        for sign in signs:
            rv, ri = _fast_topk(sc, k_eff, largest=(sign == 1))
            out[("z", sign)].append((ri, rv if sign == 1 else -rv))
    else:
        mean, std = _linear_stats(cov.T, emb, floor=1e-12)
        mean_f, std_f = mean.float(), std.float()
        for s in range(0, n, step):
            sc = _matmul_vocab_f32(cov[s : s + step], emb)
            for sign in signs:
                rv, ri = _fast_topk(sc, k_eff, largest=(sign == 1))
                out[("raw", sign)].append((ri, rv if sign == 1 else -rv))
            sc.sub_(mean_f).div_(std_f)
            for sign in signs:
                rv, ri = _fast_topk(sc, k_eff, largest=(sign == 1))
                out[("z", sign)].append((ri, rv if sign == 1 else -rv))
    return {
        key: (torch.cat([x[0] for x in vals], dim=0).cpu(), torch.cat([x[1] for x in vals], dim=0).cpu())
        for key, vals in out.items()
    }


@torch.no_grad()
def null_subspace(
    unembed: torch.Tensor,
    gamma: torch.Tensor | None = None,
    *,
    share: float = 0.01,
    k_null: int | None = None,
    centre: bool = False,
    chunk: int = 16384,
) -> torch.Tensor:
    """``[d, q]`` bottom-``q`` right-singular directions of ``W_U diag(gamma)`` (orthonormal columns)."""
    V, d = int(unembed.shape[0]), int(unembed.shape[1])
    q = max(1, min(d, int(share * d) if k_null is None else int(k_null)))
    work = f64_device(unembed.device)
    mm_dt = torch.float64 if (unembed.device.type != "mps" and unembed.dtype == torch.float64) else torch.float32
    g = None if gamma is None else _safe_to(gamma.detach(), unembed.device, mm_dt)
    gram = torch.zeros(d, d, device=work, dtype=torch.float64)
    step = max(1, int(chunk))
    with no_tf32():
        for s in range(0, V, step):
            u = _safe_to(unembed[s : s + step].detach(), unembed.device, mm_dt)
            if g is not None:
                u = u * g
            if centre:
                u = u - u.mean(dim=-1, keepdim=True)
            gram.add_(_safe_to(u.T @ u, work, torch.float64))
    if centre:
        gram = gram - gram.mean(dim=-1, keepdim=True)
        gram = gram - gram.mean(dim=-2, keepdim=True)
    _, evecs = torch.linalg.eigh(0.5 * (gram + gram.T))
    out_dt = torch.float64 if (unembed.dtype == torch.float64 and unembed.device.type != "mps") else torch.float32
    return _safe_to(evecs[:, :q], unembed.device, out_dt).contiguous()


@torch.no_grad()
def null_share(
    vectors: torch.Tensor,
    unembed: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    *,
    null_basis: torch.Tensor | None = None,
    share: float = 0.01,
    k_null: int | None = None,
    centre: bool = False,
    chunk: int = 16384,
) -> torch.Tensor:
    """Fraction of squared Euclidean norm of each column of ``vectors`` ``[d, n]`` (or ``[d]``) in the readout null subspace."""
    if null_basis is None:
        if unembed is None:
            raise ValueError("Either unembed or null_basis must be provided")
        basis = null_subspace(unembed, gamma, share=share, k_null=k_null, centre=centre, chunk=chunk)
    else:
        basis = null_basis
    is_1d = vectors.ndim == 1
    v = vectors.unsqueeze(1) if is_1d else vectors
    calc_dt = torch.float64 if (v.dtype == torch.float64 and v.device.type != "mps") else torch.float32
    vf = v.detach().to(calc_dt)
    bf = _safe_to(basis.detach(), vf.device, calc_dt)
    proj = bf.T @ vf
    num = proj.pow(2).sum(dim=0)
    den = vf.pow(2).sum(dim=0).clamp_min(1e-30)
    res = (num / den).clamp(0.0, 1.0)
    return res.squeeze(0) if is_1d else res


@torch.no_grad()
def footprint_z(
    covectors: torch.Tensor,
    embeddings: torch.Tensor | EmbeddingStats,
    *,
    keep: torch.Tensor | None = None,
    scale: float = 1.0,
    token_ids: torch.Tensor | None = None,
    chunk: int = _VOCAB_CHUNK,
    cov_chunk: int | None = None,
) -> torch.Tensor:
    """Centered token embedding z-scores ``u . e_tilde_v / sqrt(u^T Sigma_E u)`` (drowse-style).

    Accepts ``covectors`` ``[d]`` or ``[n, d]`` and either raw ``embeddings`` ``[V, d]`` or a
    precomputed :class:`EmbeddingStats`. Returns ``[V]`` / ``[n, V]`` (or ``[k]`` / ``[n, k]``
    when ``token_ids`` is given), with masked tokens scored ``-inf``.
    """
    stats = (
        embeddings
        if isinstance(embeddings, EmbeddingStats)
        else EmbeddingStats.build(embeddings, keep=keep, scale=scale, chunk=chunk)
    )
    is_1d = covectors.ndim == 1
    dev = stats.weight.device
    calc_dt = stats.mean.dtype
    u = _safe_to((covectors.unsqueeze(0) if is_1d else covectors).detach(), dev, calc_dt)
    n_cov = int(u.shape[0])
    var = ((u @ stats.cov) * u).sum(dim=-1).clamp_min(_MIN_VARIANCE)
    std = var.sqrt()

    if token_ids is not None:
        ids = token_ids.detach().to(device=dev, dtype=torch.long).reshape(-1)
        rows = stats.weight.index_select(0, ids).detach().to(calc_dt) * stats.scale - stats.mean
        z = (u @ rows.T) / std[:, None]
        z = z.masked_fill(~stats.keep.index_select(0, ids).unsqueeze(0), float("-inf"))
        return z.squeeze(0) if is_1d else z

    V = int(stats.weight.shape[0])
    if n_cov == 0:
        return torch.empty((0, V), dtype=calc_dt, device=dev)
    out = torch.empty((n_cov, V), dtype=calc_dt, device=dev)
    v_step = max(1, int(chunk))
    c_step = n_cov if cov_chunk is None else max(1, int(cov_chunk))
    for s in range(0, V, v_step):
        e = min(V, s + v_step)
        rows = stats.weight[s:e].detach().to(calc_dt)
        if rows.untyped_storage().data_ptr() == stats.weight.untyped_storage().data_ptr():
            rows = rows * stats.scale - stats.mean
        else:
            if stats.scale != 1.0:
                rows.mul_(stats.scale)
            rows.sub_(stats.mean)
        rows_T = rows.T
        for cs in range(0, n_cov, c_step):
            ce = min(n_cov, cs + c_step)
            out[cs:ce, s:e] = u[cs:ce] @ rows_T
    out.div_(std[:, None])
    out.masked_fill_(~stats.keep.unsqueeze(0), float("-inf"))
    return out.squeeze(0) if is_1d else out


def _own_token_z_impl(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    chunk: int | None = None,
    compute_copy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """2-pass shifted ``own_token_z`` with optional fused ``copy_score`` accumulation."""
    is_2d = A.ndim == 2
    A3 = A.unsqueeze(1) if is_2d else A
    B3 = B.unsqueeze(1) if is_2d else B
    V, H, k = int(A3.shape[0]), int(A3.shape[1]), int(A3.shape[2])
    dev = A3.device
    calc_dt = (
        torch.float64
        if (A3.dtype == torch.float64 and B3.dtype == torch.float64 and dev.type != "mps")
        else torch.float32
    )
    if V == 0:
        empty = torch.empty((0, H), dtype=calc_dt, device=dev)
        z_out = empty.squeeze(1) if is_2d else empty
        if not compute_copy:
            return z_out, None
        cs_empty = torch.zeros((H,), dtype=torch.float32, device=dev)
        return z_out, (cs_empty.squeeze(0) if is_2d else cs_empty)

    elem_b = 8 if calc_dt == torch.float64 else 4
    step = (
        max(1, int(chunk))
        if chunk is not None
        else max(1, min(V, _READ_CHUNK_BYTES // max(1, H * k * elem_b * 2)))
    )
    # Pass 1: Chan's parallel chunk-mean covariance merge in FP64 (immune to outlier chunks / cancellation)
    acc_dev = f64_device(dev)
    mean_acc = torch.zeros((H, k), dtype=torch.float64, device=acc_dev)
    m2_acc = torch.zeros((H, k, k), dtype=torch.float64, device=acc_dev)
    n_acc = 0
    with no_tf32():
        for s in range(0, V, step):
            e = min(V, s + step)
            n_c = e - s
            Af = _safe_to(A3[s:e].detach(), dev, calc_dt)
            mu_c = Af.mean(dim=0)
            rc = (Af - mu_c).transpose(0, 1)  # [H, n_c, k]
            m2_c = torch.bmm(rc.mT, rc)  # [H, k, k]
            mu_c64 = _safe_to(mu_c, acc_dev, torch.float64)
            m2_c64 = _safe_to(m2_c, acc_dev, torch.float64)
            if n_acc == 0:
                mean_acc.copy_(mu_c64)
                m2_acc.copy_(m2_c64)
                n_acc = n_c
            else:
                n_new = n_acc + n_c
                delta = mu_c64 - mean_acc
                m2_acc.add_(m2_c64)
                m2_acc.add_(
                    delta.unsqueeze(-1) * delta.unsqueeze(-2),
                    alpha=float(n_acc * n_c) / float(n_new),
                )
                mean_acc.add_(delta, alpha=float(n_c) / float(n_new))
                n_acc = n_new
    abar = _safe_to(mean_acc, dev, calc_dt)
    cov64 = m2_acc / float(V)
    cov = _safe_to(0.5 * (cov64 + cov64.mT), dev, calc_dt)

    work_f64 = acc_dev if compute_copy else dev
    bta: torch.Tensor | None = (
        torch.zeros((H, k, k), dtype=torch.float64, device=work_f64) if compute_copy else None
    )

    # Pass 2: z-scores (via batched bmm) + optional fused B^T @ A for copy_score
    z = torch.empty((V, H), dtype=calc_dt, device=dev)
    with no_tf32():
        for s in range(0, V, step):
            e = min(V, s + step)
            Af = _safe_to(A3[s:e].detach(), dev, calc_dt)
            Bf = _safe_to(B3[s:e].detach(), dev, calc_dt)
            Bf_h = Bf.transpose(0, 1)  # [H, step, k]
            var = (torch.bmm(Bf_h, cov) * Bf_h).sum(dim=-1).transpose(0, 1)
            z[s:e] = ((Af - abar) * Bf).sum(dim=-1) / var.clamp_min(_MIN_VARIANCE).sqrt()
            if bta is not None:
                if calc_dt == torch.float64:
                    bta.add_(torch.bmm(Bf_h.mT, Af.transpose(0, 1)))
                else:
                    bta_blk = torch.bmm(Bf_h.mT, Af.transpose(0, 1))
                    bta.add_(_safe_to(bta_blk, work_f64, torch.float64))

    z_res = z.squeeze(1) if is_2d else z
    if bta is None:
        return z_res, None
    lam = torch.linalg.eigvals(bta)
    denom = lam.abs().sum(dim=-1).clamp_min(1e-30)
    score = _safe_to(lam.real.sum(dim=-1) / denom, dev, torch.float32)
    return z_res, (score.squeeze(0) if is_2d else score)


@torch.no_grad()
def own_token_z(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    chunk: int | None = None,
) -> torch.Tensor:
    """Own-token column z-score ``(M[v, v] - mean_u M[u, v]) / std_u M[u, v]`` for ``M = A @ B^T``.

    Accepts ``A, B`` of shape ``[V, H, k]`` (returns ``[V, H]``) or ``[V, k]`` (returns ``[V]``).
    Chunks over ``V`` so large vocabularies never materialize full ``[V, H, k]`` centred copies.
    """
    z, _ = _own_token_z_impl(A, B, chunk=chunk, compute_copy=False)
    return z


@torch.no_grad()
def copy_score(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    chunk: int | None = None,
) -> torch.Tensor:
    """Elhage et al.'s copying score ``sum(Re(lambda)) / sum(|lambda|)`` of ``A @ B^T`` from ``B^T @ A``.

    Accepts ``A, B`` of shape ``[V, H, k]`` (returns ``[H]``) or ``[V, k]`` (returns scalar tensor).
    Chunks over ``V`` to avoid full-vocabulary FP64 copies.
    """
    is_2d = A.ndim == 2
    A3 = A.unsqueeze(1) if is_2d else A
    B3 = B.unsqueeze(1) if is_2d else B
    V, H, k = int(A3.shape[0]), int(A3.shape[1]), int(A3.shape[2])
    dev = A3.device
    work = f64_device(dev)
    use_f64_mm = A3.dtype == torch.float64 and B3.dtype == torch.float64 and dev.type != "mps"
    mm_dt = torch.float64 if use_f64_mm else torch.float32
    elem_b = 8 if use_f64_mm else 4
    step = (
        max(1, int(chunk))
        if chunk is not None
        else max(1, min(max(V, 1), _READ_CHUNK_BYTES // max(1, H * k * elem_b * 2)))
    )
    bta = torch.zeros((H, k, k), dtype=torch.float64, device=work)
    with no_tf32():
        for s in range(0, V, step):
            e = min(V, s + step)
            b_blk = _safe_to(B3[s:e].detach(), dev, mm_dt).transpose(0, 1)
            a_blk = _safe_to(A3[s:e].detach(), dev, mm_dt).transpose(0, 1)
            bta_blk = torch.bmm(b_blk.mT, a_blk)
            bta.add_(_safe_to(bta_blk, work, torch.float64))
    lam = torch.linalg.eigvals(bta)
    denom = lam.abs().sum(dim=-1).clamp_min(1e-30)
    score = _safe_to(lam.real.sum(dim=-1) / denom, A3.device, torch.float32)
    return score.squeeze(0) if is_2d else score


@torch.no_grad()
def head_ov_copy_z(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(own_z, copy_scores)`` for factored head OV map ``M[u, v] = A_u . B_v``."""
    z, cs = _own_token_z_impl(A, B, chunk=chunk, compute_copy=True)
    assert cs is not None
    return z, cs


__all__ = [
    "EmbeddingStats",
    "MLPReadDirections",
    "copy_score",
    "footprint_z",
    "head_ov_copy_z",
    "head_ov_matrices",
    "head_write_subspaces",
    "layer_logit_stats",
    "layer_reads",
    "mlp_read_directions",
    "mlp_write_directions",
    "null_share",
    "null_subspace",
    "ov_gate_read_directions",
    "ov_value_read_directions",
    "ov_write_directions",
    "own_token_z",
    "qk_key_read_directions",
    "qk_query_read_directions",
    "rms_norm_columns",
    "s_tops",
]
