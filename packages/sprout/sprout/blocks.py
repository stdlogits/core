"""Canonical building blocks for bTGA, bGDN, Block Attention Residuals (BAR), and SwiGLU.

Provides ``RMSNorm``, ``HeadRMSNorm``, ``BlockRouter``, ``BTGAAttention``, ``BGDNMixer``,
and ``SwiGLUMLP``. Per-head bilinear QK routing matrices ``qk_bilinear`` are stored as a
single 3D ``nn.Parameter`` of shape ``[n_heads, head_dim, head_dim]`` (initialized to per-head
identity) so both Hugging Face checkpoints and ``NorMuonH`` per-head Hyperball spheres work
without stack/unstack overhead.
"""

from __future__ import annotations

import math
from typing import Any, Literal, overload

import torch
import torch.nn.functional as F
from torch import nn

from ._device import work_dtype
from .gdn_ops import (
    causal_depthwise_conv,
    causal_mask,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    l2norm,
    should_use_fla_gdn,
)

DECAY_STEP_RANGE: tuple[float, float] = (1e-3, 1e-1)
_FUSE_LINEAR_MAX_DIM: int = 128


@torch.no_grad()
def init_gdn_decay_parameters(
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    decay_step_range: tuple[float, float] = DECAY_STEP_RANGE,
) -> None:
    """Initialize GDN decay parameters ``A_log`` and ``dt_bias`` in-place.

    Samples ``A = exp(A_log) ~ Uniform(1, 16)`` and ``softplus(dt_bias) ~ LogUniform(low, high)``.
    """
    if A_log.is_meta or dt_bias.is_meta:
        return
    A_log.copy_(torch.empty_like(A_log).uniform_(1.0, 16.0).log())
    low, high = decay_step_range
    dt = torch.empty_like(dt_bias).uniform_(math.log(low), math.log(high)).exp()
    dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))


class RMSNorm(nn.Module):
    """RMS normalization computed in at least FP32 with optional learned gain."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight: nn.Parameter | None = (
            nn.Parameter(torch.ones(dim)) if elementwise_affine else None
        )

    @property
    def variance_epsilon(self) -> float:
        return self.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dt = work_dtype(x.dtype)
        weight = None if self.weight is None else self.weight.to(w_dt)
        return F.rms_norm(x.to(w_dt), (self.dim,), weight, self.eps).to(x.dtype)


class HeadRMSNorm(nn.Module):
    """Per-head learned RMSNorm with weight ``[num_heads, head_dim]`` on ``[..., num_heads, head_dim]``."""

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))

    @property
    def variance_epsilon(self) -> float:
        return self.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dt = work_dtype(x.dtype)
        y = F.rms_norm(x.to(w_dt), (self.head_dim,), None, self.eps)
        return (y * self.weight.to(w_dt)).to(x.dtype)


class BlockRouter(nn.Module):
    """Single-head Block Attention Residuals (BAR) router.

    Scores RMS-normalized bank sources with a learned query vector and static per-source bias,
    then mixes the unnormalized sources with the resulting softmax weights. Uses a fused sigmoid
    fast path when ``n_sources == 2``.
    """

    def __init__(
        self,
        d_model: int,
        n_sources: int,
        *,
        eps: float = 1e-6,
        default_return_weights: bool = False,
    ) -> None:
        super().__init__()
        if n_sources < 2:
            raise ValueError(f"BlockRouter needs at least 2 sources, got {n_sources}")
        self.d_model = d_model
        self.n_sources = n_sources
        self.eps = eps
        self.default_return_weights = default_return_weights
        self.query = nn.Parameter(torch.zeros(d_model))
        self.bias = nn.Parameter(torch.zeros(n_sources))

    @overload
    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: Literal[False],
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: None = None,
    ) -> Any: ...

    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        return_weights: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if len(sources) != self.n_sources:
            raise ValueError(f"BlockRouter expected {self.n_sources} sources, got {len(sources)}")
        want_weights = self.default_return_weights if return_weights is None else return_weights
        dt = sources[0].dtype
        w_dt = work_dtype(dt)
        if self.n_sources == 2:
            s0, s1 = sources[0], sources[1]
            q = self.query.to(w_dt)
            s0_w = s0.to(w_dt)
            s1_w = s1.to(w_dt)
            l0 = (s0_w * q).sum(dim=-1) * torch.rsqrt(s0_w.square().mean(dim=-1) + self.eps)
            l1 = (s1_w * q).sum(dim=-1) * torch.rsqrt(s1_w.square().mean(dim=-1) + self.eps)
            b = self.bias.to(w_dt)
            w1 = torch.sigmoid(l1 - l0 + (b[1] - b[0]))
            out = s0 + w1.to(dt).unsqueeze(-1) * (s1 - s0)
            if not want_weights:
                return out
            weights = torch.stack((1.0 - w1, w1), dim=0)
            return out, weights

        values = torch.stack(tuple(sources), dim=0)  # [N, B, T, d]
        values_w = values.to(w_dt)
        q = self.query.to(w_dt)
        dots = (values_w * q).sum(dim=-1)
        inv_rms = torch.rsqrt(values_w.square().mean(dim=-1) + self.eps)
        logits = dots * inv_rms + self.bias.to(w_dt)[:, None, None]
        weights = logits.softmax(dim=0)
        out = (weights.to(dt).unsqueeze(-1) * values).sum(dim=0)
        if not want_weights:
            return out
        return out, weights


class BTGAAttention(nn.Module):
    """Bilinear Triply Gated Attention (bTGA).

    Queries and keys pass through SiLU (optional) and per-head RMSNorm (with learned per-head gain
    on Q and weightless RMSNorm on K). An optional per-head bilinear routing matrix
    ``qk_bilinear`` of shape ``[n_heads, head_dim, head_dim]`` right-multiplies normalized queries
    (``q_h @ B_h``) before scaled dot-product attention, and a per-channel sigmoid output gate
    multiplies the attention output before ``o_proj``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        *,
        head_dim: int | None = None,
        causal: bool = False,
        qk_silu: bool = True,
        use_bilinear: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            head_dim = d_model // n_heads
        self.head_dim = head_dim
        self.q_dim = n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.kv_repeat = self.n_heads // self.n_kv_heads
        self.causal = causal
        self.qk_silu = qk_silu
        self.use_bilinear = use_bilinear
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, self.q_dim, bias=False)
        self.q_norm = HeadRMSNorm(n_heads, self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps, elementwise_affine=False)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_dim).unsqueeze(0).expand(n_heads, -1, -1).clone()
            )
            if use_bilinear
            else None
        )

    def _route_q(self, q: torch.Tensor) -> torch.Tensor:
        """Apply per-head bilinear routing ``q_h @ B_h`` on ``[B, T_q, H, D_h]``."""
        if self.qk_bilinear is None:
            return q
        w_dt = work_dtype(q.dtype)
        b_mat = self.qk_bilinear.to(w_dt)
        return torch.matmul(q.to(w_dt).transpose(1, 2), b_mat).transpose(1, 2).to(q.dtype)

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[False] = False, last_only: bool = False
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[True], last_only: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: bool = False,
        last_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = x.shape
        H, H_kv, D_h = self.n_heads, self.n_kv_heads, self.head_dim
        kv_dim = self.kv_dim
        w_dt = work_dtype(x.dtype)

        fuse_projs = self.d_model <= _FUSE_LINEAR_MAX_DIM

        if last_only and not return_cache:
            if fuse_projs:
                kv = F.linear(x, torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0))
                k_pre, v = kv.split((kv_dim, kv_dim), dim=-1)
            else:
                k_pre = self.k_proj(x)
                v = self.v_proj(x)
            k_pre = k_pre.view(B, T, H_kv, D_h)
            v = v.view(B, T, H_kv, D_h)

            x_last = x[:, -1:]
            if fuse_projs:
                qg = F.linear(
                    x_last, torch.cat((self.q_proj.weight, self.gate_proj.weight), dim=0)
                )
                q_pre, g_pre = qg.split((self.q_dim, self.q_dim), dim=-1)
            else:
                q_pre = self.q_proj(x_last)
                g_pre = self.gate_proj(x_last)
            q_pre = q_pre.view(B, 1, H, D_h)

            q_act = F.silu(q_pre.to(w_dt)) if self.qk_silu else q_pre.to(w_dt)
            k_act = F.silu(k_pre.to(w_dt)) if self.qk_silu else k_pre.to(w_dt)
            q = F.rms_norm(q_act, (D_h,), None, self.eps) * self.q_norm.weight.to(w_dt)
            if self.qk_bilinear is not None:
                q_h = torch.matmul(
                    q.transpose(1, 2), self.qk_bilinear.to(w_dt) * (D_h**-0.5)
                )
            else:
                q_h = q.transpose(1, 2) * (D_h**-0.5)
            k = F.rms_norm(k_act, (D_h,), None, self.eps)

            if self.kv_repeat > 1:
                k = k.repeat_interleave(self.kv_repeat, dim=2)
                v = v.repeat_interleave(self.kv_repeat, dim=2)

            k_h = k.transpose(1, 2)
            v_h = v.transpose(1, 2).to(w_dt)
            scores = torch.matmul(q_h, k_h.transpose(-2, -1))
            attn_out = (
                torch.matmul(F.softmax(scores, dim=-1), v_h)
                .transpose(1, 2)
                .reshape(B, 1, self.q_dim)
                .to(x.dtype)
            )
            attn_gate = torch.sigmoid(g_pre.to(w_dt)).to(x.dtype)
            return self.o_proj(attn_gate * attn_out)

        if fuse_projs:
            qkvg = F.linear(
                x,
                torch.cat(
                    (
                        self.q_proj.weight,
                        self.k_proj.weight,
                        self.v_proj.weight,
                        self.gate_proj.weight,
                    ),
                    dim=0,
                ),
            )
            q_pre_f, k_pre_f, v_f, g_pre = qkvg.split(
                (self.q_dim, kv_dim, kv_dim, self.q_dim), dim=-1
            )
        else:
            q_pre_f = self.q_proj(x)
            k_pre_f = self.k_proj(x)
            v_f = self.v_proj(x)
            g_pre = self.gate_proj(x)

        if not return_cache:
            q_act = F.silu(q_pre_f.to(w_dt)) if self.qk_silu else q_pre_f.to(w_dt)
            k_act = F.silu(k_pre_f.to(w_dt)) if self.qk_silu else k_pre_f.to(w_dt)
            q = (
                F.rms_norm(q_act.view(B, T, H, D_h), (D_h,), None, self.eps)
                * self.q_norm.weight.to(w_dt)
            )
            k = F.rms_norm(k_act.view(B, T, H_kv, D_h), (D_h,), None, self.eps)
            if self.qk_bilinear is not None:
                q_h = torch.matmul(q.transpose(1, 2), self.qk_bilinear.to(w_dt)).to(x.dtype)
            else:
                q_h = q.transpose(1, 2).to(x.dtype)
            k_h = k.transpose(1, 2).to(x.dtype)
            v_h = v_f.view(B, T, H_kv, D_h).transpose(1, 2)
            attn_gate = torch.sigmoid(g_pre.to(w_dt)).to(x.dtype)

            if x.device.type == "mps" and T <= 32:
                if self.kv_repeat > 1:
                    k_h = k_h.repeat_interleave(self.kv_repeat, dim=1)
                    v_h = v_h.repeat_interleave(self.kv_repeat, dim=1)
                bh = B * H
                scores = (
                    torch.bmm(q_h.reshape(bh, T, D_h), k_h.reshape(bh, T, D_h).transpose(-2, -1))
                    * (D_h**-0.5)
                )
                if self.causal:
                    scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
                attn_out = (
                    torch.bmm(F.softmax(scores, dim=-1), v_h.reshape(bh, T, D_h))
                    .view(B, H, T, D_h)
                    .transpose(1, 2)
                    .reshape(B, T, self.q_dim)
                    .to(x.dtype)
                )
            else:
                attn_out = (
                    F.scaled_dot_product_attention(
                        q_h,
                        k_h,
                        v_h,
                        is_causal=self.causal,
                        enable_gqa=(self.kv_repeat > 1),
                    )
                    .transpose(1, 2)
                    .reshape(B, T, self.q_dim)
                    .to(x.dtype)
                )
            return self.o_proj(attn_gate * attn_out)

        q_pre = q_pre_f.view(B, T, H, D_h)
        k_pre = k_pre_f.view(B, T, H_kv, D_h)
        v = v_f.view(B, T, H_kv, D_h)

        q_act = F.silu(q_pre.to(w_dt)) if self.qk_silu else q_pre.to(w_dt)
        q = (F.rms_norm(q_act, (D_h,), None, self.eps) * self.q_norm.weight.to(w_dt)).to(x.dtype)
        q_routed = self._route_q(q)
        k_act = F.silu(k_pre.to(w_dt)) if self.qk_silu else k_pre.to(w_dt)
        k = F.rms_norm(k_act, (D_h,), None, self.eps).to(x.dtype)
        attn_gate = torch.sigmoid(g_pre.to(w_dt)).to(x.dtype)

        if self.kv_repeat > 1:
            k_attn = k.repeat_interleave(self.kv_repeat, dim=2)
            v_attn = v.repeat_interleave(self.kv_repeat, dim=2)
        else:
            k_attn = k
            v_attn = v

        q_h = q_routed.transpose(1, 2).to(w_dt)
        k_h = k_attn.transpose(1, 2).to(w_dt)
        v_h = v_attn.transpose(1, 2).to(w_dt)

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * (1.0 / math.sqrt(D_h))
        if self.causal:
            scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = (
            torch.matmul(attn_weights, v_h).transpose(1, 2).reshape(B, T, self.q_dim).to(x.dtype)
        )

        ov_units = attn_gate * attn_out
        out = self.o_proj(ov_units)
        return out, {
            "q_pre": q_pre,
            "q": q,
            "q_routed": q_routed,
            "k_pre": k_pre,
            "k": k,
            "v": v,
            "attn_weights": attn_weights.to(x.dtype),
            "attn_gate": attn_gate,
            "ov_units": ov_units,
        }


class BGDNMixer(nn.Module):
    """Bilinear Gated DeltaNet (bGDN) mixer with negative eigenvalues and per-head ``B_h``.

    Computes scalar per-head decay ``alpha = exp(-exp(A_log) * softplus(a_proj(x) + dt_bias))``,
    update step ``beta = 2 * sigmoid(b_proj(x)) in (0, 2)``, optional per-head bilinear routing
    ``q_routed = q @ B_h`` on L2-normalized queries, and a full-rank sigmoid output gate after
    per-head output RMSNorm.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        head_dim: int | None = None,
        n_v_heads: int | None = None,
        v_head_dim: int | None = None,
        conv_size: int = 4,
        use_bilinear: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            head_dim = d_model // n_heads
        self.head_dim = head_dim
        self.n_v_heads = n_heads if n_v_heads is None else n_v_heads
        if self.n_v_heads % self.n_heads != 0:
            raise ValueError(
                f"n_v_heads ({self.n_v_heads}) must be divisible by n_heads ({self.n_heads})"
            )
        self.v_head_dim = self.head_dim if v_head_dim is None else v_head_dim
        self.v_repeat = self.n_v_heads // self.n_heads
        self.key_dim = self.n_heads * self.head_dim
        self.value_dim = self.n_v_heads * self.v_head_dim
        self.projection_size = self.value_dim
        self.conv_size = conv_size
        self.use_bilinear = use_bilinear
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.value_dim, bias=False)

        self.q_conv = nn.Conv1d(self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False)
        self.k_conv = nn.Conv1d(self.key_dim, self.key_dim, conv_size, groups=self.key_dim, bias=False)
        self.v_conv = nn.Conv1d(self.value_dim, self.value_dim, conv_size, groups=self.value_dim, bias=False)

        self.a_proj = nn.Linear(d_model, self.n_v_heads, bias=False)
        self.b_proj = nn.Linear(d_model, self.n_v_heads, bias=False)
        self.g_proj = nn.Linear(d_model, self.value_dim, bias=False)

        self.A_log = nn.Parameter(torch.empty(self.n_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.n_v_heads, dtype=torch.float32))

        self.output_norm = RMSNorm(self.v_head_dim, eps=eps)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_dim).unsqueeze(0).expand(self.n_heads, -1, -1).clone()
            )
            if use_bilinear
            else None
        )
        self.o_proj = nn.Linear(self.value_dim, d_model, bias=False)

        self.reset_recurrence_parameters()

    @torch.no_grad()
    def reset_recurrence_parameters(self) -> None:
        init_gdn_decay_parameters(self.A_log, self.dt_bias)

    def _fused_causal_conv(self, qkv: torch.Tensor) -> torch.Tensor:
        w_cat = torch.cat(
            (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0
        ).squeeze(1)
        return causal_depthwise_conv(qkv, w_cat)

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: Literal[False] = False,
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: Literal[True],
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]: ...

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_cache: bool = False,
        last_only: bool = False,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        B, T, _ = x.shape
        H_k, D_k = self.n_heads, self.head_dim
        H_v, D_v = self.n_v_heads, self.v_head_dim
        k_dim, v_dim = self.key_dim, self.value_dim
        qkv_dim = 2 * k_dim + v_dim
        w_dt = work_dtype(x.dtype)
        fast_last = last_only and not return_cache

        fuse_projs = self.d_model <= _FUSE_LINEAR_MAX_DIM

        if fast_last:
            if fuse_projs:
                qkvab = F.linear(
                    x,
                    torch.cat(
                        (
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.v_proj.weight,
                            self.a_proj.weight,
                            self.b_proj.weight,
                        ),
                        dim=0,
                    ),
                )
                qkv, raw_decay, b_logits = qkvab.split((qkv_dim, H_v, H_v), dim=-1)
            else:
                qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
                raw_decay = self.a_proj(x)
                b_logits = self.b_proj(x)
            gate_logits = self.g_proj(x[:, -1:])
        else:
            if fuse_projs:
                qkvabg = F.linear(
                    x,
                    torch.cat(
                        (
                            self.q_proj.weight,
                            self.k_proj.weight,
                            self.v_proj.weight,
                            self.a_proj.weight,
                            self.b_proj.weight,
                            self.g_proj.weight,
                        ),
                        dim=0,
                    ),
                )
                qkv, raw_decay, b_logits, gate_logits = qkvabg.split(
                    (qkv_dim, H_v, H_v, v_dim), dim=-1
                )
            else:
                qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
                raw_decay = self.a_proj(x)
                b_logits = self.b_proj(x)
                gate_logits = self.g_proj(x)

        if not return_cache:
            w_qkv = torch.cat(
                (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight), dim=0
            ).squeeze(1)
            q_f_unit, k_f, v_act = fused_qkv_conv_silu_l2norm(
                qkv,
                w_qkv,
                n_heads=H_k,
                head_dim=D_k,
                n_v_heads=H_v,
                v_head_dim=D_v,
                eps=self.eps,
            )
            qkv_pre: torch.Tensor | None = None
        else:
            qkv_pre = self._fused_causal_conv(qkv)
            qkv_act = F.silu(qkv_pre.to(w_dt))
            qk_act, v_act_flat = qkv_act.split((2 * k_dim, v_dim), dim=-1)
            qk_norm = l2norm(qk_act.view(B, T, 2 * H_k, D_k), self.eps)
            q_f_unit, k_f = qk_norm.split((H_k, H_k), dim=2)
            v_act = v_act_flat.view(B, T, H_v, D_v)

        rec_dt = work_dtype(q_f_unit.dtype)
        defer_gates_to_fla = (
            not return_cache
            and not fast_last
            and initial_state is None
            and q_f_unit.dtype != torch.float64
            and should_use_fla_gdn(q_f_unit.device, T, D_k)
        )
        decay: torch.Tensor | None
        beta: torch.Tensor | None
        if defer_gates_to_fla:
            decay = None
            beta = None
        else:
            decay = gdn_decay(raw_decay, self.A_log, self.dt_bias)
            beta = 2.0 * torch.sigmoid(b_logits.to(rec_dt))

        q_in = q_f_unit[:, -1:] if fast_last else q_f_unit
        if self.qk_bilinear is not None:
            q_routed_h = torch.matmul(q_in.to(rec_dt).transpose(1, 2), self.qk_bilinear.to(rec_dt))
        else:
            q_routed_h = q_in.to(rec_dt).transpose(1, 2)

        q_h = q_routed_h * (D_k**-0.5)
        k_h = k_f.to(rec_dt).transpose(1, 2)
        if self.v_repeat > 1:
            q_h = q_h.repeat_interleave(self.v_repeat, dim=1)
            k_h = k_h.repeat_interleave(self.v_repeat, dim=1)

        output, state = gdn_recurrence(
            q_h.to(q_f_unit.dtype),
            k_h.to(k_f.dtype),
            v_act.transpose(1, 2),
            None,
            None if beta is None else beta.transpose(1, 2),
            decay_h=None if decay is None else decay.transpose(1, 2),
            b_logits=b_logits,
            raw_decay=raw_decay,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            last_only=fast_last,
            output_final_state=return_cache,
            allow_fla=not return_cache,
            return_bhtd=not return_cache,
        )

        out_t = 1 if fast_last else T
        gate_logits = gate_logits.view(B, out_t, H_v, D_v)
        if not return_cache:
            normalized = self.output_norm(output).transpose(1, 2).to(x.dtype)
        else:
            normalized = self.output_norm(output).to(x.dtype)
        attn_gate = torch.sigmoid(gate_logits.to(w_dt)).to(x.dtype)
        ov_units = (normalized * attn_gate).reshape(B, out_t, v_dim)
        out = self.o_proj(ov_units)

        if not return_cache:
            return out
        assert qkv_pre is not None and decay is not None and beta is not None
        q_pre, k_pre, _v_pre = qkv_pre.split((k_dim, k_dim, v_dim), dim=-1)
        return out, {
            "q_pre": q_pre.view(B, T, H_k, D_k),
            "q": q_f_unit.to(x.dtype),
            "q_routed": q_routed_h.transpose(1, 2).to(x.dtype),
            "k_pre": k_pre.view(B, T, H_k, D_k),
            "k": k_f.to(x.dtype),
            "v": v_act.to(x.dtype),
            "attn_weights": None,
            "attn_gate": attn_gate.reshape(B, T, v_dim),
            "ov_units": ov_units,
            "gdn_alpha": decay.exp().to(x.dtype),
            "gdn_beta": beta.to(x.dtype),
            "gdn_final_state": state,
        }


class SwiGLUMLP(nn.Module):
    """Bias-free SwiGLU feed-forward block."""

    def __init__(self, d_model: int, mlp_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp_dim = mlp_dim
        self.gate_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.up_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, d_model, bias=False)
        self.act_fn = nn.SiLU()

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[False] = False
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self, x: torch.Tensor, *, return_cache: Literal[True]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def forward(
        self, x: torch.Tensor, *, return_cache: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w_dt = work_dtype(x.dtype)
        if self.d_model <= _FUSE_LINEAR_MAX_DIM:
            gate, up = F.linear(
                x, torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
            ).chunk(2, dim=-1)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        units = self.act_fn(gate.to(w_dt)).to(x.dtype) * up
        out = self.down_proj(units)
        if not return_cache:
            return out
        return out, {"mlp_gate": gate, "mlp_up": up, "mlp_units": units}
