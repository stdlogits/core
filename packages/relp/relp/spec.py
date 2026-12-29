"""Pure-tensor zero-copy decoder specifications (IR) for RelP ops, linearized maps, and tracing.

Specs hold direct tensor views of model weights with zero ``nn.Module`` references (except an
optional lightweight ``rotary_fn`` callable for custom RoPE tables). Zero-centred norms
(``1 + w`` like Gemma 2/3 and Qwen3.5) store ``offset=1.0`` on :class:`NormSpec` instead of
materializing an added copy; ``weight=None`` represents a weightless unit-scale norm.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

Tensor = torch.Tensor
RotaryFn = Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]
QKVLayout = Literal["interleaved", "chunked"]
DeltaGateAct = Literal["silu", "sigmoid"]


@dataclass(frozen=True, eq=False)
class NormSpec:
    """An RMSNorm (``centred=False``) or LayerNorm (``centred=True``).

    ``weight`` is a zero-copy view of the raw weight tensor (``None`` for a weightless unit-scale
    norm); ``offset`` is ``1.0`` for zero-centred ``1 + w`` norms (Gemma 2/3, Qwen3.5) and ``0.0``
    otherwise. ``bias`` is only used by LayerNorms.
    """

    weight: Tensor | None
    eps: float = 1e-6
    centred: bool = False
    bias: Tensor | None = None
    offset: float = 0.0

    def effective_weight(self, dtype: torch.dtype | None = None) -> Tensor | None:
        """Return ``weight + offset`` (cast to ``dtype`` if given), or ``None`` if weightless."""
        if self.weight is None:
            return None
        w = self.weight if dtype is None else self.weight.to(dtype)
        return w + self.offset if self.offset != 0.0 else w


@dataclass(frozen=True, eq=False)
class RouterSpec:
    """A Block Attention Residual (BAR) router over a sequence of residual sources."""

    query: Tensor
    bias: Tensor
    eps: float = 1e-6


@dataclass(frozen=True, eq=False)
class AttentionSpec:
    """Pure-tensor softmax attention specification.

    Supports fused ``wqkv`` (``"interleaved"`` per head as GPT-NeoX or ``"chunked"`` as GPT-2)
    or separate ``wq``/``wk``/``wv`` (``wv=None`` with ``wqkv=None`` means value equals raw key,
    Gemma 4 ``k_eq_v``), optional output gates (fused in ``wq`` via ``gate_in_q=True`` or
    separate ``w_gate``), optional per-head or whole-projection ``q_norm``/``k_norm``/``v_norm``,
    optional SiLU on Q/K (``qk_silu``), per-head bilinear routing ``B`` ``[Hq, hd, hd]`` (bTGA),
    causal or bidirectional masking, sliding window, Gemma 2 ``logit_softcap``, Daughter
    ``key_shift_dims`` and ``pos_bias``, and static ``rope_tables`` or callable ``rotary_fn``.
    """

    wo: Tensor
    n_heads: int
    n_kv_heads: int
    head_dim: int
    scaling: float
    wq: Tensor | None = None
    wk: Tensor | None = None
    wv: Tensor | None = None
    wqkv: Tensor | None = None
    wqkv_layout: QKVLayout = "interleaved"
    bq: Tensor | None = None
    bk: Tensor | None = None
    bv: Tensor | None = None
    bqkv: Tensor | None = None
    bo: Tensor | None = None
    w_gate: Tensor | None = None
    b_gate: Tensor | None = None
    gate_in_q: bool = False
    q_norm: NormSpec | None = None
    k_norm: NormSpec | None = None
    v_norm: NormSpec | None = None
    qk_silu: bool = False
    B: Tensor | None = None
    causal: bool = True
    sliding_window: int | None = None
    logit_softcap: float | None = None
    key_shift_dims: int = 0
    pos_bias: Tensor | None = None
    rope_tables: tuple[Tensor, Tensor] | None = None
    rotary_fn: RotaryFn | None = None

    @property
    def group_size(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def is_gated(self) -> bool:
        return self.gate_in_q or self.w_gate is not None


@dataclass(frozen=True, eq=False)
class DeltaNetSpec:
    """Pure-tensor Gated DeltaNet / bGDN / bKDA specification.

    ``conv_w`` has shape ``[C, K]`` (depthwise causal 1D convolution over ``q, k, v`` channels).
    ``out_norm=None`` (or ``out_norm.weight=None``) applies a weightless per-head RMSNorm using
    ``eps``. ``B`` ``[Hk, dk, dk]`` is the optional per-head bilinear routing matrix on L2-normed
    queries (bGDN / bKDA). ``beta_scale=2.0`` enables negative eigenvalues (Olmo Hybrid / Sprout).
    When ``vector_decay=True`` (bKDA), ``w_a`` has shape ``[Hv * dk, d]`` and ``dt_bias`` has
    shape ``[Hv * dk]`` (or ``[Hv, dk]``) for per-(head, key_dim) diagonal decay, optionally
    lower-bounded by ``decay_lower_bound < 0``.
    """

    w_qkv: Tensor
    w_z: Tensor
    w_a: Tensor
    w_b: Tensor
    w_out: Tensor
    conv_w: Tensor
    A_log: Tensor
    dt_bias: Tensor
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    out_norm: NormSpec | None = None
    B: Tensor | None = None
    gate_act: DeltaGateAct = "silu"
    beta_scale: float = 1.0
    eps: float = 1e-6
    vector_decay: bool = False
    decay_lower_bound: float | None = None

    @property
    def key_dim(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def value_dim(self) -> int:
        return self.num_v_heads * self.head_v_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def conv_kernel_size(self) -> int:
        return int(self.conv_w.shape[-1])


@dataclass(frozen=True, eq=False)
class DenseMLPSpec:
    """Pure-tensor dense MLP: gated ``wd(act(wg(x)) * wu(x))`` or ungated ``wd(act(wg(x)))``."""

    wg: Tensor
    wu: Tensor | None
    wd: Tensor
    act_name: str = "silu"
    bg: Tensor | None = None
    bu: Tensor | None = None
    bd: Tensor | None = None

    @property
    def d_ff(self) -> int:
        return int(self.wg.shape[0])


@dataclass(frozen=True, eq=False)
class MoESpec:
    """Pure-tensor sparse MoE MLP with fused 3D expert weights and optional shared expert."""

    router_w: Tensor
    top_k: int
    norm_topk_prob: bool
    gate_up_proj: Tensor
    down_proj: Tensor
    act_name: str = "silu"
    shared_expert: DenseMLPSpec | None = None
    shared_expert_gate_w: Tensor | None = None
    router_b: Tensor | None = None

    @property
    def num_experts(self) -> int:
        return int(self.gate_up_proj.shape[0])

    @property
    def intermediate_dim(self) -> int:
        return int(self.down_proj.shape[2])


@dataclass(frozen=True, eq=False)
class BlockSpec:
    """Pure-tensor decoder block specification covering pre-norm, sandwich, outputs-only,
    parallel residual, and Block Attention Residual (BAR) layouts."""

    layer_idx: int
    mixer: AttentionSpec | DeltaNetSpec | None
    mlp: DenseMLPSpec | MoESpec | None
    n1: NormSpec | None = None
    post1: NormSpec | None = None
    n2: NormSpec | None = None
    post2: NormSpec | None = None
    scalar: Tensor | float | None = None
    parallel: bool = False
    attn_router: RouterSpec | None = None
    mlp_router: RouterSpec | None = None
    attn_gain: float | Tensor = 1.0
    mlp_gain: float | Tensor = 1.0
    opens_cell: bool = False
    closes_cell: bool = False


@dataclass(frozen=True, eq=False)
class StackSpec:
    """Pure-tensor decoder stack specification."""

    blocks: tuple[BlockSpec, ...]
    d_model: int
    embed_weight: Tensor | None = None
    embed_scale: float = 1.0
    embed_norm: NormSpec | None = None
    final_norm: NormSpec | None = None
    unembed_weight: Tensor | None = None
    unembed_scale: float = 1.0
    readout_router: RouterSpec | None = None
    final_logit_softcap: float | None = None
    routing_block_size: int = 0
    embed_pos_weight: Tensor | None = None

    @property
    def n_layers(self) -> int:
        return len(self.blocks)


__all__ = [
    "AttentionSpec",
    "BlockSpec",
    "DeltaGateAct",
    "DeltaNetSpec",
    "DenseMLPSpec",
    "MoESpec",
    "NormSpec",
    "QKVLayout",
    "RotaryFn",
    "RouterSpec",
    "StackSpec",
]
