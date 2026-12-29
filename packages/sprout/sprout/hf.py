"""Optional Hugging Face integration for Sprout (bTGA / bGDN / bKDA / BAR) causal language models.

This module is intentionally NOT imported at top-level ``import sprout`` so ``sprout``
remains pure-PyTorch without requiring ``transformers``, ``huggingface-hub``, or ``safetensors``.
Auto-class registration is strictly opt-in via :func:`register_auto`.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any, Literal, cast, overload

import torch
import torch.nn.functional as F
from torch import nn

from ._device import (
    clone_if_inference,
    disable_autocast as _disable_autocast,
    is_functorch_or_forward_ad,
    work_dtype,
)
from .blocks import (
    BlockRouter,
    HeadRMSNorm,
    RMSNorm,
    SwiGLUMLP,
    _can_fuse_conv1d,
    _has_pre_hooks,
    compute_router_inv_rms,
    init_gdn_decay_parameters,
    init_kda_decay_parameters,
    should_cache_router_inv_rms,
)
from .gdn_ops import (
    causal_depthwise_conv_stateful,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    l2norm,
    should_use_fla_gdn,
)
from .kda_ops import (
    _validate_lower_bound,
    kda_decay,
    kda_recurrence,
    should_use_fla_kda,
)

try:
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationMixin,
    )
    from transformers.configuration_utils import PreTrainedConfig
    from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
    from transformers.modeling_utils import PreTrainedModel
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "sprout.hf requires the optional Hugging Face dependencies: "
        "install with `pip install 'sprout-lm[hf]'`."
    ) from exc

SPROUT_HUB_REPO = "stdlogits/sprout-1.1"
# Dense Sprout 1.1 scale table matching pretrain-experiment's SCALES ladder
# (intermediate_size = experts_per_token * expert_intermediate).
SPROUT_SCALES: dict[str, dict[str, int]] = {
    "atto": {
        "hidden_size": 384,
        "intermediate_size": 1664,
        "num_hidden_layers": 16,
        "num_attention_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 4,
        "linear_key_head_dim": 128,
    },
    "femto": {
        "hidden_size": 576,
        "intermediate_size": 2496,
        "num_hidden_layers": 16,
        "num_attention_heads": 3,
        "head_dim": 256,
        "linear_num_key_heads": 6,
        "linear_key_head_dim": 128,
    },
    "pico": {
        "hidden_size": 768,
        "intermediate_size": 3328,
        "num_hidden_layers": 16,
        "num_attention_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 8,
        "linear_key_head_dim": 128,
    },
    "nano": {
        "hidden_size": 1152,
        "intermediate_size": 4992,
        "num_hidden_layers": 16,
        "num_attention_heads": 6,
        "head_dim": 256,
        "linear_num_key_heads": 12,
        "linear_key_head_dim": 128,
    },
    "micro": {
        "hidden_size": 1536,
        "intermediate_size": 6656,
        "num_hidden_layers": 16,
        "num_attention_heads": 8,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
    },
    "mini": {
        "hidden_size": 2304,
        "intermediate_size": 9984,
        "num_hidden_layers": 16,
        "num_attention_heads": 12,
        "head_dim": 256,
        "linear_num_key_heads": 24,
        "linear_key_head_dim": 128,
    },
    "small": {
        "hidden_size": 2304,
        "intermediate_size": 19968,
        "num_hidden_layers": 16,
        "num_attention_heads": 24,
        "head_dim": 256,
        "linear_num_key_heads": 48,
        "linear_key_head_dim": 128,
    },
    "medium": {
        "hidden_size": 2304,
        "intermediate_size": 39936,
        "num_hidden_layers": 16,
        "num_attention_heads": 24,
        "head_dim": 256,
        "linear_num_key_heads": 48,
        "linear_key_head_dim": 128,
    },
    "large": {
        "hidden_size": 2304,
        "intermediate_size": 79872,
        "num_hidden_layers": 16,
        "num_attention_heads": 24,
        "head_dim": 256,
        "linear_num_key_heads": 48,
        "linear_key_head_dim": 128,
    },
    "extra": {
        "hidden_size": 2304,
        "intermediate_size": 159744,
        "num_hidden_layers": 16,
        "num_attention_heads": 24,
        "head_dim": 256,
        "linear_num_key_heads": 48,
        "linear_key_head_dim": 128,
    },
}

_BTGA_MICRO: dict[str, Any] = {
    "repo": SPROUT_HUB_REPO,
    "filename": "sprout-1.1-btga-bgdn/runs/micro-DBC-s1.pt.17799",
    "scale": "micro",
    "qk_silu": True,
    "qk_bilinear": True,
    "gdn_qk_bilinear": True,
}
_TGA_MICRO: dict[str, Any] = {
    "repo": SPROUT_HUB_REPO,
    "filename": "sprout-1.1-tga/runs/micro-DS-s1.pt.17799",
    "scale": "micro",
    "qk_silu": True,
    "qk_bilinear": False,
    "gdn_qk_bilinear": False,
}

SPROUT_VARIANTS: dict[str, dict[str, Any]] = {
    "stdlogits/sprout-1.1-btga-bgdn-micro": dict(_BTGA_MICRO),
    "stdlogits/sprout-1.1-btga-bgdn-nano": {
        "repo": SPROUT_HUB_REPO,
        "filename": "sprout-1.1-btga-bgdn/runs/nano-DBC-s1.pt.13352",
        "scale": "nano",
        "qk_silu": True,
        "qk_bilinear": True,
        "gdn_qk_bilinear": True,
    },
    "stdlogits/sprout-1.1-btga-bgdn-pico": {
        "repo": SPROUT_HUB_REPO,
        "filename": "sprout-1.1-btga-bgdn/runs/pico-DBC-s1.pt.8905",
        "scale": "pico",
        "qk_silu": True,
        "qk_bilinear": True,
        "gdn_qk_bilinear": True,
    },
    "stdlogits/sprout-1.1-tga-micro": dict(_TGA_MICRO),
}

CANONICAL_TOKENIZER = "EleutherAI/gpt-neox-20b"
CANONICAL_TOKENIZER_REVISION = "c292233c833e336628618a88a648727eb3dff0a7"
CHATML_START = "<|im_start|>"
CHATML_END = "<|im_end|>"
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>' + (next_role | default('self')) + '\n' }}"
    "{% endif %}"
)


class SproutConfig(PreTrainedConfig):
    """Hugging Face ``PreTrainedConfig`` for BAR-routed bTGA + bGDN/bKDA Sprout models."""

    model_type = "sprout"
    keys_to_ignore_at_inference = ["past_key_values"]

    @classmethod
    def from_scale(cls, scale: str, **kwargs: Any) -> SproutConfig:
        """Build a :class:`SproutConfig` from a named ``SPROUT_SCALES`` entry."""
        if scale not in SPROUT_SCALES:
            raise ValueError(
                f"Unknown Sprout scale {scale!r}; expected one of {sorted(SPROUT_SCALES)}"
            )
        params: dict[str, Any] = dict(SPROUT_SCALES[scale])
        params.update(kwargs)
        return cls(**params)

    def __init__(
        self,
        vocab_size: int = 50304,
        hidden_size: int = 1536,
        intermediate_size: int = 6656,
        num_hidden_layers: int = 16,
        num_attention_heads: int = 8,
        num_key_value_heads: int | None = None,
        head_dim: int = 256,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int | None = None,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_mixer: Literal["gdn", "kda"] = "gdn",
        kda_decay_lower_bound: float | None = None,
        kda_safe_gate: bool = False,
        routing_block_size: int = 4,
        qk_silu: bool = True,
        qk_bilinear: bool = True,
        gdn_qk_bilinear: bool = True,
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-6,
        hidden_act: str = "silu",
        tie_word_embeddings: bool = False,
        bos_token_id: int | None = None,
        eos_token_id: int = 0,
        pad_token_id: int | None = 0,
        layer_types: list[str] | None = None,
        dtype: str = "bfloat16",
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        if int(num_hidden_layers) < 1:
            raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")
        self.num_hidden_layers = int(num_hidden_layers)
        if num_attention_heads < 1:
            raise ValueError(f"num_attention_heads must be >= 1, got {num_attention_heads}")
        self.num_attention_heads = num_attention_heads
        resolved_kv_heads = (
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        )
        if resolved_kv_heads < 1 or num_attention_heads % resolved_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({resolved_kv_heads})"
            )
        self.num_key_value_heads = resolved_kv_heads
        if head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {head_dim}")
        self.head_dim = head_dim
        if linear_num_key_heads < 1:
            raise ValueError(f"linear_num_key_heads must be >= 1, got {linear_num_key_heads}")
        resolved_v_heads = (
            linear_num_key_heads if linear_num_value_heads is None else linear_num_value_heads
        )
        if resolved_v_heads < 1 or resolved_v_heads % linear_num_key_heads != 0:
            raise ValueError(
                f"linear_num_value_heads ({resolved_v_heads}) must be a positive multiple of "
                f"linear_num_key_heads ({linear_num_key_heads})"
            )
        if linear_key_head_dim < 1:
            raise ValueError(f"linear_key_head_dim must be >= 1, got {linear_key_head_dim}")
        resolved_v_dim = (
            linear_key_head_dim if linear_value_head_dim is None else linear_value_head_dim
        )
        if resolved_v_dim < 1:
            raise ValueError(f"linear_value_head_dim must be >= 1, got {resolved_v_dim}")
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = resolved_v_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = resolved_v_dim
        if int(linear_conv_kernel_dim) < 1:
            raise ValueError(
                f"linear_conv_kernel_dim must be >= 1, got {linear_conv_kernel_dim}"
            )
        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        if linear_mixer not in ("gdn", "kda"):
            raise ValueError(f"Unsupported linear_mixer {linear_mixer!r}; expected 'gdn' or 'kda'")
        _validate_lower_bound(
            kda_decay_lower_bound, safe_gate=kda_safe_gate, name="kda_decay_lower_bound"
        )
        self.linear_mixer: Literal["gdn", "kda"] = linear_mixer
        self.kda_decay_lower_bound = kda_decay_lower_bound
        self.kda_safe_gate = bool(kda_safe_gate and kda_decay_lower_bound is not None)
        if int(routing_block_size) < 1:
            raise ValueError(f"routing_block_size must be >= 1, got {routing_block_size}")
        self.routing_block_size = int(routing_block_size)
        self.qk_silu = qk_silu
        self.qk_bilinear = qk_bilinear
        self.gdn_qk_bilinear = gdn_qk_bilinear
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.hidden_act = hidden_act
        if layer_types is None:
            rbs = self.routing_block_size
            layer_types = [
                "full_attention" if (i + 1) % rbs == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            layer_types = list(layer_types)
            if len(layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(layer_types)}) must equal "
                    f"num_hidden_layers ({self.num_hidden_layers})"
                )
            valid_types = ("linear_attention", "full_attention")
            invalid = [lt for lt in layer_types if lt not in valid_types]
            if invalid:
                raise ValueError(
                    f"Invalid layer_types entries {invalid!r}; expected entries in {valid_types}"
                )
        self.layer_types = layer_types
        self.tie_word_embeddings = tie_word_embeddings
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        super().__init__(dtype=dtype, **kwargs)


@torch.compiler.disable()
def _is_all_ones_mask_2d(
    attention_mask: torch.Tensor,
    kv_len: int,
) -> bool:
    """Host check for all-ones 2D attention masks (hoisted outside compiled trunk)."""
    if is_functorch_or_forward_ad(attention_mask):
        return False
    return bool(attention_mask[:, :kv_len].bool().all().item())


_CE_CHUNK_TOKENS: int = 4096
_CE_CHUNK_ELEMENTS: int = 32 * 1024 * 1024  # ~128 MiB per FP32 chunk (~667 tokens at V=50304)


class _ChunkedShiftedCrossEntropyFn(torch.autograd.Function):
    """Exact shifted causal-LM cross-entropy chunked over tokens to bound FP32 peak memory.

    Avoids materializing full FP32 ``[B, T-1, V]`` logits and gradients while preserving exact
    work-dtype cross-entropy numerics and writing backward gradients directly into ``logits.dtype``.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        B, T, V = logits.shape
        w_dt = work_dtype(logits.dtype)
        logits_save = clone_if_inference(logits)
        labels_shift = clone_if_inference(
            labels[:, 1:].to(device=logits.device, dtype=torch.long)
        )
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        if B == 0 or T <= 1:
            total_valid = torch.zeros((), dtype=torch.long, device=logits.device)
            ctx.save_for_backward(logits_save, labels_shift, total_valid)
            return torch.full((), float("nan"), dtype=w_dt, device=logits.device)

        Tm1 = T - 1
        total_valid = (labels_shift != ignore_index).sum()
        t_chunk = min(Tm1, chunk_size)
        b_chunk = max(1, chunk_size // t_chunk)
        loss_sum = torch.zeros((), dtype=w_dt, device=logits.device)
        for b0 in range(0, B, b_chunk):
            b1 = min(B, b0 + b_chunk)
            for t0 in range(0, Tm1, t_chunk):
                t1 = min(Tm1, t0 + t_chunk)
                chunk_l = logits[b0:b1, t0:t1, :].to(w_dt).reshape(-1, V)
                chunk_y = labels_shift[b0:b1, t0:t1].reshape(-1)
                loss_sum = loss_sum + F.cross_entropy(
                    chunk_l, chunk_y, ignore_index=ignore_index, reduction="sum"
                )
        ctx.save_for_backward(logits_save, labels_shift, total_valid)
        return loss_sum / total_valid.to(w_dt)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_loss: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        logits, labels_shift, total_valid = ctx.saved_tensors
        B, T, V = logits.shape
        if B == 0 or T <= 1:
            return torch.zeros_like(logits), None, None, None

        w_dt = work_dtype(logits.dtype)
        ignore_index: int = ctx.ignore_index
        if torch.is_grad_enabled():
            loss_re = F.cross_entropy(
                logits[:, :-1, :].to(w_dt).reshape(-1, V),
                labels_shift.reshape(-1),
                ignore_index=ignore_index,
            )
            (g_logits,) = torch.autograd.grad(loss_re, logits, grad_loss, create_graph=True)
            return g_logits, None, None, None

        chunk_size: int = ctx.chunk_size
        Tm1 = T - 1
        grad_logits = torch.empty_like(logits)
        grad_logits[:, -1, :].zero_()

        zero = torch.zeros((), dtype=w_dt, device=logits.device)
        safe_inv = torch.where(
            total_valid > 0,
            grad_loss.to(w_dt) / total_valid.clamp_min(1).to(w_dt),
            zero,
        )
        t_chunk = min(Tm1, chunk_size)
        b_chunk = max(1, chunk_size // t_chunk)
        for b0 in range(0, B, b_chunk):
            b1 = min(B, b0 + b_chunk)
            for t0 in range(0, Tm1, t_chunk):
                t1 = min(Tm1, t0 + t_chunk)
                chunk_l = logits[b0:b1, t0:t1, :].to(w_dt).reshape(-1, V)
                chunk_y = labels_shift[b0:b1, t0:t1].reshape(-1)
                valid = chunk_y != ignore_index
                probs = F.softmax(chunk_l, dim=-1)
                del chunk_l
                safe_y = chunk_y.masked_fill(~valid, 0)
                probs.scatter_add_(
                    -1, safe_y.unsqueeze(-1), (-valid.to(w_dt)).unsqueeze(-1)
                )
                row_scale = torch.where(valid, safe_inv, zero)
                probs.mul_(row_scale.unsqueeze(-1))
                grad_logits[b0:b1, t0:t1, :] = probs.view(b1 - b0, t1 - t0, V).to(logits.dtype)
        return grad_logits, None, None, None


def _chunked_shifted_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = _CE_CHUNK_TOKENS,
) -> torch.Tensor:
    B, T, V = logits.shape
    w_dt = work_dtype(logits.dtype)
    eff_chunk = max(1, min(chunk_size, _CE_CHUNK_ELEMENTS // max(1, V)))
    if is_functorch_or_forward_ad(logits, labels):
        if B == 0 or T <= 1:
            return torch.full((), float("nan"), dtype=w_dt, device=logits.device)
        return F.cross_entropy(
            logits[:, :-1, :].to(w_dt).reshape(-1, V),
            labels[:, 1:].to(device=logits.device, dtype=torch.long).reshape(-1),
            ignore_index=ignore_index,
        )
    if B > 0 and T > 1 and B * (T - 1) <= eff_chunk:
        logits_s = logits[:, :-1, :]
        if logits_s.dtype != w_dt:
            logits_s = logits_s.to(w_dt)
        return F.cross_entropy(
            logits_s.reshape(-1, V),
            labels[:, 1:].to(device=logits.device, dtype=torch.long).reshape(-1),
            ignore_index=ignore_index,
        )
    return cast(
        torch.Tensor,
        _ChunkedShiftedCrossEntropyFn.apply(logits, labels, ignore_index, eff_chunk),
    )


class SproutCache:
    """Lightweight hybrid decoding cache (KV + GDN conv/recurrent states) supporting prefix sweeps.

    Pre-allocates and geometrically doubles per-layer KV buffers so incremental decoding writes
    in-place (amortized O(1) per token instead of O(T^2) ``torch.cat`` copies) while exposing
    exact active-length views via ``key_cache`` / ``value_cache``.
    """

    is_compileable: bool = False
    _INITIAL_CAPACITY: int = 256

    def __init__(
        self, num_layers: int, readonly: bool = False, initial_capacity: int = _INITIAL_CAPACITY
    ) -> None:
        if initial_capacity < 1:
            raise ValueError(f"initial_capacity must be >= 1, got {initial_capacity}")
        self.key_cache: list[torch.Tensor | None] = [None] * num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * num_layers
        self._k_bufs: list[torch.Tensor | None] = [None] * num_layers
        self._v_bufs: list[torch.Tensor | None] = [None] * num_layers
        self._layer_lens: list[int] = [0] * num_layers
        self._initial_capacity: int = int(initial_capacity)
        self.conv_states: list[torch.Tensor | None] = [None] * num_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * num_layers
        self.has_previous_state: bool = False
        self.readonly: bool = readonly
        self._seen: int = 0

    def _readonly_view(self) -> SproutCache:
        view = SproutCache(
            len(self.key_cache), readonly=True, initial_capacity=self._initial_capacity
        )
        view.key_cache = list(self.key_cache)
        view.value_cache = list(self.value_cache)
        view.conv_states = list(self.conv_states)
        view.recurrent_states = list(self.recurrent_states)
        view._layer_lens = list(self._layer_lens)
        view.has_previous_state = self.has_previous_state
        view._seen = self._seen
        return view

    def _is_owned_view(self, idx: int) -> bool:
        kc = self.key_cache[idx]
        vc = self.value_cache[idx]
        k_buf = self._k_bufs[idx]
        v_buf = self._v_bufs[idx]
        if kc is None or vc is None or k_buf is None or v_buf is None:
            return False
        prev = self._layer_lens[idx]
        return (
            kc.shape[-2] == prev
            and vc.shape[-2] == prev
            and kc.shape[:-2] == k_buf.shape[:-2]
            and vc.shape[:-2] == v_buf.shape[:-2]
            and kc.untyped_storage().data_ptr() == k_buf.untyped_storage().data_ptr()
            and vc.untyped_storage().data_ptr() == v_buf.untyped_storage().data_ptr()
        )

    def _sync_layer(self, idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        """Reconcile private backing buffers with callers that assign ``key_cache``/``value_cache`` directly."""
        kc = self.key_cache[idx]
        vc = self.value_cache[idx]
        if kc is None or vc is None:
            self._k_bufs[idx] = None
            self._v_bufs[idx] = None
            self._layer_lens[idx] = 0
            return None, None, 0
        if self._is_owned_view(idx):
            return self._k_bufs[idx], self._v_bufs[idx], self._layer_lens[idx]
        self._k_bufs[idx] = None
        self._v_bufs[idx] = None
        self._layer_lens[idx] = int(kc.shape[-2])
        return None, None, int(kc.shape[-2])

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._seen > 0:
            return self._seen
        if 0 <= layer_idx < len(self.key_cache):
            kc = self.key_cache[layer_idx]
            if kc is not None and kc.shape[-2] > 0:
                return int(kc.shape[-2])
            if self._layer_lens[layer_idx] > 0:
                return self._layer_lens[layer_idx]
        return max((int(k.shape[-2]) for k in self.key_cache if k is not None), default=0)

    def crop(self, max_length: int) -> None:
        """Crop cached KV views to ``max_length`` (negative values remove from the end).

        For hybrid caches with active GDN states, ``crop(0)`` resets all GDN conv and recurrent
        states cleanly; non-zero crops raise ``ValueError`` because recurrent states cannot be
        rewound without recomputing from the prefix.
        """
        if self.readonly:
            raise RuntimeError("Cannot modify a read-only SproutCache")
        cur_len = self.get_seq_length()
        if max_length < 0:
            max_length = max(0, cur_len + max_length)
        if max_length == 0:
            self.conv_states = [None] * len(self.conv_states)
            self.recurrent_states = [None] * len(self.recurrent_states)
            self.has_previous_state = False
            self._seen = 0
            for idx in range(len(self._k_bufs)):
                self._layer_lens[idx] = 0
                self.key_cache[idx] = None
                self.value_cache[idx] = None
                self._k_bufs[idx] = None
                self._v_bufs[idx] = None
            return
        if max_length >= cur_len:
            return
        has_gdn = any(s is not None for s in self.conv_states) or any(
            s is not None for s in self.recurrent_states
        )
        if has_gdn:
            raise ValueError(
                "Cannot crop a hybrid SproutCache with active linear-attention states to a non-zero "
                f"length ({max_length} < {cur_len}); only crop(0) is exact."
            )
        if self._seen > max_length:
            self._seen = max_length
        for idx in range(len(self._k_bufs)):
            k_buf, v_buf, cur_i = self._sync_layer(idx)
            if cur_i > max_length:
                self._layer_lens[idx] = max_length
                if k_buf is not None and v_buf is not None:
                    self.key_cache[idx] = k_buf[..., :max_length, :]
                    self.value_cache[idx] = v_buf[..., :max_length, :]
                else:
                    kc = self.key_cache[idx]
                    vc = self.value_cache[idx]
                    if kc is not None and vc is not None:
                        self.key_cache[idx] = kc[..., :max_length, :]
                        self.value_cache[idx] = vc[..., :max_length, :]

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.readonly:
            prev_k = self.key_cache[layer_idx]
            prev_v = self.value_cache[layer_idx]
            if prev_k is None or prev_v is None or prev_k.shape[-2] == 0:
                return key_states, value_states
            return (
                torch.cat((prev_k, key_states), dim=-2),
                torch.cat((prev_v, value_states), dim=-2),
            )

        if torch.is_grad_enabled():
            prev_k = self.key_cache[layer_idx]
            prev_v = self.value_cache[layer_idx]
            if (
                key_states.requires_grad
                or value_states.requires_grad
                or (prev_k is not None and prev_k.requires_grad)
                or (prev_v is not None and prev_v.requires_grad)
            ):
                if prev_k is None or prev_v is None or prev_k.shape[-2] == 0:
                    new_k, new_v = key_states, value_states
                else:
                    new_k = torch.cat((prev_k, key_states), dim=-2)
                    new_v = torch.cat((prev_v, value_states), dim=-2)
                self._k_bufs[layer_idx] = None
                self._v_bufs[layer_idx] = None
                self._layer_lens[layer_idx] = int(new_k.shape[-2])
                self.key_cache[layer_idx] = new_k
                self.value_cache[layer_idx] = new_v
                return new_k, new_v

        k_buf, v_buf, prev = self._sync_layer(layer_idx)
        ext_k = self.key_cache[layer_idx] if (k_buf is None and prev > 0) else None
        ext_v = self.value_cache[layer_idx] if (v_buf is None and prev > 0) else None
        t_new = key_states.shape[-2]
        end = prev + t_new

        if k_buf is None or v_buf is None:
            cap = max(end, self._initial_capacity)
            k_buf = torch.empty(
                (*key_states.shape[:-2], cap, key_states.shape[-1]),
                dtype=key_states.dtype,
                device=key_states.device,
            )
            v_buf = torch.empty(
                (*value_states.shape[:-2], cap, value_states.shape[-1]),
                dtype=value_states.dtype,
                device=value_states.device,
            )
            if ext_k is not None and ext_v is not None:
                k_buf[..., :prev, :].copy_(ext_k)
                v_buf[..., :prev, :].copy_(ext_v)
            self._k_bufs[layer_idx] = k_buf
            self._v_bufs[layer_idx] = v_buf
        elif (
            end > k_buf.shape[-2]
            or k_buf.shape[:-2] != key_states.shape[:-2]
            or k_buf.dtype != key_states.dtype
            or k_buf.device != key_states.device
            or (k_buf.is_inference() and not torch.is_inference_mode_enabled())
            or (v_buf.is_inference() and not torch.is_inference_mode_enabled())
        ):
            cap = k_buf.shape[-2]
            while cap < end:
                cap *= 2
            new_k = torch.empty(
                (*key_states.shape[:-2], cap, key_states.shape[-1]),
                dtype=key_states.dtype,
                device=key_states.device,
            )
            new_v = torch.empty(
                (*value_states.shape[:-2], cap, value_states.shape[-1]),
                dtype=value_states.dtype,
                device=value_states.device,
            )
            if prev > 0:
                new_k[..., :prev, :].copy_(k_buf[..., :prev, :])
                new_v[..., :prev, :].copy_(v_buf[..., :prev, :])
            k_buf, v_buf = new_k, new_v
            self._k_bufs[layer_idx] = k_buf
            self._v_bufs[layer_idx] = v_buf

        k_buf[..., prev:end, :] = key_states
        v_buf[..., prev:end, :] = value_states
        self._layer_lens[layer_idx] = end
        k_view = k_buf[..., :end, :]
        v_view = v_buf[..., :end, :]
        self.key_cache[layer_idx] = k_view
        self.value_cache[layer_idx] = v_view
        return k_view, v_view

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat and interleave cached KV, conv, and recurrent states along batch dim 0."""
        if self.readonly:
            raise RuntimeError("Cannot modify a read-only SproutCache")
        if repeats == 1:
            return
        for idx in range(len(self.key_cache)):
            kc = self.key_cache[idx]
            vc = self.value_cache[idx]
            if kc is not None and vc is not None:
                self.key_cache[idx] = kc.repeat_interleave(repeats, dim=0)
                self.value_cache[idx] = vc.repeat_interleave(repeats, dim=0)
                self._k_bufs[idx] = None
                self._v_bufs[idx] = None
            cs = self.conv_states[idx]
            if cs is not None:
                self.conv_states[idx] = cs.repeat_interleave(repeats, dim=0).contiguous()
            rs = self.recurrent_states[idx]
            if rs is not None:
                self.recurrent_states[idx] = rs.repeat_interleave(repeats, dim=0).contiguous()

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Select batch indices across cached KV, conv, and recurrent states (for beam search)."""
        if self.readonly:
            raise RuntimeError("Cannot modify a read-only SproutCache")
        for idx in range(len(self.key_cache)):
            kc = self.key_cache[idx]
            vc = self.value_cache[idx]
            if kc is not None and vc is not None:
                dev_idx = indices.to(device=kc.device)
                self.key_cache[idx] = kc.index_select(0, dev_idx)
                self.value_cache[idx] = vc.index_select(0, dev_idx)
                self._k_bufs[idx] = None
                self._v_bufs[idx] = None
            cs = self.conv_states[idx]
            if cs is not None:
                self.conv_states[idx] = cs.index_select(
                    0, indices.to(device=cs.device)
                ).contiguous()
            rs = self.recurrent_states[idx]
            if rs is not None:
                self.recurrent_states[idx] = rs.index_select(
                    0, indices.to(device=rs.device)
                ).contiguous()

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        """Reorder cached states in-place for beam search."""
        self.batch_select_indices(beam_idx)


class SproutAttention(nn.Module):
    """Causal NoPE (Bilinear) Triply Gated Attention (TGA / bTGA) with HF state-dict keys."""

    def __init__(self, config: SproutConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        self.qk_silu = bool(config.qk_silu)
        hq = self.num_heads * self.head_dim
        hk = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, hq, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, hk, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, hk, bias=False)
        self.attn_gate = nn.Linear(config.hidden_size, hq, bias=False)
        self.o_proj = nn.Linear(hq, config.hidden_size, bias=False)
        self.q_norm = HeadRMSNorm(self.num_heads, self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps, elementwise_affine=False)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_dim).unsqueeze(0).expand(self.num_heads, -1, -1).clone()
            )
            if config.qk_bilinear
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        output_attentions: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del kwargs
        B, T, _ = hidden_states.shape
        w_dt = work_dtype(hidden_states.dtype)
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
        gate = self.attn_gate(hidden_states)

        attn_dt = v.dtype
        with _disable_autocast(hidden_states.device):
            if self.qk_silu:
                q_w = F.silu(q.to(w_dt))
                k_w = F.silu(k.to(w_dt))
            else:
                q_w = q.to(w_dt)
                k_w = k.to(w_dt)
            q_w = self.q_norm(q_w)
            k_w = self.k_norm(k_w)
            q_w = q_w.transpose(1, 2)
            if self.qk_bilinear is not None:
                q_w = torch.matmul(q_w, self.qk_bilinear.to(w_dt))
        q = q_w.to(attn_dt)
        k = k_w.transpose(1, 2).to(attn_dt)
        v = v.transpose(1, 2)  # [B, H, T, hd]
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
            if torch.is_grad_enabled() and q.requires_grad:
                if not k.requires_grad:
                    k = k.clone()
                if not v.requires_grad:
                    v = v.clone()
        kv_len = k.shape[2]
        gqa = self.num_key_value_groups > 1

        attn_impl = str(getattr(self.config, "_attn_implementation", "") or "")
        need_weights = (
            output_attentions
            or attn_impl.startswith("eager")
            or is_functorch_or_forward_ad(q, k, v)
        )
        if not need_weights:
            if attention_mask is not None:
                m = attention_mask[:, :, :, :kv_len]
                if m.is_floating_point() and m.dtype != q.dtype:
                    m = m.to(q.dtype)
                o = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=m, scale=self.scaling, enable_gqa=gqa
                )
                o = torch.nan_to_num(o, nan=0.0)
            elif past_key_values is None or T == kv_len:
                o = F.scaled_dot_product_attention(
                    q, k, v, is_causal=(T > 1), scale=self.scaling, enable_gqa=gqa
                )
            elif T == 1:
                o = F.scaled_dot_product_attention(
                    q, k, v, is_causal=False, scale=self.scaling, enable_gqa=gqa
                )
            else:
                q_pos = torch.arange(kv_len - T, kv_len, device=q.device)[:, None]
                k_pos = torch.arange(kv_len, device=q.device)[None]
                o = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=(k_pos <= q_pos), scale=self.scaling, enable_gqa=gqa
                )
            attn_weights: torch.Tensor | None = None
        else:
            with _disable_autocast(q.device):
                if gqa:
                    k = k.repeat_interleave(self.num_key_value_groups, dim=1)
                    v = v.repeat_interleave(self.num_key_value_groups, dim=1)
                scores = torch.matmul(q.to(w_dt), k.to(w_dt).transpose(2, 3)) * self.scaling
                if attention_mask is not None:
                    m = attention_mask[:, :, :, :kv_len]
                    scores = (
                        scores.masked_fill(~m, float("-inf"))
                        if m.dtype == torch.bool
                        else scores + m.to(w_dt)
                    )
                elif T > 1:
                    q_pos = torch.arange(kv_len - T, kv_len, device=scores.device)[:, None]
                    k_pos = torch.arange(kv_len, device=scores.device)[None]
                    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
                valid_row = torch.isfinite(scores).any(dim=-1, keepdim=True)
                safe_scores = torch.where(valid_row, scores, torch.zeros_like(scores))
                w = torch.where(
                    valid_row, torch.softmax(safe_scores, dim=-1), torch.zeros_like(scores)
                )
                o = torch.matmul(w, v.to(w_dt)).to(attn_dt)
                attn_weights = w.to(attn_dt) if output_attentions else None

        o = o.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        o = o * torch.sigmoid(gate.to(w_dt)).to(o.dtype)
        return self.o_proj(o), attn_weights


class SproutGatedDeltaNet(nn.Module):
    """(Bilinear) Gated DeltaNet with negative eigenvalues and HF state-dict keys."""

    def __init__(self, config: SproutConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.allow_neg_eigval = True
        self.activation = "silu"
        self.gate_act = "sigmoid"

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.o_norm = RMSNorm(self.head_v_dim, config.rms_norm_eps)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_k_dim).unsqueeze(0).expand(self.num_k_heads, -1, -1).clone()
            )
            if config.gdn_qk_bilinear
            else None
        )
        init_gdn_decay_parameters(self.A_log, self.dt_bias)

    def _conv1d_stateful(
        self,
        seq: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        *,
        update_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        K = self.conv_kernel_size
        xt = seq.transpose(1, 2)
        if K > 1:
            if conv_state is not None:
                hist = conv_state[:, :, -(K - 1) :].to(xt.dtype)
                combined = torch.cat((hist, xt), dim=-1)
            else:
                combined = F.pad(xt, (K - 1, 0))
        else:
            combined = xt
        out = self.conv1d(combined).transpose(1, 2)
        new_state: torch.Tensor | None = None
        if update_state:
            if combined.shape[-1] >= K:
                new_state = combined[:, :, -K:].contiguous()
            else:
                new_state = F.pad(combined, (K - combined.shape[-1], 0)).contiguous()
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        return out, new_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        B, T, _ = hidden_states.shape
        x = hidden_states
        if T == 0:
            return self.o_proj(x.new_empty((B, 0, self.value_dim)))
        w_dt = work_dtype(x.dtype)
        mask_2d: torch.Tensor | None = None
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] >= T:
            mask_2d = attention_mask[:, -T:].bool()
            x = x.masked_fill(~mask_2d.unsqueeze(-1), 0.0)

        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        use_cache = past_key_values is not None
        write_cache = use_cache and not past_key_values.readonly
        prev_conv = past_key_values.conv_states[self.layer_idx] if use_cache else None
        prev_state = past_key_values.recurrent_states[self.layer_idx] if use_cache else None
        new_conv: torch.Tensor | None = None
        use_conv_module = not _can_fuse_conv1d(self.conv1d)

        if not use_conv_module and mask_2d is None and prev_conv is None and x.device.type == "cuda":
            q, k, v = fused_qkv_conv_silu_l2norm(
                qkv,
                self.conv1d.weight,
                n_heads=self.num_k_heads,
                head_dim=self.head_k_dim,
                n_v_heads=self.num_v_heads,
                v_head_dim=self.head_v_dim,
                eps=self.config.rms_norm_eps,
            )
            if write_cache:
                K = self.conv_kernel_size
                if T >= K:
                    new_conv = qkv[:, -K:, :].transpose(1, 2).contiguous()
                else:
                    new_conv = F.pad(qkv.transpose(1, 2), (K - T, 0)).contiguous()
                if not torch.is_grad_enabled():
                    new_conv = new_conv.detach()
        else:
            if mask_2d is None:
                if use_conv_module:
                    qkv_conv, new_conv = self._conv1d_stateful(
                        qkv, conv_state=prev_conv, update_state=write_cache
                    )
                else:
                    qkv_conv, new_conv = causal_depthwise_conv_stateful(
                        qkv,
                        self.conv1d.weight,
                        conv_state=prev_conv,
                        update_state=write_cache,
                        contiguous=False,
                    )
            elif T == 1:
                if use_conv_module:
                    qkv_conv, new_conv = self._conv1d_stateful(
                        qkv, conv_state=prev_conv, update_state=write_cache
                    )
                else:
                    qkv_conv, new_conv = causal_depthwise_conv_stateful(
                        qkv,
                        self.conv1d.weight,
                        conv_state=prev_conv,
                        update_state=write_cache,
                        contiguous=False,
                    )
                qkv_conv = qkv_conv.masked_fill(~mask_2d.unsqueeze(-1), 0.0)
                if write_cache and new_conv is not None:
                    fallback_conv = (
                        torch.zeros_like(new_conv)
                        if prev_conv is None
                        else prev_conv.to(new_conv.dtype)
                    )
                    new_conv = torch.where(mask_2d[:, :, None], new_conv, fallback_conv)
            else:
                K = self.conv_kernel_size
                C = self.conv_dim
                comp = qkv.new_zeros((B, K + T + 1, C))
                if prev_conv is not None:
                    comp[:, :K, :] = prev_conv.transpose(1, 2).to(qkv.dtype)
                valid_pos = mask_2d.long().cumsum(dim=1)
                dst_idx = torch.where(mask_2d, (K - 1) + valid_pos, K + T)
                comp = comp.scatter(1, dst_idx.unsqueeze(-1).expand(-1, -1, C), qkv)
                if use_conv_module:
                    comp_conv, _ = self._conv1d_stateful(
                        comp[:, K : K + T, :],
                        conv_state=comp[:, :K, :].transpose(1, 2),
                        update_state=False,
                    )
                else:
                    comp_conv, _ = causal_depthwise_conv_stateful(
                        comp[:, K : K + T, :],
                        self.conv1d.weight,
                        conv_state=comp[:, :K, :].transpose(1, 2),
                        update_state=False,
                        contiguous=False,
                    )
                src_idx = (valid_pos - 1).clamp_min(0)
                qkv_conv = comp_conv.gather(1, src_idx.unsqueeze(-1).expand(-1, -1, C))
                qkv_conv = qkv_conv.masked_fill(~mask_2d.unsqueeze(-1), 0.0)
                if write_cache:
                    state_idx = valid_pos[:, -1:] + torch.arange(K, device=x.device)[None, :]
                    new_conv = (
                        comp.gather(1, state_idx.unsqueeze(-1).expand(-1, -1, C))
                        .transpose(1, 2)
                        .contiguous()
                    )
                    if not torch.is_grad_enabled():
                        new_conv = new_conv.detach()
            qkv_act = F.silu(qkv_conv.to(w_dt))
            qk_act, v_raw = qkv_act.split((2 * self.key_dim, self.value_dim), dim=-1)
            qk_norm = l2norm(
                qk_act.view(B, T, 2 * self.num_k_heads, self.head_k_dim),
                self.config.rms_norm_eps,
            )
            q, k = qk_norm.to(x.dtype).split((self.num_k_heads, self.num_k_heads), dim=2)
            v = v_raw.to(x.dtype).view(B, T, self.num_v_heads, self.head_v_dim)

        raw_a = self.a_proj(x)
        raw_b = self.b_proj(x)
        g_logits = self.g_proj(x).view(B, T, self.num_v_heads, self.head_v_dim)
        defer_gates_to_fla = (
            mask_2d is None
            and x.dtype != torch.float64
            and should_use_fla_gdn(x.device, T, self.head_k_dim)
        )
        if self.qk_bilinear is not None:
            with _disable_autocast(q.device):
                if defer_gates_to_fla:
                    q_h = (
                        torch.matmul(q.to(w_dt).transpose(1, 2), self.qk_bilinear.to(w_dt))
                        .transpose(1, 2)
                        .to(dtype=q.dtype, memory_format=torch.contiguous_format)
                        .transpose(1, 2)
                    )
                else:
                    q_h = torch.matmul(
                        q.to(w_dt).transpose(1, 2), self.qk_bilinear.to(w_dt)
                    ).to(q.dtype)
        else:
            q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        decay_h: torch.Tensor | None
        beta_h: torch.Tensor | None
        if defer_gates_to_fla:
            decay_h = None
            beta_h = None
        else:
            decay = gdn_decay(raw_a, self.A_log, self.dt_bias)
            beta = 2.0 * torch.sigmoid(raw_b.to(w_dt))
            if mask_2d is not None:
                inv_mask = ~mask_2d.unsqueeze(-1)
                decay = decay.masked_fill(inv_mask, 0.0)
                beta = beta.masked_fill(inv_mask, 0.0)
            decay_h = decay.transpose(1, 2)
            beta_h = beta.transpose(1, 2)

        out, new_state = gdn_recurrence(
            q_h,
            k_h,
            v_h,
            None,
            beta_h,
            scale=self.head_k_dim**-0.5,
            decay_h=decay_h,
            b_logits=raw_b if defer_gates_to_fla else None,
            raw_decay=raw_a if defer_gates_to_fla else None,
            A_log=self.A_log if defer_gates_to_fla else None,
            dt_bias=self.dt_bias if defer_gates_to_fla else None,
            initial_state=prev_state,
            output_final_state=write_cache,
            inplace_state=(write_cache and T == 1 and not torch.is_grad_enabled()),
        )

        if write_cache and past_key_values is not None:
            past_key_values.conv_states[self.layer_idx] = new_conv
            past_key_values.recurrent_states[self.layer_idx] = (
                new_state if (new_state is None or torch.is_grad_enabled()) else new_state.detach()
            )

        mixed = self.o_norm(out) * torch.sigmoid(g_logits.to(w_dt)).to(out.dtype)
        return self.o_proj(mixed.reshape(B, T, self.value_dim))


class SproutKimiDeltaAttention(nn.Module):
    """(Bilinear) Kimi Delta Attention with full-rank ``f_proj``, negative eigenvalues, and HF keys."""

    def __init__(self, config: SproutConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.gate_dim = self.num_v_heads * self.head_k_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.allow_neg_eigval = True
        self.activation = "silu"
        self.gate_act = "sigmoid"
        self.decay_lower_bound = config.kda_decay_lower_bound
        self.safe_gate = bool(config.kda_safe_gate and config.kda_decay_lower_bound is not None)

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.f_proj = nn.Linear(self.hidden_size, self.gate_dim, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.gate_dim, dtype=torch.float32))
        self.o_norm = RMSNorm(self.head_v_dim, config.rms_norm_eps)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_k_dim).unsqueeze(0).expand(self.num_k_heads, -1, -1).clone()
            )
            if config.gdn_qk_bilinear
            else None
        )
        init_kda_decay_parameters(self.A_log, self.dt_bias, safe_gate=self.safe_gate)

    def _conv1d_stateful(
        self,
        seq: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        *,
        update_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        K = self.conv_kernel_size
        xt = seq.transpose(1, 2)
        if K > 1:
            if conv_state is not None:
                hist = conv_state[:, :, -(K - 1) :].to(xt.dtype)
                combined = torch.cat((hist, xt), dim=-1)
            else:
                combined = F.pad(xt, (K - 1, 0))
        else:
            combined = xt
        out = self.conv1d(combined).transpose(1, 2)
        new_state: torch.Tensor | None = None
        if update_state:
            if combined.shape[-1] >= K:
                new_state = combined[:, :, -K:].contiguous()
            else:
                new_state = F.pad(combined, (K - combined.shape[-1], 0)).contiguous()
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        return out, new_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        B, T, _ = hidden_states.shape
        x = hidden_states
        if T == 0:
            return self.o_proj(x.new_empty((B, 0, self.value_dim)))
        w_dt = work_dtype(x.dtype)
        mask_2d: torch.Tensor | None = None
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] >= T:
            mask_2d = attention_mask[:, -T:].bool()
            x = x.masked_fill(~mask_2d.unsqueeze(-1), 0.0)

        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        use_cache = past_key_values is not None
        write_cache = use_cache and not past_key_values.readonly
        prev_conv = past_key_values.conv_states[self.layer_idx] if use_cache else None
        prev_state = past_key_values.recurrent_states[self.layer_idx] if use_cache else None
        new_conv: torch.Tensor | None = None
        use_conv_module = not _can_fuse_conv1d(self.conv1d)

        if not use_conv_module and mask_2d is None and prev_conv is None and x.device.type == "cuda":
            q, k, v = fused_qkv_conv_silu_l2norm(
                qkv,
                self.conv1d.weight,
                n_heads=self.num_k_heads,
                head_dim=self.head_k_dim,
                n_v_heads=self.num_v_heads,
                v_head_dim=self.head_v_dim,
                eps=self.config.rms_norm_eps,
            )
            if write_cache:
                K = self.conv_kernel_size
                if T >= K:
                    new_conv = qkv[:, -K:, :].transpose(1, 2).contiguous()
                else:
                    new_conv = F.pad(qkv.transpose(1, 2), (K - T, 0)).contiguous()
                if not torch.is_grad_enabled():
                    new_conv = new_conv.detach()
        else:
            if mask_2d is None:
                if use_conv_module:
                    qkv_conv, new_conv = self._conv1d_stateful(
                        qkv, conv_state=prev_conv, update_state=write_cache
                    )
                else:
                    qkv_conv, new_conv = causal_depthwise_conv_stateful(
                        qkv,
                        self.conv1d.weight,
                        conv_state=prev_conv,
                        update_state=write_cache,
                        contiguous=False,
                    )
            elif T == 1:
                if use_conv_module:
                    qkv_conv, new_conv = self._conv1d_stateful(
                        qkv, conv_state=prev_conv, update_state=write_cache
                    )
                else:
                    qkv_conv, new_conv = causal_depthwise_conv_stateful(
                        qkv,
                        self.conv1d.weight,
                        conv_state=prev_conv,
                        update_state=write_cache,
                        contiguous=False,
                    )
                qkv_conv = qkv_conv.masked_fill(~mask_2d.unsqueeze(-1), 0.0)
                if write_cache and new_conv is not None:
                    fallback_conv = (
                        torch.zeros_like(new_conv)
                        if prev_conv is None
                        else prev_conv.to(new_conv.dtype)
                    )
                    new_conv = torch.where(mask_2d[:, :, None], new_conv, fallback_conv)
            else:
                K = self.conv_kernel_size
                C = self.conv_dim
                comp = qkv.new_zeros((B, K + T + 1, C))
                if prev_conv is not None:
                    comp[:, :K, :] = prev_conv.transpose(1, 2).to(qkv.dtype)
                valid_pos = mask_2d.long().cumsum(dim=1)
                dst_idx = torch.where(mask_2d, (K - 1) + valid_pos, K + T)
                comp = comp.scatter(1, dst_idx.unsqueeze(-1).expand(-1, -1, C), qkv)
                if use_conv_module:
                    comp_conv, _ = self._conv1d_stateful(
                        comp[:, K : K + T, :],
                        conv_state=comp[:, :K, :].transpose(1, 2),
                        update_state=False,
                    )
                else:
                    comp_conv, _ = causal_depthwise_conv_stateful(
                        comp[:, K : K + T, :],
                        self.conv1d.weight,
                        conv_state=comp[:, :K, :].transpose(1, 2),
                        update_state=False,
                        contiguous=False,
                    )
                src_idx = (valid_pos - 1).clamp_min(0)
                qkv_conv = comp_conv.gather(1, src_idx.unsqueeze(-1).expand(-1, -1, C))
                qkv_conv = qkv_conv.masked_fill(~mask_2d.unsqueeze(-1), 0.0)
                if write_cache:
                    state_idx = valid_pos[:, -1:] + torch.arange(K, device=x.device)[None, :]
                    new_conv = (
                        comp.gather(1, state_idx.unsqueeze(-1).expand(-1, -1, C))
                        .transpose(1, 2)
                        .contiguous()
                    )
                    if not torch.is_grad_enabled():
                        new_conv = new_conv.detach()
            qkv_act = F.silu(qkv_conv.to(w_dt))
            qk_act, v_raw = qkv_act.split((2 * self.key_dim, self.value_dim), dim=-1)
            qk_norm = l2norm(
                qk_act.view(B, T, 2 * self.num_k_heads, self.head_k_dim),
                self.config.rms_norm_eps,
            )
            q, k = qk_norm.to(x.dtype).split((self.num_k_heads, self.num_k_heads), dim=2)
            v = v_raw.to(x.dtype).view(B, T, self.num_v_heads, self.head_v_dim)

        raw_f = self.f_proj(x).view(B, T, self.num_v_heads, self.head_k_dim)
        raw_b = self.b_proj(x)
        g_logits = self.g_proj(x).view(B, T, self.num_v_heads, self.head_v_dim)
        defer_gates_to_fla = (
            mask_2d is None
            and x.dtype != torch.float64
            and should_use_fla_kda(x.device, T, self.head_k_dim)
        )
        if self.qk_bilinear is not None:
            with _disable_autocast(q.device):
                if defer_gates_to_fla:
                    q_h = (
                        torch.matmul(q.to(w_dt).transpose(1, 2), self.qk_bilinear.to(w_dt))
                        .transpose(1, 2)
                        .to(dtype=q.dtype, memory_format=torch.contiguous_format)
                        .transpose(1, 2)
                    )
                else:
                    q_h = torch.matmul(
                        q.to(w_dt).transpose(1, 2), self.qk_bilinear.to(w_dt)
                    ).to(q.dtype)
        else:
            q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        decay_h: torch.Tensor | None
        beta_h: torch.Tensor | None
        if defer_gates_to_fla:
            decay_h = None
            beta_h = None
        else:
            decay = kda_decay(
                raw_f, self.A_log, self.dt_bias, lower_bound=self.decay_lower_bound
            )
            beta = 2.0 * torch.sigmoid(raw_b.to(w_dt))
            if mask_2d is not None:
                inv_mask = ~mask_2d
                decay = decay.masked_fill(inv_mask[:, :, None, None], 0.0)
                beta = beta.masked_fill(inv_mask[:, :, None], 0.0)
            decay_h = decay.transpose(1, 2)
            beta_h = beta.transpose(1, 2)

        out, new_state = kda_recurrence(
            q_h,
            k_h,
            v_h,
            None,
            beta_h,
            scale=self.head_k_dim**-0.5,
            decay_h=decay_h,
            b_logits=raw_b if defer_gates_to_fla else None,
            raw_decay=raw_f if defer_gates_to_fla else None,
            A_log=self.A_log if defer_gates_to_fla else None,
            dt_bias=self.dt_bias if defer_gates_to_fla else None,
            lower_bound=self.decay_lower_bound,
            safe_gate=self.safe_gate,
            initial_state=prev_state,
            output_final_state=write_cache,
            inplace_state=(write_cache and T == 1 and not torch.is_grad_enabled()),
        )

        if write_cache and past_key_values is not None:
            past_key_values.conv_states[self.layer_idx] = new_conv
            past_key_values.recurrent_states[self.layer_idx] = (
                new_state if (new_state is None or torch.is_grad_enabled()) else new_state.detach()
            )

        mixed = self.o_norm(out) * torch.sigmoid(g_logits.to(w_dt)).to(out.dtype)
        return self.o_proj(mixed.reshape(B, T, self.value_dim))


class SproutDecoderLayer(nn.Module):
    """One BAR-routed Sprout decoder layer."""

    def __init__(self, config: SproutConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.routing_block_size = config.routing_block_size
        self.branch_scale = math.sqrt(2.0 / config.num_hidden_layers)
        self.opens = (layer_idx % config.routing_block_size) == 0
        cell = layer_idx // config.routing_block_size
        attn_sources = (
            None
            if layer_idx == 0
            else (2 if cell == 0 else (1 + cell if self.opens else 2 + cell))
        )
        mlp_sources = 2 if cell == 0 else 2 + cell
        self.attn_router: BlockRouter | None = (
            None
            if attn_sources is None
            else BlockRouter(
                config.hidden_size,
                attn_sources,
                eps=config.rms_norm_eps,
                default_return_weights=True,
            )
        )
        self.mlp_router = BlockRouter(
            config.hidden_size,
            mlp_sources,
            eps=config.rms_norm_eps,
            default_return_weights=True,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.linear_attn: SproutGatedDeltaNet | SproutKimiDeltaAttention
        if self.layer_type == "linear_attention":
            if config.linear_mixer == "kda":
                self.linear_attn = SproutKimiDeltaAttention(config, layer_idx)
            else:
                self.linear_attn = SproutGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = SproutAttention(config, layer_idx)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size)
        self.attn_scale = nn.Parameter(torch.ones(()))
        self.mlp_scale = nn.Parameter(torch.ones(()))

    def attn_gain(self) -> torch.Tensor:
        return self.branch_scale * self.attn_scale

    def mlp_gain(self) -> torch.Tensor:
        return self.branch_scale * self.mlp_scale

    def forward(
        self,
        sources: list[torch.Tensor],
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        output_attentions: bool = False,
        source_inv_rms: list[torch.Tensor | None] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del kwargs
        if source_inv_rms is not None and _has_pre_hooks(self):
            source_inv_rms = None
        if self.attn_router is None:
            x_a = sources[0]
        else:
            x_a, _ = self.attn_router(
                list(sources),
                source_inv_rms=None if source_inv_rms is None else list(source_inv_rms),
            )
        h_a = self.input_layernorm(x_a)
        attn_weights: torch.Tensor | None = None
        if self.layer_type == "linear_attention":
            a_raw = self.linear_attn(
                h_a, attention_mask=attention_mask, past_key_values=past_key_values
            )
        else:
            a_raw, attn_weights = self.self_attn(
                h_a,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
            )
        a = self.attn_gain().to(a_raw.dtype) * a_raw
        partial = a if self.opens else (sources[-1] + a)
        mlp_sources = [*sources, partial] if self.opens else [*sources[:-1], partial]
        mlp_inv_rms: list[torch.Tensor | None] | None
        if source_inv_rms is None:
            mlp_inv_rms = None
        elif self.opens:
            mlp_inv_rms = [*source_inv_rms, None]
        else:
            mlp_inv_rms = [*source_inv_rms[:-1], None]
        x_m, _ = self.mlp_router(mlp_sources, source_inv_rms=mlp_inv_rms)
        h_m = self.post_attention_layernorm(x_m)
        m = self.mlp_gain().to(h_m.dtype) * self.mlp(h_m)
        return partial + m, attn_weights


class SproutPreTrainedModel(PreTrainedModel):
    config_class = SproutConfig
    base_model_prefix = "model"
    _no_split_modules = ["SproutDecoderLayer"]
    _supports_sdpa = True
    supports_gradient_checkpointing = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            if not module.weight.is_meta:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None and not module.bias.is_meta:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            if not module.weight.is_meta:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, (RMSNorm, HeadRMSNorm)):
            if module.weight is not None and not module.weight.is_meta:
                nn.init.ones_(module.weight)
        elif isinstance(module, BlockRouter):
            if not module.query.is_meta:
                nn.init.zeros_(module.query)
            if not module.bias.is_meta:
                nn.init.zeros_(module.bias)
        elif isinstance(module, SproutDecoderLayer):
            if not module.attn_scale.is_meta:
                nn.init.ones_(module.attn_scale)
            if not module.mlp_scale.is_meta:
                nn.init.ones_(module.mlp_scale)
        elif isinstance(module, SproutAttention):
            if module.qk_bilinear is not None and not module.qk_bilinear.is_meta:
                eye = torch.eye(
                    module.head_dim,
                    dtype=module.qk_bilinear.dtype,
                    device=module.qk_bilinear.device,
                )
                module.qk_bilinear.copy_(eye.unsqueeze(0).expand_as(module.qk_bilinear))
        elif isinstance(module, SproutGatedDeltaNet):
            init_gdn_decay_parameters(module.A_log, module.dt_bias)
            if module.qk_bilinear is not None and not module.qk_bilinear.is_meta:
                eye = torch.eye(
                    module.head_k_dim,
                    dtype=module.qk_bilinear.dtype,
                    device=module.qk_bilinear.device,
                )
                module.qk_bilinear.copy_(eye.unsqueeze(0).expand_as(module.qk_bilinear))
        elif isinstance(module, SproutKimiDeltaAttention):
            init_kda_decay_parameters(
                module.A_log, module.dt_bias, safe_gate=module.safe_gate
            )
            if module.qk_bilinear is not None and not module.qk_bilinear.is_meta:
                eye = torch.eye(
                    module.head_k_dim,
                    dtype=module.qk_bilinear.dtype,
                    device=module.qk_bilinear.device,
                )
                module.qk_bilinear.copy_(eye.unsqueeze(0).expand_as(module.qk_bilinear))


class SproutModel(SproutPreTrainedModel):
    """Base BAR-routed Sprout decoder model outputting hidden states."""

    config_class = SproutConfig

    def __init__(self, config: SproutConfig) -> None:
        super().__init__(config)
        self.config: SproutConfig = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [SproutDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        n_cells = (
            config.num_hidden_layers + config.routing_block_size - 1
        ) // config.routing_block_size
        self.readout_router = BlockRouter(
            config.hidden_size,
            1 + n_cells,
            eps=config.rms_norm_eps,
            default_return_weights=True,
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = None
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = cast(nn.Embedding, value)

    @overload
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: Literal[True] | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        *,
        return_dict: Literal[False],
        **kwargs: Any,
    ) -> tuple[Any, ...]: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast | tuple[Any, ...]: ...

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast | tuple[Any, ...]:
        del position_ids, kwargs
        use_return_dict = (
            bool(self.config.return_dict) if return_dict is None else bool(return_dict)
        )
        want_attentions = (
            bool(self.config.output_attentions)
            if output_attentions is None
            else bool(output_attentions)
        )
        want_hidden_states = (
            bool(self.config.output_hidden_states)
            if output_hidden_states is None
            else bool(output_hidden_states)
        )
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
            T = input_ids.shape[1]
        else:
            T = inputs_embeds.shape[1]
        raw_pkv: Any = cache if cache is not None else past_key_values
        effective_use_cache = (raw_pkv is not None) if use_cache is None else bool(use_cache)
        pkv: SproutCache | None
        if raw_pkv is None:
            pkv = SproutCache(len(self.layers)) if effective_use_cache else None
        elif isinstance(raw_pkv, SproutCache):
            if effective_use_cache:
                pkv = raw_pkv
            elif raw_pkv.get_seq_length() > 0 or raw_pkv.has_previous_state:
                pkv = raw_pkv._readonly_view()
            else:
                pkv = None
        else:
            seq_len_fn = getattr(raw_pkv, "get_seq_length", None)
            if callable(seq_len_fn) and int(cast(Any, seq_len_fn())) == 0:
                pkv = SproutCache(len(self.layers)) if effective_use_cache else None
            else:
                raise TypeError(
                    f"SproutModel requires past_key_values/cache to be a SproutCache, "
                    f"got non-empty {type(raw_pkv).__name__}."
                )
        seen = 0 if pkv is None else pkv.get_seq_length()
        kv_len = seen + T

        # Hoist the 2D all-ones mask check before embed_tokens so torch.compile keeps one
        # contiguous graph across the full trunk (and 0 graph breaks when attention_mask=None).
        # Skip the host sync at T == 1 on MPS (where generate() passes an all-ones mask every
        # token and T == 1 has no scatter/gather overhead) and under torch.compile(fullgraph=True).
        all_ones_2d = False
        is_2d_mask = attention_mask is not None and attention_mask.ndim == 2
        if (
            is_2d_mask
            and not torch.compiler.is_compiling()
            and not (T == 1 and attention_mask is not None and attention_mask.device.type == "mps")
        ):
            assert attention_mask is not None
            all_ones_2d = _is_all_ones_mask_2d(attention_mask, kv_len)

        if inputs_embeds is None:
            assert input_ids is not None
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        attn_4d: torch.Tensor | None = None
        linear_mask: torch.Tensor | None = None
        if attention_mask is not None:
            if is_2d_mask:
                if all_ones_2d:
                    attn_4d = None
                    linear_mask = None
                else:
                    eff_mask_2d = attention_mask[:, :kv_len]
                    pad = eff_mask_2d[:, None, None, :].bool()
                    if T > 1:
                        q_pos = torch.arange(seen, kv_len, device=x.device)[:, None]
                        k_pos = torch.arange(kv_len, device=x.device)[None]
                        attn_4d = (k_pos <= q_pos)[None, None] & pad
                    else:
                        attn_4d = pad
                    linear_mask = (
                        attention_mask[:, seen:kv_len]
                        if attention_mask.shape[1] >= kv_len
                        else (attention_mask[:, -T:] if T > 0 else attention_mask[:, :0])
                    )
            else:
                attn_4d = attention_mask

        rbs = self.config.routing_block_size
        bank: list[torch.Tensor] = [x]
        cache_inv_rms = should_cache_router_inv_rms(x, self.readout_router.n_sources)
        bank_inv_rms: list[torch.Tensor] | None = (
            [compute_router_inv_rms(x, self.config.rms_norm_eps)] if cache_inv_rms else None
        )
        partial: torch.Tensor | None = None
        all_hidden: tuple[torch.Tensor, ...] | None = () if want_hidden_states else None
        all_attns: tuple[torch.Tensor | None, ...] | None = () if want_attentions else None

        use_ckpt = self.gradient_checkpointing and self.training
        if use_ckpt:
            pkv = None
        for i, layer in enumerate(self.layers):
            dec = cast(SproutDecoderLayer, layer)
            if all_hidden is not None:
                all_hidden = (*all_hidden, bank[-1] if partial is None else partial)
            srcs_inv_rms: list[torch.Tensor | None] | None
            if dec.opens:
                srcs = list(bank)
                srcs_inv_rms = None if bank_inv_rms is None else list(bank_inv_rms)
            else:
                assert partial is not None
                srcs = [*bank, partial]
                srcs_inv_rms = None if bank_inv_rms is None else [*bank_inv_rms, None]
            mask_i = linear_mask if dec.layer_type == "linear_attention" else attn_4d
            if use_ckpt:
                def _run_layer(
                    *src_args: torch.Tensor,
                    _dec: SproutDecoderLayer = dec,
                    _mask: torch.Tensor | None = mask_i,
                    _want_attn: bool = want_attentions,
                    _inv_rms: list[torch.Tensor | None] | None = srcs_inv_rms,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    return _dec(
                        list(src_args),
                        attention_mask=_mask,
                        past_key_values=None,
                        output_attentions=_want_attn,
                        source_inv_rms=_inv_rms,
                    )

                partial, aw = cast(
                    tuple[torch.Tensor, torch.Tensor | None],
                    self._gradient_checkpointing_func(_run_layer, *srcs),
                )
            else:
                partial, aw = dec(
                    srcs,
                    attention_mask=mask_i,
                    past_key_values=pkv,
                    output_attentions=want_attentions,
                    source_inv_rms=srcs_inv_rms,
                )
            if all_attns is not None:
                all_attns = (*all_attns, aw)
            if (i + 1) % rbs == 0 or i + 1 == len(self.layers):
                assert partial is not None
                bank.append(partial)
                if bank_inv_rms is not None:
                    bank_inv_rms.append(compute_router_inv_rms(partial, self.config.rms_norm_eps))
                partial = None

        top, _ = self.readout_router(
            list(bank), source_inv_rms=None if bank_inv_rms is None else list(bank_inv_rms)
        )
        hidden = self.norm(top)
        if all_hidden is not None:
            all_hidden = (*all_hidden, hidden)
        if pkv is not None and not pkv.readonly:
            pkv._seen = kv_len
            pkv.has_previous_state = True
        output = BaseModelOutputWithPast(
            last_hidden_state=hidden,
            cache=cast(Any, pkv if effective_use_cache else None),
            hidden_states=all_hidden,
            attentions=cast(Any, all_attns),
        )
        if not use_return_dict:
            return output.to_tuple()
        return output


class SproutForCausalLM(SproutPreTrainedModel, GenerationMixin):
    """Causal LM head over :class:`SproutModel`."""

    config_class = SproutConfig
    _tied_weights_keys: dict[str, str] = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: SproutConfig) -> None:
        super().__init__(config)
        self.config: SproutConfig = config
        self.model = SproutModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = cast(nn.Embedding, value)

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = cast(nn.Linear, new_embeddings)

    def _prepare_cache_for_generation(  # type: ignore[override]
        self,
        generation_config: Any,
        model_kwargs: dict[str, Any],
        generation_mode: Any,
        batch_size: int,
        max_cache_length: int | None,
    ) -> None:
        del generation_mode, batch_size
        init_cap = SproutCache._INITIAL_CAPACITY
        if max_cache_length is not None and max_cache_length > 0:
            init_cap = min(max_cache_length, self.config.max_position_embeddings)
        user_cache = model_kwargs.get("cache")
        if user_cache is None:
            user_cache = model_kwargs.get("past_key_values")
        if user_cache is not None:
            if isinstance(user_cache, SproutCache):
                return
            seq_len_fn = getattr(user_cache, "get_seq_length", None)
            if callable(seq_len_fn) and int(cast(Any, seq_len_fn())) == 0:
                model_kwargs["cache"] = SproutCache(
                    self.config.num_hidden_layers, initial_capacity=init_cap
                )
                model_kwargs.pop("past_key_values", None)
                return
            raise TypeError(
                f"SproutForCausalLM requires a SproutCache for generation, "
                f"got non-empty {type(user_cache).__name__}."
            )
        if getattr(generation_config, "use_cache", True) is False:
            return
        model_kwargs["cache"] = SproutCache(
            self.config.num_hidden_layers, initial_capacity=init_cap
        )

    @overload
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: Literal[True] | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        *,
        return_dict: Literal[False],
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> tuple[Any, ...]: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[Any, ...]: ...

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        cache: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[Any, ...]:
        use_return_dict = (
            bool(self.config.return_dict) if return_dict is None else bool(return_dict)
        )
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        assert out.last_hidden_state is not None
        hidden_states = out.last_hidden_state
        if labels is None:
            if isinstance(logits_to_keep, int):
                if logits_to_keep > 0:
                    hidden_states = hidden_states[:, -logits_to_keep:, :]
            else:
                hidden_states = hidden_states[:, logits_to_keep, :]
        logits = self.lm_head(hidden_states)
        loss: torch.Tensor | None = None
        if labels is not None:
            loss = _chunked_shifted_cross_entropy(logits, labels, ignore_index=-100)
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
        )
        if not use_return_dict:
            return output.to_tuple()
        return output


# --- Checkpoint conversion, Hub loading, tokenizer, and opt-in Auto registration -----------------


def is_sprout_repo(model_id: str | Path, revision: str | None = None) -> bool:
    """True when ``model_id`` names a known Sprout Hub variant."""
    del revision
    return str(model_id) in SPROUT_VARIANTS


def load_sprout_config(
    model_id: str, revision: str | None = None, **kwargs: Any
) -> SproutConfig:
    """Build a :class:`SproutConfig` for a registered ``SPROUT_VARIANTS`` entry."""
    del revision
    spec = SPROUT_VARIANTS[str(model_id)]
    clean = {k: v for k, v in kwargs.items() if k not in ("trust_remote_code", "revision")}
    scale = str(spec.get("scale", "micro"))
    cfg_kwargs: dict[str, Any] = {
        "qk_silu": bool(spec["qk_silu"]),
        "qk_bilinear": bool(spec["qk_bilinear"]),
        "gdn_qk_bilinear": bool(spec["gdn_qk_bilinear"]),
        "linear_mixer": spec.get("linear_mixer", "gdn"),
        "kda_decay_lower_bound": spec.get("kda_decay_lower_bound", None),
        "kda_safe_gate": bool(spec.get("kda_safe_gate", False)),
    }
    cfg_kwargs.update(clean)
    return SproutConfig.from_scale(scale, **cfg_kwargs)


def convert_state_dict(
    raw_state: dict[str, torch.Tensor], cfg: SproutConfig
) -> dict[str, torch.Tensor]:
    """Convert a native training ``.pt`` state dict into ``SproutForCausalLM`` tensor names.

    If ``raw_state`` already uses ``SproutForCausalLM`` keys (``model.embed_tokens.weight``),
    returns a shallow copy unchanged.
    """
    if "model.embed_tokens.weight" in raw_state:
        return dict(raw_state)

    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": raw_state["embed_tokens.weight"],
        "model.norm.weight": raw_state["final_norm.weight"],
        "model.readout_router.query": raw_state["readout_router.query"],
        "model.readout_router.bias": raw_state["readout_router.bias"],
    }
    if not (cfg.tie_word_embeddings and "lm_head.weight" not in raw_state):
        sd["lm_head.weight"] = raw_state["lm_head.weight"]
    attn_gate_idx = 0
    for l in range(cfg.num_hidden_layers):
        src = f"blocks.{l}."
        dst = f"model.layers.{l}."
        sd[dst + "input_layernorm.weight"] = raw_state[src + "attn_norm.weight"]
        sd[dst + "post_attention_layernorm.weight"] = raw_state[src + "mlp_norm.weight"]
        sd[dst + "attn_scale"] = raw_state[src + "attn_scale"]
        sd[dst + "mlp_scale"] = raw_state[src + "mlp_scale"]
        if l > 0:
            sd[dst + "attn_router.query"] = raw_state[src + "attn_router.query"]
            sd[dst + "attn_router.bias"] = raw_state[src + "attn_router.bias"]
        sd[dst + "mlp_router.query"] = raw_state[src + "mlp_router.query"]
        sd[dst + "mlp_router.bias"] = raw_state[src + "mlp_router.bias"]
        for p in ("gate_proj", "up_proj", "down_proj"):
            sd[dst + f"mlp.{p}.weight"] = raw_state[src + f"mlp.{p}.weight"]
        if cfg.layer_types[l] == "linear_attention":
            decay_proj = "f_proj" if cfg.linear_mixer == "kda" else "a_proj"
            for p in ("q_proj", "k_proj", "v_proj", decay_proj, "b_proj", "g_proj", "o_proj"):
                sd[dst + f"linear_attn.{p}.weight"] = raw_state[src + f"attn.{p}.weight"]
            sd[dst + "linear_attn.A_log"] = raw_state[src + "attn.A_log"]
            sd[dst + "linear_attn.dt_bias"] = raw_state[src + "attn.dt_bias"]
            sd[dst + "linear_attn.o_norm.weight"] = raw_state[src + "attn.output_norm"]
            sd[dst + "linear_attn.conv1d.weight"] = torch.cat(
                (
                    raw_state[src + "attn.q_conv.weight"],
                    raw_state[src + "attn.k_conv.weight"],
                    raw_state[src + "attn.v_conv.weight"],
                ),
                dim=0,
            )
            if cfg.gdn_qk_bilinear:
                key_3d = src + "attn.qk_bilinear"
                if key_3d in raw_state:
                    sd[dst + "linear_attn.qk_bilinear"] = raw_state[key_3d]
                else:
                    sd[dst + "linear_attn.qk_bilinear"] = torch.stack(
                        [
                            raw_state[src + f"attn.qk_bilinear.{h}"]
                            for h in range(cfg.linear_num_key_heads)
                        ],
                        dim=0,
                    )
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sd[dst + f"self_attn.{p}.weight"] = raw_state[src + f"attn.{p}.weight"]
            sd[dst + "self_attn.attn_gate.weight"] = raw_state[
                f"attention_gates.{attn_gate_idx}.weight"
            ]
            attn_gate_idx += 1
            sd[dst + "self_attn.q_norm.weight"] = raw_state[src + "attn.q_norm.weight"]
            if cfg.qk_bilinear:
                key_3d = src + "attn.qk_bilinear"
                if key_3d in raw_state:
                    sd[dst + "self_attn.qk_bilinear"] = raw_state[key_3d]
                else:
                    sd[dst + "self_attn.qk_bilinear"] = torch.stack(
                        [
                            raw_state[src + f"attn.qk_bilinear.{h}"]
                            for h in range(cfg.num_attention_heads)
                        ],
                        dim=0,
                    )
    return sd


def download_checkpoint(model_id: str, revision: str | None = None) -> Path:
    """Download (or return cached) native PyTorch ``.pt`` snapshot for a Sprout Hub variant."""
    spec = SPROUT_VARIANTS[str(model_id)]
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(str(spec["repo"]), str(spec["filename"]), revision=revision))


def _resolve_checkpoint_path(model_id_or_path: str | Path, revision: str | None) -> Path:
    path = Path(model_id_or_path)
    if path.exists():
        return path
    return download_checkpoint(str(model_id_or_path), revision=revision)


def _load_raw_state(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device="cpu"))
    payload = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    if isinstance(payload, dict) and "state" in payload:
        return cast(dict[str, torch.Tensor], payload["state"])
    return cast(dict[str, torch.Tensor], payload)


@functools.cache
def state_dict(model_id: str, revision: str | None = None) -> dict[str, torch.Tensor]:
    """Converted ``SproutForCausalLM`` state dict from the Hub ``.pt`` snapshot (mmapped)."""
    cfg = load_sprout_config(model_id, revision=revision)
    path = download_checkpoint(model_id, revision=revision)
    raw_state = _load_raw_state(path)
    return convert_state_dict(raw_state, cfg)


def load_sprout_checkpoint(
    model_id_or_path: str | Path,
    *,
    config: SproutConfig | None = None,
    dtype: torch.dtype | str | None = None,
    revision: str | None = None,
    attn_implementation: str | None = None,
    device: torch.device | str | None = None,
) -> SproutForCausalLM:
    """Load a :class:`SproutForCausalLM` from a Hub variant ID or local ``.pt`` / ``.safetensors`` file."""
    if config is None:
        if is_sprout_repo(model_id_or_path, revision):
            cfg = load_sprout_config(str(model_id_or_path), revision=revision)
        else:
            cfg = SproutConfig()
    else:
        cfg = config

    if attn_implementation is not None:
        cfg._attn_implementation = attn_implementation

    resolved_dtype: torch.dtype | None
    if dtype == "auto":
        dt_cfg = getattr(cfg, "dtype", None)
        resolved_dtype = (
            getattr(torch, dt_cfg) if isinstance(dt_cfg, str) else (dt_cfg or torch.bfloat16)
        )
    elif isinstance(dtype, str):
        resolved_dtype = getattr(torch, dtype)
    else:
        resolved_dtype = dtype

    path = _resolve_checkpoint_path(model_id_or_path, revision)
    raw_state = _load_raw_state(path)
    sd = convert_state_dict(raw_state, cfg)

    with torch.device("meta"):
        lm = SproutForCausalLM(cfg)
    keep = set(lm.state_dict())
    load_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k not in keep:
            continue
        if k.endswith((".A_log", ".dt_bias")) or k in ("A_log", "dt_bias"):
            target_dt: torch.dtype | None = work_dtype(
                v.dtype if resolved_dtype is None else resolved_dtype
            )
        else:
            target_dt = resolved_dtype
        load_sd[k] = v.to(dtype=target_dt, copy=True) if target_dt is not None else v.clone()
    missing, unexpected = lm.load_state_dict(load_sd, strict=False, assign=True)
    missing_set = set(missing)
    if cfg.tie_word_embeddings:
        lm.tie_weights(missing_keys=missing_set, recompute_mapping=True)
    if missing_set or unexpected:
        raise RuntimeError(
            f"Sprout state_dict mismatch: missing={sorted(missing_set)}, unexpected={unexpected}"
        )
    if device is not None:
        lm = cast(SproutForCausalLM, nn.Module.to(lm, device=torch.device(device)))
    return lm


_AUTO_REGISTERED = False
_ORIG_AUTO_CONFIG: Any = None
_ORIG_AUTO_LM: Any = None
_ORIG_AUTO_TOK: Any = None


@functools.cache
def build_tokenizer(model_id: str | None = None) -> Any:
    """Build the pinned GPT-NeoX tokenizer with Sprout's ChatML special tokens and template."""
    del model_id
    loader = _ORIG_AUTO_TOK
    if loader is not None:
        tok = loader(AutoTokenizer, CANONICAL_TOKENIZER, revision=CANONICAL_TOKENIZER_REVISION)
    else:
        tok = AutoTokenizer.from_pretrained(
            CANONICAL_TOKENIZER, revision=CANONICAL_TOKENIZER_REVISION
        )
    tok.add_special_tokens({"additional_special_tokens": [CHATML_START, CHATML_END]})
    tok.chat_template = CHAT_TEMPLATE
    return tok


load_tokenizer = build_tokenizer


def register_auto() -> None:
    """Explicitly register ``SproutConfig``, ``SproutModel``, and ``SproutForCausalLM`` with ``transformers``.

    Idempotent. Never invoked automatically at import time.
    """
    global _AUTO_REGISTERED, _ORIG_AUTO_CONFIG, _ORIG_AUTO_LM, _ORIG_AUTO_TOK
    if _AUTO_REGISTERED:
        return

    AutoConfig.register("sprout", SproutConfig, exist_ok=True)
    AutoModel.register(SproutConfig, SproutModel, exist_ok=True)
    AutoModelForCausalLM.register(SproutConfig, SproutForCausalLM, exist_ok=True)

    _ORIG_AUTO_CONFIG = AutoConfig.from_pretrained.__func__
    _ORIG_AUTO_LM = AutoModelForCausalLM.from_pretrained.__func__
    _ORIG_AUTO_TOK = AutoTokenizer.from_pretrained.__func__

    @classmethod
    def _auto_config(cls: Any, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any) -> Any:
        rev = kwargs.get("revision")
        if is_sprout_repo(pretrained_model_name_or_path, rev):
            return load_sprout_config(str(pretrained_model_name_or_path), **kwargs)
        return _ORIG_AUTO_CONFIG(cls, pretrained_model_name_or_path, *args, **kwargs)

    @classmethod
    def _auto_lm(cls: Any, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any) -> Any:
        rev = kwargs.get("revision")
        if is_sprout_repo(pretrained_model_name_or_path, rev):
            dt = kwargs.get("dtype") or kwargs.get("torch_dtype")
            return load_sprout_checkpoint(
                str(pretrained_model_name_or_path),
                config=kwargs.get("config"),
                dtype=dt,
                revision=rev,
                attn_implementation=kwargs.get("attn_implementation"),
            )
        return _ORIG_AUTO_LM(cls, pretrained_model_name_or_path, *args, **kwargs)

    @classmethod
    def _auto_tok(cls: Any, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any) -> Any:
        rev = kwargs.get("revision")
        if is_sprout_repo(pretrained_model_name_or_path, rev):
            return build_tokenizer(str(pretrained_model_name_or_path))
        return _ORIG_AUTO_TOK(cls, pretrained_model_name_or_path, *args, **kwargs)

    AutoConfig.from_pretrained = _auto_config  # type: ignore[method-assign]
    AutoModelForCausalLM.from_pretrained = _auto_lm  # type: ignore[method-assign]
    AutoTokenizer.from_pretrained = _auto_tok  # type: ignore[method-assign]
    _AUTO_REGISTERED = True
