"""Pure-PyTorch reference implementation of bTGA, bGDN, BAR, NorMuonH/NAdam, and diagnostics.

Importing ``sprout`` has no optional-dependency imports (no ``transformers``, ``huggingface-hub``,
or ``safetensors``) and no global side effects. Call :func:`register_auto` to opt into
Hugging Face ``Auto*`` registration via ``sprout.hf``.
"""

from __future__ import annotations

from .blocks import (
    DECAY_STEP_RANGE,
    BGDNMixer,
    BlockRouter,
    BTGAAttention,
    HeadRMSNorm,
    RMSNorm,
    SwiGLUMLP,
    init_gdn_decay_parameters,
)
from .diagnostics import (
    UnrolledBGDN,
    bgdn_slot_to_ov_energy,
    bilinear_matrix_stats,
    btga_pair_credits,
    excess_kurtosis,
    participation_ratio,
    pos_energy_frac,
    qk_dot_concentration,
    random_orthogonal,
    skewness,
    unit_cleanliness,
    unroll_bgdn,
)
from .gdn_ops import (
    GDN_WY_CHUNK_SIZE,
    causal_depthwise_conv,
    causal_depthwise_conv_stateful,
    causal_mask,
    fla_conv_available,
    fla_gdn_available,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    gdn_recurrence_sequential,
    gdn_recurrence_wy,
    gdn_tril_mask,
    gdn_wy_precompute,
    gdn_wy_query,
    l2norm,
    rms_normalize,
    should_use_fla_conv,
    should_use_fla_gdn,
)
from .models import (
    ArchType,
    BGDNTransformer,
    BTGATransformer,
    HybridTransformer,
    InputType,
    LayerCache,
    MixerType,
    ModelCache,
    OrganismBlock,
    OrganismConfig,
    ReadoutType,
    build_organism,
    count_parameters,
)
from .optim import (
    BASE_NORMAL_INIT_STD,
    CONTROL_LR_SCALE,
    DEFAULT_LR,
    FREE_CONTROL_GROUP,
    MUP_BASE_DIM,
    MUP_READOUT_BASE_DIM,
    NORMUONH_LR_RATIO,
    NAdam,
    NorMuonH,
    WSDSchedule,
    apply_schedule,
    build_optimizers,
    group_parameters,
    is_control_matrix,
    is_hyperball_group,
)


def register_auto() -> None:
    """Opt-in registration of Sprout classes with ``transformers`` Auto classes (lazy import)."""
    from .hf import register_auto as _register_auto

    _register_auto()


__all__ = [
    # gdn_ops
    "GDN_WY_CHUNK_SIZE",
    "causal_depthwise_conv",
    "causal_depthwise_conv_stateful",
    "causal_mask",
    "fla_conv_available",
    "fla_gdn_available",
    "fused_qkv_conv_silu_l2norm",
    "gdn_decay",
    "gdn_recurrence",
    "gdn_recurrence_sequential",
    "gdn_recurrence_wy",
    "gdn_tril_mask",
    "gdn_wy_precompute",
    "gdn_wy_query",
    "l2norm",
    "rms_normalize",
    "should_use_fla_conv",
    "should_use_fla_gdn",
    # blocks
    "DECAY_STEP_RANGE",
    "BGDNMixer",
    "BTGAAttention",
    "BlockRouter",
    "HeadRMSNorm",
    "RMSNorm",
    "SwiGLUMLP",
    "init_gdn_decay_parameters",
    # models
    "ArchType",
    "BGDNTransformer",
    "BTGATransformer",
    "HybridTransformer",
    "InputType",
    "LayerCache",
    "MixerType",
    "ModelCache",
    "OrganismBlock",
    "OrganismConfig",
    "ReadoutType",
    "build_organism",
    "count_parameters",
    # optim
    "BASE_NORMAL_INIT_STD",
    "CONTROL_LR_SCALE",
    "DEFAULT_LR",
    "FREE_CONTROL_GROUP",
    "MUP_BASE_DIM",
    "MUP_READOUT_BASE_DIM",
    "NORMUONH_LR_RATIO",
    "NAdam",
    "NorMuonH",
    "WSDSchedule",
    "apply_schedule",
    "build_optimizers",
    "group_parameters",
    "is_control_matrix",
    "is_hyperball_group",
    # diagnostics
    "UnrolledBGDN",
    "bgdn_slot_to_ov_energy",
    "bilinear_matrix_stats",
    "btga_pair_credits",
    "excess_kurtosis",
    "participation_ratio",
    "pos_energy_frac",
    "qk_dot_concentration",
    "random_orthogonal",
    "skewness",
    "unit_cleanliness",
    "unroll_bgdn",
    # hf opt-in wrapper
    "register_auto",
]
