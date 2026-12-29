"""Small-organism bTGA, Hybrid (bGDN/bKDA + bTGA), bGDN, and bKDA Transformer models.

Provides standalone, pure-PyTorch organism constructors (``BTGATransformer``,
``HybridTransformer``, ``BGDNTransformer``, ``BKDATransformer``) with optional Block
Attention Residuals (BAR), discrete or continuous inputs (with automatic learned bias on
NoPE continuous inputs), APE/NoPE, causal or bidirectional attention, optional ``mlp_dim=0``,
``readout="last"|"all"``, and exact ``forward_with_cache`` parity.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast, overload

import torch
from torch import nn

from .blocks import (
    BGDNMixer,
    BKDAMixer,
    BlockRouter,
    BTGAAttention,
    HeadRMSNorm,
    RMSNorm,
    SwiGLUMLP,
    _has_pre_hooks,
    _module_has_hooks,
    compute_router_inv_rms,
    should_cache_router_inv_rms,
)
from .kda_ops import _validate_lower_bound
from .optim import (
    BASE_NORMAL_INIT_STD,
    CONTROL_LR_SCALE,
    FREE_CONTROL_GROUP,
    MUP_READOUT_BASE_DIM,
    group_parameters,
)

ArchType = Literal["btga", "hybrid", "bgdn", "bkda"]
MixerType = Literal["btga", "bgdn", "bkda"]
LinearMixerType = Literal["bgdn", "bkda"]
InputType = Literal["discrete", "continuous"]
ReadoutType = Literal["last", "all"]


@dataclass
class OrganismConfig:
    """Configuration for small bTGA, Hybrid (bGDN/bKDA + bTGA), bGDN, and bKDA organisms."""

    arch: ArchType = "btga"
    d_model: int = 8
    n_layers: int = cast(int, None)
    n_heads: int = 2
    n_kv_heads: int | None = None
    btga_head_dim: int | None = None
    mlp_dim: int = 16
    linear_mixer: LinearMixerType = "bgdn"
    gdn_heads: int | None = None
    gdn_head_dim: int | None = None
    gdn_v_heads: int | None = None
    gdn_v_head_dim: int | None = None
    gdn_conv_size: int = 4
    kda_decay_lower_bound: float | None = None
    kda_safe_gate: bool = False
    n_blocks: int | None = None
    layers_per_block: int | None = None
    use_bar: bool = True
    branch_scale: float | None = None
    mup_base_dim: int | None = None
    input_type: InputType = "discrete"
    vocab_size: int | None = None
    output_size: int = 2
    seq_len: int = 16
    causal: bool = False
    pos_embed: bool = True
    qk_silu: bool = True
    use_bilinear: bool = True
    readout: ReadoutType = "last"
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.arch not in ("btga", "hybrid", "bgdn", "bkda"):
            raise ValueError(f"Unsupported arch: {self.arch!r}")
        if self.linear_mixer not in ("bgdn", "bkda"):
            raise ValueError(f"Unsupported linear_mixer: {self.linear_mixer!r}")
        if self.arch == "bgdn" and self.linear_mixer != "bgdn":
            raise ValueError(
                f"arch='bgdn' is incompatible with linear_mixer={self.linear_mixer!r}; "
                "use arch='bkda' or arch='hybrid' with linear_mixer='bkda'"
            )
        if self.arch == "bkda":
            self.linear_mixer = "bkda"
        _validate_lower_bound(
            self.kda_decay_lower_bound,
            safe_gate=self.kda_safe_gate,
            name="kda_decay_lower_bound",
        )
        self.kda_safe_gate = bool(self.kda_safe_gate and self.kda_decay_lower_bound is not None)
        if self.input_type not in ("discrete", "continuous"):
            raise ValueError(f"Unsupported input_type: {self.input_type!r}")
        if self.readout not in ("last", "all"):
            raise ValueError(f"Unsupported readout: {self.readout!r}")
        if self.input_type == "discrete" and self.vocab_size is None:
            self.vocab_size = self.seq_len
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}")
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.btga_head_dim is None and self.d_model % self.n_heads != 0:
            if not (
                self.arch in ("bgdn", "bkda")
                and (self.gdn_heads is not None or self.gdn_head_dim is not None)
            ):
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
                )
        if self.btga_head_dim is not None and self.btga_head_dim < 1:
            raise ValueError(f"btga_head_dim must be >= 1, got {self.btga_head_dim}")
        if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.mlp_dim < 0:
            raise ValueError(f"mlp_dim must be >= 0, got {self.mlp_dim}")

        n_layers_explicit = self.n_layers is not None
        if not n_layers_explicit:
            self.n_layers = 2

        # Resolve block layout (n_blocks * layers_per_block == n_layers).
        if self.n_blocks is not None and self.layers_per_block is not None:
            if self.n_blocks < 1 or self.layers_per_block < 1:
                raise ValueError(
                    f"n_blocks ({self.n_blocks}) and layers_per_block ({self.layers_per_block}) must be >= 1"
                )
            expected_l = self.n_blocks * self.layers_per_block
            if self.n_layers != expected_l:
                if not n_layers_explicit:
                    self.n_layers = expected_l
                else:
                    raise ValueError(
                        f"n_layers ({self.n_layers}) != n_blocks * layers_per_block ({expected_l})"
                    )
        elif self.layers_per_block is not None:
            if self.layers_per_block < 1:
                raise ValueError(f"layers_per_block must be >= 1, got {self.layers_per_block}")
            if self.n_layers < 1 or self.n_layers % self.layers_per_block != 0:
                raise ValueError(
                    f"n_layers ({self.n_layers}) must be divisible by layers_per_block ({self.layers_per_block})"
                )
            self.n_blocks = self.n_layers // self.layers_per_block
        elif self.n_blocks is not None:
            if self.n_blocks < 1:
                raise ValueError(f"n_blocks must be >= 1, got {self.n_blocks}")
            if self.n_layers < 1 or self.n_layers % self.n_blocks != 0:
                raise ValueError(
                    f"n_layers ({self.n_layers}) must be divisible by n_blocks ({self.n_blocks})"
                )
            self.layers_per_block = self.n_layers // self.n_blocks
        else:
            self.n_blocks = 1
            self.layers_per_block = self.n_layers

        if self.n_layers < 1:
            raise ValueError(f"{self.arch} requires n_layers >= 1, got {self.n_layers}")
        if self.arch == "hybrid" and self.layers_per_block < 2:
            raise ValueError(
                f"hybrid requires layers_per_block >= 2 (got {self.layers_per_block}, n_layers={self.n_layers})"
            )

        # Resolve bGDN geometry: 2xH / 0.5xD relative to bTGA when D_btga >= 8 and even.
        if self.arch == "hybrid":
            d_btga = (
                self.btga_head_dim
                if self.btga_head_dim is not None
                else (self.d_model // self.n_heads)
            )
            if self.gdn_heads is None and self.gdn_head_dim is None:
                if d_btga >= 8 and d_btga % 2 == 0:
                    self.gdn_heads = 2 * self.n_heads
                    self.gdn_head_dim = d_btga // 2
                else:
                    self.gdn_heads = self.n_heads
                    self.gdn_head_dim = d_btga
            elif self.gdn_heads is None:
                assert self.gdn_head_dim is not None
                if self.gdn_head_dim < 1 or self.d_model % self.gdn_head_dim != 0:
                    raise ValueError(
                        f"gdn_head_dim ({self.gdn_head_dim}) must divide d_model ({self.d_model})"
                    )
                self.gdn_heads = self.d_model // self.gdn_head_dim
            elif self.gdn_head_dim is None:
                if self.gdn_heads < 1 or self.d_model % self.gdn_heads != 0:
                    raise ValueError(
                        f"gdn_heads ({self.gdn_heads}) must divide d_model ({self.d_model})"
                    )
                self.gdn_head_dim = self.d_model // self.gdn_heads
            elif self.gdn_heads < 1 or self.gdn_head_dim < 1:
                raise ValueError(
                    f"gdn_heads ({self.gdn_heads}) and gdn_head_dim ({self.gdn_head_dim}) must be >= 1"
                )
        elif self.arch in ("bgdn", "bkda"):
            if self.gdn_heads is None and self.gdn_head_dim is None:
                self.gdn_heads = self.n_heads
                self.gdn_head_dim = self.d_model // self.n_heads
            elif self.gdn_heads is None:
                assert self.gdn_head_dim is not None
                if self.gdn_head_dim < 1 or self.d_model % self.gdn_head_dim != 0:
                    raise ValueError(
                        f"gdn_head_dim ({self.gdn_head_dim}) must divide d_model ({self.d_model})"
                    )
                self.gdn_heads = self.d_model // self.gdn_head_dim
            elif self.gdn_head_dim is None:
                if self.gdn_heads < 1 or self.d_model % self.gdn_heads != 0:
                    raise ValueError(
                        f"gdn_heads ({self.gdn_heads}) must divide d_model ({self.d_model})"
                    )
                self.gdn_head_dim = self.d_model // self.gdn_heads
            elif self.gdn_heads < 1 or self.gdn_head_dim < 1:
                raise ValueError(
                    f"gdn_heads ({self.gdn_heads}) and gdn_head_dim ({self.gdn_head_dim}) must be >= 1"
                )

        if self.arch in ("hybrid", "bgdn", "bkda"):
            assert self.gdn_heads is not None and self.gdn_head_dim is not None
            if self.gdn_v_heads is None:
                self.gdn_v_heads = self.gdn_heads
            if self.gdn_v_heads < 1 or self.gdn_v_heads % self.gdn_heads != 0:
                raise ValueError(
                    f"gdn_v_heads ({self.gdn_v_heads}) must be a positive multiple of "
                    f"gdn_heads ({self.gdn_heads})"
                )
            if self.gdn_v_head_dim is None:
                self.gdn_v_head_dim = self.gdn_head_dim
            if self.gdn_v_head_dim < 1:
                raise ValueError(f"gdn_v_head_dim must be >= 1, got {self.gdn_v_head_dim}")
            if self.gdn_conv_size < 1:
                raise ValueError(f"gdn_conv_size must be >= 1, got {self.gdn_conv_size}")
            self.pos_embed = False
            self.causal = True

        if self.branch_scale is None:
            self.branch_scale = math.sqrt(2.0 / self.n_layers)
        elif self.branch_scale <= 0.0:
            raise ValueError(f"branch_scale must be > 0, got {self.branch_scale}")
        if self.mup_base_dim is None:
            self.mup_base_dim = MUP_READOUT_BASE_DIM
        elif self.mup_base_dim < 0:
            raise ValueError(f"mup_base_dim must be >= 0, got {self.mup_base_dim}")

    @property
    def head_dim(self) -> int:
        if self.btga_head_dim is not None:
            return self.btga_head_dim
        return self.d_model // self.n_heads

    @property
    def mup_ratio(self) -> float:
        if not self.mup_base_dim:
            return 1.0
        return self.mup_base_dim / self.d_model

    @property
    def routing_block_size(self) -> int:
        if not self.use_bar or not self.layers_per_block:
            return 0
        return int(self.layers_per_block)

    def layer_mixers(self) -> list[MixerType]:
        if self.arch == "btga":
            return ["btga"] * self.n_layers
        if self.arch == "bgdn":
            return ["bgdn"] * self.n_layers
        if self.arch == "bkda":
            return ["bkda"] * self.n_layers
        k = self.layers_per_block or self.n_layers
        return ["btga" if (l + 1) % k == 0 else self.linear_mixer for l in range(self.n_layers)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrganismConfig:
        return cls(**data)


@dataclass
class LayerCache:
    """Cached per-layer intermediate activations from ``forward_with_cache``."""

    q_pre: torch.Tensor
    q: torch.Tensor
    k_pre: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    attn_weights: torch.Tensor | None
    attn_gate: torch.Tensor
    ov_units: torch.Tensor
    mlp_gate: torch.Tensor | None
    mlp_up: torch.Tensor | None
    mlp_units: torch.Tensor | None
    resid_mid: torch.Tensor
    resid_out: torch.Tensor
    mixer: MixerType = "btga"
    q_routed: torch.Tensor | None = None
    gdn_alpha: torch.Tensor | None = None
    gdn_beta: torch.Tensor | None = None
    gdn_final_state: torch.Tensor | None = None
    kda_alpha: torch.Tensor | None = None
    kda_beta: torch.Tensor | None = None
    kda_final_state: torch.Tensor | None = None


@dataclass
class ModelCache:
    """Full activation cache returned by ``forward_with_cache``."""

    layers: list[LayerCache]
    final_hidden: torch.Tensor


class OrganismBlock(nn.Module):
    """One bTGA, bGDN, or bKDA layer with optional SwiGLU MLP and optional BAR depth routers."""

    def __init__(
        self, cfg: OrganismConfig, *, mixer: MixerType = "btga", layer_idx: int = 0
    ) -> None:
        super().__init__()
        self.mixer: MixerType = mixer
        self.layer_idx = layer_idx
        self.use_bar = cfg.use_bar
        self.branch_scale = float(
            cfg.branch_scale if cfg.branch_scale is not None else math.sqrt(2.0 / cfg.n_layers)
        )
        self.attn_scale = nn.Parameter(torch.ones(()))
        self.pre_attn_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.attn: BTGAAttention | BGDNMixer | BKDAMixer
        if mixer == "bgdn":
            self.attn = BGDNMixer(
                d_model=cfg.d_model,
                n_heads=cfg.gdn_heads or cfg.n_heads,
                head_dim=cfg.gdn_head_dim,
                n_v_heads=cfg.gdn_v_heads,
                v_head_dim=cfg.gdn_v_head_dim,
                conv_size=cfg.gdn_conv_size,
                use_bilinear=cfg.use_bilinear,
                eps=cfg.eps,
            )
        elif mixer == "bkda":
            self.attn = BKDAMixer(
                d_model=cfg.d_model,
                n_heads=cfg.gdn_heads or cfg.n_heads,
                head_dim=cfg.gdn_head_dim,
                n_v_heads=cfg.gdn_v_heads,
                v_head_dim=cfg.gdn_v_head_dim,
                conv_size=cfg.gdn_conv_size,
                use_bilinear=cfg.use_bilinear,
                decay_lower_bound=cfg.kda_decay_lower_bound,
                safe_gate=cfg.kda_safe_gate,
                eps=cfg.eps,
            )
        else:
            self.attn = BTGAAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
                head_dim=cfg.head_dim,
                causal=cfg.causal,
                qk_silu=cfg.qk_silu,
                use_bilinear=cfg.use_bilinear,
                eps=cfg.eps,
            )

        self.pre_mlp_norm: RMSNorm | None
        self.mlp: SwiGLUMLP | None
        self.mlp_scale: nn.Parameter | None
        if cfg.mlp_dim > 0:
            self.pre_mlp_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
            self.mlp = SwiGLUMLP(cfg.d_model, cfg.mlp_dim)
            self.mlp_scale = nn.Parameter(torch.ones(()))
        else:
            self.pre_mlp_norm = None
            self.mlp = None
            self.mlp_scale = None

        self.attn_router: BlockRouter | None
        self.mlp_router: BlockRouter | None
        if cfg.use_bar:
            k_blk = cfg.layers_per_block or cfg.n_layers
            n_banks = 1 + (layer_idx // k_blk)
            opens = (layer_idx % k_blk) == 0
            n_attn_src = n_banks if opens else (n_banks + 1)
            self.attn_router = (
                None if n_attn_src < 2 else BlockRouter(cfg.d_model, n_attn_src, eps=cfg.eps)
            )
            self.mlp_router = (
                BlockRouter(cfg.d_model, n_banks + 1, eps=cfg.eps)
                if self.mlp is not None
                else None
            )
        else:
            self.attn_router = None
            self.mlp_router = None

    def _make_cache(
        self,
        ac: dict[str, torch.Tensor | None],
        mc: dict[str, torch.Tensor | None],
        resid_mid: torch.Tensor,
        resid_out: torch.Tensor,
    ) -> LayerCache:
        return LayerCache(
            q_pre=cast(torch.Tensor, ac["q_pre"]),
            q=cast(torch.Tensor, ac["q"]),
            k_pre=cast(torch.Tensor, ac["k_pre"]),
            k=cast(torch.Tensor, ac["k"]),
            v=cast(torch.Tensor, ac["v"]),
            attn_weights=ac["attn_weights"],
            attn_gate=cast(torch.Tensor, ac["attn_gate"]),
            ov_units=cast(torch.Tensor, ac["ov_units"]),
            mlp_gate=mc["mlp_gate"],
            mlp_up=mc["mlp_up"],
            mlp_units=mc["mlp_units"],
            resid_mid=resid_mid,
            resid_out=resid_out,
            mixer=self.mixer,
            q_routed=ac.get("q_routed"),
            gdn_alpha=ac.get("gdn_alpha"),
            gdn_beta=ac.get("gdn_beta"),
            gdn_final_state=ac.get("gdn_final_state"),
            kda_alpha=ac.get("kda_alpha"),
            kda_beta=ac.get("kda_beta"),
            kda_final_state=ac.get("kda_final_state"),
        )

    @overload
    def forward(
        self,
        banks: list[torch.Tensor],
        cell_partial: torch.Tensor | None,
        *,
        opens: bool,
        return_cache: Literal[False] = False,
        last_only: bool = False,
        bank_inv_rms: list[torch.Tensor] | None = None,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        banks: list[torch.Tensor],
        cell_partial: torch.Tensor | None,
        *,
        opens: bool,
        return_cache: Literal[True],
        last_only: bool = False,
        bank_inv_rms: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, LayerCache]: ...

    def forward(
        self,
        banks: list[torch.Tensor],
        cell_partial: torch.Tensor | None,
        *,
        opens: bool,
        return_cache: bool = False,
        last_only: bool = False,
        bank_inv_rms: list[torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, LayerCache]:
        if bank_inv_rms is not None and _has_pre_hooks(self):
            bank_inv_rms = None
        a_scale = self.branch_scale * self.attn_scale

        if not self.use_bar:
            h = banks[0]
            if not return_cache:
                a = a_scale * self.attn(self.pre_attn_norm(h), last_only=last_only)
                h_mid = (h[:, -1:] if last_only else h) + a
                if self.mlp is not None:
                    assert self.pre_mlp_norm is not None and self.mlp_scale is not None
                    m = (self.branch_scale * self.mlp_scale) * self.mlp(self.pre_mlp_norm(h_mid))
                    return h_mid + m
                return h_mid

            attn_out, ac_raw = self.attn(self.pre_attn_norm(h), return_cache=True)
            ac: dict[str, torch.Tensor | None] = dict(ac_raw)
            resid_mid = h + a_scale * attn_out
            if self.mlp is not None:
                assert self.pre_mlp_norm is not None and self.mlp_scale is not None
                mlp_out, mc_raw = self.mlp(self.pre_mlp_norm(resid_mid), return_cache=True)
                mc: dict[str, torch.Tensor | None] = dict(mc_raw)
                resid_out = resid_mid + (self.branch_scale * self.mlp_scale) * mlp_out
            else:
                mc = {"mlp_gate": None, "mlp_up": None, "mlp_units": None}
                resid_out = resid_mid
            return resid_out, self._make_cache(ac, mc, resid_mid, resid_out)

        attn_inv_rms: list[torch.Tensor | None] | None
        if opens:
            attn_sources = list(banks)
            attn_inv_rms = None if bank_inv_rms is None else list(bank_inv_rms)
        else:
            assert cell_partial is not None
            attn_sources = [*banks, cell_partial]
            attn_inv_rms = None if bank_inv_rms is None else [*bank_inv_rms, None]
        x_attn = (
            attn_sources[0]
            if self.attn_router is None
            else self.attn_router(attn_sources, source_inv_rms=attn_inv_rms)
        )

        if not return_cache:
            a = a_scale * self.attn(self.pre_attn_norm(x_attn), last_only=last_only)
            if opens:
                partial = a
            else:
                assert cell_partial is not None
                partial = (cell_partial[:, -1:] if last_only else cell_partial) + a
            if self.mlp is not None:
                assert (
                    self.pre_mlp_norm is not None
                    and self.mlp_scale is not None
                    and self.mlp_router is not None
                )
                mlp_banks = [s[:, -1:] for s in banks] if last_only else banks
                mlp_inv_rms: list[torch.Tensor | None] | None
                if bank_inv_rms is None:
                    mlp_inv_rms = None
                elif last_only:
                    mlp_inv_rms = [*(r[:, -1:] for r in bank_inv_rms), None]
                else:
                    mlp_inv_rms = [*bank_inv_rms, None]
                x_mlp = self.mlp_router([*mlp_banks, partial], source_inv_rms=mlp_inv_rms)
                m = (self.branch_scale * self.mlp_scale) * self.mlp(self.pre_mlp_norm(x_mlp))
                partial = partial + m
            return partial

        attn_out, ac_raw = self.attn(self.pre_attn_norm(x_attn), return_cache=True)
        ac = dict(ac_raw)
        a = a_scale * attn_out
        if opens:
            resid_mid = a
        else:
            assert cell_partial is not None
            resid_mid = cell_partial + a
        if self.mlp is not None:
            assert (
                self.pre_mlp_norm is not None
                and self.mlp_scale is not None
                and self.mlp_router is not None
            )
            mlp_inv_rms_c: list[torch.Tensor | None] | None = (
                None if bank_inv_rms is None else [*bank_inv_rms, None]
            )
            x_mlp = self.mlp_router([*banks, resid_mid], source_inv_rms=mlp_inv_rms_c)
            mlp_out, mc_raw = self.mlp(self.pre_mlp_norm(x_mlp), return_cache=True)
            mc = dict(mc_raw)
            resid_out = resid_mid + (self.branch_scale * self.mlp_scale) * mlp_out
        else:
            mc = {"mlp_gate": None, "mlp_up": None, "mlp_units": None}
            resid_out = resid_mid
        return resid_out, self._make_cache(ac, mc, resid_mid, resid_out)


class _TrunkBase(nn.Module):
    """Shared embedding, BAR/flat residual trunk, initialization, and readout for small organisms."""

    def __init__(self, cfg: OrganismConfig, mixers: list[MixerType]) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed: nn.Embedding | None
        self.val_embed: nn.Linear | None
        if cfg.input_type == "discrete":
            assert cfg.vocab_size is not None
            self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.val_embed = None
        else:
            self.embed = None
            # Without position embeddings, x * w is collinear for every x and layer 0's RMSNorm
            # would see only sign(x); a learned bias keeps |x| visible.
            self.val_embed = nn.Linear(1, cfg.d_model, bias=not cfg.pos_embed)

        self.pos_embed: nn.Embedding | None = (
            nn.Embedding(cfg.seq_len, cfg.d_model) if cfg.pos_embed else None
        )
        self.blocks = nn.ModuleList(
            [OrganismBlock(cfg, mixer=m, layer_idx=i) for i, m in enumerate(mixers)]
        )
        self.readout_router: BlockRouter | None = (
            BlockRouter(cfg.d_model, 1 + (cfg.n_blocks or 1), eps=cfg.eps) if cfg.use_bar else None
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.output_size, bias=False)
        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        groups = group_parameters(self)
        hyperball_ids = {id(p) for p in groups["normuonh"]}
        control_ids = {id(p) for p in groups[FREE_CONTROL_GROUP]}

        for name, p in self.named_parameters():
            pid = id(p)
            if name.endswith(".qk_bilinear"):
                if p.ndim == 3:
                    eye = torch.eye(p.shape[-1], dtype=p.dtype, device=p.device)
                    p.copy_(eye.unsqueeze(0).expand_as(p))
                else:
                    nn.init.eye_(p)
            elif name.endswith(("_router.query", "_router.bias")):
                nn.init.zeros_(p)
            elif name.endswith((".attn_scale", ".mlp_scale")):
                nn.init.ones_(p)
            elif pid in hyperball_ids and p.ndim == 2:
                nn.init.normal_(p, mean=0.0, std=1.0 / math.sqrt(p.shape[1]))
            elif pid in control_ids and p.ndim == 2:
                nn.init.normal_(p, mean=0.0, std=CONTROL_LR_SCALE / math.sqrt(p.shape[1]))
            elif name == "unembed.weight":
                nn.init.normal_(p, mean=0.0, std=BASE_NORMAL_INIT_STD)
            elif name in (
                "embed.weight",
                "pos_embed.weight",
                "val_embed.weight",
                "val_embed.bias",
            ):
                nn.init.normal_(p, mean=0.0, std=1.0)

        for mod in self.modules():
            if isinstance(mod, (RMSNorm, HeadRMSNorm)) and mod.weight is not None:
                nn.init.ones_(mod.weight)

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed is not None:
            h = self.embed(x)
        else:
            assert self.val_embed is not None
            h = self.val_embed(x[..., None])

        if self.pos_embed is not None:
            seq_len = h.shape[1]
            if seq_len > self.pos_embed.num_embeddings:
                raise ValueError(
                    f"Sequence length {seq_len} exceeds pos_embed size {self.pos_embed.num_embeddings}"
                )
            if _module_has_hooks(self.pos_embed) or type(self.pos_embed) is not nn.Embedding:
                pos = self.pos_embed(torch.arange(seq_len, device=h.device))
            else:
                pos = self.pos_embed.weight[:seq_len]
            h = h + pos.unsqueeze(0)
        return h

    def _readout_logits(self, h_top: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        final_h = self.final_norm(h_top)
        ratio = self.cfg.mup_ratio
        logits = self.unembed(final_h * ratio if ratio != 1.0 else final_h)
        return logits, final_h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embed_inputs(x)
        n_layers = len(self.blocks)
        if not self.cfg.use_bar:
            for l, block in enumerate(self.blocks):
                is_last = (self.cfg.readout != "all") and (l == n_layers - 1)
                h = block([h], None, opens=True, last_only=is_last)
            h_top = h if self.cfg.readout == "all" else h[:, -1]
            return self._readout_logits(h_top)[0]

        assert self.readout_router is not None
        k_blk = self.cfg.layers_per_block or self.cfg.n_layers
        banks: list[torch.Tensor] = [h]
        cache_inv_rms = should_cache_router_inv_rms(h, 1 + (self.cfg.n_blocks or 1))
        bank_inv_rms: list[torch.Tensor] | None = (
            [compute_router_inv_rms(h, self.cfg.eps)] if cache_inv_rms else None
        )
        partial: torch.Tensor | None = None
        for l, block in enumerate(self.blocks):
            is_last = (self.cfg.readout != "all") and (l == n_layers - 1)
            opens = (l % k_blk) == 0
            partial = block(
                list(banks),
                partial,
                opens=opens,
                last_only=is_last,
                bank_inv_rms=None if bank_inv_rms is None else list(bank_inv_rms),
            )
            if (l + 1) % k_blk == 0 or l == n_layers - 1:
                assert partial is not None
                banks.append(partial)
                if bank_inv_rms is not None:
                    bank_inv_rms.append(compute_router_inv_rms(partial, self.cfg.eps))
                partial = None
        if self.cfg.readout == "all":
            h_top = self.readout_router(
                list(banks), source_inv_rms=None if bank_inv_rms is None else list(bank_inv_rms)
            )
        else:
            ro_sources = [s[:, -1:] if s.shape[1] > 1 else s for s in banks]
            ro_inv_rms: list[torch.Tensor | None] | None = (
                None
                if bank_inv_rms is None
                else [r[:, -1:] if r.shape[1] > 1 else r for r in bank_inv_rms]
            )
            h_top = self.readout_router(ro_sources, source_inv_rms=ro_inv_rms)[:, 0]
        return self._readout_logits(h_top)[0]

    def forward_with_cache(self, x: torch.Tensor) -> tuple[torch.Tensor, ModelCache]:
        h = self._embed_inputs(x)
        layer_caches: list[LayerCache] = []
        n_layers = len(self.blocks)
        if not self.cfg.use_bar:
            for block in self.blocks:
                h, lc = block([h], None, opens=True, return_cache=True)
                layer_caches.append(lc)
            h_top = h if self.cfg.readout == "all" else h[:, -1]
            out, final_h = self._readout_logits(h_top)
            return out, ModelCache(layers=layer_caches, final_hidden=final_h)

        assert self.readout_router is not None
        k_blk = self.cfg.layers_per_block or self.cfg.n_layers
        banks: list[torch.Tensor] = [h]
        cache_inv_rms = should_cache_router_inv_rms(h, 1 + (self.cfg.n_blocks or 1))
        bank_inv_rms: list[torch.Tensor] | None = (
            [compute_router_inv_rms(h, self.cfg.eps)] if cache_inv_rms else None
        )
        partial: torch.Tensor | None = None
        for l, block in enumerate(self.blocks):
            opens = (l % k_blk) == 0
            partial, lc = block(
                list(banks),
                partial,
                opens=opens,
                return_cache=True,
                bank_inv_rms=None if bank_inv_rms is None else list(bank_inv_rms),
            )
            layer_caches.append(lc)
            if (l + 1) % k_blk == 0 or l == n_layers - 1:
                assert partial is not None
                banks.append(partial)
                if bank_inv_rms is not None:
                    bank_inv_rms.append(compute_router_inv_rms(partial, self.cfg.eps))
                partial = None
        h_all = self.readout_router(
            list(banks), source_inv_rms=None if bank_inv_rms is None else list(bank_inv_rms)
        )
        h_top = h_all if self.cfg.readout == "all" else h_all[:, -1]
        out, final_h = self._readout_logits(h_top)
        return out, ModelCache(layers=layer_caches, final_hidden=final_h)


class BTGATransformer(_TrunkBase):
    """Pre-RMSNorm Bilinear Triply Gated Attention (bTGA) + SwiGLU Transformer organism."""

    def __init__(self, cfg: OrganismConfig) -> None:
        if cfg.arch != "btga":
            raise ValueError(f"BTGATransformer expects arch='btga', got {cfg.arch!r}")
        super().__init__(cfg, cfg.layer_mixers())


class HybridTransformer(_TrunkBase):
    """Pre-RMSNorm hybrid organism: repeating blocks of ``(K - 1)`` bGDN/bKDA + 1 NoPE bTGA."""

    def __init__(self, cfg: OrganismConfig) -> None:
        if cfg.arch != "hybrid":
            raise ValueError(f"HybridTransformer expects arch='hybrid', got {cfg.arch!r}")
        super().__init__(cfg, cfg.layer_mixers())


class BGDNTransformer(_TrunkBase):
    """Pre-RMSNorm pure Bilinear Gated DeltaNet (bGDN) NoPE organism."""

    def __init__(self, cfg: OrganismConfig) -> None:
        if cfg.arch != "bgdn":
            raise ValueError(f"BGDNTransformer expects arch='bgdn', got {cfg.arch!r}")
        super().__init__(cfg, cfg.layer_mixers())


class BKDATransformer(_TrunkBase):
    """Pre-RMSNorm pure Bilinear Kimi Delta Attention (bKDA) NoPE organism."""

    def __init__(self, cfg: OrganismConfig) -> None:
        if cfg.arch != "bkda":
            raise ValueError(f"BKDATransformer expects arch='bkda', got {cfg.arch!r}")
        super().__init__(cfg, cfg.layer_mixers())


def build_organism(
    cfg: OrganismConfig, *, seed: int | None = None
) -> BTGATransformer | HybridTransformer | BGDNTransformer | BKDATransformer:
    """Construct an organism from ``cfg`` with an optional deterministic seed."""
    if seed is not None:
        torch.manual_seed(seed)
    if cfg.arch == "btga":
        return BTGATransformer(cfg)
    if cfg.arch == "hybrid":
        return HybridTransformer(cfg)
    if cfg.arch == "bgdn":
        return BGDNTransformer(cfg)
    if cfg.arch == "bkda":
        return BKDATransformer(cfg)
    raise ValueError(f"Unknown arch: {cfg.arch!r}")


def count_parameters(model: nn.Module) -> int:
    """Count total parameters in ``model``."""
    return sum(p.numel() for p in model.parameters())
