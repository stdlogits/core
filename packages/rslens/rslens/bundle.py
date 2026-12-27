"""Zero-pickle canonical ``.safetensors`` lens bundle contract (``stdlogits.lens.v1``)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from relp.rules import RELP_RULES
from safetensors import safe_open
from safetensors.torch import save_file

from rslens.metric import RSLenses

FORMAT_VERSION: str = "stdlogits.lens.v1"


def default_rules_hash(rules: str = "relp") -> str:
    """Deterministic short SHA-256 fingerprint of the derivative ruleset."""
    payload: dict[str, Any] = dict(RELP_RULES) if rules == "relp" else {"rules": str(rules)}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class LensBundleMeta:
    """Structured metadata stored as JSON in a ``.safetensors`` bundle's ``__metadata__``."""

    format: str = FORMAT_VERSION
    rules: str = "relp"
    rules_hash: str = ""
    kind: str = "RS"
    target_layer: int | None = None
    skip_first: int = 16
    doc_weighting: str = "positions"
    n_docs: int = 0
    split_half: dict[str, list[float]] = field(default_factory=dict)
    d_model: int = 0
    n_layers: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rules_hash:
            self.rules_hash = default_rules_hash(self.rules)

    def to_metadata(self) -> dict[str, str]:
        """Serialize to safetensors ``__metadata__`` string dict (strict RFC 8259 JSON, no bare ``NaN``)."""
        if self.format != FORMAT_VERSION:
            raise ValueError(f"Unsupported bundle format {self.format!r}; expected {FORMAT_VERSION!r}")
        payload = asdict(self)
        payload["split_half"] = {
            str(k): [None if (not math.isfinite(float(x))) else float(x) for x in v]
            for k, v in self.split_half.items()
        }
        return {
            "format": self.format,
            "meta": json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False),
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, str] | None) -> LensBundleMeta:
        """Validate and deserialize from safetensors ``__metadata__``."""
        if not metadata:
            raise ValueError(f"Missing bundle metadata; expected format {FORMAT_VERSION!r}")
        fmt = metadata.get("format")
        if fmt != FORMAT_VERSION:
            raise ValueError(f"Unsupported bundle format {fmt!r}; expected {FORMAT_VERSION!r}")
        raw_meta = metadata.get("meta")
        if raw_meta is None:
            raise ValueError("Bundle metadata is missing required 'meta' JSON entry")
        data = json.loads(raw_meta)
        if not isinstance(data, dict):
            raise ValueError("Bundle 'meta' JSON must decode to an object")
        if data.get("format") != FORMAT_VERSION:
            raise ValueError(f"Inner metadata format {data.get('format')!r} != {FORMAT_VERSION!r}")
        return cls(
            format=str(data["format"]),
            rules=str(data.get("rules", "relp")),
            rules_hash=str(data.get("rules_hash", "")),
            kind=str(data.get("kind", "RS")),
            target_layer=None if data.get("target_layer") is None else int(data["target_layer"]),
            skip_first=int(data.get("skip_first", 16)),
            doc_weighting=str(data.get("doc_weighting", "positions")),
            n_docs=int(data.get("n_docs", 0)),
            split_half={
                str(k): [float("nan") if x is None else float(x) for x in v]
                for k, v in dict(data.get("split_half", {})).items()
            },
            d_model=int(data.get("d_model", 0)),
            n_layers=int(data.get("n_layers", 0)),
            extra=dict(data.get("extra", {})),
        )


def _prepare_tensors_for_save(
    tensors: Mapping[str, torch.Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Detach to contiguous CPU tensors, optionally cast floats to ``dtype``, and clone aliased storage."""
    seen_ptrs: set[int] = set()
    clean: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        t = tensor.detach()
        if dtype is not None and t.is_floating_point() and t.dtype != dtype:
            if dtype.itemsize <= t.dtype.itemsize and not (t.device.type == "mps" and dtype == torch.float64):
                t = t.to(dtype=dtype).cpu().contiguous()
            else:
                t = t.cpu().to(dtype=dtype).contiguous()
        else:
            t = t.cpu().contiguous()
        if t.numel() > 0:
            sptr = int(t.untyped_storage().data_ptr())
            if sptr in seen_ptrs:
                t = t.clone()
            seen_ptrs.add(int(t.untyped_storage().data_ptr()))
        clean[str(name)] = t
    return clean


def save_bundle(
    path: Path | str,
    tensors: Mapping[str, torch.Tensor],
    meta: LensBundleMeta,
    *,
    dtype: torch.dtype | None = None,
) -> Path:
    """Atomically write a zero-pickle ``.safetensors`` lens bundle with validated metadata."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    metadata = meta.to_metadata()
    clean = _prepare_tensors_for_save(tensors, dtype=dtype)

    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    try:
        save_file(clean, tmp_name, metadata=metadata)
        os.replace(tmp_name, dest)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest


def load_bundle(
    path: Path | str,
    *,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, torch.Tensor], LensBundleMeta]:
    """Load a ``.safetensors`` lens bundle and validate ``format == 'stdlogits.lens.v1'``."""
    src = Path(path)
    dev = torch.device(device)
    load_dev = "cpu" if dev.type == "mps" else str(dev)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src), framework="pt", device=load_dev) as handle:
        meta = LensBundleMeta.from_metadata(handle.metadata())
        for key in handle.keys():
            t = handle.get_tensor(key)
            if dev.type == "mps":
                t = (t.float() if t.dtype == torch.float64 else t).to(dev)
            tensors[key] = t
    return tensors, meta


def save_rs_lenses(
    path: Path | str,
    lenses: RSLenses,
    meta: LensBundleMeta | None = None,
    *,
    dtype: torch.dtype | None = None,
) -> Path:
    """Serialize an :class:`RSLenses` wrapper to a ``stdlogits.lens.v1`` ``.safetensors`` bundle."""
    tensors: dict[str, torch.Tensor] = {
        "S_mid": lenses.S_mid,
        "S_out": lenses.S_out,
        "R_mid": lenses.R_mid,
        "R_out": lenses.R_out,
        "cov_in": lenses.cov_in,
        "cov_mid": lenses.cov_mid,
        "HR_mid_out": lenses.HR_mid_out,
        "HR_mid_in": lenses.HR_mid_in,
        "HR_out_out": lenses.HR_out_out,
        "HR_out_in": lenses.HR_out_in,
        "HS_mid_out": lenses.HS_mid_out,
        "HS_mid_in": lenses.HS_mid_in,
        "HS_out_out": lenses.HS_out_out,
        "HS_out_in": lenses.HS_out_in,
    }
    optional_fields = (
        ("R_in", lenses.R_in),
        ("R_attn", lenses.R_attn),
        ("HR_in_out", lenses.HR_in_out),
        ("HR_in_in", lenses.HR_in_in),
        ("HR_attn_out", lenses.HR_attn_out),
        ("HR_attn_in", lenses.HR_attn_in),
        ("gamma_in", lenses.gamma_in),
        ("gamma_mid", lenses.gamma_mid),
        ("basis", lenses.basis),
        ("final_norm_weight", lenses.final_norm_weight),
        ("mean_readout_rw", lenses.mean_readout_rw),
    )
    for name, val in optional_fields:
        if val is not None:
            tensors[name] = val
    for l_idx, rw in enumerate(lenses.mean_attn_rw):
        if rw is not None:
            tensors[f"mean_attn_rw.{l_idx}"] = rw
    for l_idx, rw in enumerate(lenses.mean_mlp_rw):
        if rw is not None:
            tensors[f"mean_mlp_rw.{l_idx}"] = rw

    extra_flags: dict[str, Any] = {
        "is_bar": bool(lenses.is_bar),
        "is_probed": bool(lenses.is_probed),
        "final_norm_centred": bool(lenses.final_norm_centred),
        "r_target_layer": lenses.r_target_layer,
    }
    if lenses.mean_attn_rw:
        extra_flags["has_mean_attn_rw"] = True
    if lenses.mean_mlp_rw:
        extra_flags["has_mean_mlp_rw"] = True
    if meta is None:
        bundle_meta = LensBundleMeta(
            kind="RS",
            target_layer=lenses.r_target_layer,
            split_half={k: list(v) for k, v in lenses.split_half.items()},
            d_model=lenses.d_model,
            n_layers=lenses.n_layers,
            extra=extra_flags,
        )
    else:
        bundle_meta = LensBundleMeta(
            format=meta.format,
            rules=meta.rules,
            rules_hash=meta.rules_hash,
            kind=meta.kind,
            target_layer=lenses.r_target_layer if meta.target_layer is None else meta.target_layer,
            skip_first=meta.skip_first,
            doc_weighting=meta.doc_weighting,
            n_docs=meta.n_docs,
            split_half=dict(meta.split_half) if meta.split_half else {k: list(v) for k, v in lenses.split_half.items()},
            d_model=lenses.d_model if meta.d_model == 0 else meta.d_model,
            n_layers=lenses.n_layers if meta.n_layers == 0 else meta.n_layers,
            extra={**meta.extra, **extra_flags},
        )
    return save_bundle(path, tensors, bundle_meta, dtype=dtype)


def load_rs_lenses(
    path: Path | str,
    *,
    device: torch.device | str = "cpu",
) -> tuple[RSLenses, LensBundleMeta]:
    """Load an :class:`RSLenses` wrapper and its :class:`LensBundleMeta` from a ``.safetensors`` bundle."""
    tensors, meta = load_bundle(path, device=device)
    required = (
        "S_mid",
        "S_out",
        "R_mid",
        "R_out",
        "cov_in",
        "cov_mid",
        "HR_mid_out",
        "HR_mid_in",
        "HR_out_out",
        "HR_out_in",
        "HS_mid_out",
        "HS_mid_in",
        "HS_out_out",
        "HS_out_in",
    )
    missing = [k for k in required if k not in tensors]
    if missing:
        raise ValueError(f"RSLenses bundle missing required tensors: {missing}")

    extra = meta.extra
    n_layers = int(tensors["S_mid"].shape[0])
    mean_attn_rw: list[torch.Tensor | None] = (
        [tensors.get(f"mean_attn_rw.{l_idx}") for l_idx in range(n_layers)]
        if extra.get("has_mean_attn_rw") or any(k.startswith("mean_attn_rw.") for k in tensors)
        else []
    )
    mean_mlp_rw: list[torch.Tensor | None] = (
        [tensors.get(f"mean_mlp_rw.{l_idx}") for l_idx in range(n_layers)]
        if extra.get("has_mean_mlp_rw") or any(k.startswith("mean_mlp_rw.") for k in tensors)
        else []
    )
    lenses = RSLenses(
        S_mid=tensors["S_mid"],
        S_out=tensors["S_out"],
        R_mid=tensors["R_mid"],
        R_out=tensors["R_out"],
        cov_in=tensors["cov_in"],
        cov_mid=tensors["cov_mid"],
        HR_mid_out=tensors["HR_mid_out"],
        HR_mid_in=tensors["HR_mid_in"],
        HR_out_out=tensors["HR_out_out"],
        HR_out_in=tensors["HR_out_in"],
        HS_mid_out=tensors["HS_mid_out"],
        HS_mid_in=tensors["HS_mid_in"],
        HS_out_out=tensors["HS_out_out"],
        HS_out_in=tensors["HS_out_in"],
        R_in=tensors.get("R_in"),
        R_attn=tensors.get("R_attn"),
        HR_in_out=tensors.get("HR_in_out"),
        HR_in_in=tensors.get("HR_in_in"),
        HR_attn_out=tensors.get("HR_attn_out"),
        HR_attn_in=tensors.get("HR_attn_in"),
        gamma_in=tensors.get("gamma_in"),
        gamma_mid=tensors.get("gamma_mid"),
        basis=tensors.get("basis"),
        final_norm_weight=tensors.get("final_norm_weight"),
        final_norm_centred=bool(extra.get("final_norm_centred", False)),
        is_bar=bool(extra.get("is_bar", False)),
        is_probed=bool(extra.get("is_probed", False)),
        r_target_layer=extra.get("r_target_layer", meta.target_layer),
        split_half={k: list(v) for k, v in meta.split_half.items()},
        mean_attn_rw=mean_attn_rw,
        mean_mlp_rw=mean_mlp_rw,
        mean_readout_rw=tensors.get("mean_readout_rw"),
    )
    return lenses, meta


__all__ = [
    "FORMAT_VERSION",
    "LensBundleMeta",
    "default_rules_hash",
    "load_bundle",
    "load_rs_lenses",
    "save_bundle",
    "save_rs_lenses",
]
