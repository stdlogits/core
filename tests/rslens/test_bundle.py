"""Tests for rslens.bundle: zero-pickle .safetensors round-trip, metadata validation, and atomic overwrite."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from rslens.bundle import (
    FORMAT_VERSION,
    LensBundleMeta,
    default_rules_hash,
    load_bundle,
    load_rs_lenses,
    save_bundle,
    save_rs_lenses,
)
from rslens.metric import RSLenses


def _assert_pure_safetensors(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    assert len(raw) >= 16
    # First 8 bytes are little-endian uint64 JSON header length; no pickle protocol header (\x80\x02..5)
    header_len = struct.unpack("<Q", raw[:8])[0]
    assert 0 < header_len < len(raw)
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert isinstance(header, dict)
    assert "__metadata__" in header
    return header


def test_save_and_load_bundle_roundtrip_and_atomic_overwrite(tmp_path: Path) -> None:
    torch.manual_seed(0)
    path = tmp_path / "sub" / "lens.safetensors"
    base = torch.randn(2, 6, 6)
    # Deliberately pass a shared storage alias to verify _prepare_tensors_for_save handles it
    tensors = {
        "S_mid": base,
        "S_mid_alias": base,
        "R_out": torch.randn(2, 6, 6),
    }
    meta = LensBundleMeta(
        rules="relp",
        kind="RS",
        target_layer=1,
        skip_first=4,
        doc_weighting="equal",
        n_docs=12,
        split_half={"S_mid": [0.05, 0.08]},
        d_model=6,
        n_layers=2,
        extra={"note": "test"},
    )
    out_path = save_bundle(path, tensors, meta)
    assert out_path == path
    # No leftover temp files in directory
    assert list(path.parent.iterdir()) == [path]

    header = _assert_pure_safetensors(path)
    md = header["__metadata__"]
    assert isinstance(md, dict) and md["format"] == FORMAT_VERSION

    loaded_t, loaded_m = load_bundle(path)
    assert set(loaded_t.keys()) == set(tensors.keys())
    for k, v in tensors.items():
        assert torch.equal(loaded_t[k], v)
    assert loaded_m == meta
    assert loaded_m.rules_hash == default_rules_hash("relp")

    # Atomic overwrite with different data
    tensors2 = {"S_mid": torch.ones(2, 6, 6)}
    meta2 = LensBundleMeta(rules="standard", kind="S", d_model=6, n_layers=2, n_docs=5)
    save_bundle(path, tensors2, meta2)
    assert list(path.parent.iterdir()) == [path]
    loaded_t2, loaded_m2 = load_bundle(path)
    assert set(loaded_t2.keys()) == {"S_mid"}
    assert torch.equal(loaded_t2["S_mid"], tensors2["S_mid"])
    assert loaded_m2 == meta2
    assert loaded_m2.rules_hash == default_rules_hash("standard")


def test_bundle_rejects_bad_or_missing_format(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.safetensors"
    save_file({"x": torch.zeros(2, 2)}, str(bad_path), metadata={"format": "wrong.v0", "meta": "{}"})
    with pytest.raises(ValueError, match="Unsupported bundle format"):
        load_bundle(bad_path)

    no_meta_path = tmp_path / "nometa.safetensors"
    save_file({"x": torch.zeros(2, 2)}, str(no_meta_path))
    with pytest.raises(ValueError, match="Missing bundle metadata"):
        load_bundle(no_meta_path)


def test_save_and_load_rs_lenses_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(5)
    L, d, k = 2, 8, 4
    basis = torch.linalg.qr(torch.randn(d, k))[0].T.contiguous()
    lenses = RSLenses(
        S_mid=torch.randn(L, d, k),
        S_out=torch.randn(L, d, k),
        R_mid=torch.randn(L, d, d),
        R_out=torch.randn(L, d, d),
        cov_in=torch.eye(d).unsqueeze(0).expand(L + 1, d, d).clone(),
        cov_mid=torch.eye(d).unsqueeze(0).expand(L, d, d).clone(),
        HR_mid_out=torch.zeros(L, d, d),
        HR_mid_in=torch.zeros(L, d, d),
        HR_out_out=torch.zeros(L, d, d),
        HR_out_in=torch.zeros(L, d, d),
        HS_mid_out=torch.zeros(L, d, d),
        HS_mid_in=torch.zeros(L, k, k),
        HS_out_out=torch.zeros(L, d, d),
        HS_out_in=torch.zeros(L, k, k),
        R_in=torch.randn(L, d, d),
        R_attn=torch.randn(L, d, d),
        HR_in_out=torch.zeros(L, d, d),
        HR_in_in=torch.zeros(L, d, d),
        HR_attn_out=torch.zeros(L, d, d),
        HR_attn_in=torch.zeros(L, d, d),
        gamma_in=torch.ones(L + 1, d),
        gamma_mid=torch.ones(L, d),
        basis=basis,
        final_norm_weight=torch.ones(d),
        final_norm_centred=True,
        is_bar=True,
        is_probed=False,
        r_target_layer=L - 1,
        split_half={"S_mid": [0.1, 0.2]},
    )
    path = tmp_path / "rs_lenses.safetensors"
    save_rs_lenses(path, lenses, LensBundleMeta(rules="relp", skip_first=0, n_docs=4))
    _assert_pure_safetensors(path)

    restored, meta = load_rs_lenses(path)
    assert meta.format == FORMAT_VERSION
    assert meta.d_model == d and meta.n_layers == L
    assert torch.equal(restored.S_mid, lenses.S_mid)
    assert torch.equal(restored.S_out, lenses.S_out)
    assert torch.equal(restored.R_mid, lenses.R_mid)
    assert torch.equal(restored.R_out, lenses.R_out)
    assert restored.R_in is not None and lenses.R_in is not None and torch.equal(restored.R_in, lenses.R_in)
    assert restored.R_attn is not None and lenses.R_attn is not None and torch.equal(restored.R_attn, lenses.R_attn)
    assert restored.basis is not None and torch.equal(restored.basis, basis)
    assert restored.is_bar is True
    assert restored.is_probed is False
    assert restored.final_norm_centred is True
    assert restored.r_target_layer == L - 1
    assert restored.split_half == {"S_mid": [0.1, 0.2]}


def test_save_rs_lenses_dtype_f32_and_bar_router_weights_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(19)
    L, d = 2, 6
    lenses_f64 = RSLenses(
        S_mid=torch.randn(L, d, d, dtype=torch.float64),
        S_out=torch.randn(L, d, d, dtype=torch.float64),
        R_mid=torch.randn(L, d, d, dtype=torch.float64),
        R_out=torch.randn(L, d, d, dtype=torch.float64),
        cov_in=torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(L + 1, d, d).clone(),
        cov_mid=torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(L, d, d).clone(),
        HR_mid_out=torch.zeros(L, d, d, dtype=torch.float64),
        HR_mid_in=torch.zeros(L, d, d, dtype=torch.float64),
        HR_out_out=torch.zeros(L, d, d, dtype=torch.float64),
        HR_out_in=torch.zeros(L, d, d, dtype=torch.float64),
        HS_mid_out=torch.zeros(L, d, d, dtype=torch.float64),
        HS_mid_in=torch.zeros(L, d, d, dtype=torch.float64),
        HS_out_out=torch.zeros(L, d, d, dtype=torch.float64),
        HS_out_in=torch.zeros(L, d, d, dtype=torch.float64),
        R_in=torch.randn(L, d, d, dtype=torch.float64),
        R_attn=torch.randn(L, d, d, dtype=torch.float64),
        HR_in_out=torch.zeros(L, d, d, dtype=torch.float64),
        HR_in_in=torch.zeros(L, d, d, dtype=torch.float64),
        HR_attn_out=torch.zeros(L, d, d, dtype=torch.float64),
        HR_attn_in=torch.zeros(L, d, d, dtype=torch.float64),
        is_bar=True,
        mean_attn_rw=[None, torch.tensor([0.4, 0.6], dtype=torch.float64)],
        mean_mlp_rw=[torch.tensor([0.3, 0.7], dtype=torch.float64), None],
        mean_readout_rw=torch.tensor([0.2, 0.8], dtype=torch.float64),
    )
    path = tmp_path / "f32_bundle.safetensors"
    save_rs_lenses(path, lenses_f64, dtype=torch.float32)

    restored, _ = load_rs_lenses(path)
    assert restored.S_mid.dtype == torch.float32
    assert restored.S_out.dtype == torch.float32
    assert restored.R_mid.dtype == torch.float32
    assert restored.R_out.dtype == torch.float32
    assert restored.cov_in.dtype == torch.float32
    assert restored.R_attn is not None and restored.R_attn.dtype == torch.float32
    assert torch.allclose(restored.S_mid, lenses_f64.S_mid.float(), atol=1e-6)
    assert restored.mean_readout_rw is not None and restored.mean_readout_rw.dtype == torch.float32
    assert torch.allclose(restored.mean_readout_rw, torch.tensor([0.2, 0.8]), atol=1e-6)
    assert len(restored.mean_attn_rw) == L
    assert restored.mean_attn_rw[0] is None
    assert restored.mean_attn_rw[1] is not None and restored.mean_attn_rw[1].dtype == torch.float32
    assert len(restored.mean_mlp_rw) == L
    assert restored.mean_mlp_rw[0] is not None and restored.mean_mlp_rw[1] is None


def test_bundle_meta_nan_split_half_is_strict_rfc8259_json() -> None:
    import json
    import math

    meta = LensBundleMeta(
        kind="RS",
        d_model=8,
        n_layers=2,
        split_half={"R_mid": [float("nan"), 0.125], "HS_out_out": [float("inf"), float("nan")]},
    )
    raw = meta.to_metadata()
    assert "NaN" not in raw["meta"] and "Infinity" not in raw["meta"]
    parsed = json.loads(raw["meta"])
    assert parsed["split_half"]["R_mid"] == [None, 0.125]
    assert parsed["split_half"]["HS_out_out"] == [None, None]
    restored = LensBundleMeta.from_metadata(raw)
    assert math.isnan(restored.split_half["R_mid"][0])
    assert restored.split_half["R_mid"][1] == pytest.approx(0.125)
    assert all(math.isnan(x) for x in restored.split_half["HS_out_out"])

