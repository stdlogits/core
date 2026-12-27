"""Tests for sprout.blocks, sprout.models, and optional sprout.hf integration."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, cast

import pytest
import torch

from sprout.blocks import BlockRouter
from sprout.models import (
    BGDNTransformer,
    BTGATransformer,
    HybridTransformer,
    OrganismConfig,
    build_organism,
    count_parameters,
)


def test_import_sprout_does_not_import_optional_deps() -> None:
    code = (
        "import sys, sprout; "
        "forbidden = {'transformers', 'huggingface_hub', 'safetensors', 'datasets', 'pyarrow', 'fla', 'triton'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Unexpected optional imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_block_router_two_source_fast_path_matches_general_softmax() -> None:
    router = BlockRouter(d_model=8, n_sources=2)
    with torch.no_grad():
        router.query.copy_(torch.randn(8))
        router.bias.copy_(torch.tensor([0.3, -0.5]))

    s0 = torch.randn((2, 5, 8), dtype=torch.float64)
    s1 = torch.randn((2, 5, 8), dtype=torch.float64)
    out, w = router([s0, s1], return_weights=True)
    out_only = router([s0, s1])
    assert torch.allclose(out, out_only, atol=1e-12)
    assert w.shape == (2, 2, 5)
    assert torch.allclose(w.sum(dim=0), torch.ones((2, 5), dtype=torch.float64), atol=1e-12)

    # Compare against explicit N-source formula.
    vals = torch.stack((s0, s1), dim=0)
    dots = (vals * router.query.double()).sum(dim=-1)
    inv_rms = torch.rsqrt(vals.square().mean(dim=-1) + router.eps)
    logits = dots * inv_rms + router.bias.double()[:, None, None]
    w_ref = logits.softmax(dim=0)
    out_ref = (w_ref.unsqueeze(-1) * vals).sum(dim=0)
    assert torch.allclose(w, w_ref, atol=1e-12)
    assert torch.allclose(out, out_ref, atol=1e-12)

    # 3-source router also sums to 1.
    r3 = BlockRouter(d_model=8, n_sources=3)
    s2 = torch.randn((2, 5, 8))
    o3, w3 = r3([s0.float(), s1.float(), s2], return_weights=True)
    assert o3.shape == (2, 5, 8)
    assert torch.allclose(w3.sum(dim=0), torch.ones((2, 5)), atol=1e-6)


@pytest.mark.parametrize("arch", ["btga", "hybrid", "bgdn"])
@pytest.mark.parametrize("use_bar", [True, False])
@pytest.mark.parametrize("mlp_dim", [0, 12])
@pytest.mark.parametrize("readout", ["last", "all"])
def test_organisms_forward_and_cache_parity(
    arch: Literal["btga", "hybrid", "bgdn"],
    use_bar: bool,
    mlp_dim: int,
    readout: Literal["last", "all"],
) -> None:
    cfg = OrganismConfig(
        arch=arch,
        d_model=8,
        n_layers=4 if arch == "hybrid" else 2,
        n_heads=2,
        mlp_dim=mlp_dim,
        n_blocks=2 if arch == "hybrid" else 1,
        use_bar=use_bar,
        input_type="discrete",
        vocab_size=7,
        output_size=5,
        seq_len=9,
        causal=(arch != "btga"),
        pos_embed=(arch == "btga"),
        readout=readout,
    )
    model = build_organism(cfg, seed=123)
    model.eval()
    assert count_parameters(model) > 0

    if arch == "btga":
        assert isinstance(model, BTGATransformer)
    elif arch == "hybrid":
        assert isinstance(model, HybridTransformer)
    else:
        assert isinstance(model, BGDNTransformer)

    x = torch.randint(0, 7, (3, 9))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)

    expected_shape = (3, 9, 5) if readout == "all" else (3, 5)
    assert out.shape == expected_shape
    assert out_c.shape == expected_shape
    assert torch.allclose(out, out_c, atol=1e-5, rtol=1e-5)
    assert len(cache.layers) == cfg.n_layers

    # Verify config round-trip.
    cfg2 = OrganismConfig.from_dict(cfg.to_dict())
    assert cfg2 == cfg


@pytest.mark.parametrize("arch", ["btga", "hybrid", "bgdn"])
def test_organisms_continuous_nope_keeps_scale_visible_and_grads_finite(
    arch: Literal["btga", "hybrid", "bgdn"],
) -> None:
    cfg = OrganismConfig(
        arch=arch,
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=12,
        input_type="continuous",
        output_size=3,
        seq_len=6,
        pos_embed=False,
        causal=True,
        readout="last",
    )
    model = build_organism(cfg, seed=7)
    assert model.val_embed is not None and model.val_embed.bias is not None

    x = torch.randn((4, 6))
    y1 = model(x)
    y2 = model(2.5 * x)
    assert not torch.allclose(y1, y2, atol=1e-4)

    y1.square().mean().backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_btga_gqa_and_no_bilinear_options() -> None:
    cfg = OrganismConfig(
        arch="btga",
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_dim=16,
        vocab_size=11,
        output_size=4,
        seq_len=8,
        causal=False,
        pos_embed=True,
        use_bilinear=False,
        qk_silu=False,
        readout="all",
    )
    model = build_organism(cfg, seed=9)
    x = torch.randint(0, 11, (2, 8))
    out = model(x)
    out_c, _ = model.forward_with_cache(x)
    assert out.shape == (2, 8, 4)
    assert torch.allclose(out, out_c, atol=1e-5, rtol=1e-5)


def test_hf_sprout_forward_cache_parity_and_decay_init(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from sprout.hf import (
        SproutConfig,
        SproutForCausalLM,
        SproutGatedDeltaNet,
        convert_state_dict,
        load_sprout_checkpoint,
    )

    torch.manual_seed(0)
    cfg = SproutConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        routing_block_size=2,
        qk_silu=True,
        qk_bilinear=True,
        gdn_qk_bilinear=True,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()

    # Fresh model must NOT zero-initialize A_log / dt_bias.
    gdn_layers = [m for m in lm.modules() if isinstance(m, SproutGatedDeltaNet)]
    assert len(gdn_layers) == 2
    for gdn in gdn_layers:
        assert not torch.allclose(gdn.A_log, torch.zeros_like(gdn.A_log))
        assert not torch.allclose(gdn.dt_bias, torch.zeros_like(gdn.dt_bias))
        assert gdn.qk_bilinear is not None
        eye = torch.eye(cfg.linear_key_head_dim).unsqueeze(0).expand_as(gdn.qk_bilinear)
        assert torch.allclose(gdn.qk_bilinear, eye)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        full_out = lm(input_ids=input_ids, use_cache=False)
        assert full_out.logits is not None
        assert full_out.logits.shape == (2, 10, cfg.vocab_size)

        # Prefill 6 tokens, then decode 1 token at a time.
        prefill = lm(input_ids=input_ids[:, :6], use_cache=True)
        cache = prefill.cache
        assert cache is not None
        step_logits = [prefill.logits]
        for t in range(6, 10):
            step = lm(input_ids=input_ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = step.cache
            step_logits.append(step.logits)
        cat_logits = torch.cat([cast(torch.Tensor, s) for s in step_logits], dim=1)
        assert torch.allclose(cat_logits, full_out.logits, atol=1e-5, rtol=1e-5)

        # Prefill 4 tokens, then chunked decode of 6 tokens.
        p1 = lm(input_ids=input_ids[:, :4], use_cache=True)
        p2 = lm(input_ids=input_ids[:, 4:], cache=p1.cache, use_cache=True)
        assert p1.logits is not None and p2.logits is not None
        assert torch.allclose(torch.cat([p1.logits, p2.logits], dim=1), full_out.logits, atol=1e-5, rtol=1e-5)

    # Labels loss & backward.
    lm.train()
    out_loss = lm(input_ids=input_ids, labels=input_ids)
    assert out_loss.loss is not None and torch.isfinite(out_loss.loss)
    out_loss.loss.backward()

    # Checkpoint save & load round-trip (.safetensors and native-format .pt).
    sf_path = tmp_path / "sprout.safetensors"
    save_file({k: v.detach().cpu() for k, v in lm.state_dict().items()}, str(sf_path))
    reloaded = load_sprout_checkpoint(sf_path, config=cfg)
    reloaded.eval()
    lm.eval()
    with torch.no_grad():
        assert torch.allclose(
            cast(torch.Tensor, reloaded(input_ids=input_ids).logits),
            cast(torch.Tensor, lm(input_ids=input_ids).logits),
            atol=1e-6,
        )

    # Test convert_state_dict on a synthetic raw pretrain-format state dict.
    sd = lm.state_dict()
    raw: dict[str, torch.Tensor] = {
        "embed_tokens.weight": sd["model.embed_tokens.weight"],
        "lm_head.weight": sd["lm_head.weight"],
        "final_norm.weight": sd["model.norm.weight"],
        "readout_router.query": sd["model.readout_router.query"],
        "readout_router.bias": sd["model.readout_router.bias"],
    }
    ag_idx = 0
    for l in range(cfg.num_hidden_layers):
        src = f"blocks.{l}."
        dst = f"model.layers.{l}."
        raw[src + "attn_norm.weight"] = sd[dst + "input_layernorm.weight"]
        raw[src + "mlp_norm.weight"] = sd[dst + "post_attention_layernorm.weight"]
        raw[src + "attn_scale"] = sd[dst + "attn_scale"]
        raw[src + "mlp_scale"] = sd[dst + "mlp_scale"]
        if l > 0:
            raw[src + "attn_router.query"] = sd[dst + "attn_router.query"]
            raw[src + "attn_router.bias"] = sd[dst + "attn_router.bias"]
        raw[src + "mlp_router.query"] = sd[dst + "mlp_router.query"]
        raw[src + "mlp_router.bias"] = sd[dst + "mlp_router.bias"]
        for p in ("gate_proj", "up_proj", "down_proj"):
            raw[src + f"mlp.{p}.weight"] = sd[dst + f"mlp.{p}.weight"]
        if cfg.layer_types[l] == "linear_attention":
            for p in ("q_proj", "k_proj", "v_proj", "a_proj", "b_proj", "g_proj", "o_proj"):
                raw[src + f"attn.{p}.weight"] = sd[dst + f"linear_attn.{p}.weight"]
            raw[src + "attn.A_log"] = sd[dst + "linear_attn.A_log"]
            raw[src + "attn.dt_bias"] = sd[dst + "linear_attn.dt_bias"]
            raw[src + "attn.output_norm"] = sd[dst + "linear_attn.o_norm.weight"]
            kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            qc, kc, vc = sd[dst + "linear_attn.conv1d.weight"].split((kd, kd, vd), dim=0)
            raw[src + "attn.q_conv.weight"] = qc
            raw[src + "attn.k_conv.weight"] = kc
            raw[src + "attn.v_conv.weight"] = vc
            for h in range(cfg.linear_num_key_heads):
                raw[src + f"attn.qk_bilinear.{h}"] = sd[dst + "linear_attn.qk_bilinear"][h]
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                raw[src + f"attn.{p}.weight"] = sd[dst + f"self_attn.{p}.weight"]
            raw[f"attention_gates.{ag_idx}.weight"] = sd[dst + "self_attn.attn_gate.weight"]
            ag_idx += 1
            raw[src + "attn.q_norm.weight"] = sd[dst + "self_attn.q_norm.weight"]
            for h in range(cfg.num_attention_heads):
                raw[src + f"attn.qk_bilinear.{h}"] = sd[dst + "self_attn.qk_bilinear"][h]

    converted = convert_state_dict(raw, cfg)
    assert set(converted.keys()) == set(sd.keys())
    pt_path = tmp_path / "raw_ckpt.pt"
    torch.save({"state": raw}, pt_path)
    reloaded_pt = load_sprout_checkpoint(pt_path, config=cfg).eval()
    with torch.no_grad():
        assert torch.allclose(
            cast(torch.Tensor, reloaded_pt(input_ids=input_ids).logits),
            cast(torch.Tensor, lm(input_ids=input_ids).logits),
            atol=1e-6,
        )


def test_register_auto_is_strictly_opt_in_and_idempotent() -> None:
    code = """
import sprout
from transformers import AutoConfig
import sprout.hf as shf

# Importing sprout and sprout.hf must NOT monkey-patch transformers automatically.
assert not shf._AUTO_REGISTERED
orig = AutoConfig.from_pretrained.__func__

sprout.register_auto()
assert shf._AUTO_REGISTERED
assert AutoConfig.from_pretrained.__func__ is not orig

# Idempotent second call.
patched = AutoConfig.from_pretrained.__func__
sprout.register_auto()
assert AutoConfig.from_pretrained.__func__ is patched

cfg = AutoConfig.from_pretrained("stdlogits/sprout-1.1-btga-bgdn")
assert isinstance(cfg, shf.SproutConfig)
assert cfg.qk_bilinear is True and cfg.gdn_qk_bilinear is True

cfg_tga = AutoConfig.from_pretrained("stdlogits/sprout-1.1-tga")
assert isinstance(cfg_tga, shf.SproutConfig)
assert cfg_tga.qk_bilinear is False and cfg_tga.gdn_qk_bilinear is False
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    # Also ensure mypy/pyright sees Any import used cleanly if needed.
    _: Any = None


def test_hf_sprout_generate_with_cache_config_defaults_and_router_hooks() -> None:
    from transformers.cache_utils import DynamicCache

    from sprout.hf import (
        SproutCache,
        SproutConfig,
        SproutDecoderLayer,
        SproutForCausalLM,
        build_tokenizer,
        download_checkpoint,
        load_tokenizer,
        state_dict,
    )

    # Exported neuron-lens helpers.
    assert callable(download_checkpoint)
    assert callable(state_dict)
    assert load_tokenizer is build_tokenizer

    # SproutConfig resolves num_key_value_heads -> num_attention_heads when omitted.
    cfg_auto_kv = SproutConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        routing_block_size=2,
        dtype="float32",
    )
    assert cfg_auto_kv.num_key_value_heads == 4

    with pytest.raises(ValueError, match="divisible"):
        SproutConfig(num_attention_heads=4, num_key_value_heads=3)

    torch.manual_seed(5)
    lm = SproutForCausalLM(cfg_auto_kv).eval()
    ids = torch.randint(0, cfg_auto_kv.vocab_size, (2, 6))

    # SwiGLUMLP.act_fn exists and is nn.SiLU on every layer (relp interop).
    for layer in lm.model.layers:
        dec = cast(SproutDecoderLayer, layer)
        assert isinstance(dec.mlp.act_fn, torch.nn.SiLU)

    # Router forward hooks must receive (routed, weights) 2-tuple (neuron-lens contract).
    captured: dict[str, Any] = {}
    handles = []
    for idx, layer in enumerate(lm.model.layers):
        dec = cast(SproutDecoderLayer, layer)
        if dec.attn_router is not None:
            handles.append(
                dec.attn_router.register_forward_hook(
                    lambda _m, _inp, out, key=f"attn_{idx}": captured.__setitem__(key, out)
                )
            )
        handles.append(
            dec.mlp_router.register_forward_hook(
                lambda _m, _inp, out, key=f"mlp_{idx}": captured.__setitem__(key, out)
            )
        )
    handles.append(
        lm.model.readout_router.register_forward_hook(
            lambda _m, _inp, out: captured.__setitem__("readout", out)
        )
    )
    try:
        with torch.no_grad():
            out_dyn = lm(input_ids=ids[:1, :4], past_key_values=DynamicCache(), use_cache=True)
            assert isinstance(out_dyn.cache, SproutCache)
    finally:
        for h in handles:
            h.remove()

    assert "readout" in captured
    assert "attn_1" in captured and "mlp_0" in captured
    for key, val in captured.items():
        assert isinstance(val, tuple) and len(val) == 2, f"Router {key} did not return (routed, weights)"
        routed, weights = val
        assert routed.shape == (1, 4, cfg_auto_kv.hidden_size)
        assert weights.ndim == 3 and weights.shape[1:] == (1, 4)
        assert torch.allclose(weights.sum(dim=0), torch.ones((1, 4)), atol=1e-5)

    # generate() with default use_cache=True must work and match use_cache=False exactly.
    lm_gen: Any = lm
    with torch.no_grad():
        gen_cached = cast(torch.Tensor, lm_gen.generate(ids[:1, :4], max_new_tokens=3, do_sample=False))
        gen_uncached = cast(
            torch.Tensor, lm_gen.generate(ids[:1, :4], max_new_tokens=3, do_sample=False, use_cache=False)
        )
    assert gen_cached.shape == (1, 7)
    assert torch.equal(gen_cached, gen_uncached)


def test_wide_blocks_skip_weight_concat_and_have_act_fn() -> None:
    from sprout.blocks import BGDNMixer, BTGAAttention, SwiGLUMLP

    torch.manual_seed(13)
    d_wide = 160
    x = torch.randn((2, 6, d_wide))

    mlp = SwiGLUMLP(d_wide, 256)
    assert isinstance(mlp.act_fn, torch.nn.SiLU)
    y_mlp = mlp(x)
    y_mlp_c, _ = mlp(x, return_cache=True)
    assert torch.allclose(y_mlp, y_mlp_c, atol=1e-5)

    btga = BTGAAttention(d_wide, n_heads=4, causal=True)
    y_b = btga(x)
    y_bc, _ = btga(x, return_cache=True)
    y_blast = btga(x, last_only=True)
    assert torch.allclose(y_b, y_bc, atol=1e-5)
    assert torch.allclose(y_blast, y_b[:, -1:], atol=1e-5)

    bgdn = BGDNMixer(d_wide, n_heads=4)
    y_g = bgdn(x)
    y_gc, _ = bgdn(x, return_cache=True)
    y_glast = bgdn(x, last_only=True)
    assert torch.allclose(y_g, y_gc, atol=1e-5)
    assert torch.allclose(y_glast, y_g[:, -1:], atol=1e-5)


def test_package_build_wheel_and_sdist_metadata(tmp_path: Path) -> None:
    import tarfile
    import zipfile

    pkg_dir = Path(__file__).resolve().parents[2] / "packages" / "sprout"
    assert (pkg_dir / "README.md").is_file()
    assert (pkg_dir / "LICENSE").is_file()

    proc = subprocess.run(
        ["uv", "build", str(pkg_dir), "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    wheels = list(tmp_path.glob("sprout_lm-*.whl"))
    sdists = list(tmp_path.glob("sprout_lm-*.tar.gz"))
    assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
    assert len(sdists) == 1, f"Expected 1 sdist, found {sdists}"

    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
        meta_files = [n for n in names if n.endswith("METADATA")]
        assert meta_files
        meta = zf.read(meta_files[0]).decode("utf-8")
        assert "Name: sprout-lm" in meta
        assert any(n.endswith("LICENSE") for n in names)

    with tarfile.open(sdists[0], "r:gz") as tf:
        sdist_names = tf.getnames()
        assert any(n.endswith("/README.md") for n in sdist_names)
        assert any(n.endswith("/LICENSE") for n in sdist_names)
