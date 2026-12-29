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
        "forbidden = {'transformers', 'huggingface_hub', 'safetensors', 'datasets', 'pyarrow', 'fla'}; "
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

cfg = AutoConfig.from_pretrained("stdlogits/sprout-1.1-btga-bgdn-micro")
assert isinstance(cfg, shf.SproutConfig)
assert cfg.qk_bilinear is True and cfg.gdn_qk_bilinear is True
assert cfg.hidden_size == 1536 and cfg.intermediate_size == 6656

cfg_nano = AutoConfig.from_pretrained("stdlogits/sprout-1.1-btga-bgdn-nano")
assert cfg_nano.hidden_size == 1152 and cfg_nano.intermediate_size == 4992

cfg_pico = AutoConfig.from_pretrained("stdlogits/sprout-1.1-btga-bgdn-pico")
assert cfg_pico.hidden_size == 768 and cfg_pico.intermediate_size == 3328

cfg_tga = AutoConfig.from_pretrained("stdlogits/sprout-1.1-tga-micro")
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


def test_block_router_n_source_no_stack_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from sprout.blocks import _route_cuda_for

    torch.manual_seed(21)
    d_model = 12
    router = BlockRouter(d_model=d_model, n_sources=4)
    with torch.no_grad():
        router.query.copy_(torch.randn(d_model))
        router.bias.copy_(torch.randn(4))

    # Small FP64 training uses the fast stacked autograd path with exact parity, while BF16
    # training and no_grad inference never materialize a [N, B, T, d_model] stack.
    sources_f64 = [torch.randn((2, 5, d_model), dtype=torch.float64, requires_grad=True) for _ in range(4)]
    orig_stack = torch.stack
    stacked_ndims: list[tuple[int, ...]] = []

    def tracking_stack(tensors: Any, dim: int = 0, **kwargs: Any) -> torch.Tensor:
        res = orig_stack(tensors, dim=dim, **kwargs)
        stacked_ndims.append(tuple(res.shape))
        return res

    monkeypatch.setattr(torch, "stack", tracking_stack)
    out, weights = router(sources_f64, return_weights=True)
    assert stacked_ndims == [(4, 2, 5, d_model)]

    stacked_ndims.clear()
    sources_bf16_tr = [s.detach().to(torch.bfloat16).requires_grad_(True) for s in sources_f64]
    router(sources_bf16_tr, return_weights=True)
    assert stacked_ndims == []

    with torch.no_grad():
        router([s.detach() for s in sources_f64], return_weights=True)
    monkeypatch.undo()

    # BF16 training never stacks [N, B, T, d_model]; inference path only stacks [N, B, T] logits.
    assert stacked_ndims == [(4, 2, 5)]
    assert out.dtype == torch.float64
    assert weights.dtype == torch.float64

    vals = torch.stack([s.detach() for s in sources_f64], dim=0)
    dots = (vals * router.query.double()).sum(dim=-1)
    inv_rms = torch.rsqrt(vals.square().mean(dim=-1) + router.eps)
    logits = dots * inv_rms + router.bias.double()[:, None, None]
    w_ref = logits.softmax(dim=0)
    out_ref = (w_ref.unsqueeze(-1) * vals).sum(dim=0)
    assert torch.allclose(weights, w_ref, atol=1e-12)
    assert torch.allclose(out, out_ref, atol=1e-12)

    out.square().mean().backward()
    for s in sources_f64:
        assert s.grad is not None and torch.isfinite(s.grad).all()

    # BF16 preserves dtype cleanly.
    sources_bf16 = [s.detach().to(torch.bfloat16) for s in sources_f64]
    out_bf16, w_bf16 = router(sources_bf16, return_weights=True)
    assert out_bf16.dtype == torch.bfloat16
    assert w_bf16.dtype == torch.float32
    assert torch.allclose(out_bf16.float(), out_ref.float(), atol=5e-2, rtol=5e-2)

    # Arity-keyed CUDA compiled helper caches distinct callables per n_sources.
    assert _route_cuda_for(2) is _route_cuda_for(2)
    assert _route_cuda_for(2) is not _route_cuda_for(4)


@pytest.mark.parametrize("d_model,mlp_dim", [(32, 64), (160, 256)])
def test_swiglu_mlp_native_dtype_no_fp32_upcast(d_model: int, mlp_dim: int) -> None:
    import torch.nn.functional as F

    from sprout.blocks import SwiGLUMLP

    torch.manual_seed(33)
    mlp = SwiGLUMLP(d_model, mlp_dim).to(torch.bfloat16)
    x = torch.randn((2, 7, d_model), dtype=torch.bfloat16)

    seen_act_dtypes: list[torch.dtype] = []
    handle = mlp.act_fn.register_forward_hook(lambda _m, inp, _out: seen_act_dtypes.append(inp[0].dtype))
    try:
        y, cache = mlp(x, return_cache=True)
    finally:
        handle.remove()

    assert seen_act_dtypes == [torch.bfloat16]
    assert y.dtype == torch.bfloat16
    assert cache["mlp_units"].dtype == torch.bfloat16
    expected_units = F.silu(cache["mlp_gate"]) * cache["mlp_up"]
    assert torch.equal(cache["mlp_units"], expected_units)


def test_hf_gdn_defers_gates_to_fla_with_prev_state(monkeypatch: pytest.MonkeyPatch) -> None:
    import sprout.hf as hf_mod
    from sprout.hf import SproutCache, SproutConfig, SproutGatedDeltaNet

    torch.manual_seed(91)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        routing_block_size=1,
        dtype="float32",
    )
    layer = SproutGatedDeltaNet(cfg, layer_idx=0).eval()

    # Prefill 3 tokens to populate conv + recurrent cache state.
    cache_ref = SproutCache(num_layers=1)
    cache_def = SproutCache(num_layers=1)
    x_pre = torch.randn((1, 3, 64))
    with torch.no_grad():
        layer(x_pre, past_key_values=cache_ref)
        layer(x_pre, past_key_values=cache_def)
    assert cache_def.recurrent_states[0] is not None

    # Decode 1 token with prev_state is not None: reference (no FLA) vs deferred-gate path.
    x_tok = torch.randn((1, 1, 64))
    with torch.no_grad():
        y_ref = layer(x_tok, past_key_values=cache_ref)

    decay_calls = 0
    orig_gdn_decay = hf_mod.gdn_decay
    orig_gdn_rec = hf_mod.gdn_recurrence
    rec_kwargs: list[dict[str, Any]] = []

    def spy_gdn_decay(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal decay_calls
        decay_calls += 1
        return orig_gdn_decay(*args, **kwargs)

    def spy_gdn_rec(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
        rec_kwargs.append({"beta_h": args[4], **kwargs})
        return orig_gdn_rec(*args, **kwargs)

    monkeypatch.setattr(hf_mod, "should_use_fla_gdn", lambda _dev, _t, _d: True)
    monkeypatch.setattr(hf_mod, "gdn_decay", spy_gdn_decay)
    monkeypatch.setattr(hf_mod, "gdn_recurrence", spy_gdn_rec)

    with torch.no_grad():
        y_def = layer(x_tok, past_key_values=cache_def)

    assert decay_calls == 0, "gdn_decay must not run eagerly when defer_gates_to_fla is True"
    assert len(rec_kwargs) == 1
    assert rec_kwargs[0]["initial_state"] is not None
    assert rec_kwargs[0]["decay_h"] is None
    assert rec_kwargs[0]["beta_h"] is None
    assert rec_kwargs[0]["raw_decay"] is not None
    assert rec_kwargs[0]["b_logits"] is not None
    assert torch.allclose(y_def, y_ref, atol=1e-6)


def test_load_sprout_checkpoint_keeps_gdn_decay_fp32(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from sprout.hf import SproutConfig, SproutForCausalLM, SproutGatedDeltaNet, load_sprout_checkpoint

    torch.manual_seed(41)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        routing_block_size=2,
        dtype="bfloat16",
    )
    lm = SproutForCausalLM(cfg).eval()
    sf_path = tmp_path / "sprout_fp32.safetensors"
    save_file({k: v.detach().cpu() for k, v in lm.state_dict().items()}, str(sf_path))

    loaded = load_sprout_checkpoint(sf_path, config=cfg, dtype=torch.bfloat16).eval()
    assert loaded.model.embed_tokens.weight.dtype == torch.bfloat16
    assert loaded.lm_head.weight.dtype == torch.bfloat16
    gdn_layers = [m for m in loaded.modules() if isinstance(m, SproutGatedDeltaNet)]
    assert len(gdn_layers) == 1
    for gdn in gdn_layers:
        assert gdn.A_log.dtype == torch.float32
        assert gdn.dt_bias.dtype == torch.float32
        assert gdn.q_proj.weight.dtype == torch.bfloat16

    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    with torch.no_grad():
        out = loaded(input_ids=ids)
    assert out.logits is not None and out.logits.dtype == torch.bfloat16
    assert torch.isfinite(out.logits).all()


@pytest.mark.parametrize("n_sources", [2, 3, 6])
def test_block_router_bf16_autograd_saves_zero_fp32_btd_tensors(n_sources: int) -> None:
    """BF16 BlockRouter training must save 0 FP32 [B, T, d] tensors (0 extra bank copies)."""
    torch.manual_seed(111 + n_sources)
    B, T, D = 2, 12, 32
    router = BlockRouter(d_model=D, n_sources=n_sources).to(torch.bfloat16)
    with torch.no_grad():
        router.query.copy_(torch.randn(D, dtype=torch.bfloat16))
        router.bias.copy_(torch.randn(n_sources, dtype=torch.bfloat16))

    sources = [
        torch.randn((B, T, D), dtype=torch.bfloat16, requires_grad=True) for _ in range(n_sources)
    ]
    input_ptrs = {s.untyped_storage().data_ptr() for s in sources}

    saved_by_storage: dict[int, tuple[tuple[int, ...], torch.dtype]] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        ptr = t.untyped_storage().data_ptr()
        saved_by_storage.setdefault(ptr, (tuple(t.shape), t.dtype))
        return t

    def unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out, weights = router(sources, return_weights=True)

    assert out.dtype == torch.bfloat16
    assert weights.dtype == torch.float32

    # Zero FP32 [B, T, D] tensors saved; every saved [B, T, D] tensor is an original BF16 input.
    fp32_btd = [
        info
        for info in saved_by_storage.values()
        if info[1] == torch.float32 and info[0] == (B, T, D)
    ]
    assert fp32_btd == [], f"Unexpected FP32 [B, T, D] saved tensors: {fp32_btd}"
    extra_btd = [
        (ptr, info)
        for ptr, info in saved_by_storage.items()
        if info[0] == (B, T, D) and ptr not in input_ptrs
    ]
    assert extra_btd == [], f"Unexpected extra [B, T, D] saved storages: {extra_btd}"

    loss = out.float().square().mean() + 0.1 * weights.square().mean()
    loss.backward()
    assert router.query.grad is not None and router.query.grad.dtype == torch.bfloat16
    assert router.bias.grad is not None and router.bias.grad.dtype == torch.bfloat16
    assert torch.isfinite(router.query.grad).all()
    assert torch.isfinite(router.bias.grad).all()
    for s in sources:
        assert s.grad is not None and s.grad.dtype == torch.bfloat16
        assert torch.isfinite(s.grad).all()


@pytest.mark.parametrize("n_sources", [2, 3, 6])
@pytest.mark.parametrize("with_bias", [True, False])
def test_block_router_fp64_gradcheck_and_analytical_parity(
    n_sources: int, with_bias: bool
) -> None:
    from sprout.blocks import _BlockRouterFn, _route_impl

    torch.manual_seed(121 + n_sources * 10 + int(with_bias))
    B, T, D = 2, 3, 5
    eps = 1e-6
    query = torch.randn(D, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(n_sources, dtype=torch.float64, requires_grad=True) if with_bias else None
    sources = [
        torch.randn((B, T, D), dtype=torch.float64, requires_grad=True) for _ in range(n_sources)
    ]

    def fn_both(q: torch.Tensor, *rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if with_bias:
            b, srcs = rest[0], rest[1:]
        else:
            b, srcs = None, rest
        return cast(
            tuple[torch.Tensor, torch.Tensor], _BlockRouterFn.apply(q, b, eps, *srcs)
        )

    inputs = (query, bias, *sources) if bias is not None else (query, *sources)
    assert torch.autograd.gradcheck(fn_both, inputs, eps=1e-6, atol=1e-6, rtol=1e-5)

    # Also verify gradcheck through routed-only (grad_weights=None) and weights-only (grad_out=None).
    assert torch.autograd.gradcheck(
        lambda *args: fn_both(*args)[0], inputs, eps=1e-6, atol=1e-6, rtol=1e-5
    )
    assert torch.autograd.gradcheck(
        lambda *args: fn_both(*args)[1], inputs, eps=1e-6, atol=1e-6, rtol=1e-5
    )

    # Analytical parity vs pure autograd _route_impl.
    q_ref = query.detach().clone().requires_grad_(True)
    b_ref = (
        bias.detach().clone().requires_grad_(True)
        if bias is not None
        else torch.zeros(n_sources, dtype=torch.float64)
    )
    s_ref = [s.detach().clone().requires_grad_(True) for s in sources]
    out_ref, w_ref = _route_impl(q_ref, b_ref, eps, *s_ref)
    g_out = torch.randn_like(out_ref)
    g_w = torch.randn_like(w_ref)
    (out_ref * g_out).sum().add((w_ref * g_w).sum()).backward()

    q_fn = query.detach().clone().requires_grad_(True)
    b_fn = bias.detach().clone().requires_grad_(True) if bias is not None else None
    s_fn = [s.detach().clone().requires_grad_(True) for s in sources]
    out_fn, w_fn = cast(
        tuple[torch.Tensor, torch.Tensor], _BlockRouterFn.apply(q_fn, b_fn, eps, *s_fn)
    )
    assert torch.allclose(out_fn, out_ref, atol=1e-12)
    assert torch.allclose(w_fn, w_ref, atol=1e-12)
    (out_fn * g_out).sum().add((w_fn * g_w).sum()).backward()

    assert q_fn.grad is not None and q_ref.grad is not None
    assert torch.allclose(q_fn.grad, q_ref.grad, atol=1e-12)
    if b_fn is not None:
        assert b_fn.grad is not None and b_ref.grad is not None
        assert torch.allclose(b_fn.grad, b_ref.grad, atol=1e-12)
    for sf, sr in zip(s_fn, s_ref):
        assert sf.grad is not None and sr.grad is not None
        assert torch.allclose(sf.grad, sr.grad, atol=1e-12)


def test_hf_sprout_tie_word_embeddings_and_checkpoint_load(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from sprout.hf import (
        SproutConfig,
        SproutForCausalLM,
        convert_state_dict,
        load_sprout_checkpoint,
    )

    # routing_block_size <= 0 must raise ValueError.
    with pytest.raises(ValueError, match="routing_block_size"):
        SproutConfig(routing_block_size=0)
    with pytest.raises(ValueError, match="routing_block_size"):
        SproutConfig(routing_block_size=-2)

    base_kwargs: dict[str, Any] = {
        "vocab_size": 48,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "routing_block_size": 2,
        "dtype": "float32",
    }

    # Untied remains untied.
    cfg_untied = SproutConfig(**base_kwargs, tie_word_embeddings=False)
    lm_untied = SproutForCausalLM(cfg_untied).eval()
    assert lm_untied.lm_head.weight is not lm_untied.model.embed_tokens.weight

    # Tied ties lm_head.weight and model.embed_tokens.weight.
    torch.manual_seed(131)
    cfg_tied = SproutConfig(**base_kwargs, tie_word_embeddings=True)
    lm_tied = SproutForCausalLM(cfg_tied).eval()
    assert lm_tied.lm_head.weight is lm_tied.model.embed_tokens.weight

    ids = torch.randint(0, cfg_tied.vocab_size, (2, 6))
    with torch.no_grad():
        ref_logits = cast(torch.Tensor, lm_tied(input_ids=ids).logits)

    # Safetensors checkpoint omitting lm_head.weight (canonical tied-weight save).
    tied_sd = {
        k: v.detach().cpu() for k, v in lm_tied.state_dict().items() if k != "lm_head.weight"
    }
    sf_path = tmp_path / "tied.safetensors"
    save_file(tied_sd, str(sf_path))

    loaded_cpu = load_sprout_checkpoint(sf_path, config=cfg_tied, device="cpu").eval()
    assert loaded_cpu.model.embed_tokens.weight is loaded_cpu.lm_head.weight
    with torch.no_grad():
        assert torch.allclose(
            cast(torch.Tensor, loaded_cpu(input_ids=ids).logits), ref_logits, atol=1e-6
        )

    if torch.backends.mps.is_available():
        loaded_mps = load_sprout_checkpoint(sf_path, config=cfg_tied, device="mps").eval()
        assert loaded_mps.model.embed_tokens.weight is loaded_mps.lm_head.weight
        assert loaded_mps.lm_head.weight.device.type == "mps"

    # Untied config MUST fail if lm_head.weight is missing.
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        load_sprout_checkpoint(sf_path, config=cfg_untied)

    # Native raw pretrain state dict omitting lm_head.weight when tie_word_embeddings=True.
    sd = lm_tied.state_dict()
    raw: dict[str, torch.Tensor] = {
        "embed_tokens.weight": sd["model.embed_tokens.weight"],
        "final_norm.weight": sd["model.norm.weight"],
        "readout_router.query": sd["model.readout_router.query"],
        "readout_router.bias": sd["model.readout_router.bias"],
    }
    ag_idx = 0
    for l in range(cfg_tied.num_hidden_layers):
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
        if cfg_tied.layer_types[l] == "linear_attention":
            for p in ("q_proj", "k_proj", "v_proj", "a_proj", "b_proj", "g_proj", "o_proj"):
                raw[src + f"attn.{p}.weight"] = sd[dst + f"linear_attn.{p}.weight"]
            raw[src + "attn.A_log"] = sd[dst + "linear_attn.A_log"]
            raw[src + "attn.dt_bias"] = sd[dst + "linear_attn.dt_bias"]
            raw[src + "attn.output_norm"] = sd[dst + "linear_attn.o_norm.weight"]
            kd = cfg_tied.linear_num_key_heads * cfg_tied.linear_key_head_dim
            vd = cfg_tied.linear_num_value_heads * cfg_tied.linear_value_head_dim
            qc, kc, vc = sd[dst + "linear_attn.conv1d.weight"].split((kd, kd, vd), dim=0)
            raw[src + "attn.q_conv.weight"] = qc
            raw[src + "attn.k_conv.weight"] = kc
            raw[src + "attn.v_conv.weight"] = vc
            raw[src + "attn.qk_bilinear"] = sd[dst + "linear_attn.qk_bilinear"]
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                raw[src + f"attn.{p}.weight"] = sd[dst + f"self_attn.{p}.weight"]
            raw[f"attention_gates.{ag_idx}.weight"] = sd[dst + "self_attn.attn_gate.weight"]
            ag_idx += 1
            raw[src + "attn.q_norm.weight"] = sd[dst + "self_attn.q_norm.weight"]
            raw[src + "attn.qk_bilinear"] = sd[dst + "self_attn.qk_bilinear"]

    converted = convert_state_dict(raw, cfg_tied)
    assert "lm_head.weight" not in converted
    pt_path = tmp_path / "raw_tied.pt"
    torch.save({"state": raw}, pt_path)
    loaded_pt = load_sprout_checkpoint(pt_path, config=cfg_tied, device="cpu").eval()
    assert loaded_pt.model.embed_tokens.weight is loaded_pt.lm_head.weight
    with torch.no_grad():
        assert torch.allclose(
            cast(torch.Tensor, loaded_pt(input_ids=ids).logits), ref_logits, atol=1e-6
        )


def test_hf_sprout_cache_geometric_growth_crop_and_gqa_sdpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    torch.manual_seed(141)
    # 1. SproutCache geometric buffer growth, zero reallocation inside capacity, crop, and readonly.
    cache = SproutCache(num_layers=2, initial_capacity=8)
    k_all = torch.randn(2, 2, 12, 8)
    v_all = torch.randn(2, 2, 12, 8)

    k_v, v_v = cache.update(k_all[:, :, :4], v_all[:, :, :4], layer_idx=0)
    assert k_v.shape == (2, 2, 4, 8)
    assert cache.get_seq_length(0) == 4
    assert cache._k_bufs[0] is not None and cache._k_bufs[0].shape[-2] == 8
    ptr_cap8 = cache._k_bufs[0].untyped_storage().data_ptr()

    # Decode tokens 4..7 within capacity=8 -> ZERO reallocations.
    for t in range(4, 8):
        k_v, v_v = cache.update(k_all[:, :, t : t + 1], v_all[:, :, t : t + 1], layer_idx=0)
        assert cache._k_bufs[0].untyped_storage().data_ptr() == ptr_cap8
        assert k_v.untyped_storage().data_ptr() == ptr_cap8
        assert torch.equal(k_v, k_all[:, :, : t + 1])
        assert torch.equal(v_v, v_all[:, :, : t + 1])

    # Token 8 triggers geometric doubling 8 -> 16 and preserves prefix identically.
    k_v, v_v = cache.update(k_all[:, :, 8:9], v_all[:, :, 8:9], layer_idx=0)
    assert cache._k_bufs[0].shape[-2] == 16
    assert k_v.shape == (2, 2, 9, 8)
    assert torch.equal(k_v, k_all[:, :, :9])
    assert torch.equal(v_v, v_all[:, :, :9])
    ptr_cap16 = cache._k_bufs[0].untyped_storage().data_ptr()

    # crop(5) shrinks active length without reallocating backing buffer, and subsequent update overwrites cleanly.
    cache.crop(5)
    assert cache.get_seq_length(0) == 5
    assert cache.key_cache[0] is not None and cache.key_cache[0].shape[-2] == 5
    assert cache._k_bufs[0].untyped_storage().data_ptr() == ptr_cap16
    k_new = torch.randn(2, 2, 2, 8)
    v_new = torch.randn(2, 2, 2, 8)
    k_v, v_v = cache.update(k_new, v_new, layer_idx=0)
    assert cache._k_bufs[0].untyped_storage().data_ptr() == ptr_cap16
    assert torch.equal(k_v, torch.cat([k_all[:, :, :5], k_new], dim=-2))
    assert torch.equal(v_v, torch.cat([v_all[:, :, :5], v_new], dim=-2))

    # Negative crop(-2) removes 2 tokens from the end.
    cache.crop(-2)
    assert cache.get_seq_length(0) == 5
    assert cache.key_cache[0] is not None and cache.key_cache[0].shape[-2] == 5

    # readonly=True does not mutate cached prefix.
    cache.readonly = True
    k_probe = torch.randn(2, 2, 1, 8)
    v_probe = torch.randn(2, 2, 1, 8)
    k_ro, v_ro = cache.update(k_probe, v_probe, layer_idx=0)
    assert k_ro.shape == (2, 2, 6, 8)
    assert cache.get_seq_length(0) == 5
    assert cache.key_cache[0] is not None and cache.key_cache[0].shape[-2] == 5
    assert torch.equal(k_ro, torch.cat([k_all[:, :, :5], k_probe], dim=-2))
    assert torch.equal(v_ro, torch.cat([v_all[:, :, :5], v_probe], dim=-2))

    # 2. SproutAttention GQA SDPA must use enable_gqa (no repeat_interleave) and match eager & uncached.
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
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    attn_mask = torch.ones((2, 12), dtype=torch.long)
    attn_mask[1, :2] = 0

    repeat_calls = 0
    orig_repeat = torch.Tensor.repeat_interleave

    def spy_repeat(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal repeat_calls
        repeat_calls += 1
        return orig_repeat(self_t, *args, **kwargs)

    with torch.no_grad():
        lm.config._attn_implementation = "eager"
        eager_full = cast(torch.Tensor, lm(input_ids=ids, use_cache=False).logits)
        eager_masked = cast(
            torch.Tensor, lm(input_ids=ids, attention_mask=attn_mask, use_cache=False).logits
        )

        lm.config._attn_implementation = "sdpa"
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "repeat_interleave", spy_repeat)
            sdpa_full = cast(torch.Tensor, lm(input_ids=ids, use_cache=False).logits)
            sdpa_masked = cast(
                torch.Tensor, lm(input_ids=ids, attention_mask=attn_mask, use_cache=False).logits
            )

            # Prefill + token-by-token decode + chunked decode with GQA SDPA.
            pre = lm(input_ids=ids[:, :5], use_cache=True)
            c = pre.cache
            steps = [cast(torch.Tensor, pre.logits)]
            for t in range(5, 9):
                st = lm(input_ids=ids[:, t : t + 1], cache=c, use_cache=True)
                c = st.cache
                steps.append(cast(torch.Tensor, st.logits))
            chunk = lm(input_ids=ids[:, 9:], cache=c, use_cache=True)
            steps.append(cast(torch.Tensor, chunk.logits))
            sdpa_cached = torch.cat(steps, dim=1)

        assert repeat_calls == 0, f"Expected 0 repeat_interleave calls in GQA SDPA, got {repeat_calls}"
        assert torch.allclose(sdpa_full, eager_full, atol=1e-5, rtol=1e-5)
        assert torch.allclose(sdpa_masked, eager_masked, atol=1e-5, rtol=1e-5)
        assert torch.allclose(sdpa_cached, eager_full, atol=1e-5, rtol=1e-5)


def test_hf_sprout_cache_hybrid_crop_reset_and_guard() -> None:
    """SproutCache.crop(0) clears GDN states cleanly; non-zero crop with active GDN states raises ValueError."""
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    torch.manual_seed(151)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=3,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).double().eval()
    ids_a = torch.randint(0, 32, (1, 5))
    ids_b = torch.randint(0, 32, (1, 4))
    with torch.no_grad():
        c = SproutCache(2, initial_capacity=4)
        lm(ids_a, past_key_values=c, use_cache=True)
        assert c.has_previous_state is True
        assert any(s is not None for s in c.recurrent_states)

        # Non-zero crop with active GDN states must raise ValueError instead of silently desyncing.
        with pytest.raises(ValueError, match="crop\\(0\\)"):
            c.crop(2)

        # crop(0) resets both KV views and GDN conv/recurrent states cleanly.
        c.crop(0)
        assert c.has_previous_state is False
        assert all(s is None for s in c.conv_states)
        assert all(s is None for s in c.recurrent_states)
        y_cropped = cast(torch.Tensor, lm(ids_b, past_key_values=c, use_cache=True).logits)
        y_fresh = cast(torch.Tensor, lm(ids_b, use_cache=False).logits)
        assert torch.allclose(y_cropped, y_fresh, atol=1e-12, rtol=1e-12)

        # Direct external assignment & snapshot/restore of key_cache/value_cache (drivers.py pattern)
        c1 = SproutCache(2, initial_capacity=4)
        lm(ids_a, past_key_values=c1, use_cache=True)
        c3 = SproutCache(2, initial_capacity=4)
        c3.conv_states = [None if t is None else t.expand(3, -1, -1).contiguous() for t in c1.conv_states]
        c3.recurrent_states = [None if t is None else t.expand(3, -1, -1, -1).contiguous() for t in c1.recurrent_states]
        c3.key_cache = [None if t is None else t.expand(3, -1, -1, -1).contiguous() for t in c1.key_cache]
        c3.value_cache = [None if t is None else t.expand(3, -1, -1, -1).contiguous() for t in c1.value_cache]
        c3.has_previous_state = c1.has_previous_state
        c3._seen = c1._seen
        snap = (
            [None if t is None else t.clone() for t in c3.conv_states],
            [None if t is None else t.clone() for t in c3.recurrent_states],
            [None if t is None else t.clone() for t in c3.key_cache],
            [None if t is None else t.clone() for t in c3.value_cache],
            c3.has_previous_state,
            c3._seen,
        )
        tail = torch.randint(0, 32, (3, 1))
        out_a = cast(torch.Tensor, lm(tail, past_key_values=c3, use_cache=True).logits)
        c3.conv_states = [None if t is None else t.clone() for t in snap[0]]
        c3.recurrent_states = [None if t is None else t.clone() for t in snap[1]]
        c3.key_cache = [None if t is None else t.clone() for t in snap[2]]
        c3.value_cache = [None if t is None else t.clone() for t in snap[3]]
        c3.has_previous_state = snap[4]
        c3._seen = snap[5]
        out_b = cast(torch.Tensor, lm(tail, past_key_values=c3, use_cache=True).logits)
        full3 = cast(torch.Tensor, lm(torch.cat([ids_a.expand(3, -1), tail], dim=1), use_cache=False).logits)[:, -1:]
        assert torch.allclose(out_a, out_b, atol=1e-12, rtol=1e-12)
        assert torch.allclose(out_a, full3, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("n_sources", [2, 4])
def test_block_router_cached_inv_rms_gradcheck_and_t1_stacked_parity(n_sources: int) -> None:
    from sprout.blocks import _BlockRouterCachedFn, _BlockRouterFn, _route_impl, compute_router_inv_rms

    torch.manual_seed(211 + n_sources)
    B, T, D = 2, 3, 5
    eps = 1e-6
    query = torch.randn(D, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(n_sources, dtype=torch.float64, requires_grad=True)
    sources = [
        torch.randn((B, T, D), dtype=torch.float64, requires_grad=True) for _ in range(n_sources)
    ]
    def fn_cached(
        q: torch.Tensor, b: torch.Tensor, *srcs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached_now = [compute_router_inv_rms(s, eps) for s in srcs[:-1]] + [None]
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            _BlockRouterCachedFn.apply(q, b, eps, n_sources, *srcs, *cached_now),
        )

    assert torch.autograd.gradcheck(fn_cached, (query, bias, *sources), eps=1e-6, atol=1e-6, rtol=1e-5)

    # Exact forward & backward parity vs _BlockRouterFn.
    q_ref = query.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    s_ref = [s.detach().clone().requires_grad_(True) for s in sources]
    out_ref, w_ref = cast(
        tuple[torch.Tensor, torch.Tensor], _BlockRouterFn.apply(q_ref, b_ref, eps, *s_ref)
    )
    out_c, w_c = fn_cached(query, bias, *sources)
    assert torch.allclose(out_c, out_ref, atol=1e-12)
    assert torch.allclose(w_c, w_ref, atol=1e-12)
    g_out = torch.randn_like(out_ref)
    g_w = torch.randn_like(w_ref)
    (out_ref * g_out).sum().add((w_ref * g_w).sum()).backward()
    (out_c * g_out).sum().add((w_c * g_w).sum()).backward()
    assert query.grad is not None and q_ref.grad is not None
    assert bias.grad is not None and b_ref.grad is not None
    assert torch.allclose(query.grad, q_ref.grad, atol=1e-12)
    assert torch.allclose(bias.grad, b_ref.grad, atol=1e-12)
    for sc, sr in zip(sources, s_ref):
        assert sc.grad is not None and sr.grad is not None
        assert torch.allclose(sc.grad, sr.grad, atol=1e-12)

    # T == 1 stacked inference fast path matches _route_impl.
    router = BlockRouter(d_model=D, n_sources=n_sources)
    with torch.no_grad():
        router.query.copy_(query.float())
        router.bias.copy_(bias.float())
        srcs_t1 = [s[:, :1, :].detach() for s in sources]
        inv_t1 = [compute_router_inv_rms(s, eps) for s in srcs_t1]
        o_fast, w_fast = router(srcs_t1, return_weights=True, source_inv_rms=inv_t1)
        o_ref_t1, w_ref_t1 = _route_impl(router.query.double(), router.bias.double(), eps, *srcs_t1)
        assert torch.allclose(o_fast, o_ref_t1, atol=1e-12)
        assert torch.allclose(w_fast, w_ref_t1, atol=1e-12)


def test_rms_norm_and_head_rms_norm_native_and_mixed_dtype_parity() -> None:
    import torch.nn.functional as F

    from sprout.blocks import HeadRMSNorm, RMSNorm

    torch.manual_seed(222)
    norm = RMSNorm(16).to(torch.bfloat16)
    x = torch.randn((2, 8, 16), dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = norm.weight.detach().clone().requires_grad_(True)  # type: ignore[union-attr]

    y = norm(x)
    y_ref = F.rms_norm(x_ref.float(), (16,), w_ref.float(), norm.eps).to(torch.bfloat16)
    g = torch.randn_like(y)
    y.backward(g)
    y_ref.backward(g)
    assert torch.equal(y, y_ref)
    assert x.grad is not None and x_ref.grad is not None
    assert torch.equal(x.grad, x_ref.grad)
    assert norm.weight is not None and norm.weight.grad is not None and w_ref.grad is not None
    assert torch.equal(norm.weight.grad, w_ref.grad)

    # Mixed dtype (autocast: BF16 input + FP32 weight) stays clean and finite.
    norm_f32 = RMSNorm(16)
    hnorm_f32 = HeadRMSNorm(2, 8)
    y_mix = norm_f32(x.detach())
    hy_mix = hnorm_f32(x.detach().view(2, 8, 2, 8))
    assert y_mix.dtype == torch.bfloat16 and torch.isfinite(y_mix).all()
    assert hy_mix.dtype == torch.bfloat16 and torch.isfinite(hy_mix).all()


def test_btga_and_bgdn_reject_last_only_with_return_cache_and_bgdn_bf16_parity() -> None:
    from sprout.blocks import BGDNMixer, BTGAAttention

    torch.manual_seed(233)
    x = torch.randn((2, 6, 16), dtype=torch.bfloat16)
    btga = BTGAAttention(16, n_heads=2, causal=True).to(torch.bfloat16).eval()
    bgdn = BGDNMixer(16, n_heads=2).to(torch.bfloat16).eval()

    with pytest.raises(ValueError, match="last_only"):
        btga(x, return_cache=True, last_only=True)
    with pytest.raises(ValueError, match="last_only"):
        bgdn(x, return_cache=True, last_only=True)

    with torch.no_grad():
        y_bgdn = bgdn(x, return_cache=False)
        y_bgdn_c, _ = bgdn(x, return_cache=True)
        assert (y_bgdn.float() - y_bgdn_c.float()).abs().max().item() == 0.0

        btga_f64 = BTGAAttention(16, n_heads=2, causal=True).double().eval()
        x64 = torch.randn((2, 6, 16), dtype=torch.float64)
        assert torch.allclose(btga_f64(x64, last_only=True), btga_f64(x64)[:, -1:], atol=1e-12)


def test_organism_config_bgdn_single_sided_and_explicit_n_layers() -> None:
    cfg_h = OrganismConfig(arch="bgdn", d_model=16, n_heads=2, gdn_heads=4)
    assert cfg_h.gdn_heads == 4 and cfg_h.gdn_head_dim == 4

    cfg_d = OrganismConfig(arch="bgdn", d_model=16, n_heads=2, gdn_head_dim=4)
    assert cfg_d.gdn_heads == 4 and cfg_d.gdn_head_dim == 4

    # Single-sided gdn_heads works even when default n_heads=2 does not divide d_model.
    cfg_odd = OrganismConfig(arch="bgdn", d_model=15, n_heads=2, gdn_heads=3)
    assert cfg_odd.gdn_heads == 3 and cfg_odd.gdn_head_dim == 5

    with pytest.raises(ValueError, match="gdn_heads"):
        OrganismConfig(arch="bgdn", d_model=16, n_heads=2, gdn_heads=3)
    with pytest.raises(ValueError, match="gdn_head_dim"):
        OrganismConfig(arch="bgdn", d_model=16, n_heads=2, gdn_head_dim=3)

    # Omitting n_layers infers n_blocks * layers_per_block; passing explicit n_layers=2 validates.
    cfg_inferred = OrganismConfig(n_blocks=2, layers_per_block=3)
    assert cfg_inferred.n_layers == 6
    with pytest.raises(ValueError, match="n_layers"):
        OrganismConfig(n_layers=2, n_blocks=2, layers_per_block=3)


def test_hf_sprout_output_hidden_states_use_cache_config_validation_and_register_auto_kwargs() -> None:
    from transformers.cache_utils import DynamicCache

    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    with pytest.raises(ValueError, match="linear_conv_kernel_dim"):
        SproutConfig(linear_conv_kernel_dim=0)
    with pytest.raises(ValueError, match="layer_types"):
        SproutConfig(num_hidden_layers=4, layer_types=["linear_attention", "full_attention"])
    with pytest.raises(ValueError, match="Invalid layer_types"):
        SproutConfig(num_hidden_layers=2, layer_types=["linear_attention", "bogus_attn"])

    torch.manual_seed(244)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (2, 5))

    with torch.no_grad():
        # H2: output_hidden_states must not duplicate layer-0 embeddings at BAR cell boundaries.
        out_hs = lm(input_ids=ids, output_hidden_states=True)
        assert out_hs.hidden_states is not None
        assert len(out_hs.hidden_states) == cfg.num_hidden_layers + 1
        assert not torch.equal(out_hs.hidden_states[0], out_hs.hidden_states[2])

        # M2: use_cache semantics.
        out_dyn = lm(input_ids=ids[:, :3], past_key_values=DynamicCache())
        assert isinstance(out_dyn.cache, SproutCache)
        assert out_dyn.cache.get_seq_length() == 3

        my_cache = SproutCache(cfg.num_hidden_layers)
        out_impl = lm(input_ids=ids[:, :3], cache=my_cache)
        assert out_impl.cache is my_cache
        assert my_cache.get_seq_length() == 3

        # use_cache=False with a populated cache must NOT mutate it and must return cache=None,
        # while still attending to the cached prefix.
        snap_seen = my_cache.get_seq_length()
        snap_conv = [None if t is None else t.clone() for t in my_cache.conv_states]
        snap_rec = [None if t is None else t.clone() for t in my_cache.recurrent_states]
        snap_k = [None if t is None else t.clone() for t in my_cache.key_cache]
        out_ro = lm(input_ids=ids[:, 3:], cache=my_cache, use_cache=False)
        out_full = lm(input_ids=ids, use_cache=False)
        assert out_ro.cache is None
        assert my_cache.get_seq_length() == snap_seen
        for a, b in zip(my_cache.conv_states, snap_conv):
            assert (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        for a, b in zip(my_cache.recurrent_states, snap_rec):
            assert (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        for a, b in zip(my_cache.key_cache, snap_k):
            assert (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        assert out_ro.logits is not None and out_full.logits is not None
        assert torch.allclose(out_ro.logits, out_full.logits[:, 3:], atol=1e-5)

        empty_cache = SproutCache(cfg.num_hidden_layers)
        out_empty_no = lm(input_ids=ids[:, :2], cache=empty_cache, use_cache=False)
        assert out_empty_no.cache is None
        assert empty_cache.get_seq_length() == 0
        assert all(t is None for t in empty_cache.conv_states)

    # L1: register_auto forwards **kwargs in AutoConfig.from_pretrained.
    code = """
import sprout
from transformers import AutoConfig

sprout.register_auto()
cfg = AutoConfig.from_pretrained(
    "stdlogits/sprout-1.1-btga-bgdn-micro",
    tie_word_embeddings=True,
    output_hidden_states=True,
)
assert cfg.tie_word_embeddings is True
assert cfg.output_hidden_states is True
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_hf_sprout_gdn_masking_and_all_ones_fast_path() -> None:
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    torch.manual_seed(255)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).double().eval()
    toks = torch.randint(1, 32, (1, 4))

    with torch.no_grad():
        c_ref = SproutCache(4)
        o_ref = lm(input_ids=toks, cache=c_ref, use_cache=True)
        assert o_ref.logits is not None

        # 1. Preallocated static-length mask buffer (mask_len > kv_len).
        prealloc_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
        o_pre = lm(input_ids=toks, attention_mask=prealloc_mask, use_cache=False)
        assert o_pre.logits is not None
        assert torch.allclose(o_pre.logits, o_ref.logits, atol=1e-11)

        # 2. Right-padded prefill preserves exact active logits, conv_states, and recurrent_states.
        toks_rp = torch.cat([toks, torch.tensor([[9, 7]])], dim=1)
        mask_rp = torch.tensor([[1, 1, 1, 1, 0, 0]])
        c_rp = SproutCache(4)
        o_rp = lm(input_ids=toks_rp, attention_mask=mask_rp, cache=c_rp, use_cache=True)
        assert o_rp.logits is not None
        assert torch.allclose(o_rp.logits[:, :4], o_ref.logits, atol=1e-11)
        for li in (0, 2):
            rp_conv, ref_conv = c_rp.conv_states[li], c_ref.conv_states[li]
            rp_rec, ref_rec = c_rp.recurrent_states[li], c_ref.recurrent_states[li]
            assert rp_conv is not None and ref_conv is not None
            assert rp_rec is not None and ref_rec is not None
            assert torch.allclose(rp_conv, ref_conv, atol=1e-11)
            assert torch.allclose(rp_rec, ref_rec, atol=1e-11)

        # 3. Mid-sequence masked positions preserve exact active logits and states.
        toks_mid = torch.tensor([[toks[0, 0], 11, toks[0, 1], toks[0, 2], 13, toks[0, 3]]])
        mask_mid = torch.tensor([[1, 0, 1, 1, 0, 1]])
        c_mid = SproutCache(4)
        o_mid = lm(input_ids=toks_mid, attention_mask=mask_mid, cache=c_mid, use_cache=True)
        assert o_mid.logits is not None
        assert torch.allclose(o_mid.logits[:, [0, 2, 3, 5]], o_ref.logits, atol=1e-11)
        for li in (0, 2):
            assert torch.allclose(
                cast(torch.Tensor, c_mid.conv_states[li]),
                cast(torch.Tensor, c_ref.conv_states[li]),
                atol=1e-11,
            )
            assert torch.allclose(
                cast(torch.Tensor, c_mid.recurrent_states[li]),
                cast(torch.Tensor, c_ref.recurrent_states[li]),
                atol=1e-11,
            )

        # 4. Padded continuation chunk (T=1 masked, then T=2 [0, 1]) matches unpadded continuation.
        next_tok = torch.randint(1, 32, (1, 1))
        c_full = SproutCache(4)
        o_full_next = lm(input_ids=torch.cat([toks, next_tok], dim=1), cache=c_full, use_cache=True)
        # First pass a masked T=1 step onto c_rp (which has seen=6 with 2 trailing pads),
        # then a [0, 1] T=2 chunk containing next_tok.
        lm(
            input_ids=torch.tensor([[15]]),
            attention_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 0]]),
            cache=c_rp,
            use_cache=True,
        )
        o_cont = lm(
            input_ids=torch.cat([torch.tensor([[17]]), next_tok], dim=1),
            attention_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 1]]),
            cache=c_rp,
            use_cache=True,
        )
        assert o_cont.logits is not None and o_full_next.logits is not None
        assert torch.allclose(o_cont.logits[:, -1:], o_full_next.logits[:, -1:], atol=1e-11)
        for li in (0, 2):
            assert torch.allclose(
                cast(torch.Tensor, c_rp.conv_states[li]),
                cast(torch.Tensor, c_full.conv_states[li]),
                atol=1e-11,
            )
            assert torch.allclose(
                cast(torch.Tensor, c_rp.recurrent_states[li]),
                cast(torch.Tensor, c_full.recurrent_states[li]),
                atol=1e-11,
            )

        # 5. All-ones prefill mask fast path (T >= 256) matches attention_mask=None.
        lm_f32 = SproutForCausalLM(cfg).eval()
        long_ids = torch.randint(0, 32, (1, 260))
        y_none = cast(torch.Tensor, lm_f32(input_ids=long_ids).logits)
        y_ones = cast(
            torch.Tensor,
            lm_f32(input_ids=long_ids, attention_mask=torch.ones_like(long_ids)).logits,
        )
        assert torch.allclose(y_ones, y_none, atol=1e-6)


def test_hf_sprout_logits_to_keep_and_max_cache_length() -> None:
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    torch.manual_seed(266)
    cfg = SproutConfig(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        routing_block_size=2,
        max_position_embeddings=600,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    lm_gen: Any = lm
    assert lm_gen._supports_logits_to_keep() is True

    ids = torch.randint(0, 48, (2, 8))
    with torch.no_grad():
        full = cast(torch.Tensor, lm(input_ids=ids).logits)
        keep1 = cast(torch.Tensor, lm(input_ids=ids, logits_to_keep=1).logits)
        keep3 = cast(torch.Tensor, lm(input_ids=ids, logits_to_keep=3).logits)
        idx = torch.tensor([0, 3, 7])
        keep_t = cast(torch.Tensor, lm(input_ids=ids, logits_to_keep=idx).logits)

    assert keep1.shape == (2, 1, 48) and torch.allclose(keep1, full[:, -1:, :], atol=1e-6, rtol=1e-6)
    assert keep3.shape == (2, 3, 48) and torch.allclose(keep3, full[:, -3:, :], atol=1e-6, rtol=1e-6)
    assert keep_t.shape == (2, 3, 48) and torch.allclose(keep_t, full[:, idx, :], atol=1e-6, rtol=1e-6)

    # _prepare_cache_for_generation honors max_cache_length (clamped to max_position_embeddings).
    kwargs_512: dict[str, Any] = {}
    lm._prepare_cache_for_generation(None, kwargs_512, None, 1, 512)
    assert isinstance(kwargs_512["cache"], SproutCache)
    assert kwargs_512["cache"]._initial_capacity == 512

    kwargs_clamped: dict[str, Any] = {}
    lm._prepare_cache_for_generation(None, kwargs_clamped, None, 1, 4096)
    assert isinstance(kwargs_clamped["cache"], SproutCache)
    assert kwargs_clamped["cache"]._initial_capacity == 600


def test_hf_sprout_supports_sdpa_default_and_load_checkpoint(tmp_path: Any) -> None:
    from sprout.hf import SproutConfig, SproutForCausalLM, SproutModel, load_sprout_checkpoint

    torch.manual_seed(267)
    cfg = SproutConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        routing_block_size=2,
        dtype="float32",
    )
    assert SproutForCausalLM._supports_sdpa is True
    assert SproutModel._supports_sdpa is True

    lm = SproutForCausalLM(cfg).eval()
    assert lm.config._attn_implementation == "sdpa"

    ckpt_path = tmp_path / "sprout.pt"
    torch.save(lm.state_dict(), ckpt_path)
    loaded = load_sprout_checkpoint(ckpt_path, config=cfg, attn_implementation="sdpa").eval()
    assert loaded.config._attn_implementation == "sdpa"

    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        y_sdpa = cast(torch.Tensor, loaded(input_ids=ids).logits)
        loaded.config._attn_implementation = "eager"
        y_eager = cast(torch.Tensor, loaded(input_ids=ids).logits)
    assert torch.allclose(y_sdpa, y_eager, atol=1e-5, rtol=1e-5)


def test_hf_sprout_cache_crop_zero_pure_attention_readonly_different_batch() -> None:
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    torch.manual_seed(268)
    cfg = SproutConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=16,
        routing_block_size=2,
        layer_types=["full_attention", "full_attention"],
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    c = SproutCache(2)
    with torch.no_grad():
        lm(torch.tensor([[1, 2, 3], [4, 5, 6]]), cache=c, use_cache=True)
        assert c.has_previous_state is True
        c.crop(0)
        assert c.has_previous_state is False
        assert c.get_seq_length() == 0
        assert c.key_cache == [None, None] and c.value_cache == [None, None]
        ids_b1 = torch.tensor([[1, 2, 3]])
        y_cropped = cast(torch.Tensor, lm(ids_b1, cache=c, use_cache=False).logits)
        y_fresh = cast(torch.Tensor, lm(ids_b1, use_cache=False).logits)
        assert torch.allclose(y_cropped, y_fresh, atol=1e-6, rtol=1e-6)

        # Readonly update also treats an explicit 0-length prev_k as empty.
        ro = SproutCache(1, readonly=True)
        ro.key_cache[0] = torch.empty((2, 2, 0, 16))
        ro.value_cache[0] = torch.empty((2, 2, 0, 16))
        k_new = torch.randn((1, 2, 3, 16))
        v_new = torch.randn((1, 2, 3, 16))
        ko, vo = ro.update(k_new, v_new, 0)
        assert ko is k_new and vo is v_new


def test_hf_sprout_return_dict_false_and_config_flag() -> None:
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(269)
    cfg = SproutConfig(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, 48, (2, 6))
    with torch.no_grad():
        m_dict = lm.model(ids, return_dict=True)
        m_tup = lm.model(ids, return_dict=False)
        assert isinstance(m_tup, tuple)
        assert len(m_tup) == 1
        assert torch.allclose(m_tup[0], m_dict.last_hidden_state, atol=0.0)

        lm_dict = lm(ids, labels=ids, return_dict=True)
        lm_tup = lm(ids, labels=ids, return_dict=False)
        assert isinstance(lm_tup, tuple)
        assert len(lm_tup) == 2
        assert lm_dict.loss is not None and lm_dict.logits is not None
        assert torch.allclose(lm_tup[0], lm_dict.loss, atol=0.0)
        assert torch.allclose(lm_tup[1], lm_dict.logits, atol=0.0)

        lm.config.return_dict = False
        m_cfg_tup = lm.model(ids)
        lm_cfg_tup = lm(ids)
        assert isinstance(m_cfg_tup, tuple) and isinstance(lm_cfg_tup, tuple)
        assert torch.allclose(lm_cfg_tup[0], lm_dict.logits, atol=0.0)


def test_hf_sprout_all_ones_mask_elision_short_decode_and_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.hf as hf_mod
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    torch.manual_seed(270)
    cfg = SproutConfig(
        vocab_size=48,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=2,
        head_dim=12,
        linear_num_key_heads=2,
        linear_key_head_dim=12,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, 48, (2, 10))
    ones = torch.ones_like(ids)

    # Short T > 1 all-ones 2D mask is elided so attention & GDN see attention_mask=None.
    seen_layer_masks: list[torch.Tensor | None] = []
    orig_attn_fwd = hf_mod.SproutAttention.forward

    def spy_attn(self: Any, hidden_states: Any, attention_mask: Any = None, **kw: Any) -> Any:
        seen_layer_masks.append(attention_mask)
        return orig_attn_fwd(self, hidden_states, attention_mask=attention_mask, **kw)

    monkeypatch.setattr(hf_mod.SproutAttention, "forward", spy_attn)
    with torch.no_grad():
        y_none = cast(torch.Tensor, lm(input_ids=ids).logits)
        seen_layer_masks.clear()
        c = SproutCache(4)
        y_ones = cast(
            torch.Tensor, lm(input_ids=ids[:, :8], attention_mask=ones[:, :8], cache=c, use_cache=True).logits
        )
        assert all(m is None for m in seen_layer_masks)

        # T == 1 unpadded decode skips mask construction and matches uncached output.
        seen_layer_masks.clear()
        y_step = cast(
            torch.Tensor, lm(input_ids=ids[:, 8:9], attention_mask=ones[:, :9], cache=c, use_cache=True).logits
        )
        assert all(m is None for m in seen_layer_masks)
        assert torch.allclose(y_ones, y_none[:, :8], atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_step, y_none[:, 8:9], atol=1e-5, rtol=1e-5)

        # Retroactively zeroing a cached prefix position at T == 1 must not be elided.
        c_retro = SproutCache(4)
        lm(input_ids=ids[:, :8], attention_mask=ones[:, :8], cache=c_retro, use_cache=True)
        retro_mask = ones[:, :9].clone()
        retro_mask[:, 0] = 0
        seen_layer_masks.clear()
        y_retro = cast(
            torch.Tensor,
            lm(input_ids=ids[:, 8:9], attention_mask=retro_mask, cache=c_retro, use_cache=True).logits,
        )
        assert all(m is not None for m in seen_layer_masks)
        c_4d = SproutCache(4)
        lm(input_ids=ids[:, :8], attention_mask=ones[:, :8], cache=c_4d, use_cache=True)
        mask_4d = retro_mask[:, None, None, :].bool()
        y_retro_4d = cast(
            torch.Tensor,
            lm(input_ids=ids[:, 8:9], attention_mask=mask_4d, cache=c_4d, use_cache=True).logits,
        )
        assert torch.allclose(y_retro, y_retro_4d, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(y_retro, y_step, atol=1e-4, rtol=1e-4)

        # If a padded token arrives at T == 1, mask is passed to layers.
        pad_mask = ones[:, :10].clone()
        pad_mask[1, 9] = 0
        seen_layer_masks.clear()
        y_pad = cast(
            torch.Tensor, lm(input_ids=ids[:, 9:10], attention_mask=pad_mask, cache=c, use_cache=True).logits
        )
        assert all(m is not None for m in seen_layer_masks)
        assert torch.allclose(y_pad[0], y_none[0, 9:10], atol=1e-5, rtol=1e-5)
    monkeypatch.undo()

    # torch._dynamo.explain: 0 graph breaks for attention_mask=None and all-1s mask, fullgraph=True works.
    exp_none = torch._dynamo.explain(lm)(input_ids=ids)
    assert exp_none.graph_break_count == 0
    exp_ones = torch._dynamo.explain(lm)(input_ids=ids, attention_mask=ones)
    assert exp_ones.graph_break_count == 0
    lm_fg = torch.compile(lm, fullgraph=True)
    with torch.no_grad():
        y_fg = cast(torch.Tensor, lm_fg(input_ids=ids).logits)
    assert torch.allclose(y_fg, y_none, atol=1e-5, rtol=1e-5)


def test_hf_sprout_chunked_cross_entropy_gradcheck_parity_and_edges() -> None:
    import torch.nn.functional as F
    from torch.autograd import gradcheck

    from sprout.hf import SproutConfig, SproutForCausalLM, _chunked_shifted_cross_entropy

    torch.manual_seed(271)
    # 1. FP64 gradcheck across multiple chunk sizes and ignored labels.
    logits_f64 = torch.randn((3, 6, 7), dtype=torch.float64, requires_grad=True)
    labels = torch.tensor(
        [
            [1, 2, -100, 4, 0, 6],
            [0, -100, 3, 5, -100, 1],
            [2, 1, 0, 3, 4, -100],
        ],
        dtype=torch.long,
    )
    for cs in (2, 3, 5, 4096):
        assert gradcheck(
            lambda x, c=cs: _chunked_shifted_cross_entropy(x, labels, ignore_index=-100, chunk_size=c),
            (logits_f64,),
            eps=1e-6,
            atol=1e-6,
        )

    # 2. Exact FP32 and BF16 parity against F.cross_entropy.
    for dt, atol in ((torch.float32, 1e-6), (torch.bfloat16, 1e-4)):
        x_ref = torch.randn((4, 15, 64), dtype=dt, requires_grad=True)
        x_new = x_ref.detach().clone().requires_grad_(True)
        y = torch.randint(0, 64, (4, 15))
        y[0, 2] = -100
        y[3, :] = -100

        loss_ref = F.cross_entropy(
            x_ref[:, :-1, :].float().reshape(-1, 64), y[:, 1:].reshape(-1), ignore_index=-100
        )
        loss_ref.backward()
        loss_new = _chunked_shifted_cross_entropy(x_new, y, ignore_index=-100, chunk_size=5)
        loss_new.backward()
        assert torch.allclose(loss_new, loss_ref, atol=1e-6, rtol=1e-6)
        assert x_ref.grad is not None and x_new.grad is not None
        assert x_new.grad.dtype == dt
        assert torch.allclose(x_new.grad.float(), x_ref.grad.float(), atol=atol, rtol=atol)
        assert (x_new.grad[:, -1, :] == 0).all()

    # 3. All-ignored and T == 1 edges match F.cross_entropy (nan loss, exact zero grads).
    for shape, y_edge in (
        ((2, 5, 8), torch.full((2, 5), -100, dtype=torch.long)),
        ((2, 1, 8), torch.tensor([[1], [2]], dtype=torch.long)),
    ):
        x_e = torch.randn(shape, dtype=torch.float32, requires_grad=True)
        loss_e = _chunked_shifted_cross_entropy(x_e, y_edge, ignore_index=-100, chunk_size=2)
        assert torch.isnan(loss_e).item()
        loss_e.backward()
        assert x_e.grad is not None and (x_e.grad == 0).all()

    # 4. End-to-end SproutForCausalLM training loss+grad matches F.cross_entropy reference.
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg)
    ids = torch.randint(0, 32, (2, 7))
    tgt = ids.clone()
    tgt[0, 3] = -100
    out = lm(input_ids=ids, labels=tgt)
    assert out.loss is not None and out.logits is not None
    ref_loss = F.cross_entropy(
        out.logits[:, :-1, :].float().reshape(-1, 32), tgt[:, 1:].reshape(-1), ignore_index=-100
    )
    assert torch.allclose(out.loss, ref_loss, atol=1e-6, rtol=1e-6)
    out.loss.backward()
    assert lm.lm_head.weight.grad is not None and torch.isfinite(lm.lm_head.weight.grad).all()


def test_block_router_stacked_autograd_gradcheck_and_inv_rms_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch.autograd import gradcheck

    import sprout.hf as hf_mod
    from sprout.blocks import compute_router_inv_rms
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(272)
    for n_src in (2, 3):
        router = BlockRouter(8, n_src).double()
        with torch.no_grad():
            router.query.copy_(torch.randn(8, dtype=torch.float64))
            router.bias.copy_(torch.randn(n_src, dtype=torch.float64))
        srcs = [torch.randn((2, 4, 8), dtype=torch.float64, requires_grad=True) for _ in range(n_src)]
        # Passing detached source_inv_rms must NOT drop inv_rms gradients in stacked autograd.
        assert gradcheck(
            lambda *xs, r=router: r(
                list(xs), source_inv_rms=[compute_router_inv_rms(s, r.eps) for s in xs]
            ),
            tuple(srcs),
            eps=1e-6,
            atol=1e-6,
        )

    # T == 1 decode skips compute_router_inv_rms in SproutModel.forward.
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    inv_calls = 0
    orig_inv = hf_mod.compute_router_inv_rms

    def spy_inv(s: torch.Tensor, eps: float) -> torch.Tensor:
        nonlocal inv_calls
        inv_calls += 1
        return orig_inv(s, eps)

    monkeypatch.setattr(hf_mod, "compute_router_inv_rms", spy_inv)
    with torch.no_grad():
        lm(input_ids=torch.randint(0, 32, (1, 1)))
        assert inv_calls == 0
        lm(input_ids=torch.randint(0, 32, (1, 4)))
        assert inv_calls > 0


def test_hf_sprout_attention_eager_all_masked_row_backward_exact() -> None:
    from sprout.hf import SproutAttention, SproutConfig

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        routing_block_size=2,
        qk_bilinear=True,
        dtype="float32",
    )

    for dev in devices:
        torch.manual_seed(273)
        attn_add = SproutAttention(cfg, layer_idx=1).to(dev)
        attn_bool = SproutAttention(cfg, layer_idx=1).to(dev)
        attn_bool.load_state_dict(attn_add.state_dict())

        B, T, D = 2, 5, cfg.hidden_size
        x_base = torch.randn((B, T, D), device=dev, dtype=torch.float32)
        grad_out = torch.randn((B, T, D), device=dev, dtype=torch.float32)

        # Causal mask with row 0 completely masked out for batch 0 and rows 0..1 for batch 1.
        bool_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev))[None, None].expand(
            B, 1, T, T
        ).clone()
        bool_mask[0, :, 0, :] = False
        bool_mask[1, :, :2, :] = False
        float_mask = torch.where(
            bool_mask,
            torch.zeros((), dtype=torch.float32, device=dev),
            torch.full((), float("-inf"), dtype=torch.float32, device=dev),
        )

        x_add = x_base.clone().requires_grad_(True)
        x_bool = x_base.clone().requires_grad_(True)

        o_add, w_add = attn_add(x_add, attention_mask=float_mask, output_attentions=True)
        o_bool, w_bool = attn_bool(x_bool, attention_mask=bool_mask, output_attentions=True)
        assert w_add is not None and w_bool is not None
        assert torch.isfinite(o_add).all() and torch.isfinite(w_add).all()
        assert torch.allclose(o_add, o_bool, atol=1e-6, rtol=1e-6)
        assert torch.allclose(w_add, w_bool, atol=1e-6, rtol=1e-6)
        assert (w_add[0, :, 0, :] == 0).all() and (w_add[1, :, :2, :] == 0).all()
        assert (o_add[0, 0, :] == 0).all() and (o_add[1, :2, :] == 0).all()

        (o_add * grad_out).sum().backward()
        (o_bool * grad_out).sum().backward()

        assert x_add.grad is not None and x_bool.grad is not None
        assert torch.isfinite(x_add.grad).all()
        assert torch.allclose(x_add.grad, x_bool.grad, atol=1e-5, rtol=1e-5)
        for (name, p_add), (_, p_bool) in zip(
            attn_add.named_parameters(), attn_bool.named_parameters(), strict=True
        ):
            assert p_add.grad is not None and p_bool.grad is not None, name
            assert torch.isfinite(p_add.grad).all(), f"non-finite grad for {name} on {dev}"
            assert torch.allclose(p_add.grad, p_bool.grad, atol=1e-5, rtol=1e-5), name


@pytest.mark.parametrize(
    "layer_types",
    [
        ["full_attention", "full_attention"],
        ["linear_attention", "linear_attention"],
        ["linear_attention", "full_attention"],
    ],
)
def test_hf_sprout_cache_inference_mode_to_no_grad_continuation(layer_types: list[str]) -> None:
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM

    torch.manual_seed(274)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (2, 7))

    with torch.no_grad():
        ref_full = cast(torch.Tensor, lm(input_ids=ids).logits)

    cache = SproutCache(len(layer_types))
    with torch.inference_mode():
        y_pre = cast(torch.Tensor, lm(input_ids=ids[:, :4], cache=cache, use_cache=True).logits)
    assert torch.allclose(y_pre, ref_full[:, :4], atol=1e-5, rtol=1e-5)

    # Continue decoding step-by-step under torch.no_grad() (outside inference_mode).
    outs = [y_pre]
    with torch.no_grad():
        for t in range(4, 7):
            yt = cast(
                torch.Tensor, lm(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True).logits
            )
            outs.append(yt)
    y_cat = torch.cat(outs, dim=1)
    assert torch.allclose(y_cat, ref_full, atol=1e-5, rtol=1e-5)
    for k_buf, v_buf in zip(cache._k_bufs, cache._v_bufs, strict=True):
        if k_buf is not None:
            assert not k_buf.is_inference()
        if v_buf is not None:
            assert not v_buf.is_inference()
    for st in cache.recurrent_states:
        if st is not None:
            assert not st.is_inference()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sprout_attention_and_btga_qk_norm_forward_hooks_fire(dtype: torch.dtype) -> None:
    """Forward hooks attached to q_norm and k_norm must fire on both SproutAttention and BTGAAttention."""
    from sprout.blocks import BTGAAttention
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(281)
    # 1. HF SproutAttention inside SproutForCausalLM (hybrid GDN + full_attention).
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="bfloat16" if dtype == torch.bfloat16 else "float32",
    )
    lm = SproutForCausalLM(cfg)
    torch.nn.Module.to(lm, dtype=dtype)
    lm.eval()
    layer1 = cast(Any, lm.model.layers[1])
    at = layer1.self_attn
    assert at is not None
    fired: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}

    def _cap(name: str):
        def _hook(_mod: Any, inp: tuple[Any, ...], out: Any) -> None:
            fired[name] = (tuple(inp[0].shape), tuple(out.shape))

        return _hook

    handles = [
        at.q_norm.register_forward_hook(_cap("q_norm")),
        at.k_norm.register_forward_hook(_cap("k_norm")),
        at.q_proj.register_forward_hook(_cap("q_proj")),
        at.k_proj.register_forward_hook(_cap("k_proj")),
        at.v_proj.register_forward_hook(_cap("v_proj")),
        at.attn_gate.register_forward_hook(_cap("attn_gate")),
        at.o_proj.register_forward_hook(_cap("o_proj")),
    ]
    try:
        ids = torch.randint(0, 32, (2, 5))
        with torch.no_grad():
            _ = lm(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    assert set(fired) == {"q_norm", "k_norm", "q_proj", "k_proj", "v_proj", "attn_gate", "o_proj"}
    assert fired["q_norm"] == ((2, 5, 4, 4), (2, 5, 4, 4))
    assert fired["k_norm"] == ((2, 5, 2, 4), (2, 5, 2, 4))

    # 2. BTGAAttention across fast, last_only, and return_cache paths.
    btga = BTGAAttention(d_model=16, n_heads=4, n_kv_heads=2, causal=True).to(dtype=dtype).eval()
    x = torch.randn(2, 5, 16, dtype=dtype)
    for kwargs, exp_q_t in (
        ({}, 5),
        ({"last_only": True}, 1),
        ({"return_cache": True}, 5),
    ):
        seen: dict[str, tuple[int, ...]] = {}
        hs = [
            btga.q_norm.register_forward_hook(lambda _m, _i, o: seen.__setitem__("q_norm", tuple(o.shape))),
            btga.k_norm.register_forward_hook(lambda _m, _i, o: seen.__setitem__("k_norm", tuple(o.shape))),
        ]
        try:
            with torch.no_grad():
                _ = btga(x, **kwargs)
        finally:
            for h in hs:
                h.remove()
        assert seen == {"q_norm": (2, exp_q_t, 4, 4), "k_norm": (2, 5, 2, 4)}


def test_hook_safe_fused_projections_and_pos_embed() -> None:
    """Hooks on small-width fused linears and _TrunkBase.pos_embed must fire with exact parity."""
    from torch.nn.modules.module import register_module_forward_hook

    from sprout.blocks import BGDNMixer, BTGAAttention, SwiGLUMLP
    from sprout.hf import SproutConfig, SproutDecoderLayer, SproutForCausalLM

    torch.manual_seed(282)
    B, T, D = 2, 5, 16  # D <= _FUSE_LINEAR_MAX_DIM (128)
    x = torch.randn((B, T, D))

    # 1. Standalone SwiGLUMLP: forward hook, full backward hook, and global forward hook.
    mlp = SwiGLUMLP(D, 32).eval()
    with torch.no_grad():
        ref_mlp = mlp(x)
        ref_mlp_c, _ = mlp(x, return_cache=True)

    for proj_name in ("gate_proj", "up_proj"):
        fired: list[tuple[int, ...]] = []
        h = getattr(mlp, proj_name).register_forward_hook(
            lambda _m, _inp, out: fired.append(tuple(out.shape))
        )
        try:
            with torch.no_grad():
                y = mlp(x)
                y_c, _ = mlp(x, return_cache=True)
        finally:
            h.remove()
        assert fired == [(B, T, 32), (B, T, 32)], f"{proj_name} hook did not fire"
        assert torch.allclose(y, ref_mlp, atol=1e-6)
        assert torch.allclose(y_c, ref_mlp_c, atol=1e-6)

    bwd_fired: list[tuple[int, ...]] = []
    h_bwd = mlp.gate_proj.register_full_backward_hook(
        lambda _m, _gi, go: bwd_fired.append(tuple(go[0].shape))
    )
    try:
        x_g = x.clone().requires_grad_(True)
        mlp(x_g).square().mean().backward()
    finally:
        h_bwd.remove()
    assert bwd_fired == [(B, T, 32)]

    global_seen: list[torch.nn.Module] = []
    h_glob = register_module_forward_hook(lambda m, _i, _o: global_seen.append(m))
    try:
        with torch.no_grad():
            _ = mlp(x)
    finally:
        h_glob.remove()
    assert mlp.gate_proj in global_seen and mlp.up_proj in global_seen

    # 2. SwiGLUMLP inside SproutForCausalLM at hidden_size=16 <= 128.
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=D,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (B, T))
    with torch.no_grad():
        ref_logits = cast(torch.Tensor, lm(input_ids=ids).logits)
    dec0 = cast(SproutDecoderLayer, lm.model.layers[0])
    lm_fired: dict[str, tuple[int, ...]] = {}
    hs = [
        dec0.mlp.gate_proj.register_forward_hook(
            lambda _m, _i, o: lm_fired.__setitem__("gate_proj", tuple(o.shape))
        ),
        dec0.mlp.up_proj.register_forward_hook(
            lambda _m, _i, o: lm_fired.__setitem__("up_proj", tuple(o.shape))
        ),
    ]
    try:
        with torch.no_grad():
            hooked_logits = cast(torch.Tensor, lm(input_ids=ids).logits)
    finally:
        for h in hs:
            h.remove()
    assert lm_fired == {"gate_proj": (B, T, 32), "up_proj": (B, T, 32)}
    assert torch.allclose(hooked_logits, ref_logits, atol=1e-6)

    # 3. BTGAAttention at d_model=16 <= 128 across fast, last_only, and return_cache.
    btga = BTGAAttention(d_model=D, n_heads=4, n_kv_heads=2, causal=True).eval()
    for kwargs, exp_q_t in (({}, T), ({"last_only": True}, 1), ({"return_cache": True}, T)):
        with torch.no_grad():
            ref_b = btga(x, **kwargs)
            ref_b_t = ref_b[0] if isinstance(ref_b, tuple) else ref_b
        for name, exp_shape in (
            ("q_proj", (B, exp_q_t, 16)),
            ("k_proj", (B, T, 8)),
            ("v_proj", (B, T, 8)),
            ("gate_proj", (B, exp_q_t, 16)),
        ):
            seen_b: list[tuple[int, ...]] = []
            h = getattr(btga, name).register_forward_hook(
                lambda _m, _i, o: seen_b.append(tuple(o.shape))
            )
            try:
                with torch.no_grad():
                    out_b = btga(x, **kwargs)
                    out_b_t = out_b[0] if isinstance(out_b, tuple) else out_b
            finally:
                h.remove()
            assert seen_b == [exp_shape], f"BTGAAttention.{name} failed for {kwargs}"
            assert torch.allclose(out_b_t, ref_b_t, atol=1e-6)

    # 4. BGDNMixer at d_model=16 <= 128 across fast, last_only, and return_cache.
    bgdn = BGDNMixer(d_model=D, n_heads=2, n_v_heads=4, head_dim=8, v_head_dim=4).eval()
    for kwargs, exp_g_t in (({}, T), ({"last_only": True}, 1), ({"return_cache": True}, T)):
        with torch.no_grad():
            ref_g = bgdn(x, **kwargs)
            ref_g_t = ref_g[0] if isinstance(ref_g, tuple) else ref_g
        for name, exp_shape in (
            ("q_proj", (B, T, 16)),
            ("k_proj", (B, T, 16)),
            ("v_proj", (B, T, 16)),
            ("a_proj", (B, T, 4)),
            ("b_proj", (B, T, 4)),
            ("g_proj", (B, exp_g_t, 16)),
        ):
            seen_g: list[tuple[int, ...]] = []
            h = getattr(bgdn, name).register_forward_hook(
                lambda _m, _i, o: seen_g.append(tuple(o.shape))
            )
            try:
                with torch.no_grad():
                    out_g = bgdn(x, **kwargs)
                    out_g_t = out_g[0] if isinstance(out_g, tuple) else out_g
            finally:
                h.remove()
            assert seen_g == [exp_shape], f"BGDNMixer.{name} failed for {kwargs}"
            assert torch.allclose(out_g_t, ref_g_t, atol=1e-6)

    # 5. _TrunkBase.pos_embed hook fires in both forward and forward_with_cache.
    org_cfg = OrganismConfig(
        arch="btga",
        d_model=D,
        n_layers=2,
        n_heads=2,
        mlp_dim=24,
        vocab_size=17,
        output_size=5,
        seq_len=8,
        pos_embed=True,
        readout="all",
    )
    org = build_organism(org_cfg, seed=282).eval()
    assert org.pos_embed is not None
    toks = torch.randint(0, 17, (B, T))
    with torch.no_grad():
        ref_org = org(toks)
        ref_org_c, _ = org.forward_with_cache(toks)
    pos_seen: list[tuple[int, ...]] = []
    h_pos = org.pos_embed.register_forward_hook(
        lambda _m, _i, o: pos_seen.append(tuple(o.shape))
    )
    try:
        with torch.no_grad():
            y_org = org(toks)
            y_org_c, _ = org.forward_with_cache(toks)
    finally:
        h_pos.remove()
    assert pos_seen == [(T, D), (T, D)]
    assert torch.allclose(y_org, ref_org, atol=1e-6)
    assert torch.allclose(y_org_c, ref_org_c, atol=1e-6)


@pytest.mark.parametrize("grad_enabled", [False, True])
def test_block_router_pre_hook_patching_drops_stale_source_inv_rms(grad_enabled: bool) -> None:
    """Pre-hook patching sources[0] on a BlockRouter in BF16 SproutModel must match uncached weights."""
    from sprout.hf import SproutConfig, SproutDecoderLayer, SproutForCausalLM

    torch.manual_seed(283)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="bfloat16",
    )
    lm = SproutForCausalLM(cfg)
    torch.nn.Module.to(lm, dtype=torch.bfloat16)
    lm.eval()
    # Non-zero router queries make stale source_inv_rms produce large weight errors.
    with torch.no_grad():
        for mod in lm.modules():
            if isinstance(mod, BlockRouter):
                mod.query.copy_(torch.randn_like(mod.query))
                mod.bias.copy_(torch.randn_like(mod.bias))

    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    layer1 = cast(SproutDecoderLayer, lm.model.layers[1])
    router = layer1.attn_router
    assert router is not None

    patched_sources: list[torch.Tensor] = []
    captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _patch_pre_hook(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
        srcs = list(args[0])
        # Replace sources[0] with a very different RMS so stale inv_rms would drastically skew logits.
        s0_new = (srcs[0] * 12.0 + 3.0).to(srcs[0].dtype)
        srcs[0] = s0_new
        patched_sources.clear()
        patched_sources.extend(s.detach().clone() for s in srcs)
        return (srcs, *args[1:])

    def _capture_hook(_mod: Any, _inp: Any, out: tuple[torch.Tensor, torch.Tensor]) -> None:
        captured["out"] = (out[0].detach().clone(), out[1].detach().clone())

    h_pre = router.register_forward_pre_hook(_patch_pre_hook)
    h_fwd = router.register_forward_hook(_capture_hook)
    try:
        with torch.set_grad_enabled(grad_enabled):
            _ = lm(input_ids=ids)
    finally:
        h_pre.remove()
        h_fwd.remove()

    assert len(patched_sources) == router.n_sources
    assert "out" in captured
    got_routed, got_weights = captured["out"]
    with torch.set_grad_enabled(grad_enabled):
        ref_routed, ref_weights = router(patched_sources, return_weights=True, source_inv_rms=None)

    assert torch.allclose(got_weights, ref_weights, atol=1e-6, rtol=1e-6)
    assert torch.allclose(got_routed.float(), ref_routed.float(), atol=1e-5, rtol=1e-5)


def test_hf_sprout_config_output_attentions_and_hidden_states() -> None:
    """SproutModel/SproutForCausalLM resolve output_attentions & output_hidden_states from config."""
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(284)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        output_attentions=True,
        output_hidden_states=True,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 5))

    with torch.no_grad():
        out = lm(ids)
        assert out.hidden_states is not None
        assert len(out.hidden_states) == cfg.num_hidden_layers + 1
        for h in out.hidden_states:
            assert h.shape == (2, 5, cfg.hidden_size)

        assert out.attentions is not None
        assert len(out.attentions) == cfg.num_hidden_layers
        assert out.attentions[0] is None and out.attentions[2] is None
        assert out.attentions[1] is not None and out.attentions[1].shape == (2, 4, 5, 5)
        assert out.attentions[3] is not None and out.attentions[3].shape == (2, 4, 5, 5)

        # Explicit False kwargs still override True config defaults.
        out_off = lm(ids, output_attentions=False, output_hidden_states=False)
        assert out_off.attentions is None
        assert out_off.hidden_states is None


def test_dynamo_zero_graph_breaks_unhooked_sprout_and_hybrid() -> None:
    """Hook-safety checks must introduce 0 graph breaks on unhooked SproutForCausalLM and HybridTransformer."""
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(285)
    hf_cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(hf_cfg).eval()
    ids = torch.randint(0, hf_cfg.vocab_size, (2, 6))
    exp_lm = torch._dynamo.explain(lm)(input_ids=ids)
    assert exp_lm.graph_break_count == 0, f"SproutForCausalLM graph breaks: {exp_lm.break_reasons}"

    hyb_cfg = OrganismConfig(
        arch="hybrid",
        d_model=16,
        n_layers=4,
        n_heads=2,
        mlp_dim=24,
        n_blocks=2,
        use_bar=True,
        input_type="discrete",
        vocab_size=17,
        output_size=5,
        seq_len=8,
        causal=True,
        pos_embed=True,
        readout="all",
    )
    hyb = build_organism(hyb_cfg, seed=285).eval()
    toks = torch.randint(0, 17, (2, 6))
    exp_hyb = torch._dynamo.explain(hyb)(toks)
    assert exp_hyb.graph_break_count == 0, f"HybridTransformer graph breaks: {exp_hyb.break_reasons}"


@pytest.mark.parametrize(
    "device_str",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS not available"
            ),
        ),
    ],
)
def test_inference_mode_mask_cache_does_not_poison_backward(device_str: str) -> None:
    """Populating mask caches inside inference_mode() must not break subsequent autograd backward."""
    from sprout import gdn_ops

    dev = torch.device(device_str)
    gdn_ops._GDN_TRIL_CACHE.clear()
    gdn_ops._CAUSAL_MASK_CACHE.clear()

    torch.manual_seed(286)
    bgdn_cfg = OrganismConfig(
        arch="bgdn",
        d_model=16,
        n_layers=2,
        n_heads=2,
        mlp_dim=24,
        n_blocks=1,
        use_bar=False,
        vocab_size=17,
        output_size=5,
        seq_len=32,
        causal=True,
        readout="all",
    )
    btga_cfg = OrganismConfig(
        arch="btga",
        d_model=16,
        n_layers=2,
        n_heads=2,
        mlp_dim=24,
        n_blocks=1,
        use_bar=False,
        vocab_size=17,
        output_size=5,
        seq_len=32,
        causal=True,
        readout="all",
    )
    bgdn = build_organism(bgdn_cfg, seed=286).to(dev)
    btga = build_organism(btga_cfg, seed=287).to(dev)
    toks_large = torch.randint(0, 17, (2, 20), device=dev)
    toks_train = torch.randint(0, 17, (2, 16), device=dev)

    # First run inside inference_mode() at a larger T so both mask caches are populated there.
    with torch.inference_mode():
        _ = bgdn(toks_large)
        _ = btga.forward_with_cache(toks_large)

    assert len(gdn_ops._GDN_TRIL_CACHE) > 0
    assert len(gdn_ops._CAUSAL_MASK_CACHE) > 0
    for cached_t in gdn_ops._GDN_TRIL_CACHE.values():
        assert not cached_t.is_inference()
    for cached_c in gdn_ops._CAUSAL_MASK_CACHE.values():
        assert not cached_c.is_inference()

    # Now train with backward on both models (including cached causal_mask path on btga).
    bgdn.zero_grad(set_to_none=True)
    y_gdn = bgdn(toks_train)
    y_gdn.square().mean().backward()
    for name, p in bgdn.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bgdn {name} grad invalid"

    btga.zero_grad(set_to_none=True)
    y_tga, _ = btga.forward_with_cache(toks_train)
    y_tga.square().mean().backward()
    for name, p in btga.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"btga {name} grad invalid"


@pytest.mark.parametrize(
    "device_str",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS not available"
            ),
        ),
    ],
)
def test_conv1d_hooks_custom_and_bias_parity_gdn_and_bgdn_mixer(device_str: str) -> None:
    """Conv1d hooks/custom/bias guard fires and matches fast path on CPU & MPS."""
    from sprout.blocks import BGDNMixer
    from sprout.hf import SproutCache, SproutConfig, SproutGatedDeltaNet

    dev = torch.device(device_str)
    torch.manual_seed(288)
    B, D, K = 2, 16, 4

    # 1. SproutGatedDeltaNet.conv1d: T==1 and T>1, with & without conv_state and attention_mask.
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=D,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=K,
        routing_block_size=1,
        dtype="float32",
    )
    gdn = SproutGatedDeltaNet(cfg, layer_idx=0).to(dev).eval()

    cases: list[tuple[int, bool, torch.Tensor | None]] = [
        (1, False, None),
        (1, True, None),
        (1, True, torch.tensor([[1], [0]], device=dev)),
        (5, False, None),
        (5, True, None),
        (5, False, torch.tensor([[0, 1, 1, 0, 1], [1, 1, 0, 1, 1]], device=dev)),
        (5, True, torch.tensor([[0, 1, 1, 0, 1], [1, 1, 0, 1, 1]], device=dev)),
    ]
    for T, has_state, attn_mask in cases:
        x = torch.randn((B, T, D), device=dev)
        init_conv = torch.randn((B, gdn.conv_dim, K), device=dev) if has_state else None
        init_rec = (
            torch.randn((B, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim), device=dev)
            if has_state
            else None
        )

        cache_ref = SproutCache(1)
        cache_ref.conv_states[0] = None if init_conv is None else init_conv.clone()
        cache_ref.recurrent_states[0] = None if init_rec is None else init_rec.clone()
        with torch.no_grad():
            y_ref = gdn(x, attention_mask=attn_mask, past_key_values=cache_ref)

        pre_seen: list[tuple[int, ...]] = []
        fwd_seen: list[tuple[int, ...]] = []
        h_pre = gdn.conv1d.register_forward_pre_hook(
            lambda _m, inp: pre_seen.append(tuple(inp[0].shape))
        )
        h_fwd = gdn.conv1d.register_forward_hook(
            lambda _m, _inp, out: fwd_seen.append(tuple(out.shape))
        )
        cache_hook = SproutCache(1)
        cache_hook.conv_states[0] = None if init_conv is None else init_conv.clone()
        cache_hook.recurrent_states[0] = None if init_rec is None else init_rec.clone()
        try:
            with torch.no_grad():
                y_hook = gdn(x, attention_mask=attn_mask, past_key_values=cache_hook)
        finally:
            h_pre.remove()
            h_fwd.remove()

        assert pre_seen == [(B, gdn.conv_dim, K - 1 + T)]
        assert fwd_seen == [(B, gdn.conv_dim, T)]
        assert torch.allclose(y_hook, y_ref, atol=1e-6, rtol=1e-6)
        assert cache_ref.conv_states[0] is not None and cache_hook.conv_states[0] is not None
        assert torch.equal(cache_hook.conv_states[0], cache_ref.conv_states[0])
        assert (
            cache_ref.recurrent_states[0] is not None
            and cache_hook.recurrent_states[0] is not None
        )
        assert torch.allclose(
            cache_hook.recurrent_states[0], cache_ref.recurrent_states[0], atol=1e-6, rtol=1e-6
        )

    # Full backward hook on SproutGatedDeltaNet.conv1d fires and matches unhooked gradients.
    x_g_ref = torch.randn((B, 5, D), device=dev, requires_grad=True)
    gdn.zero_grad(set_to_none=True)
    gdn(x_g_ref).square().mean().backward()
    assert x_g_ref.grad is not None and gdn.conv1d.weight.grad is not None
    dx_ref = x_g_ref.grad.detach().clone()
    dw_ref = gdn.conv1d.weight.grad.detach().clone()

    bwd_seen: list[tuple[int, ...]] = []
    h_bwd = gdn.conv1d.register_full_backward_hook(
        lambda _m, _gi, go: bwd_seen.append(tuple(go[0].shape))
    )
    try:
        x_g = x_g_ref.detach().clone().requires_grad_(True)
        gdn.zero_grad(set_to_none=True)
        gdn(x_g).square().mean().backward()
    finally:
        h_bwd.remove()
    assert bwd_seen == [(B, gdn.conv_dim, 5)]
    assert x_g.grad is not None and gdn.conv1d.weight.grad is not None
    assert torch.allclose(x_g.grad, dx_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(gdn.conv1d.weight.grad, dw_ref, atol=1e-6, rtol=1e-6)

    # Biased nn.Conv1d must take the module path and reflect bias.
    x_bias = torch.randn((B, 4, D), device=dev)
    with torch.no_grad():
        y_nobias = gdn(x_bias)
    orig_conv = gdn.conv1d
    biased_conv = torch.nn.Conv1d(
        gdn.conv_dim, gdn.conv_dim, K, groups=gdn.conv_dim, bias=True
    ).to(dev)
    with torch.no_grad():
        biased_conv.weight.copy_(orig_conv.weight)
        biased_conv.bias.fill_(0.5)  # type: ignore[union-attr]
    gdn.conv1d = biased_conv
    try:
        with torch.no_grad():
            y_biased = gdn(x_bias)
        assert not torch.allclose(y_biased, y_nobias, atol=1e-3)
    finally:
        gdn.conv1d = orig_conv

    # 2. BGDNMixer.{q_conv, k_conv, v_conv}: fast, last_only, return_cache; T==1 and T>1.
    mixer = BGDNMixer(
        d_model=D, n_heads=2, n_v_heads=4, head_dim=8, v_head_dim=4, conv_size=K
    ).to(dev).eval()
    for T in (1, 5):
        xm = torch.randn((B, T, D), device=dev)
        for kwargs in ({}, {"last_only": True}, {"return_cache": True}):
            with torch.no_grad():
                ref_out = mixer(xm, **kwargs)
                ref_t = ref_out[0] if isinstance(ref_out, tuple) else ref_out
            for name, c_dim in (
                ("q_conv", mixer.key_dim),
                ("k_conv", mixer.key_dim),
                ("v_conv", mixer.value_dim),
            ):
                m_pre: list[tuple[int, ...]] = []
                m_fwd: list[tuple[int, ...]] = []
                mod = getattr(mixer, name)
                hp = mod.register_forward_pre_hook(
                    lambda _m, inp: m_pre.append(tuple(inp[0].shape))
                )
                hf = mod.register_forward_hook(
                    lambda _m, _inp, out: m_fwd.append(tuple(out.shape))
                )
                try:
                    with torch.no_grad():
                        got_out = mixer(xm, **kwargs)
                        got_t = got_out[0] if isinstance(got_out, tuple) else got_out
                finally:
                    hp.remove()
                    hf.remove()
                assert m_pre == [(B, c_dim, K - 1 + T)]
                assert m_fwd == [(B, c_dim, T)]
                assert torch.allclose(got_t, ref_t, atol=1e-6, rtol=1e-6)

    # Full backward hook on BGDNMixer.q_conv fires and matches unhooked gradients.
    xm_ref = torch.randn((B, 5, D), device=dev, requires_grad=True)
    mixer.zero_grad(set_to_none=True)
    mixer(xm_ref).square().mean().backward()
    assert xm_ref.grad is not None and mixer.q_conv.weight.grad is not None
    dxm_ref = xm_ref.grad.detach().clone()
    dqw_ref = mixer.q_conv.weight.grad.detach().clone()

    mbwd_seen: list[tuple[int, ...]] = []
    hb = mixer.q_conv.register_full_backward_hook(
        lambda _m, _gi, go: mbwd_seen.append(tuple(go[0].shape))
    )
    try:
        xm_h = xm_ref.detach().clone().requires_grad_(True)
        mixer.zero_grad(set_to_none=True)
        mixer(xm_h).square().mean().backward()
    finally:
        hb.remove()
    assert mbwd_seen == [(B, mixer.key_dim, 5)]
    assert xm_h.grad is not None and mixer.q_conv.weight.grad is not None
    assert torch.allclose(xm_h.grad, dxm_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(mixer.q_conv.weight.grad, dqw_ref, atol=1e-6, rtol=1e-6)


def test_sprout_cache_multistep_cached_autograd_backward() -> None:
    """Multi-step cached forward + backward on SproutForCausalLM must not hit in-place version errors."""
    from sprout.hf import SproutCache, SproutConfig, SproutDecoderLayer, SproutForCausalLM

    torch.manual_seed(289)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).train()
    e1 = torch.randn((2, 4, cfg.hidden_size), requires_grad=True)
    e2 = torch.randn((2, 3, cfg.hidden_size), requires_grad=True)

    out1 = lm(inputs_embeds=e1, use_cache=True)
    cache = cast(SproutCache, out1.past_key_values)
    assert cache._k_bufs[1] is None and cache._v_bufs[1] is None

    out2 = lm(inputs_embeds=e2, past_key_values=cache, use_cache=True)
    assert cache._k_bufs[1] is None and cache._v_bufs[1] is None
    assert cache.get_seq_length() == 7

    loss = cast(torch.Tensor, out1.logits).square().mean() + cast(torch.Tensor, out2.logits).square().mean()
    loss.backward()
    assert e1.grad is not None and torch.isfinite(e1.grad).all()
    assert e2.grad is not None and torch.isfinite(e2.grad).all()
    attn1 = cast(SproutDecoderLayer, lm.model.layers[1]).self_attn
    assert attn1.k_proj.weight.grad is not None and torch.isfinite(attn1.k_proj.weight.grad).all()
    assert attn1.v_proj.weight.grad is not None and torch.isfinite(attn1.v_proj.weight.grad).all()

    # no_grad decoding still uses O(1) in-place backing buffers.
    lm.eval()
    ids1 = torch.randint(0, cfg.vocab_size, (2, 4))
    ids2 = torch.randint(0, cfg.vocab_size, (2, 1))
    with torch.no_grad():
        d1 = lm(input_ids=ids1, use_cache=True)
        dcache = cast(SproutCache, d1.past_key_values)
        k_buf1 = dcache._k_bufs[1]
        assert k_buf1 is not None
        ptr1 = k_buf1.data_ptr()
        _ = lm(input_ids=ids2, past_key_values=dcache, use_cache=True)
        assert dcache._k_bufs[1] is not None and dcache._k_bufs[1].data_ptr() == ptr1


def test_inplace_pre_hook_on_bank_does_not_corrupt_downstream_layers() -> None:
    """In-place mutation of bank/banks list in a layer pre-hook must not corrupt later layers."""
    from sprout.hf import SproutConfig, SproutDecoderLayer, SproutForCausalLM

    torch.manual_seed(290)
    # 1. SproutForCausalLM (layer 2 has dec.opens=True with len(bank)==2).
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 5))

    orig_x = lm.model.embed_tokens(ids).detach().clone()
    seen_layer3_bank0: list[torch.Tensor] = []
    seen_readout_bank0: list[torch.Tensor] = []

    def _corrupt_bank_inplace(_mod: Any, args: tuple[Any, ...]) -> None:
        args[0][0] = torch.full_like(args[0][0], 999.0)

    def _record_layer3(_mod: Any, args: tuple[Any, ...]) -> None:
        seen_layer3_bank0.append(args[0][0].detach().clone())

    def _record_readout(_mod: Any, args: tuple[Any, ...]) -> None:
        seen_readout_bank0.append(args[0][0].detach().clone())

    h2 = cast(SproutDecoderLayer, lm.model.layers[2]).register_forward_pre_hook(
        _corrupt_bank_inplace
    )
    h3 = cast(SproutDecoderLayer, lm.model.layers[3]).register_forward_pre_hook(_record_layer3)
    hr = lm.model.readout_router.register_forward_pre_hook(_record_readout)
    try:
        with torch.no_grad():
            _ = lm(input_ids=ids)
    finally:
        h2.remove()
        h3.remove()
        hr.remove()

    assert len(seen_layer3_bank0) == 1 and torch.equal(seen_layer3_bank0[0], orig_x)
    assert len(seen_readout_bank0) == 1 and torch.equal(seen_readout_bank0[0], orig_x)

    # 2. HybridTransformer forward and forward_with_cache.
    org_cfg = OrganismConfig(
        arch="hybrid",
        d_model=16,
        n_layers=4,
        n_heads=2,
        mlp_dim=24,
        n_blocks=2,
        use_bar=True,
        vocab_size=17,
        output_size=5,
        seq_len=8,
        causal=True,
        readout="all",
    )
    hyb = build_organism(org_cfg, seed=290).eval()
    toks = torch.randint(0, 17, (2, 5))
    orig_h = hyb._embed_inputs(toks).detach().clone()

    hyb_l3: list[torch.Tensor] = []
    hyb_ro: list[torch.Tensor] = []
    hb2 = hyb.blocks[2].register_forward_pre_hook(_corrupt_bank_inplace)
    hb3 = hyb.blocks[3].register_forward_pre_hook(
        lambda _m, args: hyb_l3.append(args[0][0].detach().clone())
    )
    assert hyb.readout_router is not None
    hbr = hyb.readout_router.register_forward_pre_hook(
        lambda _m, args: hyb_ro.append(args[0][0].detach().clone())
    )
    try:
        with torch.no_grad():
            _ = hyb(toks)
            _ = hyb.forward_with_cache(toks)
    finally:
        hb2.remove()
        hb3.remove()
        hbr.remove()

    assert len(hyb_l3) == 2 and all(torch.equal(t, orig_h) for t in hyb_l3)
    assert len(hyb_ro) == 2 and all(torch.equal(t, orig_h) for t in hyb_ro)


@pytest.mark.parametrize("n_sources", [2, 3])
def test_block_router_functorch_jvp_vmap_jacrev_bf16_and_large_fp32(n_sources: int) -> None:
    """BlockRouter falls back cleanly under torch.func.{jvp, vmap, jacrev} on BF16 and large FP32."""
    from sprout.blocks import _route_impl, compute_router_inv_rms

    torch.manual_seed(291 + n_sources)
    D = 8
    router = BlockRouter(d_model=D, n_sources=n_sources, default_return_weights=True)
    with torch.no_grad():
        router.query.copy_(torch.randn(D))
        router.bias.copy_(torch.randn(n_sources))

    # 1. BF16 inputs: jvp (with and without source_inv_rms), vmap, jacrev.
    srcs_bf16 = tuple(torch.randn((2, 4, D), dtype=torch.bfloat16) for _ in range(n_sources))
    tans_bf16 = tuple(torch.randn((2, 4, D), dtype=torch.bfloat16) for _ in range(n_sources))
    cached_inv = [compute_router_inv_rms(s, router.eps) for s in srcs_bf16]

    def f_router(*ss: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return router(list(ss), return_weights=True, source_inv_rms=cached_inv)

    def f_ref(*ss: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _route_impl(router.query.float(), router.bias.float(), router.eps, *ss)

    (out_p, w_p), (out_t, w_t) = cast(
        tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        torch.func.jvp(f_router, srcs_bf16, tans_bf16),
    )
    (ref_p, rw_p), (ref_t, rw_t) = cast(
        tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        torch.func.jvp(f_ref, srcs_bf16, tans_bf16),
    )
    assert torch.allclose(out_p, ref_p, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_p, rw_p, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_t, ref_t, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w_t, rw_t, atol=1e-4, rtol=1e-4)

    # vmap over batch axis on BF16.
    batched_srcs = tuple(torch.randn((3, 4, D), dtype=torch.bfloat16) for _ in range(n_sources))
    v_out, v_w = torch.func.vmap(
        lambda *ss: router(list(ss), return_weights=True)
    )(*batched_srcs)
    for b in range(3):
        b_srcs = [s[b] for s in batched_srcs]
        ref_b_out, ref_b_w = _route_impl(router.query.float(), router.bias.float(), router.eps, *b_srcs)
        assert torch.allclose(v_out[b], ref_b_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v_w[b], ref_b_w, atol=1e-5, rtol=1e-5)
        r_out, r_w = router(b_srcs, return_weights=True)
        # _BlockRouterFn uses addcmul_ (FMA) vs _route_impl mul+add: within 1 BF16 ULP.
        assert torch.allclose(v_out[b].float(), r_out.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(v_w[b], r_w, atol=1e-5, rtol=1e-5)

    # jacrev on BF16.
    small_srcs = tuple(torch.randn((2, D), dtype=torch.bfloat16) for _ in range(n_sources))
    jac_got = torch.func.jacrev(
        lambda s0: router([s0, *small_srcs[1:]], return_weights=False).float().sum()
    )(small_srcs[0])
    jac_ref = torch.func.jacrev(
        lambda s0: _route_impl(
            router.query.float(), router.bias.float(), router.eps, s0, *small_srcs[1:]
        )[0].float().sum()
    )(small_srcs[0])
    assert torch.allclose(jac_got.float(), jac_ref.float(), atol=1e-4, rtol=1e-4)

    # 2. Large FP32 exceeding _STACKED_ROUTER_MAX_ELEMENTS (512 * 1024).
    # n_sources * (1 * 32769 * 8) = n_sources * 262152 > 524288.
    large_srcs = tuple(torch.randn((1, 32769, D), dtype=torch.float32) for _ in range(n_sources))
    large_tans = tuple(torch.randn((1, 32769, D), dtype=torch.float32) for _ in range(n_sources))
    (lp, lw), (lt, lwt) = cast(
        tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        torch.func.jvp(
            lambda *ss: router(list(ss), return_weights=True), large_srcs, large_tans
        ),
    )
    (rlp, rlw), (rlt, rlwt) = cast(
        tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        torch.func.jvp(f_ref, large_srcs, large_tans),
    )
    assert torch.allclose(lp, rlp, atol=1e-6, rtol=1e-6)
    assert torch.allclose(lw, rlw, atol=1e-6, rtol=1e-6)
    assert torch.allclose(lt, rlt, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lwt, rlwt, atol=1e-5, rtol=1e-5)


def test_dynamo_zero_graph_breaks_after_cache_clear_and_bf16() -> None:
    """Fresh mask caches and BF16 BlockRouter still produce 0 Dynamo graph breaks."""
    from sprout import gdn_ops
    from sprout.hf import SproutConfig, SproutForCausalLM

    gdn_ops._GDN_TRIL_CACHE.clear()
    gdn_ops._CAUSAL_MASK_CACHE.clear()
    torch.manual_seed(295)
    hf_cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="bfloat16",
    )
    lm = SproutForCausalLM(hf_cfg)
    torch.nn.Module.to(lm, dtype=torch.bfloat16)
    lm.eval()
    ids = torch.randint(0, hf_cfg.vocab_size, (2, 6))
    exp_lm = torch._dynamo.explain(lm)(input_ids=ids)
    assert exp_lm.graph_break_count == 0, f"BF16 SproutForCausalLM graph breaks: {exp_lm.break_reasons}"


@pytest.mark.parametrize(
    "layer_types",
    [
        ["linear_attention", "linear_attention"],
        ["linear_attention", "full_attention", "linear_attention", "full_attention"],
    ],
)
def test_multistep_cached_autograd_exact_prefix_grad_parity(layer_types: list[str]) -> None:
    """Multi-step cached autograd preserves GDN + KV gradients matching single-pass forward+backward."""
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(310)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        layer_types=layer_types,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    e_full = torch.randn(1, 7, 16, requires_grad=True)
    y_full = cast(torch.Tensor, lm(inputs_embeds=e_full).logits)
    y_full[:, 4:, :].sum().backward()
    assert e_full.grad is not None
    g_full = e_full.grad.detach().clone()

    e1 = e_full.detach()[:, :4, :].clone().requires_grad_(True)
    e2 = e_full.detach()[:, 4:, :].clone().requires_grad_(True)
    o1 = lm(inputs_embeds=e1, use_cache=True)
    o2 = lm(inputs_embeds=e2, cache=o1.cache, use_cache=True)
    assert torch.allclose(cast(torch.Tensor, o2.logits), y_full[:, 4:, :], atol=1e-5, rtol=1e-5)
    cast(torch.Tensor, o2.logits).sum().backward()
    assert e1.grad is not None and e2.grad is not None
    assert torch.allclose(e1.grad, g_full[:, :4, :], atol=1e-4, rtol=1e-4)
    assert torch.allclose(e2.grad, g_full[:, 4:, :], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("suffix_len", [1, 3])
@pytest.mark.parametrize("use_cache", [False, True])
def test_inference_mode_cache_to_enable_grad_suffix_backward(
    suffix_len: int, use_cache: bool
) -> None:
    """Continuing an inference_mode() SproutCache under enable_grad() backprops cleanly."""
    from sprout.gdn_ops import gdn_wy_precompute, gdn_wy_query
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(311)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (1, 4))
    with torch.inference_mode():
        o1 = lm(input_ids=ids, use_cache=True)
    e2 = torch.randn(1, suffix_len, 16, requires_grad=True)
    o2 = lm(inputs_embeds=e2, cache=o1.cache, use_cache=use_cache)
    cast(torch.Tensor, o2.logits).sum().backward()
    assert e2.grad is not None and torch.isfinite(e2.grad).all()

    if suffix_len == 1 and not use_cache:
        with torch.inference_mode():
            st_inf = torch.randn(1, 2, 4, 4)
        q = torch.randn(1, 2, 3, 4, requires_grad=True)
        k = torch.randn(1, 2, 3, 4, requires_grad=True)
        v = torch.randn(1, 2, 3, 4, requires_grad=True)
        g = -torch.rand(1, 2, 3) * 0.2
        b = torch.rand(1, 2, 3)
        chunks = gdn_wy_precompute(k, v, g, b, initial_state=st_inf)
        gdn_wy_query(q, chunks).sum().backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()


def test_functorch_transforms_across_chunked_ce_l2norm_and_downstream_vmap() -> None:
    """torch.func.{grad, vmap, jacrev} work across chunked CE, MPS l2norm, and BF16 BlockRouter."""
    from sprout.gdn_ops import l2norm
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(312)
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        routing_block_size=2,
        dtype="bfloat16",
    )
    lm = SproutForCausalLM(cfg)
    torch.nn.Module.to(lm, dtype=torch.bfloat16)
    lm.eval()
    ids = torch.randint(0, 32, (2, 5))

    # 1. torch.func.grad through SproutForCausalLM(..., labels=...) (_ChunkedShiftedCrossEntropyFn).
    params: dict[str, torch.Tensor] = dict(lm.named_parameters())

    def _loss_fn(p: dict[str, torch.Tensor]) -> torch.Tensor:
        out = torch.func.functional_call(lm, p, (ids,), {"labels": ids})
        return cast(torch.Tensor, out.loss)

    grads = torch.func.grad(_loss_fn)(params)
    assert all(torch.isfinite(g).all() for g in grads.values())

    # 2. torch.func.vmap wrapping downstream weight while upstream BF16 BlockRouter sees plain tensors.
    w_batch = torch.randn(3, 32)
    vm = torch.func.vmap(lambda w: (cast(torch.Tensor, lm(ids).logits).float() @ w).sum())(w_batch)
    assert vm.shape == (3,) and torch.isfinite(vm).all()

    # 3. torch.func.jacrev through l2norm on CPU and MPS.
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    for dev in devs:
        t = torch.randn(2, 4, 8, device=dev)
        j = torch.func.jacrev(lambda z: l2norm(z).sum())(t)
        assert j.shape == t.shape and torch.isfinite(j).all()

    # 4. torch.func.vmap with 2D attention_mask + int32 labels + MPS RMSNorm jvp.
    ee = torch.randn(3, 1, 5, 16, dtype=torch.bfloat16)
    mk = torch.ones(3, 1, 5, dtype=torch.long)
    vm_mask = torch.func.vmap(
        lambda e_i, m_i: cast(
            torch.Tensor,
            torch.func.functional_call(lm, params, (), {"inputs_embeds": e_i, "attention_mask": m_i}).logits,
        )
    )(ee, mk)
    assert vm_mask.shape == (3, 1, 5, 32) and torch.isfinite(vm_mask).all()

    labels_i32 = ids.to(torch.int32)
    g_i32 = torch.func.grad(
        lambda p: cast(
            torch.Tensor,
            torch.func.functional_call(lm, p, (ids,), {"labels": labels_i32}).loss,
        )
    )(params)
    assert all(torch.isfinite(g).all() for g in g_i32.values())

    if torch.backends.mps.is_available():
        from sprout.blocks import RMSNorm

        rn = RMSNorm(16).to("mps")
        x_m = torch.randn(2, 4, 16, device="mps")
        dx_m = torch.randn_like(x_m)
        y_m, dy_m = cast(tuple[torch.Tensor, torch.Tensor], torch.func.jvp(rn, (x_m,), (dx_m,)))
        assert torch.isfinite(y_m).all() and torch.isfinite(dy_m).all()


def test_second_order_autograd_and_frozen_kv_multistep_cache_autograd() -> None:
    """Custom autograd.Functions support exact create_graph=True 2nd-order grads, and frozen-KV cached backward works."""
    import torch.nn.functional as F
    from sprout.blocks import _BlockRouterFn, _route_impl
    from sprout.hf import SproutCache, SproutConfig, SproutForCausalLM, _chunked_shifted_cross_entropy

    torch.manual_seed(313)
    # 1. Exact 2nd-order gradients through _BlockRouterFn and _chunked_shifted_cross_entropy (both single- and multi-chunk).
    q = torch.randn(8, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, dtype=torch.float64, requires_grad=True)
    s0 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    s1 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    out_r, _ = cast(tuple[torch.Tensor, torch.Tensor], _BlockRouterFn.apply(q, b, 1e-6, s0, s1))
    out_ref, _ = _route_impl(q, b, 1e-6, s0, s1)
    g1_r = torch.autograd.grad(out_r.square().sum(), (q, b, s0, s1), create_graph=True)
    g1_ref = torch.autograd.grad(out_ref.square().sum(), (q, b, s0, s1), create_graph=True)
    g2_r = torch.autograd.grad(
        torch.stack([g.square().sum() for g in g1_r]).sum(), (q, b, s0, s1)
    )
    g2_ref = torch.autograd.grad(
        torch.stack([g.square().sum() for g in g1_ref]).sum(), (q, b, s0, s1)
    )
    for gr, gf in zip(g2_r, g2_ref):
        assert torch.allclose(gr, gf, atol=1e-6, rtol=1e-6)

    logits = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, 8, (2, 5))
    loss_ref = F.cross_entropy(logits[:, :-1, :].reshape(-1, 8), labels[:, 1:].reshape(-1))
    (g1_ref_l,) = torch.autograd.grad(loss_ref, (logits,), create_graph=True)
    (g2_ref_l,) = torch.autograd.grad(g1_ref_l.square().sum(), (logits,))
    for cs in (2, 4096):
        loss = _chunked_shifted_cross_entropy(logits, labels, chunk_size=cs)
        (g1_l,) = torch.autograd.grad(loss, (logits,), create_graph=True)
        assert g1_l.requires_grad
        (g2_l,) = torch.autograd.grad(g1_l.square().sum(), (logits,))
        assert torch.allclose(g2_l, g2_ref_l, atol=1e-6, rtol=1e-6)

    # 2. Multi-step cached autograd when K/V are frozen (requires_grad=False) and only Q is trainable.
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        layer_types=["full_attention", "full_attention"],
        routing_block_size=2,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    layer0 = cast(Any, lm.model.layers[0])
    layer0.self_attn.q_proj.weight.requires_grad_(True)

    ids = torch.randint(0, 32, (2, 6))
    c = SproutCache(2)
    o1 = lm(input_ids=ids[:, :3], cache=c, use_cache=True)
    o2 = lm(input_ids=ids[:, 3:], cache=c, use_cache=True)
    (cast(torch.Tensor, o1.logits).sum() + cast(torch.Tensor, o2.logits).sum()).backward()
    assert layer0.self_attn.q_proj.weight.grad is not None
    assert torch.isfinite(layer0.self_attn.q_proj.weight.grad).all()


def test_whole_sprout_audit_r1_blocks_and_hf() -> None:
    from sprout import BGDNMixer, BlockRouter, BTGAAttention, HybridTransformer, OrganismConfig
    from sprout.hf import SproutConfig, SproutForCausalLM

    torch.manual_seed(314)
    # 1. BlockRouter preserves FP32 math under CPU BF16 autocast.
    router = BlockRouter(16, 3)
    router.query.data.normal_()
    srcs = [torch.randn(2, 8, 16, requires_grad=True) for _ in range(3)]
    out_ref = router(srcs)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_ac = router(srcs)
    assert torch.allclose(out_ac, out_ref, atol=1e-6, rtol=1e-6)

    # 2. T == 0 with last_only=True in BTGAAttention and BGDNMixer.
    btga = BTGAAttention(16, 2, causal=True)
    assert btga(torch.randn(2, 0, 16), last_only=True).shape == (2, 0, 16)
    bgdn = BGDNMixer(16, 2)
    assert bgdn(torch.randn(2, 0, 16), last_only=True).shape == (2, 0, 16)
    assert bgdn(torch.randn(0, 0, 16), last_only=True).shape == (0, 0, 16)

    # 3. CPU forward-mode AD (torch.func.jvp) works for BTGAAttention and SproutForCausalLM.
    x_jvp = torch.randn(2, 8, 16)
    jvp_btga = torch.func.jvp(btga, (x_jvp,), (torch.ones_like(x_jvp),))
    assert torch.isfinite(cast(torch.Tensor, jvp_btga[1])).all()

    cfg = SproutConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        routing_block_size=2,
        vocab_size=64,
        dtype="float32",
    )
    lm = SproutForCausalLM(cfg).eval()
    emb = torch.randn(2, 6, 16)
    jvp_lm = torch.func.jvp(
        lambda e: lm(inputs_embeds=e).logits, (emb,), (torch.ones_like(emb),)
    )
    assert torch.isfinite(cast(torch.Tensor, jvp_lm[1])).all()

    # 4. SproutAttention caches matching KV dtypes under autocast so subsequent non-autocast decode works.
    ids = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            o1 = lm(ids[:, :4], use_cache=True)
        assert o1.cache is not None
        assert o1.cache.key_cache[1] is not None and o1.cache.value_cache[1] is not None
        assert o1.cache.key_cache[1].dtype == o1.cache.value_cache[1].dtype
        o2 = lm(ids[:, 4:5], cache=o1.cache, use_cache=True)
        assert torch.isfinite(o2.logits).all()

    # 5. HF gradient_checkpointing_enable() works cleanly on SproutForCausalLM.
    lm_gc = SproutForCausalLM(cfg).train()
    lm_gc.gradient_checkpointing_enable()
    out_gc = lm_gc(ids, labels=ids)
    assert out_gc.loss is not None and torch.isfinite(out_gc.loss)
    out_gc.loss.backward()
    assert lm_gc.model.embed_tokens.weight.grad is not None

    # 6. torch.compile(fullgraph=True) with 2D attention_mask on SproutForCausalLM (direct compile).
    mask2d = torch.ones((2, 6), dtype=torch.long)
    lm_compiled = torch.compile(lm, fullgraph=True)
    out_c = lm_compiled(ids, attention_mask=mask2d)
    assert torch.isfinite(out_c.logits).all()

    # 7. MPS BTGAAttention FP16 T <= 32 stability + HybridTransformer(readout="last") MPS grad parity.
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        m_fp16 = BTGAAttention(64, 1, head_dim=64, causal=True).to(dev, dtype=torch.float16).eval()
        with torch.no_grad():
            m_fp16.q_proj.weight.copy_(torch.eye(64, device=dev, dtype=torch.float16))
            m_fp16.k_proj.weight.copy_(torch.eye(64, device=dev, dtype=torch.float16))
            m_fp16.q_norm.weight.fill_(1500.0)
            x16 = torch.ones(1, 16, 64, device=dev, dtype=torch.float16)
            assert torch.isfinite(m_fp16(x16)).all()

        ocfg = OrganismConfig(
            arch="hybrid", vocab_size=32, d_model=64, n_layers=4, n_heads=4, readout="last"
        )
        m_cpu = HybridTransformer(ocfg)
        m_mps = HybridTransformer(ocfg).to(dev)
        m_mps.load_state_dict(m_cpu.state_dict())
        toks = torch.randint(0, 32, (2, 70))
        y_cpu = m_cpu(toks)
        y_mps = m_mps(toks.to(dev))
        assert torch.allclose(y_mps.cpu(), y_cpu, atol=1e-4, rtol=1e-4)
        y_cpu.square().sum().backward()
        y_mps.square().sum().backward()
        for (n, pc), (_, pm) in zip(m_cpu.named_parameters(), m_mps.named_parameters()):
            assert pc.grad is not None and pm.grad is not None, f"missing grad for {n}"
            assert torch.allclose(pm.grad.cpu(), pc.grad, atol=3e-3, rtol=3e-3), f"mismatch {n}"


def test_adversarial_r1_beam_search_and_mps_forward_ad() -> None:
    from sprout.blocks import BTGAAttention, RMSNorm
    from sprout.hf import SproutAttention, SproutConfig, SproutForCausalLM

    torch.manual_seed(912)
    # 1. SproutCache supports beam search (num_beams > 1) with use_cache=True matching use_cache=False.
    cfg = SproutConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        routing_block_size=2,
    )
    lm = SproutForCausalLM(cfg).eval()
    prompt = torch.randint(1, 32, (2, 4))
    gen_cached = cast(torch.Tensor, cast(Any, lm).generate(
        prompt, max_new_tokens=3, num_beams=2, do_sample=False, use_cache=True, pad_token_id=0
    ))
    gen_uncached = cast(torch.Tensor, cast(Any, lm).generate(
        prompt, max_new_tokens=3, num_beams=2, do_sample=False, use_cache=False, pad_token_id=0
    ))
    assert torch.equal(gen_cached, gen_uncached)

    # 2. MPS forward-AD / torch.func.jvp for SproutAttention, BTGAAttention (T > 32), and dual-weight RMSNorm.
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        cfg_attn = SproutConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            head_dim=8,
            routing_block_size=1,
            layer_types=["full_attention"],
        )
        sa = SproutAttention(cfg_attn, 0).to(dev)
        x8 = torch.randn(1, 8, 16, device=dev)
        jvp_sa = torch.func.jvp(lambda t: sa(t)[0], (x8,), (torch.ones_like(x8),))
        assert torch.isfinite(cast(torch.Tensor, jvp_sa[1])).all()

        btga = BTGAAttention(16, n_heads=2, causal=True).to(dev)
        x33 = torch.randn(1, 33, 16, device=dev)
        jvp_btga = torch.func.jvp(btga, (x33,), (torch.ones_like(x33),))
        assert torch.isfinite(cast(torch.Tensor, jvp_btga[1])).all()

        rn = RMSNorm(16).to(dev)
        x4 = torch.randn(1, 4, 16, device=dev)
        with torch.autograd.forward_ad.dual_level():
            old_w = rn.weight
            assert old_w is not None
            cast(Any, rn._parameters)["weight"] = torch.autograd.forward_ad.make_dual(
                old_w.detach(), torch.ones_like(old_w)
            )
            try:
                out_d = rn(x4)
                _, tang = torch.autograd.forward_ad.unpack_dual(out_d)
                assert tang is not None and torch.isfinite(tang).all()
            finally:
                rn._parameters["weight"] = old_w

    # 3. Read-only SproutCache.crop raises RuntimeError; custom autograd functions accept inference_mode inputs.
    from sprout.blocks import BlockRouter
    from sprout.hf import SproutCache, _chunked_shifted_cross_entropy

    c_ro = SproutCache(2)
    c_ro.update(torch.randn(2, 2, 5, 8), torch.randn(2, 2, 5, 8), 0)
    ro = c_ro._readonly_view()
    with pytest.raises(RuntimeError, match="read-only"):
        ro.crop(2)
    with pytest.raises(RuntimeError, match="read-only"):
        ro.crop(0)

    logits_ce = torch.randn(2, 10, 32, requires_grad=True)
    with torch.inference_mode():
        labels_inf = torch.randint(0, 32, (2, 10))
    _chunked_shifted_cross_entropy(logits_ce, labels_inf, chunk_size=2).backward()
    assert logits_ce.grad is not None and torch.isfinite(logits_ce.grad).all()

    br_big = BlockRouter(64, 3)
    with torch.inference_mode():
        srcs_inf = [torch.randn(2, 3000, 64) for _ in range(3)]
    br_big(srcs_inf).sum().backward()
    assert br_big.query.grad is not None and torch.isfinite(br_big.query.grad).all()





