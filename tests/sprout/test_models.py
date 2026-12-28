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

