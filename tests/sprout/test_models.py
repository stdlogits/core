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

    # FP64 exact numerical parity + autograd + verify no [N, B, T, d] torch.stack.
    sources_f64 = [torch.randn((2, 5, d_model), dtype=torch.float64, requires_grad=True) for _ in range(4)]
    orig_stack = torch.stack
    stacked_ndims: list[tuple[int, ...]] = []

    def tracking_stack(tensors: Any, dim: int = 0, **kwargs: Any) -> torch.Tensor:
        res = orig_stack(tensors, dim=dim, **kwargs)
        stacked_ndims.append(tuple(res.shape))
        return res

    monkeypatch.setattr(torch, "stack", tracking_stack)
    out, weights = router(sources_f64, return_weights=True)
    assert stacked_ndims == []
    with torch.no_grad():
        router([s.detach() for s in sources_f64], return_weights=True)
    monkeypatch.undo()

    # Never stack [N, B, T, d_model]; inference path only stacks [N, B, T] logits.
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
