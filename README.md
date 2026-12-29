# stdlogits/core

[![CI](https://github.com/stdlogits/core/actions/workflows/ci.yml/badge.svg)](https://github.com/stdlogits/core/actions/workflows/ci.yml)
[![PyPI: relp-lm](https://img.shields.io/pypi/v/relp-lm?label=relp-lm)](https://pypi.org/project/relp-lm/)
[![PyPI: rslens](https://img.shields.io/pypi/v/rslens?label=rslens)](https://pypi.org/project/rslens/)
[![PyPI: sprout-lm](https://img.shields.io/pypi/v/sprout-lm?label=sprout-lm)](https://pypi.org/project/sprout-lm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Typed](https://img.shields.io/badge/typing-typed-brightgreen.svg)](https://typing.python.org/en/latest/spec/distributing.html)

Shared pure-PyTorch interpretability, architecture, and numerical core for [Standard Logits](https://standardlogits.com) — powering [neuron-lens](https://github.com/stdlogits/neuron-lens), [drowse.ai](https://github.com/stdlogits/drowse.ai), [tga-algzoo-experiment](https://github.com/stdlogits/tga-algzoo-experiment), and [tga-retrofit-experiment](https://github.com/stdlogits/tga-retrofit-experiment).

## Packages

| Package | PyPI | Import | Dependencies | What it owns |
|---|---|---|---|---|
| [`packages/relp`](packages/relp/) | [`relp-lm`](https://pypi.org/project/relp-lm/) | `relp` | `torch` *(optional `triton`)* | Pure-tensor decoder-layer IR (`StackSpec`/`BlockSpec`), structural `from_module` adapters, RelP & standard Jacobian rules/ops, Euler-conserving prompt-level circuit tracing (`relp.conservative`), hand-written `linearize`/`jvp`/`vjp`, and CUDA Triton / Apple Silicon Metal kernels. |
| [`packages/rslens`](packages/rslens/) | [`rslens`](https://pypi.org/project/rslens/) | `rslens` | `relp-lm`, `safetensors`, `torch` *(optional `triton`)* | Dual R/S Jacobian lens sweeps (`transport`), canonical streaming U-statistic Hessians & `trace_floor` conditioning (`hessian`), full-covariance SPD residual metric & zero-tuning `RSLenses` (`metric`), pure-weight unit direction & static readout kernels (`units`), batched CUDA/FP64 FastICA (`ica`), zero-allocation hidden-state KL (`kl`), and zero-pickle `.safetensors` lens bundles (`bundle`). |
| [`packages/sprout`](packages/sprout/) | [`sprout-lm`](https://pypi.org/project/sprout-lm/) | `sprout` | `torch` *(optional `[hf]`, `[fla]`)* | Bilinear Triply Gated Attention (bTGA), Bilinear Gated DeltaNet (bGDN), Bilinear Kimi Delta Attention (bKDA), Block Attention Residuals (BAR), HF-compatible `SproutForCausalLM` & small-organism constructors, `gdn_ops` / `kda_ops`, `NorMuonH` + constant-momentum `NAdam` + `WSDSchedule`, and basis-privilege / `B_h` geometry diagnostics (`diagnostics`). |

## Installation

```bash
pip install relp-lm rslens sprout-lm
# optional Hugging Face SproutForCausalLM support:
pip install "sprout-lm[hf]"
```

## Architecture

```mermaid
graph TD
    relp["relp (relp-lm)<br/>StackSpec · adapters · rules · conservative · layers · kernels"]
    rslens["rslens<br/>transport · metric · units · ica · kl · bundle"]
    sprout["sprout (sprout-lm)<br/>blocks · models · hf · gdn_ops · kda_ops · optim · diagnostics"]

    relp --> rslens
    rslens --> nl["neuron-lens"]
    sprout --> nl
    relp --> drowse["drowse"]
    rslens --> drowse
    rslens --> algzoo["tga-algzoo-experiment"]
    sprout --> algzoo
    rslens --> retrofit["tga-retrofit-experiment"]
    sprout --> retrofit
```

## Quickstart

### RelP linearization & conservative circuit tracing

```python
import torch
from relp import from_module, linearize, jvp, vjp, trace

# Zero-copy pure-tensor spec from any supported HF or Sprout decoder stack
spec = from_module(model)

# Hand-written RelP (or rules="standard") linearized layer maps
maps = linearize(spec, input_ids, skip_first=16, rules="relp")
mid, out = jvp(maps[0], tangent)
grad_in = vjp(maps[0], cotangent)

# Exact Euler-conserving single-prompt attribution (freeze_routing or slots)
res = trace(model, input_ids, target_tokens=(ans_id, dist_id), mode="freeze_routing")
assert res.conservation_error < 1e-5
```

### Dual R/S-lenses, FastICA, hidden-state KL & `.safetensors` bundles

```python
from rslens import fit_rs_lenses, save_rs_lenses, fastica_batched, kl_stats_hidden

lenses = fit_rs_lenses(model, docs, skip_first=16, rules="relp")
r_logits = lenses.r_write(layer=4, site="mlp", vec=w_down, W_U=W_U)
save_rs_lenses("lenses.safetensors", lenses, dtype=torch.float32)
```

### Sprout architectures, `NorMuonH`, and basis-privilege diagnostics

```python
import sprout
from sprout import HybridTransformer, OrganismConfig, build_optimizers, unit_cleanliness

cfg = OrganismConfig(arch="hybrid", vocab_size=64, output_size=64, seq_len=32, d_model=64, n_layers=4, n_heads=4, mlp_dim=128)
model = HybridTransformer(cfg)
opt_muon, opt_nadam = build_optimizers(model, lr=5e-4)

# Opt-in Hugging Face Auto* registration for stdlogits/sprout-1.1-*
sprout.register_auto()
```

## Development

Install all three workspace packages editable into your environment:

```bash
uv pip install --no-deps -e packages/relp -e packages/rslens -e packages/sprout
```

Run linting, type checking, tests, and package builds:

```bash
ruff check packages tests
pyright
pytest -q
uv build packages/relp && uv build packages/rslens && uv build packages/sprout
```

## License & Credits

MIT License. Built by **a9lim** and **treetowntree** ([Standard Logits](https://standardlogits.com)).
