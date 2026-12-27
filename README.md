# stdlogits/core

Shared PyTorch interpretability, architecture, and numerical core for Standard Logits (`uv` workspace, MIT, Python >= 3.11, `py.typed`).

## Packages

| Package | PyPI Name | Import | Owns |
|---|---|---|---|
| `packages/relp` | `relp` | `relp` | Pure-tensor decoder-layer IR (`StackSpec`/`BlockSpec`), structural `from_module` adapters, RelP & standard Jacobian rules/ops, Euler-conserving prompt-level tracing (`relp.conservative`), hand-written `linearize`/`jvp`/`vjp`, and CUDA Triton / Apple Silicon Metal kernels. |
| `packages/rslens` | `rslens` | `rslens` | Dual R/S/J/K Jacobian lens sweeps (`transport`), full-covariance residual metrics & `RSLenses` (`metric`), static unit direction & readout kernels (`units`), batched CUDA/FP64 FastICA (`ica`), zero-allocation hidden-state KL (`kl`), and zero-pickle `.safetensors` lens bundles (`bundle`). |
| `packages/sprout` | `sprout-lm` | `sprout` | Bilinear Triply Gated Attention (bTGA), Bilinear Gated DeltaNet (bGDN), Block Attention Residuals (BAR), Hugging Face `SproutForCausalLM` & small-organism constructors, `gdn_ops`, `NorMuonH` + constant-momentum `NAdam` + `WSDSchedule`, and basis-privilege / `B_h` geometry diagnostics (`diagnostics`). |

## Development

Install all three workspace packages editable into the shared Python environment:

```bash
uv pip install -e packages/relp -e packages/rslens -e packages/sprout
```

Run tests, linting, and type checking:

```bash
pytest
ruff check packages tests
pyright
```

## Credits

Built by a9lim and treetowntree (Standard Logits).
