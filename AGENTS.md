# AGENTS.md

Orientation for agents working in `stdlogits/core`.

## What this is

`stdlogits/core` is a public MIT `uv` workspace monorepo holding Standard Logits' shared pure-PyTorch libraries:

- **`packages/relp`** (PyPI `relp-lm`, `import relp`): RelP derivative rules, pure-tensor `StackSpec` IR, structural `from_module` adapters, Euler-conserving prompt-level circuit tracing (`relp.conservative`), hand-written linearized component maps (`linearize`/`jvp`/`vjp`), and CUDA Triton / Apple Silicon MPS Metal kernels.
- **`packages/rslens`** (PyPI `rslens`, `import rslens`, depends on `relp-lm`): R/S Jacobian lens sweeps (`transport`), canonical streaming U-statistic Hessians & `trace_floor` conditioning (`hessian`), full-covariance SPD residual metric & zero-tuning `RSLenses` (`metric`), pure-weight unit direction & static readout kernels (`units`), batched CUDA/FP64 FastICA (`ica`), zero-allocation hidden-state KL (`kl`), and zero-pickle `.safetensors` lens bundles (`bundle`).
- **`packages/sprout`** (PyPI `sprout-lm`, `import sprout`): Bilinear Triply Gated Attention (bTGA), Bilinear Gated DeltaNet (bGDN), Bilinear Kimi Delta Attention (bKDA), Block Attention Residuals (BAR), HF-compatible `SproutForCausalLM` (opt-in `sprout.register_auto()`) & small-organism constructors, `gdn_ops` / `kda_ops`, `NorMuonH` + constant-momentum `NAdam` + `WSDSchedule`, and basis-privilege / `B_h` geometry diagnostics (`diagnostics`).

## Design notes and pitfalls

- **Python 3.11 & Pyright (`drowse` downstream):** `drowse` targets Python `>=3.11` with Pyright (`standard` mode + strict parameter/return/attribute errors) and publishes to PyPI (`drowse.ai`). Because `drowse` depends on `relp` and `rslens`, the workspace targets `requires-python = ">=3.11"`, ships `py.typed` in each package, and runs the same Pyright and Ruff config.
- **Minimal dependencies & lazy optional extras:** `relp` and `sprout` depend only on `torch`; `rslens` depends on `relp`, `safetensors`, and `torch`. Heavy or platform-specific packages (`transformers`, `huggingface-hub`, `triton`, `flash-linear-attention`) are optional extras and imported lazily so lightweight consumers like `tga-algzoo-experiment` avoid pulling in Hugging Face / Arrow stacks and `import sprout` has no import-time global side effects (`sprout.register_auto()` registers HF `Auto*` hooks explicitly).
- **Precision in `relp.layers`:** TF32 on CUDA shifted Pythia-1.4B's R-lens by ~20%, so `relp.layers` runs the primal with TF32 disabled (`no_tf32`) and promotes working precision via `torch.promote_types(dtype, torch.float32)` so FP64 brute-force Jacobian tests match to machine precision.
- **Two distinct RelP regimes:** Jacobian/transport RelP (`relp.rules`, `relp.layers`) keeps true derivatives on softmax attention, output gates, DeltaNet mixing, and `o_norm` (degree 0 → `β_o = 0.5, β_z = 1.0`), answering perturbation/transport questions. Conservative prompt tracing (`relp.conservative`) detaches routing/gates and puts `o_norm` under the LN rule (degree 1 → `β_o = 0.5, β_z = 0.5`) so Euler conservation (`Σ relevance == target`) holds to `~1e-6`. Keeping the two modules separate prevents silent conservation breaks.
- **Public credit:** This is a public Standard Logits MIT repository; public text names authors as `a9lim` and `treetowntree` (no model credits, hosts, or local paths).

## Checks

```bash
uv pip install --no-deps -e packages/relp -e packages/rslens -e packages/sprout
pytest
ruff check packages tests
pyright
```
