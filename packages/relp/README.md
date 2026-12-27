# relp-lm (`import relp`)

[![CI](https://github.com/stdlogits/core/actions/workflows/ci.yml/badge.svg)](https://github.com/stdlogits/core/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/relp-lm)](https://pypi.org/project/relp-lm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

RelP (Relevance Propagation) derivative rules, pure-tensor decoder-layer specs (`StackSpec`/`BlockSpec`), structural `from_module` adapters, Euler-conserving prompt-level circuit tracing (`relp.conservative`), hand-written linearized component maps (`linearize`/`jvp`/`vjp`), and CUDA Triton / Apple Silicon Metal kernels in PyTorch.

Part of [`stdlogits/core`](https://github.com/stdlogits/core).

## Installation

```bash
pip install relp-lm
```

## Highlights

- **Pure-tensor `StackSpec` IR:** zero-copy weight views supporting pre-norm, sandwich, outputs-only, parallel residual, LayerNorm, zero-centred `1 + w` RMSNorm, Gemma 2 `logit_softcap`, Daughter `key_shift_dims`/`pos_bias`, Gated DeltaNet / bGDN, bTGA, MoE, and Block Attention Residuals (BAR).
- **Two clean RelP regimes:** Jacobian/transport RelP (`relp.rules`, `relp.ops`, `relp.layers`, plus `rules="standard"` true Jacobians) and Euler-conserving prompt tracing (`relp.conservative`: `freeze_routing` and Gauss-Legendre `slots`, conserving to `< 1e-5`).
- **Fast kernels:** guarded CUDA Triton kernels and Apple Silicon Metal shaders, with strict IEEE FP32 primals (`no_tf32`) and FP64 verification parity.

## License & Credits

MIT License. Built by **a9lim** and **treetowntree** (Standard Logits).
