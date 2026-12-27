# rslens

[![CI](https://github.com/stdlogits/core/actions/workflows/ci.yml/badge.svg)](https://github.com/stdlogits/core/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/rslens)](https://pypi.org/project/rslens/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Dual R/S/J/K Jacobian lenses (`rslens.transport`), full-covariance SPD residual metrics & `RSLenses` (`rslens.metric`), pure-weight unit direction & static readout kernels (`rslens.units`), batched CUDA/FP64 FastICA (`rslens.ica`), zero-allocation hidden-state KL (`rslens.kl`), and zero-pickle `.safetensors` lens bundles (`rslens.bundle`).

Part of [`stdlogits/core`](https://github.com/stdlogits/core).

## Installation

```bash
pip install rslens
```

## Highlights

- **Single-pass fused `cov + R + S` fitting:** layer-major contracted-MLP tiling, optional CUDA SR-FP8 caching, offloading, BAR support, exact subspace `basis` and Hutchinson `n_probes`, and `rules="relp" | "standard"`.
- **Full-covariance SPD residual metric:** scale-covariant `S = D_|γ|⁻¹ (D_|γ| Σ D_|γ|)^{1/2} D_|γ|⁻¹`, `polar_matrix`, chunked FP64 `readout_gram`, and `read_metric_matrix` (`S # Q⁻¹`).
- **Cross-runtime `.safetensors` lens bundles:** zero-pickle `stdlogits.lens.v1` format readable directly from Python and Rust/WASM (`melatonin`).

## License & Credits

MIT License. Built by **a9lim** and **treetowntree** (Standard Logits).
