# rslens

[![CI](https://github.com/stdlogits/core/actions/workflows/ci.yml/badge.svg)](https://github.com/stdlogits/core/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/rslens)](https://pypi.org/project/rslens/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Dual R/S Jacobian lenses with canonical streaming Hessians (`rslens.transport`, `rslens.hessian`), full-covariance SPD residual metrics & `RSLenses` (`rslens.metric`), pure-weight unit direction & static readout kernels (`rslens.units`), batched CUDA/FP64 FastICA (`rslens.ica`), zero-allocation hidden-state KL (`rslens.kl`), and zero-pickle `.safetensors` lens bundles (`rslens.bundle`).

Part of [`stdlogits/core`](https://github.com/stdlogits/core).

## Installation

```bash
pip install rslens
```

## Highlights

- **Single-pass fused `cov + R/HR + S/HS` fitting:** layer-major contracted-MLP tiling, canonical streaming U-statistic Hessians on both R- and S-lenses (`DEFAULT_MAX_POSITIONS = 48` Horvitz–Thompson subsampling), optional CUDA SR-FP8 caching, offloading, BAR support, exact subspace `basis` and Hutchinson `n_probes`, and `rules="relp" | "standard"`.
- **Zero-tuning canonical readouts:** no `floor_frac` constants anywhere; every readout follows the 3-rule readout law below.
- **Full-covariance SPD residual metric:** scale-covariant `S = D_|γ|⁻¹ (D_|γ| Σ D_|γ|)^{1/2} D_|γ|⁻¹`, embedding-Gram `polar_matrix`, chunked FP64 `readout_gram` / `embed_gram`, and Hessian-floored `read_metric_matrix` (`S # Q⁻¹`).
- **Cross-runtime `.safetensors` lens bundles:** zero-pickle `stdlogits.lens.v1` format readable directly from Python and Rust/WASM (`melatonin`).

## Canonical Readout Law

`rslens` stores raw lenses and canonical Hessians (`R` + `HR`, `S` + `HS`, `cov`) and applies a single zero-tuning readout law at read time:

1. **Store raw.** Fits always accumulate raw `(R, HR)`, raw `(S, HS)`, and `cov` — never baking conditioning into stored lenses.
2. **Natural-handed reads** (the input already matches what the lens accepts: vectors through `R`, covectors through `S`) **apply two-sided `trace_floor` Hessian conditioning** (`sides="both"`, `power=0.5`), with no polar/Gram converter.
3. **Cross-handed reads** (the input is the opposite type: covectors through `R`, vectors through `S`) **convert with a vocab-Gram polar factor on the *raw* lens, floored by the Hessian's trace noise energy** $\bar{\nu}$, with no separate lens conditioning (avoiding double-damping or re-inflation).

Let $S = L L^\top$ be the residual metric (`from_cov`), $\Gamma_U = \bar{W}_U^\top \bar{W}_U$ (`readout_gram`), and $\Gamma_E = \bar{W}_E^\top \bar{W}_E$ (`embed_gram`). Define the zero-tuning trace-floor operator (`condition_trace_floor`, `sides="both"`, $p = \tfrac{1}{2}$):

$$\tilde{M}_{\text{tf}} = \left(\Sigma_{\text{out}}^+ + \tfrac{\|M\|_F^2}{d_{\text{out}}} I\right)^{-1/4}\!\left(\tfrac{\|M\|_F^2}{d_{\text{out}}}\right)^{1/4} M \left(\Sigma_{\text{in}}^+ + \tfrac{\|M\|_F^2}{d_{\text{in}}} I\right)^{-1/4}\!\left(\tfrac{\|M\|_F^2}{d_{\text{in}}}\right)^{1/4}$$

and the Hessian trace noise floors:

$$\bar{\nu}_R = \frac{\alpha_U}{d}\operatorname{tr}\!\left((L^\top \Sigma_{R,\text{in}} L)^+\right), \quad \alpha_U = \frac{\operatorname{tr}(L^\top J^\top \Gamma_U J L)}{\operatorname{tr}(L^\top J^\top J L)}$$

$$\bar{\nu}_S = \frac{\alpha_E}{d}\operatorname{tr}(\Sigma_{S,\text{out}}^+), \quad \alpha_E = \frac{\operatorname{tr}(K \Gamma_E K^\top)}{\operatorname{tr}(K K^\top)}$$

| Read | Input object | Readout formula | Converter / conditioning |
|---|---|---|---|
| **`R-in`** (`r_read`) | Read covector $c$ | $\bar{W}_U \, J \, (G_R c)$ | $G_R = L \left(L^\top J^\top \Gamma_U J L + \bar{\nu}_R I\right)^{-1/2} L^\top$ *(unit median diag, raw $J$)* |
| **`R-out`** (`r_write`) | Write vector $v$ | $\bar{W}_U \, \tilde{J}_{\text{tf}} \, v$ | $\tilde{J}_{\text{tf}}$ from $(\Sigma_{R,\text{out}}, \Sigma_{R,\text{in}})$ (`sides="both"`) |
| **`R-residual`** (`r_write` / Drowse) | Residual vector $h$ | $\bar{W}_U \, \text{norm}(\tilde{J}_{\text{tf}} \, h)$ | $\tilde{J}_{\text{tf}}$ from $(\Sigma_{R,\text{out}}, \Sigma_{R,\text{in}})$ (`sides="both"`) |
| **`S-in`** (`s_read`) | Read covector $c$ | $c^\top \tilde{K}_{\text{tf}} \, \bar{W}_E^\top$ | $\tilde{K}_{\text{tf}}$ from $(\Sigma_{S,\text{out}}, \Sigma_{S,\text{in}})$ (`sides="both"`) |
| **`S-out`** (`s_write`) | Write vector $v$ | $v^\top P_E \, K \, \bar{W}_E^\top$ | $P_E = \left(K \Gamma_E K^\top + \bar{\nu}_S I\right)^{-1/2}$ *(unit mean diag, raw $K$, Euclidean)* |
| **`S-residual`** (`s_write`) | Residual vector $h$ | $h^\top P_E \, K \, \bar{W}_E^\top$ | Same $P_E$ as `S-out` *(Euclidean — avoids inverting residual nullspace $S^{-1}$)* |

## License & Credits

MIT License. Built by **a9lim** and **treetowntree** (Standard Logits).
