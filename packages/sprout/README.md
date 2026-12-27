# sprout-lm

Pure-PyTorch reference implementation of Standard Logits' interpretable hybrid Transformer components:

- **Bilinear Triply Gated Attention (bTGA):** SiLU + per-head RMSNorm Q/K, per-head bilinear routing `B_h`, and per-channel sigmoid output gating.
- **Bilinear Gated DeltaNet (bGDN):** Causal depthwise conv + SiLU + L2-normalized Q/K, negative eigenvalues (`beta = 2 * sigmoid(b)`), per-head `B_h`, exact parallel chunked WY recurrence, sequential reference recurrence, and optional CUDA `fla` dispatch.
- **Block Attention Residuals (BAR):** Single-head RMS-normalized depth routing (`BlockRouter`).
- **Organism & Causal LM Models:** Standalone small organisms (`BTGATransformer`, `HybridTransformer`, `BGDNTransformer`) and opt-in Hugging Face integration (`sprout.hf`, `SproutConfig`, `SproutModel`, `SproutForCausalLM`).
- **Optimizers & Schedule:** `NorMuonH` (exact-shape bucketed Hyperball / free-norm updates with FP32 masters), constant-momentum `NAdam`, and `WSDSchedule`.
- **Diagnostics:** Haar-uniform orthogonal sampling, unit cleanliness (excess kurtosis / skewness vs. orthogonal rotation), QK dot concentration, bilinear matrix geometry, exact bTGA pair credits, and exact bGDN unrolling.

## Installation

```bash
pip install sprout-lm
# Optional Hugging Face integration:
pip install 'sprout-lm[hf]'
# Optional CUDA Flash Linear Attention kernels:
pip install 'sprout-lm[fla]'
```

## License

MIT License. Copyright (c) 2026 a9lim and treetowntree.
