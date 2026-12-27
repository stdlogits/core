# relp

Pure-PyTorch implementation of RelP (Relevance Propagation) derivative rules, zero-copy decoder-layer specs, fast linearized JVP/VJP maps, and Euler-conserving prompt-level circuit tracing.

## Overview

- `relp.spec`: Pure-tensor zero-copy specifications (`StackSpec`, `BlockSpec`, `AttentionSpec`, `DeltaNetSpec`, `DenseMLPSpec`, `MoESpec`, `NormSpec`, `RouterSpec`).
- `relp.adapters`: Duck-typed `from_module` and per-layer `block_to_spec` adapters covering pre-norm, sandwich, outputs-only, parallel residual, GPT-2 `Conv1D`, zero-centred `1 + w` RMSNorms, Gated DeltaNet / bGDN, sparse MoE, and Block Attention Residual (BAR) architectures.
- `relp.rules`: RelP derivative rules (`LN`, `identity`, `half` rules) and the `relp_rules` autograd context manager for `nn.Module` stacks.
- `relp.ops`: Differentiable functional RelP ops on pure-tensor specs.
- `relp.layers`: Fast linearized layer maps (`linearize`, `jvp`, `vjp`, `stack_jvp`, `stack_vjp`, tiled MLP contractions, host offloading).
- `relp.conservative`: Euler-conserving prompt-level attribution (`trace`, `begin_trace`, `TraceSession`) supporting both `mode="freeze_routing"` and `mode="slots"`.
- `relp.kernels`: Optional Apple Silicon MPS Metal shaders and CUDA Triton kernels.

## Credits

Created by a9lim and treetowntree (Standard Logits).
