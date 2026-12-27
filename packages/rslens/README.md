# rslens

Dual R/S/J/K Jacobian lenses, full-covariance residual metrics, static unit readouts, batched symmetric FastICA basis discovery, zero-allocation hidden-state KL divergence, and zero-pickle `.safetensors` lens bundles (`stdlogits.lens.v1`).

Pure PyTorch on top of [`relp`](../relp), with optional Triton acceleration for CUDA BF16/FP16 logsumexp.

## Modules

- `rslens.metric`: Full-covariance SPD residual metrics (`Sums`, `from_cov`, `polar_matrix`, `readout_gram`, `read_metric_matrix`) and the `RSLenses` dual projection wrapper.
- `rslens.transport`: R-lens, S-lens, fused `joint_doc`, targeted `input_reads_doc`, and high-level `fit_rs_lenses` estimators across dense, gated/bTGA attention, Gated DeltaNet/bGDN, sparse MoE, parallel residual, and Block Attention Residual (BAR) stacks.
- `rslens.units`: Pure-weight `relp.BlockSpec` unit direction extractors and static readout kernels (`layer_reads`, `s_tops`, `null_share`, `footprint_z`, `own_token_z`, `copy_score`).
- `rslens.ica`: Exact-inverse live-subspace PCA whitening, batched symmetric `logcosh` FastICA, and block-split `fit_heads`.
- `rslens.kl`: Chunked hidden-state KL divergence (`precompute_hidden_kl_ref_from_hidden`, `kl_stats_hidden`, `kl_on_off_masked_hidden`) and exact `scalar_r2`.
- `rslens.bundle`: Atomic zero-pickle `.safetensors` serialization (`save_rs_lenses`, `load_rs_lenses`, `save_bundle`, `load_bundle`).

## Credits

Created by a9lim and treetowntree (Standard Logits). Licensed under the MIT License.
