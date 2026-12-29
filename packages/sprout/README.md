# sprout-lm (`import sprout`)

[![CI](https://github.com/stdlogits/core/actions/workflows/ci.yml/badge.svg)](https://github.com/stdlogits/core/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/sprout-lm)](https://pypi.org/project/sprout-lm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Clean-room reference implementation of Standard Logits' interpretable transformer architectures and optimizers: Bilinear Triply Gated Attention (**bTGA**), Bilinear Gated DeltaNet (**bGDN**), Bilinear Kimi Delta Attention (**bKDA**), Block Attention Residuals (**BAR**), Hugging Face `SproutForCausalLM` (opt-in `sprout.register_auto()`), portable **NorMuonH** + constant-momentum **NAdam** + **WSDSchedule**, and basis-privilege / `B_h` geometry diagnostics (`sprout.diagnostics`).

Part of [`stdlogits/core`](https://github.com/stdlogits/core).

## Installation

```bash
pip install sprout-lm           # pure PyTorch (blocks, models, gdn_ops, kda_ops, optim, diagnostics)
pip install "sprout-lm[hf]"     # adds Hugging Face SproutForCausalLM & Hub loader
```

## License & Credits

MIT License. Built by **a9lim** and **treetowntree** (Standard Logits).
