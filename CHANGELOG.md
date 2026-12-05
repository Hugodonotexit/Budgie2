# Changelog

## Unreleased

### Added

- `kda_decode.py`: one decoding step of KDA as a single Triton kernel (state read and written once, fp32 in registers,
  fp16 + scale or fp32 storage); tested through Triton's CPU interpreter.

### Changed

- Context 512k instead of 1M (`max_position_embeddings` 524,288, tokenizer `model_max_length` too); the MQA window is
  131,072 at dilation 4 (reach 512k), was 262,144 (reach 1M). YaRN x8 now means 64k -> 512k. Cache per token is
  unchanged (1,780 B); one 512k-token sequence needs 0.97 GiB.
- KDA's fast GPU path is on by default for CUDA inputs (hand-written backward, fused fp16 chunk kernels, fp16
  tensor-core matmuls, Triton state scan), with fallbacks when a kernel cannot build; the log decay, solve, carried
  state and accumulators stay fp32. CPU emulation: ~5e-4 relative output error. Not yet run on a GPU.
- SWA: window 1,024 undilated instead of 256 at dilation 4. Same reach and cache (a 1k-token ring), every recent token
  a separate key; ~2% more forward FLOPs.

## 0.1.0 (2026-12-05)

First version, forked from Budgie 1 (`hsa-transformers/budgie` at `ea574c7`; the first commit of this repository is that
code unchanged).

### Added

- KDA layers (`kda.py`): Budgie 1's Kimi Delta Attention as a layer mixer, one half-life grid over all KDA layers,
  fp16 + per-row scale cached state.
- CSA and HCA (`compressed.py`): DeepSeek-V4-style compressed sparse / heavily compressed attention with a lightning
  indexer and its KL loss, shared K = V entries, partial RoPE with the output rotated back.
- Per-kind head size, KV heads and partial RoPE in the windowed attention (`attention.py`, `rotary.py`).
- Engram memory (`engram.py`): hashed 2-4-grams read through a context gate at several depths.
- `Budgie2Cache` for every layer kind; block-pair sharing of MQA K/V and CSA entries.
- `tools/count_params.py`; `docs/design.md`, `docs/structure.svg` and its generator.

### Changed

- Package `budgie2`, model type `budgie2`, classes `Budgie2*`, custom ops `budgie2::*`, environment switches `BUDGIE2_*`,
  so Budgie 1 and Budgie 2 load in one process. The fused kernel loaders read only this repository's `fused/`.
- Default architecture: width 1280, 10 blocks of `KDA, SWA, KDA, HCA, KDA, SWA, KDA, CSA, KDA, MQA`, FFN [1600] x 3,
  2.20 B parameters. The config describes layer kinds in `mixer_types` (transformers reserves `layer_types`).

### Removed

- The retention-branch wiring (`SUM`), the NSA-style `sparse_global` text layers, input-only n-grams, the CUDA-graph
  decoder (`decode.py`) and long-context training mode (`chunked.py`, `offload.py`).
