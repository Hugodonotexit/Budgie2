# Changelog

## 2026-12-08: distillation in every stage, adaptive rows, a Windows teacher, a fourth card

* Alpha never drops below 0.3 (`KD_ALPHA_FLOOR`): stage 1 ramps 1 -> 0.3 by step 10,000 and holds, later stages start
  there; the stop rule is off; rows over `kd.max_seq_len` (4,096) ask no teacher.
* `kd.row_fraction: "auto"`: each rank sets how many rows it sends from how long it waits (`distill.AutoRows`).
  Tested on CPU only.
* `kd/windows/start_teacher.bat`: a Qwen4 Q4 teacher on a Windows PC from the share; `--event-file`; llama.cpp library
  loading and a build check that work on Windows.
* A teacher that dies without closing its connection is dropped by TCP keepalive; the hung-server limit follows the
  server's speed instead of a flat 300 s.
* Resume on a different number of cards keeps the Engram tables' optimizer moments (they restarted at zero).
* Opt-in smaller optimizer state (`opt_state.py`): `muon_state_dtype: "int8"`, `adam_state_dtype: "float16_row"`, with
  fused kernels and conversion on load; 0.77 -> 0.40 GiB on the 1-block checkpoint. Defaults unchanged. Never run on a
  GPU, and not shown to train as well (docs/training.md, "Optimizer state formats").

## 2026-12-07: stage 1 launched

* Stage 1 (Budgie 1's: 3.0B tokens at 1,024, 1 -> 2 blocks midway) started on the three V100s; launch settings and first
  measurements in docs/training.md.
* Muon lr_mult 5; Engram tables in host memory with staleness 1; 10 checkpoints kept, 5 with optimizer state.
* Fix: the loss-window all_reduce aborted when one rank had no KD keys.

## Unreleased

### Added (the stage plan, 2026-12-07)

- **Stages 1 - 14 are Budgie 1's staged plan** ([docs/stages.md](docs/stages.md)): stage 1 (3.0B tokens at 1,024, 1 -> 2
  blocks) and stages 2, 2b, 3 - 9, 11, 12a, 12b, 14 with Budgie 1's tokens per window length, mixes and LR schedules,
  the depth plan 1 -> 10 blocks over stages 1 - 7, no 1M phases; stage 10 is averaging stage 9's last 16 checkpoints,
  stage 13 (DPO) has no trainer. Not all of it can run: from stage 5's 16k phase on, rows do not fit a 16 GB card.
- `data/stages.py` pool definitions for every stage (from `data/budgie1_plan.py`, written by
  `tools/port_budgie1_plan.py`); windows longer than a pool block (consecutive blocks of one category);
  `repeat_ok`; `pools.py --supply`.
- Stage fields `init_optimizer_from`, `init_from_unfinished`, `rope_from_step` (YaRN switched on inside a stage),
  `keep_checkpoints`, `save_interval` (Budgie 1's save intervals in stages 7 - 14; stage 11 keeps 30).
  `tests/test_stages.py`.

### Fixed (stage chaining, 2026-12-07)

- `init_from: "stage:<name>"` read the running stage's `BUDGIE2_OUTPUT_DIR` (which `run_stage.sh` always exports) and
  overrides as the other stage's: it is now that stage's default output directory.
- A start from `init_from` with optimizer state did not carry the host Engram store's moments.
- `"stage:<name>"` now **refuses** a stage that has not reached its last step (it only warned), unless
  `stage.init_from_unfinished`.
- Stage 14 had 0.162B tokens; it now has Budgie 1's pooled 0.224B (`sft_synth` read ~1.39 times).
- A stage whose KD alpha is 0 throughout builds no teacher client, even with `stage.kd.enabled`.
- `load_config` raised `TypeError` when an override named a field the environment also set (`output_dir` under
  `run_stage.sh`): the override wins.

### Fixed (correctness review, 2026-12-07)

- The LR re-warm after a growth was **squared** when there is no freeze (stage 1): the loop over (growth step, end of the
  freeze) matched twice, so the LR at 100 of 200 re-warm steps was 25% of the schedule's instead of 50%. One linear ramp now.
- The KD loss's tail-cluster logits needed ~4.5 GB at 2,048 rows per chunk (CPU measurement), which ran the first backward
  after the 4 -> 7 growth out of memory in a real stage-1 run; chunks of 512 rows (1.5 GB, same loss and gradients).
- `train/run_stage.sh` (launcher: GPU locks, restart after a crash, SIGTERM-safe stop) restarted the trainer when SIGTERM
  arrived during the restart pause; tested with a fake torchrun. The process group's timeout is 40 minutes
  (`nccl_timeout_minutes`: rank 0's first teacher-CE measurement keeps the other ranks in a broadcast for minutes).
- Offline cache + live TeacherPool fallback without `kd.teacher_ce`: `CachedTeacher.teacher_ce` raised AttributeError inside the
  first eval's stop rule (rank 0 dead, the others in a broadcast until the NCCL timeout, again after every restart);
  `distill.teacher_ce` now asks through the pool. The per-window teacher log no longer assumes a TeacherPool's stats.
- Documented stage-1 numbers: 0.97 / 1.59 / 2.21 B parameters at 4 / 7 / 10 blocks (2.23 B was the old cutoffs), ~7.4 days.

### Changed (speed pass summary, 2026-12-07)

- Merged main, trainer step on the three V100s, KD off, 49,152 tokens per step (steps 3-10): 4 x 1,024 5.67 -> 4.36 s (8.67k -> 11.27k
  tokens/s), 7 x 2,048 10.6 -> 8.20 s (4.64k -> 6.00k), 10 x 4,096 16.4 -> about 12.9 s (3.0k -> 3.82k): -21 to -23% time. Stage 1's 22,000
  steps: 7.4 -> 6.05 days KD off, about 6.2-6.6 days with KD (docs/training.md). Real 32-step run with the three live teachers and growth
  4 -> 7 -> 10, kill and resume: no skipped step, no allocator retry, same loss curve within the noise. In KD phase A the three teachers
  (~5.8k tokens/s) look like the limit at `row_fraction` 0.8 (step times match 0.8 x tokens / 5.8k); 0.55 should keep them off the
  critical path (inferred, not run).
- The step log prints the tokens per step next to the shape (`4x1024 98k tok/step`; the "doubling" of `fwd+bwd` at steps 9-12 of the real
  runs was the batch ramp 49k -> 98k) and, on several ranks, each rank's `fwd+bwd` and teacher wait (`[per rank: ...]`).

### Changed (speed, 2026-12-07)

- **Fused elementwise kernels** (`fused_elementwise.py`, `BUDGIE2_FUSED_ELEMENTWISE`, on by default for CUDA): RMSNorm of the fp32
  residual stream with the layer's residual add folded in, the centred dSiLU, KDA's head norm * gain * sigmoid(gate) -> fp16,
  QK-norm + partial RoPE + head-major layout (windowed attention queries and keys, CSA / HCA queries), and the Engram n-gram
  hashes in one launch. Triton kernels registered as `torch.library` custom ops (opaque to `torch.compile`), the eager roundings
  kept, self-tested per device on first use with a fallback to the eager path. Whole-model forward + backward on one V100:
  4 x 16 x 1,024 5,078 -> 4,057 ms (-20.0%), 7 x 4 x 2,048 4,791 -> 3,839 ms (-19.9%), 10 x 1 x 4,096 3,686 -> 2,969 ms (-19.4%);
  the trainer's step at 4 x 16 x 1,024 on one rank 6.63 -> 5.62 s; peak memory 0.2-0.7 GiB lower. Tests:
  `tests/test_fused_elementwise.py`. `train/gpu_smoke.py real` also runs on one rank.
- **Fused optimizer update** (`train/fused_optim.py`, `TrainConfig.fused_optimizer`, `BUDGIE2_FUSED_OPT=0` = reference): the
  elementwise AdamW / Muon update with its stochastic rounding is one Triton kernel per parameter on CUDA fp16 weights, and the
  fp16 Muon momentum two. Same arithmetic and rounding rule as `optim.stochastic_round_`, a different (equally seeded from
  (seed, step, name)) random stream; the pure-PyTorch path stays as fallback and CPU-test reference. One V100, rank 0's shard of 3:
  4 blocks 442.8 -> 211.8 ms, 10 blocks 1,116.8 -> 525.5 ms (kernels 13.3k -> 1.5k and 32.6k -> 3.3k). Real 3-GPU run, 4 x 1,024,
  KD off: the optimizer share of the step 0.50 -> 0.26 s (s/step 6.13 -> 5.92 in a noisy shared-host run), same loss curve. `tests/test_fused_optim.py` (GPU).
- **EMA copy** pinned and double-buffered on a side stream (`WeightEMA.guard()` before the optimizer's write): the training
  thread no longer waits for a ~1 GB/s pageable copy every 10 steps (172 -> 10 ms at 4 blocks, 1,210 -> 16 ms at 10, standalone);
  average and checkpoint identical to the synchronous copy (`tests/test_ema_pinned.py`).
### Faster (speed investigation, 2026-12-07)

- **Head loss** (`kernels.py`, the lean Liger fused linear cross entropy): chunks of at least 512 tokens (Liger's own size was one
  token per chunk for the 87,127-row last cluster: ~1,400 launches) and a weight zero-padded to a multiple of 8 rows inside the
  call (first cluster 12,288 + 3, last 87,127: aligned GEMMs). The pad rows are not parameters, are never in the loss
  (the kernel reads V columns), get exactly zero gradient and are sliced off. 105 -> 28 ms and 1,420 -> 176 launches for the
  head of 16 x 1,024 tokens (V100); same loss and gradients (tests/test_kernels.py against float64). `BUDGIE2_FLCE_ALIGNED=0`
  switches it off.
- **KD loss**: `train.head_terms` sends every position through each head computation once (CE of the unscored rows, CE of the
  scored rows with weight 1 - alpha, KD of the scored rows, on gathered rows) instead of three passes over all rows
  (`Budgie2ForCausalLM._distill_loss` is kept as the reference; the same loss and gradients, tests/test_kd.py in float64), and
  `head.kd_loss` chunks the first cluster (`KD_CHUNK` 512 rows) and every tail cluster (the rows that have a top-k token in
  it, `KD_TAIL_LOGITS` 11M logits per chunk = 128 rows of the 87k-row cluster) separately: one host sync per cluster instead of
  per cluster per chunk, worst-case transient 0.95 -> 0.24 GiB. Whole 4-block micro-batch of 16 x 1,024 tokens with KD and a
  real teacher's top-k mix (V100): 5,672 -> 5,409 ms (-4.7%); the trainer's `fwd+bwd` on the three V100s 5.68 -> 5.36 s
  (-5.5%), on one V100 5.74 -> 5.47 s; 7 x 4 x 2,048 5,064 -> 4,978 ms, 10 x 1 x 4,096 3,829 -> 3,777 ms. Details and the rest of the KD cost: docs/training.md.
- The window log shows the CUDA allocator's retries (`ALLOCATOR RETRIES n`, `alloc_retries` in metrics.jsonl, summed over the ranks).
- `tools/bench_head.py`, `tools/bench_kd_step.py`.

### Added

- **NorMuon as the trainer's default matrix optimizer** (`TrainConfig.optimizer = "normuon"`, `"muon"` kept;
  `train/muon.py normuon_direction`): Muon's orthogonalised update with a per-neuron second-moment normalisation, rescaled to
  Muon's norm. The user's decision (2026-12-06) on the paper's evidence (arXiv 2510.05491); our small A/B (51M parameters,
  step 300, one seed) was Muon 5.2553 vs NorMuon 5.2434, not separable from noise. Per-row state is checkpointed and
  resumes exactly; +3-4% optimizer time.
- `train/` (trainer): Muon + AdamW on fp16 weights with stochastic rounding, ZeRO-1, one gradient all-reduce per step,
  stage table (length phases, batch ramp, depth growth by stacking with function-preserving `stack_zero`, stochastic depth,
  LR points, KD block), weight EMA in host memory, async checkpoints with exact resume, evaluation, SIGTERM-safe stop;
  `train/gpu_smoke.py`; [docs/training.md](docs/training.md). Wired to the other components: the Qwen embedding init at
  step 0 of a fresh run (rank 0 computes, the ranks take a broadcast copy), the KD teacher pool (`kd.teacher_server`), the
  Engram host store, the data component's block pools, a log of which CSA / KDA kernels a run actually used, CUDA-graph
  capture of the layer stack (`cuda_graphs`, off by default), and a planner (`train/recompute.py`) that picks the layer
  kinds recomputed in backward and the micro-batch per (depth, length) from the GPU's memory. Fixed: the loss scale starts
  at 64 (1,024 overflowed), a skipped step logs its real loss.
- `docs/gpu-validation.md`: KDA GPU validation fixes (RoPE backward with batch-expanded tables, fp64 on GPU, state-scan
  shapes), `cuda_graph.py` (CUDA-graph capture), `offload.py` (host activation offload: measured slower than recompute,
  not used), validation and benchmark tools.
- `data/` (retokenization): Budgie 1's lossless corpus is detokenized and retokenized document by document into uint32
  Budgie 2 ids (loss masks through character offsets, chats re-rendered in Qwen3.5's template, FIM with Qwen's
  sentinels), verified against the originals; the stage table, read-once block pools and the reader the trainer uses;
  `run_retokenize.sh`; [docs/data.md](docs/data.md). A `smoke` stage over one converted shard for end-to-end trials.
- `kd/` (distillation): Qwen3.5 / Qwen4 teacher servers (HF or llama.cpp), a pool client that splits rows by speed and
  survives dropouts, the student's top-k + rest forward-KL loss (`AdaptiveSoftmaxHead.kd_loss`, `forward(kd_targets=,
  kd_alpha=)`), an offline top-32 teacher cache, alpha schedule and stop rule; [docs/distillation.md](docs/distillation.md).
  Positions the teacher did not score keep their next-token loss at every alpha.
- `compressed_kernels.py`: Triton kernels for CSA / HCA (top-k indexer, sparse attention forward + backward, indexer KL),
  on by default on CUDA (`BUDGIE2_CSA_KERNEL=0` for the reference); [docs/csa-kernels.md](docs/csa-kernels.md).
- `engram_offload.py`: `engram_offload=True` keeps the Engram tables and their Adam state in host RAM (sparse Adam on the
  CPU, rows prefetched one step ahead): 1.65 GiB -> ~0.45 GiB of GPU memory per card; [docs/engram-offload.md](docs/engram-offload.md).
- Budgie 1's MAE-pretrained vision tower is reused (`tools/convert_mae_tower.py`, `add_vision(tower_weights=)`; the
  projector is new); the processor resizes bicubic as the MAE run did; [docs/vision.md](docs/vision.md).
- `embed_init.py`: the adaptive embedding tables (and so the tied head) start from Qwen3.5-2B's token embeddings: a
  sqrt-frequency-weighted uncentered PCA 2048 -> 1280, each tail cluster's best rank-w subspace as its projection,
  scaled to the random init's RMS; `tools/init_embeddings.py` (cache + report), `tools/embed_init_ab.py` (CPU A/B),
  `tests/test_embed_init.py`, [docs/embedding-init.md](docs/embedding-init.md).
- `tools/build_tokenizer.py`, `vocab_map.py`: Qwen3.5's tokenizer trimmed to English + byte level, and the id maps for
  distilling a Qwen3.5 teacher (dropped tokens' probability goes to the first token of Budgie's spelling of them;
  exact renormalized mapping, dense or top-k). `tools/vocab_order.py`: frequency order from a sample of Budgie 1's
  corpus. `tests/test_tokenizer.py`.
- `kda_decode.py`: one decoding step of KDA as a single Triton kernel (state read and written once, fp32 in registers,
  fp16 + scale or fp32 storage); tested through Triton's CPU interpreter.

### Changed

- **MQA: 4 KV heads of 64** instead of 1 (6 query heads per KV head): cache per token 1,780 -> 5,620 B, one 512k-token
  sequence 0.97 -> 2.83 GiB; attention FLOPs unchanged. **New kind SWD** (window 256 at dilation 4, 6 KV heads) as
  each block's first local layer, SWA (1,024 undilated, 12 KV heads) stays the second: block
  `KDA, SWD, KDA, HCA, KDA, SWA, KDA, CSA, KDA, MQA`. ~4.6 GFLOP / token at 4k.
- **Adaptive cutoffs 12,288 / 24,576 / 53,248** (was 20,480 / 49,152 / 98,304): the clusters hold 90.0 / 5.2 / 3.9 /
  0.96% of tokens (was 93.9 / 4.8 / 1.2 / 0.02%); embedding + head 68.5 M -> 48.1 M, 2.206 B parameters.
- **Tokenizer: Qwen3.5's byte-level BPE trimmed to English** (140,375 tokens; was Budgie 1's 42,000-token BPE).
  `<|endoftext|>` is the document start (bos = eos; documents are `<|endoftext|> text`, no end token), `<|pad|>` pads,
  the chat template is Qwen3.5's with `<|endoftext|>` first (Qwen's XML tool calls and its `enable_thinking` switch),
  images are `<|vision_start|>` rows of `<|image_pad|>` + `<|image_row|>` `<|vision_end|>`. Adaptive cutoffs
  20,480 / 49,152 / 98,304 (93.9% of tokens in the first cluster); 2.23 B parameters (embedding + head 36 M -> 69 M).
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
