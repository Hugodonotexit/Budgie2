# Design notes

Why Budgie 2 looks the way it does, what was measured and what was only computed, and what is left to build. The
mechanics are in [architecture.md](architecture.md).

## Goal

Budgie 1 (0.97 B) showed that its KDA branch learned well (switching its Gated DeltaNet branch to KDA mid-run made the
loss fall faster, with no spikes), and that its cost at long context was the attention cache: 8 KiB per token, 10.2 GiB
for one 1M-token sequence. Budgie 2 aims for

* **a much smaller decoding cache**, so its whole 512k context fits next to the weights on a 16 GB card;
* **long-context training cost that grows slowly with length**: most layers are linear-time (KDA) or windowed;
* **more capacity**: ~2.2 B parameters, mostly in the FFNs and KDA layers.

Budgie 1 was discontinued on 2026-12-06 (stopped at stage 4, step 27,779) so that Budgie 2 gets the GPUs; its
repository stays as it was. Its filtered, deduplicated corpus is reused by retokenizing it (Budgie 1's tokenizer is
lossless).

## Decisions

| Decision | Chosen | Why / alternatives |
|---|---|---|
| Width, depth | 1280, 10 blocks x 10 layers | narrower and deeper than 1536 x 8 blocks at about the same size; 10 layers per block fit the 5:2:1:1:1 recipe |
| Layer mix | 5 KDA : 1 SWA : 1 SWD : 1 CSA : 1 HCA : 1 MQA per block | half the layers linear-time; one layer per long-range mechanism per block |
| FFN | [1600] x 3 after every layer | the same 1.25x per hidden layer as Budgie 1; parameter-equivalent to a ~2.8x plain FFN, inside the usual 2.75-4x range |
| KDA | 24 heads x 128, gate rank 64 | Budgie 1's KDA math; 128-dim heads and 128-token chunks are what the fused kernels need |
| KDA half-lives | one grid over all 50 KDA layers, 16 tokens to 1M | as a main mixer (not a branch beside local attention) KDA needs short memory too; Budgie 1's branch started at 1k |
| SWA | window 1,024, undilated, 12 KV heads, full RoPE | the exact local mechanism next to KDA. Was window 256 at dilation 4 (same 1k reach) until 2026-12-05: a query never saw the 3 tokens before it as separate keys, only blended by the K/V conv. Undilated costs the same cache (a decoder keeps every token in reach either way) and ~2% more FLOPs |
| SWD (2026-12-06) | the block's first local layer: window 256 at dilation 4 (same 1k reach), 6 KV heads | one coarse, cheap local layer and one exact one (SWA, right before CSA / MQA) per block. Same ring cache as undilated (a decoder keeps every token in reach either way); a quarter of the attention keys and half the K/V projection of SWA. The dilated layer got the fewer KV heads because it sees coarse context anyway; exact local work (copying, syntax) needs SWA's full set |
| Sparse + compressed | DeepSeek-V4's CSA (4:1, top 512) and HCA (128:1) | chosen over an NSA-style compressed + selected layer (Budgie 1's `sparse_global`) because V4's shared K = V entry and learned indexer cut both cache and selection cost |
| Context | 512k (`max_position_embeddings` 524,288) | 2026-12-05: cut from 1M, which is rarely needed; the 1M design cost 1.84 GiB of cache per sequence, 512k cost 0.97 (2.83 with MQA's 4 KV heads) |
| Long exact layer | MQA, window 131,072 at dilation 4 (reach 512k, the whole context), 4 KV heads of 64 | replaced the MLA first proposed (exact recall of single tokens at long range); the window was 262,144 (reach 1M) until the context was cut. 1 KV head (256 B per token) until 2026-12-06: one 64-dim value per token, shared by all 24 query heads, was too thin for exact long-range recall. KV heads cost cache and a small K/V projection, not attention FLOPs (those follow the 24 query heads); an MQA checkpoint could also become GQA by copying its KV head |
| Positions | partial RoPE (32 dims) on CSA / HCA / MQA, YaRN x8 from 64k to 512k on those only | NoPE long layers would make YaRN a no-op; SWA's full RoPE never needs stretching |
| KV sharing | blocks 2, 4, ... read the MQA K/V and CSA entries of the block before | halves the long-range cache; Budgie 1's mechanism |
| KDA arithmetic | fp16 matmul operands, fp32 log decay / solve / state / accumulators (on by default on GPU) | 16-bit decay factors round to 1 for long half-lives; the rest in fp16 costs ~5e-4 (CPU emulation) and runs on tensor cores |
| KDA cache state | fp16 + one fp32 scale per (head, key row) | 7.5e-4 relative RMS output error after 64k decoded tokens (tests/test_kda.py); halves the fixed cache |
| n-grams | Engram-style: 2-4-grams, 8 hash heads, 94 M tables, gated reads at layers 0, 20, 60 | replaces Budgie 1's input-only n-grams; sized so the total lands at ~2.2 B |
| Tokenizer | Qwen3.5's byte-level BPE trimmed to English + byte level: 140,333 tokens + 26 Qwen added + 16 Budgie-only (2026-12-06) | lets a Qwen3.5 teacher be distilled with soft labels over the same tokens early in stage-1 pretraining (forward KL, alpha 1 -> 0, until the student's held-out CE reaches the teacher's), and SFT text matches what a Qwen teacher saw. Trimming removes 108k non-Latin tokens the English data never uses; the adaptive embedding keeps the bigger vocabulary cheap. Dropped tokens' teacher probability goes to the first token of Budgie's spelling, so mapped distributions are exact ([tokenizer.md](tokenizer.md)) |
| Indexer loss | DeepSeek-V3.2's KL to the detached attention mass over the selected entries, detached inputs | the V4 text available did not give the loss; this keeps the indexer from steering the trunk |

Smaller choices made while implementing, each a config field or a one-line change:

* CSA / HCA window tokens reuse the entries' per-token projection c^a (no extra parameters).
* The indexer has no RoPE; the attention over the selected entries does.
* Indexer ties go to the more recent entry (stable sort). ReLU makes exact ties common, and `topk`'s tie order depends on
  the number of entries, which made cached decoding select differently from a full forward.
* KDA's LayerScale `g` starts at 1.0 (Budgie 1's branch started at 0.05: it was an add-on to a working stack).
* Compressed entries are RMS-normed (k-norm) after pooling; values are the same normed vectors.

## Numbers

Computed by `tools/count_params.py` (not measured on a GPU):

| | Budgie 1 (stage 4 layout) | Budgie 2 |
|---|---|---|
| parameters | 0.97 B | 2.21 B (2.206 B) |
| cache per token at long range | 8 KiB | 5.49 KiB (5,620 B; 1,780 B with a 1-KV-head MQA) |
| cache, one sequence, 32k / 128k / 512k | 1.37 / 2.94 / ~6 GiB (interpolated) | 0.26 / 0.77 / 2.83 GiB |
| training FLOPs per token vs Budgie 1, 4k / 32k / 128k | 1 | ~2.6x / ~1.8x / ~1.2x (2.58x / 1.78x / 1.17x before SWA went undilated, which added ~2%) |

At short context Budgie 2 costs ~2.6x per token, all of it the bigger model (FFN and KDA matmuls), not attention; the
gap closes with length (computed at 1M under the earlier 1M design: 0.95x).

Measured on the CPU (tests): cached decoding equals a full forward bit for bit in float64 for every layer kind and the
shared pairs; the fp16 KDA state's drift above; CSA and HCA equal a per-query float64 reference.

## Open work

Done since the first draft (2026-12-06): the trainer ([training.md](training.md)), the retokenization pipeline and stage
pools ([data.md](data.md)), distillation ([distillation.md](distillation.md)), Triton kernels for CSA / HCA
([csa-kernels.md](csa-kernels.md)), the Engram host store ([engram-offload.md](engram-offload.md)), the Qwen embedding
init ([embedding-init.md](embedding-init.md)) and the reuse of Budgie 1's vision tower ([vision.md](vision.md)). A smoke
run of all of them together has trained on the three V100s (training.md, "Smoke run").

Decisions taken while building them: tokenizer = Qwen3.5's, trimmed; KD = forward KL on the teacher's top-k + rest, alpha
1 -> 0, from a pool of Qwen3.5 teachers (0.8B-4B on the 3060 / laptop cards, Qwen4-35B-A3B through llama.cpp on a V100),
rows the teachers cannot keep up with train on CE alone; memory scheme = fp16 weights with stochastic rounding (no
master copy), ZeRO-1 optimizer shards, recompute-all activation checkpointing at the largest micro-batch that fits,
Engram tables in host RAM; stage 1 grows 4 -> 7 -> 10 blocks (`stack_zero`) while the window goes 1,024 -> 2,048 -> 4,096.

In rough order of need:

1. **Retokenize the corpus.** Done 2026-12-07 (7,773 files, 540 GB, verified: 0 problems; `./run_retokenize.sh`), the stage-1 pool is
   built. The pool is 10 B tokens while the trainer's stage 1 reads 2.8 B (22,000 steps = blocks 0-684,000 of its 2,441,406):
   reconciled by `Stage.pool_phases` (the pool's window schedule is derived from the trainer's step tables, not pool.json's
   proposal) and `data.check_pool` (startup: the stage may not run past the pool, whole blocks, the prefix is mix-representative
   within 5%; measured 0.00%). The demand the pool reserves from the sources is still 3.6x what stage 1 reads.
2. **Speed.** Merged and measured ([gpu-validation.md](gpu-validation.md)): the fused KDA kernels (fused gate used by
   every KDA layer), CUDA-graph capture of the layer stack (`cuda_graphs`, off by default: 1.8x for a one-row micro-batch
   but no recompute, so below the planned step), and selective recompute with the micro-batch planned per shape
   (`train/recompute.py`: stage 1 ran at 8.5k / 4.9k / 3.15k tokens/s at 4 x 1,024 / 7 x 2,048 / 10 x 4,096, about 7.4 days
   for the 22,000-step schedule; after the fused kernels / optimizer / head-loss pass 11.3k / 6.0k / 3.8k, about 6.05 days). Host activation offload was measured slower than recompute and dropped. What is left is
   the layers themselves (KDA, CSA, HCA kernels) and CPU-bound launch overhead at small micro-batches.
3. **Teacher servers and the stop rule.** The 3060 on this machine serves Qwen3.5-0.8B-4B; Qwen4-35B-A3B needs an sm70
   llama.cpp build on `second`. The stop rule needs the teacher's held-out CE (`teacher_server.py ce --ids eval_set.npy`,
   then `stage.kd.teacher_ce`): the pool client has no `teacher_ce` of its own. Measure the real trainer / teacher
   speeds to set `stage.kd.row_fraction`.
4. **Later stages in the trainer.** Only stage 1 and `smoke` are in the stage table: long context (YaRN, 16k-512k with
   context parallelism or per-layer checkpointing), image stages (tower + projector groups, `add_vision(tower_weights=)`),
   SFT / DPO, and the matching data stages.
5. **Indexer warm-up schedule.** `csa_dense_steps` (1,000 in stage 1) is a guess; check the indexer loss at its end.
6. **Decoding speed.** The KDA state update is one fused Triton kernel (`kda_decode.py`, untimed); the rest is eager, and
   Budgie 1's CUDA-graph decoder would need porting to the new cache. CSA / HCA cached decoding and chunked prefill with a
   past still use the O(T * T / m) reference.
7. **Padded batches** in CSA / HCA (block alignment per row), 512k training memory for CSA / HCA (above ~128k one layer's
   surroundings dominate, not the kernel), images above 4,096 tokens (the tower never saw them; YaRN on its global
   layers is untested).
