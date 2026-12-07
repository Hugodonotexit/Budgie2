# Training Budgie 2 (train/)

The trainer runs one stage of the stage table on this machine's three V100s (16 GB, sm70: fp16 only, no bf16).

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3
    torchrun --nproc_per_node=3 train/train.py                                  # stage BUDGIE2_STAGE (default "1")
    BUDGIE2_TRAIN_OVERRIDES='{"stage.kd.enabled": true, "stage.kd.addresses": ["localhost:7341"]}' torchrun ...

It resumes from the newest checkpoint in its output directory (default `/home/hugo/ai/budgie2-stage<name>`) by itself;
`SIGTERM` (once) checkpoints and stops at the next step boundary. Everything is in `train/`:

| file | what |
|---|---|
| `train_config.py` | `TrainConfig` (every knob) and `STAGES`, the stage table ([stages.md](stages.md)); `load_config` applies the env switches |
| `train.py` | the loop: per-step shape (depth, length, micro-batches, freeze, drop mask), forward/backward, all-reduce, step, eval, logs |
| `optim.py`, `muon.py` | parameter groups, Muon + AdamW on fp16 weights with stochastic rounding, ZeRO-1, loss scaler, gradient all-reduce |
| `opt_state.py` | formats of the optimizer's state (fp32, fp16 + scale, int8 blocks, fp16 + per-row scale), their reference codecs, conversion on load |
| `fused_optim.py` | fused Triton kernels of the weight update (AdamW, Muon apply, Muon momentum, each with the stochastic rounding inside) |
| `data.py` | the token-shard sampler (random windows of a mix, or a stage pool read in order), document starts, eval windows |
| `growth.py` | depth growth: a model of n blocks, stacking new blocks |
| `drop_path.py` | stochastic depth |
| `distill.py` | the KD client interface (teacher pool / stub), KD loss, alpha schedule |
| `ema.py`, `average.py` | weight EMA in host memory (pinned, double-buffered device-to-host copy); averaged checkpoints |
| `checkpointing.py` | async checkpoints, keep last N, exact resume |
| `recompute.py` | which layer kinds to recompute in backward and the micro-batch, from the GPU's memory |
| `hooks.py` | switch points: CUDA graphs (`cuda_graph.py`), host activation offload (dropped: slower than recompute) |
| `gpu_smoke.py`, `synthetic.py` | GPU checks on synthetic shards; the tiny model of the tests |

Environment switches: `BUDGIE2_STAGE`, `BUDGIE2_OUTPUT_DIR`, `BUDGIE2_DATA_DIR`, `BUDGIE2_COMPILE` (1/0),
`BUDGIE2_FUSED_ELEMENTWISE` (1 / 0 / list of fused elementwise kernels, see below),
`BUDGIE2_FUSED_OPT` (0: the pure-PyTorch optimizer update, same as `fused_optimizer: false`),
`BUDGIE2_TRAIN_OVERRIDES` (JSON object or file of TrainConfig fields; `stage.<field>` and `stage.kd.<field>` keys set
the stage's). NCCL: P2P over NVLink is on (`NCCL_P2P_DISABLE=0`, `NCCL_PROTO=Simple`, as Budgie 1's final
run_v100x3.sh); set `nccl_p2p_disable: true` (or `NCCL_P2P_DISABLE=1` in the environment) only as the fallback if the
NVLink Xid errors come back.

## One step

Every rank draws its rows for the step (seeded by the step number, a step ahead on a thread, together with the
teacher's targets when distilling), runs them in micro-batches (forward, loss, backward into fp16 gradients that
persist for the whole run), then the gradients of the step's active parameters are all-reduced (one reusable fp16
bucket, each rank's share divided by the world size first so the sum cannot overflow), unscaled, clipped (global norm
1.0) and checked for overflow, and each rank steps the parameters it owns and broadcasts them. There is no DDP wrapper:
the reduction happens once per step, which also lets a step leave out the layers stochastic depth skipped and the
blocks a growth freeze holds.

Loss of a micro-batch: `(1 - alpha) * CE + alpha * KD + indexer_loss_weight * CSA indexer KL`. CE is the adaptive
softmax's (Liger's fused kernel on a GPU), KD the forward cross-entropy to the teacher's top-k + rest distribution
(`head.kd_loss`, else distill.py's chunked fallback), alpha 0 when distillation is off. Positions the teacher did not
score (rows outside `stage.kd.row_fraction`, a dead teacher pool, Budgie-only ids) keep their plain next-token loss at
every alpha, as in the model's own `_distill_loss`, which is the reference: N CE_all - alpha K CE_kd + alpha K KD over N for K
scored positions of N, three passes through the head, the second one over every row again (a masked label still costs the
first cluster's GEMMs). The trainer's `train.head_terms` computes the same loss and gradients (tests/test_kd.py, float64) with
every position going through each head computation once: CE of the unscored rows (weight 1), CE of the scored rows (weight
1 - alpha; logged only, no gradient, at alpha 1) and KD of the scored rows (weight alpha), each on its own gathered rows
(one stable sort, no extra host sync). Positions that are all scored are not split.

The fused head loss (kernels.py, `_patch_liger_flce_forward`) chunks tokens at least 512 at a time and zero-pads the weight
of a cluster whose row count is not a multiple of 8 (the first cluster 12,288 + 3, the last 87,127) inside the call, so the
GEMMs are aligned and the 87k-row cluster is not run one token per chunk (Liger's own chunk size: ~1,400 launches). The pad rows
are not parameters: the cross-entropy kernel reads V columns only, their gradient is exactly 0 and sliced off, nothing is
saved or counted. `BUDGIE2_FLCE_ALIGNED=0` returns to Liger's chunking, unpadded. The KD loss (`head.kd_loss`) runs its
first-cluster part in chunks of `KD_CHUNK` = 512 rows and each tail cluster in chunks of the rows that have a top-k token in
it, sized by columns (`KD_TAIL_LOGITS` = 11M logits: 128 rows of the 87k-row cluster), each chunk recomputed in backward.

Logs: `train.log` (`step | loss | ce | kd (kl, alpha) | idx | lr | gnorm | scale | skipped | <blocks>x<len> <k>k tok/step drop |
tok/s | s/step (fwd+bwd, all-reduce, optimizer, waiting for the teachers, [per rank: fwd+bwd, teacher wait]) | peak GiB`), a memory breakdown at the first step of every new
(depth, length), `metrics.jsonl` (one JSON record per log line / eval / growth / memory line). Eval every
`eval_interval` steps: the mean NLL over `eval_set.npy` of the data root (or windows drawn once from the held-out tails
of the shards), at one length (2,048) for the whole curriculum so evals compare, per source, for the weights and again
for the EMA weights.

## Memory: what fits on a 16 GB V100

2.21 B parameters at 10 blocks (2.206 B; 0.971 B at 4 blocks, 1.591 B at 7: `tools/count_params.py`, `growth.model_kwargs`). The scheme (measured, see the table below):

* **fp16 weights, no master copy.** Every Parameter is fp16 on the GPU; the optimizer computes each update in fp32
  and writes it back with **stochastic rounding** seeded by (seed, step, parameter name), so tiny updates land on
  average (Budgie 1 measured 33-41% of each AdamW step lost to round-to-nearest) and a parameter rounds the same on
  whichever rank owns it. fp16 weights 4.2 GiB + fp16 gradients 4.2 GiB at 10 blocks.
* **ZeRO-1.** Each rank keeps the optimizer state of a third of the parameters (greedy balance of the estimated step
  cost) and steps only those, then broadcasts them. Muon momentum is fp16 with one fp32 scale per tensor (one buffer per
  matrix), AdamW moments fp32: ~0.8 GiB per rank at 4 blocks, ~1.7 GiB at 10. (The 1.7 counts the Engram tables as AdamW
  state on the GPU; with them offloaded to the host it is about 1.46 GiB per rank on average and 1.57 on the largest of 3.)
  Smaller formats are opt-in: see "Optimizer state formats" under Optimizer.
* **Activation checkpointing, per (depth, length)** (`recompute = "auto"`: `train/recompute.py`; `"manual"`: `DEPTH_SETTINGS`): every layer's activations are large (measured
  with tools/profile_layers.py at width 1280: KDA 174 KiB per token, SWA 92, HCA 137-141, CSA 176-286, MQA 88; 1.46-1.57
  MiB per token per block), so recomputing is cheaper than shrinking the micro-batch: see the table.
* Engram tables can live in host memory (`engram_offload` in the model config: `engram_offload.HostEngramStore`; the
  trainer builds it for the model, calls prefetch before a step's forwards, adds its gradient norm to the global one and
  steps it after the dense step, `place()` leaves the fp32 tables on the host, the Adam state goes into each rank's
  checkpoint file and the tables into model.safetensors, after a `synchronize()`). `TrainConfig.engram_staleness` (default
  1) queues the next step's rows during the current one, so no forward waits for the host update; the rows two
  consecutive steps share miss one update. Not queued ahead across a growth, a length change or a periodic checkpoint
  (a resumed run then equals the uninterrupted one; after a SIGTERM checkpoint the first step reads fresher rows).
  Measured 2026-12-07 (3 V100s, 4 x 1,024, one run each, runtime patch of the same scheme): 4.43 s per 49k step against
  4.41 / 4.45 s with the tables on the GPU, 8.60 against 9.42 / 9.70 s at 98k; staleness 0 took 5.43 and 10.87 s.
* **Selective recompute and the micro-batch are planned** (`train/recompute.py`, `TrainConfig.recompute = "auto"`, the
  default): for each (blocks, length) the trainer estimates the peak of every (micro-batch, set of layer kinds to
  recompute) from the actual weight / gradient / optimizer bytes and per-kind constants, and picks the one with the least
  modelled time per token under `memory_budget_gib` (GPU total - 1.1 GiB); it logs the choice and the estimated peak at the
  first step of each shape. Measured on the 3 V100s (real model, 6 steps, no KD, Triton CSA / HCA kernels, KDA fast paths):

  | blocks x length | tokens / step | micro-batch, recomputed | peak GiB | s/step | tokens/s |
  |---|---|---|---|---|---|
  | 4 x 1,024 | 49,152 | 16 rows, all (auto) | 11.8 | 5.75 | 8.5k |
  | 4 x 1,024 | 49,152 | 4 rows, KDA SWA SWD MQA | 9.6 | 5.75 | 8.5k |
  | 4 x 1,024 | 49,152 | 2 rows, KDA only | 9.1 | 8.5-11.4 | 4.3-5.8k |
  | 4 x 1,024 | 49,152 | 1 row, nothing | 10.3 | 11.3 | 4.3k |
  | 4 x 1,024 | 49,152 | 1 row, nothing, CUDA graphs | 7.1 | 6.4 | 7.7k |
  | 7 x 2,048 | 147,456 | 4 rows, all (auto) | 12.5 | 29.8 | 4.9k |
  | 10 x 4,096 | 147,456 | 1 row, all (auto) | 13.3 | 46.6 | 3.15k |
  | 10 x 4,096, Engram tables in host RAM | 147,456 | 1 row, all | 13.0 | 49-59 (CPU shared) | 2.4-3.0k |

  **After the 2026-12-07 speed-up pass (merged main `a4980a2`: fused elementwise kernels, fused optimizer + pinned EMA, head and KD
  loss), the same trainer, 3 V100s, no KD, steps 3-10 of a 10-step run, 49,152 tokens per step** (the shapes of the table above;
  micro-batches as the planner picks them):

  | blocks x length | before (table above) | now | change | now, per phase |
  |---|---|---|---|---|
  | 4 x 1,024 | 5.67 s (8.67k tokens/s) | 4.36 s (11.27k) | -23% time, +30% tokens/s | fwd+bwd 3.98, all-reduce 0.10, optimizer 0.27 |
  | 7 x 2,048 | 10.6 s (4.64k) | 8.20 s (6.00k) | -23%, +29% | fwd+bwd 7.58, optimizer 0.41 |
  | 10 x 4,096 | 16.4 s (3.0k) | 12.9 s (3.82k) | -21%, +27% | fwd+bwd 11.8-12.1, optimizer 0.65 |

  (10 x 4,096: the mean of steps 5-10; in this random-init, zero-LR-start run steps 2-4 are skipped by the fp16 loss scaler,
  as in the run before the merge.) Each switch off on its own, the rest on (`BUDGIE2_FUSED_ELEMENTWISE=0`, `BUDGIE2_FUSED_OPT=0`,
  `BUDGIE2_FLCE_ALIGNED=0`): at 4 x 1,024 fused elementwise off 5.41 s (fwd+bwd 5.03 against 3.98: worth 1.05 s), fused optimizer
  off 4.65 s (optimizer phase 0.515 against 0.270 s: 0.29 s), aligned head loss off 4.46 s (0.10 s with KD off; it is worth more
  with KD on), all three off 5.73 s (the 5.67 s baseline, so nothing else changed); 7 x 2,048 fused elementwise off 10.10 against
  8.20 s; 10 x 4,096 fused elementwise off about 15.8 s against 12.9, fused optimizer off: optimizer phase 1.25 against 0.65 s.
  Peak memory 11.0 GiB at 4 x 1,024 (11.7 with the fused ops off) and 13.0 GiB at 10 x 4,096. The first-step self-test line of the
  fused kernels reads `{'norm': 'ok', 'act': 'ok', 'headnorm': 'ok', 'qkrope': 'ok', 'hash': 'ok'}`; the fused optimizer has no log line.

  **Head loss and KD loss (2026-12-07; `tools/bench_head.py`, `tools/bench_kd_step.py`; V100, fp16, the real 4-block model,
  16 rows x 1,024 tokens, 80% of the rows scored, top-8 targets with a real teacher's cluster mix).** The head alone, forward +
  backward: the lean Liger loss took 105 ms and 1,420 launches (the 87,127-row cluster ran one token per chunk), 28 ms and
  176 launches with chunks of at least 512 tokens over a weight padded to a multiple of 8; loss and gradients equal to the
  unpadded ones, both as far from float64 (relative gradient error 1.2e-2 of the hidden states, 5.7e-4 first cluster: the fp16
  rounding of p - onehot, the same in both). KD: the live teachers' top-8 tokens are rare ones often (a Qwen3.5 teacher at step
  ~5: 90 / 80 / 31-45% of the scored rows have one in cluster 1 / 2 / 3; the target token alone would give 5 / 4 / 1%), so the
  tail clusters dominate the KD loss and it is GPU-bound in memory-bound elementwise passes over [rows, 87k] logits
  (soft cap, logsumexp, gather and their backward: ~25 passes; the head loss of a micro-batch is ~400 ms of GPU time). A whole micro-batch
  (forward + backward, every layer recomputed; the loss of the base and the new code equal to 5 digits, peak allocated memory
  10.85 GiB with and without KD in both):

  | | before | after |
  |---|---|---|
  | 4 x 16 x 1,024, KD alpha 0.5 | 5,672 / 5,695 ms | 5,409 / 5,423 ms (-4.7%) |
  | 4 x 16 x 1,024, no KD | 5,116 / 5,125 ms | 5,045 ms |
  | 4 x 16 x 1,024, KD, top-k near the target (few tail hits) | 5,570 / 5,577 / 5,533-5,585 ms | 5,165 / 5,182 / 5,111-5,174 ms (-7.8%) |
  | 7 x 4 x 2,048, KD (all rows scored) | 5,064 / 5,063 ms | 4,978 / 4,979 ms (-1.7%) |
  | 10 x 1 x 4,096, KD (the row scored) | 3,829 ms | 3,777 ms (-1.4%) |
  | trainer, 3 V100s, 4 x 1,024, 49k tokens, KD: `fwd+bwd` mean of steps 2-13 | 5.67 / 5.68 s | 5.36 s (-5.5%) |
  | trainer, one V100, 16 rows x 1,024, KD | 5.74 s | 5.47 s (-4.7%) |

  KD costs +556 ms before and +364 ms after at 4 x 1,024 (the remainder: a fused soft-capped logsumexp for the tail logits would
  be the next step). Chunking the KD loss by rows alone (128 rows of every tail cluster) was a net zero in the trainer's first
  real runs (5.77 s against 5.68): with a real teacher's targets it needs many more tail chunks than the bench's, and the chunks must
  be sized by columns (`KD_TAIL_LOGITS`).

  The micro-batch size matters far more than the recompute set: below ~4 rows of 1,024 tokens a step is launch-bound, so
  recomputing everything at the largest micro-batch that fits is as fast as recomputing a part at 4 rows (8.5k tokens/s
  either way) and much faster than not recomputing at one row. CUDA graphs (`cuda_graphs: true`) remove most of the launch
  overhead of a one-row micro-batch (1.8x), but a captured stack cannot be combined with recompute (the capture is its own
  memory plan), so it ends below the 8.5k of the planned eager step; it also falls back to eager for micro-batches with
  document masking. Host activation offload was slower than recomputing at every setting measured (577-1,858 ms against 666
  for recompute-all at 4 blocks x 1,024, one row) and is not used (`docs/gpu-validation.md`).

### Fused elementwise kernels (2026-12-07, `fused_elementwise.py`)

The forward and backward of a layer spend about a third of their time in chains of small elementwise PyTorch ops over fp32 / fp16
tensors much larger than the cache (a speed investigation, 2026-12-07: 28% of the GPU-kernel time of a step was aten elementwise
and reduction kernels, 4,200 of the 11,900 launches under 10 us). Five Triton kernels, each a `torch.library` custom op (opaque to
`torch.compile`, fake implementations), replace them on CUDA, with the eager roundings kept: RMSNorm of the fp32 residual stream
**with the residual add in front of the layer's second norm folded in** (and the backward's gradient accumulation); the centred
dSiLU; KDA's head norm * gain * sigmoid(head gate) cast to fp16; QK-norm + partial RoPE + the [B, T, H, D] -> [B, H, T, D] layout
for the queries and keys of SWA / SWD / MQA and for the queries of CSA / HCA (head_dim 128, rope 32); and the Engram hashes of
every order and head in one launch (bit-identical integer arithmetic). `BUDGIE2_FUSED_ELEMENTWISE=0` (all off), `1` (default) or a
list (`norm,act,headnorm,qkrope,hash`); each op self-tests against the eager path on its first use per device (the trainer
runs `prepare()` at start-up and logs the result) and switches itself off with a warning if it fails. CPU, and shapes or dtypes the kernels
do not take, keep the eager path.

Measured on one V100 (nvidia-smi index 1), whole model forward + backward with recompute of every layer, median of 5 (3 at the
last two shapes), the real model cut to the stage-1 depths, loss kernel on:

| blocks x rows x length | eager | fused | change | peak GiB |
|---|---|---|---|---|
| 4 x 16 x 1,024 | 5,078-5,095 ms | 4,057-4,072 ms | -20.0% | 10.8 -> 10.1 |
| 7 x 4 x 2,048 | 4,791 ms | 3,839 ms | -19.9% | 11.0 -> 10.6 |
| 10 x 1 x 4,096 | 3,686 ms | 2,969 ms | -19.4% | 11.4 -> 11.2 |

At 4 x 16 x 1,024 each kernel alone: norm (with the add fold) -400 ms, centred dSiLU -255, QK-norm + RoPE -245, head norm -200,
Engram hash about 0 in the step (the eager hash costs 10.6 ms of launches per forward, the fused one 0.1 ms: 0.2% of a step, below the
noise). The trainer's own step on one rank (`gpu_smoke.py real --blocks 4 --seq 1024 --rows 16 --micro 16`, 1 rank so the optimizer
is not sharded): 6.63 -> 5.62 s/step (fwd+bwd 5.23 -> 4.21 s, optimizer 1.40 s unchanged), peak 13.5 -> 12.8 GiB. The tables above and
the s/step column of the 3-GPU table were measured before this change and are not re-measured. The fused paths' loss differs from
the eager one by fp16 noise (10.91594 vs 10.91602 at 4 x 16 x 1,024; 6e-4 / 8e-4 at the other two shapes). Correctness is in
`tests/test_fused_elementwise.py` (forward and input / parameter gradients of every op against an fp64 reference, no worse than
the eager fp16 path's own error; every layer kind; a whole small model with and without document masking; torch.compile).

### Earlier measurement on the three V100s (2026-12-06; before the Triton CSA / HCA kernels, the KDA fast paths and the recompute planner: the table above supersedes it for the stage-1 shapes, 2.5k tokens/s at 10 x 4,096 became 3.15k)

Real model (default `Budgie2Config` cut to n blocks), the trainer's own loop (`train/gpu_smoke.py real`), fp16 weights,
Muon + AdamW, ZeRO-1 over 3 ranks, Liger loss, 49,152 tokens per step (rows x length x 3 ranks), NVLink P2P, other jobs
sharing the host's CPUs. "Peak" is torch's peak allocated memory per GPU (a V100 has 15.7 GiB usable); s/step is the
whole step (forward + backward + all-reduce + optimizer), steady state.

| blocks x length | micro-batch (rows) | recomputed layers | peak GiB | s/step | tokens/s |
|---|---|---|---|---|---|
| 4 x 1,024 | 1 | none | 10.8 | 13.1 | 3.7k |
| 4 x 1,024 | 1, compiled | none | 9.5 | 10.1 | 4.8k |
| 4 x 1,024 | 2 | none | OOM | | |
| 4 x 1,024 | 4 | half | OOM | | |
| 4 x 1,024 | 8 | all | 8.3 | 6.0-6.5 | 7.6-8.2k |
| **4 x 1,024** | **16** | **all** | **11.8** | **5.9** | **8.4k** |
| 7 x 2,048 | 2 | all | 10.3 | 13.0 | 3.8k |
| **7 x 2,048** | **4** | **all** | **12.9** | **10.6** | **4.6k** |
| 7 x 2,048 | 1 | half | OOM | | |
| **10 x 4,096** | **1** | **all** | **13.9** (15.1 reserved) | **19.5** | **2.5k** |
| 10 x 2,048 on 2 GPUs (24,576 tokens) | 1 | all | 12.8 | 15.5 | 1.6k |
| 10 x 4,096 on 2 GPUs | 1 | all | OOM (static 11.1 + 3.7) | | |

What the table says:

* **Recomputing everything is the fastest setting that fits at every depth.** Without recompute the activations are
  1.5 MiB per token per block (the 4-block model at 1,024 tokens fits one row only, 10.8 GiB), and a micro-batch of one
  row leaves the V100 launch-bound: 13.1 s/step against 5.9 s for 16 rows with recompute, even though recompute adds a
  third to the arithmetic. So `DEPTH_SETTINGS` recompute all layers and take the largest micro-batch that fits
  (16,384 / 8,192 / 4,096 tokens per GPU). Compiled layers help where nothing is recomputed (-23%) but there is no memory
  to run like that; with recompute compile is worth 2% (5.12 against 5.20 s forward + backward), and the first step
  costs 21 s of compilation, so `compile` stays off.
* **A 10-block model at 4,096 tokens fits 3 GPUs and not 2.** Static memory per GPU is weights 4.16 GiB + gradients 4.16
  + optimizer state 1.82 on 3 ranks (default state formats; 2.60 on 2: at 4,096 tokens the 2-GPU run runs out of memory at the first backward;
  at 2,048 it runs at 12.8 GiB and 1.6k tokens/s on 2 GPUs, i.e. 2.4k on 3 by linear scaling, which the 2.5k measured at 4,096
  on 3 agrees with). The slack at
  3 ranks is 1.8 GiB of the 15.7, so a second process on the same GPU (a 1 GiB CUDA context is enough) makes it fail:
  run it alone. `expandable_segments` is on by default for this (`TrainConfig.expandable_segments`).
* **Per-token cost is in the layers, not the trainer.** tools/profile_layers.py at 4,096 tokens: per block 35 us
  forward and 53 us backward per token (KDA 2.2 + 5.8, SWA 1.5 + 3.0, HCA 5.9 + 7.0, CSA 13.5 + 8.4, MQA 1.4 + 2.3);
  with the recompute 123 us per token per block on one GPU = 813 tokens/s per GPU at 10 blocks, which is the 2.5k
  measured on 3. The all-reduce is 0.1-0.4 s and the optimizer 0.5-0.7 s of every step (Muon's Newton-Schulz on a third
  of the matrices per rank; 0.26 s at 4 blocks with the fused update, see Optimizer); neither is where the time goes. Faster layers (the csa / kdagpu components), CUDA graphs
  and host activation offload (which removes the recompute, -28%) are the levers, through the switch points of hooks.py.
* The loss scale starts at 64 (`scaler_init`; was 1,024): with the Qwen-initialised embedding the global gradient norm
  is ~150 at 4 blocks (the largest entries thousands) and ~6,500 at 10 blocks, so scales of 256 and 512 overflowed fp16
  gradients in 2 of the first 5 steps at 4 blocks and in all of the first 5 at 10 blocks x 4,096. At 64 the 4- and 7-block
  runs skip no step; a fresh 10-block model still halves to 16 in its first steps. That is the scaler doing its job (a
  skipped step is not applied but its forward loss is logged), and 20 consecutive skips abort the run. After growth the
  scaler keeps its state.
* Checkpoint of the 4-block model (real size): save pauses training 1.0 s and finishes writing in 3.3 s, a resume loads in
  17 s and continues from step 4 (LR as scheduled, loss 11.01 / 10.92 at steps 5 / 6 against 10.98-11.00 / 10.90-10.92 in
  uninterrupted runs: fp16 summation order differs between runs; bit-exact resume is what the tiny GPU test and the CPU tests check).
* Real text (Budgie 1's fineweb_edu retokenized with the Budgie 2 tokenizer, 30M tokens), 4 blocks x 1,024, 60 steps with
  the LR warmed to 4e-4 in 20: CE 10.99 -> 7.43, no divergence, gnorm 36 -> 4-14 (clip 1.0).


## Optimizer

**NorMuon** (the default, `optimizer = "normuon"`; plain **Muon**, `optimizer = "muon"`, is kept) for the 2-D hidden matrices,
**AdamW** (betas 0.9 / 0.95, eps 1e-8) for everything else. Muon is Keller Jordan's: Nesterov momentum 0.95, five quintic
Newton-Schulz iterations on the Frobenius-normalised momentum, decoupled weight decay. NorMuon (Li, Liu, Liang, Chen, Zhao
2025, arXiv 2510.05491, Algorithm 1) adds, after the orthogonalisation, a neuron-wise second moment of the update,
`v <- beta2 v + (1 - beta2) mean_cols(O * O)` (one fp32 vector of `rows` entries per matrix, `beta2 = 0.95`, eps 1e-8),
divides each row of O by `sqrt(v) + eps` and rescales the result to the Frobenius norm of O, so the update has Muon's size
(one LR for both, the 0.2 RMS rule below applies to both) but no output neuron's update dominates. It runs inside the same
batched step (same-shape matrices together), under ZeRO-1 with the owner of a matrix holding its `v` (state key `nv`; saved
in the rank files of a checkpoint and resumed exactly, tests/test_train.py), grows with the model (new matrices start with
zero `v`, old ones keep theirs through `adopt`), and costs 3.2% (4 blocks) / 3.7% (10 blocks) more optimizer time than Muon
on a V100 (1,563 vs 1,514 ms and 4,036 vs 3,894 ms for all matrices on one GPU: ~0.3% of a step) and a few MB of state.
A checkpoint of one optimizer loads into the other (missing `nv` starts at zero, an unused one is dropped).

**Fused update (`fused_optim.py`, `TrainConfig.fused_optimizer`, default on; `BUDGIE2_FUSED_OPT=0` or `fused_optimizer: false` = the
reference path).** `Optimizer.step` on the reference path was CPU-launch-bound (CPU issue time = wall time in the table below): it
issues 13.3k (4 blocks) / 32.6k (10 blocks) kernels per rank, ~25 per parameter for the stochastic rounding alone. On CUDA fp16 weights each parameter's elementwise update is now one Triton
kernel with the rounding in registers: AdamW (fp32 moments) + store, Muon's `W decay - coef U` + store, and the Muon momentum (fp16
with its scale: two kernels and an exact atomic-max for the scale, written straight into the Newton-Schulz stack). Same arithmetic
and the same rounding rule as `optim.stochastic_round_` (nearest fp16 value and its far-side neighbour, probability by closeness,
subnormals, zero, clamping); only the random numbers differ (Triton's Philox instead of torch's), still seeded from (seed, step,
name) alone, so every rank and a resumed run round a parameter identically and the sharded-equals-unsharded property is kept.
Per-tensor fp16 AdamW moments (`adam_state_dtype: float16`), fp32 Muon momentum, CPU and fp32 weights, and a device where the
first-use self-check fails stay on the reference path (which is also what the CPU tests run). The int8 momentum and the per-row
AdamW moments have kernels of their own (below); each kernel family (`base`, `q8`, `f16r`) has its own self-check, so a broken new
kernel does not switch off the others. Measured on one V100, rank 0's shard of 3 (`optim.Optimizer.step`
alone, random state and gradients, 2026-12-07):

| blocks | owned tensors / params | reference | fused | kernels (reference -> fused) | CPU issue time |
|---|---|---|---|---|---|
| 4 | 261 / 316 M | 442.8 ms | 211.8 ms (2.09x) | 13,317 -> 1,452 | 442.8 -> 101.0 ms |
| 10 | 653 / 744 M | 1,116.8 ms | 525.5 ms (2.13x) | 32,593 -> 3,258 | 1,116.8 -> 460.1 ms |

What is left, at 4 blocks (device time 211 ms): Newton-Schulz's fp16 GEMMs 138 ms, torch's batched elementwise and reduce ops
(Newton-Schulz's `a X + b A ...`, NorMuon's row normalisation, the stack) 63 ms, the fused kernels 11 ms. The step is now device-bound
(CPU issue 101 ms). Fusing Newton-Schulz's elementwise ops into `baddbmm` calls would take a few more ms but changes the fp16
intermediate rounding, so it was not done. Overlapping the owners' broadcast with the next step's data wait was not tried: the
whole optimizer part of a real step is 0.26 s, of which the broadcast is ~0.05 s, and the end-of-step `synchronize()` that
timing and the EMA rely on would have to go. Tests (`tests/test_fused_optim.py`, GPU): the rounding equals the
reference bit for bit given the same draws (every fp16 regime, binade edges, subnormals, beyond range) and is unbiased (z-score
bound over 200 draws); whole optimizer steps (Muon and NorMuon, every route) equal the reference whose rounding takes the kernels'
draws, apart from ~2e-4 of the weights that sit within fp32 rounding of a rounding threshold (one fp16 step apart); 30-step
trajectories from the same gradients differ from the reference path's by 1-2% of the movement (the rounding noise); resume is bit
exact; a parameter rounds the same whatever else is stepped.

**Why it is the default.** NorMuon is the user's choice (2026-12-06), taken on the paper's evidence, not proven by our own
test: a small A/B (a 51M-parameter model, 2 blocks, a 1,000-step plan stopped at step 300) gave held-out loss 5.2553 for
Muon and 5.2434 for NorMuon at step 300, a gap of 0.012 from one seed, which cannot be told from noise; the real Tauon
(erj2231/ai-projects) was far behind at step 200 (6.138 against 5.64 for NorMuon). Switch with
`BUDGIE2_TRAIN_OVERRIDES='{"optimizer": "muon"}'`. Groups by parameter name (`PARAM_RULES`, first match wins):

| group | what | optimizer | weight decay |
|---|---|---|---|
| embed | adaptive embedding clusters and projections, head.cluster_vectors (tied softmax) | AdamW | 0.1 |
| engram_tables | Engram n-gram tables (rows reached sparsely) | AdamW | 0 |
| indexer | CSA lightning-indexer projections and pool bias (trained by their own KL only) | AdamW | 0 |
| kda_gates | KDA a/b gate projections, head gate, dt_bias | AdamW | 0 |
| pool_bias | CSA / HCA pooling biases | AdamW | 0 |
| muon | every other matrix with both sides >= 32 | Muon | 0.02 |
| scalars | norms, LayerScale gains, sinks, conv taps, every other 1-D or small parameter | AdamW | 0 |

The Muon update is scaled so its RMS is 0.2 (`muon_scale="rms"`, Moonlight): one LR serves both optimizers.
Same-shape matrices are orthogonalised together as one batched matmul (up to 2^25 elements per batch).

**Newton-Schulz in fp16** (tools/bench_muon.py, one V100, momentum-like matrices with singular values spread over
1e-4..1): the fp16 iteration's result differs from the fp32 iteration's by 0.6-0.9% (relative Frobenius), while both
are 62-65% from the exact polar factor (by design the quintic leaves singular values in ~[0.7, 1.2] and the smallest
ones short of 1), and fp16 is 4.2-4.6x faster (1.4-2.6 ms vs 6.1-10.5 ms per 1280-3072 matrix, batched by 16). fp16 is
the default (`muon_ns_dtype`).

ZeRO-1 with Muon: each rank orthogonalises the matrices it owns (whole matrices, so the result equals the unsharded
step bit for bit; tests/test_train.py checks it over two gloo ranks), then the owners broadcast the new weights.

### Optimizer state formats (`opt_state.py`)

**Status (2026-12-08): implemented, tested on the CPU and in Triton's interpreter only. Nothing here has run on a GPU, and no
training run has used the new formats. The defaults are unchanged.**

| key | values (default first) | meaning |
|---|---|---|
| `muon_state_dtype` | `float16`, `float32`, `int8` | momentum: fp16 + one scale per matrix; fp32; int8 in blocks |
| `muon_state_block` | `64`, `32`, `128` | elements per scale of the int8 momentum (bytes per element 1 + 4 / block) |
| `adam_state_dtype` | `float32`, `float16`, `float16_row` | moments: fp32; fp16 + one scale per tensor; fp16 + one scale per row |

`BUDGIE2_TRAIN_OVERRIDES='{"muon_state_dtype": "int8", "muon_state_block": 64, "adam_state_dtype": "float16_row"}'`. Unknown
names raise (before this, any name but `float32` silently meant fp16).

* **int8 momentum.** The flattened matrix in blocks of B with one fp32 absmax `a` each; a code k in [-127, 127] stands for
  sign(k) a (k / 127)^2, so the levels are dense near zero. Each write is stochastic rounding between the two neighbouring
  levels (unbiased). A block with `a <= 1e-30` stores zeros. The Newton-Schulz input is formed from the new momentum before
  it is rounded. NorMuon's `nv` stays fp32.
* **`float16_row`.** fp16 with an fp32 scale per dim-0 row, rounded to nearest, for tensors of at least 2 dimensions with
  rows of at most 8,192 entries; the others (all 1-D) stay fp32. In the 1-block model 63 of 132 AdamW tensors (0.1M elements)
  stay fp32 and the widest row is 1,280. A row whose largest entry is at most 1e-30 stores zeros: the step-6999 checkpoint
  holds rows decayed to ~1e-44 (in `a_up`), where a scale of amax / 2^14 underflows to 0 and the row would become NaN.
  Needs 1 - beta >= 2^-9 for both betas.
* **`float16`** (per-tensor scale) keeps its old meaning. On the 1-block snapshot it is unusable for the largest embedding
  table (below); `describe()` says so when it is chosen.
* **Random draws.** Weights: seed from (`update_rounding_seed`, step, name). int8 momentum: the same construction with the name
  salted (`<name>#m`, `Optimizer.state_seed`), an independent stream. Both depend on nothing else, so sharded equals
  unsharded and a resumed run equals the uninterrupted one bit for bit (CPU tests).

**Conversion on load.** A checkpoint of any format loads into any other (the format is read off the buffers); `describe()`,
logged at start-up, counts the converted tensors. A buffer that does not fit its parameter raises, naming it.

| from -> to | how | loss |
|---|---|---|
| same format (int8: same block size) | exact copy | none |
| anything -> fp32 | decode | none |
| anything -> `float16` / `float16_row` | decode, re-scale, round to nearest | ~2e-4 relative |
| anything -> int8 (or another block size) | decode, encode with round-to-nearest (no draws) | ~7e-3 relative per matrix (snapshot) |

**Restart and rollback.** A restart never rewrites the old checkpoint; the first save goes to a new step directory. To go back,
restart this code with the default keys (int8 state is decoded). Code from before this change cannot read int8 or per-row
buffers: **keep the last fp16 checkpoint before the first int8 save** (the trainer keeps only the newest `keep_full_checkpoints`
with optimizer state, so copy it away).

**Memory is the point, not speed or accuracy.**

| optimizer state, largest of 3 ranks, GiB (estimate from the parameter partition) | 1 block | 4 blocks | 10 blocks |
|---|---|---|---|
| today | 0.365 | 0.767 | 1.569 |
| int8 B64 momentum | 0.306 | 0.530 | 0.978 |
| int8 B32 momentum | 0.310 | 0.546 | 1.017 |
| int8 B64 + fp16 AdamW (per-tensor figure; per-row adds 4 bytes a row) | 0.187 | 0.399 | 0.825 |

Measured on the step-6999 rank files (1 block, all ranks together): 0.767 GiB today, 0.398 GiB with int8 B64 + `float16_row`.

* int8 momentum is 1.0625 bytes per element against 2 (B = 64).
* It is **not** shown to train as well. Today's fp16 momentum leaves the update direction U with a relative Frobenius error of
  about 1e-3; int8 leaves 0.04 to 0.09, 40 to 60 times more. That is far below the step-to-step change of U from gradient noise
  where the gradient is noisy, but about half of it in the low-noise drift scenario. Only gate B can answer this.
* No speed gain is promised. The optimizer is 0.27 s of a 4.36 s step at 4 x 1,024 and 0.65 s of 12.9 s at 10 x 4,096, mostly
  Newton-Schulz matmuls. The int8 kernel makes one launch per matrix instead of two and needs no fp32 scratch, but computes
  more per element; it has not been timed on a GPU.

**Rejected** (CPU emulation on the real step-6999 state; "relL2(d)" = error of the AdamW step direction, gate 1e-3):

| option | why not |
|---|---|
| AdamW int8, any code | best relL2(d) 1.6e-2, at least 1% of elements more than 10% off; linear or sqrt int8 for v: relL2(d) 12 to 2,400; a scale shared across embedding rows flushes the rare rows. Saves only 0.1-0.2 GiB per rank. Raises `ValueError` |
| fp16 AdamW with one scale per tensor | fine elsewhere (2e-4 to 1.6e-3), but on `embed.tok.0` relL2(d) 7.0e-2 and 201,479 entries of v flushed to zero |
| fp8 | no fp8 on the V100; e4m3 momentum also has 2.5 to 4 times the int8 error (relFro(U) 0.11 / 0.15 nearest / stochastic) |
| int8 with one scale per tensor / per row | relFro(U) 0.50 / 0.11 with nearest rounding (the momentum is heavy-tailed) |
| int8 blocks of 256 or more | sqrt code: relFro(U) 0.051 against 0.041 static, 0.089 against 0.073 in the low-noise drift, for 5% fewer bytes than B64 |

**Gate A (numerical; rerunnable, `tools/opt_state_quality.py --ckpt-dir <copies of rank*.pt>`).** int8: static relFro(U) mean
<= 0.07 and max <= 0.12, 1 - cos <= 3e-3, momentum relative L2 <= 2%; in the drift scenarios late relFro(U) <= 0.10, signed
recovery 1 +- 0.005, energy ratio 1 +- 0.01, unchanged elements <= 1%. AdamW: relL2(d) <= 1e-3 and no element off by more
than 10%. Measured 2026-12-08 with the repository's codecs on the step-6999 snapshot: static (21 matrices, B64) mean 0.0411,
max 0.0828, 1 - cos 1.0e-3, momentum 0.0093; drift (4 matrices, synthetic gradients) N / S / R 0.038 / 0.057 / 0.092 with
recovery 1.000; `float16_row` worst relL2(d) 2.4e-4, none off. Both pass. R is close to its limit.

**Gate B (training; NOT run).** A paired run from the same checkpoint and data order, at least 2,000 steps, today's formats
against the new ones, plus a second run of today's formats with another `update_rounding_seed` for the noise floor. Accept if
the held-out NLL gap is at most max(0.003, the spread between the two runs of today's formats) and the loss-scaler skip count
and gradient norm are unchanged. The numbers 0.003 and 2,000 are proposals. **A default may change only when both gates hold.**
Recommendation: turn int8 momentum on only at depth (10 blocks: about 0.6 GiB per rank on 3 ranks) and only after gate B.

**GPU validation (not run yet).** On a free V100 (index N), before any run uses the new formats:
`/home/hugo/aienv/bin/python tools/validate_opt_state.py --gpu N --ckpt-dir <copies of rank*.pt>`. It runs the GPU tests,
checks the kernels against their reference twins (bit equality, else a stated tolerance), a small convergence smoke test, the
step time (int8 fused must be within 10% of today's) and the conversion of real rank files. Without a GPU:
`TRITON_INTERPRET=1` runs the kernel tests on the CPU (`tests/test_fused_optim.py`, `tests/test_optim_state.py`). The
interpreter does not contract multiply-adds, so its bit equality says nothing about the compiled V100 code.

## The stage table

A stage (`train_config.Stage`) is data: length phases `[(steps, seq_len)]`, `tokens_per_step` and a `batch_ramp`
`[(step, tokens)]`, a `growth` table `[(step, blocks)]`, `drop_path` points `[(step, p_max)]`, the category `mix`
(interpolated over the stage) or a `pool_dir`, `lr` points (piecewise linear: warm-up, constant, decay), KD block,
`csa_dense_steps`, `init_from` (with `init_optimizer_state` / `init_optimizer_from` / `init_from_unfinished`), model fields (`rope_from_step`),
`keep_checkpoints` / `save_interval`. The stages themselves are in [stages.md](stages.md). Everything the trainer does at a step is a function of the step number
(and the checkpoint it resumed from), so a resumed run takes the uninterrupted run's path exactly; tests/test_train.py
checks bit-identical weights, EMA and loss scale after resuming across a growth and a length change, with stochastic
depth and the stub teacher on.

### Depth growth (growth.py)

Stage 1 starts at 4 blocks and appends blocks at the steps of `growth` (every block has the same 10-layer layout).
A new block copies a trained one ("stacking": the top k blocks, shifted down by one when k is odd so that a K/V owner
block copies an owner; 4 -> 7 copies blocks 0, 1, 2; 7 -> 10 copies 3, 4, 5). `growth_init="stack_zero"` also zeroes
the new blocks' output projections (each mixer's o_proj and the FFN's last layer), so the grown model computes exactly
what the old one did (tested). What depends on depth:

* KV sharing: blocks 2, 4, ... (1-based) read the MQA / CSA K/V of the block before. A model of n blocks keeps the
  pairs whose reader exists; an odd n ends with an owner nobody reads (valid; tested at 3 blocks).
* Engram injections sit in front of fixed layers (0 / 20 / 60 by default) and exist once the model reaches them: at 4
  blocks (40 layers) 0 and 20, from 7 blocks also 60. A new injection starts with its value projection at zero, so it
  does not change the function either. Positions never move, so growth leaves existing injections alone.
* KDA half-lives: the half-life grid is laid out for the full model's KDA layers at every depth
  (`kda_half_life_layers`), so existing layers keep their half-lives when blocks are added.
* The vocabulary order (`rank_of`), the adaptive embedding and the head are carried over unchanged; old parameters
  keep their optimizer state and owner rank, new ones start fresh; the EMA starts new parameters at their value.

`growth_freeze_steps` trains only the new blocks for that many steps after a growth (Budgie 1's GROWTH_FREEZE_STEPS);
`growth_warmup_steps` re-warms the LR linearly from 0 after a growth (and after its freeze). The LR schedule itself
does not restart: growth continues the stable phase.

**Which growth init?** Measured on the tiny model (CPU, `growth.py` through the real trainer; two seeds; 1 -> 2 -> 3 blocks at
steps 80 and 160 of 240, LR 3e-3 re-warmed over 10 steps; held-out NLL of the structured synthetic documents of
synthetic.py at step 240):

| seed | `stack` | `stack_zero` |
|---|---|---|
| 1234 | 4.403 | **4.087** |
| 99 | 4.123 | **4.041** |

`stack_zero` (copies with zeroed output projections, a function-preserving step) learns faster after each growth in both
seeds, so it is the default of stage 1 (at seed 1234 the plain copy's NLL even rises 20 steps after the first growth, 5.257 ->
5.268, while the zeroed copy's falls to 5.195). This is a tiny synthetic task: re-measure with the real model at the first growth if the data allows
(`growth_init` is a stage field, so the change is one override).


### Sequence-length curriculum and batch ramp

`phases` sets the row length (stage 1: 1,024 -> 2,048 -> 4,096), `batch_ramp` the tokens per step; the trainer
checks at start that every (tokens, length) splits into whole rows on the ranks. Micro-batch size and checkpointing
follow `DEPTH_SETTINGS["<blocks>x<seq_len>"]`. The sampler's rows for a step depend on the step alone (random windows:
`default_rng([data_seed, stage, rank, step])`; a stage pool: the pool's token stream cut at T(step), see data.py), so a
length switch mid-run is deterministic and resumes exactly.

### Stochastic depth (drop_path.py)

Layer i of L is skipped with probability `p_max * (i + 1) / L`; `p_max` follows `drop_path` (stage 1: 0.1 -> 0 by
step 4,000). The mask comes from `(drop_path_seed, step)` alone: every rank skips the same layers, and the trainer
leaves their parameters out of the all-reduce, the norm and the optimizer step (they keep their weights and moments).
Never skipped: layers whose K/V a later layer reads, every layer during a growth freeze, and at eval. Surviving layers'
residual updates are scaled by 1 / (1 - p_i). It is removed once annealed to 0.

### Checkpoints kept

One every `save_interval` (500) steps. The newest `keep_checkpoints` (10) are kept; all but the newest
`keep_full_checkpoints` (5) of those lose their `rank<r>.pt` files (optimizer, sampler, Engram Adam and EMA state, about
half the size with the default state formats; int8 momentum and `float16_row` moments shrink the optimizer part, at 1 block
from 0.77 to 0.40 GiB over all rank files). The stripped ones still load as models and take part in `train/average.py last`; resuming needs one of
the full ones.

### LR: warmup-stable-decay + averaging

`wsd(peak, warmup, steps, decay_fraction, final_ratio)` builds the points. With a weight EMA kept all along (`ema_decay`
0.999, half-life ~690 steps, updated every 10 steps in host memory, sharded like the optimizer, evaluated at every
eval) and `train/average.py` (mean of the last n checkpoints, or a checkpoint's EMA as a model), a stage needs only a
short decay at its end.

The EMA's device-to-host copy of the owned weights (0.63 GB at 4 blocks, 1.5 GB at 10) used to be a synchronous pageable copy
(~1 GB/s in the real run: +0.52 s on the step that did it at 4 blocks, 1.2 s at 10 in a standalone test). It now goes into one of two
pinned host buffers on a side stream, ordered after the optimizer step that produced the weights; the optimizer's next write
waits for it through `WeightEMA.guard()` (an enqueued stream wait, free once the copy is done), the fold thread waits for the
copy's event and for the previous fold, and a buffer is reused only after its fold finished, so the average is bit for bit what
the synchronous copy gave (`tests/test_ema_pinned.py`, including a write right behind the copy and growth). The buffers are pinned
at start-up and after a growth, not in the first step (~1.1 s). Standalone, one V100, `update()` blocks the training thread
172 -> 10 ms at 4 blocks and 1,210 -> 16 ms at 10; the weights still get folded on a background thread. Not changed: the eval's
`swap_in` backup of the whole model (pageable, once per eval).

### Distillation (distill.py, the KD component's kd/)

`stage.kd`: `enabled`, `alpha_points` (stage 1: 1 -> 0.3 linearly by step 10,000, then held; every later stage: 0.3,
`KD_ALPHA_FLOOR`), `max_seq_len` (4,096: longer rows are not sent and train on CE alone), `stop_on_teacher_ce` (off in
every stage since 2026-12-08, and rejected with a plan that ends above 0) with
`teacher_ce` (or the teacher CE measured through the pool on the eval windows: `distill.teacher_ce`), `stop_patience`, `client` (default `budgie2.kd.teacher_server`:
its `TeacherPool(addresses)` splits each request over the teacher servers by speed), `addresses`, `row_fraction` (share of
each batch's rows sent to the teachers: a number, or `"auto"`, below), `cache_dir` / `cache_fallback` /
`live_fraction` (an offline cache, kd/cache.py). The shared secret is `BUDGIE2_KD_AUTHKEY`. The trainer asks a
step ahead from its prefetch thread with the rows exactly as the student sees them (so it works across growth and
length changes: the teacher sees token ids only). With the stop rule on, distillation stops for good once the student's
eval CE reaches the teacher's. `client: "stub"` runs the interface without a teacher (tests, dry runs).

**Adaptive rows** (`row_fraction: "auto"`, distill.AutoRows). Each rank starts at an eighth of its rows and, every 10
steps, cuts the count by 15% if the mean wait for the teachers was above `auto_wait_target` (0.05 s; each step's wait
counts at most 1 s) or adds a quarter of a row if it was under half of it; at least 1 row a step, at most
`auto_max_fraction` (0.25) of the batch. It needs no knowledge of the teachers: one joining, leaving or slowing down, a
fourth card or a deeper model all show up in the wait. The count is saved in checkpoints. Which rows are scored depends
on timing, so a resumed run is not bit-identical to an uninterrupted one; a numeric `row_fraction` behaves as before.
Tested on CPU with a simulated pool and the stub teacher; **not yet run on the GPUs with real teachers.**

## Recommended stage-1 schedule

> **Superseded (2026-12-07):** stage 1 is now Budgie 1's stage 1 (3.0B tokens at 1,024, 1 -> 2 blocks midway) and the
> depth reaches 10 blocks in stage 7: [stages.md](stages.md). The table and reasoning below are the earlier 4 -> 7 -> 10
> proposal; its step times are still the measurements to extrapolate from.

`STAGES["1"]` in train_config.py, sized from the step times measured on merged main (2026-12-07, all three phases on the three V100s, alone on
them, KD off):

| phase | steps | blocks (params) | row length | tokens per step | s/step | tokens | wall time |
|---|---|---|---|---|---|---|---|
| A | 0 - 1,000 | 4 (0.97B) | 1,024 | 49,152 | 4.36 (measured) | 0.05B | 1.2 h |
| A | 1,000 - 8,000 | 4 | 1,024 | 98,304 | 8.72 (2 x 4.36; measured at 98k with KD: fwd+bwd 8.7-9.5 + optimizer 0.27) | 0.69B | 17.0 h |
| B | 8,000 - 14,000 | 7 (1.59B) | 2,048 | 147,456 | 24.6 (3 x the measured 8.20 at 49k; measured at 98k with KD: 16.0-18.2 fwd+bwd + 0.46) | 0.88B | 41.0 h |
| C | 14,000 - 22,000 | 10 (2.21B) | 4,096 | 147,456 | 38.7 (3 x the measured 12.9 at 49k; measured at 147k: 36.0-39.2 fwd+bwd + 0.66) | 1.18B | 86.0 h |
| | 22,000 | | | | | **2.80B** | **145 h = 6.05 days** (was 7.4: 177 h) |

The 98k and 147k step times of A (second row) and B are the measured 49k steps scaled by the token count (every phase is linear in the
tokens per step: the three shapes' 49k and the real runs' 98k / 147k steps agree within the run-to-run spread); only the 4 x 1,024 row at 49k,
the 10 x 4,096 row's 12.9 s and the 7 x 2,048 row's 8.20 s were measured at exactly these settings with KD off.
With distillation on (alpha 1 -> 0 by step 10,000, so the first 10,000 steps) the measured step times of the real run (three
live teachers, `row_fraction` 0.8, 2026-12-07) are longer in phase A, not in B or C: 7.4 s at 49k (mean of steps 3-8, 5.5-9.5), 14.8 s at 98k
(steps 9-12, 12.9-18.0) against 4.4 / 8.7 without KD, and 17.2-18.2 s at 7 x 2,048 / 98k, which is the compute (16.0-18.2 + 0.46).
The three teachers together score about 5.8k tokens/s (docs/distillation.md), so at 0.8 of the rows a 98k step needs 0.8 x 98.3k / 5.8k = 13.6
s of teacher time against 9 s of student compute: **phase A with `row_fraction` 0.8 looks teacher-bound**: the measured 12.9-18.0 s per 98k step and 5.5-9.5 s per 49k step bracket the
13.6 / 6.8 s this predicts, and the excess over compute shows as 1-6 s of all-reduce wait while rank 0's own `waiting for the teachers`
stays at 0.0-0.1 s (so it would be the other ranks that wait for their rows). That attribution is an inference, not a per-rank
measurement: the step log now prints every rank's `fwd+bwd` and teacher wait, and a short 4 x 1,024 KD run at 98k tokens with
`row_fraction` 0.55 against 0.8 is what confirms it.
Adding it up with the measured KD-on steps: A 1,000 x 7.4 + 7,000 x 14.8, B1 (8,000-10,000) 2,000 x 26.5 (17.7 s at 98k x 1.5, extrapolated),
B2 (10,000-14,000, alpha 0) 4,000 x 24.6, C 8,000 x 38.7 = 571 ks = **6.6 days**; if the first 8,000 steps ran at the compute-bound
step (4.8 s and 9.5 s: a `row_fraction` the teachers can keep up with, <= 0.55 at 98k) it would be 6.2 days (not measured). Evaluation,
checkpoints, the first step of each shape (51-88 s at the growths) and restarts add a few percent to either.

* **Most steps where steps are cheap.** A token costs 2.7x as much at 10 blocks and 4,096 tokens as at 4 blocks and 1,024
  (3.15k against 8.5k tokens/s), so the first quarter of the tokens is trained at the cheap shape: 26% of the tokens for 14%
  of the time. Depth grows at 8,000 and 14,000, when the loss curve of the shallower model has flattened (the model learns
  syntax and local statistics at 4 blocks; long-range mixers matter from 2,048 tokens up). Growth keeps the stable LR
  phase: the LR is not restarted, only re-warmed over 200 steps (`growth_warmup_steps`), and the new blocks start as
  zero-output copies (`stack_zero`), so the grown model starts exactly where the old one stopped.
* **Length follows depth** (1,024, 2,048, 4,096): the attention-like layers (CSA 13.5 us/token forward at 4,096) cost more
  per token at longer rows, and the 10-block model's memory leaves room for one 4,096-token row per micro-batch only.
  The row length changes at the same steps as the depth, so the table has three shapes only (and three entries in
  `DEPTH_SETTINGS`), each measured. Longer context belongs to later stages (rope extension, long documents), not here.
* **Batch ramp**: 49k tokens per step for the first 1,000 steps (more updates while the loss falls fastest), 98k until
  growth, 147k afterwards (12 rows of 4,096 per GPU). Every size splits into whole rows on the 3 ranks (checked at start).
* **Stochastic depth** 0.1 at the last layer rising linearly with depth (layer i of L dropped with probability
  0.1 (i + 1) / L, mean 5%), annealed to 0 by step 4,000: it makes the early 4-block steps ~5% cheaper and regularises the
  small model; it is off for good before the first growth, so grown models never see a mask. KV-owner layers are never
  dropped, nor any layer during a growth freeze (`growth_freeze_steps` is 0: with function-preserving growth the freeze is
  not needed; set it to try Budgie 1's trained-new-block-only phase) nor at eval.
* **LR**: schedule peak 4e-4 (RMS-matched Muon, `muon_scale="rms"`) for the AdamW groups, Muon at 5x that (`GROUPS`
  `lr_mult`, 2e-3, weight decay 0.02), warm-up 1,000 steps, constant, linear decay to a tenth over the last 15% (3,300 steps). The weight EMA (half-life ~690 steps) is evaluated next to the weights
  at every eval, so if a later stage follows, it starts from the EMA (`train/average.py export_ema`) and the decay can be
  cut shorter.
* **Distillation**: alpha 1 -> 0 linearly by step 10,000 (the middle of phase B), or earlier through the stop rule (student
  held-out CE <= the teacher's). The scored tokens must arrive within the student's step: 0.8 x 49k per 4.4 s (8.9k tokens/s) and 0.8 x 98k per 8.7 s (9.0k) in phase A
  against the three teachers' ~5.8k, so `row_fraction` is 0.5-0.55 for a teacher-free critical path in phase A (0.8 costs 14.8 s instead of ~9 s per 98k step,
  see the schedule table; in B the student runs at 5.5-6.0k tokens/s, so all rows would just exceed the teachers' 5.8k and 0.8 is safe); it
  is asked a step ahead from the prefetch thread, the student's per-step time is the budget. Alpha is 0 for the whole of
  phase C, where the tokens are most expensive for the student and the teacher's signal is the least needed.
* **CSA dense** for the first 1,000 steps: the indexer trains before it selects (indexer warm-up).
* **Mix**: stage 1 reads the data component's read-once block pool (`pool_dir`, data/stages.py: its mix and order; the
  trainer takes the first 684,000 of its blocks, a prefix is mix-representative); `_S1_MIX` is used only without a pool
  (`stage.pool_dir` null: random windows of the manifest's categories, whose names must match).

A multi-day run is started with `nohup train/run_stage.sh > /dev/null 2>&1 &` (stage `BUDGIE2_STAGE`, default 1; it
holds the three GPU locks, restarts the trainer after a crash from the newest checkpoint, gives up after
`BUDGIE2_MAX_CRASHES` crashes in a row without a new checkpoint, logs to `<output dir>/console.log`, and `kill -TERM` of the
script checkpoints at the next step boundary and stops: torchrun is given a 30-minute shutdown timeout, since a 10 x 4,096
step takes 46 s plus the checkpoint write and torchrun's default is 30 s before it SIGKILLs the workers). The process group's
timeout is `nccl_timeout_minutes` (40; torch's 10 is shorter than rank 0's first teacher-CE measurement, which the other ranks
wait for in a broadcast). `BUDGIE2_LOCK_WAIT=1` makes the script wait for a GPU lock another job holds instead of exiting with
status 3; after `kill -TERM` it exits with torchrun's status 1 even though the checkpoint was written (the log says
"stopped by SIGTERM"). By hand:

To start by hand: `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3`, then `torchrun --nproc_per_node=3
train/train.py` (data root `BUDGIE2_DATA_DIR`, default /home/hugo/dolma_data/budgie2/budgie_mix; stage 1 reads the pool in
/home/hugo/dolma_data/budgie2/stages/1).

### Stage 1 as launched (2026-12-07)

Run from a frozen copy of the repository (a worktree at the launch commit, so edits here cannot reach a running job), with
the three teachers up:

```
cd /home/hugo/Budgie2-run
export BUDGIE2_STAGE=1 BUDGIE2_OUTPUT_DIR=/home/hugo/ai/budgie2-stage1 BUDGIE2_LOCK_WAIT=1
export BUDGIE2_KD_AUTHKEY=$(cat ~/.budgie2_kd_key)
export TORCHINDUCTOR_CACHE_DIR=/home/hugo/ai/budgie2-compile-cache
export BUDGIE2_TRAIN_OVERRIDES='{"stage.kd.enabled": true, "stage.kd.addresses": ["192.168.0.11:7341", "127.0.0.1:7342", "192.168.0.12:7341"], "stage.kd.row_fraction": 0.12, "compile": true, "compile_mode": "max-autotune-no-cudagraphs", "model_config": {"engram_offload": true}, "memory_budget_gib": 15.0}'
nohup setsid train/run_stage.sh > /dev/null 2>&1 &
```

The same lines are in `/home/hugo/ai/budgie2-stage1/launch.sh` (it also writes `run_stage.pid`; `kill -TERM` of that pid
checkpoints and stops).

Measured on the three V100s (preflight and the first steps of the run):

* **First compile with max-autotune: 33 minutes**, and its benchmarking leaves about 5 GiB per card held outside PyTorch
  (nvidia-smi 14.9 GiB against 9.5 GiB reserved). A start from the compile cache runs no benchmarks: first step after
  about 50 s, nvidia-smi 10.9-11.1 GiB. The default cache is in /tmp, which a reboot empties, hence
  `TORCHINDUCTOR_CACHE_DIR`. A new shape (another code or batch layout) pays the long compile and the memory again.
* **1 block**: planner micro-batches of 8 rows, nothing recomputed; 1.5 s per 49k-token step (32k tokens/s), about 2.1 s
  of compute per 98k step. **2 blocks**: micro-batches of 8 rows, KDA recomputed; about 4.4 s of compute per 98k step.
* **`row_fraction` 0.12**: the three teachers score about 5.8k tokens/s, so at 0.5 the 1-block steps took 8-10 s waiting
  for them; at 0.12 the wait is about 0.05 s per 49k step.
* Stage 1 is about 1.3 days at these step times (estimate; evaluations and compiles not counted in detail).

**Restart after a crash** is the same command: the trainer resumes from the newest complete checkpoint in its output directory
(`train/run_stage.sh` does it by itself after 60 s). Checked 2026-12-07 on the three V100s (below): the data stream, the
growth state and the optimizer continue where the checkpoint was taken and a growth is not repeated.

### Fused optimizer and pinned EMA, real 3-GPU run (2026-12-07)

The stage-1 launch with `BUDGIE2_TRAIN_OVERRIDES` cut to 30 steps at 4 blocks x 1,024 (16 rows per rank, 49,152 tokens per step,
KD off, the stage-1 pool, Qwen embedding init, LR warmed 0 -> 4e-4 over 10 steps, EMA every 10 steps), main (`before`) against this
change (`after`, and `after2` with the pinned buffers allocated at start-up), other jobs sharing the host (load average 5-10, so
fwd+bwd and all-reduce wander by +-1 s from step to step; the means below cover steps 3-30):

| | before | after | after2 |
|---|---|---|---|
| s/step mean (median) | 6.13 (6.21) | 5.92 (5.98) | 5.92 (6.01) |
| optimizer part of the step | 0.500 s | 0.259 s | 0.261 s |
| fwd+bwd / all-reduce | 5.08 / 0.51 | 5.10 / 0.49 | 5.13 / 0.51 |
| step time not in those three parts, at steps 10 / 20 / 30 (EMA update + the rest) | 0.52 / 0.34 / 0.22 s | 1.23 / 0.15 / 0.15 s | 0.15 / 0.15 / 0.15 s |
| mean ce of the last 10 steps / ce at step 30 | 7.701 / 7.355 | 7.704 / 7.340 | 7.720 / 7.418 |

The loss curves agree to the run-to-run noise of this setup (largest difference of a step's ce between `before` and `after2` 0.063;
the backward's atomics and the different rounding stream make runs differ by that much): the update is the same up to
the rounding noise. The optimizer saves 0.24 s of a ~6.1 s step (4%); the first EMA update of `after` (1.23 s) was the pinning of
the two host buffers, now done at start-up. The measured `update()` call itself takes 8 ms at steps 20 and 30 (logged in a patched
copy); the 0.15 s that remains every 10th step is not the EMA copy and was not tracked down.

### Real-run check on the three V100s with live teachers (2026-12-07)

The launch command above with `BUDGIE2_TRAIN_OVERRIDES` shortening it (32 steps: 12 at 4 x 1,024, 12 at 7 x 2,048, 8 at 10 x 4,096,
growth at steps 12 and 24, batch ramp 49k / 98k / 147k, KD with the three teachers, `row_fraction` 0.8, alpha 1 -> 0 by step 28,
a checkpoint every 4 steps), stage-1 pool, fresh model with the Qwen embedding init:

* Loss 10.31 (ce 10.72) at step 1 to ce 7.38 at step 32, no NaN, no skipped step (scale 64 throughout), gnorm 139 at step 1 and
  7-20 at the end. Held-out nll 7.90 at step 16 and 7.38 at step 32 (the EMA, folded in 8 times at decay 0.999, is still near the
  initial weights: 10.76 / 10.57).
* Fast paths in use: `CSA/HCA {'kernel': 16}`, `KDA {'fused_gate': 36}` at 4 blocks (and 336 / 280 at 7, 480 / 1,200 at 10: cumulative calls),
  no fallback.
* Peak memory per GPU (torch peak allocated / reserved): 4 x 1,024 11.7-12.9 GiB; 7 x 2,048 12.3 / 12.6; 10 x 4,096 13.4 / 13.7-13.9
  (nvidia-smi 14.6-14.7 GB of 15.8 on every card). The first run of this check ran out of memory at 7 x 2,048 because
  `expandable_segments` was not in effect (torchao's import initialises CUDA before `init_runtime`, so the environment
  variable came too late); the trainer now also sets it on the allocator.
* Speed with the teachers on and 0.8 of the rows sent, other jobs sharing the host: 4 x 1,024 at 49k tokens 6.0-7.9 s/step (6.2-8.2k
  tokens/s; 5.7-6.6 s without KD), at 98k 13.2 s (7.4k); 7 x 2,048 at 98k 22.4 s (4.3k); 10 x 4,096 at 147k 47-48 s (3.1k). The three
  teachers answered at 0.9k (Qwen4-35B-A3B), 2.2k (4B) and 2.7k (2B) tokens/s as the pool measures them: ~5.8k together, enough
  for `row_fraction` 0.8 at 4 x 1,024 (the trainer waited for the teachers 0.0-1.1 s per step, 4-6 s at the first steps) and
  for 1.0 from 7 x 2,048 on (waiting 0.02 s). A row fraction of 1.0 in phase A would make the teachers the limit (39k scored
  tokens per 5.9 s step is already 6.7k tokens/s); with only two of the teachers up (3.1k tokens/s) a step took 13 s of which 7 s
  was waiting. `waiting for the teachers` and the pool's rows per server are in every log window since this check.
* Checkpoints: 8.2 GiB at 4 blocks, 13 GiB at 7, 18 GiB at 10 (the output directory belongs on /home: the default
  `/home/hugo/ai/budgie2-stage<N>` is; the root volume with /tmp had 40 GB free at 98% on 2026-12-07 and a speed run's checkpoints
  filled it to 0); training pauses 0.7-2.0 s, the write finishes 3-7 s later. A
  resume loads in 16-25 s; the growth 4 -> 7 took 32-34 s and 7 -> 10 41 s.
* Resume: a SIGKILL after step 19 and a restart from checkpoint 16 reproduced the cross-entropy of step 17 to 4 digits (7.9957 both)
  and the gradient norm to 0.2% (41.82 / 41.91); later steps drift a little (fp16 atomics, and the rows the teachers score
  differ). A worker killed during 10 x 4,096 made `run_stage.sh` restart from checkpoint 24 (the growth to 10 blocks ran again,
  as it must from a checkpoint taken before it): step 25 had the same ce 7.5608. A SIGTERM during step 32 finished the step,
  evaluated and wrote the final checkpoint. No embedding-init line on a resume, no second growth.
* Re-check after the head / KD loss changes (2026-12-07, 16 steps at 4 x 1,024, 49k tokens, `stage.kd.row_fraction` 0.8, alpha 1 -> 0,
  csa_dense_steps 8, the three live teachers, the three V100s; main before the changes: two runs, after: three): **no
  CUDA allocator retry** in any run (the window log now prints `ALLOCATOR RETRIES n` when the allocator freed its cache and
  tried again, summed over the ranks; `alloc_retries` in metrics.jsonl): peak allocated 11.6-11.8 GiB, reserved 11.99 GiB of
  15.8 (with the 512-row KD chunks and the real `expandable_segments` of 63efaf0 the main code did not retry either; the retries
  of the first real run came with 2,048-row KD chunks and without the allocator setting). The planner's estimate for KD runs is
  12.6 GiB with no term of its own for KD: its constants were fitted on KD runs with the old loss, and a flat extra 0.5 GiB put
  the 10 x 4,096 plan (estimated 14.2 of 14.7 GiB) over the budget. The all-reduce wait (the ranks' compute time differs) is still
  0.08-1.7 s per step with zero retries (mean 0.4-1.0 s of a 7 s step, 8.1 and 6.7 s at the first step): retries were not its only
  cause, and the cause of the rest was not investigated. **The `fwd+bwd` "doubling" at steps 9-12 of the first real run is the batch ramp, not a fault** (resolved 2026-12-07: the real-run
  check of the speed-up pass showed it again, 4.2-4.5 -> 8.7-9.5 s at steps 9-12, and the tokens per step (`tok_s` x `s_step` in `metrics.jsonl`) are
  49,152 up to step 8 and 98,304 from step 9: `batch_ramp` [(0, 49152), (8, 98304), (24, 147456)] of the override file; the
  16-step runs above had a constant 49k batch, hence no jump). The step log now prints the tokens per step next to the shape
  (`4x1024 98k tok/step`). The all-reduce wait at 4 x 1,024 with KD (1-6 s) is the teachers: see the schedule table; it is zero
  at 7 x 2,048 and 10 x 4,096 and with KD off (0.10 s). What stands out otherwise is one slow step in every run, 1.0-1.2 s above the others at the same step
  in every run of the same data (step 14 of the 3-GPU runs, steps 6 and 11 of the one-GPU runs: 6.6-7.0 s against 5.4-5.8; the 3-GPU
  step-14 batch has a higher loss, 8.33 against 7.74 and 7.93 around it); the cause was not investigated.
* **Real 32-step run on merged main `a4980a2`** (2026-12-07, the same override file as the first real run, `train/run_stage.sh` with
  `BUDGIE2_LOCK_WAIT=1`, three V100s, the three live teachers, `row_fraction` 0.8, growth 4 -> 7 -> 10 at steps 12 and 24): no skipped
  step (scale 64 throughout), all losses finite, gnorm 138 at step 1 and 6.7-10 at the end, **no allocator retry** (the `alloc_retries`
  sum is 0), peak 10.8-11.1 GiB at 4 x 1,024, 11.9 at 7 x 2,048, about 13.4 at 10 x 4,096. Held-out nll 7.902 at step 16 and
  7.395 at step 32 (EMA 10.76 / 10.58 as before). ce at steps 12 / 16 / 24 / 32: 8.611 / 8.193 / 7.828 / 7.391 against 8.492 / 8.159 /
  7.725 / 7.376 in the run before the speed-ups; steps 1-8 agree within 0.02, steps 9-12 are higher by 0.12-0.31 (ce 9.526, 9.187, 8.675, 8.611
  against 9.368, 8.873, 8.606, 8.492; earlier real runs gave 8.69-8.89 at step 10 and 8.36-8.50 at step 12), from step 13 on the differences
  are small and of mixed sign: probably the noise of the fused backward's atomics and of which rows the teachers score; one run
  cannot rule out a small systematic effect. Kill and resume: `kill -9` of torchrun and the three workers after step 19, `run_stage.sh`
  restarted from checkpoint 16 after 60 s, no embedding-init line, no repeated growth; step 17 ce 8.0038 on both sides, step 18 7.8612
  against 7.8626, step 19 7.7064 against 7.7481 (gnorm 75.7 against 36.9: the known atomics / teacher-row drift); the growth to
  10 blocks then ran and the trainer exited cleanly. The fused-kernel self-test line (`'ok'` for all five) appears at start-up and after
  the resume. Speed with KD on (fwd+bwd, earlier run -> now): 4 x 1,024 5.2-5.6 -> 4.2-4.5 s (-20%) at 49k tokens; 7 x 2,048 at 98k
  tokens 20.1-22.4 -> 16.0-18.2 s (-20%, about 5.5k tokens/s); 10 x 4,096 at 147k 44.8-47.8 -> 36.0-39.2 s (-18%, 3.7-3.9k tokens/s).
  The first step after a growth took 51 s (4 -> 7) and 88 s (7 -> 10); the first step 27 s (21 s of it the first teacher connect).
* Teachers down: one address at a closed port: training goes on with the other two (`DOWN` in the log), no stall. All three closed:
  the first step waits `wait_for_teacher` (60 s), the log says `kd NONE SCORED`, the rest run at full speed on the next-token
  loss (before the fix every second step waited ~60 s).

