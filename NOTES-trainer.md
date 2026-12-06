# NOTES: trainer component (branch wt/trainer)

For the integrator. User-facing documentation is `docs/training.md`; this file lists what was built, what it touches
and what is still open.

## What was built

`train/` (the trainer, ~3,000 lines) plus `tests/test_train.py`, `tools/bench_muon.py`, `tools/profile_layers.py`:

| file | what |
|---|---|
| `train/train_config.py` | `TrainConfig` (every knob), `Stage` (data-driven stage table: length phases, batch ramp, growth table, drop-path points, mix, LR points, KD block, pool, init_from), `STAGES` ("1" = the recommended stage-1 schedule, "smoke"), `PARAM_RULES` / `GROUPS` (parameter groups by name), `DEPTH_SETTINGS` (measured micro-batch + recompute per depth x length), `load_config` |
| `train/train.py` | the loop (no DDP wrapper: one gradient all-reduce per step), growth / length / freeze / drop-mask handling per step, eval (weights and EMA), logs, SIGTERM-safe stop, `torchrun train/train.py` entry |
| `train/optim.py`, `train/muon.py` | plain Muon (batched fp16 Newton-Schulz, RMS-0.2 scaling) for 2-D hidden matrices + AdamW for the rest, fp16 weights stepped with stochastic rounding, ZeRO-1 sharding (whole matrices per rank, owners broadcast), loss scaler, gradient reducer |
| `train/data.py` | token-shard sampler for the Budgie 1 format with uint32 ids: random windows of the stage mix (seeded by step and rank) or a stage pool read in order, document starts, SFT loss masks, holdout tails, eval windows |
| `train/growth.py` | depth growth by stacking (`stack`, `stack_zero`), KV-share pairs / Engram injections / KDA half-lives that follow the depth |
| `train/drop_path.py` | stochastic depth with the same mask on every rank, skipped layers left out of all-reduce / norm / optimizer |
| `train/distill.py` | KD interface (`kd_client.request` style via the KD component's `kd.teacher_server` when present, else a stub), alpha schedule, stop rule, fallback chunked KD loss |
| `train/ema.py`, `train/average.py` | weight EMA in host memory (sharded like the optimizer), averaged / EMA checkpoints |
| `train/checkpointing.py` | async checkpoints, keep last N, exact resume (weights, per-rank optimizer shard, EMA, sampler, scaler, KD state) |
| `train/hooks.py` | switch points: host activation offload (falls back to `save_on_cpu`), CUDA graphs (kdagpu), Engram offload call points in train.py |
| `train/gpu_smoke.py`, `train/synthetic.py` | GPU checks: `tiny` (2-rank DDP, growth, drop path, KD stub, length change, resume equality) and `real` (the real model: memory and step time; `--data` for real shards, `--resume`) |

## Files touched outside train/ (kept surgical)

* `configuration_budgie2.py`, `kda.py`, `docs/architecture.md`: new config field `kda_half_life_layers` (None = this
  model's KDA layer count). A model grown by appending blocks sets it to the full model's count so existing KDA layers keep their half-lives.
* `compressed.py`: the CSA indexer KL is not accumulated inside a backward pass (a gradient-checkpoint recompute), where it
  was counted by the forward and its graph held ~2 GiB at 4k tokens on the full model. One condition, `torch._C._current_graph_task_id() == -1`.
* This session: `train/train.py` (compile through the checkpoint, `expandable_segments`), `train/train_config.py`
  (schedule, `DEPTH_SETTINGS` measured, `expandable_segments`), `train/gpu_smoke.py` (`--data`, `--resume`), a compile test.

## New config fields / env switches

Env: `BUDGIE2_STAGE`, `BUDGIE2_OUTPUT_DIR`, `BUDGIE2_DATA_DIR`, `BUDGIE2_COMPILE`, `BUDGIE2_TRAIN_OVERRIDES` (JSON object or
file; `stage.<field>` and `stage.kd.<field>` keys set the stage's). NCCL: `NCCL_P2P_DISABLE=0`, `NCCL_PROTO=Simple` by default
(`nccl_p2p_disable: true` is the documented fallback). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set by the
trainer (needed for 10 x 4096; `expandable_segments` field). All fields are in `train/train_config.py` with comments.

## How to run

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3
    torchrun --nproc_per_node=3 train/train.py                    # stage 1, resumes by itself
    BUDGIE2_TRAIN_OVERRIDES='{"stage.kd.enabled": true, "stage.kd.addresses": ["host:7341"]}' torchrun ...
    torchrun --nproc_per_node=2 train/gpu_smoke.py tiny           # GPU smoke test (2 ranks)
    torchrun --nproc_per_node=3 train/gpu_smoke.py real --blocks 10 --seq 4096 --rows 4 --micro 1 --ckpt 1

## Results (3 V100s, real model, 49,152 tokens per step, details in docs/training.md)

| shape | micro-batch / recompute | peak GiB | s/step | tokens/s |
|---|---|---|---|---|
| 4 blocks x 1,024 | 16 rows, all layers recomputed | 11.8 | 5.9 | 8.4k |
| 7 blocks x 2,048 | 4 rows, all | 12.9 | 10.6 | 4.6k |
| 10 blocks x 4,096 | 1 row, all | 13.9 | 19.5 | 2.5k |

10 x 4,096 does not fit 2 GPUs (static 11.1 GiB + 3.7 activations: OOM; 10 x 2,048 on 2 GPUs: 12.8 GiB, 15.5 s per 24.6k tokens = 1.6k tok/s, ~2.4k on 3); on 3 ranks it needs the GPUs to itself (1.8 GiB slack).
Recompute-all with the largest micro-batch beat every no-recompute setting (13.1 s/step for 1 row without recompute at
4 x 1,024); compile is worth 2% with recompute (off by default); NS in fp16 is 4.2-4.6x faster than fp32 and within 0.6-0.9%
of it. Growth A/B (tiny, 2 seeds): `stack_zero` beats `stack` (4.087 vs 4.403, 4.041 vs 4.123), the stage-1 default.
Recommended stage 1: 22,000 steps, 2.8B tokens, ~8.7 days (4 blocks x 1,024 to step 8,000; 7 x 2,048 to 14,000; 10 x 4,096 after).

## Tests

CPU suite in this worktree: 191 passed, 31 skipped (main: 170 / 31; +21 trainer tests in tests/test_train.py: schedules,
parameter groups, Muon / stochastic rounding / ZeRO-1 equality over 2 gloo ranks, sampler determinism + doc masks + SFT
masks + length switch + pools, growth (function preservation, KV pairs, odd depth), drop path (same mask, no grad for
skipped layers), KD loss, bit-identical resume across growth + length change + drop path + KD stub, eval + KD stop rule,
compile + checkpoint). GPU: `gpu_smoke.py tiny` on 2 V100s: weight checksums equal across ranks, resumed run equals the
uninterrupted one bit for bit. The tests import budgie2 from the worktree through tests/conftest.py (it loads the repo
root as the package `budgie2`, so no PYTHONPATH trick was needed).

## Not verified / open

* No run longer than ~60 steps on real text; loss behaviour over thousands of steps, the growth steps on the real model
  and the real KD stop rule are untested. The tiny growth A/B is on a synthetic task.
* KD runs against a stub with the interface (`client: "stub"`); the real teacher client (`budgie2.kd.teacher_server`:
  `make_client(cfg)`, `TeacherPool`, `teacher_ce(windows)`) is not in this branch.
* Engram host offload (`engram_offload`, `HostEngramStore` with prefetch / grad_norm_sq / step / state_dict), CUDA graphs
  (`budgie2.cuda_graphs.install(model, rows=, seq_len=)` / `.remove(model)`) and the overlapped activation offload
  (`budgie2.activation_offload.install(model, layers)`) are call points that no-op until those modules exist.
* The stage-1 mix names (finephrase, fineweb_edu, ...) must match the manifest the data component writes; stages after 1 are not in the table.
* Data format is read as described in docs/training.md (manifest, uint32 .bin, .docs.npy, .mask, stage pools); only
  checked against synthetic shards and Budgie 1 fineweb_edu shards retokenized by a throw-away script.
* Without the engram / kdagpu speedups the phase C rate is 2.5k tokens/s (131 h for 1.18B tokens); the layers are the cost.

## Review (2026-12-06, independent reviewer)

Re-ran on the V100s (3 ranks): 4 x 1,024 / 16 rows: 11.8 GiB, 5.9 s/step (8.3k tok/s); 10 x 4,096 / 12 rows: 13.9 GiB, ~65 s per
147k-token step (2.27k tok/s, a loaded host); growth 4 -> 7 blocks on the real model with stack_zero, drop path and EMA: 32 s,
12.6 GiB at 7 x 2,048, a checkpoint written and resumed at 7 blocks; real-size eval + EMA eval + KD stub: fine. Full CPU suite: all pass.

Fixed:
* `Trainer._eval_set` race: ranks decided from the file's existence whether to wait at a barrier; a rank arriving after rank 0
  had written the file skipped it and rank 0's barrier paired with its next all-reduce (first step never finished on the V100s
  whenever the data root had no eval_set.npy). Rank 0 now draws, every rank passes the same barrier. Test added.
* Stage pools: the data component's StagePool reads `block`-token blocks with `read(first, n, seq_len, rank, world)`; data.py
  (and the test stand-in) now use that interface. Defaults follow the data component's layout: data_dir =
  `.../budgie2/budgie_mix` (manifest.json, eval_set.npy), stage 1 `pool_dir` = `.../budgie2/stages/1`.

For the integrator:
* `compressed.py`: this branch and wt/csa both edit the end of `CompressedAttention._attend_*` (the `self.aux` accumulation);
  resolve in favour of the csa branch's chunked checkpointed indexer KL if it already removes the 2 GiB graph, else keep the
  `_current_graph_task_id() == -1` guard (indexer gradients with and without checkpointing were checked equal).
* Real KD: `kd.teacher_server.make_client` returns a `TeacherPool` (submit/result, dict with ids/logp/logp_rest/valid): the
  trainer's `distill.request/unpack` accept it as is; `head.kd_loss` (kd branch) is used when present.
* Random-token synthetic data (gpu_smoke real) overflows fp16 gradients at the 1,024-scale loss scale for 10 blocks (tail
  embeddings); real text does not (max |g| ~7-70 at scale 1). Not a trainer bug; expect a few skipped steps at the start.
* Stage 1's mix now comes from the pool (data/stages.py: 10B tokens, trainer reads the first ~2.8B); `_S1_MIX` only without a pool.
