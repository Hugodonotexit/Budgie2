# KD component: notes for the integrator (branch wt/kd)

User-facing documentation: [docs/distillation.md](docs/distillation.md) (setup, pool, measured speeds, budget,
alpha schedule and stop rule, tests). This file: what changed, what to wire up, what is unverified.

## What was built

* `kd/teacher.py`: `Teacher` (transformers Qwen3.5 text model, fp16 or `quantize="8bit"` LLM.int8) + `MappedHead`
  (LM-head rows permuted in place into plain | 308 receivers | dropped, so the mapped top-k needs no [n, 248k] fp32
  tensor) + `kd_valid` + `finish` + `to_torch`. Output dict: ids int32 [B, T, k], logp fp16, logp_rest fp16 [B, T],
  target_logp fp32 [B, T] (the actual next token's mapped log-prob, NaN where invalid), valid bool [B, T].
* `kd/teacher_llamacpp.py`: ctypes wrapper over upstream `libllama.so` (llama_batch_ext / llama_process API), logits
  of all positions, mapping via `vocab_map.topk_student`; `perplexity()` = llama-perplexity's algorithm.
* `kd/teacher_server.py`: `TeacherServer` (stdlib multiprocessing.connection, HMAC key), `TeacherClient` (prefetch
  depth, reconnect + resend), `TeacherPool` (rows split by online tokens/s, drop-out/join/retire, per-row
  `teacher` index, fallback to valid=False after `wait_for_teacher`), `prefetch`, `kd_rows` / `kd_row_fraction` /
  `full_targets`, `teacher_ce`, CLI `serve | bench | ce | ppl`. Runs as a plain file from a bundle (only kd/,
  vocab_map.py, configuration_budgie2.py, tokenizer/*.npy).
* `kd/cache.py` (item 7, offline teacher cache): `CacheWriter` + `fill` (scores a stage pool's windows in the
  trainer's reading order into ~1M-token shards; flock per shard so several writer processes fill disjoint shards;
  resumable: a shard is complete iff `<shard>.idx.npy` exists), `CacheReader` (content-addressed: 64-bit BLAKE2b of
  each window's uint32 ids), `CachedTeacher` (TeacherPool interface: cached rows from memmapped shards on a thread,
  uncached rows to a live fallback pool / a fraction of them / none; adds `source` [B]), CLI `fill` / `status`.
  Format: top-32 ids 24-bit + fp16 logp + fp16 rest (NaN = invalid) + fp16 target logp = 164 B/token.
* `kd/teacher_server.py: make_client(kd_cfg)`: the trainer's hook (train/distill.py calls `module.make_client`
  first): TeacherPool over `kd_cfg.addresses`, or CachedTeacher when `kd_cfg.cache_dir` / `$BUDGIE2_KD_CACHE` is set.
* `kd/schedule.py`: `KDSchedule` (alpha 1 -> 0 linear over ramp_tokens; stop rule: student held-out CE <= teacher CE
  + margin at `patience` evals in a row -> alpha 0 forever; state_dict).
* `kd/serve_teacher.sh` (presets `qwen4-second`, `qwen35-4b-main`, `qwen35-2b-third`), `kd/make_bundle.sh`.

## Shared files touched (surgical)

* `head.py`: appended `_cap_wide`, `_rank_log_probs`, `_kd_sum`, `kd_loss`, `teacher_entropy` to
  `AdaptiveSoftmaxHead` (no change to existing methods).
* `modeling_budgie2.py`: `Budgie2ForCausalLM.forward` gets `kd_targets=None, kd_alpha=0.0`; new `_distill_loss`;
  new attributes `kd_loss`, `kd_kl`, `kd_teacher_nll` (None when not distilling). Default path unchanged (test:
  alpha = 0 gives a bit-identical loss).
* `vocab_map.py`: `topk_student(logits, k, targets=None)` optionally also returns the targets' log-probs (4th
  value); the 3-value call is unchanged.

No new model config fields. Trainer KDConfig fields read with getattr (the trainer branch should add them):
`cache_dir: str | None = None`, `cache_fallback: str = "live"` ("live" | "none"), `live_fraction: float = 1.0`.
Env: `BUDGIE2_KD_CACHE` (cache dir, same as cache_dir), `BUDGIE2_KD_CACHE_FALLBACK`, `BUDGIE2_KD_AUTHKEY` (shared secret, required for serve/clients), `BUDGIE2_LLAMA_LIB`
(libllama.so path), and for `serve_teacher.sh`: `BUDGIE2_KD_GPU`, `BUDGIE2_KD_PORT`, `BUDGIE2_KD_GGUF`,
`BUDGIE2_KD_N_CPU_MOE`, `BUDGIE2_KD_COMMAND`, `PYTHON`; tests: `BUDGIE2_KD_LLAMA_TEST=1` (opt-in Qwen4 GPU test).

## Wiring needed (trainer)

0. The trainer branch (wt/trainer, train/distill.py) already has its own client hook, alpha schedule
   (`KDConfig.alpha_points`) and stop rule; with `KDConfig.client = "budgie2.kd.teacher_server"` it now calls
   `kd.teacher_server.make_client(kd_cfg)`, which gives a TeacherPool or (cache configured) a CachedTeacher; both
   have submit/result, which distill.request() handles. `kd/schedule.py` is then optional (the trainer's own
   schedule supersedes it). Add `cache_dir`, `cache_fallback`, `live_fraction` to KDConfig. The trainer's
   `top_k` stub default (64) is unrelated to the cache's k (32): a CachedTeacher returns k = 32 for every row.
   CachedTeacher.teacher_ce delegates to the live fallback; TeacherPool has no teacher_ce, so set
   `KDConfig.teacher_ce` from `teacher_server.py ce` (see 3).

1. Create `TeacherPool([...addresses...])` per rank when KD is on; iterate batches through
   `prefetch(pool, loader, fraction=f)`; pass `kd_targets=to_torch(kd, device), kd_alpha=schedule.alpha(tokens)`
   to the model; skip KD (plain forward) when `kd is None` or alpha == 0. Each rank sends its own rows, so the pool
   sees (ranks x depth) requests in flight; servers handle them in arrival order.
2. Log `model.lm_loss`, `model.kd_loss`, `model.kd_kl`, `model.kd_teacher_nll`, `pool.stats()` (per-server tokens/s,
   rows, drops), and optionally the KD loss per `kd["teacher"]`.
3. Stop rule: save the eval set's ids as `.npy` [N, T]; run `teacher_server.py ce --ids ...` once per teacher to get
   `teacher_ce`; call `schedule.update(eval_ce, tokens)` after each held-out eval; save `schedule.state_dict()` in the
   checkpoint. When alpha reaches 0 for good, close the pool.
4. Row fraction: measure trainer tokens/s and `pool.stats()` tokens/s in the first minutes;
   `kd_row_fraction(teacher, trainer)` minus ~10% slack.
5. Offline cache: run `kd/cache.py fill --pool <stage pool dir> --cache <dir> --teachers host:port,...` (needs the
   data component's `budgie2.data.reader.StagePool` with `block`, `seq_len_at`, `window(block, sub, L)`; that is
   the only coupling, in `kd.cache.pool_windows`). Rows are matched by content, so a cache made for one schedule
   simply misses (falls back) if the trainer cuts windows differently.
6. Data: KD rows must be text in Budgie's tokenizer (the data component's retokenized corpus). Image spans and
   Budgie-only tokens are masked automatically.
7. Deployment (main session): `kd/make_bundle.sh`, rsync to second/third, `kd/serve_teacher.sh <preset>` there.
   Second needs a CUDA (sm70) build of upstream llama.cpp and the two GGUF shards.

## Measurements (main, 2026-12-06)

Teacher tokens/s (bench, batch 4 x 2048, k 64, RTX 3060 index 0): Qwen3.5-0.8B fp16 8,418 (2.9 GiB); Qwen3.5-2B
fp16 4,469 (5.1 GiB), third preset 4,306 (4.3 GiB); Qwen3.5-4B LLM.int8 2,377 / 2,528 with tokens-per-forward 4096
(6.1 GiB); Qwen3.5-4B fp16 2,161 (8.6 GiB); Qwen4-35B-A3B llama.cpp all experts on CPU 252 (~3.1 GiB GPU; main's CPU
was shared with other agents' test runs).

llama.cpp wrapper PPL on wiki_sample.txt, -c 2048, all experts on CPU, 3060: 5.2566 over 7 chunks = llama-perplexity
5.2566 on the same card and settings (exact); 6-chunk value 5.0310 vs the reference 5.023 (V100, n-cpu-moe 24).

Offline cache (CPU): encode 2.0M tokens/s, decode 4.6M tokens/s, hash 78M tokens/s per core; 164 B/token
(1.64 TB per 10B tokens). GPU test: cache written through server + pool and read back = live teacher bit-identical
(ids, logp, valid) for the same request shapes, argmax = next token 59.7% from both.

GPU tests (Qwen3.5-0.8B): mapped top-64 + rest sums to 1 within 9.2e-4 (log); argmax = actual next token 59.7%;
MappedHead vs dense mapping: ids 99.94% equal, logp diff <= 1e-5, target log-prob diff 1.9e-6; fp16 vs fp32 teacher
KL 1.1e-5 nats mean; tiny student KD-only 30 steps: KD CE 9.60 -> 6.17, NLL 10.24 -> 6.80. Qwen4-35B-A3B
(opt-in test): sums to 1 within 4.2e-4, argmax 71.2%, CE 1.165 nats (0.8B: 1.803), ' Paris' top-1.

Student KD loss cost (3060, fp16, 8,192 positions, width 1280, k 64): 849 ms fwd+bwd vs NLL 864 ms.

Tests: CPU suite in this worktree (final run, loaded machine): 205 passed, 37 skipped in 143 s (`tests/conftest.py` loads
the package from the worktree root, so no PYTHONPATH trick was needed). GPU: tests/test_kd_gpu.py 5 passed (incl. the cache test); opt-in
tests/test_kd_llamacpp.py 2 passed.

## Fixed in this run (from the previous partial work)

* `TeacherServer.close()` now joins the worker thread: a teacher call still running in a daemon thread at
  interpreter exit aborted the process ("terminate called without an active exception", exit 134) after the GPU
  pool test under pytest.
* fp16-vs-fp32 GPU test measured a "KL" on the top-64 only (it came out negative); it is now the full-vocabulary KL.
* `TeacherServer.close()` woke its accept loop with a handshaking `Client`, which hung forever when the loop had
  already left (seen as an intermittent test hang under load); it now uses a bare socket connection.
* Added target_logp (teacher CE for the stop rule and logging), `teacher_ce` / `ce` command, `KDSchedule`,
  `TeacherPool.retire`, serve/bundle scripts, the opt-in Qwen4 GPU test, docs.

## Unverified / risks

* No teacher was run on a V100 or on second/third: V100 numbers are estimates (Qwen3.5's Gated DeltaNet goes
  through fla Triton kernels, which were slow/disabled on sm70 in Budgie 1; bench before relying on the 4B on a
  V100). The third preset's 4.3 GiB peak was measured on the desktop 3060, not on the 6 GB laptop card.
* The llama.cpp struct layouts are checked against the checkout's header; a different llama.cpp build on second must
  match that header (run tests/test_kd_llamacpp.py there or rebuild from the same commit, 7258196).
* Budgie 2's trainer speed is not known yet, so the row fraction (~0.55 at 10k tok/s) is an estimate.
* `kd_loss` roughly doubles the head's cost when 0 < alpha < 1 (NLL and KD build the first-cluster logits
  separately); a fused version could share them.
* The cache writer was not run on a real stage pool (none built yet: /home/hugo/dolma_data/budgie2 does not exist),
  only on a stand-in with the same interface; the data branch's reader was uncommitted and changing (blocks +
  per-block seq_len) when this was written. Writer pipelining restarts at each shard boundary (depth drains), a few
  seconds per ~1M-token shard.
* A GPU forward of 2 rows is not bit-identical to two forwards of 1 row, so cached targets (written with the
  writer's request shapes) may differ from live ones in near-tied entries; harmless, but "exact" only holds per shape.
* The pool assumes all teachers' targets are interchangeable per row; mixing a 35B and a 2B teacher is a choice to
  revisit with the per-teacher KD loss logs.
