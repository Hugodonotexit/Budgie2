# Distillation (kd/)

Early in stage-1 pretraining Budgie 2 is trained on soft labels from a **pool of teachers** that all use Qwen3.5's
tokenizer, as well as on the next-token loss: forward KL(teacher || student) at T = 1, with weight alpha ramped from
1 to 0, until the student's held-out CE reaches the teacher's. Budgie's tokenizer is Qwen3.5's trimmed to English
([tokenizer.md](tokenizer.md)). The teacher's distribution over Qwen's 248k ids is mapped exactly onto Budgie's 140k
(`vocab_map.py`: each dropped Qwen token's probability goes to the first token of Budgie's spelling of it), so the
targets are exact next-token distributions over the student's vocabulary.

```
 trainer rank (V100)                                  teacher servers (one process per GPU / llama.cpp)
 ---------------------------------------------        -------------------------------------------------
 batches --> prefetch(pool, ...) ----- ids [B, T] ---> second : Qwen4-35B-A3B  (llama.cpp, V100 + CPU experts)
                  |   rows split by measured speed --> main   : Qwen3.5-4B LLM.int8 (RTX 3060, index 0)
                  |                                --> third  : Qwen3.5-2B fp16     (laptop RTX 3060 6 GB)
                  v  <--- top-64 ids/logp, rest, target logp, valid
 model(ids, labels, kd_targets, kd_alpha) = (1 - alpha) * NLL + alpha * KD
```

## Files

| file | what |
|---|---|
| `kd/teacher.py` | `Teacher`: a Qwen3.5 checkpoint in transformers (text model only, `Qwen3_5ForCausalLM`, no vision tower or MTP head), fp16 or bitsandbytes LLM.int8 (`quantize="8bit"`). Budgie ids `[B, T]` in, mapped targets out. `MappedHead` permutes the LM head's rows in place so the mapping costs one fp16 top-k (no `[n, 248k]` fp32 tensor) |
| `kd/teacher_llamacpp.py` | `LlamaCppTeacher`: the same interface over a GGUF model through ctypes and `libllama.so` (Qwen4-35B-A3B, which transformers cannot run). `perplexity()` reproduces `llama-perplexity` |
| `kd/teacher_server.py` | `TeacherServer`, `TeacherClient`, `TeacherPool`, `prefetch`, `kd_rows`, `make_client` (the trainer's hook: live pool or cache), the CLI (`serve`, `bench`, `ce`, `ppl`) |
| `kd/cache.py` | the offline teacher cache: `CacheWriter` / `fill` (scores a stage pool's windows in reading order into shards), `CacheReader`, `CachedTeacher` (the pool's interface: cached rows from disk, the rest live or without targets), CLI `fill` / `status` |
| `kd/schedule.py` | `KDSchedule`: the alpha ramp and the stop rule |
| `kd/serve_teacher.sh` | the server presets of the pool (`qwen4-second`, `qwen35-4b-main`, `qwen35-2b-third`) |
| `kd/make_bundle.sh` | copies what a teacher machine needs (kd/, `vocab_map.py`, `configuration_budgie2.py`, the two maps, 1.7 MB) |
| `head.py` | `AdaptiveSoftmaxHead.kd_loss`, `teacher_entropy` |
| `modeling_budgie2.py` | `Budgie2ForCausalLM.forward(..., kd_targets=..., kd_alpha=...)` |

## What a teacher returns

For Budgie ids `[B, T]` (numpy, as the server sends them):

| key | shape, dtype | meaning |
|---|---|---|
| `ids` | `[B, T, k]` int32 | Budgie ids of the teacher's k most likely next tokens (k = 64), most likely first |
| `logp` | `[B, T, k]` fp16 | their log-probabilities under the mapped distribution |
| `logp_rest` | `[B, T]` fp16 | log of the probability of every other token (-inf when none) |
| `target_logp` | `[B, T]` fp32 | log-probability of the actual next token (NaN where not valid): the teacher's own loss on these positions |
| `valid` | `[B, T]` bool | whether position t's prediction (of token t + 1) may be used |
| `teacher` | `[B]` int16 | (pool only) which member scored each row, -1 none |

Position t holds the distribution of token t + 1, the alignment of `labels[:, 1:]` against `hidden[:, :-1]`. A
position is **not valid** when token t or t + 1 is a Budgie-only token (`<|pad|>`, `<|image_row|>`, the spares: the
teacher reads them as `<|endoftext|>`), an image token, or anything after `<|vision_start|>` in the same document
(the teacher sees no pixels), and the last position of a row never is. The student additionally skips positions
whose label is ignored (-100).

**Document boundaries.** The student's KDA state resets at every `<|endoftext|>`; the teacher gets the same packed
row and attends across it. That is Qwen's own pretraining format (documents separated by `<|endoftext|>` in packed
sequences), so its prediction after a document start is what it learnt to make there; we accept the small mismatch
that the teacher may use the previous document as context where the student cannot. Rows with one long document
(most of stage 1 at 1-2k tokens) are unaffected.

Response size: 64 x (4 + 2) + 2 + 4 + 1 = 391 bytes per token, ~4 MB/s at 10k tokens/s: no concern on the LAN.

## Student loss

`head.kd_loss(h, table, topk_ids, topk_logp, logp_rest, valid)` is the forward cross-entropy restricted to the k
tokens and one rest bucket,

    KD = -sum_k p_t(k) log p_s(k) - p_t(rest) log(1 - sum_k p_s(k)),

which is KL(teacher || student) between the two (k + 1)-way distributions plus the teacher's entropy (a constant;
`teacher_entropy` gives it, and `forward` logs `kd_kl = kd_loss - entropy`). The student's log-probabilities come from
the adaptive softmax (cluster log-probability plus in-cluster log-probability, soft cap applied) in fp32, in chunks
of `LOSS_CHUNK` rows recomputed in backward; `log(1 - x)` uses the stable log1mexp split. A tail cluster's logits are
built only for the rows that have one of their k tokens in it.

`model(ids, labels=..., kd_targets=to_torch(kd, device), kd_alpha=alpha)` returns `(1 - alpha) * NLL + alpha * KD`
(at alpha = 1, KD alone; the NLL is still computed, without gradients, for logging). It sets `model.lm_loss`,
`model.kd_loss`, `model.kd_kl` and, from `target_logp`, `model.kd_teacher_nll` (the teacher's loss on the distilled
positions; compare it with `lm_loss`). `kd_alpha = 0` or `kd_targets=None` is exactly the plain loss.

Cost on the RTX 3060, fp16, 8,192 positions, width 1280, k = 64 (Zipf-distributed top-k ids, so nearly every row
touches every tail cluster): the KD loss forward + backward takes 849 ms and 3.0 GiB against 864 ms and 3.6 GiB for
the NLL: with 0 < alpha < 1 the head costs about twice as much.

## Teachers and their speed

Measured on main (2026-12-06) with `teacher_server.py bench --batch 4 --seq 2048` (random ids; the whole call:
forward, mapping, top-64, copy to the host), RTX 3060 (index 0):

| teacher | where | tokens/s | GPU memory |
|---|---|---|---|
| Qwen3.5-0.8B fp16 | 3060 | 8,418 | 2.9 GiB (torch peak) |
| Qwen3.5-2B fp16 | 3060 | 4,469 | 5.1 GiB |
| Qwen3.5-2B fp16, `--tokens-per-forward 2048 --head-chunk 512` (the `qwen35-2b-third` preset) | 3060 | 4,306 | 4.3 GiB |
| Qwen3.5-4B LLM.int8 (`qwen35-4b-main` preset) | 3060 | 2,377 (2,528 with `--tokens-per-forward 4096`) | 6.1 GiB |
| Qwen3.5-4B fp16 (for comparison) | 3060 | 2,161 | 8.6 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL, llama.cpp, every expert in CPU RAM | 3060 + 88 cores | 252 | ~3.1 GiB (nvidia-smi) |

**LLM.int8 costs accuracy (review check, 2026-12-06).** On 1,024 tokens of English (Budgie-tokenized docs of this repo),
Qwen3.5-4B in LLM.int8 differs from the same model in fp16 by a mean KL of ~0.028 nats per position (median 0.015,
95th percentile 0.09; top-64 approximation), its target log-probability differs by 0.17 nats on average (8.6% of
positions by more than 0.5), and its CE is +0.009 to +0.013 nats. Qwen3.5-2B fp16 against fp32 differs by 0.004 nats
(KL 1e-5 on the 0.8B), so the quantization, not fp16, is the noise. The desktop 3060 that `nvidia-smi` reports on main
has 12 GB, and the fp16 4B teacher peaks at 8.6 GiB there at 2,161 tokens/s (int8: 2,377), so on that card prefer fp16
(`--model Qwen/Qwen3.5-4B`, without `--quantize 8bit`); keep 8-bit for a card under ~9 GB.

Estimates (not measured):

* **Qwen3.5-2B on third** (laptop 3060 6 GB): the preset peaks at 4.3 GiB, so it fits; a laptop 3060 runs at about
  60-70% of the desktop card, so ~2,500-3,000 tokens/s.
* **Qwen3.5-4B fp16 on a V100**: V100 has ~2.5x the 3060's memory bandwidth and ~4x its fp16 tensor throughput, so
  ~5,000-6,000 tokens/s, but Qwen3.5's Gated DeltaNet layers run through fla's Triton kernels, which were slow or
  disabled on sm70 in Budgie 1. Run `teacher_server.py bench` on the card before relying on it.
* **Qwen4-35B-A3B on second** (V100 16 GB, `--n-cpu-moe 24`, 28 cores): `llama-perplexity` on a main V100 with the
  same placement takes 3.7-4.4 s per 2,048 tokens (~470-550 tokens/s); second has a third of main's cores for the
  CPU experts, so expect ~300-500 tokens/s.

The 3060 is far too slow to serve a 4B teacher to the whole training run alone (see the budget below); it is one
member of the pool, and the pool as a whole is likely slower than the trainer early in stage 1: hence the offline
cache below.

**llama.cpp check.** `teacher_server.py ppl --backend llamacpp --cpu-moe --n-ctx 2048 --n-batch 2048 --text
wiki_sample.txt` gives **PPL 5.2566** over 7 chunks (7,161 scored tokens), and `llama-perplexity -ngl 99 --cpu-moe -ot
per_layer_token_embd=CPU -c 2048` on the same card gives **5.2566** (7 chunks). Its value after 6 chunks, 5.0310,
compares with 5.023 measured on a V100 with `--n-cpu-moe 24` (a different split of work between GPU and CPU, so
slightly different rounding). `ppl` scores the second half of each chunk exactly as `llama-perplexity` does.

## Running the pool

Every server and every training rank share one secret in `BUDGIE2_KD_AUTHKEY` (the server unpickles what clients
send, so it refuses to run without one). Servers listen on port 7341 by default (`BUDGIE2_KD_PORT`).

**second** (Qwen4-35B-A3B; needs a CUDA build of upstream llama.cpp there, sm70, and the two GGUF shards; the paths below are examples):

```
kd/make_bundle.sh /tmp/kd && rsync -a /tmp/kd/ second:budgie2-kd/
# on second:
BUDGIE2_KD_AUTHKEY=... PYTHON=~/aienv-mnt/bin/python BUDGIE2_LLAMA_LIB=~/llama.cpp/build-cuda/bin/libllama.so \
    BUDGIE2_KD_GGUF=~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ~/budgie2-kd/kd/serve_teacher.sh qwen4-second
```

The preset is `-ngl 99 --n-cpu-moe 24 -ot per_layer_token_embd=CPU` (the 22 GB Q8 per-layer token lookup table and
the experts of layers 0-23 in CPU RAM), contexts up to 4,096 tokens, 2,048 positions per llama.cpp call. Second has
62 GB of RAM: the table, 24 layers of Q4 experts and the mapping fit, but nothing else large should run there. The
server only needs numpy and torch beyond llama.cpp (torch for the vocabulary mapping, on the GPU when there is one).

**main's 3060**: `BUDGIE2_KD_AUTHKEY=... PYTHON=~/aienv/bin/python kd/serve_teacher.sh qwen35-4b-main` (GPU index 0).

**third**: `BUDGIE2_KD_AUTHKEY=... PYTHON=~/evalenv/bin/python ~/budgie2-kd/kd/serve_teacher.sh qwen35-2b-third`
from a bundle; it needs only the standard library, numpy, torch and transformers, and the Qwen3.5-2B weights in the
local Hugging Face cache (`HF_HUB_OFFLINE=1` is set: nothing is downloaded).

`BUDGIE2_KD_COMMAND=bench kd/serve_teacher.sh <preset>` measures a server's tokens/s where it runs.

**In the trainer** (each rank):

```python
from budgie2.kd.teacher import to_torch
from budgie2.kd.teacher_server import TeacherPool, prefetch, kd_row_fraction
from budgie2.kd.schedule import KDSchedule

pool = TeacherPool([("second", 7341), ("main", 7341), ("third", 7341)])     # key from BUDGIE2_KD_AUTHKEY
schedule = KDSchedule(ramp_tokens=..., teacher_ce=...)
for batch, kd in prefetch(pool, loader, fraction=row_fraction):            # scores batch n + 1 during step n
    alpha = schedule.alpha(tokens_seen)
    if kd is None or alpha == 0:
        loss = model(**batch).loss
    else:
        loss = model(**batch, kd_targets=to_torch(kd, device), kd_alpha=alpha).loss
    # log model.lm_loss, model.kd_loss, model.kd_kl, model.kd_teacher_nll, kd["teacher"], pool.stats()
```

`prefetch` keeps `pool.depth` (2) requests in flight. The pool splits each request's rows into one contiguous block
per connected server, in proportion to the tokens/s each server reports (an exponential average of its compute
times; a new server counts as the mean of the others). A server that disconnects, or has work and answers nothing
for `stall_seconds` (300), loses its blocks to the others; one that comes back or is added with `pool.add(address)`
gets rows from the next request on; `pool.retire(i)` drops one for good. If no server is up for `wait_for_teacher`
seconds (60), the rows come back with `valid` False and the step trains on the next-token loss alone: a teacher
outage costs that one wait (it is timed from when a server was last up, not from each request: with every address
closed, a real run stalled ~60 s on every second step until this was fixed), then the steps run at full speed on the
next-token loss until a server is back. When distillation ends, stop calling `prefetch` and close the pool (servers
can then be stopped).

## Offline cache (kd/cache.py)

The live pool (~0.3-0.5k tokens/s from Qwen4-35B-A3B, ~2.4k from the 4B, ~2.5-3k from the 2B) is likely slower than
the trainer at 1-2k context. The teacher servers can instead fill a cache whenever they are free (days ahead, between
runs), and the trainer then distills every row at no teacher cost.

**What is stored.** Per position: the top-32 student ids (24-bit), their fp16 log-probabilities, the fp16 log of the
rest's mass (NaN marks a position that is not valid) and the fp16 log-probability of the actual next token:
**164 bytes per token** (5k + 4 at k = 32), so 16.4 GB per 100M tokens and 1.64 TB per 10B (main's /home has 2.7 TB
free on 2026-12-07, after the 540 GB Budgie 2 corpus). Stage 1 distils only to step 10,000 (alpha 0 after): 228,000 blocks, 0.93B
tokens, 153 GB. A live teacher's top-64 is cut to 32 by moving the other 32 entries' mass into the rest bucket
(`cut_k`); CachedTeacher cuts live results the same way, so a row's loss does not depend on where its targets came
from.

**Order and keys.** `fill` walks a stage pool (data/reader.py's `StagePool`) block by block, each block cut into
windows at the stage schedule's length there (`pool.seq_len_at`), which is the order the trainer reads it; any number
of blocks per step and any rank split read the same windows. The interface used is just `pool.block`, `len(pool)`,
`pool.seq_len_at(block)` and `pool.window(block, sub, seq_len) -> (ids, mask, category)`. Rows are looked up **by
content**: each window's key is a 64-bit BLAKE2b hash of its ids (uint32). The trainer therefore needs no window
numbers, and a row whose ids differ from what was cached in any way (another window length after a schedule change,
another pool, another FIM seed) is simply not found, never given someone else's targets. Alignment is the live
teachers' (position t = the distribution of token t + 1), checked against the live path in the tests.

**Shards, resume, several writers.** Blocks are grouped into shards of ~1M tokens (`--blocks-per-shard`), aligned to
multiples of the shard size so every writer cuts the same ones. A writer takes a shard by an flock on
`<shard>.lock` (released by the kernel if the writer dies), scores it through a TeacherPool with `--depth` requests in
flight, and publishes `<shard>.bin`, `<shard>.json`, then `<shard>.idx.npy` last (by rename): a shard is complete
iff its index exists. Restarting `fill` redoes only incomplete shards. Several `fill` processes, each with its own
teacher servers, fill disjoint shards of one cache at once (give them different `--first-block` ranges to keep
them apart in the stream, or the same range to let them interleave); one process with several servers in
`--teachers` splits each request across them by speed as in training. Rows no teacher scored are left out of the
shard (its `.json` counts them) and are treated as uncached. `cache.json` records k and the pool (path and pool.json
hash); a writer for another pool or k is refused.

```
BUDGIE2_KD_AUTHKEY=... python kd/cache.py fill --pool /home/hugo/dolma_data/budgie2/stages/1 \
    --cache /home/hugo/kd-cache/stage1 --teachers second:7341,localhost:7342,third:7341 --last-block 200000
python kd/cache.py status --cache /home/hugo/kd-cache/stage1          # shards, windows, tokens, bytes, teachers
```

**Reading.** `CachedTeacher(CacheReader(dir), fallback=TeacherPool(...) or None, live_fraction=1.0)` has the
pool's `submit / result / depth` interface, so `prefetch` and the trainer's request-a-step-ahead both take it:
cached rows are read from the memory-mapped shards on a thread, uncached rows go to the live pool (`live_fraction` of
them, rotating) or come back with `valid` False. Results add `source` [B] (0 none, 1 cache, 2 live) and `teacher`
[B] (an index into `reader.teachers` for cached rows, the pool member for live rows). The reader picks up shards
completed while it runs (every 60 s), so the cache may be filled ahead of a running trainer. Decoding costs ~0.4 µs
per token on one core (4.6M tokens/s), encoding 2M tokens/s, hashing 78M tokens/s: none matters next to the
teachers.

**Switch in the trainer.** `make_client(kd_cfg)` in `kd/teacher_server.py` (the module the trainer's
`KDConfig.client` names) returns a TeacherPool over `kd_cfg.addresses`, or a CachedTeacher when `kd_cfg.cache_dir`
(or `$BUDGIE2_KD_CACHE`) names a cache, with the pool as fallback unless `kd_cfg.cache_fallback` (or
`$BUDGIE2_KD_CACHE_FALLBACK`) is `"none"`; `kd_cfg.live_fraction` sets the share of uncached rows sent live.

## Throughput budget and the row fraction

The teachers must score `fraction x (trainer tokens/s, all ranks)`; with fewer teacher tokens/s the trainer waits.
`kd_row_fraction(teacher_tokens_per_s, train_tokens_per_s)` gives the largest sustainable fraction, and
`prefetch(..., fraction=f)` sends only `ceil(f x B)` rows of each batch (consecutive rows, rotating each step, so
every row position takes its turn); the other rows train on the next-token loss alone (their `valid` is False).

Pool estimate: Qwen4-35B-A3B on second ~400 + Qwen3.5-4B int8 on main's 3060 ~2,400 + Qwen3.5-2B on third ~2,700
= **~5,500 teacher tokens/s**. Budgie 2's own speed on the three V100s at 1-2k context is not measured yet; at
10,000 tokens/s the fraction is ~0.55, at 6,000 ~0.9. Measure both (the trainer's tokens/s, `pool.stats()`) in the
first minutes and set the fraction, leaving ~10% slack. The pool's split also means that Qwen4-35B scores only
~7% of distilled rows: its targets are the best, so if it should weigh more, give it a larger share by running the
smaller teachers on fewer rows (lower fraction) rather than slowing training.

Teachers of different strength are mixed per row (`kd["teacher"]` records which); log the KD loss per teacher to see
it.

## Alpha schedule and stop rule

**What the trainer does (since 2026-12-08)** is set by `stage.kd` (docs/training.md, "Distillation"), not by the class
below: alpha ramps 1 -> 0.3 over stage 1's first 10,000 steps and stays at 0.3 (`train_config.KD_ALPHA_FLOOR`) there and in
every later stage, the stop rule is off, and steps with rows over 4,096 tokens ask no teacher. Statements elsewhere in this
file that distillation ends at step 10,000 describe the plan before that.

`KDSchedule(ramp_tokens, teacher_ce, margin=0, patience=2, min_tokens=0)`:

* `alpha(tokens) = 1 - tokens / ramp_tokens`, clamped to [0, 1]: pure distillation at the start, the next-token loss
  taking over linearly.
* **Stop rule**: after each held-out evaluation, `update(student_ce, tokens)`. Once the student's held-out CE has been
  at or below `teacher_ce + margin` at `patience` evaluations in a row, alpha is 0 for the rest of training (kept
  across restarts through `state_dict()` in the checkpoint). Distilling past that point would pull the student
  toward a worse model.
* `teacher_ce` is the teacher's CE on **the same held-out rows**, measured over Budgie's vocabulary through the
  mapped distribution, once: save the trainer's evaluation ids as a `.npy` `[N, T]` and run
  `teacher_server.py ce --ids eval_ids.npy` with each teacher (`--backend llamacpp` for Qwen4). With a pool, either
  use the CE of the teacher that scores most rows, or retire teachers one by one (`pool.retire(i)`) as the student
  passes each one's CE, and stop when none is left (the weakest goes first). Online, `model.kd_teacher_nll` against
  `model.lm_loss` shows the same comparison on training rows.

Measured on the GPU tests' two rows of English text (233 valid positions): Qwen3.5-0.8B CE 1.803 nats,
Qwen4-35B-A3B 1.165 nats (argmax = the actual next token at 59.7% and 71.2% of positions).

## Tests

* `tests/test_kd.py` (CPU, in the suite): `kd_loss` against a brute-force float64 full-softmax reference on a tiny
  model (every cluster, logits past the soft cap, NaN in invalid rows), gradients against the reference and
  `gradcheck`, k = vocabulary is the full cross-entropy and KL, zero-probability tokens, chunking, alpha = 0 is
  exactly the plain loss, the alpha mix, the teacher-NLL log; the validity mask; the `Teacher` pipeline on a tiny
  random Qwen3.5 against `vocab_map`'s dense mapping (top-k, rest, target log-probabilities); the schedule; the
  transport with fake teachers: prefetch and depth, errors, a wrong key, a server restart, the pool's proportional
  split, a server dropping out, rejoining, being added and retired, no server at all, failing servers, mixed k.
* `tests/test_kd_cache.py` (CPU, in the suite): the record format round trip, `cut_k`'s mass, filling a cache from
  a stage-pool stand-in with a length curriculum through a real server + pool and reading it back as the trainer
  reads (rank split) equal to the live path cut to k = 32 with the next-token alignment, resume after a killed
  writer, a shard held by another writer, a different pool refused, partial coverage (changed rows not found; no
  fallback / live fallback / live fraction), shards picked up while reading, `make_client`'s switch.
* `tests/test_kd_llamacpp.py`: the ctypes struct layouts against `include/llama.h`, compiled with gcc (in the suite);
  with `BUDGIE2_KD_LLAMA_TEST=1` on a GPU, Qwen4-35B-A3B on English text (every expert in CPU RAM).
* `tests/test_kd_gpu.py` (CUDA and the cached Qwen3.5-0.8B): the mapped distribution on student-tokenized English
  text sums to 1 (max |log total| 9.2e-4 at fp16), argmax = the actual next token at 59.7%, `' Paris'` in the top 5
  after "The capital of France is" (Qwen3.5-0.8B ranks `' the'` first, 0.41, `' Paris'` 0.13); `MappedHead` against
  the dense mapping (ids equal 99.94%, |logp diff| <= 1e-5, target log-prob diff 1.9e-6); fp16 against fp32 (argmax
  agrees 99.57%, KL(fp32 || fp16) mean 1.1e-5 nats over the whole vocabulary); a server + pool + prefetch feeding
  `kd_loss` of a tiny student for 30 steps (KD cross-entropy 9.60 -> 6.17, its NLL 10.24 -> 6.80); the offline cache
  written through a server + pool and read back equals the live teacher for the same request shapes (bit-identical
  ids, log-probabilities and validity; 164 B/token; argmax = next token 59.7% from both). A GPU forward of 2 rows is
  not bit-identical to two of 1 row (a few near-tied entries swap), which is why the comparison uses equal shapes.

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m pytest -s tests/test_kd_gpu.py
BUDGIE2_KD_LLAMA_TEST=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m pytest -s tests/test_kd_llamacpp.py
```
