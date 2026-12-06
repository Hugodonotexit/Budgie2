# NOTES for the integrator: data component (branch wt/data)

User-facing documentation: `docs/data.md` (layout, conversion rules, stage-1 mix, pools/reader, how to run).

## What was built

`data/` package (importable as `budgie2.data`, no torch import):

* `budgie1.py`, `encoding.py`, `chat.py`, `convert.py`: Budgie 1 document -> Budgie 2 document (document by
  document; `<bos>` -> `<|endoftext|>`, `<eos>` dropped and its mask moved to the next document start; Budgie 1 chats
  re-rendered in Qwen3.5's template with whole trained assistant turns kept, else turn tokens mapped in place; loss
  masks through characters with the ANY rule; special-token spellings in text stay text except the six think/tool tags).
* `retokenize.py` (script): every tree Budgie 1's trainer reads (budgie_mix text shards incl. SFT/synth/long/FIM
  categories, eval_long, image_samples, pref, eval_set.npy re-cut, long_blocklist.json remapped) -> uint32 tree under
  `/home/hugo/dolma_data/budgie2/`, manifests in Budgie 1's schema + per-category stats. Priority order (stage 1's
  files first), multiprocessing over files, per-file `.done.json` markers, `*.partial` + rename.
* `verify.py` (script): whole-file scans (doc counts, `<|endoftext|>` only at document starts, docs.npy tiles, ids <
  vocab, mask lengths) + sampled documents decoded through both byte tables and compared (NFC text, Qwen jinja
  rendering for chats, ANY rule both ways, document-start mask).
* `stages.py`: data-driven stage table. Stage 1 = 10B tokens of the best Budgie 1 categories, window schedule
  1024 (0-2B) -> 2048 (2-5B) -> 4096 (5-10B). `python data/stages.py --stage 1 --manifest ...` prints demand vs supply.
* `pools.py` (script) + `reader.py` (`StagePool`): read-once pools of fixed-category 4096-token blocks; the reader
  cuts any block into windows of any schedule length, so the position is "blocks read". FIM (`fim.py`) at read time
  with Qwen's sentinels, seeded per window (resumable).
* `run_retokenize.sh`: nohup, logs, resumable: stage-1 files -> pool -> verify -> everything else -> verify.
  NOT launched.
* `tests/test_data.py`: 22 tests on tiny Budgie-1-format shards made with Budgie 1's real tokenizer and template.

Files touched: `data/*` (new), `tests/test_data.py` (new), `docs/data.md` (new), `run_retokenize.sh` (new),
`NOTES-data.md` (new). No shared files edited (configuration/modeling/head/README untouched).

## Env switches

`run_retokenize.sh`: `BUDGIE2_DATA_OUT` (default `/home/hugo/dolma_data/budgie2`), `BUDGIE2_DATA_WORKERS` (80),
`BUDGIE2_PYTHON` (`/home/hugo/aienv/bin/python`). No config fields added.

## How to run

```
cd /home/hugo/Budgie2 && ./run_retokenize.sh          # background; log in /home/hugo/dolma_data/budgie2/logs/
```

Then the trainer reads `/home/hugo/dolma_data/budgie2/stages/1` with `budgie2.data.reader.StagePool`.

## Test results

* Full CPU suite in the worktree: see the bottom of this file.
* `tests/test_data.py`: 22 passed (~60-90 s, more under load).
* The worktree's package was confirmed to be the one under test (tests/conftest.py loads the repository root of the
  checkout the tests live in as `budgie2`; a probe test printed `/home/hugo/Budgie2-wt/data/data/pools.py`).

## Benchmarks on real data (2026-12-06, machine shared with 6 other agents, load average 130-190 on 88 cores)

| run | Budgie 1 tokens | wall | rate | ratio new/old | verify |
|---|---|---|---|---|---|
| babylm, 1 file, 1 process (earlier, lighter load) | 155.2M | 369 s | 0.42M tok/s | 0.941 | - |
| fineweb_edu, 24 files, 24 processes | 1.478B | 492 s | 3.03M tok/s total (0.18M tok/s per CPU-second) | 0.987 | 24 files, 1,200 docs: OK |
| sft_pt, 1 file (chats), 1 process | 250.0M | 1,560 s | 0.16M tok/s | 0.973 | 1,000 docs: OK |
| sft_identity + sft_12b (2 files) + sft_safety + sft_agentic_12b, 5 processes | 304.5M | 1,160 s | 0.18-0.26M tok/s per file | 0.97-1.02 | 2,200 docs: OK |

Chats: every document of the five SFT categories was re-rendered in Qwen's template (`kind` chat), except 719 of
sft_pt's 389,060 (0.18%, chat_mapped). Trained tokens: 94-99% of Budgie 1's count (Budgie 1 also trained its <eos>;
Qwen's template is a little shorter). No lossy (invalid UTF-8) documents in any trial.

Output size: 4.02 bytes per new token (fineweb_edu trial: 5.86 GB for 1.459B tokens incl. docs.npy).

Extrapolation (all of it: budgie_mix 131.2B + image_samples 6.5B text + pref 0.56B + eval_long ~38M = ~138B Budgie 1
tokens): CPU cost ~0.16-0.23M tokens per process CPU-second (reviewer re-measurement; 0.42M was babylm, easier text) -> **~2.5-4 h with 80 processes** (44 physical cores) for the whole conversion if
the machine is otherwise idle (the lower bound measured under heavy contention), **~0.55 TB** output
(3.5 TB free on /home). Stage 1's tier 0 (22.8B tokens, 274 files) alone: **~30-40 min** (CPU work ~25 min on 80 processes; the 300-370M-token books / wiki files are the tail), ~90 GB. The longest single
files (Budgie 1 shards of up to ~250M tokens, e.g. sft_pt, finephrase) take 10-35 min each on one process and set the
tail of each tier.

Pool + reader on real data (the fineweb_edu trial, a 1B-token one-category stage): pool built in 0.4 s; the reader
gives 36M tokens/s on one rank (1,024-token windows), far above what training consumes.

## Unverified / risky

* The full conversion has not been run (as instructed). Image_samples and pref trees were converted only in the tests
  (synthetic sample shards), not on real data.
* Stage 1's mix and its 10B length are a proposal (docs/data.md has the reasoning); the user may retune
  `data/stages.py`. The KD phase may end before or after 10B.
* The sample-shard image expansion with Budgie 2 ids (`<|vision_start|>`, `<|image_pad|>` x cols + `<|image_row|>`,
  `<|vision_end|>`) is the packer's job and is not written here.
* A trial run of the previous (cut-off) agent was still writing into the same trial directory as mine and renamed my
  half-written output; retokenize.py now holds `<out>/.retokenize.lock` (a second conversion into the same tree exits).
  Never run two conversions into one tree; verify.py (read-only) can run alongside.
* chat_mapped documents (chats that could not be re-rendered exactly) keep Budgie 1's turn text between Qwen turn
  tokens; they are counted in stats.json `kinds`; if many, the trainer may want to skip or down-weight them.

## What other components must wire up

* **Trainer**: read `stages/<n>/` with `StagePool(dir).read(block, n_blocks, seq_len, rank, world)`; keep `block`
  (blocks read) in checkpoints; `n_blocks * block_size / seq_len` must divide by `world`. Take `seq_len` from
  `pool.seq_len_at(block)` (1024 -> 2048 -> 4096). Ids are **tokenizer ids** (uint32), not the vocab_order
  permutation: the trainer applies `tokenizer/vocab_order.npy` if the model needs frequency order. Mask: 1 = token
  is a loss target (label at that position); document starts are `<|endoftext|>` (140333) for document masking / KDA
  state resets. A masked document's start token may carry mask 1 ("predict the end of the previous answer").
* **KD**: teacher sees the same ids mapped back through `vocab_map.load_maps().teacher_input_ids`; FIM rows already use
  Qwen's sentinels, chats are in Qwen's template.
* **Eval**: `/home/hugo/dolma_data/budgie2/budgie_mix/eval_set.npy` ([704, 4096] uint32, 11 sources x 64, interleaved
  as Budgie 1's) appears after tier 0 is converted.
* **Vision / DPO (later stages)**: sample shards under `image_samples/` and `pref/` keep image_samples.py's format with
  uint32 tokens; the packer expands image segments with Budgie 2's ids and may use `<base>.endloss.npy`.

## Full CPU suite (final, 2026-12-06)

`OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python -m pytest -q tests` in this worktree: **192 passed, 31 skipped** (193 / 31 with the reviewer's added reader-mask test)
(220 s; main's 170 + the 22 data tests). Note: with six agents running pytest at once, a run with default thread
counts oversubscribed the 88 cores (load ~170) and did not finish in 40 min; limit the threads when the machine is shared.
