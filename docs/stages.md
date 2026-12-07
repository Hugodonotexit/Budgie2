# The training stages

Budgie 2's plan is **Budgie 1's staged plan** (hsa-transformers `config.py`), with Budgie 2's depth plan and without the
1M-context phases (user, 2026-12-07). The stage table is code: `train/train_config.py` (`STAGES`: steps, depth, LR,
chaining) over `data/stages.py` (mix and window schedule of every pool), which is built from `data/budgie1_plan.py`
(Budgie 1's tokens per window length and mixes, written by `tools/port_budgie1_plan.py`). `tests/test_stages.py` checks
the tables, the pool layouts, every depth growth and the chaining.

**Ported does not mean runnable.** Budgie 2 has no long-context mode: with today's trainer on three 16 GB V100s the
plan stops inside stage 5 (see "What can run today").

## Overview

| stage | blocks | row lengths | tokens | steps | LR (schedule; the Muon group runs at 5x) | starts from | status | est. days |
|---|---|---|---|---|---|---|---|---|
| 1 | 1, 2 midway | 1k | 3.00B | 31,017 | warm-up to 4e-4, 3.97e-4 at the end | fresh | runnable (launched) | 1.1 |
| 2 | 3 | 1k, 2k | 6.00B | 50,862 | 3.97e-4, then 1e-4, 8e-5 -> 7.82e-5 | 1 | runnable | 4.6 |
| 2b | 3 | 1k, 2k | 6.00B | 50,862 | 7.82e-5 flat | 2 | runnable | 4.6 |
| 3 | 4, 5 midway | 2k | 9.41B | 63,828 | 7.82e-5 -> 6e-5 | 2b | runnable | 10.9 |
| 4 | 6 | 2k, 4k | 9.89B | 67,061 | 6e-5 -> 5.71e-5 | 3 | runnable | 15.9 |
| 5 | 7, 8 midway | 4k - 16k | 9.89B | 67,061 | 5.71e-5 -> 5.41e-5 | 4 | **16k blocked** (from step 51,061) | 20.8 (15.4 runnable) |
| 6 | 9 | 2k - 32k | 7.25B | 62,354 | 5.41e-5 -> 5.20e-5 | 5 | **8k+ blocked** | 19.2 |
| 7 | 10 | 2k - 128k | 3.90B | 18,890 | 5.20e-5 -> 5.08e-5 | 6 | **8k+ blocked** | 11.9 |
| 8 | 10 | 2k - 16k, 128k | 2.65B | 11,730 | 5.08e-5 -> 5e-5 | 7 | **8k+ blocked** | 8.1 |
| 9 (CPT) | 10 | 2k - 256k | 11.31B | 76,718 | cosine 8e-5 -> 5e-5 | 8 | **8k+ blocked** | 34.4 |
| 10 | | | none | | | 9's last 16 checkpoints | averaging, a command | |
| 11 | 10 | 128k - 512k | 1.55B | 2,734 | warm-up to 4e-5, cosine -> 1e-5 | 10 (+ 9's optimizer) | **blocked** | 4.7 |
| 12a (pre-SFT) | 10 | 2k - 512k | 4.49B | 29,301 | warm-up to 2e-5, cosine -> 5e-6 | 11 | **8k+ blocked** | 13.7 |
| 12b (SFT) | 10 | 2k - 512k | 3.18B | 20,775 | warm-up to 1e-5, cosine -> 1e-6 | 12a | **8k+ blocked** | 9.7 |
| 13 (DPO) | 10 | pairs | | | 1e-6 -> 2e-7 | 12b | **no trainer** | |
| 14 (safety) | 10 | 4k, 32k | 0.22B | 1,671 | warm-up to 3e-6, cosine -> 1e-6 | 13 | **32k blocked**; needs 13 | 0.7 |

78.7B tokens in all. The day figures are **extrapolations**, not measurements (see "Time"); for blocked phases they are
what the phase would cost at the same speed if it fitted.

## Running a stage

1. Build its pool (an index into the corpus, written under `/home/hugo/dolma_data/budgie2/stages/<stage>/`). Build the
   pools **in stage order**: each takes only documents no other pool holds, so nothing is read twice across stages.

       python data/pools.py --supply            # demand of every stage against the sources (writes nothing)
       python data/pools.py --stage 2 --dry     # one stage, writes nothing
       python data/pools.py --stage 2

   **Before building stage 5's pool**, decide about long documents ("What Budgie 1 did that is not here", first row):
   a pool cannot be changed under a run that started on it.

2. Launch as stage 1 is launched (docs/training.md), with `BUDGIE2_STAGE`. **Distillation runs in every stage**
   (since 2026-12-08): keep the `stage.kd.*` overrides and alpha stays at `KD_ALPHA_FLOOR` (0.3) from the stage's first step
   to its last, except at steps whose rows are longer than `stage.kd.max_seq_len` (4,096: what the teacher servers read),
   where no teacher is asked. Without `stage.kd.enabled` the stage trains without distillation:

       BUDGIE2_STAGE=2 BUDGIE2_LOCK_WAIT=1 \
       BUDGIE2_TRAIN_OVERRIDES='{"compile": true, "compile_mode": "max-autotune-no-cudagraphs", "model_config": {"engram_offload": true}}' \
       nohup train/run_stage.sh > /dev/null 2>&1 &

   Pass the same `model_config` (`engram_offload`) to every stage, or the Engram tables' moments start from zero (the
   trainer logs it). Any other setting the stage-1 launch ends up with (e.g. a memory budget) applies here too.

**Chaining.** A stage whose output directory (`/home/hugo/ai/budgie2-stage<name>`) has no checkpoint starts from the
newest checkpoint of the stage before it, with that run's optimizer moments, Engram moments and loss scale, as Budgie 1
carried its optimizer state (`init_from: "stage:<name>"`, which means that stage's **default** output directory; a run
that used another one needs `"stage.init_from": "<checkpoint dir>"`). A growth at step 0 then appends the new block
(`stack_zero`: the grown model computes what the old one did) and the LR ramps up over 200 steps. The weight EMA starts
anew in every stage.

**An unfinished stage is refused.** `"stage:<name>"` (as weights or as optimizer source) fails when that stage's newest
checkpoint is short of its last step in the table, because the depth and LR chain would be off (a stage 3 that died
before its midpoint would hand 4 blocks to stage 4). So a stage queued with `BUDGIE2_LOCK_WAIT=1` does not start from a
run that gave up or was stopped. To go on from a short checkpoint on purpose (stage 5 stopping before its 16k phase, or
a stage run with a shortened `stage.phases`): `"stage.init_from_unfinished": true`. A checkpoint directory given by path
is taken as it is.

## Stage by stage

"rows per rank" is for 3 ranks. LR columns do not show the 200-step re-warm after a growth. "est. peak GiB" is
`train/recompute.py`'s estimate per V100 (for a blocked phase: one row with every layer recomputed); the budget is
14.7 GiB (card - 1.1). Mixes are shares of tokens, in percent; the pools' `blocks.npy` fixes them block by block.

### Stage 1

31,017 steps, 3.00B tokens. Blocks: 1, 2 from step 15,750 (midway). Starts from: fresh model (Qwen embedding init).

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 15,750 | 49,152 (16) -> 98,304 (32) | 1.499B | 1 | 0 -> 4e-4 -> 3.984e-4 | 12.6 | 0.38 | runnable |
| 1,024 | 15,267 | 98,304 (32) | 1.501B | 2 | 3.984e-4 -> 3.968e-4 | 11.9 | 0.76 | runnable |

Mix (%) at the start: simplestories 52.8, tinystories 47.2.

Mix (%) at the end: finephrase 94, finemath 3, code_l2 1.5, code_l3 1.5.

Pool `/home/hugo/dolma_data/budgie2/stages/1`: 732,421 blocks, 8 categories: `babylm`, `code_l2`, `code_l3`, `finemath`, `finephrase`, `simplestories`, `simplewiki`, `tinystories`.

### Stage 2

50,862 steps, 6.00B tokens. Blocks: 3. Starts from: `stage:1`, with its optimizer state.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 30,517 | 98,304 (32) | 3.000B | 3 | 3.968e-4 -> 3.897e-4, 1e-4 from step 24,001 | 14.0 | 2.28 | runnable |
| 2,048 | 20,345 | 147,456 (24) | 3.000B | 3 | 1e-4, 8e-5 from step 31,506 -> 7.824e-5 | 14.0 | 2.28 | runnable |

Mix (%) at the start: finephrase 94, finemath 3, code_l2 1.5, code_l3 1.5.

Mix (%) at the end: finephrase 59.4, fineweb_edu 29.7, finemath 4.95, code_l2 2.48, code_l3 2.48, code_web 1.

Pool `/home/hugo/dolma_data/budgie2/stages/2`: 1,464,828 blocks, 6 categories: `code_l2`, `code_l3`, `code_web`, `finemath`, `finephrase`, `fineweb_edu`.

### Stage 2b

50,862 steps, 6.00B tokens. Blocks: 3. Starts from: `stage:2`, with its optimizer state.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 30,517 | 98,304 (32) | 3.000B | 3 | 7.824e-5 -> 7.824e-5 | 14.0 | 2.28 | runnable |
| 2,048 | 20,345 | 147,456 (24) | 3.000B | 3 | 7.824e-5 -> 7.824e-5 | 14.0 | 2.28 | runnable |

Mix (%) at the start: s2b_finephrase 94, s2b_finemath 3, s2b_code_l2 1.5, s2b_code_l3 1.5.

Mix (%) at the end: s2b_finephrase 51.4, s2b_fineweb_edu 29.7, s2b_web_hq 8, s2b_finemath 4.95, s2b_code_l2 2.48, s2b_code_l3 2.48, s2b_code_web 1.

Pool `/home/hugo/dolma_data/budgie2/stages/2b`: 1,464,828 blocks, 7 categories: `s2b_code_l2`, `s2b_code_l3`, `s2b_code_web`, `s2b_finemath`, `s2b_finephrase`, `s2b_fineweb_edu`, `s2b_web_hq`.

### Stage 3

63,828 steps, 9.41B tokens. Blocks: 4, 5 from step 31,914 (midway). Starts from: `stage:2b`, with its optimizer state.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 31,914 | 147,456 (24) | 4.706B | 4 | 7.824e-5 -> 7.583e-5 | 14.0 | 4.78 | runnable |
| 2,048 | 31,914 | 147,456 (24) | 4.706B | 5 | 7.583e-5 -> 6e-5 | 13.9 | 6.13 | runnable |

Mix (%) at the start: finephrase 43.7, fineweb_edu 25.2, sft_pt 10, web_hq 6.8, fim:code_fim 5, finemath 4.21, code_l2 2.1, code_l3 2.1, code_web 0.85.

Mix (%) at the end: fineweb_edu 37.5, finephrase 16.7, web_hq 16.7, sft_pt 10, fim:code_fim 5, cc_math 2.08, code_l2 2.08, code_l3 2.08, finemath 2.08, wiki 2.08, code_web 1.7, books 1.04, cp_books 1.04.

Pool `/home/hugo/dolma_data/budgie2/stages/3`: 2,297,808 blocks, 13 categories: `books`, `cc_math`, `code_l2`, `code_l3`, `code_web`, `cp_books`, `fim:code_fim`, `finemath`, `finephrase`, `fineweb_edu`, `sft_pt`, `web_hq`, `wiki`.

### Stage 4

67,061 steps, 9.89B tokens. Blocks: 6. Starts from: `stage:3`, with its optimizer state.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 1,045 | 147,456 (24) | 0.154B | 6 | 6e-5 -> 5.995e-5 | 13.3 | 0.25 | runnable |
| 4,096 | 66,016 | 147,456 (12) | 9.734B | 6 | 5.995e-5 -> 5.706e-5 | 13.3 | 15.65 | runnable |

Mix (%) at the start: fineweb_edu 37.5, finephrase 16.7, web_hq 16.7, sft_pt 10, fim:code_fim 5, cc_math 2.08, code_l2 2.08, code_l3 2.08, finemath 2.08, wiki 2.08, code_web 1.7, books 1.04, cp_books 1.04.

Mix (%) at the end: fineweb_edu 23.2, finephrase 10.4, web_hq 10.4, sft_pt 10, wiki 7.46, pes2o 7.46, megawika 5.8, fim:code_fim 5, code_l2 3.31, code_l3 3.31, cc_math 2.9, finemath 2.9, code_web 2.12, books 2.07, cp_books 2.07, arxiv 1.66.

Pool `/home/hugo/dolma_data/budgie2/stages/4`: 2,414,196 blocks, 16 categories: `arxiv`, `books`, `cc_math`, `code_l2`, `code_l3`, `code_web`, `cp_books`, `fim:code_fim`, `finemath`, `finephrase`, `fineweb_edu`, `megawika`, `pes2o`, `sft_pt`, `web_hq`, `wiki`.

### Stage 5

67,061 steps, 9.89B tokens. Blocks: 7, 8 from step 33,531 (midway). Starts from: `stage:4`, with its optimizer state.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 4,096 | 1,045 | 147,456 (12) | 0.154B | 7 | 5.706e-5 -> 5.701e-5 | 12.4 | 0.30 | runnable |
| 8,192 | 32,486 | 147,456 (6) | 4.790B | 7 | 5.701e-5 -> 5.558e-5 | 12.4 | 9.24 | runnable |
| 8,192 | 17,530 | 147,456 (6) | 2.585B | 8 | 5.558e-5 -> 5.481e-5 | 13.7 | 5.89 | runnable |
| 16,384 | 16,000 | 147,456 (3) | 2.359B | 8 | 5.481e-5 -> 5.411e-5 | 19.1 | 5.37 | **blocked** (memory) |

Mix (%) at the start: fineweb_edu 23.2, finephrase 10.4, web_hq 10.4, sft_pt 10, pes2o 7.46, wiki 7.46, megawika 5.8, fim:code_fim 5, code_l2 3.31, code_l3 3.31, cc_math 2.9, finemath 2.9, code_web 2.12, books 2.07, cp_books 2.07, arxiv 1.66.

Mix (%) at the end: fineweb_edu 16.6, arxiv 7.71, sft_pt_long 7, wiki 6.63, fineweb_edu_long 6.63, megawika 5.8, fim:code_fim 5, finephrase 4.97, web_hq 4.97, books 4.97, code_l2 4.97, code_l3 4.97, cp_books 4.97, cc_math 3.31, finemath 3.31, pes2o 3.07, sft_pt 3, code_web 2.12.

Pool `/home/hugo/dolma_data/budgie2/stages/5`: 2,414,196 blocks, 18 categories: `arxiv`, `books`, `cc_math`, `code_l2`, `code_l3`, `code_web`, `cp_books`, `fim:code_fim`, `finemath`, `finephrase`, `fineweb_edu`, `fineweb_edu_long`, `megawika`, `pes2o`, `sft_pt`, `sft_pt_long`, `web_hq`, `wiki`.

### Stage 6

62,354 steps, 7.25B tokens. Blocks: 9. Starts from: `stage:5`, with its optimizer state.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 1,995 | 147,456 (24) | 0.294B | 9 | 5.411e-5 -> 5.404e-5 | 13.6 | 0.78 | runnable |
| 4,096 | 1,995 | 147,456 (12) | 0.294B | 9 | 5.404e-5 -> 5.397e-5 | 12.1 | 0.78 | runnable |
| 8,192 | 1,995 | 147,456 (6) | 0.294B | 9 | 5.397e-5 -> 5.39e-5 | 15.1 | 0.78 | **blocked** (memory) |
| 16,384 | 16,906 | 147,456 (3) | 2.493B | 9 | 5.39e-5 -> 5.332e-5 | 20.9 | 6.60 | **blocked** (memory) |
| 32,768 | 39,463 | 98,304 (1) | 3.879B | 9 | 5.332e-5 -> 5.195e-5 | 32.6 | 10.27 | **blocked** (memory) |

Mix (%) at the start: fresh_fineweb_edu 15, sft_pt 10, fresh_finephrase 10, fresh_dclm 8.33, fresh_fineweb_edu_long 8.33, fresh_pes2o 8.33, fresh_books 6.66, fresh_code_l2 6.66, fresh_code_l3 6.66, fresh_finemath 6.66, fresh_wiki 6.66, fim:code_fim 5, fresh_code_web 1.7.

Mix (%) at the end: code_repos 16, books 12.1, fineweb_edu 10.9, cp_books 10.5, sft_pt_long 7, arxiv 6.25, wiki 5.86, fim:code_fim 5, finephrase 4.19, web_hq 4.19, cc_math 3.35, code_l3 3.35, finemath 3.35, sft_pt 3, textbooks 2.51, code_web 1.27, sft_code_agentic 0.737, pes2o 0.452.

Pool `/home/hugo/dolma_data/budgie2/stages/6`: 1,771,188 blocks, 32 categories: `arxiv`, `books`, `cc_math`, `code_l2`, `code_l3`, `code_repos`, `code_web`, `cp_books`, `fim:code_fim`, `finemath`, `finephrase`, `fineweb_edu`, `fineweb_edu_long`, `fresh_books`, `fresh_code_l2`, `fresh_code_l3`, `fresh_code_web`, `fresh_dclm`, `fresh_finemath`, `fresh_finephrase`, `fresh_fineweb_edu`, `fresh_fineweb_edu_long`, `fresh_pes2o`, `fresh_wiki`, `megawika`, `pes2o`, `sft_code_agentic`, `sft_pt`, `sft_pt_long`, `textbooks`, `web_hq`, `wiki`.

### Stage 7

18,890 steps, 3.90B tokens. Blocks: 10. Starts from: `stage:6`, with its optimizer state. Saves every 200 steps.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 1,995 | 147,456 (24) | 0.294B | 10 | 5.195e-5 -> 5.183e-5 | 13.3 | 0.90 | runnable |
| 4,096 | 1,995 | 147,456 (12) | 0.294B | 10 | 5.183e-5 -> 5.171e-5 | 13.3 | 0.90 | runnable |
| 8,192 | 1,995 | 147,456 (6) | 0.294B | 10 | 5.171e-5 -> 5.158e-5 | 16.4 | 0.90 | **blocked** (memory) |
| 16,384 | 1,995 | 147,456 (3) | 0.294B | 10 | 5.158e-5 -> 5.146e-5 | 22.7 | 0.90 | **blocked** (memory) |
| 32,768 | 1,568 | 98,304 (1) | 0.154B | 10 | 5.146e-5 -> 5.136e-5 | 35.2 | 0.47 | **blocked** (memory) |
| 65,536 | 5,592 | 196,608 (1) | 1.099B | 10 | 5.136e-5 -> 5.102e-5 | 60.2 | 3.35 | **blocked** (memory) |
| 131,072 | 3,750 | 393,216 (1) | 1.475B | 10 | 5.102e-5 -> 5.079e-5 | 110.4 | 4.49 | **blocked** (memory) |

Mix (%) at the start: fresh_fineweb_edu 15, sft_pt 10, fresh_finephrase 10, fresh_dclm 8.33, fresh_fineweb_edu_long 8.33, fresh_pes2o 8.33, fresh_books 6.66, fresh_code_l2 6.66, fresh_code_l3 6.66, fresh_finemath 6.66, fresh_wiki 6.66, fim:code_fim 5, fresh_code_web 1.7.

Mix (%) at the end: code_repos 18.2, books 12.4, cp_books 10.5, fineweb_edu 10, sft_pt_long 7, wiki 5.02, fim:code_fim 5, finephrase 4.19, web_hq 4.19, cc_math 4.19, code_l3 4.19, finemath 4.19, sft_pt 3, textbooks 2.51, pes2o 1.67, arxiv 1.67, code_web 1.27, sft_code_agentic 0.837.

Pool `/home/hugo/dolma_data/budgie2/stages/7`: 953,328 blocks, 29 categories: `arxiv`, `books`, `cc_math`, `code_l3`, `code_repos`, `code_web`, `cp_books`, `fim:code_fim`, `finemath`, `finephrase`, `fineweb_edu`, `fresh_books`, `fresh_code_l2`, `fresh_code_l3`, `fresh_code_web`, `fresh_dclm`, `fresh_finemath`, `fresh_finephrase`, `fresh_fineweb_edu`, `fresh_fineweb_edu_long`, `fresh_pes2o`, `fresh_wiki`, `pes2o`, `sft_code_agentic`, `sft_pt`, `sft_pt_long`, `textbooks`, `web_hq`, `wiki`.

### Stage 8

11,730 steps, 2.65B tokens. Blocks: 10. Starts from: `stage:7`, with its optimizer state. Saves every 50 steps.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 1,995 | 147,456 (24) | 0.294B | 10 | 5.079e-5 -> 5.066e-5 | 13.3 | 0.90 | runnable |
| 4,096 | 1,995 | 147,456 (12) | 0.294B | 10 | 5.066e-5 -> 5.052e-5 | 13.3 | 0.90 | runnable |
| 8,192 | 1,995 | 147,456 (6) | 0.294B | 10 | 5.052e-5 -> 5.039e-5 | 16.4 | 0.90 | **blocked** (memory) |
| 16,384 | 1,995 | 147,456 (3) | 0.294B | 10 | 5.039e-5 -> 5.025e-5 | 22.7 | 0.90 | **blocked** (memory) |
| 131,072 | 3,750 | 393,216 (1) | 1.475B | 10 | 5.025e-5 -> 5e-5 | 110.4 | 4.49 | **blocked** (memory) |

Mix (%) at the start: fresh_fineweb_edu 15, sft_pt 10, fresh_finephrase 10, fresh_dclm 8.33, fresh_fineweb_edu_long 8.33, fresh_pes2o 8.33, fresh_books 6.66, fresh_code_l2 6.66, fresh_code_l3 6.66, fresh_finemath 6.66, fresh_wiki 6.66, fim:code_fim 5, fresh_code_web 1.7.

Mix (%) at the end: code_repos 18.2, books 12.4, cp_books 10.5, fineweb_edu 10, sft_pt_long 7, wiki 5.02, fim:code_fim 5, cc_math 4.19, code_l3 4.19, finemath 4.19, finephrase 4.19, web_hq 4.19, sft_pt 3, textbooks 2.51, arxiv 1.67, pes2o 1.67, code_web 1.27, sft_code_agentic 0.837.

Pool `/home/hugo/dolma_data/budgie2/stages/8`: 647,280 blocks, 29 categories: `arxiv`, `books`, `cc_math`, `code_l3`, `code_repos`, `code_web`, `cp_books`, `fim:code_fim`, `finemath`, `finephrase`, `fineweb_edu`, `fresh_books`, `fresh_code_l2`, `fresh_code_l3`, `fresh_code_web`, `fresh_dclm`, `fresh_finemath`, `fresh_finephrase`, `fresh_fineweb_edu`, `fresh_fineweb_edu_long`, `fresh_pes2o`, `fresh_wiki`, `pes2o`, `sft_code_agentic`, `sft_pt`, `sft_pt_long`, `textbooks`, `web_hq`, `wiki`.

### Stage 9

76,718 steps, 11.31B tokens. Blocks: 10. Starts from: `stage:8`, with its optimizer state.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 37,235 | 147,456 (24) | 5.491B | 10 | 8e-5 -> 6.568e-5 | 13.3 | 16.72 | runnable |
| 4,096 | 13,572 | 147,456 (12) | 2.001B | 10 | 6.568e-5 -> 5.768e-5 | 13.3 | 6.10 | runnable |
| 8,192 | 8,873 | 147,456 (6) | 1.308B | 10 | 5.768e-5 -> 5.35e-5 | 16.4 | 3.99 | **blocked** (memory) |
| 16,384 | 7,132 | 147,456 (3) | 1.052B | 10 | 5.35e-5 -> 5.125e-5 | 22.7 | 3.20 | **blocked** (memory) |
| 32,768 | 7,775 | 98,304 (1) | 0.764B | 10 | 5.125e-5 -> 5.027e-5 | 35.2 | 2.33 | **blocked** (memory) |
| 65,536 | 1,299 | 196,608 (1) | 0.255B | 10 | 5.027e-5 -> 5.01e-5 | 60.2 | 0.78 | **blocked** (memory) |
| 131,072 | 554 | 393,216 (1) | 0.218B | 10 | 5.01e-5 -> 5.003e-5 | 110.4 | 0.66 | **blocked** (memory) |
| 262,144 | 278 | 786,432 (1) | 0.219B | 10 | 5.003e-5 -> 5e-5 | 210.6 | 0.67 | **blocked** (memory) |

Mix (%) at the start: fineweb_edu 19.5, pes2o 9.75, fineweb_edu_long 7.8, wiki 7.8, megawika 6.83, books 5.85, code_l2 5.85, code_l3 5.85, cp_books 5.85, finephrase 5.85, web_hq 5.85, cc_math 3.9, finemath 3.9, arxiv 2.93, code_web 2.5.

Mix (%) at the end: sft 33.6, fim:code_repos 20, code_repos 9.82, books 6.68, cp_books 5.65, fineweb_edu 5.43, wiki 2.71, cc_math 2.26, code_l3 2.26, finemath 2.26, finephrase 2.26, web_hq 2.26, sft_guard 1.4, textbooks 1.36, arxiv 0.904, code_web 0.689, sft_code_agentic 0.452.

Pool `/home/hugo/dolma_data/budgie2/stages/9`: 2,760,744 blocks, 23 categories: `arxiv`, `books`, `cc_math`, `code_l2`, `code_l3`, `code_repos`, `code_web`, `cp_books`, `fim:code_l2`, `fim:code_l3`, `fim:code_repos`, `finemath`, `finephrase`, `fineweb_edu`, `fineweb_edu_long`, `megawika`, `pes2o`, `sft`, `sft_code_agentic`, `sft_guard`, `textbooks`, `web_hq`, `wiki`.

### Stage 11

2,734 steps, 1.55B tokens. Blocks: 10. Starts from: `stage:10`, optimizer state from `stage:9`. Saves every 25 steps and
keeps 30 checkpoints (5 with optimizer state), about 200 GiB (estimate).

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 131,072 | 1,907 | 393,216 (1) | 0.750B | 10 | warm-up to 3.999e-5, -> 2.551e-5 | 110.4 | 2.28 | **blocked** (memory) |
| 262,144 | 636 | 786,432 (1) | 0.500B | 10 | 2.551e-5 -> 1.262e-5 | 210.6 | 1.52 | **blocked** (memory) |
| 524,288 | 191 | 1,572,864 (1) | 0.300B | 10 | 1.262e-5 -> 1e-5 | 411.1 | 0.92 | **blocked** (memory) |

Mix (%) at the start: books 28, code_repos 21.5, fineweb_edu_hq 12.9, sft 11.9, finemath_hq 7.92, fim:code_l3 5.94, code_l3 4.95, textbooks 2.97, fim:code_repos 1.98, code_web 1, sft_code_agentic 0.99.

Mix (%) at the end: books 28.3, code_repos 24.1, fineweb_edu_hq 11.9, sft 10.9, finemath_hq 6.93, code_l3 3.96, fim:code_l3 2.97, fim:code_repos 2.97, synth_512k 2.97, textbooks 2.97, sft_code_agentic 1.11, code_web 1.

Pool `/home/hugo/dolma_data/budgie2/stages/11`: 378,528 blocks, 13 categories: `books`, `code_l3`, `code_repos`, `code_web`, `fim:code_l3`, `fim:code_repos`, `finemath_hq`, `fineweb_edu_hq`, `sft`, `sft_code_agentic`, `synth_256k`, `synth_512k`, `textbooks`.

### Stage 12a

29,301 steps, 4.49B tokens. Blocks: 10. Starts from: `stage:11`, with its optimizer state. Saves every 250 steps.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 6,781 | 147,456 (24) | 1.000B | 10 | warm-up to 2e-5, -> 1.823e-5 | 13.3 | 3.05 | runnable |
| 4,096 | 5,934 | 147,456 (12) | 0.875B | 10 | 1.823e-5 -> 1.441e-5 | 13.3 | 2.67 | runnable |
| 8,192 | 4,238 | 147,456 (6) | 0.625B | 10 | 1.441e-5 -> 1.116e-5 | 16.4 | 1.90 | **blocked** (memory) |
| 16,384 | 3,391 | 147,456 (3) | 0.500B | 10 | 1.116e-5 -> 8.772e-6 | 22.7 | 1.52 | **blocked** (memory) |
| 32,768 | 6,073 | 98,304 (1) | 0.597B | 10 | 8.772e-6 -> 6.355e-6 | 35.2 | 1.82 | **blocked** (memory) |
| 65,536 | 2,016 | 196,608 (1) | 0.396B | 10 | 6.355e-6 -> 5.409e-6 | 60.2 | 1.21 | **blocked** (memory) |
| 131,072 | 605 | 393,216 (1) | 0.238B | 10 | 5.409e-6 -> 5.111e-6 | 110.4 | 0.72 | **blocked** (memory) |
| 262,144 | 202 | 786,432 (1) | 0.159B | 10 | 5.111e-6 -> 5.019e-6 | 210.6 | 0.48 | **blocked** (memory) |
| 524,288 | 61 | 1,572,864 (1) | 0.096B | 10 | 5.019e-6 -> 5e-6 | 411.1 | 0.29 | **blocked** (memory) |

Mix (%) at the start: sft 33.6, fineweb_edu 11.4, pes2o 5.7, fineweb_edu_long 4.56, wiki 4.56, megawika 3.99, books 3.42, code_l2 3.42, code_l3 3.42, cp_books 3.42, finephrase 3.42, web_hq 3.42, fim:code_l2 3.25, fim:code_l3 3.25, cc_math 2.28, finemath 2.28, arxiv 1.71, code_web 1.46, sft_guard 1.4.

Mix (%) at the end: sft 40.2, books 17.6, code_repos 12.6, sft_agentic_12a 8.27, synth12_512k 6.22, fineweb_edu_hq 3.91, fim:code_l3 2.77, finemath_hq 2.41, sft_guard 2.02, textbooks 1.74, code_l3 1.5, sft_code_agentic 0.58, code_web 0.249.

Pool `/home/hugo/dolma_data/budgie2/stages/12a`: 1,095,192 blocks, 31 categories: `arxiv`, `books`, `cc_math`, `code_l2`, `code_l3`, `code_repos`, `code_web`, `cp_books`, `fim:code_l2`, `fim:code_l3`, `fim:code_repos`, `finemath`, `finemath_hq`, `finephrase`, `fineweb_edu`, `fineweb_edu_hq`, `fineweb_edu_long`, `megawika`, `pes2o`, `sft`, `sft_agentic_12a`, `sft_code_agentic`, `sft_guard`, `synth12_128k`, `synth12_256k`, `synth12_32k`, `synth12_512k`, `synth12_64k`, `textbooks`, `web_hq`, `wiki`.

### Stage 12b

20,775 steps, 3.18B tokens. Blocks: 10. Starts from: `stage:12a`, with its optimizer state. Saves every 250 steps.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 5,934 | 147,456 (24) | 0.875B | 10 | warm-up to 1e-5, -> 8.419e-6 | 13.3 | 2.67 | runnable |
| 4,096 | 3,560 | 147,456 (12) | 0.525B | 10 | 8.419e-6 -> 6.341e-6 | 13.3 | 1.60 | runnable |
| 8,192 | 2,543 | 147,456 (6) | 0.375B | 10 | 6.341e-6 -> 4.685e-6 | 16.4 | 1.14 | **blocked** (memory) |
| 16,384 | 2,035 | 147,456 (3) | 0.300B | 10 | 4.685e-6 -> 3.449e-6 | 22.7 | 0.91 | **blocked** (memory) |
| 32,768 | 4,551 | 98,304 (1) | 0.447B | 10 | 3.449e-6 -> 1.878e-6 | 35.2 | 1.36 | **blocked** (memory) |
| 65,536 | 1,508 | 196,608 (1) | 0.296B | 10 | 1.878e-6 -> 1.264e-6 | 60.2 | 0.90 | **blocked** (memory) |
| 131,072 | 452 | 393,216 (1) | 0.178B | 10 | 1.264e-6 -> 1.07e-6 | 110.4 | 0.54 | **blocked** (memory) |
| 262,144 | 150 | 786,432 (1) | 0.118B | 10 | 1.07e-6 -> 1.011e-6 | 210.6 | 0.36 | **blocked** (memory) |
| 524,288 | 42 | 1,572,864 (1) | 0.066B | 10 | 1.011e-6 -> 1e-6 | 411.1 | 0.20 | **blocked** (memory) |

Mix (%) at the start: sft 56, fineweb_edu 7.02, pes2o 3.51, fineweb_edu_long 2.81, wiki 2.81, megawika 2.46, sft_guard 2.4, books 2.11, code_l2 2.11, code_l3 2.11, cp_books 2.11, finephrase 2.11, web_hq 2.11, fim:code_l2 2, fim:code_l3 2, sft_12b 1.55, cc_math 1.4, finemath 1.4, arxiv 1.05, code_web 0.9.

Mix (%) at the end: sft 44.2, books 16.9, code_repos 12.1, synth12_512k 9.08, sft_agentic_12b 6.86, sft_guard 2.17, fineweb_edu_hq 1.95, textbooks 1.67, fim:code_l3 1.38, finemath_hq 1.2, sft_12b 1.06, code_l3 0.75, sft_code_agentic 0.557, code_web 0.124.

Pool `/home/hugo/dolma_data/budgie2/stages/12b`: 776,520 blocks, 32 categories: `arxiv`, `books`, `cc_math`, `code_l2`, `code_l3`, `code_repos`, `code_web`, `cp_books`, `fim:code_l2`, `fim:code_l3`, `fim:code_repos`, `finemath`, `finemath_hq`, `finephrase`, `fineweb_edu`, `fineweb_edu_hq`, `fineweb_edu_long`, `megawika`, `pes2o`, `sft`, `sft_12b`, `sft_agentic_12b`, `sft_code_agentic`, `sft_guard`, `synth12_128k`, `synth12_256k`, `synth12_32k`, `synth12_512k`, `synth12_64k`, `textbooks`, `web_hq`, `wiki`.

### Stage 14

1,671 steps, 0.22B tokens. Blocks: 10. Starts from: `stage:13`, with its optimizer state. Saves every 100 steps.

| length | steps | tokens/step (rows per rank) | tokens | blocks | LR (schedule) | est. peak GiB | est. days | status |
|---|---|---|---|---|---|---|---|---|
| 4,096 | 1,215 | 147,456 (12) | 0.179B | 10 | warm-up to 2.996e-6, -> 1.198e-6 | 13.3 | 0.55 | runnable (needs stage 13 or the override below) |
| 32,768 | 456 | 98,304 (1) | 0.045B | 10 | 1.198e-6 -> 1e-6 | 35.2 | 0.14 | **blocked** (memory) |

Mix (%) at the start: sft_synth 32.3, sft_safety 20, sft_guard 7.2, fineweb_edu 7.02, pes2o 3.51, fineweb_edu_long 2.81, wiki 2.81, megawika 2.46, books 2.11, code_l2 2.11, code_l3 2.11, cp_books 2.11, finephrase 2.11, web_hq 2.11, fim:code_l2 2, fim:code_l3 2, cc_math 1.4, finemath 1.4, arxiv 1.05, code_web 0.9, sft_identity 0.5.

Mix (%) at the end: sft_synth 32.3, sft_safety 20, code_repos 7.7, sft_guard 7.2, books 5.89, cp_books 4.43, fineweb_edu 4.26, fim:code_repos 4, wiki 2.13, cc_math 1.77, code_l3 1.77, finemath 1.77, finephrase 1.77, web_hq 1.77, textbooks 1.06, arxiv 0.709, code_web 0.54, sft_identity 0.5, sft_code_agentic 0.355, pes2o 0.0638.

Pool `/home/hugo/dolma_data/budgie2/stages/14`: 54,684 blocks, 25 categories: `arxiv`, `books`, `cc_math`, `code_l2`, `code_l3`, `code_repos`, `code_web`, `cp_books`, `fim:code_l2`, `fim:code_l3`, `fim:code_repos`, `finemath`, `finephrase`, `fineweb_edu`, `fineweb_edu_long`, `megawika`, `pes2o`, `sft_code_agentic`, `sft_guard`, `sft_identity`, `sft_safety`, `sft_synth`, `textbooks`, `web_hq`, `wiki`.

## Stage 10: averaging (no training)

Stage 9 keeps its newest **16** checkpoints (`Stage.keep_checkpoints`; every other stage keeps 10; the newest 5 of them
keep their optimizer state), written every 250 steps as in Budgie 1 (`Stage.save_interval`), so they span the last
~3,700 steps: the end of the 32k phase through 256k, about 0.85B tokens (Budgie 1's spanned its last 0.6B). Their mean is stage 11's start:

    python train/average.py last /home/hugo/ai/budgie2-stage9 --n 16 --out /home/hugo/ai/budgie2-stage10

Stage 11 loads that directory (weights only) and takes optimizer state and loss scale from stage 9's last checkpoint
(`init_optimizer_from: "stage:9"`, which is refused if stage 9 has not finished; `average.py` itself does not check). Disk for the 16: about 140 GiB (estimate: 5 full checkpoints at the 18 GiB measured
for 10 blocks, 11 weights-only ones at ~4.4 GiB). Budgie 1 also swept n = 1, 2, 4, 8, 16 on part of the eval set before
choosing; `average.py` writes averages but has no sweep or evaluation, so 16 is taken as the user said. If the extra
checkpoints of a SIGTERM stop fall among the last 16, they take part.

## Stage 13 (DPO) and images: not runnable

* **Stage 13** (Budgie 1: one epoch of length-normalised DPO with a 0.2 NLL anchor on seven preference sets, `train_dpo.py`):
  Budgie 2 has no DPO trainer, so there is no entry for it. The preference data is converted (`/home/hugo/dolma_data/budgie2/pref/`).
  Stage 14's `init_from` is `"stage:13"` and fails with that reason; to go on without DPO:
  `BUDGIE2_TRAIN_OVERRIDES` with `"stage.init_from": "stage:12b"`.
* **Images.** Budgie 1 planned image input from stage 9 on (9a: projector alignment; image shares in 9, 11, 12a, 12b, 14;
  image preference pairs in 13). Budgie 2's trainer has no image path. The tables are Budgie 1's **with image input off**:
  the phases keep their tokens (including what had been added for images and for AgentNet) and read them as the text mix.
  Stage 9a is not in the table at all.

## What Budgie 1 did that is not here

| Budgie 1 | Budgie 2 |
|---|---|
| long categories: every window drawn **inside one document** at least that long, **from stage 5 on, at every length** (stage 5: `fineweb_edu_long`, `books`, `cp_books`, `pes2o`, `arxiv`, `megawika`; later stages also `code_repos`, `textbooks`, in varying sets) | pools read runs of consecutive documents, so a window may hold several. This already affects stage 5's runnable 4k and 8k phases and the early phases of 6 - 9: decide before building the stage 5 pool (long-document pools, or accept it) |
| `synth_256k` / `synth_512k` / `synth12_*`: each window one built retrieval task | read as a stream: windows are not aligned to the tasks, which cuts them. Needed with the above |
| long-context mode (chunked layers, activation offload) and data-parallel rows up to 1M | none (see below); 1M removed by the user |
| scalable-softmax logit scale on the global layers (stage 11 on) | no such layers in Budgie 2; left out |
| LH-Muon with its slow momentum | NorMuon + AdamW (docs/training.md) |
| growth freeze (only the new block trains for 1,000 - 9,000 steps) | not copied: `stack_zero` growth preserves the function, as in stage 1. The trainer has it (`stage.growth_freeze_steps`) |
| LR re-warm of 100 steps after a growth | 200 (user) |
| long eval lines, position buckets, per-length evals | one eval at 2,048 tokens |
| eval intervals of 100 - 250 steps in the long stages | the trainer's 500 |
| save every 200 (stage 7), 50 (8), 250 (9, 12a, 12b), 25 keeping 30 (11), 100 (14) steps | the same numbers of Budgie 2 steps (`Stage.save_interval`, `keep_checkpoints`); the other stages save every 500 and keep 10 |
| stage 15 (RL; a plan document only, not in config.py) | not ported |

## What can run today

Memory is `train/recompute.py`'s model: per-token constants fitted at up to 4,096 tokens, so everything longer is an
**extrapolation**, and a generous one (CSA and HCA keep more entries as rows grow; nothing above 4,096 has been run).
The estimates assume Engram tables in host memory.

| blocks | longest row that fits 14.7 GiB (of the planned lengths) | next length, estimated peak |
|---|---|---|
| 1 - 2 | 32k | 64k: 21 - 26 GiB |
| 3 - 5 | 16k | 32k: 17 - 22 GiB |
| 6 - 8 | 8k | 16k: 16 - 19 GiB |
| 9 | 4k | 8k: 15.1 GiB |
| 10 | 4k | 8k: 16.4 GiB, 16k: 23, 32k: 35, 64k: 60, 128k: 110, 256k: 211, 512k: 411 GiB |

So **stages 1 - 4 can run end to end; stage 5 runs to step 51,061 and cannot do its 16k phase**; stages 6 - 9, 12a and
12b run only up to their 4k phase (stages 6 - 8 only the first 3,990 steps), stage 11 not at all, stage 14 its 4k phase.
At a shape that does not fit, the planner raises `MemoryError`; `run_stage.sh` retries and gives up. Because each stage
starts from the one before, the chain past stage 5 needs one of: the missing long-context support, or a decision to cut
the long phases (an override of `stage.phases` and its pool, which changes the plan). Either way a stage that stopped
short is taken only with `"stage.init_from_unfinished": true` on the stage after it.

What would be needed:

* **8k at 9 - 10 blocks** (0.4 - 1.7 GiB over): less static memory (gradients or weights sharded as well as the optimizer:
  ZeRO-2 / 3 or tensor parallel), or checkpointing groups of layers. The 15.0 GiB budget does not reach it either.
* **16k - 32k**: weights and activations split across cards, and fewer kept residuals (below).
* **64k - 512k**: one row has to be split inside the layers (sequence / context parallelism, or chunked layers with the
  KDA state carried from chunk to chunk), and checkpointing nested over groups of layers: with every layer checkpointed on
  its own, the kept fp32 residuals alone are about 5.5 KiB per token per layer, 69 GiB at 128k and 10 blocks.

**Intended route (user, 2026-12-07):** a fourth V100 and **tensor parallel** for the long lengths. Not implemented.
Tensor parallel divides weights and the head / FFN tensors by the number of cards; by itself it does not divide the
residual stream kept per layer, so the longest phases will also need one of the points above. The step tables are built
for 3 ranks (`data/stages.py` `RANKS`): with 4, 147,456 tokens are not whole 8k rows, so the tables (and with them the
pools of the later stages) must be re-derived before those pools are built.

## Time

Extrapolated from the measured speeds on the three V100s without distillation (docs/training.md): 4 blocks x 1k 11.4k
tokens/s, 7 x 2k 6.0k, 10 x 4k 3.8k, taken as inversely proportional to depth (linear in blocks x tokens/s between the
measurements; below 4 blocks as at 4, which flatters 1 - 2 blocks). Longer rows cost more per token (CSA, HCA), so the
long phases are optimistic; evaluation, checkpoints, restarts and compile time are not counted.

* Stages 1 - 4: about **37 days**. Up to stage 5's last runnable step: about **52 days**.
* The whole plan as listed: about **160 days** of three-V100 time, most of it in phases that cannot run yet.
* Stage 1: about 1.1 days if the student is the limit. With distillation at `row_fraction` 0.5 until step 10,000 and
  teachers scoring ~5.8k tokens/s in total (docs/distillation.md), it would be teacher-bound there: about 1.8 days.

## Data: supply for all stages together

Budgie 1 built every pool jointly so that no token was read twice across stages. `data/pools.py` gets the same by
excluding every other pool's documents, so pools built in stage order are disjoint; where a source is too small the
last stage runs short. `python data/pools.py --supply` (2026-12-07, held-out tails and blocklisted documents excluded):

| source | holds | all stages read | short |
|---|---|---|---|
| babylm | 0.145B | 0.148B | 3.2M tokens (2.2%), stage 1: its pool is built with that repeat |
| sft_synth | 52.07M | 72.35M | 20.3M, stage 14: read ~1.39 times (`repeat_ok`; "Where the port had to decide") |
| sft_identity | 0.33M | 1.13M | by design (templated identity chats, read ~3.4 times; `repeat_ok`) |

Everything else holds enough; the tightest are `sft_12b`, `sft_agentic_12a` / `12b` (98% read, one stage each),
`simplestories` and `sft_guard` (91%), `tinystories` (90%), `sft_safety` (89%), `arxiv` and `s2b_fineweb_edu` (88%). All categories of all stages exist in
`budgie2/budgie_mix/manifest.json`.

## Where the port had to decide

Budgie 1 did not map one to one onto Budgie 2 here:

* **Tokens per step.** 98,304 at 1k, 147,456 from 2k to 16k, 98,304 at 32k (one row per rank: 147,456 is not whole 32k
  rows), 3 x length from 64k on. No batch ramp after stage 1 (its 49k start is for a fresh model). Each length's tokens
  are Budgie 1's to the nearest step.
* **Stage 2's LR** is what Budgie 1 *ran*, not its final config's bookkeeping: stage 1's cosine until 2.36B tokens in
  (step 24,000 here), 1e-4 until 3.15B, then 8e-5 -> 7.824e-5. Those two drops were made by hand when Budgie 1's eval
  stalled; Budgie 2's may stall elsewhere (`"stage.lr"` overrides them). **Stage 3's** is its re-aimed lines
  (differences under 0.5% around Budgie 1's step 25,000 left out).
* **Token budgets** are Budgie 1's final ones, including the 1.9B "repeat make-up" added to stages 4 - 8 (Budgie 1 had
  re-read data; Budgie 2 does not) and the FIM / SFT lengthening of stages 3 - 8.
* **1M removal.** The 1M phases and their tokens are dropped. The remaining phases keep Budgie 1's mixes exactly (so
  12a / 12b's SFT ramps stop just short of 65% / 80%); the LR cosines of 11, 12a and 12b are re-spanned over the shorter
  stage so they still end on Budgie 1's final LR.
* **Warm-ups** of 11, 12a, 12b and 14 keep Budgie 1's length in tokens (100 / 300 / 100 / 50 steps of 131,072).
* **Stage 14** has Budgie 1's pooled budget, 0.224B (0.179B at 4k, 0.045B at 32k). Budgie 1 sized it by reading
  `sft_synth` **once** at 23.3% of the tokens, with image input on. Here the image shares are text, as in stages 9 - 12b,
  so the image chat's share is general SFT again: `sft_synth` is 32.3% and is read ~1.39 times. The budget (the user's
  "same as Budgie 1") and reading it once cannot both hold without changing Budgie 1's mix. The other choice is a
  0.162B stage that reads it once. **Open for the user**; nothing is built, and stage 14 is far off.
* **YaRN** x8 over 128k as Budgie 1, from stage 8's first 128k step (`Stage.rope_from_step`) and in every later stage.
  Budgie 2's context is 512k, which x4 over 128k would already cover, and the first design had x8 from 64k
  (design.md); the factor and base are one dictionary (`train_config.ROPE_1M`).
* **Pools** keep 4,096-token blocks in every stage; a longer window is several consecutive blocks of one category, so the
  short phases keep a fine mix.
* **Save intervals** are Budgie 1's step numbers. A Budgie 2 step holds more tokens than Budgie 1's one-card step at
  long lengths, so a checkpoint there covers more data. Stage 9's 250 makes the 16 averaged checkpoints the stage's end.
