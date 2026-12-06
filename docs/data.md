# Training data

Budgie 2's data is Budgie 1's tokenized corpus (`/home/hugo/dolma_data`, filtered and deduplicated, the only copy),
**detokenized and retokenized** with Budgie 2's tokenizer (`tokenizer/`, docs/tokenizer.md). Budgie 1's tokenizer is
byte-level with no normalizer, so its ids decode to the exact original bytes; nothing has to be downloaded or filtered
again. The code is in `data/` (no torch import, so its worker processes stay small):

| module | what it does |
|---|---|
| `data/budgie1.py` | Budgie 1's format: special ids, the bytes of every token, document bounds, held-out tail |
| `data/encoding.py` | Budgie 2's encoder with a fixed policy for special-token text; per-character mask -> per-token mask |
| `data/chat.py` | Budgie 1 chats parsed back into messages and rendered in Qwen3.5's chat template |
| `data/convert.py` | one Budgie 1 document (ids + mask) -> one Budgie 2 document |
| `data/retokenize.py` | the whole conversion (script): every tree Budgie 1's trainer reads, prioritised, parallel, resumable |
| `data/verify.py` | (script) samples converted documents and checks them against the originals, independently of the converter |
| `data/stages.py` | the data-driven stage table: mix, length, window-length schedule (script: prints demand vs supply) |
| `data/pools.py` | (script) read-once block pools of a stage over the converted tree |
| `data/reader.py` | `StagePool`: reads a pool's blocks in order, cut into windows of any length of the schedule |
| `data/fim.py` | fill-in-the-middle at read time with Qwen's sentinels |

Budgie 1's data is never written: `retokenize.check_out` refuses any output inside `/home/hugo/dolma_data` other than
`/home/hugo/dolma_data/budgie2/`.

## Output layout

`/home/hugo/dolma_data/budgie2/` mirrors Budgie 1's layout, ids as **uint32** (Budgie 2 ids reach 140,374):

| path | content |
|---|---|
| `budgie_data/<cat>/<cat>_<nnnn>.bin` | flat token stream; every document starts with `<\|endoftext\|>` (140333) |
| `....bin.docs.npy` | int64 `[n_docs, 2]` (start, end) token offsets: the same documents as Budgie 1's file, in order |
| `<cat>_<nnnn>.mask` | uint8 per token, 1 = loss target (only where Budgie 1 had a mask: `sft*`, `synth*`, `sft_pt*`) |
| `....bin.done.json` | done marker + per-file stats (written last) |
| `budgie_mix/manifest.json` | Budgie 1's schema (`tokenizer_dir`, `vocab_size` 140375, `dtype` "uint32", `categories`), plus per file `docs`, `holdout_start`, `old_path`, `old_tokens`, per category `complete`, `files_total`, `stats` |
| `budgie_mix/eval_set.npy` | `[704, 4096]` uint32: 64 windows of each of Budgie 1's 11 eval sources, re-cut from the new held-out tails (`.windows.json` says where each window is) |
| `budgie_mix/long_blocklist.json` | Budgie 1's long-eval blocklist with new paths and offsets |
| `budgie_mix/eval_long/` | the never-trained long eval files |
| `image_samples/<cat>/`, `pref/<cat>/` | image_samples.py's sample format (`.tokens` uint32, `.mask`, `.segs.npy`, `.samples.npy`, ...) plus `.endloss.npy` |
| `stats.json` | per category: documents, Budgie 1 tokens, Budgie 2 tokens, ratio, trained tokens, kinds of conversion |
| `stages/<stage>/` | stage pools (pools.py) |

## Conversion rules

**Document by document.** A Budgie 1 document is `<bos> text <eos>` (a document runs from one `<bos>` to the next). Its
body's bytes are decoded and re-encoded on their own; text is never encoded across a document boundary. `<bos>` becomes
`<|endoftext|>` (Budgie 2's document start); `<eos>` is **dropped**, since the next document's `<|endoftext|>` ends it.
The document count of every file is unchanged, and `docs.npy` is recomputed for the new offsets. Budgie 2's tokenizer
NFC-normalizes, so the new text is `NFC(old text)`; bytes that are not valid UTF-8 (rare: a document cut inside a
character) become one U+FFFD each and the document is counted as `lossy_docs`.

**Special-token text.** Text that spells a special token stays text, except the six tokens Budgie 1 itself matched in
raw text and Qwen spells the same (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
`</tool_response>`), which become their special ids again. So text never produces a document start, a chat turn, an
image or a FIM id: those are written only where the conversion puts them.

**Loss masks (the ANY rule).** A Budgie 1 per-token mask becomes a per-character mask (each character takes the mask
of the token holding its first byte; Budgie 1 tokens never split a character in valid text), then a per-token mask:
**a new token takes loss iff any character it covers took loss.** A token that straddles a trained / untrained boundary
is therefore trained: every byte Budgie 1 trained on is still predicted (an answer never loses its first or last bytes),
at the price of a few untrained bytes predicted with it. In re-rendered chats turn boundaries fall between tokens
(`<|im_start|>assistant\n` / `<|im_end|>` are separate tokens and newlines), so the rule only decides anything inside
masked plain text (image task lines, odd samples). `tests/test_data.py::test_token_mask_any_rule` and
`verify.any_rule_problems` check it both ways.

**Document-start mask.** In Budgie 1 the `<eos>` of a masked document carried a mask bit ("the end of this answer is
trained"). It is moved onto the **next** document's `<|endoftext|>` in the same stream file, which is the token that
now ends the document. Sample shards (images, pref) are packed in random order, so there the start's mask is 0 and each
sample's old `<eos>` mask goes to `<base>.endloss.npy` for a packer that wants it.

**Chats.** A masked document with Budgie 1 turn tokens (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, think
and tool tokens) is parsed back into messages (`chat.parse_budgie1`), accepted only if Budgie 1's template renders the
messages back to the exact text, and rendered in **Qwen3.5's template** (`chat.render_qwen`, identical to
`tokenizer/chat_template.jinja`, which the tests and verify.py render with jinja2). Tool calls become Qwen's
`<function=...><parameter=...>` XML, the tools block Qwen's. The assistant turns Budgie 1 trained (whole turns) stay
trained, from after `<|im_start|>assistant\n` up to and with `<|im_end|>`, as Budgie 1 trained from after
`<|assistant|>\n` through `<|end|>`. A chat that cannot be re-rendered exactly (does not parse, a mask that is not
whole assistant turns, a system message in the middle, ...) falls back to **chat_mapped**: each turn token is replaced
in place (`<|user|>` -> `<|im_start|>user`, `<|end|>` -> `<|im_end|>`, ...), the text between them is kept, and the
mask goes through the characters (each turn token's mask onto the tokens that replace it). `stats.json` counts the
kinds (`plain`, `chat`, `chat_mapped`).

**FIM.** Budgie 1 stored FIM data (`code_fim`) as plain code and rearranged it at draw time; so does Budgie 2
(`data/fim.py`), with Qwen's `<|fim_prefix|>` / `<|fim_suffix|>` / `<|fim_middle|>` (PSM, or SPM at `fim_spm_rate`),
so a Qwen teacher reads FIM rows in its own format. A Budgie 1 FIM sentinel that appears inside stored text stays text.

**Images.** Sample shards keep their image segments unchanged (`segs.npy` kind 1 rows: the image and its size); the
image tokens are expanded at packing time, so the Budgie 2 packer writes Budgie 2's ids (`<|vision_start|>`,
`<|image_pad|>`, `<|image_row|>`, `<|vision_end|>`) there. Text segments are converted like chats.

**Held-out tails.** Budgie 1 never trained on the last 1% of a shard and cut its eval windows from there. Each new
file records `holdout_start`, the new offset of that boundary (exact for plain documents; the start of the document for
a chat). Pools never read past it; the eval set is cut after it.

## Priority order and resumability

Jobs are files. They run in priority order so training can start before the rest is converted:

0. the files stage 1's pool needs (`stages.first_files`: evenly spaced files of every stage-1 source holding 2x what
   stage 1 reads from it, plus Budgie 1's eval sources): **22.8B Budgie 1 tokens**, 274 files;
1. the other files of those categories;
2. every other text category;
3. eval_long, image samples, pref.

Largest first within a tier. Every output is written as `*.partial` and renamed; a file is done when its
`.done.json` exists (written last); a rerun skips done files. `finalize` (after every run) rewrites the manifests over
whatever is done; a category with only some files converted is marked `"complete": false` and lists only those.

```
./run_retokenize.sh                                   # all of it, nohup, log in /home/hugo/dolma_data/budgie2/logs/
tail -f /home/hugo/dolma_data/budgie2/logs/retokenize_*.log
```

The script runs, one after the other: (1) `retokenize.py --stage 1` (tier 0, then finalize), (2) `pools.py --stage 1`
(skipped if the pool exists), (3) `verify.py` over stage 1's sources, (4) `retokenize.py` (everything else),
(5) `verify.py` over everything. Rerun it after a stop or crash: done files are skipped. Environment:
`BUDGIE2_DATA_OUT` (default `/home/hugo/dolma_data/budgie2`), `BUDGIE2_DATA_WORKERS` (80), `BUDGIE2_PYTHON`.

Single steps:

```
python data/retokenize.py --stage 1                    # tier 0 only, then finalize
python data/retokenize.py                              # everything
python data/retokenize.py --trees text --categories babylm --out /tmp/x --workers 8     # a trial
python data/retokenize.py --finalize-only
python data/verify.py --categories babylm --docs 200   # sampled documents vs Budgie 1, plus whole-file scans
python data/stages.py --stage 1 --manifest /home/hugo/dolma_data/budgie_mix/manifest.json
python data/pools.py --stage 1 --dry                   # demand vs supply, writes nothing
python data/pools.py --stage 1
```

## Throughput and size (measured 2026-12-06)

See NOTES-data.md for the raw numbers. Measured on a machine loaded by other jobs (load average
130-190 on 88 cores): plain text ~0.18-0.42M Budgie 1 tokens per process-second (fineweb_edu, 24 processes: 1.48B
tokens in 8.2 min, 3.0M tokens/s), chats ~0.16-0.26M (sft_pt, sft_safety, sft_agentic_12b). Budgie 2 needs 0.94-1.02x
as many tokens as Budgie 1 (babylm 0.941, fineweb_edu 0.987, chats 0.97-1.02). Output is ~4.02 bytes per token (uint32
plus docs.npy, masks where there are any), so the whole ~138B-token conversion (budgie_mix 131B, image and pref text
6.9B) is **~0.55 TB** and takes **~2.5-4 h with 80 processes** (reviewer re-measurement: 0.16-0.23M tokens per process CPU-second on fineweb_edu, finephrase, code_l3, books; the machine has 44 physical cores, so 80 processes are not 80 cores); stage 1's tier 0
(22.8B tokens) ~30-40 min and ~90 GB: the total CPU work is ~25 min on 80 processes, but the largest tier-0 files (books and
wiki shards of 300-370M tokens) take 25-35 min each on one process and set the tail. Files are the unit of parallelism.

## Stage 1 (proposal, retune in `data/stages.py`)

User decisions (2026-12-06): train cheaply, on the **best** part of Budgie 1's corpus, starting with short windows.
Stage 1 is **10B tokens** in blocks of 4,096 tokens, read as windows of **1,024 for the first 2B tokens, 2,048 to 5B,
4,096 to the end**, one mix throughout:

| category | share | tokens | sources hold (Budgie 1) | read |
|---|---|---|---|---|
| finephrase (FineWeb-Edu rephrased) | 22% | 2.20B | 22.9B | 0.10 |
| fineweb_edu | 16% | 1.60B | 15.9B | 0.10 |
| web_hq (DCLM high-quality slice) | 14% | 1.40B | 7.5B | 0.19 |
| wiki | 8% | 0.80B | 3.7B | 0.22 |
| sft_pt (SFT-style chats, loss on answers) | 6% | 0.60B | 3.4B | 0.18 |
| books | 5% | 0.50B | 6.2B | 0.08 |
| finemath | 5% | 0.50B | 4.6B | 0.11 |
| textbooks | 4% | 0.40B | 1.5B | 0.27 |
| code_l3 | 4% | 0.40B | 4.2B | 0.10 |
| fim:code_fim (FIM at read time) | 4% | 0.40B | 3.8B | 0.10 |
| fineweb_edu_hq | 3% | 0.30B | 0.7B | 0.43 |
| cc_math (Nemotron-CC-Math 4plus) | 2.5% | 0.25B | 3.9B | 0.06 |
| code_l2 | 2% | 0.20B | 3.8B | 0.05 |
| finemath_hq | 1.5% | 0.15B | 0.26B | 0.58 |
| simplewiki | 1% | 0.10B | 0.17B | 0.58 |
| code_web (SVG/HTML/CSS/MD/YAML) | 1% | 0.10B | 1.6B | 0.06 |
| opc_anneal | 1% | 0.10B | 0.65B | 0.15 |

Budgie 1's `s2b_*` categories (files of the same sources that no Budgie 1 stage read) are folded into their categories'
sources. Left out: Budgie 1's easy-text curriculum (tinystories, simplestories, babylm: a model distilled from a teacher
does not need it), the bulk and lower-value web (megawika, cp_books, pes2o, arxiv: kept for longer windows), long
documents (`*_long`, `*_1m`, code_repos), the `fresh_*` reserve, post-training data (`sft*`, `synth*`) and images.
The trainer's stage 1 reads only the first 684,000 blocks (2.80B tokens, 28%) of this 10B pool, and takes its window lengths from its
own step tables (`Stage.pool_phases`: 1,024 to block 180,000, 2,048 to 396,000, 4,096 to 684,000), not from this schedule;
`data.check_pool` checks that at startup (`kd/cache.py fill --stage 1` cuts windows the same way).
Assumptions to retune: the 10B length (the KD phase ends when student CE reaches the teacher's, which may be earlier or
later), the ~2:1 web:rest balance, and the window schedule. Every category reads at most ~0.6 of its sources, and the
smallest sources (finemath_hq, simplewiki: 0.58; fineweb_edu_hq: 0.43) run out first, so the same mix can be stretched only to
about 16B tokens (1.6x) before a source runs out (pools.py refuses then, `--allow-repeat` wraps); beyond that, cut the
small categories' shares.

## Pools and the reader

A pool (`pools.py`) is an index, not a copy: per category, `(file, start, end)` runs of whole consecutive documents
(~1M-token chunks, shuffled with a fixed seed) holding **exactly** the tokens the stage reads, from documents no other
pool under the same root holds, never from held-out tails or blocklisted documents. `blocks.npy` (uint8) fixes the
category of every 4,096-token block of the stage in order (`stages.block_categories`: deterministic, each category's
blocks evenly spread, counts exactly its share), so nothing is random at read time except FIM (seeded per window).

The reader serves **any window length that divides the block**: a 1,024-token window is a quarter of a block, so the
pool is the same in every phase, and the run's position is simply **blocks read**, the same at every window length:

```python
from budgie2.data.reader import StagePool
pool = StagePool("/home/hugo/dolma_data/budgie2/stages/1")
L = pool.seq_len_at(block)                                  # 1024 / 2048 / 4096 by the schedule
ids, mask, cats = pool.read(block, n_blocks, L, rank=r, world=W)   # uint32 [n, L], uint8 [n, L], category index [n]
block += n_blocks                                           # keep in the checkpoint
```

`n_blocks` may change during the stage (batch growth); rank r takes the r-th contiguous share of the step's windows.
A window starts wherever its category's stream is, usually inside a document; document starts are the
`<|endoftext|>` tokens in it (for document masking and KDA state resets). The mask is all ones for unmasked categories.
The reader refuses a pool whose data files changed size since it was built.
