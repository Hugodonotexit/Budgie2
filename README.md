# Budgie 2

Budgie 2 is a decoder-only language model built as a hybrid of **Kimi Delta Attention (KDA)** layers and four kinds of
attention chosen for a small decoding cache at long context: sliding-window attention, DeepSeek-V4-style **compressed
sparse** and **heavily compressed** attention, and a multi-query layer that reaches the whole 512k context. It keeps Budgie 1's depthwise causal
convolutions, deep FFN, QK-norm, attention sinks, fp32 residual stream and adaptive softmax, and replaces Budgie 1's
input n-grams with an **Engram**-style gated n-gram memory read at three depths. This repository holds the model code,
tokenizer (Qwen3.5's, trimmed to English) and chat template in Hugging Face format, the data conversion, the trainer and the distillation
pipeline; no weights or data.

> Status (2026-12-06): new repository, forked from Budgie 1 (`hsa-transformers/budgie` at `ea574c7`). Everything
> needed to start stage 1 is written and has run on the three V100s (see "Training" below): the model, the trimmed
> Qwen3.5 tokenizer, the retokenization of Budgie 1's corpus ([docs/data.md](docs/data.md)), the trainer
> ([docs/training.md](docs/training.md)), distillation from Qwen3.5 teachers ([docs/distillation.md](docs/distillation.md)),
> Triton kernels for CSA / HCA ([docs/csa-kernels.md](docs/csa-kernels.md)), the Engram host-memory store
> ([docs/engram-offload.md](docs/engram-offload.md)), the Qwen embedding init ([docs/embedding-init.md](docs/embedding-init.md))
> and Budgie 1's pretrained vision tower ([docs/vision.md](docs/vision.md)). Nothing has been trained beyond smoke runs;
> the corpus is retokenized (540 GB, verified 2026-12-07) and the stage-1 pool built. Measured on three V100s: 11.3k / 6.0k / 3.8k tokens/s at 4 / 7 / 10 blocks with 1k / 2k / 4k rows (KD off, 49k-token steps, [docs/training.md](docs/training.md), [docs/gpu-validation.md](docs/gpu-validation.md)).
> The stage plan is Budgie 1's without 1M context ([docs/stages.md](docs/stages.md)): stage 1 is 3.0B tokens at 1,024, 1 -> 2 blocks; with today's trainer the plan can run up to stage 5's 16k phase. Open: faster
> layer kernels, long-context and image stages in the trainer, decoding speed
> ([docs/design.md](docs/design.md#open-work)). Budgie 1 is discontinued (2026-12-06); Budgie 2 takes over its hardware.

## The model

`Budgie2Config()`: **2.21 B parameters**, hidden size 1280, 10 blocks of 10 layers, vocabulary 140,375 (Qwen3.5's tokenizer trimmed to English), context 512k
(trained shorter and stretched with YaRN; the stage plan switches Budgie 1's x8 over 128k on in stage 8).

| Kind | Layers | What it is | Heads | Cache per sequence |
|---|---|---|---|---|
| KDA | 50 | Kimi Delta Attention: a delta-rule linear-attention state per head, decayed per key channel | 24 x 128 | fixed: state (fp16 + per-row scale) |
| SWA | 10 | sliding window 1,024, undilated (every recent token exactly), full RoPE | 24 q / 12 KV x 64 | ring of 1,023 tokens |
| SWD | 10 | dilated sliding window: 256 keys at stride 4 (the same 1k reach, coarse), full RoPE | 24 q / 6 KV x 64 | ring of 1,020 tokens |
| CSA | 10 | compressed sparse: 4 tokens pooled (over an overlapping 8) into one 128-dim K = V entry; a lightning indexer picks the top 512 entries per query; plus the last 128 tokens and a sink | 24 x 128 q, 1 shared entry | 1 entry + 1 index key per 4 tokens |
| HCA | 10 | heavily compressed: 128 tokens pooled into one entry, every entry attended; plus the last 128 tokens and a sink | 24 x 128 q, 1 shared entry | 1 entry per 128 tokens |
| MQA | 10 | window 131,072 at dilation 4 (reach 512k, the whole context), grouped-query | 24 q / 4 KV x 64 | K + V per token |

Each block is `KDA, SWD, KDA, HCA, KDA, SWA, KDA, CSA, KDA, MQA`, every layer followed by the deep FFN
(1280 → 1600 → 1600 → 1600 → 1280, a 1.25x expansion, ~2.8x a plain FFN's parameters). Blocks 2, 4, ... reuse the MQA
K/V and the CSA entries + index keys of the block before. CSA, HCA and MQA put RoPE on part of each head only (32
dims), and those are the dims `rope_extension` (YaRN) stretches; SWA's and SWD's full RoPE is never stretched.

![Budgie 2 structure: the layer stack, one layer, and what each mixer kind reads](docs/structure.svg)

`python tools/count_params.py` prints the breakdown (computed, not measured on a GPU):

| | |
|---|---|
| parameters | FFN 922 M, KDA 806 M, CSA 90 M, HCA 82 M, SWA 59 M, SWD 49 M, MQA 43 M, Engram 106 M, embedding + head 48 M: **2.21 B** |
| decoding cache | **5,620 B per token** past the SWA windows (MQA 5,120, CSA 480, HCA 20) + ~42 MiB fixed: 0.26 GiB at 32k, 0.77 GiB at 128k, **2.83 GiB at 512k** (Budgie 1: 1.37 and 2.94 GiB at 32k and 128k) |
| forward FLOPs / token | ~4.6 G at 4k, 5.6 G at 32k, 8.8 G at 128k, 13.5 G at 512k |

## Install

```bash
git clone git@github.com:Hugodonotexit/Budgie2.git
cd Budgie2
pip install -e .            # exposes the repo root as the package `budgie2`
pip install -e ".[fast]"    # optional: the causal-conv1d CUDA kernel
pip install -e ".[kernels]" # optional: Liger and xformers kernels (off until switched on, see below)
pip install -e ".[dev]"     # optional: pytest
```

Requires Python 3.10+, `torch>=2.6` and `transformers>=5.15` (developed against transformers 5.15 and torch 2.13). The
package is `budgie2`, its model type `budgie2`, its custom ops `budgie2::*` and its environment switches `BUDGIE2_*`, so
it loads next to Budgie 1 in one process.

### Optional fused kernels

`kernels.py` can switch on these kernels. They are off by default and every call site keeps its PyTorch path:

| Group (`configure` key) | Kernel | Used for | Package |
|---|---|---|---|
| `liger` | `rms_norm`, `rope`, `loss`, `embedding` | RMSNorm / QK-norm, rotary (also the vision tower's 2-D rotary), fused linear cross entropy on every adaptive-softmax cluster (the vocabulary logits are never built), embedding lookups | `liger-kernel` |
| `xformers` | `attention` | the sink-merged window attention; the vision tower's window and dense global attention (`block_attention`: every window laid end to end, one call with a block-diagonal mask) | `xformers` |
| `flash_attn` | `flash` | FlashAttention 2 for the same window attention (fp16 / bf16, Sm80+, not the V100); takes precedence over `attention`. Without xformers it also runs the tower's `block_attention` (variable-length kernel) | `flash-attn` |
| `flex` | `vision_flex` | FlexAttention for the vision tower's compressed + selected attention: one block-sparse kernel instead of materialised scores | torch |

```python
from budgie2 import kernels
kernels.configure(liger=True, xformers=True)     # a group, or one kernel by name (rms_norm, flash, ...); or BUDGIE2_KERNELS=liger,xformers
print(kernels.self_check(torch.device("cuda")))  # runs each enabled kernel on small tensors against PyTorch; a failing one switches itself off
```

`pip install -e ".[kernels]"` installs Liger and xformers only; `flash-attn` and `flash-linear-attention` are installed
separately. Some fused paths are on by default whenever they can run, each with an environment switch to the plain path:
the attention sink's rescaling as one Triton kernel each way (`sink_fused.py`, `BUDGIE2_SINK_FUSED=0`), document-masked
convolutions through causal-conv1d's `seq_idx` (`BUDGIE2_DOC_CONV_KERNEL=0`), and two patches to Liger's fused linear
cross entropy that remove GPU-host syncs and redundant copies with bitwise-equal results (`BUDGIE2_FLCE_NOSYNC=0`,
`BUDGIE2_FLCE_LEAN=0`). KDA's GPU training path is **on by default** for CUDA inputs: hand-written backward, fused fp16 chunk kernels, fp16
tensor-core matmuls, a Triton state scan (`BUDGIE2_BRANCH_*=0` each turns one off), and a fused Triton decode step
(`BUDGIE2_KDA_DECODE_KERNEL=0`); see [docs/architecture.md](docs/architecture.md#kda) for what stays fp32 and why.

Liger kernels the architecture has no use for (SwiGLU / GeGLU, LayerNorm, modulated RMSNorm, multi-token attention, softmax,
sparsemax, mHC, the int2 x int8 matmul) are not used. `tests/test_kernels.py` (needs a CUDA GPU) compares the Liger and
xformers kernels with the PyTorch path on the model's own code, forward and backward; the tower's FlexAttention path is
tested in `tests/test_vision_flex.py`. The compressed attention layers (CSA / HCA) have Triton kernels (`compressed_kernels.py`, on by default on CUDA, `BUDGIE2_CSA_KERNEL=0` for the reference; [docs/csa-kernels.md](docs/csa-kernels.md)).

## Use

```python
import budgie2                                    # registers the Auto classes
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

config = AutoConfig.from_pretrained(".")         # or budgie2.Budgie2Config(num_blocks=4, ...)
model = AutoModelForCausalLM.from_config(config)
tok = AutoTokenizer.from_pretrained(".", subfolder="tokenizer")
```

A checkpoint written by `save_pretrained` carries a copy of the code files and loads with `trust_remote_code=True`.

### Things that differ from a usual causal LM

* **`logits` are log-probabilities** (the adaptive softmax normalises over the whole vocabulary). Pass `labels` to get
  the loss; the logits are then not materialised. `loss_reduction="sequence"` returns each row's summed NLL.
* **The loss includes the CSA indexer loss in training.** The lightning indexers are trained only by their own KL loss
  (towards the attention's detached weights over the entries they picked, on a detached input), which
  `Budgie2ForCausalLM` adds times `indexer_loss_weight`. It changes no other gradient; `model.lm_loss` is the LM loss
  alone, `model.model.indexer_loss` the KL. `csa_dense=True` makes every CSA layer attend to all entries (a dense
  indexer warm-up phase).
* **The cache is a `Budgie2Cache`**: KDA states, SWA / MQA K/V within their reach, CSA / HCA entries and the last
  window of tokens, conv states and the Engram history. It cannot be cropped (KDA states and compressed entries cannot
  be rolled back), so assisted decoding is not supported.
* **Padded batches** (`attention_mask` with zeros) are refused by the compressed layers; generate one sequence at a
  time or with equal lengths.
* **`tok(text)` gives `<|endoftext|> text`** and nothing after. `<|endoftext|>` is the document-start token
  (`bos_token_id` = `eos_token_id`): a training document is `<|endoftext|> text`, and the next document's
  `<|endoftext|>` ends it, as in Qwen's pretraining data. KDA's state restarts at every `<|endoftext|>`.
* **Packed documents can be kept apart**: `document_starts` (`[B, T]` bool) computes every packed sample exactly as if
  it were alone (attention, compressed entries, convs, Engram history, KDA state, RoPE). Forwards without a cache or
  padding only; see `documents.py`.

### Chat, thinking and tools

```python
msgs = [{"role": "user", "content": "What is 17 * 23?"}]

tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
# <|endoftext|><|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True)
# <|endoftext|><|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>\n
```

The chat template is **Qwen3.5's own**, with `<|endoftext|>` (document start) written first, so SFT text is exactly
what a Qwen3.5 teacher saw. As in Qwen3.5, the generation prompt closes an empty `<think>` block unless
`enable_thinking=True`, which leaves it open for the model's reasoning; the model ends its turn with `<|im_end|>`.
The template also handles `reasoning_content`, `tools=[...]` (Qwen3.5's XML tool calls, `<tool_call><function=...>`)
and `tool` messages; see [docs/tokenizer.md](docs/tokenizer.md). No checkpoint has been trained on it yet.

### Images

Image input is off by default (`vision_config=None`: no extra modules or keys). `model.add_vision(tower_weights=...)` gives a
text checkpoint Budgie's own vision transformer and a projector, leaving every text weight as it is. The tower starts
from **Budgie 1's MAE-pretrained tower** (step 433,594; the same network, converted by `tools/convert_mae_tower.py` into
`/home/hugo/Budgie2-assets/vision_tower_mae.safetensors`, outside git; [docs/vision.md](docs/vision.md)); without a weights file it is a
new tower. The projector (it maps into width 1280) is always new. The tower is built from Budgie's parts (RMSNorm,
QK-norm, the deep FFN) with 2-D rotary positions, so any resolution and aspect ratio works. Most tower layers attend
within 16 × 16-patch windows; every 4th is global, with compressed + selected attention (NSA-style, `sparse.py`) for large
images, so a full screenshot costs ~30× less tower attention than full attention would. A conv stem replaces the patch
embedding, and Q, K/V and the FFN of every tower layer read a 3 × 3 depthwise conv (the text model's convs, made 2-D). As in Qwen3-VL /
Qwen3.5, one token covers 32 × 32 px and each image keeps its aspect ratio, between `min_image_tokens` and
`max_image_tokens` tokens (64 and 8,192; per call with `proc(..., max_image_tokens=...)`). A 1920 × 1080 screenshot stays
at full resolution (34 rows × 60 = 2,040 tokens), and so does a 3840 × 2160 one (68 × 120 = 8,160); the tower never saw
images above 4,096 tokens. For images larger than the tower was trained on, the tower's `rope_extension` (YaRN or linear, as the text model's) stretches the 2-D
rotary positions of its global layers. In the text an image is `<|vision_start|>`, then each row of `<|image_pad|>` tokens
followed by `<|image_row|>`, then `<|vision_end|>`; the row tokens tell the model the grid's width. The `<|image_pad|>` embeddings
are replaced with the projected image features, and nothing in the span is ever predicted.

```python
from budgie2 import Budgie2Processor

model.add_vision(tower_weights="/home/hugo/Budgie2-assets/vision_tower_mae.safetensors")   # once, on a text model; saved with the checkpoint after that
proc = Budgie2Processor(tok, model.config)
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Where is the Save button?"}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True)          # <|vision_start|><|image_pad|><|vision_end|> per image
inputs = proc(text, images=[PIL.Image.open("screen.png")], add_special_tokens=False)
model.generate(**inputs, max_new_tokens=200)         # pixel_values, pixel_attention_mask, spatial_shapes
```

![Budgie image input: the vision tower, what its attention reads, and how it is trained](docs/vision.svg)

**Masked patches.** `Budgie2ViT(pixel_values, pixel_attention_mask, spatial_shapes, keep=...)` runs only the patches
`keep` marks (a bool per patch of every image), for masked image modelling: attention is among the kept patches only,
the 2-D convs see the dropped ones as zeros (scattered into the full grid, convolved, gathered back) and their pixels
are zeroed before the stem, so nothing of a dropped patch reaches a kept one. It needs images of at most
`dense_max_patches` patches (compressed + selected attention needs the full grid). Consecutive images with the same
number of patches go through the global layers as one batched attention call.

The vision tower is Budgie 1's (it plugs in at the embeddings only); no Budgie 2 checkpoint has been trained with images, so
the projector is untrained.

## Data, training and distillation

Budgie 2's corpus is Budgie 1's lossless tokenized corpus, detokenized and retokenized ([docs/data.md](docs/data.md)):

```bash
./run_retokenize.sh                              # nohup, resumable: stage 1's files first (~30-40 min), then a read-once pool, then the rest (2.5-4 h, ~0.55 TB)
python data/retokenize.py --trees text --categories babylm --out /tmp/x --workers 8     # a trial on one category
python data/pools.py --stage 1                   # stage 1's block pool (run_retokenize.sh does it)
```

Training runs one stage of the stage table (`train/train_config.py`) on the three V100s, with the trainer's own loop
(no DDP wrapper), NorMuon + AdamW on fp16 weights, depth growth from 1 to 10 blocks over stages 1 - 7, and an optional
distillation term in stage 1 ([docs/training.md](docs/training.md); every stage: [docs/stages.md](docs/stages.md)):

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3
torchrun --nproc_per_node=3 train/train.py                       # stage 1 (BUDGIE2_STAGE), resumes from its output dir by itself
```

Distillation ([docs/distillation.md](docs/distillation.md)): start a teacher server per teacher (`kd/serve_teacher.sh
qwen35-4b-main`, or `python kd/teacher_server.py serve --model Qwen/Qwen3.5-0.8B`), with one shared secret, then enable the
KD block of the stage:

```bash
export BUDGIE2_KD_AUTHKEY=<secret>               # on the servers and on the trainer
BUDGIE2_TRAIN_OVERRIDES='{"stage.kd.enabled": true, "stage.kd.addresses": ["127.0.0.1:7341"], "stage.kd.row_fraction": 0.5}' \
    torchrun --nproc_per_node=3 train/train.py
```

A fresh run starts its adaptive embedding from Qwen3.5-2B's token embeddings (`embed_init`), grows `stack_zero`, and
logs which CSA / KDA kernels it really used after its first step (`fast paths used: ...`). `docs/training.md` has the
smoke-run recipe (convert one shard, build the `smoke` pool, run 30 steps with growth, KD and a resume).

## Architecture in short

* **Layer**: `x += mixer(norm(x))`, then `x += ffn(norm(x))`; RMSNorm, fp32 residual stream.
* **KDA** (`kda.py`): conv → q, k (L2-normed), v → `S = Diag(exp(-lam)) S + beta k (v - k^T S)^T`, `o = q^T S` →
  per-head RMS norm with gain → per-head sigmoid gate → output projection → learned per-channel scale. The decay per
  (token, head, key channel) is a fixed per-head half-life times `softplus(a(u) + dt_bias + a_up(a_down(u)))` (rank
  64), capped per token; the 1,200 heads' half-lives form one log-uniform grid from 16 to 1M tokens (the longest
  ones barely decay within the 512k context). The recurrence is
  Budgie 1's (`retention.py` reference and chunked forms, `kda_manual.py` hand-written backward, `fused/kda` CUDA kernel).
* **SWA / MQA** (`attention.py`): Q and K/V each read a depthwise causal conv; grouped-query, QK-norm, a learned sink
  per head, dilated windows (`patterns.py`), partial RoPE on the last `rope_dims` dims of each head.
* **CSA / HCA** (`compressed.py`): per token, projections c and z of a conv of the input; each entry is the
  per-channel softmax(z + positional bias)-weighted sum of c over its tokens (CSA: its 4 and the 4 before, through a
  second pair of projections), then k-norm and RoPE at the block's last position. Queries attend over the selected
  entries and the last window of tokens in one softmax with a sink. Keys and values are the same vector, so the output's
  rotated dims are rotated back by the query's position, which makes positions relative. The indexer scores entries as
  `sum_h w_h relu(q_h . k)`; ties go to the more recent entry.
* **Engram** (`engram.py`): orders 2-4, 8 hash heads, tables of 491,520 x 64 per order (94 M); per token the 24 rows
  are one 1,536-dim memory vector, read before layers 0, 20 and 60 as `h += sigmoid(norm(h) . norm(W_k m) / sqrt(d)) W_v m`.
* **Input / output**: frequency-sorted adaptive embedding (clusters at ranks 12,288 / 24,576 / 53,248, each half as wide), tied
  adaptive softmax with soft-capped logits.
* **Positions**: RoPE theta 500,000, angles in fp64; `rope_extension` (YaRN or linear) on the long-range kinds only.

## Tests

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 pytest tests      # CPU only, 3-5 minutes
```

`tests/test_model.py`: a tiny model with every layer kind: log-probabilities, causality, every parameter receives a
gradient, cached decoding equals the full forward bit for bit in float64 for several prefill / step sizes (and within
rounding with the fp16 KDA state), what the cache keeps, `generate`, KV sharing, configuration validation,
save / load. `tests/test_compressed.py`: CSA and HCA against a per-query float64 reference (pooling, visibility,
window, sink, top-k selection, partial RoPE with YaRN and the inverse rotation), the indexer loss reaching only the
indexer, the dense switch, invariance to shifting every position. `tests/test_kda.py`: the KDA recurrence against its
fp64 reference, the layer against a reference built from its projections, the half-life grid, and the fp16 + scale
state (round trip; 7.5e-4 relative RMS output error after 64k decoded tokens), the GPU path's 16-bit precision by
emulation, and the Triton decode kernel through Triton's CPU interpreter. `tests/test_documents.py`: packed
documents give the outputs and gradients of each document alone. Also the vision tests, `tests/test_branch_manual.py`
(KDA's hand-written backward), `tests/test_repo.py` (config.json, tokenizer, chat template against Qwen3.5's, the size
report), `tests/test_tokenizer.py` (the trimmed tokenizer against Qwen's, round trips, the distillation maps), `tests/test_train.py`,
`test_data.py`, `test_kd*.py`, `test_engram_offload.py`, `test_embed_init.py`, and GPU-only tests (`test_kernels.py`,
`test_state_scan.py`, `test_compressed_kernels.py`, `test_kd_gpu.py`, `test_fused_elementwise.py` (its hash-arithmetic and switch tests run on the CPU)) that are skipped without a GPU.

## Repository layout

| Path | Contents |
|---|---|
| `configuration_budgie2.py` | `Budgie2Config`: mixer kinds, block pattern, KV sharing, KDA / Engram / indexer settings, validation |
| `modeling_budgie2.py` | `Budgie2Model`, `Budgie2ForCausalLM`, Auto registration |
| `decoder.py` | one layer: mixer + FFN |
| `kda.py`, `retention.py`, `kda_manual.py`, `gated_delta_manual.py`, `state_scan.py`, `kda_decode.py`, `fused/` | KDA: the layer, the recurrence (references, chunked forms, hand-written backward, Triton scan, Triton decode step, fused CUDA kernels) |
| `attention.py`, `patterns.py`, `sdpa.py`, `sink_fused.py` | SWA / MQA, windowed and dilated patterns, attention with sinks |
| `compressed.py` | CSA / HCA |
| `engram.py`, `embeddings.py`, `head.py` | Engram memory, adaptive input, adaptive-softmax head |
| `feedforward.py`, `activations.py`, `convolution.py`, `norms.py`, `rotary.py` | FFN, centred dSiLU, causal conv, RMSNorm / QK-norm, (partial) RoPE |
| `cache.py`, `documents.py` | `Budgie2Cache`; document masking |
| `vision.py`, `sparse.py`, `processing_budgie2.py` | image input (the tower's sparse attention lives in `sparse.py`); `Budgie2Processor` |
| `kernels.py` | optional fused kernels and their self-checks |
| `fused_elementwise.py` | fused elementwise Triton kernels (RMSNorm + residual add, dSiLU, KDA head norm, QK-norm + RoPE, Engram hashes), on by default on CUDA (`BUDGIE2_FUSED_ELEMENTWISE`) |
| `vocab_map.py` | id maps between this tokenizer and Qwen3.5's, mapping a Qwen teacher's distribution onto Budgie's vocabulary (distillation) |
| `embed_init.py`, `tools/init_embeddings.py`, `tools/embed_init_ab.py` | start the adaptive embedding tables (and the tied head) from Qwen3.5-2B's token embeddings by PCA ([docs/embedding-init.md](docs/embedding-init.md)) |
| `compressed_kernels.py`, `engram_offload.py` | Triton kernels for CSA / HCA; the host-memory Engram store ([csa-kernels](docs/csa-kernels.md), [engram-offload](docs/engram-offload.md)) |
| `train/` | the trainer: stage table, optimizer (Muon + AdamW), growth, data reading, KD hook, EMA, checkpoints ([training](docs/training.md)) |
| `data/`, `run_retokenize.sh` | Budgie 1 -> Budgie 2 retokenization, verification, stage pools and reader ([data](docs/data.md)) |
| `kd/` | distillation: teacher servers and pool client, offline cache, schedule ([distillation](docs/distillation.md)) |
| `tools/count_params.py` | parameter, cache and FLOP report |
| `tools/build_tokenizer.py`, `tools/vocab_order.py` | build `tokenizer/` from Qwen3.5's tokenizer; rank the vocabulary by frequency on a sample of Budgie 1's corpus |
| `tokenizer/`, `config.json`, `generation_config.json` | tokenizer, chat template, distillation maps and frequency order; default architecture; generation settings |
| `docs/` | [architecture](docs/architecture.md), [design notes and open work](docs/design.md), [tokenizer](docs/tokenizer.md), [embedding init](docs/embedding-init.md), [GPU validation](docs/gpu-validation.md), [training](docs/training.md), [data](docs/data.md), [distillation](docs/distillation.md), [CSA / HCA kernels](docs/csa-kernels.md), [Engram offload](docs/engram-offload.md), [vision](docs/vision.md); `structure.svg` (drawn from `config.json` by `make_structure_diagram.py`) and `vision.svg` (by `make_vision_diagram.py`) |
| `CHANGELOG.md` | what changed from Budgie 1 |

## Licence

The code, configuration and tokenizer in this repository are released under the [Apache License 2.0](LICENSE) (see
also [NOTICE](NOTICE)).
