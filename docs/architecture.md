# Architecture

All numbers are the defaults of `Budgie2Config()` unless stated; everything is configurable (see the
[configuration reference](#configuration-reference)). `python tools/count_params.py` prints sizes, cache and FLOPs for
any config; [design.md](design.md) explains the choices and lists the open work.

![Budgie 2 structure](structure.svg)

The diagram is drawn from `config.json` by `docs/make_structure_diagram.py` (standard library only); re-run it after
changing the defaults.

## Layout of the stack

A block is `block_pattern = (KDA, SWD, KDA, HCA, KDA, SWA, KDA, CSA, KDA, MQA)` and the model is `num_blocks` = 10
blocks, 100 layers (`num_hidden_layers` is derived). Every layer is

    x += mixer(mixer_norm(x))
    x += ffn(ffn_norm(x))

with RMSNorm and an fp32 residual stream (`fp32_residual`). The mixer is the kind's, from `mixer_types`:

| Kind | Mixer | Window / compression | Heads (q / kv x dim) | RoPE dims | YaRN | Conv |
|---|---|---|---|---|---|---|
| `KDA` | `kda` | state, no window | 24 x 128 (state 128 x 128) | none | - | 4 |
| `SWD` | `attention` | window 256, dilation 4: reach 1,021 tokens, every 4th one | 24 / 6 x 64 | 64 (all) | no | 4 |
| `SWA` | `attention` | window 1,024, dilation 1: every one of the last 1,024 tokens | 24 / 12 x 64 | 64 (all) | no | 4 |
| `CSA` | `csa` | 4:1 with overlap, top 512 entries + 128 tokens | 24 x 128 / 1 shared entry of 128 | 32 | yes | 4 |
| `HCA` | `hca` | 128:1, all entries + 128 tokens | 24 x 128 / 1 shared entry of 128 | 32 | yes | 4 |
| `MQA` | `attention` | window 131,072, dilation 4: reach 512k (the context) | 24 / 4 x 64 | 32 | yes | 4 |

**KV sharing** (`kv_share`, reader → owner): blocks 2, 4, ..., 10 read the MQA K/V and the CSA entries + index keys of
the block before them (layers 17 ← 7, 19 ← 9, 37 ← 27, ...). A reader has its own queries (and indexer queries and
weights), sinks, output projection and FFN, but no K/V side and no cache. HCA, SWA and SWD are not shared.

**Engram** injections sit in front of layers 0, 20 and 60 (`engram_layers`; 0 = on top of the embedding).

## KDA

`kda.py`, `KDAMixer`, the math of Budgie 1's KDA branch run as a layer's mixer. With u = conv(x) (depthwise causal,
width 4), per head h (24), key channel c (128) and token t:

    q, k = L2norm(W_q u), L2norm(W_k u);   v = W_v u
    lam  = lam_h * softplus(a(u) + dt_bias + a_up(a_down(u))) / ln 2        per (t, h, c); capped at KDA_LAM_MAX = 1.25
    beta = sigmoid(b(u))                                                    per (t, h)
    S_t  = Diag(exp(-lam_t)) S_{t-1};   S_t += beta_t k_t (v_t - k_t^T S_t)^T      zeroed at every document start
    o_t  = q_t^T S_t
    y    = g * W_o( sigmoid(gate_h(u)) * gain * o / rms(o) )

`lam_h = ln 2 / half-life_h` is a fixed float per head (not a parameter, not saved). The half-lives of all 50 KDA
layers' 24 heads form one even log2 grid of 1,200 points over `kda_half_life_range` = [16, 1M] tokens: head j of the
l-th KDA layer sits at fraction (j + l / 50) / 24. `a_proj`, `dt_bias` and `a_up` start at zero, so every channel
starts at its head's half-life; `b_proj`'s bias at zero (beta ~0.5); `gain` at 1 and the LayerScale `g` at
`kda_output_init` (1.0). Everything from the L2 norm to the head norm runs in fp32 (fp64 for a float64 model).

The recurrence is computed `kda_chunk` = 128 tokens at a time (`retention.kda_chunked`; `retention.kda_reference` is
the token-by-token fp64 oracle). Within a chunk the decay factors are formed relative to the chunk's middle token,
which keeps them inside fp32's range; it also means later tokens of a chunk move the rounding (not the result) of
earlier ones, so KDA is causal to ~1e-6 in fp32 rather than bit for bit.

**Precision and speed on a GPU.** For CUDA inputs without a cache the fast path is on by default (each switch is an
environment variable, `=0` / `=""` to turn it off; the CPU and cached decoding always take the plain fp32 path):

| Switch (default) | Effect |
|---|---|
| `BUDGIE2_BRANCH_MANUAL=1` | hand-written backward (`kda_manual.py`): the raw projections go in, only they are kept for backward |
| `BUDGIE2_BRANCH_FUSED=1` | fused CUDA chunk kernels (`fused/kda`) for full 128-token chunks of fp16 128-dim heads; built on first use, a failed build warns and falls back |
| `BUDGIE2_BRANCH_MM=fp16` | chunk matmuls with fp16 operands and fp32 accumulation (tensor cores); `bf16` or `""` also possible |
| `BUDGIE2_BRANCH_INV=1` | (I + A)^-1 once per chunk, then matmuls |
| `BUDGIE2_BRANCH_SCAN=triton` | the chunk-to-chunk state recurrence as one Triton kernel (`state_scan.py`); falls back without Triton |

Not everything can be 16-bit. A per-token decay of a long half-life is 1 - 7e-7 at 1M tokens, which fp16 and bf16
round to exactly 1 (every head above a few thousand tokens would stop forgetting), so the cumulative log decay and its
exp stay fp32, as do the triangular solve, the carried state and every accumulator: under 1% of the work, since the
matmuls grow with the chunk length squared. The rest in fp16 costs ~5e-4 relative RMS output error (bf16 ~4e-3),
the same at every half-life (`tests/test_kda.py`, an emulation on the CPU; the fused kernels measured <= 7.5e-4 against
fp64 on Budgie 1's shapes). Not yet run on a GPU with Budgie 2's 24 heads.

**Decoding kernel.** A single token with a cache goes through `kda_decode.py`: one Triton program per (sequence, head)
loads the stored state (fp16 + row scales, or fp32), restarts it at a document start, decays, updates and reads it in
fp32 in registers, and stores it back in place, so the state is read once and written once per token
(`BUDGIE2_KDA_DECODE_KERNEL=0` turns it off). Tested on the CPU through Triton's interpreter against the fp64 reference
and the eager path; not yet timed on a GPU.

**Cached state.** A decoding cache stores S as `kda_state_dtype`: `float16` (default), S / scale in fp16 with one fp32
scale per (head, key row) chosen so the row's largest entry is 2^14, or `float32`. The arithmetic is fp32 either way.
Over 65,536 decoded tokens with half-lives from 16 to 1M, fp16 storage gives 7.5e-4 relative RMS output error
(`tests/test_kda.py`); it makes the 50 states 39 MiB instead of 79 MiB.

## SWA, SWD and MQA

`attention.py`, `Attention`. Q reads one depthwise causal conv of the normed input, K/V read another (owners only);
QK-norm (`QKNorm`, per head over head_dim, one gain per channel); a learned sink logit per head (`sdpa.py`: an extra
softmax slot with a zero value); grouped-query with K/V expanded to the query heads. The window pattern
(`patterns.py`): a query at i sees i, i - d, i - 2d, ... for `window` tokens. With dilation d the sequence is dealt into
d interleaved sequences, so a dilated layer costs the same as an undilated one; on CUDA the memory-efficient kernel's
own sliding window runs it (`sdpa_window`). RoPE goes on the last `rope_dims` dims of each head (`RotaryEmbedding.apply_partial`).

## CSA and HCA

`compressed.py`, `CompressedAttention`, after DeepSeek-V4. With u = conv(x) (the K/V conv) and m = `compress`:

    c_t^a, z_t^a (and c_t^b, z_t^b with overlap) = projections of u_t, head_dim wide
    entry i = k_norm( sum_t softmax_t(z_t + B_slot) * c_t ),  over block i's m tokens (a) and, with overlap, block
              i - 1's m tokens (b); softmax per channel; B is a learned bias per (slot, channel), zero at init
    entry i is rotated (RoPE, last rope_dims dims) at its block's last position, m i + m - 1

An entry exists once its block is complete: a query at p sees entries with m i + m - 1 <= p. The window tokens are
the last `window` tokens' c^a, through the same k-norm and RoPE. Each query (QK-normed, rotated) attends in one
softmax with a sink over

* CSA: the `top_k` entries the indexer picks, or all of them while there are at most `top_k` (2,048 tokens) or when
  `csa_dense` is set; HCA: every entry,
* plus the window tokens,

with keys and values the same vectors. The output's rotated dims are rotated back by the query's own position (and the
YaRN multiplier undone, `RotaryEmbedding.unapply_partial`), so their positional part depends only on p_i - p_q.

**Lightning indexer** (CSA). Index keys are pooled exactly like the entries, from their own projections of a detached
u (`index_dim` 64, no norm, no RoPE). Per query, `index_heads` = 8 queries and weights come from a detached copy of the
Q conv's output:

    I(t, i) = sum_h w_th relu(q_th . k_i) / sqrt(index_dim * index_heads)

Top-k is taken over the visible entries with ties (ReLU makes exact zeros common) going to the more recent entry: a
stable sort of the reversed scores, so an entry's rank does not depend on how many entries exist after it, and cached
decoding selects exactly what a full forward selects.

**Indexer loss** (DeepSeek-V3.2's): per query, the attention's weights over the selected entries (detached, summed over
heads, renormalized) are the target, and the loss is KL(target || softmax(I over the same entries)), averaged over
queries and layers (`model.model.indexer_loss`). Its inputs and target are detached, so it trains only the indexer's
parameters (`idx_q`, `idx_w`, `idx_kv_proj`, `idx_pool_bias`), and the main loss never reaches them (selection is not
differentiable). `Budgie2ForCausalLM` adds it times `indexer_loss_weight` (1.0).

**Implementation.** Two paths with the same math. The PyTorch reference (`_attend`: queries `QUERY_CHUNK` (256) at a
time, scores against every entry with the non-selected ones masked, O(T^2 / m) per layer) runs on the CPU, in cached
decoding steps and in chunked prefill with a past. On CUDA, a whole sequence from position 0 (training, evaluation,
fresh prefill, each packed document) runs the Triton kernels of `compressed_kernels.py` instead: a top-k indexer with
the reference's tie rule, one sparse-attention kernel (selected entries + window + sink in one softmax) forward and
backward, and the indexer KL from the selected entries' attention mass ([csa-kernels.md](csa-kernels.md)).
`BUDGIE2_CSA_KERNEL=0` switches them off; a kernel that cannot compile warns once and the layer falls back to the
reference (`compressed_kernels.PATHS` counts calls per path, and the trainer logs it after its first step). Padded
batches are refused.

## Feed-forward

`feedforward.py`: a depthwise causal conv (width 4), then 1280 → 1600 → 1600 → 1600 → 1280, SiLU after the hidden
layers except the middle one, which is a dSiLU shifted to be 0 at 0 (`activations.py`). 9.2M parameters per layer, the
same 1.25x per hidden layer as Budgie 1 (~2.8x a plain two-matrix FFN in parameters).

## Embeddings and output

**Adaptive input** (`embeddings.py`): token ids map to frequency ranks (`rank_of`, set with `set_vocab_order`),
clusters at ranks 12,288 / 24,576 / 53,248 with widths 1280 / 640 / 320 / 160, each narrower cluster projected up.
On a 200M-token sample of Budgie 1's corpus the clusters hold 90.0% / 5.15% / 3.9% / 0.96% of tokens (the 90 : 5 : 4 : 1
split chosen 2026-12-06; was 20,480 / 49,152 / 98,304 = 93.9 / 4.8 / 1.2 / 0.02%)
(`tokenizer/vocab_counts.json`). The order is `tokenizer/vocab_order.npy`, loaded by the trainer into a new model with
`model.model.embed.set_vocab_order(...)` and saved in every checkpoint's `rank_of` buffer (the model never reads the
file itself, so a checkpoint does not depend on it).
**Head** (`head.py`): an adaptive softmax tied to those tables (48.1M together), logits soft-capped at 50, returning
log-probabilities.
A new model's tables start from Qwen3.5-2B's token embeddings (`embed_init.py`, called by the trainer after
`set_vocab_order`; see [embedding-init.md](embedding-init.md)).

**Engram** (`engram.py`): for each order n in (2, 3, 4) the n-gram ending at each token is hashed by 8 hash functions
(polynomial hashes mod 2^31 - 1 with distinct multipliers, then the murmur3 finalizer), head k into its slice of that
order's table (491,520 rows of 64, 61,440 per head). The 24 rows are one 1,536-dim memory vector per token. Each
injection point has its own

    h += sigmoid(rmsnorm(h) . rmsnorm(W_k m) / sqrt(d)) * W_v m

(W_k, W_v: 1,536 → 1,280). Tables 94.4M, projections 11.8M. History before the text (or the document) is the pad id.
With `engram_offload` the tables are host-memory fp32 master weights that a `HostEngramStore` trains with a sparse (lazy) Adam
on the CPU, prefetching the rows each batch reads one step ahead; the model's output is unchanged
([engram-offload.md](engram-offload.md)).

## Positions

RoPE, theta 500,000, half-split pairs, angles formed in fp64 and reduced mod 2 pi (`rotary.py`). One table per
(rope_dims, extend) pair (64 dims for SWA, 32 for the rest). `rope_extension` ({"type": "yarn", "factor": 8,
"original_max_position_embeddings": 65536} for 64k → the 512k context, `max_position_embeddings`) stretches only the tables of kinds with `extend`.

## Document masking

`document_starts` [B, T] (True at each packed sample's first token): every sample is computed as if alone. Attention
and compressed layers run each document as its own sequence (documents of similar length padded and batched,
`documents.per_document`); a conv tap reaching past a document start reads zero; Engram history before it is the pad
id; KDA's state restarts there; RoPE positions restart at 0. Without a cache or padding only.

## Cache

`cache.py`, `Budgie2Cache`. Per layer, the conv states (Q / KDA input, FFN, K/V); SWA / SWD / MQA owners their last
`(window - 1) * dilation` K/V; CSA / HCA owners every entry (and index key), the last `window - 1` tokens and the
per-token features of the unfinished block (plus the last complete one, for the overlap); KDA layers their state
(`kda_state`). Plus the last 3 ids (Engram) and each sequence's position in its document (KDA). It cannot be cropped.
Decoding is eager apart from the KDA state update (`kda_decode.py`); Budgie 1's CUDA-graph decoder was not ported.

At 512k tokens (the context) one sequence needs 2.83 GiB: per token past the SWA windows MQA 5,120 B (5 owners x 4 KV heads x (64 + 64) x 2 B),
CSA 480 B (5 owners x (128 + 64) x 2 B / 4), HCA 20 B (10 x 128 x 2 B / 128) = 5,620 B, plus the SWA / SWD rings (~47 MB)
and ~42 MiB of fixed state.

## Configuration reference

| Field | Default | Meaning |
|---|---|---|
| `hidden_size` | 1280 | residual stream width |
| `block_pattern`, `num_blocks` | the 10 kinds above, 10 | layers of a block, number of blocks |
| `mixer_types` | `DEFAULT_MIXER_TYPES` | kind → mixer and its settings (see `configuration_budgie2.py`) |
| `num_attention_heads` | 24 | query heads of every attention kind |
| `kv_share` | MQA + CSA of blocks 2, 4, ... | reader layer → owner layer; `{}` = none |
| `intermediate_size`, `ffn_hidden_layers` | [1600] * 3, 3 | FFN hidden widths (per model, block or layer) |
| `ffn_conv_kernel` | 4 | FFN conv width |
| `qk_norm`, `attention_sinks` | True, True | |
| `kda_heads`, `kda_head_dim` | 24, 128 | |
| `kda_conv_kernel`, `kda_chunk`, `kda_gate_rank` | 4, 128, 64 | |
| `kda_half_life_range` | (16, 1048576) | the half-life grid of all KDA heads, tokens |
| `kda_half_life_layers` | None | KDA layers the grid is laid out for (None = this model's; a model grown by appending blocks sets the full model's, train/growth.py) |
| `kda_head_gate`, `kda_output_init` | True, 1.0 | per-head output gate; LayerScale start |
| `kda_state_dtype` | "float16" | cached state storage ("float16" + scale or "float32") |
| `indexer_loss_weight`, `csa_dense` | 1.0, False | CSA indexer loss weight; attend to all entries |
| `engram_orders`, `engram_heads` | (2, 3, 4), 8 | `()` turns Engram off |
| `engram_buckets`, `engram_dim` | 491520, 64 | rows per order's table, row width |
| `engram_layers` | (0, 20, 60) | injection points |
| `engram_offload` | False | the Engram tables live in host RAM as fp32 master weights, only the rows a batch reads go to the GPU (`engram_offload.HostEngramStore`, [engram-offload.md](engram-offload.md)) |
| `adaptive_cutoffs`, `adaptive_div`, `logit_softcap` | (12288, 24576, 53248), 2, 50 | |
| `max_position_embeddings` | 524288 | the context (512k) |
| `rope_theta`, `rope_extension` | 500000, None | YaRN x8 from 65,536 is the plan for reaching 512k |
| `vision_config` | None | image input, see the README |
| `fp32_residual`, `initializer_range`, `rms_norm_eps` | True, 0.025, 1e-5 | |
| `vocab_size`, `pad/bos/eos_token_id` | 140375, 140359 / 140333 / 140333 | `<\|pad\|>`, `<\|endoftext\|>` (document start, also eos); see [tokenizer.md](tokenizer.md) |
