# Embedding initialisation from Qwen3.5

Budgie 2's tokenizer is Qwen3.5's, trimmed ([tokenizer.md](tokenizer.md)): 140,359 of its 140,375 tokens have a row
in Qwen3.5's tied embedding matrix. `embed_init.py` starts the adaptive embedding tables (and so the tied
adaptive-softmax head) from those rows instead of from noise, so pretraining does not have to learn what tokens mean
from scratch. The default source is **Qwen3.5-2B** (`model.language_model.embed_tokens.weight`, [248,320, 2048], tied).

## What the trainer calls

Once, when it starts a run from scratch (step 0, before the optimizer is built and before any int8 / fp16 weight
storage replaces the tables; never on resume, the checkpoint already holds the tables):

```python
import numpy as np
from budgie2 import Budgie2Config, Budgie2ForCausalLM
from budgie2.embed_init import init_adaptive_from_qwen

model = Budgie2ForCausalLM(config)                                         # 1. built (random init)
model.model.embed.set_vocab_order(np.load("tokenizer/vocab_order.npy"))   # 2. frequency order -> clusters
info = init_adaptive_from_qwen(model)                                      # 3. tables + projections from Qwen
```

`init_adaptive_from_qwen` needs the order set first (it raises otherwise: which cluster a token lands in depends on
it). With no Qwen tensor passed it uses the cached table in `cache/embed_init/` (git-ignored), building it on first use
from Qwen3.5-2B in the local Hugging Face cache (never downloaded); `python tools/init_embeddings.py` builds the cache
ahead of time and prints the report below. Other arguments: `qwen_embeddings` (a tensor from
`load_qwen_embeddings(source)`), `source` (Hub id in the HF cache, snapshot directory or `.safetensors` file),
`power` (weighting, default 0.5), `init_std` (default `config.initializer_range`), `per_cluster` (default True),
`cache_dir` (None = no cache). It works on any dtype / device the model is on and returns a dict of what it kept
(log it). Nothing but `model.embed.adaptive.tok.*` and `model.embed.adaptive.proj.*` changes; the head's
`cluster_vectors`, Engram and every layer keep their random init.

## Method

1. **Linear map 2048 -> 1280: weighted, uncentered PCA** of the kept tokens' Qwen rows. Uncentered (eigenvectors of
   the second moment sum_t w_t x_t x_t^T, not the covariance) because Budgie's tables and projections have no bias and
   the tied head scores tokens by dot products, so what must survive is each vector, its common part included (Qwen's
   rows share a large mean: it holds 20% of their energy, every row at cosine 0.42 to it). The map is a pure
   orthogonal projection, no whitening: inner products between tokens are kept as far as 1280 dims allow.
2. **Weighting: w_t = frequency^0.5.** Token frequency is estimated from its rank (`rank_frequencies`): the exact
   share of every block of 1,024 ranks from `tokenizer/vocab_counts.json` (the 200M-token count behind
   `vocab_order.npy`), spread inside the block as 1/(rank+1); the 22,917 tokens never seen get the smallest weight of
   the seen ones. Square root is the compromise between what the model sees (frequency weighting) and covering the
   whole vocabulary (uniform):

   | PCA fitted with | energy kept at 1280, measured uniform | sqrt-frequency | frequency |
   |---|---|---|---|
   | uniform | **81.1%** | 77.8% | 66.2% |
   | sqrt frequency (default) | 78.3% | **82.1%** | 91.2% |
   | frequency | 74.9% | 80.1% | **94.4%** |

3. **Scale**: one factor (1.486 for Qwen3.5-2B) makes the RMS of the kept 1280-dim rows equal
   `initializer_range` (0.025), the RMS the random init gives every row of the first cluster. The residual stream and
   the tied, soft-capped logits therefore start at their usual size; the relative norms of Qwen's rows are kept.
4. **First cluster** (ranks 0-12,287, width 1280): the rows are the scaled PCA vectors.
5. **Tail cluster i** (width w = 640 / 320 / 160): V_i [1280, w] = the top-w eigenvectors of that cluster's own
   weighted second moment (the best rank-w subspace for those tokens; `per_cluster=False` uses the first w global
   principal components instead, which keep less: 66.5 / 46.7 / 41.6% vs 74.2 / 52.3 / 45.7%). The projection
   `proj[i-1].weight` [1280, w] = c V_i and the rows = x V_i / c, so `proj(row)` = x V_i V_i^T, the best rank-w
   approximation of the 1280-dim vector x, and the head, which projects the hidden state down through the same
   Linear, scores the token against exactly that vector. c = initializer_range * sqrt(1280) gives the projection the
   element RMS of the random init.
6. **Budgie-only tokens** (`student_to_qwen == -1`: `<|pad|>`, `<|image_row|>`, the spares; all in the last cluster)
   keep their random rows. Their projected-up vectors keep the size the random init gives them, since the projection
   has the random init's RMS.

### What 1280 / 640 / 320 / 160 dims keep (Qwen3.5-2B, sqrt-frequency weights)

| components | 1280 | 640 | 320 | 160 |
|---|---|---|---|---|
| global PCA, weighted energy kept | 82.1% | 56.9% | 40.3% | 30.3% |
| same basis, unweighted | 78.3% | 54.3% | 40.0% | 31.9% |
| cluster i's own vectors kept by its width (per-cluster subspace) | 100% (cluster 0) | 74.2% (cluster 1) | 52.3% (cluster 2) | 45.7% (cluster 3) |

Qwen's spectrum is flat (2048 dims used fairly evenly), so the narrow clusters get coarse approximations; they are
the rarer 10% of tokens. Qwen3.5-4B (2560 dims, tied) keeps less at 1280 (73.2% weighted) and did no better in the
A/B below, so the default is 2B.

## Evidence

Measured 2026-12-06 on CPU with `tools/embed_init_ab.py` (data: 3.16M training / 150k held-out Budgie 2 tokens,
re-encoded from fineweb_edu, finephrase, web_hq, wiki and books of Budgie 1's corpus).

**Step 0 is no worse behaved.** First-cluster logits before the soft cap, on held-out text (one 4 x 256 batch for the
full config, 8 x 256 for the small one):

| model | init | loss | logit std | logit max abs | hidden RMS | cluster-0 row RMS |
|---|---|---|---|---|---|---|
| full default config (2.21B) | random | 10.85 | 0.894 | 4.98 | 1.00 | 0.0250 |
| full default config (2.21B) | Qwen3.5-2B | 11.00 | 0.886 | 4.94 | 1.00 | 0.0250 |
| A/B model (below) | random | 10.83 | 0.895 | 5.26 | 1.00 | 0.0250 |
| A/B model (below) | Qwen3.5-2B | 10.75 | 0.901 | 8.38 | 1.00 | 0.0250 |

Both start near ln(vocab) = 11.85 with the same logit scale, far below the soft cap of 50. At init the layers' outputs
are much larger than the 0.025-RMS embeddings, so the final hidden state carries little of the input token and neither
init predicts anything yet. The +0.15 / -0.08 loss differences are a single batch through an untrained stack.

**A/B: one block (KDA, SWA) at width 1280**, FFN one hidden layer of 1024, no Engram (75M parameters, 48M of them the
tables), AdamW lr 5e-4 (betas 0.9 / 0.95, no weight decay, 20-step warm-up, then constant), clip 1.0, batch 8 x 256,
seed 0 for both arms (same weights apart from the tables, same batches). Held-out loss (8 x 8 x 256 tokens):

| step | 0 | 25 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 10.887 | 7.817 | 7.373 | 7.029 | 6.870 | 6.747 | 6.666 | 6.596 | 6.531 | 6.481 |
| Qwen3.5-2B | 10.727 | 7.171 | 6.787 | 6.515 | 6.365 | 6.274 | 6.191 | 6.105 | 6.054 | 6.023 |
| difference | 0.16 | 0.65 | 0.59 | 0.51 | 0.51 | 0.47 | 0.47 | 0.49 | 0.48 | 0.46 |

Train loss (mean of the preceding 25 steps): step 50 7.49 vs 6.89, 100 7.05 vs 6.48, 200 6.60 vs 6.02, 300 6.43
vs 5.88, 400 6.30 vs 5.70. The Qwen-initialised model passes the random one's step-400 held-out loss before step 125,
so it needs about 3x fewer steps here. The gap is still ~0.46 nats at step 400 and shrinking only slowly. A one-block
model leans on its embeddings more than the full 100-layer model will, so expect a smaller gain there. That would
have to be measured in a real run.

Qwen3.5-4B in the same A/B (arm stopped at step 175 when the machine was overloaded) tracked 2B within noise:
7.200 / 6.802 / 6.626 / 6.502 / 6.420 / 6.364 / 6.302 at steps 25-175 vs 2B's 7.171 / 6.787 / 6.615 / 6.515 / 6.401 /
6.365 / 6.306. It is not clearly better, so the default stays 2B (half the tensor to read; it keeps more of its
energy at 1280 dims).

## Files

* `embed_init.py`: `init_adaptive_from_qwen`, `load_qwen_embeddings`, `qwen_table`, `cached_qwen_table`,
  `rank_frequencies`, `token_weights`.
* `tools/init_embeddings.py`: builds the cache for the default config and prints the report.
* `tools/embed_init_ab.py`: the A/B and step-0 checks above (`prepare`, `run`, `init-loss`).
* `tests/test_embed_init.py`: shapes, untouched parameters and Budgie-only rows, first cluster = PCA projection up to
  the scale, tail projections reproduce the best rank-w approximation, init scale, tied head, cache, frequency estimate.
