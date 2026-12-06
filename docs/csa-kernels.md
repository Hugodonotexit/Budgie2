# CSA / HCA GPU kernels

`compressed_kernels.py` (Triton, plus one cuBLAS matmul on the V100) runs the CSA and HCA layers of `compressed.py` on
the GPU without ever forming a [tokens x entries] score matrix. `compressed.py`'s `_attend` stays as the reference
(CPU, cached decoding, and the fallback); `CompressedAttention._run` takes the kernels when `_fused` says so.

## When it runs

| call | path |
|---|---|
| CUDA, whole sequence from position 0 (training, evaluation, prefill of a fresh cache, each document of a packed batch) | kernels |
| CUDA, cached step or prefill chunk with `past > 0` | reference (`_attend`) |
| CPU, `BUDGIE2_CSA_KERNEL=0`, no Triton, or the first-use self-test failed | reference (one warning per device) |

Switches: `BUDGIE2_CSA_KERNEL=0` turns the kernels off (default on); `BUDGIE2_CSA_INDEX_BUDGET` (bytes, default 256 MiB)
bounds the indexer's per-chunk score buffer. In code: `compressed_kernels.ENABLED`, `KL_CHUNK`, `TILES`.

## What the kernels do

* **Indexer + top-k** (`select`): queries go in chunks; for each chunk the indexer scores
  `I(t, j) = sum_h w_th relu(q_th . k_j) / sqrt(index_dim * index_heads)` of every entry the chunk can see are written
  (fp32, `-inf` past each query's visible prefix `j < (t + 1) // m`), `torch.topk` finds each query's k-th largest score `v`,
  and `_select_kernel` keeps every entry above `v` plus as many of the entries equal to `v` as are still needed, *most
  recent first*. That is the reference's rule (stable sort of the reversed scores) whatever order `topk` returns ties in,
  so exact ties (ReLU zeros) are deterministic and identical. Output `idx [B, T, top_k]` int32, ascending, `-1` padded.
  On Ampere and newer the scores come from a Triton kernel (tensor cores); on Volta Triton's `tl.dot` is plain FMA, so
  the per-head dot products are one cuBLAS fp16 matmul (`[T * heads, dim] x [dim, entries]`) followed by a Triton
  reduction (relu, weights, head sum, mask): 3-4x faster on the V100. Its fp16 rounding (~5e-4 relative) can only change
  which of nearly tied entries is chosen.
* **Attention** (`SparseAttention`): one program per query, the query's heads as the rows of the tile, so the single shared
  K = V vector per entry serves all heads. Keys: the selected entries (gathered through `idx`; for HCA and for CSA while
  there are at most `top_k` entries, the visible prefix), then the last `window` tokens, then the sink, in one online
  softmax (fp32). Backward: per query again, `dq` directly, `dE` and `dtok` by atomic adds (so gradients are not bitwise
  reproducible run to run; the forward is). Partial RoPE is outside, exactly as in the reference.
* **Indexer loss** (`indexer_kl`): the forward also returns each selected entry's attention mass summed over heads (a second
  kernel from the saved log-sum-exp); the KL to `softmax(I)` over the selected entries is computed from the selected
  entries' scores only (`SelectedScores`, differentiable in `iq`, `iw`, `IK`), `KL_CHUNK` queries at a time and
  recomputed in the backward. The indexer gets no gradient from the attention: `select` runs under `no_grad` and the
  attention output has no path to `iq`, `iw`, `IK`.

Not supported by the kernels (reference path): padding masks (not supported by the layer either), `past > 0`.

## Numbers (V100-SXM2 16 GB, fp16, batch 1, one layer of the default config, training mode with indexer loss, shared machine so +-20%)

`python tools/bench_compressed.py --lengths 4096 32768 131072` (peak = above the parameters, includes everything the layer saves for backward):

| layer, tokens | kernels fwd | kernels fwd+bwd (peak) | reference fwd | reference fwd+bwd (peak) |
|---|---|---|---|---|
| CSA 4k | 15 ms | 54 ms (0.36 GiB) | 33 ms | 72 ms (1.13 GiB) |
| CSA 32k | 123 ms | 444 ms (2.6 GiB) | 879 ms | OOM |
| CSA 128k | 701 ms | 2.0 s (10.3 GiB) | 13.5 s | OOM |
| HCA 4k | 6 ms | 19 ms (0.34 GiB) | 15 ms | 45 ms (0.51 GiB) |
| HCA 32k | 57 ms | 167 ms (2.6 GiB) | 122 ms | 381 ms (4.7 GiB) |
| HCA 128k | 435 ms | 1.3 s (10.3 GiB) | 716 ms | OOM |

No-grad forward, CSA / HCA: 256k tokens 4.3 s / 1.6 s (9.4 / 7.5 GiB); 512k runs out of memory in one layer on 16 GB.
RTX 3060: kernels compile and agree with the reference; CSA 32k fwd+bwd 342 ms (reference OOM at fwd+bwd), HCA 32k 191 ms (844 ms).

At 128k the CSA forward splits into the indexer's `select` 0.27 s (0.57 s before the tensor-core matmul), attention 0.34 s
and the attention-mass pass 0.19 s; the backward kernel takes 0.64 s. The indexer is the only part quadratic in T (as
T^2 / m: about 4.3 s per layer forward at 512k, extrapolated); attention is linear (`top_k + window` keys per query).

## Memory

The kernels themselves keep O(T * top_k) int32 (`idx`) + fp32 (`mass`) = 4 bytes x 2 x 512 per token (1 GiB at 128k), plus
the indexer chunk buffer. Most of the 10.3 GiB at 128k is the layer's own activations outside the kernels: the q projection,
QK-norm (fp32 inside `norms.py`: 12 KB per token saved), the partial-RoPE copies (fp32 q-sized gradients in backward),
convolution outputs. With per-layer gradient checkpointing only one layer's worth exists at a time, which is why 128k fits
a 16 GB card while 256k+ in training needs those elementwise parts fused or the sequence split (context parallelism).

## Tests

`tests/test_compressed_kernels.py` (GPU, skipped on CPU): selection equal to the reference including tie-heavy integer
inputs, fp32 and fp16, several chunkings; layer output, input gradient, every parameter gradient and the indexer loss at
T = 1, 3, 5, 24, 63, 200, 517 (mostly not multiples of the block size, T < 4 with no entry at all; fp32, agreement ~1e-6); fp16 layer;
fp32 weights under fp16 autocast (mixed-dtype inputs, which `attend` unifies to the half precision present); the `csa_dense` and
few-entries paths; the tiny whole model with and without packed documents (including documents of 1-3 tokens); cached decoding unchanged; fallback with a
warning when the kernels fail; 32k-token (and with `BUDGIE2_CSA_LONG_TESTS=1` 128k) smoke tests with a memory bound.
