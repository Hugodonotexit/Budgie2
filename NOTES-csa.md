# NOTES-csa (branch wt/csa, for the integrator)

GPU path for CSA and HCA. User-facing description and numbers: `docs/csa-kernels.md`.

## Files
* `compressed_kernels.py` (new): Triton kernels + autograd wrappers: `select` (indexer scores + top-k with the reference's tie
  rule), `SparseAttention` (attention over selected entries / all visible entries + window + sink, K = V, forward + backward),
  `SelectedScores` + `indexer_kl` (indexer loss), `available()` (first-use self-test, warn once, fall back), `attend()`.
* `compressed.py` (edited, +~30 lines): `_run` calls `_attend_fused` when `_fused(...)` (CUDA, whole sequence from position 0,
  `compressed_kernels.available`); module docstring updated. `_attend` is unchanged (reference, cached steps, fallback).
* `tests/test_compressed_kernels.py` (new, GPU only, skipped on CPU), `tools/bench_compressed.py` (new), `docs/csa-kernels.md`.
* No change to configuration, modeling, head, or existing tests.

## Switches
`BUDGIE2_CSA_KERNEL=0` (off; default on when CUDA + Triton and the self-test passes), `BUDGIE2_CSA_INDEX_BUDGET` (bytes of
indexer scores per chunk, default 256 MiB), `BUDGIE2_CSA_LONG_TESTS=1` (adds the 128k smoke test). No new config fields.

## How to run
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -m pytest -q tests/test_compressed_kernels.py     # 30 tests, ~1 min
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python tools/bench_compressed.py --lengths 4096 32768 131072
(Tests import the package through tests/conftest.py, which loads the checkout it sits in as `budgie2`; no symlink needed.)

## Results (details in docs/csa-kernels.md)
* CPU suite in this worktree: 170 passed, 61 skipped (31 before + 30 new GPU tests).
* GPU (V100 idx 1): 28 passed in the fast set (+ 4 long smoke: 32k and 128k, CSA and HCA); the same fast set passes on the
  RTX 3060 (sm86, compiles). test_compressed / test_model / test_documents also pass on the V100 with the kernels active.
* Layer vs reference in fp32 on the same input: output ~2e-7, x-gradient ~4e-7, parameter gradients <= 2e-6 relative,
  indexer loss equal; T = 24 / 63 / 200 / 517 (non multiples of the block size); selection exactly equal on tie-heavy
  integer inputs (fp32 and fp16) with several chunk sizes.
* V100 fwd+bwd, one layer, fp16 (shared card, +-20%): CSA 4k 54 ms (ref 72), 32k 444 ms (ref OOM; ref fwd 879 ms), 128k 2.0 s
  / 10.3 GiB (ref fwd 13.5 s, fwd+bwd OOM). HCA 4k 19 ms (45), 32k 167 ms (381), 128k 1.3 s / 10.3 GiB (ref fwd+bwd OOM).
  No-grad forward at 256k: CSA 4.3 s, HCA 1.6 s; 512k OOM in one layer.

## Decisions / things to know
* Selection: exact reference semantics (ties to the more recent entry) via k-th-value threshold + `_select_kernel`. On the V100
  the indexer dot products run in a cuBLAS fp16 matmul (3-4x faster than Triton's FMA `tl.dot` on Volta), so scores carry
  fp16 rounding there: near-tied (not exactly tied) entries may be chosen differently from the PyTorch reference. Exact
  ties are unaffected (relu zeros stay zeros). Whole-model runs with kernels on vs off differ at ~1e-3 in gradients for the
  same reason (a 1e-7 upstream difference can flip a near-tie): the layer tests are the strict ones.
* Backward gradients of E and the window tokens use atomics: not bitwise reproducible (forward is).
* Cached decoding and chunked prefill (`past > 0`) use the reference path. A long chunked prefill is therefore O(T * N) per
  chunk; extending the kernels with a position offset is straightforward (window tokens = cache tail) but not done.
* The indexer KL is chunked (8192 queries) + checkpointed: costs one extra score recompute in backward, saves ~1 GiB at 128k.
* Memory above ~128k in training is dominated by activations outside the kernels (fp32 QK-norm saves, q-sized fp32 RoPE
  gradients; `norms.py` / `rotary.py`, not touched). With per-layer checkpointing 128k fits a 16 GB V100; 256k+ needs those
  parts fused or context parallelism (not in this component).
* Tile sizes (TILES) were swept by hand on V100 and 3060; a wrong choice on Volta is 10-20x slower, so do not change casually.
  Not tuned for A100/H100.

## Unverified
* Training inside the real trainer (kernels + gradient checkpointing + fp16 loss scaling): only layer / tiny-model tests.
* bf16 inputs on Ampere+ (code path exists, untested); batch > 1 beyond the tests' B = 2; Hopper/Blackwell.
* The quadratic indexer at 512k (extrapolated ~4.3 s per layer forward; not run, the layer's other activations OOM first).

## Wiring other components need
* Trainer: nothing required (automatic). Use per-layer gradient checkpointing for long sequences. If a context-parallel path is
  added, it must call the kernels per shard with the full entry set (they assume entries cover positions from 0).
