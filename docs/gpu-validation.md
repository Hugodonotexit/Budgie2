# GPU validation of the fast paths (2026-12-06)

What was run on the V100s (and the 3060) to check the fast paths at Budgie 2's real shapes, what it found and fixed,
and what was measured about the two speed extras that were evaluated: CUDA-graph capture of the layer stack (adopted as
an option) and host-RAM activation offload (measured, dropped). Only numbers that were measured are given.

## Tools

| tool | what |
|---|---|
| `tools/kda_gpu_check.py layer` / `decode` | one KDA layer (24 heads x 128, chunk 128) through the fast path, the manual path, the plain fp32 path and an fp64 reference: errors of the output, input gradient and every parameter gradient, ms and peak memory; the decode kernel against the eager step |
| `tools/model_gpu_check.py full` / `small` | the default 2.2B model in fp16 forward + backward on real text (loss, peak memory, ms, non-finite gradients); a shallow model of real widths against the CPU path |
| `fused/kda/test_fused.py` | the fused KDA chunk kernels against the fp64 reference (including 24 heads and a document start inside a chunk) and their timing |
| `tools/bench_speed_extras.py` | `graph` (eager vs captured stack), `offload` (recompute plans vs host offload), `pcie`, `overlap`, `saved` (per-layer saved-for-backward MiB and forward ms) |
| `tests/test_kernels.py`, `test_state_scan.py`, `test_compressed_kernels.py`, `test_offload_graph.py`, `test_kd_gpu.py` | GPU tests of the kernels, the state scan, the CSA / HCA kernels, offload and CUDA graphs, the KD teacher |

## Bugs found on the GPU and fixed

* **Liger's RoPE backward read past a batch-expanded cos / sin table** (compressed.py hands it stride-0 tables): NaN or
  garbage in every gradient on the V100. The wrapper makes the tables contiguous (`kernels.py`;
  `test_rope_gradient_with_batch_expanded_tables`).
* **fp64 on a GPU** (precision checks) hit kernels that only take fp32 / fp16: causal-conv1d and the Triton state scan
  now take their dtypes only (`convolution.py`, `gated_delta_manual.py`); the other dtypes use the PyTorch paths.
* **The Triton state scan asserted on states under 32 x 32** (a 16 x 16 state with 32-wide tiles read past M); the tiles
  are now no larger than the state. A probe of a tiny shape used to switch the scan off for the whole process (a
  "Triton state scan unusable" warning, then every real-shape call fell back): shapes the kernel cannot take
  (`state_scan.supports`: both sides >= 16 and powers of two) now use the PyTorch scan for that call only, and only a real
  Triton failure turns the kernel off.
* **The CSA / HCA kernels' first availability check ran inside the first forward** of an activation-checkpointed layer: its
  own backward tripped checkpoint's saved-tensor hooks, the kernels were declared unusable in the original forward and
  then taken in the recompute (`CheckpointError: a different number of tensors was saved`). The self-test now runs in a
  thread of its own, and the trainer runs it before step 0.
* **Mixed fp32 / fp16 inputs to the CSA kernels** (fp32 weights under autocast) crashed `tl.dot`; found in review.
* **Triton kernels compiled by inductor** (`torch.compile` of a layer containing them) typed their Python-float scale
  arguments as fp64, which the loop-carried fp32 softmax state refused (`m_i has initial type fp32 but is re-assigned
  to fp64`); every scalar argument is now cast to fp32 inside the kernels.
* **Host synchronisations in the layer stack** stopped CUDA-graph capture: the CSA window slices (kdagpu: positions are
  known on the host when there is no cache) and the indexer-loss count (a tensor now, divided with `clamp_min(1)`);
  the CSA kernels' `indexer_kl` still returned `int(n)` after the merge of the two branches and stopped the capture with
  `cudaErrorStreamCaptureInvalidated` (found by `torch.cuda.set_sync_debug_mode("error")` over a forward and backward; the
  count is a device tensor now).
* **Offload kept views of freed storages** looking like views of a new tensor at the same address; the offloader now
  holds the storage while a layer's copies are queued (`offload.py`).

## CUDA-graph capture (`cuda_graph.py`)

`cuda_graph.capture_body(model, rows, seq)` captures embedding + Engram + every layer + the final norm + the CSA indexer
loss, forward and backward, as two CUDA graphs (`torch.cuda.make_graphed_callables`). Fixed shape; any other call
(another shape, a cache, document starts, eval, no_grad) runs eagerly. It cannot be combined with layer checkpointing.
`install` / `remove` are the trainer's hook (`TrainConfig.cuda_graphs`, off by default): a capture that fails is
logged and leaves the model eager. The trainer then plans no recompute.

Measured (V100, 4 blocks x 1,024 tokens, fp16, loss scale 32 / 1,024, batch 1, `bench_speed_extras.py graph`, before
the merge): eager 455-457 ms, graphed 365 ms (1.25x; one run with a slow eager step read 587 ms, 1.61x); 2 blocks: 1.10x
at batch 1 and 0.99x at batch 2; 4 blocks x 512 tokens: 1.70x at batch 1, 1.12x at batch 2. The gain is launch overhead,
so it vanishes as the micro-batch grows. In the trainer (3 V100s, 4 x 1,024, 49,152 tokens per step, one row per
micro-batch because nothing is recomputed): 6.4 s / step (7.7k tokens/s) graphed against 11.3 s (4.3k) eager, peak after
capture 7.1 GiB against 10.3 GiB eager; the planned eager step (16 rows, everything recomputed) runs at 5.75 s (8.5k), so
graphs help only where recompute is not an option. Graphed gradients differ from eager ones by what two eager runs
differ by (`tests/test_offload_graph.py`: the atomics in the CSA / HCA and KDA backward kernels make the gradient
non-deterministic, up to ~1.2e-3 relative on the tiny model over 8 runs, ~4e-4 for the embedding; the tests allow 4x the
measured eager noise of each parameter, a real bug being 1e-2 or more). Not measured: graphs at 7 x 2,048 or 10 x 4,096
(they do not fit without recompute).

## Host activation offload (`offload.py`): measured, not used

Saved-for-backward tensors go to pinned host memory on a side stream and come back in backward. PCIe: 6.6 GB/s each way
(1 GiB pinned). Per layer at 4,096 tokens (`bench_speed_extras.py saved`, before the CSA kernels existed): KDA 721 MiB
saved / 12 ms forward, SWA 392 / 5.7, HCA 594 / 23, CSA 1,187 / 41, MQA 373 / 6.8; a block 6.5 GiB / 131 ms, which is
~1 s of PCIe traffic per direction per block against 0.13 s of recompute. One forward + backward at 4 blocks x 1,024, one
row: no checkpointing 474 ms (9.6 GiB), recompute everything 684 ms (4.0 GiB), recompute CSA / HCA / MQA / SWA only 578 ms
(7.3 GiB), offload everything 1,876 ms (3.9 GiB, 7.6 GiB moved per step), offload the CSA / HCA / MQA / SWA layers 788 ms
(7.3 GiB). At 10 blocks x 4,096 offloading everything took 22 s (10.0 GiB peak, 85 GiB moved) against 19.5 s for the
whole recompute step of the trainer. Offload is slower than recompute everywhere it was measured, so the trainer does
not use it (the `"offload"` entry of `DEPTH_SETTINGS` and the built-in `save_on_cpu` hook remain for experiments).

## KDA kernels

`fused/kda/test_fused.py` on the V100 (fp16 matmuls, 24 heads, 4,096 tokens): the fused chunk kernels agree with the
fp64 reference to 2e-4 - 7e-4 relative in every output and gradient (cases: documents with a start inside a chunk and a
carried state, decays at the cap, no document start, 24 heads); recurrence forward + backward 18.0 ms fused against
41.4 ms for the hand-written path. In the trainer the first step logs `KDA {'fused_gate': n}`: the fused gate kernel was
used by every KDA layer.

## GPU test suite

Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 pytest tests` (see the CHANGELOG / the integration report for
the count of the last full run). Known environment limits: `test_compressed_kernels.py::test_long_sequence_smoke[32768-*]`
needs a card with ~5 GiB free (it ran out of memory on a 3060 shared with a teacher server); `test_kd_gpu.py` needs the
Qwen3.5-0.8B copy in the Hugging Face cache.

## Not measured

CUDA graphs at the later stages; graphs with document masking (falls back to eager); offload at the layer subsets chosen by
the recompute planner; whole-run effects of the loss scale on thousands of steps; the KDA decode kernel's speed.
