# NOTES: Engram host offload (branch wt/engram)

## What was built
Engram tables (3 x 491,520 x 64) plus Adam state in host RAM; only the rows a batch reads go to the GPU. User docs:
`docs/engram-offload.md` (scheme, call order, staleness, update rule, DDP design, measurements).

* `engram_offload.py` (new): `HostEngramStore` (fp32 master tables stay in the model's `EngramMemory.tables` on the host;
  Adam moments `exp_avg`, `exp_avg_sq` and per-row `steps` in host tensors), background thread for plan/gather/update,
  `_RowGather` autograd function (backward gives the gradient of the unique rows only), `reduce_grads` (DDP union
  all-reduce), `grad_norm_sq`, `step(lr, grad_scale, skip)`, `state_dict`/`load_state_dict`, `synchronize`, `close`.
* `engram.py` (edited): `EngramMemory.bucket_ids_for(ids, sample_pos)` (CPU-callable), `row_ids`, `gather_host_rows`,
  `_gather_now` (on-demand gradient-free gather for eval/decode), `attach`, `_apply` override (offloaded tables ignore
  `.to()/.half()`), forward branches on `offload`; the default path is the old code, bit-identical.
* `configuration_budgie2.py` (edited, 3 lines): `engram_offload=False`.
* `tests/test_engram_offload.py` (new, 13 tests, 2 need a GPU), `tools/bench_engram_offload.py` (new).

## Config / env
`engram_offload` (bool, default False). Env: `BUDGIE2_ENGRAM_CHECK=1` verifies forward ids equal the prefetched ids.
HostEngramStore args: device, lr, betas, eps, weight_decay, staleness (0|1), dtype (rows on the GPU), process_group,
average, threads (8), profile.

## How to run
Trainer call order is in docs/engram-offload.md ("Trainer wiring"). Benchmark:
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 python tools/bench_engram_offload.py [--profile] [--threads 8]`.

## Decisions
* Sparse rule = LazyAdam with per-row step count; decoupled weight decay applied only to the rows updated (dense AdamW
  would touch the whole table). With the first update of a row it equals torch AdamW exactly (tested).
* Staleness 0 (default): exact vs GPU-resident tables under that rule; staleness 1: rows read before the previous
  step's update, nothing on the critical path.
* DDP: every rank holds a full replica and applies the identical update; row gradients are summed via an index union
  (all_gather ids, scatter into union buffer, one all_reduce, divide by world). Cost scales with rows touched.

## Tests
Offload tests (CPU): 11 passed, 2 skipped (GPU). GPU tests on the V100 (index 3): 2 passed. Rest of the CPU suite:
181 passed, 33 skipped in total with the offload file (main: 170 passed, 31 skipped; +11 passed, +2 skipped).

Measured on the V100 (idx 3), batch 3 x 4096, host under heavy load: step overhead over no-Engram +5.4 ms
(staleness 1) vs +20.3 ms for GPU-resident tables with fused AdamW; staleness 0 +124 ms with a 100 ms stand-in dense
optimizer. Rows/step 232,256 (15.8%); plan 50-77 ms, gather 16-19 ms, H2D 32 MB 5.0 ms, D2H 61 MB 8.8 ms, CPU update
160-182 ms (background). GPU memory 1,652 MiB -> 430-487 MiB.

## Unverified
* Not run inside a real trainer (no trainer exists yet in this repo): the stand-in compute is synthetic. staleness 0's
  real wait depends on the real dense optimizer time.
* NCCL path of `reduce_grads` (GPU collectives) is untested; only gloo on CPU was tested (2 ranks).
* Quality effect of staleness 1 and of LazyAdam vs dense Adam is not measured.
* Gradient clipping: `grad_norm_sq()` is provided but the trainer must add it to the dense norm and pass the clip
  factor through `grad_scale`.
* fp16 rows (`dtype=torch.float16`) are a rounding of the fp32 master: forward then differs from the fp32 plain lookup
  by fp16 rounding (the tests use fp32).
* CPU timings are upper bounds (load 100+ during runs).

## Wiring needed
* Trainer: build model with `engram_offload=True`; `HostEngramStore(model, device, ...)`; exclude the tables from the
  dense optimizer (they have `requires_grad=False`); DDP `_set_params_and_buffers_to_ignore_for_model(model,
  store.ignored_parameter_names)` before wrapping; call prefetch/step in the documented order; call
  `store.synchronize()` before checkpointing and save `store.state_dict()` and the tables (model state_dict contains them).
* Data pipeline must hand the trainer CPU ids (and document_starts) one step ahead.
* Data/KD: nothing. Engram hashes the raw token ids (the vocab_order permutation only affects the adaptive embedding),
  so `prefetch` takes the same ids as `model(ids)`.
