# Engram host offload

`config.engram_offload = True` keeps the Engram tables (3 x 491,520 x 64 = 94.4M parameters; far more is possible)
and their Adam state in host memory. The GPU only ever holds the rows a step reads (about one in ten at
3 x 4,096 tokens, fewer for a bigger table). Code: `engram_offload.py` (`HostEngramStore`), `engram.py`
(`EngramMemory`). The default (`engram_offload=False`) path is untouched and bit-identical.

## Why it works

Which rows a token reads depends on the token ids alone (n-gram hashes), not on the activations. So the trainer
knows the rows of step k + 1 before step k has finished, and can find, gather and copy them in the background.
`EngramMemory.bucket_ids_for(ids, sample_pos)` computes them from the ids (CPU or GPU, row ids over all tables:
row r of order j's table = `j * engram_buckets + r`).

## Data flow

```
prefetch(ids)        main thread: returns at once
  background thread  plan:   bucket_ids_for -> torch.unique(sorted) -> rows [U], inverse [B, T, 24] per micro-batch
                     gather: rows from the fp32 host tables -> pinned buffer (fp32, or fp16 with dtype=)
                     H2D:    pinned buffer -> GPU on a side CUDA stream (+ an event the compute stream waits on)
forward              EngramMemory.forward -> store.memory(): rows[inverse] through _RowGather (an autograd
                     Function); values are exactly the plain lookup's
backward             _RowGather.backward adds the fp32 gradient of each distinct row into one [U, 64] buffer
                     (summed over micro-batches); nothing is allocated at table size
step()               reduce over ranks (below) -> D2H of [U, 64] fp32 on the side stream -> sparse Adam(W) on the
                     background thread, torch CPU ops, in place on the host tables and moments
```

One background thread runs every host job in submission order, so a gather never sees a half-updated table.
Model tables are not model parameters any more once attached: `requires_grad` is off, so the dense optimizer, DDP and
gradient clipping skip them (`store.ignored_parameter_names` for DDP's `_set_params_and_buffers_to_ignore_for_model`;
`store.grad_norm_sq()` adds their share to a global norm). `.to(device)`, `.half()` and the like leave the tables on
the host in fp32 (`EngramMemory._apply`), so the whole table never touches the GPU, not even at init.

## Trainer wiring (call order per optimizer step)

```python
model = Budgie2ForCausalLM(Budgie2Config(engram_offload=True)).to(device)
store = HostEngramStore(model, device, lr=..., betas=..., eps=..., weight_decay=..., staleness=0,
                        dtype=torch.float16)          # rows go to the GPU in fp16; the master stays fp32
dense = [p for p in model.parameters() if p.requires_grad]      # the optimizer for everything else
store.prefetch(ids_of_step_0, starts_of_step_0)       # CPU tensors, one per micro-batch (list) or a single [B, T]

for k in range(steps):
    store.prefetch(ids_of_step_k1, starts_of_step_k1)  # before this step's forward, for either staleness
    for micro in micro_batches:                        # forwards run in the prefetched order
        loss = model(ids, labels=..., document_starts=...).loss * loss_scale
        loss.backward()
    norm_sq = dense_norm_sq + store.grad_norm_sq()     # optional; DDP: a collective, same point on every rank
    dense_optimizer.step()                             # the dense step
    store.step(lr=lr_k, grad_scale=inv_scale * clip)   # float or 0-dim device tensor; skip=True drops a bad step
```

With staleness 0 the plan (about 0.1 s of hashing and `torch.unique`) is found at `prefetch` time but the gather is
held back until `step()` has queued the update, so the rows always carry the previous update; calling `prefetch`
before the forward therefore hides the plan behind the GPU compute. Calling it after `step()` also works, but then the
plan queues behind the update on the background thread and lands on the critical path.

`prefetch` takes the micro-batches' ids exactly as the model will receive them (and `document_starts`, which fix the
Engram history at document boundaries). `memory()` checks the shapes, and that `document_starts` were given to the forward exactly when they were prefetched
(starts that mark no document after position 0 count as none, as in the model), and with `BUDGIE2_ENGRAM_CHECK=1`
also the ids and the starts, against the prefetched step; it raises on a mismatch. A training forward with nothing prefetched falls back to a
synchronous gather. Evaluation, `generate` and any forward under `no_grad` or in `eval()` gather the needed rows on
demand (`EngramMemory._gather_now`, fp32, no gradient), after `store.synchronize()`; the cache/decode path is unchanged.
Before saving the model or reading the tables call `store.synchronize()`; the Adam state is `store.state_dict()` /
`load_state_dict()` (host tensors `exp_avg`, `exp_avg_sq`, per-row `steps`).

## Staleness

* `staleness=0` (default, synchronous): a step's rows are gathered only after the previous step's update is queued, so
  training equals in-GPU tables under the sparse rule below. The CPU update and the next gather run while the GPU does
  the rest of the optimizer step; the next forward waits for what is left (`stats["wait_s"]`).
* `staleness=1`: rows are gathered as soon as `prefetch` is called (call it for step k + 1 before step k's forward):
  gather and H2D run during step k's compute, step k's update during step k + 1's. Nothing is on the critical path,
  but the rows step k + 1 shares with step k are read before step k's update (one step stale). At most one step may
  be prefetched ahead.

## Sparse update rule

LazyAdam: a row's moments, step count and decay advance only on steps that read it. Each row has its own step count
for the bias correction, so a row first read at step 10,000 gets the same first update as at step 1 (a global count
would make it ~3x larger). Decoupled weight decay `w *= 1 - lr * weight_decay` is applied when a row is updated, not on
the steps between: dense AdamW would decay every row every step (and move unread rows on old momentum), which means
touching the whole table. On a row's first update this is exactly `torch.optim.AdamW`; the tests check this against a
dense AdamW for the rows read and that unread rows (weights, moments, counts) do not change. Note the consequence for
rarely read rows: they decay slower and keep momentum frozen rather than drifting. With `weight_decay=0` (the usual
setting for embedding-like tables) the only difference from dense Adam is that unread rows do not keep moving on stale
momentum.

## Several ranks (DDP)

Every rank keeps a full replica of tables and moments and applies the same update, so replicas stay bit-identical.
Ranks read different rows, so `reduce_grads()` (called by `grad_norm_sq()` and `step()`, a collective) does, on the
process group's device (NCCL: the GPU, before the D2H copy):

1. `all_gather` the row counts, then the sorted row ids padded to the longest;
2. the sorted union of rows; each rank scatters its [U, 64] gradient into a zero buffer over the union;
3. one `all_reduce` sums it, divided by the world size (`average=True`, as DDP averages the dense gradients).

Traffic is proportional to the rows touched (a few MB), never to the table size. The alternative (gather to rank 0,
update, broadcast rows) needs a second collective and a rank-0 hot spot; replicas are cheap in host RAM (94.4M x 12
bytes = 1.1 GB per rank plus the pinned buffers). Tested with two gloo processes on the CPU
(`tests/test_engram_offload.py::test_two_gloo_ranks_equal_one_process_on_both_batches`): replicas bit-identical, equal
to one process on both batches with the loss averaged.

## Bigger tables

The host tables cost 12 bytes per parameter (weights + two moments) plus 4 per row for the count; the per-step
traffic grows with the rows touched, not with the table. Once the table is large enough that nearly every row is
touched sparsely, the ids per step stay about 3 x 4,096 x 24 = 295k lookups, so the unique-row copies are bounded by
that (295k x 64 x 2 bytes = 38 MB fp16 H2D, 75 MB fp32 gradient D2H).

## Environment switches

`BUDGIE2_ENGRAM_CHECK=1` verifies at every forward that the ids and document starts equal the prefetched ones.

## Measurements

`tools/bench_engram_offload.py` on the V100 at nvidia-smi index 3, batch 3 x 4,096 real text (Budgie 1 documents
retokenized with the Budgie 2 tokenizer, document starts), default 94.4M-parameter tables, 8 CPU threads for the store,
rows sent as fp16. The rest of the model is stood in for by GPU matmul work (400 ms forward + backward, 100 ms dense
optimizer, scaled by the card's clocks), so step times show only what the offload adds. The host was heavily loaded
by other jobs (load average 100+ on 88 cores, other tests, a trainer on the same GPU's lock), so CPU times are upper
bounds.

| per step (mean of 20) | Engram on GPU, fused AdamW | offload, staleness 1 | offload, staleness 0 |
|---|---|---|---|
| step time | 451.7 ms | 436.8 ms | 555.8 ms |
| no-Engram baseline | 431.4 ms | | |
| Engram cost over baseline | +20.3 ms | +5.4 ms | +124 ms |
| peak GPU memory (Engram part, whole run) | 1,652 MiB | 487 MiB | 430 MiB |

* Distinct rows per step: 232,256 of 1,474,560 (15.8%) from 294,912 lookups. Offloaded GPU memory is the rows
  (fp16 30 MiB) plus their fp32 gradient (57 MiB) plus the [3, 4096, 1536] memory vectors that exist in the plain path
  too; the saving is about 1.2 GiB at the default size (table 360 MiB + two moments 720 MiB + gradient 360 MiB, less the
  touched-row buffers), and grows linearly with the table.
* Plan (`bucket_ids_for` + `torch.unique`): 50-77 ms, gather into pinned memory: 16-19 ms, H2D 32 MB: 5.0 ms,
  backward D2H 61 MB: 8.8 ms, CPU sparse Adam update of 232k rows: 160-182 ms. All on the background thread.
* staleness 1 hides all of it (the forward waited 0.01-1 ms for its rows): the cost over the no-Engram baseline,
  +5 ms, is lower than that of the GPU-resident tables' own optimizer (+20 ms). The CPU update (about 0.17 s) must
  finish within a step; real steps are many seconds, so there is a large margin.
* staleness 0 pays what remains of plan + update + gather after the dense optimizer step: here +124 ms because the
  stand-in optimizer is only 100 ms. In a real step the dense optimizer takes longer (and the update starts as soon as
  the gradient is copied), so expect the wait to shrink toward zero; measure it in the real trainer (`stats["wait_s"]`).
* 8 threads are enough: 44 threads was slower (1,089 ms vs 508 ms stale, in the first run, under load) since three
  ranks share one host and OpenMP oversubscribes.
