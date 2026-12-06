"""Engram tables in host memory: only the rows a batch reads go to the GPU.

The Engram tables (engram.py; 3 x 491,520 x 64 = 94.4M parameters by default, and possibly far more later) are read
sparsely: a batch of 3 x 4,096 tokens touches about one row in ten. With config.engram_offload the tables stay in host
memory as fp32 master weights, their Adam moments next to them, and HostEngramStore moves only the touched rows:

    prefetch(next batch)   the rows depend on the token ids alone, so they are found on the CPU ahead of the step
                           (EngramMemory.bucket_ids_for, then torch.unique) and gathered on a background thread
                           into a pinned buffer, which goes to the GPU on a side stream;
    forward                each training forward of the model reads its micro-batch's rows from that buffer
                           (exactly the values of the plain lookup) through _RowGather;
    backward               _RowGather's backward sums the gradient of every distinct row into one fp32 buffer
                           [rows, engram_dim], micro-batch after micro-batch;
    step()                 the row gradients are summed over the ranks (reduce_grads, below), copied to pinned host
                           memory on the side stream, and a sparse Adam/AdamW updates those rows in host memory, on
                           the background thread, with multi-threaded torch CPU ops.

One background thread runs every host job (planning, gathering, updating) in the order submitted, so a gather never
sees a half-updated table. `staleness` decides what a prefetched step sees:

    0 (synchronous, the default): a step's rows are gathered only after the previous step's update, so training is
       exactly that of the in-GPU tables under the sparse update rule below. The update and the gather overlap the
       rest of the optimizer step on the GPU; the next forward waits for whatever is left.
    1: rows are gathered as soon as prefetch() is called. Called for step k + 1 before step k's forward (the intended
       use), the gather runs during step k's forward and backward and step k's update during step k + 1's, nothing is
       left on the critical path, and the rows step k + 1 shares with step k miss step k's update (read one step
       stale). At most one step may be prefetched ahead of the one training.

Sparse update rule (for rows, `_adam`): a row's Adam moments, step count and weight decay advance only on the steps
that read it (LazyAdam). Each row keeps its own step count for the bias correction, so a row read for the first time at
step 10,000 gets the same first update as at step 1 (with the global count its first update would be ~3x the
learning rate). Decoupled weight decay w *= 1 - lr * weight_decay is applied to a row when it is updated, not on the
steps between (dense AdamW decays every row every step, and keeps moving untouched rows on their old momentum; neither
is worth touching the whole table for). On a row's first update this is exactly torch.optim.AdamW.

Several ranks (DDP): every rank keeps a full replica of the tables and moments and applies the same update, so the
replicas stay bit-identical. The ranks read different rows, so before the update (reduce_grads, on the main thread,
where the collectives are ordered like DDP's own) they agree on the union of their rows: all_gather the row counts, then
the sorted row ids padded to the longest, take the sorted union; each rank scatters its gradients into a zero buffer
over the union, one all_reduce sums them, and the sum is divided by the world size (`average`, as DDP averages the
dense gradients). This costs traffic in proportion to the rows touched, never to the table size. The collectives run
on the process group's device (NCCL: the GPU, before the copy to the host; gloo: wherever the store's device is).
"""

import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .documents import has_boundaries, positions as document_positions
from .engram import EngramMemory


class _RowGather(torch.autograd.Function):
    """rows[inverse] forward; backward adds the gradient of each of the distinct rows into `grad` (fp32 [U, dim], a
    side effect: nothing flows back into `rows`, which is not a parameter)."""

    @staticmethod
    def forward(ctx, rows, inverse, grad):
        ctx.save_for_backward(inverse)
        ctx.grad = grad
        return F.embedding(inverse, rows)

    @staticmethod
    def backward(ctx, g):
        (inverse,) = ctx.saved_tensors
        # The sorted (deterministic) embedding backward, as the plain table's, in fp32 whatever the rows' dtype.
        ctx.grad += torch.ops.aten.embedding_dense_backward(g.float(), inverse, ctx.grad.shape[0], -1, False)
        return None, None, None


class _Step:
    """One optimizer step's worth of micro-batches: the rows they read and, once gathered, those rows on the device."""

    def __init__(self, shapes, ids, has_docs):
        self.shapes, self.ids, self.has_docs = shapes, ids, has_docs   # ids: CPU, kept only for BUDGIE2_ENGRAM_CHECK
        self.sample_pos = None                 # likewise (BUDGIE2_ENGRAM_CHECK)
        self.planned = self.gathered = None    # futures of the background jobs
        self.rows = self.inverse = None        # sorted distinct global row ids [U]; per micro-batch [B, T, K] into rows
        self.dev_rows = self.dev_inverse = self.dev_row_ids = self.ready = None
        self.grad = self.reduced = None
        self.consumed = 0


class HostEngramStore:
    """The trainer of an offloaded model's Engram tables (see the module docstring for the scheme).

    model: the model, or any module holding exactly one EngramMemory, built with config.engram_offload=True. The tables
    move to host memory (fp32) and stop requiring gradients, so `[p for p in model.parameters() if p.requires_grad]`
    leaves them out of the dense optimizer; under DDP pass `ignored_parameter_names` to
    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model before wrapping.
    device: where the model runs (rows and their gradients live there). torch.device("cpu") runs everything on the host
    (tests). dtype: the rows' dtype on the device (float16 halves the copies of an fp16 model; the master stays fp32,
    gradients are summed in fp32). lr, betas, eps, weight_decay: Adam(W), lr overridable per step(). process_group:
    the ranks to sum gradients over (default: the default group when torch.distributed is initialized). threads: the
    background thread's torch CPU threads (OpenMP's count is per thread, so the main thread keeps its own; 8 measured
    as fast as 44 on the 88-core host, and three ranks share it). profile: time
    the copies with CUDA events (adds synchronizations; for measurements only). Times and byte counts of the last
    step's jobs are in `self.stats`.
    """

    def __init__(self, model, device, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, staleness=0,
                 dtype=torch.float32, process_group=None, average=True, threads=8, profile=False):
        found = [m for m in model.modules() if isinstance(m, EngramMemory)]
        if len(found) != 1:
            raise ValueError(f"expected one EngramMemory in the model, found {len(found)}")
        if staleness not in (0, 1):
            raise ValueError(f"staleness must be 0 or 1, not {staleness}")
        self.engram = found[0]
        self.engram.attach(self)
        tables = self.engram.tables
        self.ignored_parameter_names = [n for n, p in model.named_parameters(remove_duplicate=False)
                                        if any(p is t.weight for t in tables)]
        self.device, self.dtype = torch.device(device), dtype
        self.cuda = self.device.type == "cuda"
        if self.cuda and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.lr, (self.beta1, self.beta2), self.eps, self.weight_decay = float(lr), betas, float(eps), float(weight_decay)
        self.staleness, self.average, self.profile = staleness, average, profile
        n_rows, dim = len(tables) * self.engram.buckets, tables[0].embedding_dim
        self.dim = dim
        self.exp_avg = torch.zeros(n_rows, dim)
        self.exp_avg_sq = torch.zeros(n_rows, dim)
        self.steps = torch.zeros(n_rows, dtype=torch.int32)      # per-row update count, for the bias correction
        if process_group is None and dist.is_available() and dist.is_initialized():
            process_group = dist.group.WORLD
        self.group = process_group
        self.world = dist.get_world_size(process_group) if process_group is not None else 1
        self.check_ids = os.environ.get("BUDGIE2_ENGRAM_CHECK", "") not in ("", "0")
        self._side = torch.cuda.Stream(self.device) if self.cuda else None
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="engram-offload", initializer=torch.set_num_threads,
                                        initargs=(threads,))
        self._queue = deque()      # prefetched steps not yet training, in order
        self._current = None       # the step whose micro-batches the forwards are reading
        self._updates = []         # futures of submitted updates (their errors surface on the main thread)
        self.stats = {}

    # ------------------------------------------------------------------ prefetch

    def prefetch(self, ids, document_starts=None):
        """Stage the next optimizer step: ids, one CPU tensor [B, T] or a list of them (one per micro-batch, in the
        order the forwards will run), and their document_starts (same shapes, or None) exactly as the model will get
        them. Returns at once; the rows are found and gathered on the background thread."""
        if torch.is_tensor(ids):
            ids, document_starts = [ids], [document_starts]
        document_starts = list(document_starts) if document_starts is not None else [None] * len(ids)
        # As the model does: starts with no document after position 0 are no document masking (same rows, no argument).
        sample_pos = [document_positions(d.cpu()) if has_boundaries(d) else None for d in document_starts]
        self._enqueue([i.cpu() for i in ids], sample_pos)

    def _enqueue(self, ids, sample_pos):
        if self.staleness and (self._current is not None) + len(self._queue) > 1:
            raise RuntimeError("staleness=1 allows one step prefetched ahead of the step training, not more")
        step = _Step([tuple(i.shape) for i in ids], ids if self.check_ids else None, [s is not None for s in sample_pos])
        step.sample_pos = sample_pos if self.check_ids else None
        step.planned = self._pool.submit(self._plan, step, ids, sample_pos)
        # Synchronous: gather only once every earlier step's update is queued before it (else in step()).
        if self.staleness or (self._current is None and not self._queue):
            self._submit_gather(step)
        self._queue.append(step)

    def _plan(self, step, ids, sample_pos):
        """Background: the distinct rows of all the step's micro-batches, and each micro-batch's indices into them."""
        t0 = time.perf_counter()
        row_ids = [self.engram.bucket_ids_for(i, s) for i, s in zip(ids, sample_pos)]
        rows, inverse = torch.unique(torch.cat([r.reshape(-1) for r in row_ids]), sorted=True, return_inverse=True)
        step.rows = rows
        step.inverse = [part.view(r.shape) for part, r in zip(inverse.split([r.numel() for r in row_ids]), row_ids)]
        if self.cuda:
            step.rows, step.inverse = rows.pin_memory(), [i.pin_memory() for i in step.inverse]
        self.stats.update(plan_s=time.perf_counter() - t0, rows=len(rows), lookups=sum(r.numel() for r in row_ids))

    def _submit_gather(self, step):
        step.gathered = self._pool.submit(self._gather, step)

    def _gather(self, step):
        """Background: the step's rows from the host tables into a pinned buffer, then onto the device (side stream)."""
        step.planned.result()
        t0 = time.perf_counter()
        host = torch.empty(len(step.rows), self.dim, dtype=self.dtype, pin_memory=self.cuda)
        self.engram.gather_host_rows(step.rows, out=host)
        self.stats["gather_s"] = time.perf_counter() - t0
        self.stats["h2d_bytes"] = host.nbytes + sum(i.nbytes for i in step.inverse)
        if not self.cuda:
            step.dev_rows, step.dev_inverse, step.dev_row_ids = host, step.inverse, step.rows
            return
        with torch.cuda.device(self.device), torch.cuda.stream(self._side):
            start = torch.cuda.Event(enable_timing=True) if self.profile else None
            if start is not None:
                start.record(self._side)
            step.dev_rows = host.to(self.device, non_blocking=True)
            step.dev_inverse = [i.to(self.device, non_blocking=True) for i in step.inverse]
            if self.world > 1:                       # the union of rows across ranks is formed on the device
                step.dev_row_ids = step.rows.to(self.device, non_blocking=True)
                self.stats["h2d_bytes"] += step.rows.nbytes
            step.ready = torch.cuda.Event(enable_timing=self.profile)
            step.ready.record(self._side)
        if start is not None:
            step.ready.synchronize()
            self.stats["h2d_s"] = start.elapsed_time(step.ready) / 1000

    # ------------------------------------------------------------------ forward / backward

    def memory(self, ids, sample_pos=None):
        """EngramMemory's training forward: the memory vectors [B, T, out_dim] of the next prefetched micro-batch,
        with gradients to this store. Without a prefetched step the rows are gathered now (synchronously)."""
        step = self._current
        if step is None:
            if not self._queue:
                self._enqueue([ids.cpu()], [None if sample_pos is None else sample_pos.cpu()])
            step = self._activate()
        if step.consumed == len(step.shapes):
            raise RuntimeError(f"all {len(step.shapes)} prefetched micro-batches of this step were used: call step() "
                               "before the next training forward")
        i = step.consumed
        if tuple(ids.shape) != step.shapes[i]:
            raise ValueError(f"micro-batch {i}: ids {tuple(ids.shape)}, prefetched {step.shapes[i]}")
        if sample_pos is not None and not step.has_docs[i]:
            raise ValueError(f"micro-batch {i} has document_starts, but none were prefetched with it")
        if sample_pos is None and step.has_docs[i]:
            # The prefetched rows hide each document's history from the next one's first tokens; a forward without
            # document_starts would read other rows and the tables would be trained on the wrong ones.
            raise ValueError(f"micro-batch {i} was prefetched with document_starts, but the forward has none")
        if step.ids is not None and not torch.equal(ids.cpu(), step.ids[i]):
            raise ValueError(f"micro-batch {i}: ids differ from the prefetched ones (BUDGIE2_ENGRAM_CHECK)")
        if step.sample_pos is not None and sample_pos is not None and not torch.equal(sample_pos.cpu(), step.sample_pos[i]):
            raise ValueError(f"micro-batch {i}: document_starts differ from the prefetched ones (BUDGIE2_ENGRAM_CHECK)")
        step.consumed += 1
        return _RowGather.apply(step.dev_rows, step.dev_inverse[i], step.grad).reshape(*ids.shape, -1)

    def _activate(self):
        """The next prefetched step becomes the training one: wait for its gather, order its copies before the
        compute stream's use, and zero its gradient buffer."""
        step = self._queue.popleft()
        if step.gathered is None:
            raise RuntimeError("the step's rows were never gathered: call step() after each step's backward")
        t0 = time.perf_counter()
        step.gathered.result()
        self.stats["wait_s"] = time.perf_counter() - t0
        if self.cuda:
            main = torch.cuda.current_stream(self.device)
            main.wait_event(step.ready)
            # Allocated on the side stream, read on the main one: keep the allocator from reusing them too early.
            for t in (step.dev_rows, *step.dev_inverse, *([step.dev_row_ids] if self.world > 1 else [])):
                t.record_stream(main)
        step.dev_rows.requires_grad_(True)      # puts _RowGather on the tape; it never receives a gradient
        step.grad = torch.zeros(len(step.rows), self.dim, device=self.device)
        self._current = step
        return step

    # ------------------------------------------------------------------ update

    def _require_current(self):
        if self._current is None:
            raise RuntimeError("no step is training (no training forward since the last step())")
        return self._current

    def reduce_grads(self):
        """Sum the row gradients over the ranks (module docstring), once per step; a no-op on one rank. A collective:
        every rank calls it at the same point (grad_norm_sq and step call it if the trainer has not)."""
        step = self._require_current()
        if step.reduced is not None:
            return
        if self.world == 1:
            step.reduced = (step.rows, step.grad)
            return
        ids, grad = step.dev_row_ids, step.grad
        count = torch.tensor([len(ids)], device=grad.device)
        counts = [torch.zeros_like(count) for _ in range(self.world)]
        dist.all_gather(counts, count, group=self.group)
        most = max(int(c) for c in counts)
        padded = torch.full((most,), -1, dtype=ids.dtype, device=grad.device)
        padded[: len(ids)] = ids
        everyone = [torch.empty_like(padded) for _ in range(self.world)]
        dist.all_gather(everyone, padded, group=self.group)
        union = torch.cat(everyone)
        union = torch.unique(union[union >= 0])
        summed = grad.new_zeros(len(union), self.dim)
        summed.index_copy_(0, torch.searchsorted(union, ids), grad)
        dist.all_reduce(summed, group=self.group)
        if self.average:
            summed /= self.world
        step.reduced = (union, summed)
        self.stats["union_rows"] = len(union)

    def grad_norm_sq(self):
        """Squared L2 norm of this step's (reduced) row gradients, a 0-dim fp32 tensor on the device, for the global
        gradient norm of clipping. The same on every rank."""
        self.reduce_grads()
        return self._current.reduced[1].square().sum()

    def step(self, lr=None, grad_scale=1.0, skip=False):
        """End the step: reduce the row gradients, multiply them by `grad_scale` (a float or a 0-dim tensor on the
        device: 1 / loss scale times the clipping factor), and update the rows on the background thread with
        learning rate `lr` (default: the store's). skip=True (non-finite gradients) drops them. Returns at once."""
        step = self._require_current()
        if step.consumed != len(step.shapes):
            raise RuntimeError(f"step() after {step.consumed} of the {len(step.shapes)} prefetched micro-batches")
        self.reduce_grads()
        self._current = None
        self._check_updates()
        if not skip:
            ids, grad = step.reduced
            ready = None
            if self.cuda:
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.device))
            self._updates.append(self._pool.submit(self._update, ids, grad, ready, self.lr if lr is None else float(lr),
                                                   grad_scale))
        step.dev_rows = step.dev_inverse = step.dev_row_ids = step.grad = step.reduced = None
        if not self.staleness and self._queue and self._queue[0].gathered is None:
            self._submit_gather(self._queue[0])

    def _update(self, ids, grad, ready, lr, scale):
        """Background: the reduced gradients to pinned host memory (side stream, after the compute stream's `ready`),
        then the sparse Adam update. The device tensors are held until the copy is done, so their memory is not
        reused before."""
        t0 = time.perf_counter()
        if self.cuda:
            with torch.cuda.device(self.device), torch.cuda.stream(self._side):
                self._side.wait_event(ready)
                start = torch.cuda.Event(enable_timing=True) if self.profile else None
                if start is not None:
                    start.record(self._side)
                g = torch.empty(grad.shape, dtype=torch.float32, pin_memory=True)
                g.copy_(grad, non_blocking=True)
                if ids.is_cuda:
                    ids = torch.empty(ids.shape, dtype=ids.dtype, pin_memory=True).copy_(ids, non_blocking=True)
                if torch.is_tensor(scale) and scale.is_cuda:
                    scale = torch.empty((), dtype=scale.dtype, pin_memory=True).copy_(scale, non_blocking=True)
                done = torch.cuda.Event(enable_timing=self.profile)
                done.record(self._side)
            done.synchronize()
            if start is not None:
                self.stats["d2h_s"] = start.elapsed_time(done) / 1000
            self.stats["d2h_bytes"] = g.nbytes + ids.nbytes
        else:
            g = grad.float().clone()
        del grad
        self.stats["copy_wait_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        scale = float(scale)
        if scale != 1.0:
            g.mul_(scale)
        self._adam(ids, g, lr)
        self.stats["update_s"] = time.perf_counter() - t1

    @torch.no_grad()
    def _adam(self, ids, g, lr):
        """Sparse Adam(W) on rows `ids` (sorted global row ids) with gradients g [len(ids), dim] (see the module
        docstring for the rule); otherwise the arithmetic of torch.optim.AdamW."""
        t = self.steps.index_select(0, ids).add_(1)
        self.steps.index_copy_(0, ids, t)
        m = self.exp_avg.index_select(0, ids).lerp_(g, 1 - self.beta1)
        v = self.exp_avg_sq.index_select(0, ids).mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
        self.exp_avg.index_copy_(0, ids, m)
        self.exp_avg_sq.index_copy_(0, ids, v)
        t = t.double()
        bias1 = 1 - self.beta1 ** t
        bias2_sqrt = (1 - self.beta2 ** t).sqrt()
        denom = v.sqrt_().div_(bias2_sqrt.float()[:, None]).add_(self.eps)
        update = m.div_(denom).mul_((lr / bias1).float()[:, None])
        n = self.engram.buckets
        cuts = torch.searchsorted(ids, torch.arange(1, len(self.engram.tables)) * n).tolist()
        for j, (lo, hi) in enumerate(zip([0, *cuts], [*cuts, len(ids)])):
            if hi == lo:
                continue
            w, local = self.engram.tables[j].weight, ids[lo:hi] - j * n
            rows = w.index_select(0, local)
            if self.weight_decay:
                rows.mul_(1 - lr * self.weight_decay)
            w.index_copy_(0, local, rows.sub_(update[lo:hi]))

    def _check_updates(self):
        """Raise a failed background update's error on the main thread."""
        for f in [f for f in self._updates if f.done()]:
            self._updates.remove(f)
            f.result()

    # ------------------------------------------------------------------ housekeeping

    def synchronize(self):
        """Wait for every background job (call before reading or saving the tables, e.g. for a checkpoint)."""
        self._pool.submit(lambda: None).result()
        self._check_updates()

    def state_dict(self):
        """The Adam state (host tensors). The weights themselves are the model's (EngramMemory.tables)."""
        self.synchronize()
        return {"exp_avg": self.exp_avg, "exp_avg_sq": self.exp_avg_sq, "steps": self.steps}

    def load_state_dict(self, state):
        self.synchronize()
        for key in ("exp_avg", "exp_avg_sq", "steps"):
            getattr(self, key).copy_(state[key])

    def close(self):
        """Finish the background jobs and detach from the model (its evaluation forwards still gather the rows they need; a training forward needs a new store)."""
        self.synchronize()
        self._pool.shutdown()
        if self.engram._store is not None and self.engram._store() is self:
            self.engram._store = None
