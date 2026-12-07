"""An exponential moving average of the weights, kept in host memory, sharded like the optimizer (TrainConfig.ema_*).

With a warmup-stable-decay schedule the LR stays at its peak for most of a stage; an average of the recent weights
gives most of what a long LR anneal would (Sanyal et al. 2023, "Early weight averaging"; Hägele et al. 2024), so the
stage ends need only short decays. The EMA is that average, kept continuously:

    every `interval` steps:   ema <- ema + (1 - decay^interval) (w - ema)

which is, to first order, the per-step EMA with `decay` (half-life ln 2 / (1 - decay) steps) sampled every
`interval` steps, so its cost is one device-to-host copy of the weights every `interval` steps.

COST. No GPU memory: each rank keeps fp32 copies of only the parameters it owns under the optimizer's sharding
(optim.Optimizer.owner; a third of the model each on 3 ranks, ~3 GiB of host memory for the full model), copies them
to the host (one fp16 copy, ~1.5 GB at 10 blocks) and folds them in on a background thread. A parameter
that appears later (a growth) starts its average at its current value; old parameters keep theirs.

THE COPY (CUDA weights) goes into one of two pinned (page-locked) host buffers, alternately, on a side stream that first
waits for the compute stream (so it is the weights as the optimizer step left them): pageable memory copies at ~1 GB/s,
which stalled the step by ~0.7 s every `interval` steps at 4 blocks, pinned memory ~12 GB/s and overlapped with the next
forward. The snapshot stays consistent because the only writer of the weights, the optimizer step, first has the compute
stream wait for the copy's event (guard(), a no-op once the copy has finished); the fold thread waits for the same event
before it reads the buffer, and for the previous fold (the averages are folded in order); a buffer is reused only after the
fold that read it has finished. The result is bit for bit what the synchronous copy gave. CPU weights: a synchronous clone.

EVAL. swap_in() puts the EMA weights into the model for an evaluation (the trainer evaluates both): every rank backs up
its weights to host memory, each owner writes its EMA values and broadcasts them (the optimizer's bucketed
broadcast), and restore() copies the backup back. The weights are the same on every rank before and after.

CHECKPOINTS. state_dict() is this rank's shard by parameter name (saved in rank<r>.pt); load_state_dict() takes the
shards of all ranks and keeps the names this rank owns, so a resume on another number of ranks works.
train/average.py writes a checkpoint's EMA as a plain model.
"""

import threading

import torch


class WeightEMA:
    def __init__(self, decay, interval, optimizer):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), not {decay}")
        self.decay, self.interval = float(decay), max(1, int(interval))
        self.avg = {}                # name -> fp32 CPU tensor, the owned parameters only
        self.updates = 0
        self.thread, self.error = None, None
        self._slot_threads = [None, None]      # the fold thread that reads each pinned buffer
        self._pins, self._layout = None, None  # two {dtype: flat pinned buffer}; name -> (dtype, offset, shape)
        self._stream, self._copy_event = None, None
        self.attach(optimizer)

    def attach(self, optimizer):
        """Follow `optimizer` (a new one after a growth): parameters it gives this rank that have no average yet start
        at their current value; averages of parameters this rank no longer owns are dropped."""
        self.wait()
        self.opt = optimizer
        owned = {n: p for n, p, _ in optimizer.owned()}
        self.avg = {n: v for n, v in self.avg.items() if n in owned}
        for n, p in owned.items():
            if n not in self.avg:
                self.avg[n] = p.detach().to("cpu", torch.float32, copy=True)
        self._params = owned
        self._pins = None                      # the owned set may have changed: laid out again
        if owned and all(p.is_cuda for p in owned.values()):
            self._layout_pins()                # now, not in the first step: pinning ~1 GB costs ~1 s

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        self._slot_threads = [None, None]
        self._raise_error()

    def _raise_error(self):
        if self.error is not None:
            err, self.error = self.error, None
            raise RuntimeError("the EMA update thread failed") from err

    def guard(self):
        """Call before the weights are written (the optimizer step): the compute stream waits for the device-to-host copy
        of the last update still in flight, so the snapshot is the weights as they were. An enqueue only, no host wait."""
        if self._copy_event is not None:
            torch.cuda.current_stream().wait_event(self._copy_event)
            self._copy_event = None

    def _layout_pins(self):
        """Two pinned host buffers per dtype, big enough for every owned parameter, and each parameter's place in them."""
        sizes, layout = {}, {}
        for n, p in self._params.items():
            off = sizes.get(p.dtype, 0)
            layout[n] = (p.dtype, off, p.shape)
            sizes[p.dtype] = off + p.numel()
        self._layout = layout
        self._pins = [{dt: torch.empty(total, dtype=dt, pin_memory=True) for dt, total in sizes.items()} for _ in range(2)]

    def _view(self, slot, name):
        dt, off, shape = self._layout[name]
        return self._pins[slot][dt][off:off + shape.numel()].view(shape)

    def update(self, step):
        """Fold the current weights in if `step` (optimizer steps done) is a multiple of the interval."""
        if step % self.interval:
            return
        names = list(self._params)
        weight = 1.0 - self.decay ** self.interval
        cuda = bool(names) and all(self._params[n].is_cuda for n in names)
        if not cuda:
            self.wait()
            current = [self._params[n].detach().to("cpu", copy=True) for n in names]   # synchronous: a consistent snapshot
            prev, wait_for, slot = None, None, None
        else:
            slot = self.updates % 2
            if self._slot_threads[slot] is not None:                  # the fold that last read this buffer
                self._slot_threads[slot].join()
            self._raise_error()
            if self._pins is None:
                self.wait()
                self._layout_pins()
            device = self._params[names[0]].device
            if self._stream is None or self._stream.device != device:
                self._stream = torch.cuda.Stream(device=device)
            self._stream.wait_stream(torch.cuda.current_stream(device))     # after the optimizer step that made these weights
            with torch.cuda.stream(self._stream):
                for n in names:
                    self._view(slot, n).copy_(self._params[n].detach(), non_blocking=True)
                wait_for = torch.cuda.Event()
                wait_for.record(self._stream)
            self._copy_event = wait_for
            prev = self.thread
            current = None

        def fold():
            try:
                if prev is not None:
                    prev.join()                                    # folds happen in order
                if wait_for is not None:
                    wait_for.synchronize()                         # the device-to-host copy has landed
                for i, n in enumerate(names):
                    w = current[i] if current is not None else self._view(slot, n)
                    self.avg[n].lerp_(w.float(), weight)
            except BaseException as e:            # re-raised by wait()
                self.error = e

        self.updates += 1
        self.thread = threading.Thread(target=fold, name="ema", daemon=True)
        if slot is not None:
            self._slot_threads[slot] = self.thread
        self.thread.start()

    # ------------------------------------------------------------------ eval with the averaged weights
    @torch.no_grad()
    def swap_in(self, model):
        """Put the EMA weights into `model` (every rank), returning the backup restore() needs."""
        self.wait()
        backup = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()}
        for n, p in self._params.items():
            p.data.copy_(self.avg[n])
        self.opt._broadcast({n for n, _, _ in self.opt.entries})
        return backup

    @torch.no_grad()
    def restore(self, model, backup):
        for n, p in model.named_parameters():
            p.data.copy_(backup[n])

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self):
        self.wait()
        return {"decay": self.decay, "interval": self.interval, "updates": self.updates,
                "avg": {n: v.clone() for n, v in self.avg.items()}}

    def load_state_dicts(self, parts):
        """This rank's averages from the EMA shards of every rank (names it does not own are ignored; owned names in
        none of them keep their current-value start)."""
        self.wait()
        for part in parts:
            self.updates = max(self.updates, part.get("updates", 0))
            for n, v in part["avg"].items():
                if n in self.avg:
                    self.avg[n].copy_(v)
