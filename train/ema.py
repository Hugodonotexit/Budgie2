"""An exponential moving average of the weights, kept in host memory, sharded like the optimizer (TrainConfig.ema_*).

With a warmup-stable-decay schedule the LR stays at its peak for most of a stage; an average of the recent weights
gives most of what a long LR anneal would (Sanyal et al. 2023, "Early weight averaging"; Hägele et al. 2024), so the
stage ends need only short decays. The EMA is that average, kept continuously:

    every `interval` steps:   ema <- ema + (1 - decay^interval) (w - ema)

which is, to first order, the per-step EMA with `decay` (half-life ln 2 / (1 - decay) steps) sampled every
`interval` steps, so its cost is one device-to-host copy of the weights every `interval` steps.

COST. No GPU memory: each rank keeps fp32 copies of only the parameters it owns under the optimizer's sharding
(optim.Optimizer.owner; a third of the model each on 3 ranks, ~3 GiB of host memory for the full model), copies them
to the host (one synchronous fp16 copy, ~1.5 GB at 10 blocks) and folds them in on a background thread. A parameter
that appears later (a growth) starts its average at its current value; old parameters keep theirs.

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

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            err, self.error = self.error, None
            raise RuntimeError("the EMA update thread failed") from err

    def update(self, step):
        """Fold the current weights in if `step` (optimizer steps done) is a multiple of the interval."""
        if step % self.interval:
            return
        self.wait()
        names = list(self._params)
        current = [self._params[n].detach().to("cpu", copy=True) for n in names]   # synchronous: a consistent snapshot
        weight = 1.0 - self.decay ** self.interval

        def fold():
            try:
                for n, w in zip(names, current):
                    self.avg[n].lerp_(w.float(), weight)
            except BaseException as e:            # re-raised by wait()
                self.error = e

        self.updates += 1
        self.thread = threading.Thread(target=fold, name="ema", daemon=True)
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
