"""The optimizer: NorMuon (default) or plain Muon for hidden matrices, AdamW for the rest, stepping fp16 weights without bias; ZeRO-1
sharding; gradient all-reduce; the fp16 loss scaler.

WEIGHTS. The model's Parameters are fp16 on the GPU and there is no fp32 master copy (2.2 B parameters: fp16 weights
4.2 GiB + fp16 gradients 4.2 GiB already take half a 16 GB V100). Each parameter is updated in fp32 one at a time and
written back with stochastic rounding (E[written] = the fp32 result), so updates far below a weight's fp16 spacing
still land on average (Budgie 1 measured 33-41% of every AdamW step lost to round-to-nearest without it). Each
parameter's rounding draws from a generator seeded with (seed, step, parameter name) alone, so it rounds the same on
whichever rank steps it, and a sharded step equals an unsharded one bit for bit. (A q8 momentum rounds its own state
stochastically too: draws from state_seed(name, "m"), the same construction with the name salted, so the two streams
are independent.) An fp32 Parameter (CPU tests) is
written exactly. On a CUDA fp16 parameter the update runs as fused Triton kernels (fused_optim.py: AdamW, Muon's apply and
its momentum, each with the rounding in the same kernel; same arithmetic and the same rounding rule, a different but equally
seeded stream of random numbers) unless TrainConfig.fused_optimizer / BUDGIE2_FUSED_OPT=0 turn them off; the pure-PyTorch
code below is the reference, the fallback, and what the CPU tests run.

UPDATE RULES (groups from train_config.PARAM_RULES / GROUPS):
  muon   Muon or NorMuon (muon.py; optimizer = "normuon" adds a per-row second moment `nv`): Nesterov momentum (one buffer: fp16
         with a per-tensor fp32 scale (default), fp32, or int8 in blocks), Newton-Schulz orthogonalization batched over
         same-shape matrices, shape-dependent scale, decoupled weight decay.
  adamw  decoupled AdamW with bias correction; moments fp32 (default), fp16 + per-tensor scale, or fp16 + per-row scale.
State formats, their codecs and the conversion between them (a checkpoint of one format loads into another): opt_state.py.
Gradients arrive loss-scaled in fp16; `grad_coef` (1 / scale, times the clip factor) is applied to the fp32 copy, so a
scaled gradient is never unscaled in fp16.

ACTIVE PARAMETERS. step() updates only the parameters in `active` (default: those with requires_grad). A parameter
outside it (frozen by a post-growth freeze, or in a layer that stochastic depth skipped this step) keeps its weight,
its moments and its step count, as torch's optimizers leave a parameter whose .grad is None.

SHARDING (ZeRO-1, shard_optimizer). Every parameter has an owner rank (greedy balance of an estimated cost; after a
growth or a resume the old parameters keep their owners, `owners`). The gradients are all-reduced before the step, so
every rank holds all of them; a rank keeps optimizer state only for the parameters it owns, steps (orthogonalizes)
only those, and then each owner broadcasts its updated weights (packed into buckets of `allreduce_bucket_elements`).
The result equals the unsharded step.

STATE. state_dict() is this rank's entries keyed by parameter NAME, so a checkpoint's shards can be loaded by any
number of ranks (each takes the names it owns from all the shard files); the owner map goes into the checkpoint too.
"""

import math
import re
import zlib

import torch
import torch.distributed as dist

from . import fused_optim, muon, opt_state
from .opt_state import Stored
from .train_config import GROUPS, MUON_MIN_DIM, PARAM_RULES


# ---------------------------------------------------------------------------------------------------- routing
def group_of(name, p):
    """The group (train_config.GROUPS key) of parameter `name`: the first PARAM_RULES match; a "muon" parameter that is
    not a matrix with both sides >= MUON_MIN_DIM goes to "scalars"."""
    for rx, group in PARAM_RULES:
        if re.search(rx, name):
            if group == "muon" and (p.dim() != 2 or min(p.shape) < MUON_MIN_DIM):
                return "scalars"
            return group
    raise ValueError(f"no parameter rule matches {name!r} (train_config.PARAM_RULES)")


def route(model):
    """[(name, parameter, group)] of every trainable parameter, in model order."""
    return [(n, p, group_of(n, p)) for n, p in model.named_parameters() if p.requires_grad]


# ---------------------------------------------------------------------------------------------------- numerics
def stochastic_round_(dst, x, generator, noise=None):
    """Write fp32 `x` into `dst`: exactly if dst is fp32, else onto dst's fp16 grid with E[result] == x. Picks the
    nearest fp16 value and its neighbour on the far side of x, and chooses between them with probability proportional
    to closeness (the spacing halves when stepping down across a power of two). Beyond fp16's range: clamped. `noise`:
    the uniform [0, 1) draws to use (x's shape) instead of generator's, for tests comparing with fused_optim."""
    if dst.dtype == torch.float32:
        dst.copy_(x)
        return
    x = x.float().clamp(-65504.0, 65504.0)
    lo = x.half().float()
    diff = x - lo
    direction = diff.sign()
    mant, exp = torch.frexp(lo)
    # fp16 spacing at |lo| in [2^(e-1), 2^e) is 2^(e-11); subnormals (and lo == 0, where frexp gives e = 0) 2^-24
    spacing_exp = torch.where(lo == 0, torch.full_like(exp, -24), (exp - 11).clamp_min(-24))
    spacing = torch.ldexp(torch.ones_like(lo), spacing_exp)
    finer_below = ((direction * lo.sign()) < 0) & (mant.abs() == 0.5) & (spacing_exp > -24)
    spacing = torch.where(finer_below, spacing * 0.5, spacing)
    prob = (diff.abs() / spacing).clamp_(0.0, 1.0)
    u = torch.rand(x.shape, generator=generator, device=x.device, dtype=torch.float32) if noise is None else noise
    dst.copy_(torch.where(u < prob, lo + direction * spacing, lo))


ADAM_CHUNK = 1 << 22      # elements of an AdamW tensor updated at once (bounds the fp32 temporaries)


def state_noise(numel, seed, device):
    """The reference path's uniform [0, 1) draws for a q8 state's stochastic rounding (the tests replace this with
    fused_optim.uniform, the kernels' draws)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.rand(numel, generator=gen, device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------------------------------- optimizer
class Optimizer:
    """Muon + AdamW over route(model), sharded across `world` ranks (see the module docstring). `owners` {name: rank}
    fixes the owners of the parameters it names (a previous optimizer's or a checkpoint's owner_map())."""

    def __init__(self, model, cfg, rank=0, world=1, owners=None):
        opt_state.check_formats(cfg.muon_state_dtype, cfg.muon_state_block, cfg.adam_state_dtype, cfg.adam_betas)
        self.cfg, self.rank, self.world = cfg, rank, world
        self.entries = route(model)
        self.sharded = cfg.shard_optimizer and world > 1
        shards = world if self.sharded else 1
        owners = owners or {}
        load, owner = [0.0] * shards, {}
        rest = []
        for n, p, g in self.entries:
            if self.sharded and owners.get(n, -1) in range(shards):
                owner[n] = owners[n]
                load[owner[n]] += self._cost(p, g)
            else:
                rest.append((n, p, g))
        for n, p, g in sorted(rest, key=lambda e: -self._cost(e[1], e[2])):    # largest first; stable, deterministic
            r = min(range(shards), key=lambda r: (load[r], r))
            owner[n] = r if self.sharded else rank      # unsharded: every rank owns (and steps) everything
            load[r] += self._cost(p, g)
        self.owner, self.load = owner, load
        self.state = {}               # name -> {"t": steps, buffers...}; only for owned parameters
        self.step_count = 0
        self.converted = {}           # (source format, current format) -> tensors converted by load_state_dicts
        self.adam_f32 = [0, 0]        # tensors, elements an AdamW float16_row run keeps in fp32 (1-D, or rows too wide)
        self.fused = bool(getattr(cfg, "fused_optimizer", True)) and fused_optim.ENV_ENABLED

    @staticmethod
    def _cost(p, group):
        n = p.numel()
        if GROUPS[group]["optimizer"] == "muon":                     # Newton-Schulz: ~5 x 3 matmuls of rows x cols x min
            return 15.0 * n * min(p.shape) / 64 + 20.0 * n
        return 20.0 * n

    def owner_map(self):
        """{name: owner rank} when sharded (else {}), for the next optimizer / the checkpoint."""
        return dict(self.owner) if self.sharded else {}

    def owned(self):
        return [(n, p, g) for n, p, g in self.entries if self.owner[n] == self.rank]

    def adopt(self, other):
        """Take over `other`'s state for the parameters this optimizer owns under the same name (a growth: the old
        parameters keep their moments, new ones start fresh) and its step count."""
        mine = {n for n, _, _ in self.owned()}
        self.state = {n: st for n, st in other.state.items() if n in mine}
        self.step_count = other.step_count

    def describe(self):
        kinds = {}
        for _, p, g in self.entries:
            kinds[g] = kinds.get(g, 0) + p.numel()
        what = ", ".join(f"{g} {n / 1e6:.1f}M" for g, n in sorted(kinds.items()))
        shard = (f"; sharded over {self.world} ranks (cost {', '.join(f'{100 * x / sum(self.load):.1f}%' for x in self.load)})"
                 if self.sharded else "")
        cfg = self.cfg
        momentum = cfg.muon_state_dtype + (f" in blocks of {cfg.muon_state_block}" if cfg.muon_state_dtype == "int8" else "")
        moments = cfg.adam_state_dtype
        if moments == "float16_row" and self.adam_f32[0]:
            moments += f", {self.adam_f32[0]} tensors ({self.adam_f32[1] / 1e6:.1f}M elements) kept fp32: 1-D or rows over {opt_state.ROW_MAX_COLS}"
        if moments == "float16":
            moments += " (per-tensor scale: it flushed rare embedding rows in the 1-block snapshot, relL2 7.0e-2 on tok.0; float16_row does not)"
        converted = "".join(f"; converted on load: {n} tensors {a} -> {b}" + (" (lossy)" if b.startswith("q8") else "")
                            for (a, b), n in sorted(self.converted.items()))
        return (f"optimizer: {'NorMuon' if cfg.optimizer == 'normuon' else 'Muon'} (momentum {momentum}, Newton-Schulz {cfg.muon_ns_dtype}, scale "
                f"{cfg.muon_scale}) + AdamW (moments {moments}) | {what}{shard}{converted}")

    # ------------------------------------------------------------------ state
    def _init_state(self, name, p, group):
        kind = GROUPS[group]["optimizer"]
        st = {"t": 0}
        if kind == "muon":
            st["m"] = Stored.new(p.shape, self.cfg.muon_state_dtype, p.device, self.cfg.muon_state_block)
            if self.cfg.optimizer == "normuon":
                st["nv"] = Stored.new((p.shape[0],), "float32", p.device)       # NorMuon's per-row second moment
        else:
            dtype = Stored.choose_adam(p.shape, self.cfg.adam_state_dtype)
            if dtype != self.cfg.adam_state_dtype:
                self.adam_f32[0] += 1
                self.adam_f32[1] += p.numel()
            st["m"] = Stored.new(p.shape, dtype, p.device)
            st["v"] = Stored.new(p.shape, dtype, p.device)
        self.state[name] = st
        return st

    def init_state(self):
        """Allocate the state of every owned parameter now (else at its first update), so the run's memory is all
        claimed at the start and an out-of-memory shows up before the first step, not in the middle of one."""
        for name, p, group in self.owned():
            if name not in self.state:
                self._init_state(name, p, group)

    @staticmethod
    def _bufs(st):
        return [k for k, v in st.items() if isinstance(v, dict)]

    def state_dict(self):
        """This rank's state, CPU copies, by parameter name."""
        out = {}
        for name, st in self.state.items():
            out[name] = {k: ({kk: vv.detach().to("cpu", copy=True) for kk, vv in v.items()} if isinstance(v, dict) else v)
                         for k, v in st.items()}
        return {"step": self.step_count, "state": out}

    def load_state_dicts(self, parts):
        """Fill the owned parameters' state from one or more state_dict()s (e.g. every rank's shard of a checkpoint, from
        any number of ranks); parameters found in none start from zero moments. Returns the names that started fresh.
        A buffer saved in another format than this optimizer's (opt_state.py) is converted: decoded to fp32 and encoded
        into the current format, one tensor at a time (describe() reports the count). A buffer that does not fit its
        parameter raises ValueError naming it."""
        merged = {}
        for part in parts:
            merged.update(part["state"])
            self.step_count = max(self.step_count, part["step"])
        fresh = []
        for name, p, group in self.owned():
            src = merged.pop(name, None)
            if src is None:
                fresh.append(name)
                continue
            st = self.state.get(name) or self._init_state(name, p, group)
            for k, v in src.items():
                if k not in st:
                    continue                    # e.g. NorMuon's "nv" in a checkpoint of plain Muon (and the reverse: starts at zero)
                if isinstance(v, dict):
                    shape = tuple(st[k]["v"].shape) if "v" in st[k] else tuple(p.shape)
                    changed = opt_state.load_buffer(st[k], v, shape, f"{name}.{k}")
                    if changed:
                        self.converted[changed] = self.converted.get(changed, 0) + 1
                else:
                    st[k] = v
        return fresh

    def state_bytes(self):
        """Bytes of optimizer state this rank holds."""
        return sum(vv.numel() * vv.element_size() for st in self.state.values() for k in self._bufs(st)
                   for vv in st[k].values())

    # ------------------------------------------------------------------ step
    def rounding_seed(self, name):
        """The stochastic-rounding seed of parameter `name` at this step: from (seed, step, name) alone, so a parameter
        rounds the same whichever rank steps it, and a sharded step equals the unsharded one bit for bit."""
        return (self.cfg.update_rounding_seed * 1_000_003 + self.step_count) * 1_000_033 + zlib.crc32(name.encode())

    def state_seed(self, name, stream):
        """The seed of the stochastic rounding of a state buffer (stream "m": the q8 Muon momentum): the weight seed's
        construction with the name salted by the stream, masked to 31 bits (the kernels' seed), so it too depends on
        (seed, step, name, stream) alone."""
        return ((self.cfg.update_rounding_seed * 1_000_003 + self.step_count) * 1_000_033
                + zlib.crc32(f"{name}#{stream}".encode())) & 0x7FFFFFFF

    def _generator(self, name, device):
        """torch's generator for the reference path's rounding of `name` (rounding_seed)."""
        gen = torch.Generator(device=device)
        gen.manual_seed(self.rounding_seed(name))
        return gen

    def _fusable(self, p, family="base"):
        """Whether the fused kernels of `family` (fused_optim.py: "base", "q8", "f16r") can update parameter p this step."""
        return (self.fused and fused_optim.supports(p) and p.dtype == torch.float16 and p.is_contiguous()
                and p.grad is not None and p.grad.is_contiguous() and fused_optim.available(p.device, family))

    def step(self, lr, grad_coef, active=None):
        """One update of the owned parameters in `active` (a set of names; default those with requires_grad) at
        learning rate `lr` (times each group's lr_mult) from gradients that still carry the loss scale (`grad_coef` =
        clip factor / loss scale); then the owners broadcast the new weights."""
        self.step_count += 1
        if active is None:
            active = {n for n, p, _ in self.entries if p.requires_grad}
        cfg = self.cfg
        mine = [(n, p, g) for n, p, g in self.owned() if n in active]
        ns_dtype = getattr(torch, cfg.muon_ns_dtype)
        items = [(tuple(p.shape), p.numel(), (n, p, g)) for n, p, g in mine if GROUPS[g]["optimizer"] == "muon"]
        for batch in muon.batches(items, cfg.muon_batch_elements):
            sts = []
            for name, p, group in batch:
                st = self.state.get(name) or self._init_state(name, p, group)
                st["t"] += 1
                sts.append(st)
            kinds = {Stored.kind(st["m"]) for st in sts}
            if kinds == {"q8"} and all(self._fusable(p, "q8") for _, p, _ in batch):
                # fused q8 momentum: one kernel per matrix, the Nesterov combination written straight into the stack
                shape = batch[0][1].shape
                stack = torch.empty((len(batch), *shape), dtype=ns_dtype, device=batch[0][1].device)
                for i, ((name, p, _), st) in enumerate(zip(batch, sts)):
                    fused_optim.muon_momentum_q8(p.grad, st["m"], grad_coef, cfg.muon_momentum, stack[i], self.state_seed(name, "m"))
            elif kinds == {"f16t"} and all(self._fusable(p) for _, p, _ in batch):
                # fused momentum: each matrix's Nesterov combination written straight into the Newton-Schulz stack
                shape = batch[0][1].shape
                stack = torch.empty((len(batch), *shape), dtype=ns_dtype, device=batch[0][1].device)
                scratch = torch.empty(shape.numel(), dtype=torch.float32, device=stack.device)
                amax = torch.zeros(len(batch), dtype=torch.float32, device=stack.device)
                for i, ((_, p, _), st) in enumerate(zip(batch, sts)):
                    fused_optim.muon_momentum(p.grad, st["m"], grad_coef, cfg.muon_momentum, stack[i], scratch, amax[i:i + 1])
                del scratch, amax
            else:
                cs = []
                for (name, p, group), st in zip(batch, sts):
                    g = p.grad.float().mul_(grad_coef)
                    if Stored.kind(st["m"]) == "q8":
                        noise = state_noise(p.numel(), self.state_seed(name, "m"), p.device)
                        c = opt_state.q8_momentum(st["m"], g.view(-1), 1 - cfg.muon_momentum, noise).view(p.shape)
                        cs.append(c.to(ns_dtype if p.is_cuda else torch.float32))
                        del c, noise, g
                        continue
                    m = Stored.get(st["m"]).lerp_(g, 1 - cfg.muon_momentum)
                    Stored.put(st["m"], m)
                    cs.append(torch.lerp(m, g, 1 - cfg.muon_momentum).to(ns_dtype if p.is_cuda else torch.float32))
                    del m, g
                stack = torch.stack(cs)
                del cs
            U = muon.newton_schulz(stack, cfg.muon_ns_steps, ns_dtype if stack.is_cuda else torch.float32)
            del stack
            if cfg.optimizer == "normuon":
                v = torch.stack([self.state[name]["nv"]["v"] for name, _, _ in batch])
                U = muon.normuon_direction(U, v, cfg.normuon_beta2, cfg.normuon_eps)
                for (name, _, _), row in zip(batch, v):
                    self.state[name]["nv"]["v"].copy_(row)
                del v
            for (name, p, group), u in zip(batch, U):
                spec = GROUPS[group]
                glr, wd = lr * spec["lr_mult"], spec["weight_decay"]
                scale = glr * muon.update_scale(p.shape, cfg.muon_scale, cfg.muon_rms_scale)
                if self._fusable(p):
                    fused_optim.muon_apply_sr(p.data, u, self.rounding_seed(name) & 0x7FFFFFFF, 1 - glr * wd if wd else 1.0, scale)
                    continue
                W = p.data.float()
                if wd:
                    W.mul_(1 - glr * wd)
                W.add_(u, alpha=-scale)
                stochastic_round_(p.data, W, self._generator(name, p.device))
                del W
            del U
        for name, p, group in mine:
            if GROUPS[group]["optimizer"] != "adamw":
                continue
            st = self.state.get(name) or self._init_state(name, p, group)
            st["t"] += 1
            spec = GROUPS[group]
            self._adamw(p, st, lr * spec["lr_mult"], spec["weight_decay"], grad_coef, name)
        self._broadcast(active)

    def _adamw(self, p, st, lr, wd, grad_coef, name):
        """AdamW on p, ADAM_CHUNK elements at a time when the moments are fp32 (elementwise, so chunking changes
        nothing but the size of the fp32 temporaries: the Engram tables are 31M entries each); fp16 moments with their
        per-tensor scale are updated whole, those with per-row scales by whole rows (_adamw_rows)."""
        b1, b2 = self.cfg.adam_betas
        t = st["t"]
        kind = Stored.kind(st["m"])
        if Stored.kind(st["v"]) != kind:
            kind = "mixed"                    # cannot come from _init_state; the decode / encode path handles any pair
        if kind == "f16r":
            if self._fusable(p, "f16r"):
                fused_optim.adamw_f16r_sr(p.data, p.grad, st["m"], st["v"], self.rounding_seed(name) & 0x7FFFFFFF,
                                          grad_coef, lr, wd, (b1, b2), t, self.cfg.adam_eps)
            else:
                self._adamw_rows(p, st, lr, wd, grad_coef, name)
            return
        if kind == "f32" and self._fusable(p):
            fused_optim.adamw_sr(p.data, p.grad, st["m"]["v"], st["v"]["v"], self.rounding_seed(name) & 0x7FFFFFFF,
                                 grad_coef, lr, wd, (b1, b2), t, self.cfg.adam_eps)
            return
        c1, c2 = 1 - b1 ** t, 1 - b2 ** t
        gen = self._generator(name, p.device)
        flat_p, flat_g = p.data.view(-1), p.grad.view(-1)
        chunk = ADAM_CHUNK if kind == "f32" else flat_p.numel()
        for s in range(0, flat_p.numel(), chunk):
            sl = slice(s, s + chunk)
            g = flat_g[sl].float().mul_(grad_coef)
            if kind != "f32":
                m = Stored.get(st["m"]).view(-1).lerp_(g, 1 - b1)
                v = Stored.get(st["v"]).view(-1).mul_(b2).addcmul_(g, g, value=1 - b2)
                Stored.put(st["m"], m.view(p.shape))
                Stored.put(st["v"], v.view(p.shape))
            else:
                m = st["m"]["v"].view(-1)[sl].lerp_(g, 1 - b1)
                v = st["v"]["v"].view(-1)[sl].mul_(b2).addcmul_(g, g, value=1 - b2)
            del g
            denom = (v / c2).sqrt_().add_(self.cfg.adam_eps)
            W = flat_p[sl].float()
            if wd:
                W.mul_(1 - lr * wd)
            W.addcdiv_(m, denom, value=-lr / c1)
            del denom
            stochastic_round_(flat_p[sl], W, gen)

    def _adamw_rows(self, p, st, lr, wd, grad_coef, name):
        """The reference path of float16_row moments: whole rows of ADAM_CHUNK elements at a time (a row's scale
        involves only its own entries, so the chunks are independent), through opt_state.adamw_update, the arithmetic of
        the fused kernel one operation at a time."""
        b1, b2 = self.cfg.adam_betas
        t = st["t"]
        rows = p.shape[0]
        step = max(1, ADAM_CHUNK // (p.numel() // rows))
        gen = self._generator(name, p.device)
        for r in range(0, rows, step):
            sl = slice(r, r + step)
            mb, vb = ({k: x[sl] for k, x in st[mom].items()} for mom in ("m", "v"))     # views: put() writes through
            W, m, v = opt_state.adamw_update(p.data[sl].float(), p.grad[sl].float() * grad_coef, Stored.get(mb), Stored.get(vb),
                                             1 - lr * wd, lr / (1 - b1 ** t), 1 - b1, b2, 1 - b2, 1 - b2 ** t, self.cfg.adam_eps)
            Stored.put(mb, m)
            Stored.put(vb, v)
            stochastic_round_(p.data[sl], W, gen)
            del W, m, v

    def _broadcast(self, active):
        """Every updated weight from its owner to the other ranks, packed into buckets of at most
        `allreduce_bucket_elements` per (owner, dtype), so the packing never needs more than one bucket of memory."""
        if not self.sharded:
            return
        limit = self.cfg.allreduce_bucket_elements
        groups = {}
        for n, p, _ in self.entries:
            if n in active:
                groups.setdefault((self.owner[n], str(p.dtype)), []).append(p.data)
        for (src, _), ts in sorted(groups.items()):
            bucket, size = [], 0
            for t in ts + [None]:
                if t is not None and (not bucket or size + t.numel() <= limit):
                    bucket.append(t)
                    size += t.numel()
                    continue
                if len(bucket) == 1:
                    dist.broadcast(bucket[0], src=src)
                elif bucket:
                    flat = torch._utils._flatten_dense_tensors(bucket)
                    dist.broadcast(flat, src=src)
                    if src != self.rank:
                        torch._foreach_copy_(bucket, torch._utils._unflatten_dense_tensors(flat, bucket))
                    del flat
                bucket, size = ([t], t.numel()) if t is not None else ([], 0)


# ---------------------------------------------------------------------------------------------------- gradients
class GradReducer:
    """The mean of the given parameters' .grad over the ranks, through one reusable fp16 bucket (Budgie 1's
    GradReducer). Which parameters is decided per call (stochastic depth and freezes change it from step to step; the
    list is the same on every rank).

    The gradients still carry the loss scale, so the sum of `world` of them could pass fp16's 65504 even where no single
    rank's does: each rank's gradient is divided by `world` first, then summed (|a/3 + b/3 + c/3| <= max(|a|, |b|,
    |c|), no overflow), and the result is rounded to fp16 once. Half the bytes of an fp32 all-reduce over the wire,
    which matters here: NCCL_P2P_DISABLE sends everything through host memory."""

    def __init__(self, params, world, device, bucket_elements):
        self.world = world
        dtype = params[0].dtype if params else torch.float32
        self.bucket = torch.empty(min(bucket_elements, sum(p.numel() for p in params)) if world > 1 else 0,
                                  dtype=dtype, device=device)

    def reduce(self, params):
        if self.world == 1:
            return
        pending, used = [], 0

        def flush():
            nonlocal pending, used
            if not used:
                return
            view = self.bucket[:used]
            torch._foreach_copy_([view[o:o + n] for _, o, n in pending], [src for src, _, _ in pending])
            view.div_(self.world)
            dist.all_reduce(view)
            torch._foreach_copy_([dst for dst, _, _ in pending], [view[o:o + n] for _, o, n in pending])
            pending, used = [], 0

        for p in params:
            grad = p.grad.view(-1)
            i = 0
            while i < grad.numel():
                if used == self.bucket.numel():
                    flush()
                take = min(self.bucket.numel() - used, grad.numel() - i)
                pending.append((grad[i:i + take], used, take))
                used += take
                i += take
        flush()


def grad_stats(params, loss_scale, max_norm, extra_sq=None):
    """(found_inf, unscaled global gradient norm, coef) from the still loss-scaled gradients; multiplying them by coef
    unscales and clips them to max_norm in one go. `extra_sq`: a squared (scaled) norm of gradients kept elsewhere
    (the offloaded Engram rows). Reads only; the same on every rank after the all-reduce."""
    norms = torch._foreach_norm([p.grad for p in params], ord=2, dtype=torch.float32) if params else []
    sq = torch.stack(norms).square().sum() if norms else torch.zeros(())
    if extra_sq is not None:
        sq = sq + extra_sq.to(sq.device)
    scaled = float(sq.sqrt())
    if not math.isfinite(scaled):
        return True, float("nan"), 0.0
    norm = scaled / loss_scale
    return False, norm, min(1.0, max_norm / (norm + 1e-6)) / loss_scale


# ---------------------------------------------------------------------------------------------------- loss scaling
class LossScaler:
    """fp16 gradients underflow without scaling. The scale doubles after `growth_interval` clean steps and halves on any
    overflow (that step's update is skipped); it stays within [min, max]."""

    def __init__(self, init, growth_interval, minimum, maximum):
        self.scale, self.growth_interval, self.min, self.max = float(init), growth_interval, minimum, maximum
        self.clean = 0

    def update(self, found_inf):
        if found_inf:
            self.scale, self.clean = max(self.scale / 2, self.min), 0
        else:
            self.clean += 1
            if self.clean >= self.growth_interval:
                self.scale, self.clean = min(self.scale * 2, self.max), 0

    def state_dict(self):
        return {"scale": self.scale, "clean": self.clean}

    def load_state_dict(self, state):
        self.scale, self.clean = state["scale"], state["clean"]
