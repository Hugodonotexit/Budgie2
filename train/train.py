"""Budgie 2's training loop: one stage of train_config.STAGES on this machine's GPUs (docs/training.md).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3 torchrun --nproc_per_node=3 train/train.py
    BUDGIE2_STAGE=1 BUDGIE2_TRAIN_OVERRIDES='{"stage.kd.enabled": true}' ...         (train_config.load_config)

Before each step the trainer brings the run to the shape the stage table asks for at that step: the depth (growth.py:
appended blocks, a rebuilt optimizer whose old parameters keep their state), the micro-batch size and activation
checkpointing for (depth, sequence length) (TrainConfig.depth_settings), the post-growth freeze, and the layers
stochastic depth skips (drop_path.py). All of it is a function of the step number (and of the checkpoint the run
resumed from), so a resumed run takes exactly the path the uninterrupted one would have.

One step on each rank: draw the rank's rows (data.TokenSampler, seeded by the step number, shaped by the length
curriculum and batch ramp; drawn a step ahead on a thread, together with the teacher's targets when distillation is
on), run them in micro-batches (forward, loss, backward of loss * scale / micro-batches into the fp16 gradients),
all-reduce the gradients of the step's active parameters (optim.GradReducer), unscale + clip + check for overflow
(optim.grad_stats), and step the owned active parameters (optim.Optimizer: Muon + AdamW straight on the fp16 weights,
ZeRO-1 sharded, owners broadcast). No DDP wrapper: the gradients are reduced once per step, after the last micro-batch,
which is also what lets a step leave out the layers it skipped.

The loss of a micro-batch (forward_loss):

    (1 - alpha) * CE + alpha * KD + indexer_loss_weight * CSA indexer KL

CE from the model's adaptive softmax (head.loss, Liger's fused kernel on a GPU), KD from distill.kd_loss on the
teacher's top-k targets, alpha from the stage's KD block (0 when distillation is off or has been stopped). The indexer
loss trains only the CSA indexers (its inputs are detached), as Budgie2ForCausalLM adds it.

Every log_interval steps rank 0 writes a line to <output_dir>/train.log and a JSON record to metrics.jsonl; every
eval_interval steps the mean NLL on the eval windows (eval_set.npy of the data root, else windows drawn once from
the held-out tails of the shards and kept in <output_dir>/eval_set.npy); every save_interval steps an asynchronous
checkpoint (checkpointing.py) that a restart resumes exactly.
"""

if __name__ == "__main__" and not __package__:
    # Run as a file (torchrun train/train.py): load the repository root as the package `budgie2`, as tests/conftest.py
    # does, then run this module inside it so its relative imports work without `pip install`.
    import importlib.util, pathlib, runpy, sys
    _root = pathlib.Path(__file__).resolve().parents[1]
    if "budgie2" not in sys.modules:
        _spec = importlib.util.spec_from_file_location("budgie2", _root / "__init__.py", submodule_search_locations=[str(_root)])
        sys.modules["budgie2"] = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(sys.modules["budgie2"])
    runpy.run_module("budgie2.train.train", run_name="__main__", alter_sys=True)
    sys.exit(0)

import dataclasses
import datetime
import json
import math
import os
import re
import signal
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from .. import kernels
from ..compressed import CompressedAttention
from ..configuration_budgie2 import Budgie2Config
from ..engram import EngramMemory
from ..modeling_budgie2 import Budgie2ForCausalLM
from . import checkpointing, data, distill, drop_path, ema, growth, hooks, optim, recompute
from .train_config import GROUPS, STAGES, default_output_dir, load_config, piecewise


# ---------------------------------------------------------------------------------------------------- runtime
@dataclasses.dataclass
class Runtime:
    rank: int
    world: int
    local_rank: int
    device: torch.device

    @property
    def distributed(self):
        return self.world > 1


def init_runtime(cfg):
    """Rank, world and device from torchrun's environment (one process without it); the process group for world > 1
    (NCCL on GPUs, gloo on the CPU). NCCL_P2P_DISABLE and NCCL_PROTO from cfg unless already set in the environment
    (P2P over NVLink on by default; NCCL_P2P_DISABLE=1 is the fallback should NVLink errors come back), and
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True when cfg.expandable_segments."""
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    os.environ.setdefault("NCCL_P2P_DISABLE", "1" if cfg.nccl_p2p_disable else "0")
    if cfg.nccl_proto:
        os.environ.setdefault("NCCL_PROTO", cfg.nccl_proto)
    want_expandable = cfg.expandable_segments and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    if want_expandable:                # less fragmentation (measured: needed at 10 x 4096)
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if want_expandable:
            # The environment variable alone is too late: importing torchao (through transformers) initialises CUDA, and with
            # it the allocator, before this function runs (a real stage-1 run reserved 1.9 GiB it never used and ran out of
            # memory at 7 x 2,048 with 13.1 GiB allocated). The allocator accepts the setting until the first allocation.
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    else:
        device = torch.device("cpu")
    if world > 1 and not dist.is_initialized():
        timeout = datetime.timedelta(minutes=cfg.nccl_timeout_minutes)
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device, timeout=timeout)
        else:
            dist.init_process_group("gloo", timeout=timeout)
    return Runtime(rank, world, local_rank, device)


class Logger:
    """train.log lines and metrics.jsonl records, written by rank 0 (every rank prints its errors)."""

    def __init__(self, rt, output_dir):
        self.rank = rt.rank
        self.text = open(os.path.join(output_dir, "train.log"), "a", buffering=1) if rt.rank == 0 else None
        self.jsonl = open(os.path.join(output_dir, "metrics.jsonl"), "a", buffering=1) if rt.rank == 0 else None

    def __call__(self, msg):
        if self.rank == 0:
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
            print(line, flush=True)
            self.text.write(line + "\n")

    def record(self, **fields):
        if self.jsonl is not None:
            self.jsonl.write(json.dumps({"time": time.time(), **fields}) + "\n")

    def close(self):
        for f in (self.text, self.jsonl):
            if f is not None:
                f.close()


# ---------------------------------------------------------------------------------------------------- model
def base_model_kwargs(cfg):
    """Budgie2Config fields of the FULL model: TrainConfig.model_config, then the stage's model fields."""
    return {**cfg.model_config, **cfg.stage.model}


def place(model, cfg, device):
    """Move a CPU fp32 model to `device`: cfg.weight_dtype parameters on a GPU, fp32 on the CPU (buffers keep their
    dtype). The Engram tables of a model with engram_offload stay where they are (fp32, host memory: the master weights
    of engram_offload.HostEngramStore)."""
    dtype = getattr(torch, cfg.weight_dtype) if device.type == "cuda" else torch.float32
    host = {id(t.weight) for m in model.modules() if isinstance(m, EngramMemory) and m.offload for t in m.tables}
    for p in model.parameters():
        if id(p) not in host:
            p.data = p.data.to(device=device, dtype=dtype)
    for b in model.buffers():
        b.data = b.data.to(device)
    return model


def build_model(cfg, blocks, device, fresh=True, log=None, embed=True):
    """The `blocks`-block model (growth.model_kwargs), initialised in fp32 on the CPU from cfg.seed (identical on every
    rank, whatever the device), then placed on `device`. When `fresh` (a checkpoint brings its own rank_of and tables):
    the vocabulary order of cfg.vocab_order is set, and then, if cfg.embed_init names a Qwen model, the adaptive
    embedding tables and projections start from its token embeddings (embed_init.init_adaptive_from_qwen) unless
    `embed` is False (the trainer runs it on rank 0 only and broadcasts the result: the PCA and SVDs are not bitwise
    reproducible across processes, and the ranks must hold identical weights)."""
    mcfg = Budgie2Config(**growth.model_kwargs(base_model_kwargs(cfg), blocks))
    torch.manual_seed(cfg.seed)
    model = Budgie2ForCausalLM(mcfg)
    if fresh and cfg.vocab_order:
        order = np.load(cfg.vocab_order)
        if len(order) != mcfg.vocab_size:
            raise ValueError(f"{cfg.vocab_order} orders {len(order)} tokens, the model has {mcfg.vocab_size}")
        model.model.embed.set_vocab_order(order)
        if cfg.embed_init and embed:
            from ..embed_init import init_adaptive_from_qwen
            threads = torch.get_num_threads()
            torch.set_num_threads(max(threads, min(16, os.cpu_count() or 1)))      # torchrun sets 1: the PCA is a big SVD
            try:
                info = init_adaptive_from_qwen(model, source=cfg.embed_init)
            finally:
                torch.set_num_threads(threads)
            if log is not None:
                kept = [f"{c['rows_set']}/{c['rows_set'] + c['rows_kept_random']}" for c in info["clusters"]]
                log(f"embedding init from {cfg.embed_init}: scale {info['scale']:.3f}, rows set per cluster {kept}, "
                    f"energy kept per cluster {[round(c['energy_kept'], 3) for c in info['clusters']]}")
    return place(model, cfg, device)


def set_csa_dense(model, on):
    """Every CSA layer attends to all of its entries (on: the indexer warm-up, Stage.csa_dense_steps) or to the
    indexer's top-k (off). Returns whether anything changed."""
    changed = False
    for m in model.modules():
        if isinstance(m, CompressedAttention) and m.indexed and m.dense != bool(on):
            m.dense, changed = bool(on), True
    model.config.csa_dense = bool(on)
    return changed


def set_rope_extension(model, extension):
    """Switch the stretched rotary positions (config.rope_extension: CSA, HCA, MQA) to `extension` (None = off) on a
    built model, and record it in its config, which checkpoints carry. The tables are computed on every forward outside
    the (compiled) layers, so nothing is rebuilt. Returns whether anything changed."""
    if model.config.rope_extension == (dict(extension) if extension else None):
        return False
    model.config.rope_extension = dict(extension) if extension else None
    for (_, extend), rotary in model.model.rotary.items():
        if extend:
            rotary.scaling = model.config.rope_extension
    return True


def checkpointed_layers(n_layers, fraction):
    """The decoder layers recomputed in backward for a checkpoint fraction: spread evenly over the stack (layer i when
    floor((i + 1) f) > floor(i f)), so every layer kind is about equally represented."""
    f = min(max(float(fraction), 0.0), 1.0)
    return [i for i in range(n_layers) if math.floor((i + 1) * f + 1e-9) > math.floor(i * f + 1e-9)]


def _checkpoint(fn, *args, **kwargs):
    return checkpoint(fn, *args, use_reentrant=False, **kwargs)


def layers_of_kinds(model, kinds):
    """Indices of the decoder layers whose layer kind (the block pattern's name: KDA, SWA, SWD, CSA, HCA, MQA) is in `kinds`."""
    pattern = model.config.block_pattern
    return [i for i in range(len(model.model.layers)) if pattern[i % len(pattern)] in kinds]


def set_checkpointing(model, fraction=0.0, compile=False, compile_mode=None, kinds=None):
    """Activation checkpointing (non-reentrant) on the layers of `kinds` (layer kind names), or, without kinds, on
    checkpointed_layers(fraction) spread evenly over the stack; returns their indices.

    compile: torch.compile the layers. A layer compiled on its own and then checkpointed fails in backward (the recompute
    does not replay the compiled forward: torch.utils.checkpoint.CheckpointError), so a checkpointed layer is compiled
    together with its checkpoint (one compiled wrapper around checkpoint(layer), shared by the layers), the others on
    their own."""
    on = set(layers_of_kinds(model, kinds) if kinds is not None else checkpointed_layers(len(model.model.layers), fraction))
    fn = torch.compile(_checkpoint, mode=compile_mode, dynamic=False) if compile else _checkpoint
    for i, layer in enumerate(model.model.layers):
        layer._gradient_checkpointing_func = fn
        layer.gradient_checkpointing = i in on
        if compile:
            if i in on:
                layer._compiled_call_impl = None
            elif layer._compiled_call_impl is None:
                layer.compile(mode=compile_mode, dynamic=False)
    return sorted(on)


def weight_checksum(model):
    """A sum of the parameters' bit patterns; equal on every rank while the ranks hold identical weights."""
    total = 0
    for p in model.parameters():
        if p.device.type == "meta":
            continue
        bits = p.data.view(torch.int16 if p.element_size() == 2 else torch.int32)
        total += int(bits.sum(dtype=torch.int64))
    return total


class EngramOffload:
    """The hook for Engram tables kept in host memory (config.engram_offload, engram_offload.HostEngramStore, built
    on another branch): the tables leave the dense optimizer (they stop requiring gradients) and the store updates the
    rows each step reads. Calls, in step order: prefetch(micro-batch ids) before the forwards, grad_norm_sq() into
    the global norm after the all-reduce, step(lr, coef, skip) after it. Inactive unless the model config asks."""

    def __init__(self, model, cfg, device):
        from ..engram_offload import HostEngramStore          # only on a branch that has it
        spec = GROUPS["engram_tables"]
        self.lr_mult = spec["lr_mult"]
        self.staleness = cfg.engram_staleness
        self.ahead = None                  # the step whose rows are queued ahead of its training (staleness 1)
        self.store = HostEngramStore(model, device, betas=cfg.adam_betas, eps=cfg.adam_eps,
                                     weight_decay=spec["weight_decay"], staleness=self.staleness,
                                     dtype=torch.float16 if device.type == "cuda" else torch.float32)

    def prefetch(self, ids, starts):
        self.store.prefetch(ids, starts)

    def grad_norm_sq(self):
        return self.store.grad_norm_sq()

    def step(self, lr, coef, skip):
        self.store.step(lr=lr * self.lr_mult, grad_scale=coef, skip=skip)

    def synchronize(self):
        """Wait for the background update: the host tables and Adam state are complete (before saving or reading them)."""
        self.store.synchronize()

    def state_dict(self):
        """The store's Adam state as copies (the checkpoint writer's thread reads them while training goes on)."""
        self.store.synchronize()
        return {k: v.clone() for k, v in self.store.state_dict().items()}

    def load_state_dict(self, state):
        self.store.load_state_dict(state)

    def close(self):
        self.store.close()


# ---------------------------------------------------------------------------------------------------- logging
LOSS_KEYS = ("ce", "indexer", "kd", "kd_cover", "kd_kl", "loss")


def reduce_window(window, retries, distributed, device):
    """({loss part: mean over the window's steps of all ranks}, allocator retries of all ranks). A collective with the
    same length on every rank whatever each one collected: a rank whose teachers scored nothing in a window has no KD
    keys, and a vector built from its own keys would not match the others'. A key no rank has is left out."""
    sums = window["sums"]
    vec = torch.tensor([window["n"], retries] + [sums.get(k, 0.0) for k in LOSS_KEYS] + [float(k in sums) for k in LOSS_KEYS],
                       dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(vec)
    n, values = max(vec[0].item(), 1.0), vec[2:2 + len(LOSS_KEYS)].tolist()
    present = vec[2 + len(LOSS_KEYS):].tolist()
    return {k: v / n for k, v, p in zip(LOSS_KEYS, values, present) if p}, int(vec[1].item())


# ---------------------------------------------------------------------------------------------------- loss
def forward_loss(model, ids, labels, document_starts, alpha, kd_targets=None):
    """One micro-batch's training loss and its parts (detached floats): (1 - alpha) CE + alpha KD + the CSA indexer
    loss. kd_targets: distill.targets_for(...) of these rows, needed when alpha > 0. The head's part is `head_terms`."""
    out = model.model(input_ids=ids, document_starts=document_starts, use_cache=False)
    terms, parts = head_terms(model, out.last_hidden_state, labels, alpha, kd_targets)
    aux = model.model.indexer_loss
    if aux is not None and model.config.indexer_loss_weight:
        terms.append(model.config.indexer_loss_weight * aux)
        parts["indexer"] = aux.detach().float()
    loss = sum(terms[1:], terms[0]) if terms else out.last_hidden_state.sum() * 0.0     # (no labelled position at all: no gradient)
    parts["loss"] = loss.detach().float()
    return loss, parts


def head_terms(model, hidden, labels, alpha, kd_targets=None):
    """The output head's loss terms of a micro-batch (a list to add up) and their parts (detached floats: ce, and with
    distillation kd, kd_kl, kd_cover) for the final hidden states [B, T, d].

    Positions the teacher did not score (rows outside KDConfig.row_fraction, a dead teacher pool, Budgie-only ids) keep
    their plain next-token loss at every alpha, as Budgie2ForCausalLM._distill_loss does: per position the loss is
    (1 - alpha) CE + alpha KD where the teacher scored it and CE elsewhere, averaged over the N labelled positions. That
    function is the reference and computes it as N CE_all - alpha K CE_scored + alpha K KD over N, K the scored
    positions: three passes through the head, the second of them over every row again (a masked label still costs the
    first cluster's GEMMs). Here every position goes through each head computation it needs once: CE of the unscored
    rows (weight 1), CE of the scored rows (weight 1 - alpha) and KD of the scored rows (weight alpha), each on its own
    gathered rows, the same loss and gradients up to summation order (tests/test_kd.py). When every labelled position is
    scored the rows are not split, and at alpha 1 the CE of the scored rows is only logged (no gradient)."""
    terms, parts = [], {}
    table, head, d = model.model.embed.adaptive, model.head, hidden.shape[-1]
    h, rank = hidden[:, :-1].reshape(-1, d), head.next_token_ranks(labels, table)
    n_kd = n_label = 0
    if alpha > 0:
        valid = kd_targets[3]
        n_kd, n_label = torch.stack([valid.sum(), (rank >= 0).sum()]).tolist()      # one host sync
    covered = alpha > 0 and n_kd == n_label
    if alpha > 0 and n_kd and not covered:
        # scored rows first, then the unscored labelled ones (a stable sort of three keys: no further host sync). The
        # scored rows are labelled: targets_for only marks positions with a label.
        order = torch.sort(torch.where(valid, 0, torch.where(rank >= 0, 1, 2)), stable=True).indices
        scored, unscored = order[:n_kd], order[n_kd:n_label]
        h_s, rank_s = h.index_select(0, scored), rank.index_select(0, scored)
        ce_u, _ = head.nll_sum(h.index_select(0, unscored), rank.index_select(0, unscored), table)
        with torch.set_grad_enabled(torch.is_grad_enabled() and alpha < 1):
            ce_s, _ = head.nll_sum(h_s, rank_s, table)
        kd, entropy = distill.kd_loss(head, h_s, table, *(x.index_select(0, scored) for x in kd_targets))
        terms.append((ce_u + (1.0 - alpha) * ce_s + alpha * n_kd * kd) / n_label)
        parts["ce"] = ((ce_u + ce_s) / n_label).detach().float()
    else:
        if alpha >= 1 and covered:
            with torch.no_grad():
                ce_sum, count = head.nll_sum(h.detach(), rank, table)
            ce = ce_sum / count.clamp_min(1)
        else:
            ce_sum, count = head.nll_sum(h, rank, table)
            ce = ce_sum / count.clamp_min(1)
            terms.append((1.0 - alpha) * ce if covered else ce)
        parts["ce"] = ce.detach().float()
        if alpha > 0 and n_kd:
            kd, entropy = distill.kd_loss(head, h, table, *kd_targets)
            terms.append(alpha * kd)
    if alpha > 0 and n_kd:
        parts["kd"] = kd.detach().float()
        parts["kd_kl"] = (kd.detach() - entropy).float()
        parts["kd_cover"] = torch.tensor(n_kd / n_label)
    return terms, parts


# ---------------------------------------------------------------------------------------------------- the trainer
class Trainer:
    """One stage's run on this rank: model, optimizer, data, checkpoints (see the module docstring)."""

    def __init__(self, cfg, rt):
        self.cfg, self.rt, self.stage = cfg, rt, cfg.stage
        st = self.stage
        if rt.rank == 0:
            os.makedirs(cfg.output_dir, exist_ok=True)
        self._barrier()
        self.log = Logger(rt, cfg.output_dir)
        self.stage_index = list(STAGES).index(st.name) if st.name in STAGES else 0
        self.base = base_model_kwargs(cfg)
        self.full_blocks = Budgie2Config(**self.base).num_blocks
        for s in st.change_points():
            rows = st.tokens_at(s) / (st.seq_len_at(s) * rt.world)
            if rows < 1 or rows != int(rows):
                raise ValueError(f"stage {st.name} step {s}: {st.tokens_at(s)} tokens per step do not split into {rt.world} "
                                 f"rank(s) x whole rows of {st.seq_len_at(s)}")
            if st.blocks_at(s, self.full_blocks) > self.full_blocks:
                raise ValueError(f"stage {st.name}: growth to {st.blocks_at(s, self.full_blocks)} blocks, the model "
                                 f"config has {self.full_blocks}")
        if rt.device.type == "cuda" and cfg.kernels:
            kernels.configure(**{k: True for k in cfg.kernels})
        if rt.device.type == "cuda":                 # compile + self-test the CSA / HCA kernels now, not inside step 0's forward
            from .. import compressed_kernels
            self.log(f"CSA / HCA Triton kernels {'usable' if compressed_kernels.available(rt.device) else 'NOT usable: reference path'}"
                     f" on {rt.device}")
            from .. import fused_elementwise      # likewise the fused elementwise kernels (BUDGIE2_FUSED_ELEMENTWISE)
            self.log(f"fused elementwise kernels on {rt.device}: {fused_elementwise.prepare(rt.device) or 'all off'}")

        # --- weights: resume > init_from > fresh -------------------------------------------------------------
        resume_dir = checkpointing.latest(cfg.output_dir) if cfg.resume else None
        init_dir = None if resume_dir else self._init_dir()
        opt_dir = None                       # where a start from init_from takes its optimizer state
        if init_dir and st.init_optimizer_state:
            opt_dir = self._source(st.init_optimizer_from) if st.init_optimizer_from else init_dir
            if not os.path.isfile(os.path.join(opt_dir, checkpointing.TRAINER_STATE)):
                raise FileNotFoundError(f"stage {st.name}: {opt_dir} has no {checkpointing.TRAINER_STATE}, so no optimizer "
                                        "state (set stage.init_optimizer_from to a checkpoint, or stage."
                                        "init_optimizer_state false)")
        src = resume_dir or init_dir
        blocks = (checkpointing.saved_blocks(src) if src else st.blocks_at(0, self.full_blocks))
        t0 = time.time()
        embed = src is None and bool(cfg.embed_init and cfg.vocab_order)
        model = build_model(cfg, blocks, rt.device, fresh=src is None, log=self.log, embed=rt.rank == 0)
        if embed and rt.distributed:      # rank 0 initialised the adaptive tables from Qwen: every rank takes its copy
            for p in model.model.embed.adaptive.parameters():
                dist.broadcast(p.data, src=0)
        if src:
            checkpointing.load_weights(model, src)
        self.log(f"model: {sum(p.numel() for p in model.parameters()) / 1e9:.4f}B parameters, {blocks} blocks "
                 f"({model.config.num_hidden_layers} layers), vocabulary {model.config.vocab_size}; "
                 + (f"resumed from {resume_dir}" if resume_dir else f"weights from {init_dir}" if init_dir else
                    f"fresh (seed {cfg.seed}, vocab order {os.path.basename(cfg.vocab_order) or 'identity'})")
                 + f" in {time.time() - t0:.0f} s; kernels {kernels.active() if rt.device.type == 'cuda' else 'off (CPU)'}")

        # --- trainer state of a resume ---------------------------------------------------------------------
        self.step = 0
        self.scaler = optim.LossScaler(cfg.scaler_init, cfg.scaler_growth_interval, cfg.scaler_min, cfg.scaler_max)
        self.kd_state = {"stopped": False, "streak": 0, "stopped_at": None, "teacher_ce": st.kd.teacher_ce}
        self.last_growth = None          # (step, blocks before) of the latest growth: the freeze and the LR re-warm
        owners, opt_parts, sampler_state, engram_state, ema_parts = None, None, None, None, None
        if resume_dir:
            ts = torch.load(os.path.join(resume_dir, checkpointing.TRAINER_STATE), map_location="cpu", weights_only=False)
            if ts["stage"] != st.name:
                raise ValueError(f"{resume_dir} is a checkpoint of stage {ts['stage']}, this run is stage {st.name}")
            self.step = ts["step"]
            self.scaler.load_state_dict(ts["scaler"])
            self.kd_state.update(ts.get("kd", {}))
            self.last_growth = ts.get("last_growth")
            ranks = checkpointing.load_rank_files(resume_dir)
            opt_parts = [r["optimizer"] for r in ranks.values()]
            ema_parts = [r["ema"] for r in ranks.values() if "ema" in r]
            sampler_state = ranks[0]["sampler"]                # the same on every rank (data.py)
            if ts["world"] == rt.world:
                owners = ts.get("owners")
                engram_state = ranks[rt.rank].get("engram")
            else:
                engram_state = ranks[min(ranks)].get("engram")   # a full replica on every rank: any rank's will do
                self.log(f"resume: checkpoint written by {ts['world']} ranks, this run has {rt.world}: optimizer shards "
                         f"are re-balanced; the random windows of each rank change (a stage pool's do not)"
                         + (f"; the Engram moments come from rank {min(ranks)}'s copy" if engram_state is not None else ""))
            del ranks
        elif opt_dir:
            ts = torch.load(os.path.join(opt_dir, checkpointing.TRAINER_STATE), map_location="cpu", weights_only=False)
            self.scaler.load_state_dict(ts["scaler"])
            ranks = checkpointing.load_rank_files(opt_dir)
            opt_parts = [r["optimizer"] for r in ranks.values()]
            engram_state = ranks[min(ranks)].get("engram")       # every rank keeps a full replica of the Engram moments
            self.log(f"optimizer state and loss scale from {opt_dir}")
            del ranks

        self.drop, self.shape, self.first_step_of_shape, self.offload = None, None, False, None
        self.paths_logged = False
        self.alloc_retries = 0                    # torch.cuda num_alloc_retries at the last log window
        self.plan = None
        self.graphs = None
        if cfg.cuda_graphs:
            self.graphs = hooks.external(cfg.cuda_graph_module)
            if self.graphs is None:
                self.log(f"cuda_graphs: {cfg.cuda_graph_module} is not available in this checkout; running without")
        self._install(model, owners)
        if opt_parts is not None:
            fresh = self.opt.load_state_dicts(opt_parts)
            if fresh:
                self.log(f"{'resume' if resume_dir else 'init'}: {len(fresh)} parameters had no optimizer state "
                         f"({fresh[:3]}...), starting from zero")
            if not resume_dir:
                self.opt.step_count = 0
            del opt_parts
        self.opt.init_state()
        if engram_state is not None and self.engram is not None:
            self.engram.load_state_dict(engram_state)
        elif opt_dir and (engram_state is not None) != (self.engram is not None):
            self.log("init: the Engram tables' moments start from zero (model_config engram_offload differs from the run "
                     "the checkpoint comes from: pass the same value to every stage)")
        self.log(self.opt.describe())
        self.ema = ema.WeightEMA(cfg.ema_decay, cfg.ema_interval, self.opt) if cfg.ema_decay else None
        if self.ema is not None:
            if ema_parts:
                self.ema.load_state_dicts(ema_parts)
            self.log(f"weight EMA: decay {cfg.ema_decay} (half-life {math.log(2) / (1 - cfg.ema_decay):.0f} steps), "
                     f"folded in every {cfg.ema_interval} steps, host memory, sharded like the optimizer"
                     + (" (resumed)" if ema_parts else ""))

        # --- data, eval, distillation, checkpoints -----------------------------------------------------------
        self.sampler = data.TokenSampler(cfg.data_dir, st.mix, self.model.config.bos_token_id, self.rows_and_len,
                                         st.steps, rt.rank, rt.world, cfg.holdout_fraction, cfg.data_seed,
                                         self.stage_index, st.document_mask, st.pool_dir, log=self.log)
        if self.sampler.pool is not None:
            data.check_pool(self.sampler.pool, st, rt.world, self.log)
        if sampler_state is not None:
            self.sampler.load_state_dict(sampler_state)
        self.eval_windows, self.eval_sources = self._eval_set() if cfg.eval_interval or cfg.eval_at_start else (None, None)
        # alpha 0 at every point (the ported stages): no teacher is ever asked, so none is connected to, even when a
        # launch command copied from stage 1 enables distillation
        kd_unused = all(alpha <= 0 for _, alpha in st.kd.alpha_points)
        self.auto_rows = (distill.AutoRows(st.kd.auto_wait_target, st.kd.auto_max_fraction, self.kd_state.get("rows"))
                          if st.kd.row_fraction == "auto" else None)
        self.kd_client = (distill.make_client(st.kd, self.model.config.vocab_size)
                          if st.kd.enabled and not kd_unused and not self.kd_state["stopped"] else None)
        if st.kd.enabled and kd_unused:
            self.log(f"distillation: enabled, but alpha is 0 throughout stage {st.name}: no teacher client")
        elif st.kd.enabled:
            rows = (f"adaptive (wait target {st.kd.auto_wait_target:g} s, at most {st.kd.auto_max_fraction:g} of a batch)"
                    if self.auto_rows is not None else f"{st.kd.row_fraction:g} of each batch")
            self.log(f"distillation: alpha {list(st.kd.alpha_points)}, rows {rows}, up to {st.kd.max_seq_len} tokens, client {st.kd.client}"
                     + (f" {list(st.kd.addresses)}" if st.kd.addresses else "")
                     + (", STOPPED at step %s" % self.kd_state["stopped_at"] if self.kd_state["stopped"] else ""))
        self.ckpt = checkpointing.AsyncCheckpointer(cfg.output_dir, rt.rank, rt.world,
                                                    st.keep_checkpoints or cfg.keep_checkpoints,
                                                    cfg.tokenizer_dir, log=self.log,
                                                    keep_full=cfg.keep_full_checkpoints)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="prefetch")
        self.pending = None
        self.stop_requested = False
        if cfg.graceful_stop:
            signal.signal(signal.SIGTERM, self._on_term)
        self.log(f"stage {st.name}: steps {self.step} -> {st.steps} on {rt.world} rank(s); phases "
                 f"{[(p.steps, p.seq_len) for p in st.phases]}, tokens per step "
                 f"{list(st.batch_ramp) if st.batch_ramp else st.tokens_per_step}, growth "
                 f"{list(st.growth) or self.full_blocks} ({st.growth_init}, freeze {st.growth_freeze_steps}, re-warm "
                 f"{st.growth_warmup_steps}), drop path {list(st.drop_path) or 'off'}, LR {list(st.lr)}; "
                 f"output {cfg.output_dir}")

    # ------------------------------------------------------------------ model installation
    def _install(self, model, owners=None, previous=None):
        """Make `model` the run's model: train mode, gradient buffers, optimizer (owners fixed by `owners`,
        state adopted from the `previous` optimizer), gradient reducer, stochastic-depth hooks, Engram offload. Called
        at start-up and after every growth; the per-step settings (checkpointing, freeze, drop mask) follow in
        prepare()."""
        cfg, rt = self.cfg, self.rt
        self.model = model
        model.train()
        self.set_rope(self.step)
        self.shape = None                              # checkpointing is set again by prepare()
        if rt.distributed:
            sums = [None] * rt.world
            dist.all_gather_object(sums, weight_checksum(model))
            if len(set(sums)) != 1:
                raise RuntimeError(f"ranks hold different weights: {sums}")
        prev_engram = getattr(self, "engram", None)
        self.engram = EngramOffload(model, cfg, rt.device) if getattr(model.config, "engram_offload", False) else None
        if prev_engram is not None:
            if self.engram is not None:
                self.engram.load_state_dict(prev_engram.state_dict())
            prev_engram.close()
        self.names = {p: n for n, p in model.named_parameters()}
        self.all_params = [p for p in model.parameters() if p.requires_grad]
        for p in self.all_params:
            p.grad = torch.zeros_like(p)          # kept for the whole run: autograd accumulates into them in place
        self.opt = optim.Optimizer(model, cfg, rt.rank, rt.world, owners=owners)
        if previous is not None:
            self.opt.adopt(previous)
        self.reducer = optim.GradReducer(self.all_params, rt.world, rt.device, cfg.allreduce_bucket_elements)
        self.drop = drop_path.DropPath(model, cfg.drop_path_scale) if self.stage.drop_path else None
        self.frozen_from = None                   # first trainable block while a growth freeze holds, else None
        self.layer_of = {}                        # parameter -> decoder layer index (stochastic depth)
        for i, layer in enumerate(model.model.layers):
            for p in layer.parameters():
                self.layer_of[p] = i

    def grow_to(self, blocks, step):
        """Append blocks up to `blocks` (growth.grow), keep every old parameter's optimizer state and owner."""
        cfg, rt = self.cfg, self.rt
        old_blocks, t0 = self.model.config.num_blocks, time.time()
        if self.ema is not None:
            self.ema.wait()                           # its copy of the old weights must land before they are freed
        if self.engram is not None:
            self.engram.synchronize()                 # growth.grow reads the host tables
        if self.drop is not None:
            self.drop.remove()
        if self.offload is not None:
            self.offload.remove()
            self.offload = None
        if self.graphs is not None:
            self.graphs.remove(self.model)
        new, sources, fresh = growth.grow(self.model, blocks, self.base, self.stage.growth_init, seed=cfg.seed + step)
        previous, owners = self.opt, self.opt.owner_map()
        for p in self.all_params:
            p.grad = None
        self.model = self.opt = self.reducer = None
        self.all_params = []
        if rt.device.type == "cuda":
            torch.cuda.empty_cache()
        self._install(place(new, cfg, rt.device), owners, previous)
        del previous
        self.opt.init_state()
        if self.ema is not None:
            self.ema.attach(self.opt)
        self.last_growth = (step, old_blocks)
        self.log(f"step {step}: GROWTH {old_blocks} -> {blocks} blocks ({sum(p.numel() for p in self.model.parameters()) / 1e9:.4f}B), "
                 f"{self.stage.growth_init}, new blocks copy {sources}; {len(fresh)} parameters fresh; "
                 f"{time.time() - t0:.0f} s")
        self.log.record(kind="growth", step=step, blocks_before=old_blocks, blocks=blocks, sources=sources)

    # ------------------------------------------------------------------ per-step settings
    @property
    def save_interval(self):
        return self.stage.save_interval or self.cfg.save_interval

    def set_rope(self, step):
        """The stretched rotary positions at `step`: the model's configured rope_extension from stage.rope_from_step
        on, none before."""
        extension = self.base.get("rope_extension")
        return bool(extension) and set_rope_extension(self.model, extension if step >= self.stage.rope_from_step else None)

    def rows_and_len(self, step):
        """(rows of this rank, sequence length) at `step`."""
        st = self.stage
        n = st.seq_len_at(step)
        return st.tokens_at(step) // (n * self.rt.world), n

    def stage_rows(self, seq_len):
        """The most rows per rank any step of the stage has at row length `seq_len` (what the micro-batch has to divide)."""
        st = self.stage
        tokens = {st.tokens_at(s) for s in st.change_points() if st.seq_len_at(s) == seq_len} or {st.tokens_per_step}
        return max(t // (seq_len * self.rt.world) for t in tokens)

    def micro_rows(self, rows, seq_len, blocks):
        """Rows per micro-batch: the plan's (recompute.plan, "auto") or TrainConfig.depth_setting's micro_tokens // seq_len
        ("manual"), lowered to a divisor of rows."""
        if self.plan is not None and self.plan[0] == (blocks, seq_len):
            want = self.plan[1].micro_rows
        else:
            want = max(1, self.cfg.depth_setting(blocks, seq_len)[0] // seq_len)
        return max(d for d in range(1, min(want, rows) + 1) if rows % d == 0)

    def plan_recompute(self, rows, seq_len, blocks):
        """recompute.plan for this model on this GPU, with the rows of the largest batch of the stage at this length (the
        micro-batch is then lowered to a divisor of every step's rows); None when the plan is manual or on a CPU."""
        cfg = self.cfg
        if cfg.recompute != "auto" or self.rt.device.type != "cuda":
            return None
        pattern = self.model.config.block_pattern
        layer_kinds = [pattern[i % len(pattern)] for i in range(len(self.model.model.layers))]
        gib = 2.0 ** 30
        weights = sum(p.numel() * p.element_size() for p in self.model.parameters() if p.device.type == "cuda")
        static = 2 * weights + self.opt.state_bytes()                      # fp16 weights + gradients of the same size
        budget = (cfg.memory_budget_gib or torch.cuda.get_device_properties(self.rt.device).total_memory / gib - 1.1) * gib
        forced = tuple(cfg.recompute_kinds) if cfg.recompute_kinds is not None else None
        if cfg.cuda_graphs and forced is None:
            forced = ()                      # a captured stack does not combine with checkpointed layers (cuda_graph.py)
        return recompute.plan(layer_kinds, rows, seq_len, static, budget, cfg.max_micro_rows, forced)

    def freeze_window(self, step):
        """The first block that trains when `step` lies in the growth_freeze_steps window after the last growth, else
        None."""
        g, n = self.last_growth, self.stage.growth_freeze_steps
        if g is None or not n or not g[0] <= step < g[0] + n:
            return None
        return g[1]

    def lr_at(self, step):
        """The schedule's LR times the post-growth re-warm (from the growth, and again from the end of its freeze)."""
        lr = piecewise(self.stage.lr, step)
        w, g = self.stage.growth_warmup_steps, self.last_growth
        if w and g is not None:
            for start in sorted({g[0], g[0] + self.stage.growth_freeze_steps}):      # one ramp when there is no freeze
                if start <= step < start + w:
                    lr *= (step - start + 1) / w
        return lr

    def prepare(self, step):
        """Bring the run to the shape the stage table asks for at `step` (module docstring); returns the step's set of
        active parameter names and the skipped layers."""
        st, cfg = self.stage, self.cfg
        blocks = st.blocks_at(step, self.full_blocks)
        if blocks > self.model.config.num_blocks:
            self.grow_to(blocks, step)
        if self.set_rope(step):
            self.shape = None                     # (a captured CUDA graph holds the old tables: planned again)
        if self.stage.rope_from_step and step == self.stage.rope_from_step:
            self.log(f"step {step}: rope extension on: {self.model.config.rope_extension}")
        rows, seq_len = self.rows_and_len(step)
        blocks = self.model.config.num_blocks
        if self.shape != (blocks, seq_len):
            _, frac, off = cfg.depth_setting(blocks, seq_len)
            n_layers = len(self.model.model.layers)
            self.plan = None
            plan = self.plan_recompute(self.stage_rows(seq_len), seq_len, blocks)
            if plan is not None:
                self.plan = ((blocks, seq_len), plan)
                ckpt = set_checkpointing(self.model, compile=cfg.compile, compile_mode=cfg.compile_mode, kinds=plan.kinds)
            else:
                ckpt = set_checkpointing(self.model, frac, cfg.compile, cfg.compile_mode)
            if self.offload is not None:
                self.offload.remove()
            offloaded = hooks.offload_layers(n_layers, ckpt, off)
            self.offload = hooks.install_offload(self.model, offloaded, cfg.activation_offload_module)
            self.shape, self.first_step_of_shape = (blocks, seq_len), True
            micro = self.micro_rows(rows, seq_len, blocks)
            graphed = False
            if self.graphs is not None:
                graphed = bool(self.graphs.install(self.model, rows=micro, seq_len=seq_len, log=self.log))
            self.log(f"step {step}: {blocks} blocks x {seq_len} tokens: {rows} rows per rank in micro-batches of "
                     f"{micro}, {len(ckpt)} of {n_layers} layers recomputed in backward"
                     + (f" ({plan.describe()})" if plan is not None else " (manual settings)")
                     + (f", {len(offloaded)} with activations offloaded to host memory" if offloaded else "")
                     + (", CUDA graphs" if graphed else ""))
        frozen_from = self.freeze_window(step)
        if frozen_from != self.frozen_from:
            rx = re.compile(growth.new_block_regex(self.model.config, frozen_from)) if frozen_from is not None else None
            for p in self.all_params:
                p.requires_grad_(rx is None or bool(rx.search(self.names[p])))
            self.frozen_from = frozen_from
            self.log(f"step {step}: growth freeze " + (f"ON: only blocks {frozen_from}+ train" if rx else "OFF"))
        skipped = []
        if self.drop is not None:
            p_max = piecewise(st.drop_path, step) if frozen_from is None else 0.0
            skipped, keep = drop_path.drop_mask(cfg.drop_path_seed, step, len(self.model.model.layers), p_max,
                                                self.drop.protected)
            self.drop.set(skipped, keep)
            if p_max <= 0 and piecewise(st.drop_path, st.steps) <= 0 and step >= max(s for s, _ in st.drop_path):
                self.drop.remove()                # annealed to 0 for good: the plain layers from here on
                self.drop = None
        skip = set(skipped)
        active = [p for p in self.all_params if p.requires_grad and self.layer_of.get(p, -1) not in skip]
        return active, skipped

    # ------------------------------------------------------------------ helpers
    def alpha(self, step):
        kd = self.stage.kd
        if not kd.enabled or self.kd_state["stopped"] or self.stage.seq_len_at(step) > kd.max_seq_len:
            return 0.0                                    # (rows longer than the teachers can read are never asked about)
        return distill.alpha_at(kd.alpha_points, step)

    def _barrier(self):
        if self.rt.distributed:
            dist.barrier()

    def _on_term(self, signum, frame):
        """First SIGTERM: checkpoint and stop at the next step boundary. A second one (a rank stuck in a collective
        never reaches it, e.g. after another rank failed): exit at once."""
        if self.stop_requested:
            os._exit(143)
        self.stop_requested = True

    def _source(self, src):
        """The directory of an init_from / init_optimizer_from value. "stage:<name>": the newest checkpoint of that
        stage's default output directory (this run's environment and overrides do not apply to it), or the directory
        itself when it holds a bare model (stage 10's average). A checkpoint short of that stage's last step is refused
        unless stage.init_from_unfinished."""
        if not src.startswith("stage:"):
            return src
        name = src.split(":", 1)[1]
        out = default_output_dir(name)
        path = checkpointing.latest(out)
        if path is None:
            if os.path.isfile(os.path.join(out, "model.safetensors")):
                return out
            why = {"10": " (write the average of stage 9 first: train/average.py last, docs/stages.md)",
                   "13": " (stage 13, DPO, has no Budgie 2 trainer; to go on without it: stage.init_from \"stage:12b\")"}
            raise FileNotFoundError(f"init_from {src}: no checkpoint in {out}{why.get(name, '')}")
        if name in STAGES:
            done, want = int(path.rsplit("-", 1)[1]), STAGES[name].steps
            if done < want:
                short = f"{src} is {path}, step {done:,} of that stage's {want:,}: it has not finished"
                if not self.stage.init_from_unfinished:
                    raise RuntimeError(f"{short} (to start from it all the same: stage.init_from_unfinished true)")
                self.log(f"WARNING: {short}")
        return path

    def _init_dir(self):
        return self._source(self.stage.init_from) if self.stage.init_from else None

    def _eval_set(self):
        """(windows [n, L] int64 tensor, source names or None): cfg.eval_set if it exists, else windows drawn once
        from the held-out tails of the stage's categories and saved as <output_dir>/eval_set.npy (so a resumed or
        later run evaluates the same windows)."""
        cfg = self.cfg
        own = os.path.join(cfg.output_dir, "eval_set.npy")
        # Rank 0 alone looks and draws; every rank then waits at the same barrier, whether or not anything was drawn
        # (a rank that decided for itself from the file's existence could find rank 0's fresh file and skip the barrier
        # rank 0 sits in, which pairs the barrier with its next collective: a hang).
        if self.rt.rank == 0 and not os.path.exists(cfg.eval_set) and not os.path.exists(own):
            arr, names = data.holdout_windows(cfg.data_dir, self.sampler.names or self.sampler.pool_names,
                                              cfg.eval_windows, cfg.eval_seq_len, cfg.holdout_fraction, cfg.data_seed)
            np.save(own + ".tmp.npy", arr)
            os.replace(own + ".tmp.npy", own)
            with open(os.path.splitext(own)[0] + ".sources.json", "w") as f:
                json.dump(names, f)
            self.log(f"eval: no {cfg.eval_set}; drew {len(arr)} windows of {cfg.eval_seq_len} from the "
                     f"held-out tails of {names} into {own}")
        self._barrier()
        path = cfg.eval_set if os.path.exists(cfg.eval_set) else own
        return data.load_eval_windows(path, cfg.eval_windows, cfg.eval_seq_len)

    # ------------------------------------------------------------------ data
    def _draw(self, step):
        """Step `step`'s rows (prefetch thread), with the teacher's targets requested when distillation is on."""
        b = self.sampler.batch(step)
        b.kd = None
        if self.kd_client is not None and self.alpha(step) > 0:
            b.kd = (distill.request(self.kd_client, b.ids, self.stage.kd.row_fraction, step) if self.auto_rows is None
                    else distill.request(self.kd_client, b.ids, rows=self.auto_rows.pick(step, len(b.ids))))
        return b

    def _next_batch(self, step):
        if self.pending is None or self.pending[0] != step:
            self.pending = (step, self.pool.submit(self._draw, step))
        batch = self.pending[1].result()
        if step + 1 < self.stage.steps:
            self.pending = (step + 1, self.pool.submit(self._draw, step + 1))
        else:
            self.pending = None
        return batch

    def _prefetch_engram(self, step, batch, micro):
        """Queue the Engram rows of `step`'s micro-batches, unless the step before did. With engram_staleness 1 also
        queue the next step's, so they are gathered while this step computes (the rows both steps read miss this
        step's update). Not ahead across a growth or a length change (its micro-batches are not planned yet), nor
        across a periodic checkpoint: a resumed run has nothing queued, so the uninterrupted run must not either."""
        engram, blocks = self.engram, self.model.config.num_blocks

        def queue(b, size):
            micros = [b.micro(s, size, "cpu") for s in range(0, b.ids.shape[0], size)]
            engram.prefetch([m[0] for m in micros], [m[2] for m in micros])

        if engram.ahead != step:
            queue(batch, micro)
        engram.ahead = None
        nxt, seq_len = step + 1, batch.ids.shape[1]
        if (engram.staleness and self.pending is not None and self.pending[0] == nxt
                and nxt % self.save_interval != 0
                and self.stage.blocks_at(nxt, self.full_blocks) <= blocks
                and self.stage.seq_len_at(nxt) == seq_len):
            later = self.pending[1].result()
            queue(later, self.micro_rows(later.ids.shape[0], seq_len, blocks))
            engram.ahead = nxt

    # ------------------------------------------------------------------ one step
    def train_step(self, step, batch):
        """Forward + backward of every micro-batch, gradient all-reduce, clip, optimizer step. Returns the step's
        stats (loss parts averaged over the micro-batches, as floats)."""
        active, skipped = self.prepare(step)             # first: a growth replaces self.model
        cfg, rt, model = self.cfg, self.rt, self.model
        lr = self.lr_at(step)
        if set_csa_dense(model, step < self.stage.csa_dense_steps):
            self.log(f"step {step}: CSA " + ("dense (indexer warm-up)" if model.config.csa_dense else "top-k selection"))
        alpha = self.alpha(step) if batch.kd is not None else 0.0
        t_kd = time.time()
        kd = distill.unpack(batch.kd.result()) if alpha > 0 else None     # blocks while the teachers are behind
        t_kd = time.time() - t_kd
        rows, seq_len = batch.ids.shape
        if self.auto_rows is not None and kd is not None:
            self.auto_rows.observe(t_kd, rows)
            self.kd_state["rows"] = self.auto_rows.rows       # in the checkpoint: a resume goes on from here
        micro = self.micro_rows(rows, seq_len, model.config.num_blocks)
        n_micro = rows // micro
        torch._foreach_zero_([p.grad for p in self.all_params])
        if self.engram is not None:
            self._prefetch_engram(step, batch, micro)
        sums, t0 = {}, time.time()
        for start in range(0, rows, micro):
            ids, labels, starts = batch.micro(start, micro, rt.device)
            targets = distill.targets_for(kd, slice(start, start + micro), labels, rt.device) if kd is not None else None
            loss, parts = forward_loss(model, ids, labels, starts, alpha, targets)
            (loss * (self.scaler.scale / n_micro)).backward()
            for k, v in parts.items():
                w = parts["kd_cover"] if k in ("kd", "kd_kl") else 1.0       # KD means are over the scored positions
                sums[k] = sums.get(k, 0.0) + v * w / n_micro
            del loss
        if sums.get("kd_cover", 0.0) > 0:
            for k in ("kd", "kd_kl"):
                sums[k] /= sums["kd_cover"]
        sync = torch.cuda.synchronize if rt.device.type == "cuda" else (lambda: None)
        sync()
        t1 = time.time()
        if rt.device.type == "cuda":
            self.mem_fwd_bwd = torch.cuda.max_memory_allocated()
        self.reducer.reduce(active)
        extra = self.engram.grad_norm_sq() if self.engram is not None else None
        found_inf, gnorm, coef = optim.grad_stats(active, self.scaler.scale, cfg.grad_clip, extra)
        t2 = time.time()
        if self.ema is not None:
            self.ema.guard()                     # the EMA's device-to-host copy of the weights has to finish before they change
        if not found_inf:
            self.opt.step(lr, coef, {self.names[p] for p in active})
        if self.engram is not None:
            self.engram.step(lr, coef, found_inf)
        self.scaler.update(found_inf)
        sync()
        times = {"t_compute": t1 - t0, "t_reduce": t2 - t1, "t_opt": time.time() - t2, "t_kd": t_kd}
        stats = {k: float(v) for k, v in sums.items()}
        stats.update(lr=lr, alpha=alpha, gnorm=gnorm, skipped=found_inf, tokens=rows * seq_len * rt.world,
                     dropped=len(skipped), blocks=model.config.num_blocks, seq_len=seq_len, **times)
        return stats

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self):
        """Mean next-token NLL over the eval windows (split across ranks, summed in fp64), overall and per source."""
        rt, model, windows = self.rt, self.model, self.eval_windows
        n_src = len(self.eval_sources) if self.eval_sources else 1
        sums = torch.zeros(2, n_src, dtype=torch.float64, device=rt.device)
        model.eval()
        index = torch.arange(len(windows))[rt.rank::rt.world]
        for i in range(0, len(index), self.cfg.eval_batch):
            idx = index[i:i + self.cfg.eval_batch]
            ids = windows[idx].to(rt.device)
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            nll, rank = model.head.token_nll(hidden, ids, model.model.embed.adaptive)
            nll, valid = nll.view(len(idx), -1).double(), (rank >= 0).view(len(idx), -1)
            src = (idx % n_src).to(rt.device)
            sums[0].index_add_(0, src, (nll * valid).sum(1))
            sums[1].index_add_(0, src, valid.sum(1).double())
        model.train()
        if rt.distributed:
            dist.all_reduce(sums)
        total = float(sums[0].sum() / sums[1].sum().clamp_min(1))
        per = {name: float(sums[0, j] / sums[1, j].clamp_min(1)) for j, name in enumerate(self.eval_sources or [])}
        return total, per

    def _kd_stop_rule(self, step, eval_ce):
        """Distillation ends for good once the student's eval CE has been at or below the teacher's for stop_patience
        evals in a row (KDConfig). Every rank decides the same: eval_ce is all-reduced, the teacher's CE broadcast."""
        kd = self.stage.kd
        if self.kd_client is None or not kd.enabled or self.kd_state["stopped"] or not kd.stop_on_teacher_ce:
            return
        if self.kd_state["teacher_ce"] is None:
            value = torch.tensor([float("nan")], dtype=torch.float64, device=self.rt.device)
            if self.rt.rank == 0:
                value[0] = distill.teacher_ce(self.kd_client, self.eval_windows.numpy())
            if self.rt.distributed:
                dist.broadcast(value, src=0)
            if math.isnan(value.item()):
                if not getattr(self, "_warned_teacher_ce", False):
                    self.log("distillation: no teacher CE (set stage.kd.teacher_ce, or a client with teacher_ce()); "
                             "the stop rule is off, alpha follows its schedule")
                    self._warned_teacher_ce = True
                return
            self.kd_state["teacher_ce"] = value.item()
            self.log(f"distillation: teacher CE on the eval windows {value.item():.4f}")
        if eval_ce <= self.kd_state["teacher_ce"]:
            self.kd_state["streak"] += 1
        else:
            self.kd_state["streak"] = 0
        if self.kd_state["streak"] >= kd.stop_patience:
            self.kd_state.update(stopped=True, stopped_at=step)
            self.kd_client = None
            self.log(f"distillation STOPPED at step {step}: student eval CE {eval_ce:.4f} <= teacher "
                     f"{self.kd_state['teacher_ce']:.4f} for {self.kd_state['streak']} eval(s); alpha 0 from here on")

    def run_eval(self, done):
        t0 = time.time()
        total, per = self.evaluate()
        self.log(f"eval step {done}: nll {total:.4f}"
                 + ("".join(f" | {k} {v:.3f}" for k, v in per.items()) if per else "") + f" ({time.time() - t0:.0f} s)")
        self.log.record(kind="eval", step=done, nll=total, per_source=per)
        if self.ema is not None and self.cfg.ema_eval and self.ema.updates:
            t0 = time.time()
            backup = self.ema.swap_in(self.model)
            try:
                ema_total, ema_per = self.evaluate()
            finally:
                self.ema.restore(self.model, backup)
            self.log(f"eval step {done} EMA weights: nll {ema_total:.4f}"
                     + ("".join(f" | {k} {v:.3f}" for k, v in ema_per.items()) if ema_per else "")
                     + f" ({time.time() - t0:.0f} s)")
            self.log.record(kind="eval_ema", step=done, nll=ema_total, per_source=ema_per)
        self._kd_stop_rule(done, total)

    # ------------------------------------------------------------------ checkpoints
    def save(self, done):
        trainer_state = {"step": done, "stage": self.stage.name, "world": self.rt.world,
                         "scaler": self.scaler.state_dict(), "kd": dict(self.kd_state), "last_growth": self.last_growth,
                         "owners": self.opt.owner_map(), "config": dataclasses.asdict(self.cfg)}
        if self.engram is not None:
            self.engram.synchronize()        # the host tables are model weights: complete before rank 0 copies them
        rank_state = {"optimizer": self.opt.state_dict(), "sampler": self.sampler.state_dict(done)}
        if self.engram is not None:
            rank_state["engram"] = self.engram.state_dict()
        if self.ema is not None:
            rank_state["ema"] = self.ema.state_dict()
        self.ckpt.save(self.model, done, trainer_state, rank_state, barrier=self._barrier)

    # ------------------------------------------------------------------ the loop
    def run(self):
        cfg, rt, st = self.cfg, self.rt, self.stage
        if cfg.eval_at_start and self.eval_windows is not None:
            self.run_eval(self.step)
        window = {"steps": 0, "n": 0, "skipped": 0, "tokens": 0, "dropped": 0, "t": time.time(), "sums": {}, "times": {}}
        stop = torch.zeros((), dtype=torch.int32, device=rt.device)
        skips, cuda = 0, rt.device.type == "cuda"
        for step in range(self.step, st.steps):
            batch = self._next_batch(step)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                mem_before = torch.cuda.memory_allocated()
            stats = self.train_step(step, batch)
            done = self.step = step + 1
            if self.ema is not None:
                self.ema.update(done)
            window["steps"] += 1
            window["dropped"] += stats["dropped"]
            for k in ("t_compute", "t_reduce", "t_opt", "t_kd"):
                window["times"][k] = window["times"].get(k, 0.0) + stats[k]
            if stats["skipped"]:
                window["skipped"] += 1
                skips += 1
                if skips >= cfg.max_consecutive_skips:
                    raise RuntimeError(f"{skips} consecutive overflowing steps at step {done} (loss scale "
                                       f"{self.scaler.scale:g}): the weights have gone non-finite")
            else:
                skips = 0
            # A skipped step overflowed in its fp16 GRADIENTS; its forward loss is as good as any other's and is logged
            # (only a non-finite loss itself is left out).
            if math.isfinite(stats.get("loss", float("nan"))):
                window["n"] += 1
                for k in LOSS_KEYS:
                    if k in stats:
                        window["sums"][k] = window["sums"].get(k, 0.0) + stats[k]
            window["tokens"] += stats["tokens"]
            if cuda and self.first_step_of_shape:
                self._log_memory(mem_before, stats)
                self.first_step_of_shape = False
                if not self.paths_logged:
                    self._log_fast_paths()
            if done % cfg.log_interval == 0 or done == st.steps:
                self._log_window(done, stats, window)
            if cfg.eval_interval and self.eval_windows is not None and (done % cfg.eval_interval == 0 or done == st.steps):
                self.run_eval(done)
            if rt.distributed:
                stop.fill_(int(self.stop_requested))
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                self.stop_requested = bool(stop.item())
            if done % self.save_interval == 0 or done == st.steps or self.stop_requested:
                self.save(done)
            if self.stop_requested:
                self.log(f"SIGTERM: stopped after step {done} (checkpoint written)")
                break
        self.ckpt.wait()
        self._barrier()

    def _log_fast_paths(self):
        """Which implementation the first step used for the layers with a fast and a fallback path (a kernel that cannot
        build or run switches itself off with a warning, so the counts are the proof): CSA / HCA Triton kernels against
        the PyTorch reference, KDA's fused CUDA chunk kernels against the hand-written path, the loss kernel."""
        from .. import compressed_kernels, fused_elementwise, kda_manual
        self.paths_logged = True
        self.log(f"fast paths used: CSA/HCA {dict(compressed_kernels.PATHS)} (calls this far, forward + recompute), "
                 f"KDA {dict(kda_manual.PATHS)} (traced calls), fused elementwise {dict(fused_elementwise.PATHS)}, "
                 f"kernels {kernels.active()}, Engram offload "
                 f"{'host store' if self.engram is not None else 'off'}, CUDA graphs {'on' if self.graphs is not None else 'off'}")

    def _log_memory(self, before, stats):
        """The memory of the first step at a new (depth, length) on this GPU (rank 0 logs; the ranks are similar)."""
        gib = 2.0 ** 30
        weights = sum(p.numel() * p.element_size() for p in self.model.parameters() if p.device.type == "cuda")
        grads = sum(p.grad.numel() * p.grad.element_size() for p in self.all_params)
        msg = (f"memory (GiB) at {stats['blocks']} blocks x {stats['seq_len']}: weights {weights / gib:.2f}, grads "
               f"{grads / gib:.2f}, optimizer state {self.opt.state_bytes() / gib:.2f} (this rank), allocated before "
               f"the step {before / gib:.2f}, peak forward+backward {self.mem_fwd_bwd / gib:.2f}, peak step "
               f"{torch.cuda.max_memory_allocated() / gib:.2f}, reserved {torch.cuda.max_memory_reserved() / gib:.2f}")
        self.log(msg)
        self.log.record(kind="memory", blocks=stats["blocks"], seq_len=stats["seq_len"], weights=weights, grads=grads,
                        optimizer=self.opt.state_bytes(), before=before, peak_fwd_bwd=self.mem_fwd_bwd,
                        peak_step=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())

    def _log_window(self, done, stats, window):
        rt = self.rt
        retries = 0                          # the allocator's cudaMalloc retries (it freed its cache and tried again) since the last window
        if rt.device.type == "cuda":
            total = torch.cuda.memory_stats(rt.device).get("num_alloc_retries", 0)
            retries, self.alloc_retries = total - self.alloc_retries, total
        means, retries = reduce_window(window, retries, rt.distributed, rt.device)
        elapsed, steps = time.time() - window["t"], max(1, window["steps"])
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if rt.device.type == "cuda" else 0.0
        parts = f"loss {means.get('loss', float('nan')):.4f} | ce {means.get('ce', float('nan')):.4f}"
        if "kd" in means:
            parts += (f" | kd {means['kd']:.4f} (kl {means['kd_kl']:.4f}, alpha {stats['alpha']:.3f}, "
                      f"scored {means['kd_cover']:.2f})")
        elif self.kd_client is not None and stats["alpha"] > 0:
            parts += f" | kd NONE SCORED (alpha {stats['alpha']:.3f}: every row trains on the next-token loss alone, teachers down?)"
        if "indexer" in means:
            parts += f" | idx {means['indexer']:.4f}"
        shape = f"{stats['blocks']}x{stats['seq_len']} {window['tokens'] / steps / 1e3:.0f}k tok/step" + (f" drop {window['dropped'] / steps:.1f}" if window["dropped"] else "")
        tm = {k: v / steps for k, v in window["times"].items()}
        ranks = ""
        if rt.distributed:      # every rank's own times: the all-reduce wait below is how far the slowest rank was behind rank 0
            mine = torch.tensor([tm["t_compute"], tm["t_kd"]], dtype=torch.float64, device=rt.device)
            every = [torch.zeros_like(mine) for _ in range(rt.world)]
            dist.all_gather(every, mine)
            ranks = (" [per rank: fwd+bwd " + "/".join(f"{t[0].item():.2f}" for t in every)
                     + ((", teacher wait " + "/".join(f"{t[1].item():.2f}" for t in every)) if self.kd_client is not None else "") + "]")
        self.log(f"step {done}/{self.stage.steps} | {parts} | lr {stats['lr']:.2e} | gnorm {stats['gnorm']:.3f} | "
                 f"scale {self.scaler.scale:g} | skipped {window['skipped']} | {shape} | "
                 f"{window['tokens'] / elapsed / 1e3:.2f}k tok/s | {elapsed / steps:.2f} s/step (fwd+bwd "
                 f"{tm['t_compute']:.2f}, all-reduce {tm['t_reduce']:.2f}, optimizer {tm['t_opt']:.2f}"
                 + (f", waiting for the teachers {tm['t_kd']:.2f}" if self.kd_client is not None else "") + f"{ranks}) | {peak:.1f} GiB peak"
                 + (f" | ALLOCATOR RETRIES {retries} (all ranks: the cache was freed and cudaMalloc tried again, the ranks fall out of step; "
                    f"lower stage.memory_budget_gib)" if retries else ""))
        pool = self.kd_client.stats() if self.kd_client is not None and hasattr(self.kd_client, "stats") else None
        cached = pool.get("rows") if pool is not None and "members" not in pool else None       # a CachedTeacher's own counts
        if pool is not None and "members" not in pool:
            pool = pool.get("live")                                  # ... and its live fallback's (None without one)
        if cached is not None and rt.rank == 0:
            self.log(f"offline cache (rank 0, rows so far): {cached}")
        if pool is not None and rt.rank == 0:
            self.log("teachers (rank 0, rows scored so far): " + ", ".join(
                f"{m['address'][0]}:{m['address'][1]} {'up' if m['connected'] else 'DOWN'} {m['tokens_per_s'] or 0:.0f} tok/s "
                f"{m['rows']} rows" for m in pool["members"]) + f"; rows without a teacher {pool['rows_dropped']}"
                + (f"; last error {pool['last_error']}" if pool["last_error"] else ""))
            self.log.record(kind="teachers", step=done, **pool)
        self.log.record(kind="train", step=done, **means, lr=stats["lr"], alpha=stats["alpha"], gnorm=stats["gnorm"],
                        scale=self.scaler.scale, skipped=window["skipped"], blocks=stats["blocks"],
                        seq_len=stats["seq_len"], dropped=window["dropped"] / steps,
                        tok_s=window["tokens"] / elapsed, s_step=elapsed / steps, peak_gib=peak, alloc_retries=retries, **tm)
        window.update(steps=0, n=0, skipped=0, tokens=0, dropped=0, t=time.time(), sums={}, times={})

    def close(self):
        try:
            self.ckpt.wait()
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)
            if self.engram is not None:
                self.engram.close()
            if self.kd_client is not None and hasattr(self.kd_client, "close"):
                self.kd_client.close()
            self.log.close()


def main(stage=None, overrides=None):
    """Run one stage (load_config(stage, overrides)) to its end or to SIGTERM; returns the Trainer (closed)."""
    cfg = load_config(stage, overrides)
    rt = init_runtime(cfg)
    trainer = Trainer(cfg, rt)
    try:
        trainer.run()
    finally:
        trainer.close()
    return trainer


if __name__ == "__main__":
    main()
    # Only after a clean end: after an error the other ranks may be inside a collective, and tearing the group down
    # would wait for them forever; exiting with the error lets torchrun stop them.
    if dist.is_initialized():
        dist.destroy_process_group()
