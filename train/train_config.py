"""Every setting of the trainer, and the stage table.

A run is one stage of STAGES (BUDGIE2_STAGE, default "1") with the knobs of TrainConfig. Nothing here is computed from
the environment except through `load_config`, which applies, in order:

    BUDGIE2_STAGE            the stage's name in STAGES
    BUDGIE2_OUTPUT_DIR       where checkpoints, train.log and metrics.jsonl go (default /home/hugo/ai/budgie2-stage<name>)
    BUDGIE2_DATA_DIR         the data root holding manifest.json and eval_set.npy (default /home/hugo/dolma_data/budgie2/budgie_mix, where
                             the data component writes them; its stage pools are in .../budgie2/stages/<stage>)
    BUDGIE2_COMPILE          1 / 0: torch.compile the decoder layers (overrides TrainConfig.compile)
    BUDGIE2_TRAIN_OVERRIDES  a JSON object (or the path of a JSON file) of TrainConfig fields; "stage.<field>" keys set
                             fields of the stage, "stage.kd.<field>" of its KD block

A later source wins: an override of output_dir, data_dir or compile beats the environment variable. (run_stage.sh watches
BUDGIE2_OUTPUT_DIR for its log and crash count: move a run it launches with that variable, not with an override.)

A stage is data: its length phases, its tokens per step (and a batch ramp), its depth (a growth table), its category
mix over the stage (interpolated), its LR points (piecewise linear: warm-up, constant, decay are just points), its
stochastic-depth schedule, where it starts from, and its distillation block. Adding a stage is adding an entry to
STAGES. docs/stages.md has the whole plan (Budgie 1's stages, ported).
"""

import dataclasses
import json
import math
import numbers
import os
import pathlib
from dataclasses import dataclass, field

from ..data import stages as data_stages

ROOT = pathlib.Path(__file__).resolve().parents[1]          # the repository root (the package budgie2)


@dataclass
class Phase:
    """`steps` optimizer steps at sequence length `seq_len` (tokens per packed row)."""
    steps: int
    seq_len: int


KD_ALPHA_FLOOR = 0.3   # lowest KD weight of any stage; the effective weight is alpha x the scored share of rows


@dataclass
class KDConfig:
    """Distillation from Qwen3.5 teachers (docs/tokenizer.md, distill.py). The loss is (1 - alpha) CE + alpha KD, KD the
    forward KL from the teacher's next-token distribution (mapped onto Budgie's vocabulary, top-k + the rest's mass) to
    the student's, at temperature 1.

    alpha follows `alpha_points` [(step, alpha)], linear in between and held past the ends (stage 1: 1 -> KD_ALPHA_FLOOR
    over its first 10,000 steps; every later stage: the floor throughout). At steps whose rows are longer than
    `max_seq_len` no teacher is asked and alpha counts as 0. The stop rule (off in every stage; it needs a plan that
    ends at 0) ends distillation for good (alpha 0 from then on, the teachers are no longer asked) once the student's
    held-out CE at an eval is at or below the teacher's on the same windows for `stop_patience` evals in a row;
    `teacher_ce` gives that number, or None to ask the KD client (client.teacher_ce(windows)).

    `row_fraction`: the share of each batch's rows sent to the teachers. A number is fixed and exact. "auto" lets
    distill.AutoRows set it from how long the steps wait for the teachers (the auto_* fields): which rows are scored then
    depends on timing, so a resumed run is not bit-identical to an uninterrupted one.

    The teachers: `addresses`, one "host:port" per teacher server (kd/teacher_server.py); with more than one, the
    client is the KD component's TeacherPool, which splits every request across the servers by their speed."""
    enabled: bool = False
    alpha_points: tuple = ((0, 1.0), (6000, KD_ALPHA_FLOOR))
    stop_on_teacher_ce: bool = False
    teacher_ce: float | None = None
    stop_patience: int = 1
    client: str = "budgie2.kd.teacher_server"   # module with make_client(cfg), TeacherPool or TeacherClient; "stub" = tests
    addresses: tuple = ()
    top_k: int = 64                 # the stub's k (a real teacher server decides its own)
    row_fraction: float | str = 1.0  # the share of each batch's rows sent to the teachers (kd.teacher_server.kd_row_fraction:
                                    # teacher tokens/s over the trainer's); the other rows train on CE alone. 1 = all;
                                    # "auto" = adaptive
    max_seq_len: int = 4096         # longest row a teacher server reads (its n_ctx): longer rows are never asked about
    auto_wait_target: float = 0.05  # "auto": seconds per step the trainer may wait for the teachers, on average
    auto_max_fraction: float = 0.25  # "auto": at most this share of a batch's rows (but at least one row)
    cache_dir: str | None = None    # an offline teacher cache (kd/cache.py) read before asking the teachers
    cache_fallback: str | None = None   # "live" (default: uncached rows go to the teachers) or "none"
    live_fraction: float = 1.0      # share of uncached rows sent to the live teachers


def validate_kd(kd, stage_name):
    """Raise ValueError for a KD block the trainer cannot run as written."""
    def number(x):
        return isinstance(x, numbers.Real) and not isinstance(x, bool)

    def bad(why):
        raise ValueError(f"stage {stage_name}: stage.kd.{why}")

    if kd.row_fraction != "auto" and not (number(kd.row_fraction) and 0 <= kd.row_fraction <= 1):
        bad(f"row_fraction must be a number in [0, 1] or \"auto\", not {kd.row_fraction!r}")
    if not (isinstance(kd.max_seq_len, int) and kd.max_seq_len >= 1):
        bad(f"max_seq_len must be an int >= 1, not {kd.max_seq_len!r}")
    if not (number(kd.auto_max_fraction) and 0 < kd.auto_max_fraction <= 1):
        bad(f"auto_max_fraction must be in (0, 1], not {kd.auto_max_fraction!r}")
    if not (number(kd.auto_wait_target) and kd.auto_wait_target >= 0):
        bad(f"auto_wait_target must be >= 0, not {kd.auto_wait_target!r}")
    points = kd.alpha_points
    if not points or any(len(p) != 2 or not (number(p[0]) and number(p[1]) and 0 <= p[1] <= 1) for p in points):
        bad(f"alpha_points must be (step, alpha in [0, 1]) pairs, not {points!r}")
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        bad(f"alpha_points must have ascending steps, not {points!r}")
    if kd.stop_on_teacher_ce and points[-1][1] != 0:
        bad(f"stop_on_teacher_ce with a plan that ends at alpha {points[-1][1]}: the stop rule would zero alpha; remove "
            "the override")


@dataclass
class Stage:
    """One training stage.

    phases: [Phase], run in order; the stage's steps are their sum. The sequence-length curriculum.
    tokens_per_step: tokens per optimizer step, all ranks together, from the end of batch_ramp on.
    batch_ramp: [(step, tokens per step)]: from `step` on, that many tokens per step (piecewise constant; before the
        first entry, the first entry's). Empty: tokens_per_step throughout. At sequence length n each rank trains
        tokens / (n * world) rows per step, in micro-batches (TrainConfig.depth_settings).
    growth: [(step, num_blocks)]: the model has the blocks of the last entry with step <= the current step; a later entry
        appends blocks (train/growth.py) at the start of its step. Empty: TrainConfig.model_config's depth throughout.
    growth_init: how appended blocks start: "stack" (copies of the top blocks of the old stack) or "stack_zero" (the
        same copies with their output projections zeroed, so the grown model computes exactly what the old one did).
    growth_freeze_steps: for this many steps after a growth only the new blocks train (the rest is frozen).
    growth_warmup_steps: after a growth (and again after its freeze) the LR ramps linearly from 0 back to the schedule's
        over this many steps.
    drop_path: [(step, p_max)], piecewise linear, held past the ends; stochastic depth (train/drop_path.py) drops
        layer i of L with probability p_max * (i + 1) / L, the same layers on every rank. Empty or 0: off.
    mix: [(fraction of the stage's steps, {category: weight})], linearly interpolated between the points and
        normalized; every row's category is drawn from it.
    lr: [(step, lr)], piecewise linear, held past the last point. Warm-up / constant / decay are three segments.
    init_from: None (a fresh model), a checkpoint directory, or "stage:<name>" (the newest checkpoint of that stage's
        default output directory, default_output_dir, or that directory itself where it is a bare model such as an
        average). Only used when the stage's own output directory has no checkpoint to resume.
    init_from_unfinished: allow "stage:<name>" (init_from or init_optimizer_from) to take a checkpoint short of that
        stage's last step; otherwise the start is refused (the depth and LR chain would be off).
    init_optimizer_state: take the optimizer moments (the Engram store's too) and loss scale from init_from (else they
        start fresh).
    init_optimizer_from: with init_optimizer_state, take them from this checkpoint (or "stage:<name>") instead: for a
        start from averaged weights, which carry no optimizer state.
    pool_dir: the stage pool (the data component's data/pools.py, read by data.py) or None for random windows of the mix.
    document_mask: regex of categories whose rows get document masking (each packed document computed alone).
    csa_dense_steps: the first steps of the stage run every CSA layer dense (config.csa_dense), the indexer warm-up.
    model: Budgie2Config fields this stage sets (e.g. rope_extension for the long stages); applied to a new model and
        to a loaded checkpoint.
    rope_from_step: the model's rope_extension (from `model` or TrainConfig.model_config) acts from this step on; the
        steps before train without it.
    keep_checkpoints, save_interval: this stage's own values of TrainConfig's (None = TrainConfig's).
    """
    name: str
    phases: tuple
    tokens_per_step: int
    mix: tuple
    lr: tuple
    batch_ramp: tuple = ()
    growth: tuple = ()
    growth_init: str = "stack"
    growth_freeze_steps: int = 0
    growth_warmup_steps: int = 0
    drop_path: tuple = ()
    init_from: str | None = None
    init_from_unfinished: bool = False
    init_optimizer_state: bool = False
    init_optimizer_from: str | None = None
    pool_dir: str | None = None
    document_mask: str = r"^(img_|sft)"
    csa_dense_steps: int = 0
    kd: KDConfig = field(default_factory=KDConfig)
    model: dict = field(default_factory=dict)
    rope_from_step: int = 0
    keep_checkpoints: int | None = None
    save_interval: int | None = None

    @property
    def steps(self):
        return sum(p.steps for p in self.phases)

    def seq_len_at(self, step):
        """The phase's sequence length at `step` (the last phase's past the end)."""
        end = 0
        for ph in self.phases:
            end += ph.steps
            if step < end:
                return ph.seq_len
        return self.phases[-1].seq_len

    def tokens_at(self, step):
        """Tokens per optimizer step at `step` (batch_ramp, else tokens_per_step)."""
        return int(step_table(self.batch_ramp, step)) if self.batch_ramp else self.tokens_per_step

    def total_tokens(self):
        """Tokens all ranks read in the whole stage (the sum of tokens_at over its steps)."""
        return sum(self.tokens_at(s) for s in range(self.steps))

    def pool_phases(self, block):
        """The window-length schedule in a stage pool's units: [(first block, end block, seq_len)], one entry per phase,
        derived from the step tables (phases and batch ramp), since the trainer reads the pool as one token stream of
        `block`-token blocks and a phase of the stage ends where the tokens of its steps do. The pool's own pool.json
        schedule (data/stages.py: billions of tokens) is a proposal made before the trainer's step tables existed and
        need not agree; this one is what the trainer reads, so cache fills and the reader use it (data.check_pool).
        Raises when a phase boundary falls inside a block."""
        out, tokens, step = [], 0, 0
        for ph in self.phases:
            first = tokens
            for s in range(step, step + ph.steps):
                tokens += self.tokens_at(s)
            step += ph.steps
            if first % block or tokens % block:
                raise ValueError(f"stage {self.name}: a phase of {ph.seq_len}-token rows ends at stream token {tokens:,}, "
                                 f"not a multiple of the pool's {block}-token blocks")
            out.append((first // block, tokens // block, ph.seq_len))
        return out

    def blocks_at(self, step, default):
        """num_blocks at `step` from the growth table (`default`, the model config's, without one)."""
        return int(step_table(self.growth, step)) if self.growth else default

    def change_points(self):
        """Every step at which the sequence length, the tokens per step or the depth may change (and 0)."""
        pts, end = {0}, 0
        for ph in self.phases:
            pts.add(end)
            end += ph.steps
        pts.update(int(s) for s, _ in self.batch_ramp)
        pts.update(int(s) for s, _ in self.growth)
        return sorted(p for p in pts if p < max(1, self.steps))


def piecewise(points, x):
    """The piecewise-linear function through `points` [(x, y)] at x, held constant past the first and last points
    (LR, KD alpha and drop-path schedules)."""
    pts = sorted(points)
    if x <= pts[0][0]:
        return float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return float(y0 + (y1 - y0) * (x - x0) / max(1e-12, x1 - x0))
    return float(pts[-1][1])


def step_table(points, x):
    """The piecewise-constant function of `points` [(x, y)]: y of the last point with x_i <= x (the first point's y
    before it). The batch ramp and the growth table."""
    pts = sorted(points)
    y = pts[0][1]
    for x0, y0 in pts:
        if x0 <= x:
            y = y0
    return y


def wsd(peak, warmup, steps, decay_fraction=0.2, final_ratio=0.1):
    """LR points for warm-up (0 -> peak over `warmup` steps), constant, then a linear decay to final_ratio * peak over
    the last decay_fraction of the stage."""
    decay_from = int(steps * (1 - decay_fraction))
    return ((0, 0.0), (warmup, peak), (decay_from, peak), (steps, peak * final_ratio))


# Stage 1 = Budgie 1's stage 1 (user decision 2026-12-07; data/stages.py holds its mix), with Budgie 2's depth plan:
#   steps       0 - 15,750   1 block (0.36B)
#   steps  15,750 - 31,017   2 blocks, grown midway by tokens (stack_zero: the grown model computes the same function)
# 3.0B tokens at 1,024, 49k per step for the first 1,000 steps, then 98k. LR as Budgie 1: warm-up to 4e-4 over 1,000
# steps, then stage 1's slice of its stages 1-8 cosine (3.97e-4 at the end); the Muon group runs at 5x (GROUPS). No drop
# path (Budgie 1 had none). Distillation (alpha 1 -> KD_ALPHA_FLOOR by step 10,000, then held) is switched on by the launch
# overrides; CSA dense for the first 1,000 steps (the indexer warm-up). Stages 2 on follow below.
_S1_STEPS = 31_017
_S1_TOKENS = 36 * 4096          # 147,456: 12 rows of 4096 per GPU on 3 GPUs (the smoke stage's)

STAGES = {
    "1": Stage(name="1", phases=(Phase(_S1_STEPS, 1024),), tokens_per_step=96 * 1024,
               batch_ramp=((0, 48 * 1024), (1_000, 96 * 1024)),
               growth=((0, 1), (15_750, 2)), growth_init="stack_zero", growth_freeze_steps=0,
               growth_warmup_steps=200,
               mix=tuple((f, dict(m)) for f, m in data_stages.S1_SCHEDULE),
               lr=((0, 0.0), (1_000, 4e-4), (_S1_STEPS, 3.968e-4)),
               pool_dir="/home/hugo/dolma_data/budgie2/stages/1",    # read-once block pool (data/stages.py): its mix, not `mix`
               csa_dense_steps=1000,
               kd=KDConfig(enabled=False, alpha_points=((0, 1.0), (10_000, KD_ALPHA_FLOOR)), stop_on_teacher_ce=False)),
    # A few steps on whatever the data root holds; for trying a launch end to end (mix replaced by the override).
    "smoke": Stage(name="smoke", phases=(Phase(20, 4096),), tokens_per_step=_S1_TOKENS,
                   mix=((0.0, {"finephrase": 1.0}),), lr=((0, 1e-4),)),
}

# ------------------------------------------------------------------------------------------------ stages 2 - 14
# Budgie 1's stages 2, 2b, 3-9, 11, 12a, 12b and 14 (docs/stages.md). Tokens per window length and the mixes are Budgie
# 1's (data/stages.py, data/budgie1_plan.py), in Budgie 2 steps (data_stages.step_tokens), without 1M-token phases. The
# depth plan is the user's (2026-12-07). LR: Budgie 1's schedule of each stage by TOKENS (positions below are tokens
# into Budgie 1's stage; data_stages.step_at maps them to steps); the Muon group runs at 5x it (GROUPS), as in stage 1.
# Every stage starts from the newest checkpoint of the stage before it, with its optimizer state, as Budgie 1 did.
# Stage 10 is not a training stage: `python train/average.py last <stage 9's output> --n 16 --out <stage 10's output>`.
# Stage 13 (DPO) has no Budgie 2 trainer.
_POOLS = "/home/hugo/dolma_data/budgie2/stages"
ROPE_1M = {"type": "yarn", "factor": 8.0, "original_max_position_embeddings": 131072, "beta_fast": 32, "beta_slow": 1}
_B1_STEP = 131_072          # Budgie 1's tokens per step up to 128k: its step numbers and warm-ups in tokens


def default_output_dir(stage_name):
    return f"/home/hugo/ai/budgie2-stage{stage_name}"


def _lr_points(name, points):
    """((step, lr), ...) from [(tokens into Budgie 1's stage, lr)]; a repeated position is a step change."""
    out = []
    for position, lr in points:
        step = data_stages.step_at(name, position)
        if out and step <= out[-1][0]:
            if abs(out[-1][1] - lr) < 1e-12:
                continue
            step = out[-1][0] + 1
        out.append((step, lr))
    return tuple(out)


def _cosine(name, peak, final, warmup_tokens=0, offset=0, total=None, end=None, samples=32):
    """[(position, lr)]: the cosine from `peak` to `final` over `total` tokens (default: the stage's), this stage
    covering [offset, offset + end) of it, after a linear warm-up from 0 over `warmup_tokens` (Budgie 1's
    _cosine_span_lr)."""
    end = end or data_stages.budgie1_tokens(name)
    total = total or end

    def at(x):
        return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * min(1.0, (offset + x) / total)))
    xs = sorted({end * i / samples for i in range(samples + 1)} | {warmup_tokens})
    return ([(0, 0.0)] if warmup_tokens else []) + [(x, at(x)) for x in xs if x >= warmup_tokens]


def _line_4_8(name):
    """Stages 4-8: one line 6e-5 -> 5e-5 by tokens over the five of them."""
    order = ("4", "5", "6", "7", "8")
    total = sum(data_stages.budgie1_tokens(s) for s in order)
    done = sum(data_stages.budgie1_tokens(s) for s in order[:order.index(name)])
    end = data_stages.budgie1_tokens(name)
    return [(0, 6e-5 - 1e-5 * done / total), (end, 6e-5 - 1e-5 * (done + end) / total)]


# Stage 2 as Budgie 1 RAN it (its config.py records the history): stage 1's cosine (4e-4 -> 5e-5 over 48.9B tokens)
# went on to its step 18,000, then 1e-4 to step 24,000 (a drop made by hand when the eval stalled), then a line from 8e-5
# to 7.824e-5 at the stage's end. Stage 3 likewise: three re-aimed lines.
_S2_DROP_1, _S2_DROP_2, _S2_END_LR = 18_000 * _B1_STEP, 24_000 * _B1_STEP, 7.824258e-5
_S2_COSINE = _cosine("2", 4e-4, 5e-5, offset=data_stages.S1_BILLIONS * 1e9, total=48_868_753_408, end=_S2_DROP_1, samples=4)
_LR = {
    "2": _S2_COSINE + [(_S2_DROP_1, 1e-4), (_S2_DROP_2, 1e-4), (_S2_DROP_2, 8e-5),
                       (data_stages.budgie1_tokens("2"), _S2_END_LR)],
    "2b": [(0, _S2_END_LR)],
    "3": [(0, _S2_END_LR), (28_000 * _B1_STEP, 7.645e-5), (38_000 * _B1_STEP, 7.566e-5),
          (data_stages.budgie1_tokens("3"), 6e-5)],
    **{n: _line_4_8(n) for n in ("4", "5", "6", "7", "8")},
    "9": _cosine("9", 8e-5, 5e-5),
    "11": _cosine("11", 4e-5, 1e-5, warmup_tokens=100 * _B1_STEP),
    "12a": _cosine("12a", 2e-5, 5e-6, warmup_tokens=300 * _B1_STEP),
    "12b": _cosine("12b", 1e-5, 1e-6, warmup_tokens=100 * _B1_STEP),
    "14": _cosine("14", 3e-6, 1e-6, warmup_tokens=50 * _B1_STEP),
}
# (blocks at the start, blocks from the middle of the stage on or None): the user's depth plan; stage 1 is 1 -> 2.
_DEPTH = {"2": (3, None), "2b": (3, None), "3": (4, 5), "4": (6, None), "5": (7, 8), "6": (9, None), "7": (10, None),
          **{n: (10, None) for n in ("8", "9", "11", "12a", "12b", "14")}}
_INIT = {"2": "1", "2b": "2", "3": "2b", "4": "3", "5": "4", "6": "5", "7": "6", "8": "7", "9": "8", "11": "10",
         "12a": "11", "12b": "12a", "14": "13"}


def _middle_step(phases):
    """The first step with half of the stage's tokens behind it. phases: [(seq_len, steps, tokens per step, ...)]."""
    total, done, step = sum(p[1] * p[2] for p in phases), 0, 0
    for _, steps, per_step, *_ in phases:
        if done + steps * per_step >= total / 2:
            return step + math.ceil((total / 2 - done) / per_step)
        done, step = done + steps * per_step, step + steps
    return step


def _mix_by_step(name, phases):
    """The stage's pool mix as Stage.mix points (fraction of the steps): used only when the pool is switched off."""
    steps = sum(p[1] for p in phases)
    out = []
    for billions, mix in data_stages.stage(name)["points"]:
        tokens, done, step = billions * 1e9, 0, 0.0
        for _, k, per_step, *_ in phases:
            if tokens <= done + k * per_step:
                step += (tokens - done) / per_step
                break
            done, step = done + k * per_step, step + k
        fraction = step / steps
        if out and fraction <= out[-1][0]:
            fraction = out[-1][0] + 1e-9                    # a switch between two mixes
        out.append((fraction, dict(mix)))
    return tuple(out)


def _ported(name, **extra):
    phases = data_stages.plan_phases(name)
    ramp, step = [], 0
    for _, steps, per_step, *_ in phases:
        if not ramp or ramp[-1][1] != per_step:
            ramp.append((step, per_step))
        step += steps
    start, later = _DEPTH[name]
    growth = ((0, start),) if later is None else ((0, start), (_middle_step(phases), later))
    return Stage(name=name, phases=tuple(Phase(steps, n) for n, steps, *_ in phases), tokens_per_step=ramp[-1][1],
                 batch_ramp=tuple(ramp) if len(ramp) > 1 else (), growth=growth, growth_init="stack_zero",
                 growth_freeze_steps=0, growth_warmup_steps=200, mix=_mix_by_step(name, phases),
                 lr=_lr_points(name, _LR[name]), init_from=f"stage:{_INIT[name]}", init_optimizer_state=True,
                 pool_dir=f"{_POOLS}/{name}",
                 # off until the launch enables it with teacher addresses; then the floor from the first step to the last
                 # (at the steps whose rows the teachers can read: KDConfig.max_seq_len)
                 kd=KDConfig(alpha_points=((0, KD_ALPHA_FLOOR),), stop_on_teacher_ce=False), **extra)


def _rope_start(name):
    """The first step of the stage's first phase of ROPE_1M's original length or longer."""
    step = 0
    for n, steps, *_ in data_stages.plan_phases(name):
        if n >= ROPE_1M["original_max_position_embeddings"]:
            return step
        step += steps
    raise ValueError(f"stage {name} has no phase of {ROPE_1M['original_max_position_embeddings']} tokens")


# save_interval / keep_checkpoints below are Budgie 1's (its steps); the other stages use TrainConfig's 500 and 10.
STAGES.update({n: _ported(n) for n in ("2", "2b", "3", "4", "5", "6")})
STAGES["7"] = _ported("7", save_interval=200)
# YaRN x8 over 128k from stage 8's first 128k step on, and in every later stage from its first step (Budgie 1).
STAGES["8"] = _ported("8", model={"rope_extension": ROPE_1M}, rope_from_step=_rope_start("8"), save_interval=50)
# Stage 9 (CPT) keeps its last 16 checkpoints, 250 steps apart as in Budgie 1: stage 10 averages them.
STAGES["9"] = _ported("9", model={"rope_extension": ROPE_1M}, keep_checkpoints=16, save_interval=250)
for _n, _save, _keep in (("11", 25, 30), ("12a", 250, None), ("12b", 250, None), ("14", 100, None)):
    STAGES[_n] = _ported(_n, model={"rope_extension": ROPE_1M}, save_interval=_save, keep_checkpoints=_keep)
# Stage 11 starts from the average (stage 10: weights only) with stage 9's last optimizer state and loss scale.
STAGES["11"] = dataclasses.replace(STAGES["11"], init_optimizer_from="stage:9")


# Parameter groups (optim.py): the first rule whose regex matches a parameter's name (re.search) gives its group.
# Groups: "muon" (2-D hidden matrices: Newton-Schulz orthogonalized momentum), or an AdamW group. A matrix routed to
# "muon" whose smaller side is under MUON_MIN_DIM goes to "scalars" (AdamW) instead: conv taps, 1-D gains.
PARAM_RULES = (
    (r"^model\.embed\.adaptive\.|^head\.cluster_vectors$", "embed"),      # tied adaptive embedding / softmax
    (r"^model\.embed\.engram\.tables\.", "engram_tables"),                # Engram n-gram tables (sparse rows)
    (r"\.(idx_q|idx_w|idx_kv_proj)\.weight$|\.idx_pool_bias$", "indexer"),  # CSA lightning indexers (own loss only)
    (r"\.mixer\.(a_proj|a_down|a_up|b_proj|head_gate)\.(weight|bias)$|\.mixer\.dt_bias$", "kda_gates"),
    (r"\.pool_bias$", "pool_bias"),                                       # CSA / HCA pooling biases
    (r"\.(weight|bias|sinks|gain|g)$", "muon"),                           # everything else: 2-D -> Muon, 1-D -> "scalars"
)
# Settings per group: the optimizer ("muon" or "adamw"), LR multiplier, weight decay (decoupled, times the LR).
# No decay on what sits at a meaningful value of its own (norm gains, LayerScale, sinks, conv taps, pooling biases,
# gate biases) or on rows only some tokens reach (Engram tables).
# Muon runs at 5x the schedule's LR (stage 1: 4e-4 -> 2e-3) with weight decay 0.02, so lr x decay stays the old 4e-5 per step.
# From the 2026-12-07 LR A/B (small real model, 1,500 steps, held-out NLL): baseline 3.681, x2.5 ~3.5, x5 3.385, x10 3.451;
# shape scaling at Muon LR 0.01 3.404. AdamW groups stay at 1.0 (the AdamW-LR variants were not run).
GROUPS = {
    "muon": {"optimizer": "muon", "lr_mult": 5.0, "weight_decay": 0.02},
    "embed": {"optimizer": "adamw", "lr_mult": 1.0, "weight_decay": 0.1},
    "engram_tables": {"optimizer": "adamw", "lr_mult": 1.0, "weight_decay": 0.0},
    "indexer": {"optimizer": "adamw", "lr_mult": 1.0, "weight_decay": 0.0},
    "kda_gates": {"optimizer": "adamw", "lr_mult": 1.0, "weight_decay": 0.0},
    "pool_bias": {"optimizer": "adamw", "lr_mult": 1.0, "weight_decay": 0.0},
    "scalars": {"optimizer": "adamw", "lr_mult": 1.0, "weight_decay": 0.0},   # 1-D params, conv taps, small matrices
}
MUON_MIN_DIM = 32

# Micro-batch size and activation checkpointing per (blocks, sequence length), measured on the V100s (docs/training.md):
# "<blocks>x<seq_len>": {"micro_tokens": tokens per micro-batch per GPU, "checkpoint": fraction of the decoder layers
# recomputed in backward (0 none, 1 all; spread evenly over the stack)}. A missing key falls back to the
# TrainConfig.micro_tokens / checkpoint_fraction defaults.
DEPTH_SETTINGS = {
    "4x1024": {"micro_tokens": 16384, "checkpoint": 1.0},     # 11.8 GiB peak, 5.9 s per 49k-token step
    "7x2048": {"micro_tokens": 8192, "checkpoint": 1.0},      # 12.9 GiB peak, 10.7 s per 49k-token step
    "10x4096": {"micro_tokens": 4096, "checkpoint": 1.0},     # 13.9 GiB peak, 19.5 s per 49k-token step
}


@dataclass
class TrainConfig:
    stage: Stage = field(default_factory=lambda: STAGES["1"])
    output_dir: str = ""                                  # "" = /home/hugo/ai/budgie2-stage<stage name>
    data_dir: str = "/home/hugo/dolma_data/budgie2/budgie_mix"   # manifest.json + eval_set.npy of the Budgie 2 corpus
    eval_set: str = ""                                    # "" = <data_dir>/eval_set.npy ([windows, length] token ids)
    model_config: dict = field(default_factory=dict)      # Budgie2Config fields of the FULL model (default architecture);
                                                          # the growth table builds shallower versions of it
    vocab_order: str = str(ROOT / "tokenizer" / "vocab_order.npy")   # set on a new model (model.set_vocab_order)
    embed_init: str = "Qwen/Qwen3.5-2B"  # a fresh model's adaptive embedding tables start from this Qwen model's token
                                         # embeddings (embed_init.py, after the vocabulary order; never on resume or
                                         # init_from). "" = random init
    tokenizer_dir: str = str(ROOT / "tokenizer")          # copied into every checkpoint

    seed: int = 1234                     # model init, identical on every rank (a growth at step s uses seed + s)
    weight_dtype: str = "float16"        # the Parameters' dtype on a GPU (no master copy, optim.py); fp32 on the CPU
    data_seed: int = 2026                # data draws: step s of rank r uses default_rng([data_seed, stage, r, s])
    holdout_fraction: float = 0.01       # tail of every shard never trained on (eval windows come from there)

    # compute
    micro_tokens: int = 4096             # default tokens per micro-batch per GPU (rows = max(1, micro_tokens // seq_len))
    checkpoint_fraction: float = 1.0     # default fraction of decoder layers recomputed in backward
    depth_settings: dict = field(default_factory=lambda: dict(DEPTH_SETTINGS))
    recompute: str = "auto"              # "auto": train/recompute.py picks the layer kinds recomputed in backward and the
                                         # micro-batch for every (depth, length) from the GPU's memory; "manual": the
                                         # depth_settings / micro_tokens / checkpoint_fraction above
    recompute_kinds: tuple | None = None   # auto, but with this set of layer kinds forced (() = recompute nothing)
    memory_budget_gib: float = 0.0       # peak allocated memory the plan may use; 0 = the GPU's total - 1.1 GiB
    max_micro_rows: int | None = None    # upper bound of the plan's micro-batch rows
    compile: bool = False                # torch.compile each decoder layer (BUDGIE2_COMPILE)
    cuda_graphs: bool = False            # CUDA-graph capture of the layer stack (cuda_graph.py; fixed shape, no recompute, eager fallback)
    cuda_graph_module: str = "budgie2.cuda_graph"
    activation_offload_module: str = ""   # depth_settings "offload" (hooks.py); built-in
                                                                    # save_on_cpu when this module does not exist
    compile_mode: str | None = None      # torch.compile mode (None = default)
    kernels: tuple = ("loss",)           # budgie2.kernels.configure: fused linear cross entropy on the clusters
    nccl_p2p_disable: bool = False       # NVLink P2P on (fixed since Budgie 1's crashes; host-routed sync was 9.3 vs
                                         # 8.5 s/step there); True = NCCL_P2P_DISABLE=1, the documented fallback
    nccl_proto: str = "Simple"           # NCCL_PROTO (Budgie 1's final run_v100x3.sh); "" = NCCL's choice
    nccl_timeout_minutes: float = 40.0   # process-group timeout (torch's default is 10): rank 0 alone measures the teachers' CE at
                                         # the first eval (1M tokens through the pool, ~4 min at 5k tokens/s, 40 min with the
                                         # 35B teacher alone) while the other ranks wait in a broadcast
    allreduce_bucket_elements: int = 25_000_000
    expandable_segments: bool = True     # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (unless set): 10 blocks x 4096
                                         # fits in 15.7 GiB with it and runs out of memory from fragmentation without

    # optimizer (optim.py, muon.py)
    adam_betas: tuple = (0.9, 0.95)
    adam_eps: float = 1e-8
    optimizer: str = "normuon"           # the 2-D hidden matrices' optimizer: "normuon" (Muon + a per-neuron second-moment
                                         # normalization of the orthogonalized update, muon.normuon_direction; the default
                                         # by the user's decision 2026-12-06, on the paper's evidence) or "muon"
    normuon_beta2: float = 0.95          # NorMuon's second-moment decay
    normuon_eps: float = 1e-8
    muon_momentum: float = 0.95          # Nesterov
    muon_ns_steps: int = 5
    muon_ns_dtype: str = "float16"       # Newton-Schulz on tensor cores (the V100 has no bf16); "float32" possible
    engram_staleness: int = 1            # model_config engram_offload only: 1 gathers the next step's table rows while
    #                                      this step computes (measured 2026-12-07: 8.60 s against 9.42 / 9.70 s with
    #                                      the tables on the GPU, 98k tokens; 0 waited 1.4 s for the host update)
    muon_scale: str = "rms"              # "rms": update RMS = muon_rms_scale (Moonlight; one LR for Muon and AdamW);
                                         # "shape": sqrt(max(1, rows / cols)) (Keller Jordan's; needs a Muon LR ~0.02)
    muon_rms_scale: float = 0.2
    muon_batch_elements: int = 1 << 25   # same-shape matrices orthogonalized together, up to this many elements
    muon_state_dtype: str = "float16"    # momentum storage (opt_state.py): "float16" (with a per-tensor scale), "float32",
                                         # or "int8" (sqrt-companded, one fp32 scale per muon_state_block elements)
    muon_state_block: int = 64           # elements per scale of the int8 momentum: 32, 64 or 128
    adam_state_dtype: str = "float32"    # AdamW moments: "float32", "float16" (per-tensor scale; reference path only) or
                                         # "float16_row" (per-row scale; 1-D tensors and rows over 8192 stay fp32)
    shard_optimizer: bool = True         # ZeRO-1: each rank keeps and steps the optimizer state of its own parameters
    grad_clip: float = 1.0
    ema_decay: float = 0.999             # weight EMA in host memory (ema.py; half-life ~690 steps); 0 = off
    ema_interval: int = 10               # steps between EMA updates (one device-to-host copy of the owned weights)
    ema_eval: bool = True                # evaluate the EMA weights too at every eval
    update_rounding_seed: int = 4242     # stochastic rounding of fp16 weights: seed + step + name, the same on every rank
    fused_optimizer: bool = True         # fused Triton AdamW / Muon update + stochastic rounding (fused_optim.py); False (or
                                         # BUDGIE2_FUSED_OPT=0) = the pure-PyTorch reference path

    # stochastic depth (train/drop_path.py)
    drop_path_seed: int = 77             # the drop mask of step s comes from (drop_path_seed, s): the same on every rank
    drop_path_scale: bool = True         # surviving layers' residual branches scaled by 1 / (1 - p) (inverted dropout)

    # fp16 loss scaling (the V100 has no bf16)
    scaler_init: float = 2.0 ** 6        # measured (integration smoke runs, embedding-initialised model, real text): the first
                                         # steps overflow at scale 512 and 256 (4 blocks: 2 of the first 5 steps; 10 blocks x
                                         # 4,096 tokens: every one of the first 5 down to 32), the global gradient norm being
                                         # ~150 at init and the largest entries thousands; the scaler grows it from here
    scaler_growth_interval: int = 500
    scaler_min: float = 1.0
    scaler_max: float = 2.0 ** 24
    max_consecutive_skips: int = 20
    graceful_stop: bool = True           # SIGTERM -> checkpoint and stop at the next step boundary, every rank together

    # logging, eval, checkpoints
    log_interval: int = 10
    eval_interval: int = 500             # 0 = never
    eval_windows: int = 512              # the first n windows of eval_set (or of the set drawn from the held-out tails)
    eval_seq_len: int = 2048             # one length for the whole curriculum, so evals compare across it
    eval_batch: int = 1
    eval_at_start: bool = False          # also evaluate before the first step (a fresh run's or a resume's baseline)
    save_interval: int = 500
    keep_checkpoints: int = 10          # complete checkpoints kept (weights: for averaging, average.py last); a stage may
    #                                     set its own (Stage.keep_checkpoints: stage 9 keeps 16 for stage 10)
    keep_full_checkpoints: int = 5      # of those, the newest this many keep the optimizer state (rank<r>.pt)
    resume: bool = True                  # continue from the newest checkpoint in output_dir if there is one

    def __post_init__(self):
        from .opt_state import check_formats            # here, not at the top: reading the stage tables needs no torch
        check_formats(self.muon_state_dtype, self.muon_state_block, self.adam_state_dtype, self.adam_betas)
        if not self.output_dir:
            self.output_dir = default_output_dir(self.stage.name)
        if not self.eval_set:
            self.eval_set = os.path.join(self.data_dir, "eval_set.npy")

    def depth_setting(self, blocks, seq_len):
        """(micro_tokens, checkpoint fraction, offload fraction) for a depth and sequence length (depth_settings, else
        the defaults)."""
        s = self.depth_settings.get(f"{blocks}x{seq_len}", {})
        return (int(s.get("micro_tokens", self.micro_tokens)), float(s.get("checkpoint", self.checkpoint_fraction)),
                float(s.get("offload", 0.0)))


def _set_fields(obj, values, where):
    names = {f.name: f for f in dataclasses.fields(obj)}
    for key, value in values.items():
        if key not in names:
            raise KeyError(f"{where}: no field {key!r}")
        if dataclasses.is_dataclass(getattr(obj, key)) and isinstance(value, dict):
            _set_fields(getattr(obj, key), value, f"{where}.{key}")
        else:
            if isinstance(value, list):
                value = _tuples(value)
            if key == "phases":
                value = tuple(Phase(**p) if isinstance(p, dict) else Phase(*p) for p in value)
            setattr(obj, key, value)


def _tuples(x):
    """JSON lists back into the tuples the defaults use (mix points, LR points, kernel names)."""
    return tuple(_tuples(v) for v in x) if isinstance(x, list) else x


def load_config(stage=None, overrides=None):
    """The run's TrainConfig: STAGES[stage or BUDGIE2_STAGE or "1"], then the environment switches in the module
    docstring, then `overrides` (a dict as BUDGIE2_TRAIN_OVERRIDES)."""
    name = stage or os.environ.get("BUDGIE2_STAGE", "1")
    if name not in STAGES:
        raise KeyError(f"unknown stage {name!r}; STAGES has {sorted(STAGES)}")
    st = dataclasses.replace(STAGES[name], kd=dataclasses.replace(STAGES[name].kd), model=dict(STAGES[name].model))
    raw = {}
    if os.environ.get("BUDGIE2_TRAIN_OVERRIDES"):
        text = os.environ["BUDGIE2_TRAIN_OVERRIDES"]
        raw.update(json.load(open(text)) if os.path.isfile(text) else json.loads(text))
    raw.update(overrides or {})
    top = {"stage": st}
    for env, key in (("BUDGIE2_OUTPUT_DIR", "output_dir"), ("BUDGIE2_DATA_DIR", "data_dir")):
        if os.environ.get(env):
            top[key] = os.environ[env]
    if os.environ.get("BUDGIE2_COMPILE"):
        top["compile"] = os.environ["BUDGIE2_COMPILE"] == "1"
    nested = {}
    for k, v in raw.items():
        if not k.startswith("stage."):
            continue
        node = nested
        *path, last = k.split(".")[1:]
        for p in path:
            node = node.setdefault(p, {})
        node[last] = v
    _set_fields(st, nested, "stage")
    validate_kd(st.kd, st.name)
    plain = {k: (_tuples(v) if isinstance(v, list) else v) for k, v in raw.items() if not k.startswith("stage.")}
    unknown = sorted(set(plain) - {f.name for f in dataclasses.fields(TrainConfig) if f.name != "stage"})
    if unknown:
        raise KeyError(f"overrides: TrainConfig has no field(s) {unknown}")
    return TrainConfig(**{**top, **plain})
