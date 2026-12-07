"""Budgie 2's stage table: which categories a stage reads, how many tokens, in what mix, at what window length
(docs/data.md).

The table is plain data (STAGES), so a stage is retuned by editing numbers here. A stage is

    block       tokens per pool block: the stage's longest window. A pool (pools.py) is a sequence of blocks, each of
                one category; a shorter window is a slice of a block (block / seq_len windows per block)
    seq_lens    [(billions of tokens into the stage, window length from there on)]: the window-length schedule. Each
                length divides the block, so a block is read whole at any length and the stage's position (blocks read)
                means the same thing in every phase
    points      [(billions of tokens into the stage, {category: weight})]: the mix at those points, linear in between
                (normalised there, as Budgie 1's train.category_weights_at); a point repeated at the same position is a
                step change. The stage's length is the last point's position.
    sources     {category: (Budgie 2 manifest categories)}: where a category's tokens come from (default: the category of
                the same name). "fim:<source>" reads <source>'s tokens and rearranges every window (fim.py).
    fim_spm_rate  share of FIM documents in SPM order (the rest PSM)

    repeat_ok   categories pools.py may start over when their sources hold fewer tokens than the stage reads

A block is 4,096 tokens in every stage. A window is a slice of one block, or, for a phase whose windows are longer than a
block, `seq_len // block` consecutive blocks of ONE category (block_categories assigns such phases in units of that size),
so short phases keep a fine category mix and long ones still read contiguous text.

The stages are Budgie 1's (docs/stages.md): stage 1 is written out below; stages 2 to 14 are built from
budgie1_plan.py (generated from Budgie 1's config.py): the same tokens per window length and the same mix at the same
point of every length phase, in Budgie 2 steps (step_tokens), without the 1,048,576-token phases (MAX_LEN). Stage 10 is
checkpoint averaging and stage 13 DPO: neither has a pool. "mixed_10b" is an earlier proposal (10B of the high-quality
categories, 1,024 -> 4,096), kept but not trained on.
"""

import bisect
import pathlib
import sys

if __package__ in (None, ""):          # run as a script: the repository root is the package budgie2 (without its model)
    import types
    _root = pathlib.Path(__file__).resolve().parents[1]
    if "budgie2" not in sys.modules:
        sys.modules["budgie2"] = types.ModuleType("budgie2")
        sys.modules["budgie2"].__path__ = [str(_root)]
    __package__ = "budgie2.data"

import numpy as np

from .budgie1_plan import PLAN

BLOCK = 4096
RANKS = 3                       # the step tables below are for the three V100s (rows per rank must be whole)
MAX_LEN = 524_288               # "skip 1M context" (user, 2026-12-07): Budgie 1's 1,048,576-token phases are left out,
                                # their tokens with them (stages 11, 12a, 12b)
ORDER = ("1", "2", "2b", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12a", "12b", "13", "14")
PLAN_STAGES = ("2", "2b", "3", "4", "5", "6", "7", "8", "9", "11", "12a", "12b", "14")   # built from budgie1_plan


def step_tokens(seq_len):
    """Tokens per optimizer step (all RANKS together) at a window length, stages 2 on: 98,304 at 1,024 and 147,456
    (36 x 4,096) above, as in stage 1; where that is not whole rows on every rank, the largest multiple of RANKS rows
    under it (32,768: one row per rank, 98,304); where RANKS rows exceed it, RANKS x seq_len (65,536 and longer)."""
    if seq_len == 1024:
        return 96 * 1024
    row = RANKS * seq_len
    return 147_456 // row * row or row


def plan_phases(name):
    """[(seq_len, steps, tokens per step, Budgie 1 tokens, knots)] of a stage of budgie1_plan: Budgie 1's tokens at each
    window length (up to MAX_LEN) rounded to whole Budgie 2 steps."""
    return [(n, max(1, round(tokens / step_tokens(n))), step_tokens(n), tokens, knots)
            for n, tokens, knots in PLAN[name] if n <= MAX_LEN]


def budgie1_tokens(name):
    """Budgie 1's tokens of a stage without the phases over MAX_LEN."""
    return sum(p[3] for p in plan_phases(name))


def step_at(name, budgie1_position):
    """The Budgie 2 step at which a stage has trained what Budgie 1 had after `budgie1_position` tokens of it (linear
    inside each length phase)."""
    done, step = 0, 0
    for _, steps, _, tokens, _ in plan_phases(name):
        if budgie1_position <= done + tokens:
            return step + round(max(0, budgie1_position - done) / tokens * steps)
        done, step = done + tokens, step + steps
    return step


def _from_plan(name, **extra):
    seq_lens, points, at = [], [], 0
    for n, steps, per_step, _, knots in plan_phases(name):
        tokens = steps * per_step
        seq_lens.append((at / 1e9, n))
        points += [((at + u * tokens) / 1e9, mix) for u, mix in knots]
        at += tokens
    return {"block": BLOCK, "seq_lens": seq_lens, "points": points, "fim_spm_rate": 0.5, **extra}

# Stage 1 is Budgie 1's stage 1 (hsa-transformers config.py, STAGE1_1BLOCK_PLAN.md; user decision 2026-12-07 "copy the
# budgie 1 staged plan"): 3.0B tokens at 1,024. Easy text only to 0.10 of the stage, code and FineMath ramp in to 0.20,
# finephrase 0 -> 94% from 0.20 to 0.70, then held. Fractions of the stage's tokens.
S1_END = {"finephrase": 0.94, "finemath": 0.03, "code_l2": 0.015, "code_l3": 0.015}
S1_SCHEDULE = [
    (0.0000, {"tinystories": 0.4725, "simplestories": 0.5275}),
    (0.1000, {"tinystories": 0.4725, "simplestories": 0.5275}),
    (0.2000, {"tinystories": 0.4536, "simplestories": 0.5064, "code_l2": 0.0100, "code_l3": 0.0100, "finemath": 0.0200}),
    (0.3668, {"tinystories": 0.3023, "simplestories": 0.3375, "code_l2": 0.0117, "code_l3": 0.0117, "finemath": 0.0233,
              "finephrase": 0.3135}),
    (0.3868, {"babylm": 0.6014, "code_l2": 0.0119, "code_l3": 0.0119, "finemath": 0.0237, "finephrase": 0.3511}),
    (0.4595, {"babylm": 0.4618, "code_l2": 0.0126, "code_l3": 0.0126, "finemath": 0.0252, "finephrase": 0.4878}),
    (0.4795, {"simplewiki": 0.4234, "code_l2": 0.0128, "code_l3": 0.0128, "finemath": 0.0256, "finephrase": 0.5254}),
    (0.7000, S1_END),
    (1.0000, S1_END),
]
S1_BILLIONS = 3.0

# The 10B mix of high-quality categories proposed on 2026-12-06 (no longer stage 1; kept as an alternative table).
# (weights sum to 1). Tokens = weight x 10B; the comment is what the sources hold (Budgie 1 tokens,
# budgie_mix/manifest.json; Budgie 2 holds ~1.3% fewer, data/retokenize.py stats).
_MIXED = {
    "finephrase": 0.22,      # 22.9B  FineWeb-Edu pages rephrased (FinePhrase): Budgie 1's main stage 1-3 source
    "fineweb_edu": 0.16,     # 15.9B  FineWeb-Edu
    "web_hq": 0.14,          #  7.5B  the high-quality DCLM slice of OLMo 2's Dolmino mix (real web, broader)
    "wiki": 0.08,            #  3.7B  English Wikipedia
    "sft_pt": 0.06,          #  3.4B  SFT-style chats (loss on the answers), Budgie 1's 10% of stages 3-8
    "books": 0.05,           #  6.2B  books
    "finemath": 0.05,        #  4.6B  FineMath
    "textbooks": 0.04,       #  1.5B  textbooks
    "code_l3": 0.04,         #  4.2B  UltraData-Code level 3
    "fim:code_fim": 0.04,    #  3.8B  code for fill-in-the-middle (Qwen's sentinels, at read time)
    "fineweb_edu_hq": 0.03,  #  0.7B  FineWeb-Edu's highest-scored pages
    "cc_math": 0.025,        #  3.9B  Nemotron-CC-Math 4plus
    "code_l2": 0.02,         #  3.8B  UltraData-Code level 2
    "finemath_hq": 0.015,    #  0.26B FineMath's best (read ~0.6 of it)
    "simplewiki": 0.01,      #  0.17B Simple English Wikipedia
    "code_web": 0.01,        #  1.6B  SVG / HTML / CSS / Markdown / YAML
    "opc_anneal": 0.01,      #  0.65B OpenCoder's annealing corpus
}

STAGES = {
    "1": {
        "block": 4096,
        "seq_lens": [(0.0, 1024)],
        "points": [(f * S1_BILLIONS, mix) for f, mix in S1_SCHEDULE],
        "fim_spm_rate": 0.5,
    },
    "mixed_10b": {
        "block": 4096,
        "seq_lens": [(0.0, 1024), (2.0, 2048), (5.0, 4096)],
        "points": [(0.0, _MIXED), (10.0, _MIXED)],
        "sources": {
            "finephrase": ("finephrase", "s2b_finephrase"),
            "fineweb_edu": ("fineweb_edu", "s2b_fineweb_edu"),
            "finemath": ("finemath", "s2b_finemath"),
            "code_l2": ("code_l2", "s2b_code_l2"),
            "code_l3": ("code_l3", "s2b_code_l3"),
            "code_web": ("code_web", "s2b_code_web"),
            "web_hq": ("web_hq", "s2b_web_hq"),
        },
        "fim_spm_rate": 0.5,
    },
    # A trial stage over one converted fineweb_edu shard (20M tokens): for trying a launch end to end on a scratch tree
    # (docs/training.md, "Smoke run"); it reads no more than a shard holds.
    "smoke": {
        "block": 4096,
        "seq_lens": [(0.0, 1024)],
        "points": [(0.0, {"fineweb_edu": 1.0}), (0.02, {"fineweb_edu": 1.0})],
        "fim_spm_rate": 0.5,
    },
}

# Budgie 1's eval set (budgie_mix/eval_set.sources.json) is re-cut from these categories' held-out tails, so they are
# converted early too (retokenize.py --stage), even the ones no stage reads.
EVAL_SOURCES = ("tinystories", "simplestories", "babylm", "simplewiki", "finephrase", "fineweb_edu", "code_l2", "code_l3",
                "finemath", "wiki", "books")


for _name in PLAN_STAGES:
    STAGES[_name] = _from_plan(_name)
# Stage 14's repeats. sft_identity: 0.34M tokens of templated identity chats, read ~3.4 times (Budgie 1 allowed the same:
# POOL_REPEAT_OK). sft_synth: Budgie 1 read it once, but its 0.224B stage gave 9% of the tokens to image chat; Budgie 2
# keeps the 0.224B and has no image trainer, so that share is general SFT again (sft_synth) and it is read ~1.39 times.
STAGES["14"]["repeat_ok"] = ("sft_identity", "sft_synth")


def stage(name):
    if name not in STAGES:
        raise KeyError(f"stage {name!r}: not in data/stages.py (one of {sorted(STAGES)})")
    st = STAGES[name]
    for _, n in st["seq_lens"]:
        if st["block"] % n and n % st["block"]:
            raise ValueError(f"stage {name}: window length {n} neither divides the block ({st['block']}) nor is a "
                             f"multiple of it")
    return st


def categories(name):
    """The stage's categories (every one with a weight > 0 somewhere), sorted: their index is the block category id."""
    return sorted({c for _, mix in stage(name)["points"] for c, w in mix.items() if w > 0})


def sources(name, category):
    """The Budgie 2 manifest categories a stage category reads (a fim: category: those of its source)."""
    base = category.split(":", 1)[1] if category.startswith("fim:") else category
    return tuple(stage(name).get("sources", {}).get(base, (base,)))


def total_tokens(name):
    return int(round(stage(name)["points"][-1][0] * 1e9))


def num_blocks(name):
    """Blocks in the stage: its tokens / block."""
    return total_tokens(name) // stage(name)["block"]


def seq_len_at(name, block):
    """The window length at a block of the stage (its phase; the last phase's past the end)."""
    ph = phases(name)
    i = bisect.bisect_right([a for a, _, _ in ph], block) - 1
    return ph[max(i, 0)][2]


def phases(name):
    """[(first block, end block, seq_len)] of the window-length schedule: a phase starts at the block nearest its
    position."""
    st, n = stage(name), num_blocks(name)
    cuts = [min(n, int(round(x * 1e9 / st["block"]))) for x, _ in st["seq_lens"]] + [n]
    return [(a, b, L) for (a, b), (_, L) in zip(zip(cuts, cuts[1:]), st["seq_lens"]) if b > a]


def weights_at(name, billions):
    """{category: weight} at a position of the stage (billions of tokens), normalised."""
    pts = stage(name)["points"]
    xs = [x for x, _ in pts]
    i = max(0, bisect.bisect_right(xs, billions) - 1)
    if i >= len(pts) - 1:
        mix = dict(pts[-1][1])
    else:
        (x0, a), (x1, b) = pts[i], pts[i + 1]
        t = 0.0 if x1 == x0 else (billions - x0) / (x1 - x0)
        mix = {c: (1 - t) * a.get(c, 0.0) + t * b.get(c, 0.0) for c in set(a) | set(b)}
    total = sum(mix.values())
    return {c: w / total for c, w in mix.items() if w > 0}


def block_categories(name):
    """uint8 [num_blocks]: the category index (into categories()) of every block of the stage, in order.

    Deterministic, so a pool holds exactly the blocks the stage reads and a resumed run needs no random replay: each
    category's k-th unit goes where its running quota (the integral of its weight over the units so far) passes
    k - 1/2, and the units of all categories are put in that order. Counts per category are the quotas rounded
    (largest remainder, so they add up); units of a category are spread evenly, never clumped.

    A unit is one block, or, in phases whose windows are longer than a block, the seq_len // block consecutive blocks
    of one window; stretches of phases with the same unit are laid out together."""
    B = stage(name)["block"]
    stretches = []                                            # [first block, end block, blocks per unit]
    for a, b, L in phases(name):
        k = max(1, L // B)
        if (b - a) % k:
            raise ValueError(f"stage {name}: blocks {a}-{b} are not whole {L}-token windows")
        if stretches and stretches[-1][2] == k:
            stretches[-1][1] = b
        else:
            stretches.append([a, b, k])
    return np.concatenate([np.repeat(_spread(name, a, (b - a) // k, k), k) for a, b, k in stretches])


def _spread(name, first, n, k):
    """uint8 [n]: the category of each of n units of k blocks starting at block `first` (block_categories)."""
    cats, B = categories(name), stage(name)["block"]
    if len(cats) > 255:
        raise ValueError("more than 255 categories in a stage")
    mid = (first + (np.arange(n) + 0.5) * k) * B / 1e9        # each unit's position (billions of tokens)
    pts = stage(name)["points"]
    xs = np.asarray([x for x, _ in pts])
    w = np.zeros((len(cats), n))
    # piecewise-linear weights, normalised per unit (vectorised weights_at)
    seg = np.clip(np.searchsorted(xs, mid, side="right") - 1, 0, len(pts) - 1)
    for i in range(len(pts)):
        rows = np.flatnonzero(seg == i)
        if not len(rows):
            continue
        a = pts[i][1]
        if i == len(pts) - 1:
            for j, c in enumerate(cats):
                w[j, rows] = a.get(c, 0.0)
            continue
        x0, (x1, b) = pts[i][0], pts[i + 1]
        t = (mid[rows] - x0) / (x1 - x0) if x1 > x0 else np.zeros(len(rows))
        for j, c in enumerate(cats):
            w[j, rows] = (1 - t) * a.get(c, 0.0) + t * b.get(c, 0.0)
    w /= w.sum(0, keepdims=True)
    quota = np.cumsum(w, 1)                                   # [C, n] units owed after each unit
    exact = quota[:, -1]
    count = np.floor(exact).astype(np.int64)
    short = n - int(count.sum())
    count[np.argsort(-(exact - count), kind="stable")[:short]] += 1
    times, owner = [], []
    for j in range(len(cats)):
        m = np.arange(count[j]) + 0.5
        times.append(np.searchsorted(quota[j], np.minimum(m, exact[j]), side="left") + m / (count[j] + 1) * 1e-3)
        owner.append(np.full(count[j], j, np.uint8))
    order = np.argsort(np.concatenate(times), kind="stable")
    return np.concatenate(owner)[order]


def demand(name):
    """{category: blocks} the stage reads (block_categories counted)."""
    cats = categories(name)
    counts = np.bincount(block_categories(name), minlength=len(cats))
    return {c: int(k) for c, k in zip(cats, counts)}


def first_files(name, manifest, factor=2.0):
    """{Budgie 1 manifest category: [file paths]}: the files a stage needs converted before its pool can be built, so
    training can start before the whole corpus is converted (retokenize.py --stage).

    For every source category, files spread evenly over its file list (the first always included) until they hold
    `factor` x the tokens the stage reads from it (a stage category with several sources asks each for its share by
    size). Held-out tails, other pools and repeats make the factor more than 1; 2 leaves room. manifest: Budgie 1's
    budgie_mix/manifest.json (dict); the eval sources are included whole when they are small (< 2B tokens), else like
    the rest with at least their first file."""
    cats = manifest["categories"]
    B = stage(name)["block"]
    want = {}
    for c, k in demand(name).items():
        srcs = [s for s in sources(name, c) if s in cats]
        held = sum(cats[s]["total_tokens"] for s in srcs)
        for s in srcs:
            want[s] = want.get(s, 0) + factor * k * B * cats[s]["total_tokens"] / max(held, 1)
    for s in EVAL_SOURCES:
        if s in cats and s not in want:
            want[s] = cats[s]["total_tokens"] if cats[s]["total_tokens"] < 2e9 else 1
    out = {}
    for s, tokens in want.items():
        files = cats[s]["files"]
        if cats[s]["total_tokens"] <= tokens:
            out[s] = [f["path"] for f in files]
            continue
        n = len(files)
        picked, got = [], 0
        for k in range(1, n + 1):                          # k evenly spaced files, the fewest that hold enough
            idx = np.unique(np.linspace(0, n - 1, k).round().astype(int))
            got = sum(files[i]["num_tokens"] for i in idx)
            picked = idx
            if got >= tokens:
                break
        out[s] = [files[i]["path"] for i in picked]
    return out


def main(argv=None):
    """Print a stage's phases and its demand per category (blocks, tokens) and, with --manifest, what each category's
    sources hold."""
    import argparse
    import json
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--stage", default="1")
    ap.add_argument("--manifest", default=None, help="a data manifest (Budgie 1's or 2's) to compare with")
    ap.add_argument("--sources", action="store_true", help="only print the stage's source categories and the eval "
                    "sources, comma-separated (for run_retokenize.sh)")
    args = ap.parse_args(argv)
    if args.sources:
        print(",".join(sorted({s for c in categories(args.stage) for s in sources(args.stage, c)} | set(EVAL_SOURCES))))
        return
    B = stage(args.stage)["block"]
    man = json.load(open(args.manifest))["categories"] if args.manifest else None
    print(f"stage {args.stage}: {total_tokens(args.stage) / 1e9:.3f}B tokens, {num_blocks(args.stage):,} blocks of {B}")
    for a, b, L in phases(args.stage):
        print(f"  blocks {a:>9,} - {b:>9,}: windows of {L:5d} ({(b - a) * B / 1e9:.3f}B tokens)")
    for c, k in sorted(demand(args.stage).items(), key=lambda kv: -kv[1]):
        line = f"  {c:16s} {k:>10,} blocks {k * B / 1e9:8.3f}B"
        if man is not None:
            have = sum(man[s]["total_tokens"] for s in sources(args.stage, c) if s in man)
            line += f"   sources {have / 1e9:8.3f}B (reads {k * B / max(have, 1):.2f} of it)"
        print(line)


if __name__ == "__main__":
    main()
