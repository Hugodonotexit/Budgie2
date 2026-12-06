"""Budgie 2's stage table: which categories a stage reads, how many tokens, in what mix (docs/data.md).

The table is plain data (STAGES), so a stage is retuned by editing numbers here. A stage is

    seq_len     window length in tokens
    points      [(billions of tokens into the stage, {category: weight})]: the mix at those points, linear in between
                (normalised there, as Budgie 1's train.category_weights_at); a point repeated at the same position is a
                step change. The stage's length is the last point's position.
    sources     {category: (Budgie 2 manifest categories)}: where a category's windows come from (default: the category
                of the same name). "fim:<source>" reads <source>'s windows and rearranges them (fim.py).
    fim_spm_rate  share of FIM documents in SPM order (the rest PSM)

Stage 1 (assumptions, 2026-12-06; the user can retune): Budgie 1's short-context pretraining from its stage 1 through
the first half of its stage 3, in the same order and with the same mixes, measured in tokens, all at 4,096 tokens:
    0.0 - 3.0B    Budgie 1 stage 1 (3.0B at 1,024): easy text (TinyStories / SimpleStories -> BabyLM -> SimpleWiki), code
                  and FineMath ramping in, finephrase 0 -> 94%
    3.0 - 9.0B    Budgie 1 stage 2 (6.0B at 1,024 / 2,048): the 94% finephrase mix held 1,000 steps, + FineWeb-Edu to 20% at
                  the middle, held 1,000 steps, then finephrase 60% / FineWeb-Edu 30% / code_web 1%
    9.0 - 13.71B  the first half of Budgie 1 stage 3 (9.41B at 2,048, with its 5% FIM + 10% SFT): stage 2b's end mix
                  (web_hq 8%) held 1,000 steps, then halfway to stage 3's end mix (+ wiki, books, cp_books, cc_math)
Budgie 1's stage 2b (stage 2's schedule again on fresh s2b_* files, for its block growth) is not repeated: its files are
folded into their categories' sources (s2b_finephrase into finephrase, ...), so the stage reads from more distinct
documents. The fresh_* categories (Budgie 1's stage 6-8 warm-up reserve), long-context, image and post-training data are
not used by stage 1 and stay free for later stages.
"""

import bisect

import numpy as np

# Budgie 1's mixes (hsa-transformers/config.py, evaluated with BUDGIE_STAGE=1 / 2 / 3), rounded to 5 places
_S1_END = {"finephrase": 0.94, "finemath": 0.03, "code_l2": 0.015, "code_l3": 0.015}
_S2_MID = {"finephrase": 0.74, "fineweb_edu": 0.20, "finemath": 0.03, "code_l2": 0.015, "code_l3": 0.015}
_S2_END = {"finephrase": 0.594, "fineweb_edu": 0.297, "finemath": 0.0495, "code_l2": 0.02475, "code_l3": 0.02475,
           "code_web": 0.01}
# stage 3's first point (stage 2b's end mix x 0.85, + 5% FIM, + 10% SFT) and its mix halfway through the stage
_S3_START = {"finephrase": 0.4369, "fineweb_edu": 0.25245, "web_hq": 0.068, "finemath": 0.04208, "code_l2": 0.02104,
             "code_l3": 0.02104, "code_web": 0.0085, "fim:code_fim": 0.05, "sft_pt": 0.10}
_S3_HALF = {"finephrase": 0.304, "fineweb_edu": 0.31263, "web_hq": 0.11648, "finemath": 0.03163, "cc_math": 0.01024,
            "code_l2": 0.02093, "code_l3": 0.02093, "code_web": 0.01268, "wiki": 0.01024, "books": 0.00512,
            "cp_books": 0.00512, "fim:code_fim": 0.05, "sft_pt": 0.10}
_STORIES = {"tinystories": 0.4725, "simplestories": 0.5275}

STAGES = {
    "1": {
        "seq_len": 4096,
        "points": [
            # Budgie 1 stage 1: its schedule's fractions x 3.0B
            (0.0, _STORIES),
            (0.3, _STORIES),
            (0.6, {"tinystories": 0.4536, "simplestories": 0.5064, "code_l2": 0.01, "code_l3": 0.01, "finemath": 0.02}),
            (1.1004, {"tinystories": 0.3023, "simplestories": 0.3375, "code_l2": 0.0117, "code_l3": 0.0117,
                      "finemath": 0.0233, "finephrase": 0.3135}),
            (1.1604, {"babylm": 0.6014, "code_l2": 0.0119, "code_l3": 0.0119, "finemath": 0.0237, "finephrase": 0.3511}),
            (1.3785, {"babylm": 0.4618, "code_l2": 0.0126, "code_l3": 0.0126, "finemath": 0.0252, "finephrase": 0.4878}),
            (1.4385, {"simplewiki": 0.4234, "code_l2": 0.0128, "code_l3": 0.0128, "finemath": 0.0256,
                      "finephrase": 0.5254}),
            (2.1, _S1_END),
            # Budgie 1 stage 2: hold 1,000 steps (0.131B), FineWeb-Edu in by the middle, hold, then its end mix
            (3.0, _S1_END),
            (3.1311, _S1_END),
            (6.0, _S2_MID),
            (6.1311, _S2_MID),
            (9.0, _S2_END),
            # the first half of Budgie 1 stage 3: a step to its start mix (FIM + SFT in), hold 0.154B, halfway on
            (9.0, _S3_START),
            (9.1541, _S3_START),
            (13.7059, _S3_HALF),
        ],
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
}


def stage(name):
    if name not in STAGES:
        raise KeyError(f"stage {name!r}: not in data/stages.py (one of {sorted(STAGES)})")
    return STAGES[name]


def categories(name):
    """The stage's categories (every one with a weight > 0 somewhere), sorted: their index is the row category id."""
    return sorted({c for _, mix in stage(name)["points"] for c, w in mix.items() if w > 0})


def sources(name, category):
    """The Budgie 2 manifest categories a stage category reads (a fim: category: those of its source)."""
    base = category.split(":", 1)[1] if category.startswith("fim:") else category
    return tuple(stage(name).get("sources", {}).get(base, (base,)))


def total_tokens(name):
    return int(round(stage(name)["points"][-1][0] * 1e9))


def num_rows(name):
    """Windows in the stage: its tokens / seq_len."""
    return total_tokens(name) // stage(name)["seq_len"]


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


def row_categories(name):
    """uint8 [num_rows]: the category index (into categories()) of every window of the stage, in order.

    Deterministic, so a pool holds exactly the windows the stage reads and a resumed run needs no random replay: each
    category's k-th window goes where its running quota (the integral of its weight over the rows so far) passes
    k - 1/2, and the windows of all categories are put in that order. Counts per category are the quotas rounded
    (largest remainder, so they add up to num_rows); windows of a category are spread evenly, never clumped."""
    cats, n, L = categories(name), num_rows(name), stage(name)["seq_len"]
    if len(cats) > 255:
        raise ValueError("more than 255 categories in a stage")
    mid = (np.arange(n) + 0.5) * L / 1e9                      # each row's position (billions of tokens)
    pts = stage(name)["points"]
    xs = np.asarray([x for x, _ in pts])
    w = np.zeros((len(cats), n))
    # piecewise-linear weights, normalised per row (vectorised weights_at)
    seg = np.clip(np.searchsorted(xs, mid, side="right") - 1, 0, len(pts) - 1)
    for k in range(len(pts)):
        rows = np.flatnonzero(seg == k)
        if not len(rows):
            continue
        a = pts[k][1]
        if k == len(pts) - 1:
            for j, c in enumerate(cats):
                w[j, rows] = a.get(c, 0.0)
            continue
        x0, (x1, b) = pts[k][0], pts[k + 1]
        t = (mid[rows] - x0) / (x1 - x0) if x1 > x0 else np.zeros(len(rows))
        for j, c in enumerate(cats):
            w[j, rows] = (1 - t) * a.get(c, 0.0) + t * b.get(c, 0.0)
    w /= w.sum(0, keepdims=True)
    quota = np.cumsum(w, 1)                                   # [C, n] windows owed after each row
    exact = quota[:, -1]
    count = np.floor(exact).astype(np.int64)
    short = n - int(count.sum())
    count[np.argsort(-(exact - count), kind="stable")[:short]] += 1
    times, owner = [], []
    for j in range(len(cats)):
        k = np.arange(count[j]) + 0.5
        times.append(np.searchsorted(quota[j], np.minimum(k, exact[j]), side="left") + k / (count[j] + 1) * 1e-3)
        owner.append(np.full(count[j], j, np.uint8))
    order = np.argsort(np.concatenate(times), kind="stable")
    return np.concatenate(owner)[order]


def demand(name):
    """{category: windows} the stage reads (row_categories counted)."""
    cats = categories(name)
    counts = np.bincount(row_categories(name), minlength=len(cats))
    return {c: int(k) for c, k in zip(cats, counts)}


def main(argv=None):
    """Print a stage's demand per category (windows, tokens) and, with --manifest, what each category's sources hold."""
    import argparse
    import json
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--stage", default="1")
    ap.add_argument("--manifest", default=None, help="a data manifest (Budgie 1's or 2's) to compare with")
    args = ap.parse_args(argv)
    st, L = stage(args.stage), stage(args.stage)["seq_len"]
    man = json.load(open(args.manifest))["categories"] if args.manifest else None
    print(f"stage {args.stage}: {total_tokens(args.stage) / 1e9:.3f}B tokens, {num_rows(args.stage):,} windows of {L}")
    for c, k in sorted(demand(args.stage).items(), key=lambda kv: -kv[1]):
        line = f"  {c:16s} {k:>10,} windows {k * L / 1e9:8.3f}B"
        if man is not None:
            have = sum(man[s]["total_tokens"] for s in sources(args.stage, c) if s in man)
            line += f"   sources {have / 1e9:8.3f}B ({k * L / max(have, 1):.2f} of it)"
        print(line)
    return st


if __name__ == "__main__":
    main()
