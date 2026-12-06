"""Read-once window pools of a stage over Budgie 2's converted data (docs/data.md). A simpler Budgie 2 version of Budgie 1's
stage_pools/build_pools.py: the token files are not moved, a pool is an index into them.

    python data/pools.py --stage 1                       # -> /home/hugo/dolma_data/budgie2/stages/1/
    python data/pools.py --stage 1 --dry                 # report demand and supply only
    python data/pools.py --stage 1 --rebuild             # replace an existing pool of that stage

A pool holds, for each category of the stage (stages.py), EXACTLY the windows the stage reads, from documents no other
pool holds, never twice:
    rows.npy            uint8 [windows]: the category of every window of the stage, in order (stages.row_categories).
                        Global window g of the run is rows[g]; a trainer with R rows per step reads windows
                        step * R ... step * R + R - 1, split over its ranks any way it likes (reader.py).
    <category>.runs.npy int64 [k, 3]: (file, start, end) token ranges of whole documents, ~CHUNK tokens of consecutive
                        documents per run, shuffled; the category's i-th window is tokens [i * L, (i + 1) * L) of its
                        runs laid end to end (the last run is cut where the demand ends).
    pool.json           version, stage, seq_len, windows, the categories (index order) with their files (path,
                        num_tokens: the reader refuses data that changed), demand, supply and repeat factor.
Since the category of every window is fixed by the table (no random draws), a pool does not depend on the number of
GPUs or the batch size, and a resumed run finds its place from the step alone.

Excluded: held-out tails (everything from a file's holdout_start, retokenize.py), documents of every other pool under
the same root (each stage reads data no other stage reads), and the long-context blocklist's documents. A category whose
sources hold fewer tokens than it needs is an error unless --allow-repeat (then its windows wrap around: seen twice).
"""

import argparse
import json
import os
import pathlib
import sys
import time

if __package__ in (None, ""):          # run as a script: the repository root is the package budgie2 (without its model)
    import types
    _root = pathlib.Path(__file__).resolve().parents[1]
    if "budgie2" not in sys.modules:
        sys.modules["budgie2"] = types.ModuleType("budgie2")
        sys.modules["budgie2"].__path__ = [str(_root)]
    __package__ = "budgie2.data"

import numpy as np

from . import stages as S

DATA = pathlib.Path("/home/hugo/dolma_data/budgie2")
ROOT = DATA / "stages"
CHUNK = 1_000_000          # runs of consecutive documents are cut into chunks of about this many tokens before shuffling
SEED = 20261206
VERSION = 1


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def file_name(category):
    """The runs file of a category ("fim:code_fim" -> fim_code_fim.runs.npy)."""
    return category.replace(":", "_").replace("/", "_") + ".runs.npy"


def overlaps(docs, seen):
    """bool per [start, end) row of `docs`: touches a range of `seen` ([k, 2], any order)."""
    if seen is None or not len(seen) or not len(docs):
        return np.zeros(len(docs), bool)
    seen = seen[np.argsort(seen[:, 0])]
    ends = np.maximum.accumulate(seen[:, 1])
    k = np.searchsorted(seen[:, 0], docs[:, 1], side="left")
    return (k > 0) & (ends[np.maximum(k - 1, 0)] > docs[:, 0])


def free_chunks(docs, free, rng):
    """Runs of consecutive free documents (rows [file, start, end]) cut into ~CHUNK-token chunks of whole documents,
    shuffled. (Budgie 1's build_pools.free_chunks.)"""
    sel = docs[free]
    if not len(sel):
        return np.zeros((0, 3), np.int64)
    brk = np.concatenate([[True], (sel[1:, 0] != sel[:-1, 0]) | (sel[1:, 1] != sel[:-1, 2])])
    run = np.cumsum(brk) - 1
    tok = sel[:, 2] - sel[:, 1]
    cum = np.cumsum(tok)
    run_base = (cum - tok)[brk][run]
    chunk_id = run * (1 << 24) + (cum - tok - run_base) // CHUNK
    starts = np.concatenate([[True], chunk_id[1:] != chunk_id[:-1]])
    first = np.flatnonzero(starts)
    last = np.append(first[1:], len(sel)) - 1
    chunks = np.column_stack([sel[first, 0], sel[first, 1], sel[last, 2]]).astype(np.int64)
    return chunks[rng.permutation(len(chunks))]


def take(chunks, at, tokens):
    """Runs from chunks[at[0]:] (at = [chunk index, tokens already used of it]) worth exactly `tokens`, the last cut
    where they end; advances `at`. Fewer if the chunks run out."""
    rows = []
    while tokens > 0 and at[0] < len(chunks):
        f, a, b = (int(v) for v in chunks[at[0]])
        a += at[1]
        n = min(b - a, tokens)
        rows.append((f, a, a + n))
        tokens -= n
        if a + n >= b:
            at[0], at[1] = at[0] + 1, 0
        else:
            at[1] += n
    return np.asarray(rows, np.int64).reshape(-1, 3)


def other_pools(root, stage):
    """{file path: [k, 2] token ranges} held by every other pool under root."""
    out = {}
    if not pathlib.Path(root).is_dir():
        return out
    for d in sorted(pathlib.Path(root).iterdir()):
        if d.name == stage or not (d / "pool.json").exists():
            continue
        pool = json.loads((d / "pool.json").read_text())
        for c, e in pool["categories"].items():
            runs = np.load(d / e["runs"])
            for fi, a, b in runs:
                out.setdefault(e["files"][int(fi)]["path"], []).append((int(a), int(b)))
    return {k: np.asarray(v, np.int64) for k, v in out.items()}


def blocklist(data):
    """{file path: document starts} no window may come from (budgie_mix/long_blocklist.json, if converted)."""
    p = pathlib.Path(data) / "budgie_mix" / "long_blocklist.json"
    return {k: np.asarray(v, np.int64) for k, v in json.loads(p.read_text())["documents"].items()} if p.exists() else {}


def build(stage, data=DATA, root=ROOT, seed=SEED, allow_repeat=False, dry=False, rebuild=False):
    """Build (or with dry, only plan) a stage's pool. Returns the pool.json dict."""
    from .retokenize import check_out
    data, root = pathlib.Path(data), check_out(root)
    out = root / stage
    if (out / "pool.json").exists() and not rebuild and not dry:
        raise SystemExit(f"{out} already has a pool (--rebuild replaces it; a run that started on it then breaks)")
    man = json.loads((data / "budgie_mix" / "manifest.json").read_text())
    cats_man = man["categories"]
    st, L = S.stage(stage), S.stage(stage)["seq_len"]
    names = S.categories(stage)
    rows = S.row_categories(stage)
    need = {c: int(k) for c, k in zip(names, np.bincount(rows, minlength=len(names)))}
    missing = sorted({s for c in names for s in S.sources(stage, c) if s not in cats_man})
    if missing:
        raise SystemExit(f"stage {stage}: source categories not in {data}/budgie_mix/manifest.json: {missing}")
    # consumers that read the same sources share one shuffled chunk list (code_fim and fim:code_fim)
    groups = {}
    for c in names:
        groups.setdefault(S.sources(stage, c), []).append(c)
    used = [s for g in groups for s in g]
    if len(used) != len(set(used)):
        raise SystemExit(f"stage {stage}: a source category is in two different source lists: {groups}")
    seen, blocked = other_pools(root, stage), blocklist(data)
    pool = {"version": VERSION, "stage": stage, "seq_len": L, "windows": int(len(rows)), "tokens": int(len(rows)) * L,
            "seed": seed, "data": str(data / "budgie_mix" / "manifest.json"), "fim_spm_rate": st.get("fim_spm_rate", 0.5),
            "names": names, "categories": {}}
    runs_of = {}
    for g, (srcs, consumers) in enumerate(sorted(groups.items())):
        files = [f for s in srcs for f in cats_man[s]["files"]]
        if any("mask" in f for f in files) and any(c.startswith("fim:") for c in consumers):
            raise SystemExit(f"{consumers}: FIM of a masked source")
        docs = []
        for fi, f in enumerate(files):
            d = np.load(f["path"] + ".docs.npy")
            keep = d[:, 1] <= int(f.get("holdout_start", f["num_tokens"]))
            keep &= ~overlaps(d, seen.get(f["path"]))
            if f["path"] in blocked:
                keep &= ~np.isin(d[:, 0], blocked[f["path"]])
            docs.append(np.column_stack([np.full(int(keep.sum()), fi), d[keep]]))
        docs = np.concatenate(docs).astype(np.int64) if docs else np.zeros((0, 3), np.int64)
        rng = np.random.default_rng([seed, g])
        chunks = free_chunks(docs, np.ones(len(docs), bool), rng)
        supply = int((chunks[:, 2] - chunks[:, 1]).sum()) if len(chunks) else 0
        want = {c: need[c] * L for c in consumers}
        scale = min(1.0, supply / max(1, sum(want.values())))
        if scale < 1.0 and not allow_repeat:
            raise SystemExit(f"stage {stage}: {consumers} need {sum(want.values()) / 1e9:.3f}B tokens, their sources {srcs} "
                             f"hold {supply / 1e9:.3f}B outside held-out tails and other pools (--allow-repeat wraps)")
        at = [0, 0]
        for c in sorted(consumers):
            tokens = want[c] if scale >= 1.0 else max(L, int(want[c] * scale) // L * L)
            runs_of[c] = take(chunks, at, tokens)
            got = int((runs_of[c][:, 2] - runs_of[c][:, 1]).sum()) if len(runs_of[c]) else 0
            if got < L:
                raise SystemExit(f"{c}: less than one {L}-token window available")
            pool["categories"][c] = {
                "index": names.index(c), "sources": list(srcs), "runs": file_name(c), "windows": need[c],
                "tokens": got, "supply": supply, "repeat": round(need[c] * L / got, 4),
                "files": [{"path": f["path"], "num_tokens": f["num_tokens"], **({"mask": f["mask"]} if "mask" in f else {})}
                          for f in files]}
            log(f"  {c:16s} {need[c]:>10,} windows {need[c] * L / 1e9:7.3f}B of {supply / 1e9:7.3f}B free in {list(srcs)}"
                + (f"  REPEAT x{need[c] * L / got:.2f}" if got < need[c] * L else ""))
    if dry:
        return pool
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rows.npy", rows)
    for c, r in runs_of.items():
        np.save(out / file_name(c), r)
    (out / "pool.json.partial").write_text(json.dumps(pool, indent=1) + "\n")
    os.replace(out / "pool.json.partial", out / "pool.json")
    log(f"stage {stage}: {len(rows):,} windows of {L} ({len(rows) * L / 1e9:.3f}B tokens) -> {out}")
    return pool


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", default="1")
    ap.add_argument("--data", default=str(DATA), help="the converted tree (its budgie_mix/manifest.json)")
    ap.add_argument("--root", default=str(ROOT), help="where pools live (one directory per stage)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--allow-repeat", action="store_true", help="wrap a category whose sources are too small")
    ap.add_argument("--rebuild", action="store_true", help="replace this stage's existing pool")
    ap.add_argument("--dry", action="store_true", help="report only, write nothing")
    a = ap.parse_args(argv)
    build(a.stage, a.data, a.root, a.seed, a.allow_repeat, a.dry, a.rebuild)


if __name__ == "__main__":
    main()
