"""Read-once block pools of a stage over Budgie 2's converted data (docs/data.md). A simpler Budgie 2 version of Budgie 1's
stage_pools/build_pools.py: the token files are not moved, a pool is an index into them.

    python data/pools.py --stage 1                       # -> /home/hugo/dolma_data/budgie2/stages/1/
    python data/pools.py --stage 1 --dry                 # report demand and supply only
    python data/pools.py --stage 1 --rebuild             # replace an existing pool of that stage
    python data/pools.py --supply                        # demand of ALL stages against what the sources hold

Read-once across stages: a pool excludes every document another pool under the same root holds, so building the stages
in their order (stages.ORDER) gives each its own data; where a source is too small for all of them, the stage built
last runs short. --supply says so beforehand (it reads document lists only and writes nothing).

A pool holds, for each category of the stage (stages.py), EXACTLY the tokens the stage reads, from documents no other
pool holds, never twice:
    blocks.npy          uint8 [blocks]: the category of every block of the stage, in order (stages.block_categories).
                        A block is `block` tokens (the stage's longest window); a window of length L is a slice of one
                        block, so the pool serves every window length of the stage's schedule (reader.py)
    <category>.runs.npy int64 [k, 3]: (file, start, end) token ranges of whole documents, ~CHUNK tokens of consecutive
                        documents per run, shuffled; the category's i-th block is tokens [i * block, (i + 1) * block) of
                        its runs laid end to end (the last run is cut where the demand ends)
    pool.json           version, stage, block, seq_lens and phases, blocks, the categories (index order) with their files
                        (paths, token counts and masks: the reader refuses data that changed), demand, supply, repeat
Since the category of every block is fixed by the table (no random draws), a pool does not depend on the number of GPUs,
the batch size or the window length, and a resumed run finds its place from the number of blocks it has read.

Excluded: held-out tails (everything from a file's holdout_start, retokenize.py), documents of every other pool under
the same root (each stage reads data no other stage reads), and the long-context blocklist's documents. A category whose
sources hold fewer tokens than it needs is an error unless --allow-repeat or the stage lists it in repeat_ok (then its
blocks wrap around: seen twice).
Categories that are only partly converted (retokenize.py --stage) are used as far as they are converted.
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


def free_chunks(docs, rng):
    """Runs of consecutive documents (rows [file, start, end]) cut into ~CHUNK-token chunks of whole documents,
    shuffled. (Budgie 1's build_pools.free_chunks.)"""
    if not len(docs):
        return np.zeros((0, 3), np.int64)
    brk = np.concatenate([[True], (docs[1:, 0] != docs[:-1, 0]) | (docs[1:, 1] != docs[:-1, 2])])
    run = np.cumsum(brk) - 1
    tok = docs[:, 2] - docs[:, 1]
    cum = np.cumsum(tok)
    run_base = (cum - tok)[brk][run]
    chunk_id = run * (1 << 24) + (cum - tok - run_base) // CHUNK
    starts = np.concatenate([[True], chunk_id[1:] != chunk_id[:-1]])
    first = np.flatnonzero(starts)
    last = np.append(first[1:], len(docs)) - 1
    chunks = np.column_stack([docs[first, 0], docs[first, 1], docs[last, 2]]).astype(np.int64)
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
            for fi, a, b in np.load(d / e["runs"]):
                out.setdefault(e["files"][int(fi)], []).append((int(a), int(b)))
    return {k: np.asarray(v, np.int64) for k, v in out.items()}


def blocklist(data):
    """{file path: document starts} no window may come from (budgie_mix/long_blocklist.json), and the Budgie 1 files
    the blocklist names that are not converted yet."""
    p = pathlib.Path(data) / "budgie_mix" / "long_blocklist.json"
    if not p.exists():
        return {}, None
    j = json.loads(p.read_text())
    return {k: np.asarray(v, np.int64) for k, v in j["documents"].items()}, set(j.get("pending", []))


def free_docs(files, seen, blocked):
    """int64 [n, 3] (file index, start, end): the documents of `files` (manifest entries) a pool may take: before the
    held-out tail, in no range of `seen` (other pools) and not blocklisted."""
    docs = []
    for fi, f in enumerate(files):
        d = np.load(f["path"] + ".docs.npy")
        keep = d[:, 1] <= int(f.get("holdout_start", f["num_tokens"]))
        keep &= ~overlaps(d, seen.get(f["path"]))
        if f["path"] in blocked:
            keep &= ~np.isin(d[:, 0], blocked[f["path"]])
        docs.append(np.column_stack([np.full(int(keep.sum()), fi), d[keep]]))
    return np.concatenate(docs).astype(np.int64) if docs else np.zeros((0, 3), np.int64)


def supply(stages=None, data=DATA, log=log):
    """Read-once demand of `stages` (default: every stage of stages.ORDER that has a table) against what each source
    category holds. {source: {"supply": tokens, "demand": {stage: tokens}, "short": tokens missing, "short_from": the
    first stage, in order, that finds its source used up}}. Categories a stage may repeat (repeat_ok) are marked."""
    data = pathlib.Path(data)
    cats_man = json.loads((data / "budgie_mix" / "manifest.json").read_text())["categories"]
    blocked, _ = blocklist(data)
    stages = [s for s in (stages or S.ORDER) if s in S.STAGES]
    need = {}
    for st in stages:
        for c, k in S.demand(st).items():
            srcs = S.sources(st, c)
            if len(srcs) != 1:
                raise ValueError(f"stage {st}, {c}: the supply check needs one source per category, not {srcs}")
            e = need.setdefault(srcs[0], {"demand": {}, "repeat_ok": []})
            e["demand"][st] = e["demand"].get(st, 0) + k * S.stage(st)["block"]
            if c in S.stage(st).get("repeat_ok", ()):
                e["repeat_ok"].append(st)
    out = {}
    for src, e in sorted(need.items()):
        if src not in cats_man:
            raise ValueError(f"source category {src} is not in {data}/budgie_mix/manifest.json")
        docs = free_docs(cats_man[src]["files"], {}, blocked)
        have = int((docs[:, 2] - docs[:, 1]).sum())
        total, first = 0, None
        for st in stages:
            total += e["demand"].get(st, 0)
            if first is None and total > have:
                first = st
        out[src] = {"supply": have, "demand": e["demand"], "short": max(0, total - have), "short_from": first,
                    "repeat_ok": e["repeat_ok"], "complete": cats_man[src].get("complete", True)}
        log(f"  {src:24s} needs {total / 1e9:8.3f}B of {have / 1e9:8.3f}B ({total / max(have, 1):5.2f})"
            + (f"  SHORT {(total - have) / 1e9:.3f}B from stage {first}" if total > have else "")
            + (f"  (repeat allowed in {e['repeat_ok']})" if e["repeat_ok"] else ""))
    return out


def build(stage, data=DATA, root=ROOT, seed=SEED, allow_repeat=False, dry=False, rebuild=False):
    """Build (or with dry, only plan) a stage's pool. Returns the pool.json dict."""
    from .retokenize import check_out
    data, root = pathlib.Path(data), check_out(root)
    out = root / stage
    if (out / "pool.json").exists() and not rebuild and not dry:
        raise SystemExit(f"{out} already has a pool (--rebuild replaces it; a run that started on it then breaks)")
    man = json.loads((data / "budgie_mix" / "manifest.json").read_text())
    cats_man = man["categories"]
    st, B = S.stage(stage), S.stage(stage)["block"]
    names = S.categories(stage)
    blocks = S.block_categories(stage)
    need = {c: int(k) for c, k in zip(names, np.bincount(blocks, minlength=len(names)))}
    missing = sorted({s for c in names for s in S.sources(stage, c) if s not in cats_man})
    if missing:
        raise SystemExit(f"stage {stage}: source categories not in {data}/budgie_mix/manifest.json: {missing}")
    partial = sorted({s for c in names for s in S.sources(stage, c) if not cats_man[s].get("complete", True)})
    if partial:
        log(f"stage {stage}: partly converted sources (only their converted files are used): {partial}")
    # consumers that read the same sources share one shuffled chunk list (code_fim and fim:code_fim)
    groups = {}
    for c in names:
        groups.setdefault(S.sources(stage, c), []).append(c)
    used = [s for g in groups for s in g]
    if len(used) != len(set(used)):
        raise SystemExit(f"stage {stage}: a source category is in two different source lists: {groups}")
    seen = other_pools(root, stage)
    blocked, pending = blocklist(data)
    if pending is None:
        log("no long_blocklist.json in the converted tree: no documents blocked (finalize after converting books / "
            "cp_books / code_repos files writes it)")
    pool = {"version": VERSION, "stage": stage, "block": B, "seq_lens": st["seq_lens"],
            "phases": S.phases(stage), "blocks": int(len(blocks)), "tokens": int(len(blocks)) * B,
            "seed": seed, "data": str(data / "budgie_mix" / "manifest.json"), "fim_spm_rate": st.get("fim_spm_rate", 0.5),
            "names": names, "categories": {}}
    runs_of = {}
    for g, (srcs, consumers) in enumerate(sorted(groups.items())):
        files = [f for s in srcs for f in cats_man[s]["files"]]
        if any("mask" in f for f in files) and any(c.startswith("fim:") for c in consumers):
            raise SystemExit(f"{consumers}: FIM of a masked source")
        if pending and any(f.get("old_path") in pending for f in files):
            raise SystemExit(f"{consumers}: the long blocklist is not mapped for some of their files yet (finalize)")
        chunks = free_chunks(free_docs(files, seen, blocked), np.random.default_rng([seed, g]))
        held = int((chunks[:, 2] - chunks[:, 1]).sum()) if len(chunks) else 0
        want = {c: need[c] * B for c in consumers}
        scale = min(1.0, held / max(1, sum(want.values())))
        if scale < 1.0 and not allow_repeat and not all(c in st.get("repeat_ok", ()) for c in consumers):
            raise SystemExit(f"stage {stage}: {consumers} need {sum(want.values()) / 1e9:.3f}B tokens, their sources {srcs} "
                             f"hold {held / 1e9:.3f}B outside held-out tails and other pools (--allow-repeat wraps)")
        at = [0, 0]
        for c in sorted(consumers):
            tokens = want[c] if scale >= 1.0 else max(B, int(want[c] * scale) // B * B)
            runs_of[c] = take(chunks, at, tokens)
            got = int((runs_of[c][:, 2] - runs_of[c][:, 1]).sum()) if len(runs_of[c]) else 0
            if got < B:
                raise SystemExit(f"{c}: less than one {B}-token block available")
            pool["categories"][c] = {
                "index": names.index(c), "sources": list(srcs), "runs": file_name(c), "blocks": need[c],
                "tokens": got, "supply": held, "repeat": round(need[c] * B / got, 4),
                "files": [f["path"] for f in files], "file_tokens": [f["num_tokens"] for f in files],
                "masks": [f.get("mask") for f in files]}
            log(f"  {c:16s} {need[c]:>10,} blocks {need[c] * B / 1e9:7.3f}B of {held / 1e9:7.3f}B free in {list(srcs)}"
                + (f"  REPEAT x{need[c] * B / got:.2f}" if got < need[c] * B else ""))
    if dry:
        return pool
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.npy"):                        # a rebuild: nothing of the old pool may stay behind
        old.unlink()
    np.save(out / "blocks.npy", blocks)
    for c, r in runs_of.items():
        np.save(out / file_name(c), r)
    (out / "pool.json.partial").write_text(json.dumps(pool, indent=1) + "\n")
    os.replace(out / "pool.json.partial", out / "pool.json")
    log(f"stage {stage}: {len(blocks):,} blocks of {B} ({len(blocks) * B / 1e9:.3f}B tokens) -> {out}")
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
    ap.add_argument("--supply", action="store_true", help="demand of every stage together against the sources "
                    "(writes nothing; --stage is ignored)")
    a = ap.parse_args(argv)
    if a.supply:
        supply(data=a.data)
        return
    build(a.stage, a.data, a.root, a.seed, a.allow_repeat, a.dry, a.rebuild)


if __name__ == "__main__":
    main()
