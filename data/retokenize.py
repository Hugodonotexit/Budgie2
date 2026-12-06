"""Convert Budgie 1's tokenized corpus into Budgie 2's: decode with Budgie 1's tokenizer, re-encode with Budgie 2's,
document by document (docs/data.md). Budgie 1's data is only read; everything is written under --out.

    python data/retokenize.py --stage 1                        # first: what stage 1's pool needs (+ the eval sources)
    python data/retokenize.py                                  # then everything, 80 processes, into /home/hugo/dolma_data/budgie2
    python data/retokenize.py --trees text --categories babylm --out /tmp/x     # a trial
    python data/retokenize.py --finalize-only                  # rewrite the manifests from what is done
(run_retokenize.sh runs the first two in the background with logs.)

Trees (the ones Budgie 1's trainer reads: config.DATA_DIR, EVAL_SET, LONG_DOC_BLOCKLIST, IMAGE_SAMPLES_DIR, PREF_DIR):
    text        every shard of budgie_mix/manifest.json (all in budgie_data/) -> <out>/budgie_data/<cat>/<file>.bin
                (uint32) + .bin.docs.npy (int64 [n, 2] start, end) + .mask (uint8, for shards that had one)
    eval_long   budgie_mix/eval_long/*.bin (+ .mask): the never-trained long eval files -> <out>/budgie_mix/eval_long/
    images      image_samples/<cat>/ sample shards (train and eval files) -> <out>/image_samples/<cat>/
    pref        pref/<cat>/ preference-pair sample shards -> <out>/pref/<cat>/

Order: files are converted in priority order, so training can start before the rest is done: (0) the files stage 1's
pool needs (stages.first_files: evenly spaced files of every stage-1 source holding 2x its demand, and the eval
sources), (1) the other files of those categories, (2) the other text categories, (3) eval_long, images, pref; largest
first within each. --stage N converts only (0) of stage N and finalizes, so its pool can be built (pools.py).

Finalize (after the jobs, over every file converted so far, whatever this run converted):
    <out>/budgie_mix/manifest.json      Budgie 1's schema (tokenizer_dir, vocab_size, dtype "uint32", categories with
                                        num_files, total_tokens, files [{path, num_tokens, mask, ...}] and Budgie 1's
                                        extra keys) plus per file `docs`, `holdout_start`, `old_path`, `old_tokens`
                                        and per category `complete` (false: only some files converted yet, and only
                                        those are listed), `files_total` and `stats` (documents, old / new tokens,
                                        trained tokens, kinds)
    <out>/budgie_mix/eval_set.npy       [64 x 11, 4096] uint32, re-cut from the new shards' held-out tails, once all
                                        11 sources have files (+ .sources.json, + .windows.json: where each window is);
                                        never rewritten after that (delete it to re-cut)
    <out>/budgie_mix/long_blocklist.json  the same documents, new paths and offsets, for the files converted so far
                                        (`pending`: the Budgie 1 files not converted yet)
    <out>/budgie_mix/eval_long/manifest.json, <out>/image_samples/manifest.json, <out>/pref/manifest.json and their
                                        category manifests (dtype uint32; complete categories only)
    <out>/stats.json                    per category: documents, Budgie 1 tokens, Budgie 2 tokens, ratio, kinds

Resumable: every output file is written as *.partial and renamed; a file is done when its <file>.done.json exists
(written last, with its stats), and a rerun skips done files. Parallel over files. One conversion per output tree at a
time (<out>/.retokenize.lock).

Held-out tails: Budgie 1 never trained on the last 1% of a shard (and cut its eval windows from there). Each new file
records `holdout_start`, the new offset of that boundary: exact for plain documents (the first new token at or after
the old boundary's bytes), the start of the document for a chat document. Budgie 2's readers use it instead of a
fraction.

Masks: see encoding.py (characters -> tokens: ANY rule) and convert.py (chats re-rendered, trained turns kept). A
document start's mask is the mask Budgie 1 had on the previous document's <eos> in the same file, so "the end of this
document is trained" stays where it was in a stream read in order. Sample shards (images, pref) are packed in random
order at draw time, so there the start's mask is 0 and each sample's <eos> mask goes to <base>.endloss.npy (uint8 per
sample), for a packer that wants to train the end of a sample at the next sample's start.
"""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time
from datetime import datetime, timezone

if __package__ in (None, ""):          # run as a script: the repository root is the package budgie2 (without its model)
    import types
    _root = pathlib.Path(__file__).resolve().parents[1]
    if "budgie2" not in sys.modules:
        sys.modules["budgie2"] = types.ModuleType("budgie2")
        sys.modules["budgie2"].__path__ = [str(_root)]
    __package__ = "budgie2.data"

import numpy as np

from . import budgie1 as B1
from . import stages as S
from .convert import Converter
from .encoding import IMAGE_ID, TOKENIZER_DIR

OUT = B1.DOLMA / "budgie2"
MANIFEST_TOKENIZER_DIR = "/home/hugo/Budgie2/tokenizer"     # what the manifests record (the main checkout)
MIX = B1.DOLMA / "budgie_mix"
IMAGE_SAMPLES = B1.DOLMA / "image_samples"
PREF = B1.DOLMA / "pref"
BATCH_TOKENS = 4_000_000          # Budgie 1 tokens per convert() call
EVAL_PER_SOURCE, EVAL_WINDOW = 64, 4096
CATEGORY_KEYS = ("dedup", "documents", "repositories", "windows", "kinds")   # Budgie 1's extra keys, copied

_conv = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_out(out):
    """Refuse an output directory inside Budgie 1's data other than <dolma_data>/budgie2."""
    out = pathlib.Path(os.path.realpath(out))
    dolma = pathlib.Path(os.path.realpath(B1.DOLMA))
    if (out == dolma or dolma in out.parents) and not (out == dolma / "budgie2" or (dolma / "budgie2") in out.parents):
        raise SystemExit(f"--out {out}: inside {dolma}, which is read-only here (only {dolma / 'budgie2'} may be written)")
    return out


def lock_out(out):
    """Hold an exclusive lock on <out>/.retokenize.lock for the life of the process, or exit: two conversions into
    the same tree would write the same *.partial files and rename each other's half-written outputs."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / ".retokenize.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{out}: another retokenize.py is converting into it (.retokenize.lock is held)")
    return f


def dst_of(src, out, src_root=B1.DOLMA):
    """The output path of a Budgie 1 file: the same path relative to src_root, under out."""
    return pathlib.Path(out) / pathlib.Path(src).resolve().relative_to(pathlib.Path(src_root).resolve())


def _init():
    global _conv
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _conv = Converter()


def _replace(path):
    os.replace(str(path) + ".partial", path)


# ---------------------------------------------------------------------------------------------------- stream shards
def convert_stream_file(job):
    """A flat token shard (+ mask) -> the new shard, its docs.npy and done.json. Returns its stats."""
    src, mask_src, dst = job["src"], job.get("mask"), pathlib.Path(job["dst"])
    done = pathlib.Path(str(dst) + ".done.json")
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time()
    conv = _conv or Converter()
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = np.memmap(src, dtype=np.uint16, mode="r")
    mk = np.memmap(mask_src, dtype=np.uint8, mode="r") if mask_src else None
    if mk is not None and len(mk) != len(arr):
        raise ValueError(f"{mask_src}: {len(mk)} mask bytes for {len(arr)} tokens")
    bounds = B1.document_bounds(arr)
    n = len(arr)
    te = B1.train_end(n)
    hold_doc = int(np.searchsorted(bounds[:, 0], te, side="right")) - 1 if te < n else len(bounds)
    mask_dst = pathlib.Path(str(dst)[:-len(".bin")] + ".mask") if mk is not None else None
    stats = {"path": str(dst), "old_path": src, "old_tokens": n, "docs": len(bounds), "old_trained": 0, "new_trained": 0,
             "kinds": {}, "lossy_docs": 0, "trained_turns": 0}
    new_starts, pos, prev_end, holdout = [], 0, 0, None
    with open(str(dst) + ".partial", "wb") as fo, (open(str(mask_dst) + ".partial", "wb") if mk is not None else open(os.devnull, "wb")) as fm:
        d = 0
        while d < len(bounds):
            e = d
            while e < len(bounds) and (e == d or bounds[e, 1] - bounds[d, 0] <= BATCH_TOKENS):
                e += 1
            docs = [(np.asarray(arr[a:b]), None if mk is None else np.asarray(mk[a:b])) for a, b in bounds[d:e]]
            for k, (ids, m, info) in enumerate(conv.convert(docs, chat=mk is not None)):
                if m is not None:
                    if info["has_bos"]:
                        m[0] = prev_end
                    prev_end = info["end_loss"]
                    stats["old_trained"] += int(docs[k][1].sum())
                    stats["new_trained"] += int(m.sum())
                    m.tofile(fm)
                if d + k == hold_doc:
                    a = int(bounds[hold_doc, 0])
                    off = conv.new_offset(docs[k][0], te - a) if info["kind"] == "plain" else 0
                    holdout = pos + min(off, len(ids))
                new_starts.append(pos)
                ids.tofile(fo)
                pos += len(ids)
                stats["kinds"][info["kind"]] = stats["kinds"].get(info["kind"], 0) + 1
                stats["lossy_docs"] += int(info["lossy"])
                stats["trained_turns"] += info["trained_turns"]
            d = e
    starts = np.asarray(new_starts, np.int64)
    np.save(str(dst) + ".docs.npy.partial.npy", np.stack([starts, np.append(starts[1:], pos)], 1).reshape(-1, 2))
    os.replace(str(dst) + ".docs.npy.partial.npy", str(dst) + ".docs.npy")
    _replace(dst)
    if mask_dst is not None:
        _replace(mask_dst)
        stats["mask"] = str(mask_dst)
    stats.update(num_tokens=pos, holdout_start=pos if holdout is None else holdout, seconds=round(time.time() - t0, 1))
    done.write_text(json.dumps(stats) + "\n")
    return stats


# ---------------------------------------------------------------------------------------------------- sample shards
def convert_sample_shard(job):
    """An image_samples.py sample shard (<base>.tokens/.mask/.segs.npy/.samples.npy/.paths.json/.stats.json) -> the same
    files under the new base, tokens uint32, plus <base>.endloss.npy. Returns its stats (image_samples' stats keys)."""
    src, dst = job["src"], pathlib.Path(job["dst"])
    done = pathlib.Path(str(dst) + ".done.json")
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time()
    conv = _conv or Converter()
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = os.path.getsize(src + ".tokens")
    tokens = np.memmap(src + ".tokens", dtype=np.uint16, mode="r") if size else np.zeros(0, np.uint16)
    mask = np.memmap(src + ".mask", dtype=np.uint8, mode="r") if size else np.zeros(0, np.uint8)
    segs, samples = np.load(src + ".segs.npy"), np.load(src + ".samples.npy")
    old_stats = json.loads(pathlib.Path(src + ".stats.json").read_text())
    new_segs, new_samples, endloss, offset = [], [], [], 0
    stats = {"path": str(dst), "old_path": src, "samples": len(samples), "old_text_tokens": int(old_stats["text_tokens"]),
             "image_tokens": old_stats["image_tokens"], "kinds": {}, "lossy_docs": 0, "old_trained": 0, "new_trained": 0}
    with open(str(dst) + ".tokens.partial", "wb") as ft, open(str(dst) + ".mask.partial", "wb") as fm:
        for lo in range(0, len(samples), 2000):
            batch, images = [], []
            for first, count in samples[lo:lo + 2000]:
                ids, m, imgs = [], [], []
                for kind, a, b in segs[first:first + count]:
                    if kind == 0:
                        ids.append(np.asarray(tokens[a:a + b], np.int64))
                        m.append(np.asarray(mask[a:a + b], np.uint8))
                    else:
                        ids.append(np.asarray([B1.IMAGE_MARK], np.int64))
                        m.append(np.zeros(1, np.uint8))
                        imgs.append((int(a), int(b)))
                batch.append((np.concatenate(ids) if ids else np.zeros(0, np.int64),
                              np.concatenate(m) if m else np.zeros(0, np.uint8)))
                images.append(imgs)
            for (ids, m, info), imgs, (_, old_m) in zip(conv.convert(batch, chat=True), images, batch):
                at = np.flatnonzero(ids == IMAGE_ID)
                if len(at) != len(imgs):
                    raise ValueError(f"{src}: a sample has {len(imgs)} images but {len(at)} after conversion")
                first = len(new_segs)
                prev = 0
                for k, cut in enumerate(list(at) + [len(ids)]):
                    if cut > prev:
                        ids[prev:cut].tofile(ft)
                        m[prev:cut].tofile(fm)
                        new_segs.append((0, offset, int(cut - prev)))
                        offset += int(cut - prev)
                    if k < len(imgs):
                        new_segs.append((1, *imgs[k]))
                    prev = cut + 1
                new_samples.append((first, len(new_segs) - first))
                endloss.append(info["end_loss"])
                stats["kinds"][info["kind"]] = stats["kinds"].get(info["kind"], 0) + 1
                stats["lossy_docs"] += int(info["lossy"])
                stats["old_trained"] += int(old_m.sum())
                stats["new_trained"] += int(m.sum())
    _replace(pathlib.Path(str(dst) + ".tokens"))
    _replace(pathlib.Path(str(dst) + ".mask"))
    pathlib.Path(str(dst) + ".paths.json").write_text(pathlib.Path(src + ".paths.json").read_text())
    np.save(str(dst) + ".segs.npy", np.asarray(new_segs, np.int64).reshape(-1, 3))
    np.save(str(dst) + ".endloss.npy", np.asarray(endloss, np.uint8))
    stats["text_tokens"] = offset
    shard_stats = {"path": str(dst), "samples": len(new_samples), "text_tokens": offset, "image_tokens": old_stats["image_tokens"]}
    if "skipped_bad_image" in old_stats:
        shard_stats["skipped_bad_image"] = old_stats["skipped_bad_image"]
    pathlib.Path(str(dst) + ".stats.json").write_text(json.dumps(shard_stats))
    with open(str(dst) + ".samples.npy.partial", "wb") as f:      # written last: image_samples.shard_complete
        np.save(f, np.asarray(new_samples, np.int64).reshape(-1, 2))
    _replace(pathlib.Path(str(dst) + ".samples.npy"))
    stats["seconds"] = round(time.time() - t0, 1)
    done.write_text(json.dumps(stats) + "\n")
    return stats


def run_job(job):
    return job, (convert_stream_file if job["kind"] == "stream" else convert_sample_shard)(job)


# ---------------------------------------------------------------------------------------------------- planning
def priorities(stage, mix=MIX):
    """({Budgie 1 file path: 0} for the files stage `stage`'s pool needs first, {category: 1} for the rest of those
    categories): the conversion order of plan() (everything else is 2, the other trees 3)."""
    man = json.loads((pathlib.Path(mix) / "manifest.json").read_text())
    first = S.first_files(stage, man)
    return {p: 0 for paths in first.values() for p in paths}, {c: 1 for c in first}


def plan(out, trees, categories=None, max_files=None, mix=MIX, image_root=IMAGE_SAMPLES, pref_root=PREF, src_root=B1.DOLMA,
         first=None, only_first=False):
    """Every job of the chosen trees: {kind, tree, category, src, dst, (mask), size (Budgie 1 tokens), tier}, in
    conversion order (tier, then largest first). Text shards keep their path relative to src_root under out.
    first: priorities() of a stage (None: all text is tier 2); only_first: just its tier-0 files."""
    jobs = []
    keep = (lambda c: True) if not categories else (lambda c: c in categories)
    files_first, cats_first = first or ({}, {})
    if "text" in trees:
        man = json.loads((pathlib.Path(mix) / "manifest.json").read_text())
        for cat, info in man["categories"].items():
            if keep(cat):
                for f in info["files"][:max_files]:
                    tier = 0 if f["path"] in files_first else cats_first.get(cat, 2)
                    if only_first and tier:
                        continue
                    j = {"kind": "stream", "tree": "text", "category": cat, "src": f["path"], "size": f["num_tokens"],
                         "dst": str(dst_of(f["path"], out, src_root)), "tier": tier}
                    if "mask" in f:
                        j["mask"] = f["mask"]
                    jobs.append(j)
    if "eval_long" in trees and not only_first:
        d = pathlib.Path(mix) / "eval_long"
        for p in sorted(d.glob("*.bin")) if d.is_dir() else []:
            mask = p.with_suffix(".mask")
            j = {"kind": "stream", "tree": "eval_long", "category": p.stem, "src": str(p), "size": p.stat().st_size // 2,
                 "dst": str(pathlib.Path(out) / "budgie_mix" / "eval_long" / p.name), "tier": 3}
            if mask.exists():
                j["mask"] = str(mask)
            jobs.append(j)
    for tree, root in (("images", image_root), ("pref", pref_root)):
        if tree not in trees or only_first or not (pathlib.Path(root) / "manifest.json").exists():
            continue
        man = json.loads((pathlib.Path(root) / "manifest.json").read_text())["categories"]
        for cat, m in man.items():
            if keep(cat):
                for split in ("files", "eval_files"):
                    for f in m.get(split, [])[:max_files]:
                        jobs.append({"kind": "samples", "tree": tree, "category": cat, "split": split, "src": f["path"],
                                     "size": int(f["text_tokens"]), "tier": 3,
                                     "dst": str(pathlib.Path(out) / tree / cat / pathlib.Path(f["path"]).name)})
    return sorted(jobs, key=lambda j: (j["tier"], -j["size"]))


def done_results(jobs):
    """{dst: stats} of the jobs whose done marker exists."""
    out = {}
    for j in jobs:
        done = pathlib.Path(j["dst"] + ".done.json")
        if done.exists():
            out[j["dst"]] = json.loads(done.read_text())
    return out


def run(jobs, workers):
    """Run the jobs not done yet; logs progress. Returns {dst: stats} of every job."""
    results = done_results(jobs)
    todo = [j for j in jobs if j["dst"] not in results]
    total = sum(j["size"] for j in todo)
    log(f"{len(jobs)} files, {len(jobs) - len(todo)} already done; {len(todo)} to convert ({total / 1e9:.2f}B Budgie 1 tokens), "
        f"{workers} processes")
    if not todo:
        return results
    t0, did = time.time(), 0
    if workers <= 1:
        _init()
        stream = map(run_job, todo)
    else:
        pool = mp.get_context("fork").Pool(workers, initializer=_init)
        stream = pool.imap_unordered(run_job, todo, chunksize=1)
    for k, (job, st) in enumerate(stream, 1):
        results[job["dst"]] = st
        did += job["size"]
        rate = did / max(time.time() - t0, 1e-9)
        log(f"  {k}/{len(todo)} {job['category']}: {pathlib.Path(job['dst']).name} {st.get('seconds', 0):.0f} s; "
            f"{did / 1e9:.2f}/{total / 1e9:.2f}B, {rate / 1e6:.2f}M tok/s, ETA {(total - did) / max(rate, 1) / 3600:.2f} h")
    if workers > 1:
        pool.close()
        pool.join()
    return results


# ---------------------------------------------------------------------------------------------------- finalize
def _sum_stats(rows):
    out = {"documents": 0, "old_tokens": 0, "new_tokens": 0, "old_trained": 0, "new_trained": 0, "kinds": {}, "lossy_docs": 0}
    for r in rows:
        out["documents"] += r.get("docs", r.get("samples", 0))
        out["old_tokens"] += r.get("old_tokens", r.get("old_text_tokens", 0))
        out["new_tokens"] += r.get("num_tokens", r.get("text_tokens", 0))
        out["old_trained"] += r.get("old_trained", 0)
        out["new_trained"] += r.get("new_trained", 0)
        out["lossy_docs"] += r.get("lossy_docs", 0)
        for k, v in r.get("kinds", {}).items():
            out["kinds"][k] = out["kinds"].get(k, 0) + v
    out["ratio"] = round(out["new_tokens"] / out["old_tokens"], 4) if out["old_tokens"] else None
    return out


def finalize(out, jobs, mix=MIX, vocab_size=None):
    """Manifests, eval set, blocklist and stats.json from every job of `jobs` (the full plan) that is done."""
    out = pathlib.Path(out)
    results = done_results(jobs)
    from .encoding import Encoder
    vocab_size = vocab_size or Encoder(TOKENIZER_DIR).vocab_size
    by_cat = {}
    for j in jobs:
        by_cat.setdefault((j["tree"], j["category"]), []).append(j)
    started = {k for k, js in by_cat.items() if any(j["dst"] in results for j in js)}
    complete = {k for k, js in by_cat.items() if all(j["dst"] in results for j in js)}
    summary = {"created": datetime.now(timezone.utc).isoformat(), "tokenizer_dir": MANIFEST_TOKENIZER_DIR,
               "vocab_size": vocab_size, "dtype": "uint32", "categories": {},
               "incomplete": sorted(f"{t}/{c}" for t, c in set(by_cat) - complete)}

    text = sorted(c for t, c in started if t == "text")
    if text:
        old = json.loads((pathlib.Path(mix) / "manifest.json").read_text())
        cats = {}
        for cat in text:
            files, rows = [], []
            for j in sorted(by_cat["text", cat], key=lambda j: j["src"]):
                if j["dst"] not in results:
                    continue
                st = results[j["dst"]]
                entry = {"path": j["dst"], "num_tokens": st["num_tokens"]}
                if "mask" in st:
                    entry["mask"] = st["mask"]
                entry.update(docs=st["docs"], holdout_start=st["holdout_start"], old_path=j["src"], old_tokens=st["old_tokens"])
                files.append(entry)
                rows.append(st)
            info = {"num_files": len(files), "total_tokens": sum(f["num_tokens"] for f in files), "files": files,
                    "complete": ("text", cat) in complete, "files_total": len(by_cat["text", cat])}
            info.update({k: old["categories"][cat][k] for k in CATEGORY_KEYS if k in old["categories"][cat]})
            info["stats"] = _sum_stats(rows)
            cats[cat] = info
            summary["categories"][f"text/{cat}"] = {**info["stats"], "complete": info["complete"]}
        manifest = {"tokenizer_dir": MANIFEST_TOKENIZER_DIR, "vocab_size": vocab_size, "dtype": "uint32",
                    "created": summary["created"], "built_from": str(pathlib.Path(mix) / "manifest.json"),
                    "converted_by": "data/retokenize.py", "holdout": "per file: holdout_start (Budgie 1's last 1%, mapped)",
                    "categories": cats, "total_tokens": sum(c["total_tokens"] for c in cats.values())}
        (out / "budgie_mix").mkdir(parents=True, exist_ok=True)
        _write_json(out / "budgie_mix" / "manifest.json", manifest)
        _eval_set(out, manifest, mix)
        _blocklist(out, manifest, mix)

    long_cats = sorted(c for t, c in complete if t == "eval_long")
    for c in long_cats:
        summary["categories"][f"eval_long/{c}"] = _sum_stats([results[j["dst"]] for j in by_cat["eval_long", c]])
    src_long = pathlib.Path(mix) / "eval_long" / "manifest.json"
    if long_cats and len(long_cats) == len({c for t, c in by_cat if t == "eval_long"}) and src_long.exists():
        _write_json(out / "budgie_mix" / "eval_long" / "manifest.json",
                    {**json.loads(src_long.read_text()), "dtype": "uint32", "tokenizer_dir": MANIFEST_TOKENIZER_DIR})
    for tree in ("images", "pref"):
        cats = sorted(c for t, c in complete if t == tree)
        if not cats:
            continue
        top = {}
        for cat in cats:
            js = sorted(by_cat[tree, cat], key=lambda j: j["dst"])

            def entry(j):
                st = results[j["dst"]]
                return {"path": j["dst"], "samples": st["samples"], "text_tokens": st["text_tokens"],
                        "image_tokens": st["image_tokens"]}
            files = [entry(j) for j in js if j["split"] == "files"]
            evals = [entry(j) for j in js if j["split"] == "eval_files"]
            m = {"category": cat, "files": files, "eval_files": evals, "samples": sum(f["samples"] for f in files),
                 "text_tokens": sum(f["text_tokens"] for f in files), "image_tokens": sum(f["image_tokens"] for f in files),
                 "dtype": "uint32", "tokenizer_dir": MANIFEST_TOKENIZER_DIR}
            m["total_tokens"] = m["text_tokens"] + m["image_tokens"]
            m["stats"] = _sum_stats([results[j["dst"]] for j in js])
            _write_json(out / tree / cat / "manifest.json", m)
            top[cat] = m
            summary["categories"][f"{tree}/{cat}"] = m["stats"]
        _write_json(out / tree / "manifest.json", {"categories": top, "dtype": "uint32", "tokenizer_dir": MANIFEST_TOKENIZER_DIR,
                                                   "vocab_size": vocab_size})
    _write_json(out / "stats.json", summary)
    log(f"finalized {len(started)} categories ({len(complete)} complete) into {out}")
    return summary


def _write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name + ".partial").write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(path.with_name(path.name + ".partial"), path)


def _eval_set(out, manifest, mix):
    """eval_set.npy: Budgie 1's eval sources, EVAL_PER_SOURCE windows each from the new held-out tails, interleaved
    (window i is source i % 11, as Budgie 1's). Written once, as soon as every source has converted files; kept after
    that, so evals stay comparable while more files are converted."""
    dst = out / "budgie_mix" / "eval_set.npy"
    src = pathlib.Path(mix) / "eval_set.sources.json"
    if dst.exists() or not src.exists():
        return
    sources = json.loads(src.read_text())
    if not all(s in manifest["categories"] for s in sources):
        return
    rng = np.random.default_rng(0)
    per, where = {}, []
    for s in sources:
        files = [f for f in manifest["categories"][s]["files"] if f["num_tokens"] - f["holdout_start"] > EVAL_WINDOW]
        if not files:
            log(f"eval set: {s} has no held-out tail longer than {EVAL_WINDOW} tokens yet; no eval set written")
            return
        wins = []
        for i in range(EVAL_PER_SOURCE):
            f = files[i % len(files)]
            a = int(rng.integers(f["holdout_start"], f["num_tokens"] - EVAL_WINDOW + 1))
            wins.append((np.array(np.memmap(f["path"], dtype=np.uint32, mode="r")[a:a + EVAL_WINDOW]), f["path"], a))
        per[s] = wins
    order = [(s, i) for i in range(EVAL_PER_SOURCE) for s in sources]
    ev = np.stack([per[s][i][0] for s, i in order]).astype(np.uint32)
    _write_json(out / "budgie_mix" / "eval_set.sources.json", sources)
    _write_json(out / "budgie_mix" / "eval_set.windows.json",
                [{"source": s, "path": per[s][i][1], "start": per[s][i][2]} for s, i in order])
    with open(str(dst) + ".partial", "wb") as f:
        np.save(f, ev)
    os.replace(str(dst) + ".partial", dst)
    log(f"eval set {ev.shape} from the held-out tails of {sources}")


def _blocklist(out, manifest, mix):
    """long_blocklist.json with each blocked document's new shard path and start offset (same document index), for
    the files converted so far; `pending` lists Budgie 1's files that are not."""
    src = pathlib.Path(mix) / "long_blocklist.json"
    if not src.exists():
        return
    old = json.loads(src.read_text())
    new_of = {f["old_path"]: f for c in manifest["categories"].values() for f in c["files"]}
    docs, pending = {}, []
    for path, starts in old["documents"].items():
        if path not in new_of:
            pending.append(path)
            continue
        old_starts = B1.document_bounds(np.memmap(path, dtype=np.uint16, mode="r"))[:, 0]
        new_starts = np.load(new_of[path]["path"] + ".docs.npy")[:, 0]
        idx = np.searchsorted(old_starts, starts)
        if len(old_starts) != len(new_starts) or not np.array_equal(old_starts[np.minimum(idx, len(old_starts) - 1)], starts):
            raise ValueError(f"long blocklist: {path} does not match its documents")
        docs[new_of[path]["path"]] = new_starts[idx].tolist()
    _write_json(out / "budgie_mix" / "long_blocklist.json",
                {**{k: v for k, v in old.items() if k != "documents"}, "documents": docs, "pending": pending,
                 "converted_from": str(src)})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--trees", default="text,eval_long,images,pref")
    ap.add_argument("--categories", default=None, help="comma-separated category names (default: all)")
    ap.add_argument("--stage", default=None, help="convert only the files this stage's pool needs first, then finalize")
    ap.add_argument("--priority-stage", default="1", help="the stage whose files are converted first (order only)")
    ap.add_argument("--max-files", type=int, default=None, help="at most this many files per category (trials)")
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--no-finalize", action="store_true")
    args = ap.parse_args(argv)
    out = check_out(args.out)
    lock = lock_out(out)                                     # noqa: F841 (held until the process exits)
    trees = set(args.trees.split(","))
    cats = set(args.categories.split(",")) if args.categories else None
    first = priorities(args.stage or args.priority_stage)
    jobs = plan(out, trees, cats, args.max_files, first=first, only_first=args.stage is not None)
    if not jobs:
        raise SystemExit("nothing to convert (check --trees / --categories)")
    if not args.finalize_only:
        run(jobs, args.workers)
    if not args.no_finalize:
        finalize(out, plan(out, {"text", "eval_long", "images", "pref"}, None, args.max_files))


if __name__ == "__main__":
    main()
