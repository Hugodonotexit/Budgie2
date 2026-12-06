"""Rank Budgie 2's vocabulary by token frequency, for the adaptive embedding / softmax, from a sample of Budgie 1's corpus.

    python tools/vocab_order.py                     # ~200M tokens of /home/hugo/dolma_data/budgie_mix, 80 processes
    python tools/vocab_order.py --tokens 5e6        # a quick run

Budgie 1's tokenized corpus is lossless (byte-level BPE, no normalizer), so its documents are decoded with Budgie 1's
tokenizer and re-encoded with Budgie 2's, here only to count. The sample is spread over every category of the
manifest in proportion to its tokens, with at least --min-category tokens from each (the whole category if smaller);
documents are drawn at random from shards drawn in proportion to their size, and documents longer than --max-doc
tokens contribute one random window of that length. Budgie 1's special tokens are rewritten to Budgie 2's
(`<|user|>` -> `<|im_start|>user`, `<|end|>` -> `<|im_end|>`, `<fim_prefix>` -> `<|fim_prefix|>`, ...), and
every document starts with `<|endoftext|>` and has no end token, as Budgie 2's data will.

Writes (the corpus is only read):
  tokenizer/vocab_order.npy    int32 [V]: order[r] = the token id of frequency rank r, most frequent first; ties and
                               unseen tokens in id order. Load it into a new model with
                               `model.model.embed.set_vocab_order(np.load(...))` (the trainer does this when it
                               starts from scratch); the order then lives in the checkpoint's `rank_of` buffer.
  tokenizer/vocab_counts.json  sample size, tokens per cluster of Budgie2Config's adaptive_cutoffs and of the
                               candidate cutoffs below, the share of tokens within the top r ranks for every r a
                               multiple of 1,024 (to try other cutoffs), and per category the tokens before / after
                               (compression)
"""

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = "/home/hugo/dolma_data/budgie_mix/manifest.json"
BUDGIE1_BOS = 1
# Budgie 1 special token -> its Budgie 2 text. <bos> / <eos> / <pad> go: Budgie 2 writes <|endoftext|> at each document
# start only. <think>, </think> and the tool tags are spelled the same in both.
SPECIALS = {"<bos>": "", "<eos>": "", "<pad>": "", "<|system|>": "<|im_start|>system", "<|user|>": "<|im_start|>user",
            "<|assistant|>": "<|im_start|>assistant", "<|end|>": "<|im_end|>", "<fim_prefix>": "<|fim_prefix|>",
            "<fim_suffix>": "<|fim_suffix|>", "<fim_middle>": "<|fim_middle|>", "<file_sep>": "<|file_sep|>",
            "<repo_name>": "<|repo_name|>", "<|image|>": "<|image_pad|>", "<|image_start|>": "<|vision_start|>",
            "<|image_end|>": "<|vision_end|>"}
# Cutoff sets whose coverage is printed next to Budgie2Config's (4 clusters, each half as wide as the one before).
CANDIDATES = [(20480, 49152, 98304), (8192, 32768, 65536), (16384, 32768, 65536), (16384, 49152, 98304), (24576, 65536, 106496), (32768, 65536, 98304)]

_old = _new = None


def _init(old_path, new_path):
    global _old, _new
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from tokenizers import Tokenizer
    _old, _new = Tokenizer.from_file(old_path), Tokenizer.from_file(new_path)


def to_budgie2_text(text):
    for old, new in SPECIALS.items():
        text = text.replace(old, new)
    return text


def count_task(task):
    """One shard's sampled spans -> (category, Budgie 2 token counts [V], Budgie 1 tokens, Budgie 2 tokens, documents)."""
    cat, path, spans, vocab_size, doc_start = task
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    texts = [to_budgie2_text(_old.decode(arr[a:b].tolist(), skip_special_tokens=False)) for a, b in spans]
    counts = np.zeros(vocab_size, dtype=np.int64)
    new = 0
    for enc in _new.encode_batch(texts, add_special_tokens=False):
        counts += np.bincount(enc.ids, minlength=vocab_size)
        new += len(enc.ids) + 1
    counts[doc_start] += len(spans)
    return cat, counts, sum(b - a for a, b in spans), new, len(spans)


def document_index(path, num_tokens):
    """[n, 2] (start, end) of a shard's documents, each from one <bos> to the next: <shard>.docs.npy when it is there
    and current, else found in memory (never written: the corpus is read-only here)."""
    cache = path + ".docs.npy"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        return np.load(cache)
    arr = np.memmap(path, dtype=np.uint16, mode="r", shape=(num_tokens,))
    starts = np.concatenate([np.flatnonzero(arr[a:a + 100_000_000] == BUDGIE1_BOS) + a
                             for a in range(0, num_tokens, 100_000_000)]).astype(np.int64)
    if len(starts) == 0 or starts[0] != 0:
        starts = np.concatenate([[0], starts])
    return np.stack([starts, np.append(starts[1:], num_tokens)], 1)


def sample_spans(cat, info, quota, max_doc, rng, task_tokens):
    """Tasks of random document spans of one category, about `quota` Budgie 1 tokens in all, ~task_tokens per task."""
    files = [f for f in info["files"] if f["num_tokens"] > 0]
    sizes = np.array([f["num_tokens"] for f in files], dtype=np.float64)
    docs, picked, total = {}, {}, 0
    while total < quota:
        k = int(rng.choice(len(files), p=sizes / sizes.sum()))
        if k not in docs:
            docs[k] = document_index(files[k]["path"], files[k]["num_tokens"])
        a, b = (int(v) for v in docs[k][rng.integers(len(docs[k]))])
        if b - a > max_doc:
            a = int(rng.integers(a, b - max_doc + 1))
            b = a + max_doc
        picked.setdefault(k, []).append((a, b))
        total += b - a
    tasks = []
    for k, spans in sorted(picked.items()):
        chunk, size = [], 0
        for s in sorted(spans):                      # in file order: fewer seeks on a spinning disk
            chunk.append(s)
            size += s[1] - s[0]
            if size >= task_tokens:
                tasks.append((cat, files[k]["path"], chunk))
                chunk, size = [], 0
        if chunk:
            tasks.append((cat, files[k]["path"], chunk))
    return tasks


def coverage(counts, order, cuts):
    """Share of the sample's tokens in each cluster [0, c1), [c1, c2), ... of frequency rank."""
    ranked = counts[order]
    edges = [0, *cuts, len(order)]
    return [float(ranked[edges[i]:edges[i + 1]].sum() / ranked.sum()) for i in range(len(edges) - 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--tokens", type=float, default=200e6, help="Budgie 1 tokens to sample in all")
    ap.add_argument("--min-category", type=float, default=300e3, help="at least this many tokens of every category")
    ap.add_argument("--max-doc", type=int, default=32768, help="longer documents contribute one window of this length")
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "tokenizer")
    args = ap.parse_args()

    import importlib.util
    if "budgie2" not in sys.modules:                       # the repository root as the package, as tests/conftest.py does
        spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        sys.modules["budgie2"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules["budgie2"])
    from budgie2 import Budgie2Config
    cfg = Budgie2Config()

    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    if manifest["dtype"] != "uint16":
        raise ValueError(f"expected a uint16 Budgie 1 manifest, got {manifest['dtype']}")
    old_tok = str(pathlib.Path(manifest["tokenizer_dir"]) / "tokenizer.json")
    new_tok = str(ROOT / "tokenizer" / "tokenizer.json")
    cats = {c: info for c, info in manifest["categories"].items() if info["total_tokens"] > 0}
    grand = sum(info["total_tokens"] for info in cats.values())
    rng = np.random.default_rng(args.seed)
    tasks = []
    t0 = time.time()
    for cat in sorted(cats):
        total = cats[cat]["total_tokens"]
        quota = min(total, max(args.min_category, args.tokens * total / grand))
        tasks += [(*t, cfg.vocab_size, cfg.bos_token_id) for t in sample_spans(cat, cats[cat], quota, args.max_doc, rng, 1_000_000)]
    print(f"{len(tasks)} tasks over {len(cats)} categories ({time.time() - t0:.0f} s to sample)", flush=True)

    counts = np.zeros(cfg.vocab_size, dtype=np.int64)
    per_cat = {c: [0, 0, 0] for c in cats}
    with mp.Pool(args.workers, initializer=_init, initargs=(old_tok, new_tok)) as pool:
        for i, (cat, c, old, new, n_docs) in enumerate(pool.imap_unordered(count_task, tasks, chunksize=1)):
            counts += c
            per_cat[cat][0] += old
            per_cat[cat][1] += new
            per_cat[cat][2] += n_docs
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)

    order = np.argsort(-counts, kind="stable").astype(np.int32)   # stable: equal counts keep id order
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "vocab_order.npy", order)

    total_old = sum(v[0] for v in per_cat.values())
    total_new = int(counts.sum())
    print(f"\nsample: {total_old:,} Budgie 1 tokens -> {total_new:,} Budgie 2 tokens (x{total_new / total_old:.3f}); "
          f"{int((counts == 0).sum()):,} of {cfg.vocab_size:,} tokens never appeared")
    print("\ntokens per category (Budgie 1 -> Budgie 2, documents)")
    for cat in sorted(per_cat, key=lambda c: -per_cat[c][0]):
        old, new, n = per_cat[cat]
        print(f"  {cat:<24} {old:>13,} -> {new:>13,}  x{new / old:.3f}  ({n:,} docs)")
    clusters = {}
    print("\nshare of tokens per frequency cluster")
    for cuts in [tuple(cfg.adaptive_cutoffs)] + [c for c in CANDIDATES if c != tuple(cfg.adaptive_cutoffs)]:
        cov = coverage(counts, order, cuts)
        clusters[",".join(map(str, cuts))] = cov
        mark = "  (Budgie2Config)" if list(cuts) == cfg.adaptive_cutoffs else ""
        print(f"  cutoffs {str(cuts):<24} " + " / ".join(f"{100 * s:.3f}%" for s in cov) + mark)
    ranked = np.cumsum(counts[order]) / total_new
    top = {r: float(ranked[r - 1]) for r in range(1024, cfg.vocab_size, 1024)}
    print("\nshare of tokens within the top r ranks: " + ", ".join(f"{r // 1024}k {100 * top[r]:.2f}%"
                                                               for r in top if r // 1024 in (8, 12, 16, 20, 24, 32, 48, 64, 96)))
    summary = {
        "manifest": args.manifest, "seed": args.seed, "budgie1_tokens": total_old, "budgie2_tokens": total_new,
        "unseen_tokens": int((counts == 0).sum()), "vocab_size": cfg.vocab_size,
        "cluster_share": clusters, "top_rank_share": top,
        "categories": {c: {"budgie1_tokens": v[0], "budgie2_tokens": v[1], "documents": v[2], "ratio": round(v[1] / v[0], 4)}
                       for c, v in sorted(per_cat.items())},
    }
    (args.out / "vocab_counts.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\nwrote {args.out / 'vocab_order.npy'} and vocab_counts.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
