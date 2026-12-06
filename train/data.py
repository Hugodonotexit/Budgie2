"""Training data: windows of token shards, mixed by category, deterministic per step.

FORMAT (Budgie 1's, with uint32 ids for the 140k vocabulary). <data_dir>/manifest.json:

    {"tokenizer_dir": ..., "vocab_size": 140375, "dtype": "uint32",
     "categories": {name: {"num_files": n, "total_tokens": t, "files": [{"path": p, "num_tokens": k, "mask": m?}]}}}

A shard <cat>_<nnnn>.bin is a flat stream of ids in which every document starts with the document-start token
<|endoftext|> (config.bos_token_id). A file with a "mask" path (uint8, one byte per token, 1 = the token gets loss)
is SFT-style data: the other tokens are ignored by the loss. (<file>.bin.docs.npy, the documents' (start, end)
offsets, is not needed here: document starts are read off the window's own tokens.)

SAMPLING. Step s of rank r draws its rows with numpy's default_rng([data_seed, stage index, r, s]), so any step's batch
can be drawn again from its number alone (resume, determinism), and ranks draw different rows. Each row:
    category   drawn from the stage's mix at s (train_config.Stage.mix, interpolated);
    window     seq_len tokens, from a read-once pool of the category if the stage has one (POOLS below), else at a
               uniformly random start in a shard drawn in proportion to its tokens, never inside the shard's held-out
               tail (holdout_fraction, where eval windows come from).
A window runs across document boundaries (packing): the KDA state restarts at every <|endoftext|> either way, and for
categories matching the stage's document_mask the row's document starts are passed to the model (documents.py), which
then computes every packed document as if it were alone.

STAGE POOLS (a stage's pool_dir: the data component's read-once pools, data/pools.py + data/reader.py, docs/data.md).
A pool fixes every window of the stage in order (window g: pool_seq_len tokens of category rows[g], read once), so
with a pool the stage's mix is the pool's and nothing is drawn at random. The trainer reads the pool as one stream of
tokens, the windows laid end to end, and cuts it into rows of the current length:

    step s reads stream tokens [T(s), T(s) + tokens_at(s)), T(s) = the tokens of all earlier steps of the stage;
    rank r of W takes the r-th contiguous share; a row is n consecutive tokens of it.

A row shorter than the pool's windows (the 1,024 / 2,048 phases of a 4,096-token pool) is a piece of one window, so a
category's windows are read exactly as the pool planned, just cut finer; a row longer than them (a long phase over a
shorter pool) joins whole windows and marks every joint as a document start (document masking keeps the joined windows
apart). The lengths must divide each other. T(s) is a function of the stage table alone (the batch ramp), so rows are
identical whatever the number of ranks, and a resume needs no saved cursor; the checkpoint keeps (step, T) anyway, and
a resumed run counts on from there (so a batch ramp retuned mid-run does not re-read or skip data).
"""

import json
import os
import re

import numpy as np
import torch

IGNORE = -100


def mix_at(points, fraction, names):
    """The category weights of `points` [(fraction, {category: weight})] at `fraction` of the stage, linearly interpolated
    between the two surrounding points (held outside them) and normalized: a vector over `names`."""
    pts = sorted(points, key=lambda p: p[0])
    lo = max((p for p in pts if p[0] <= fraction), key=lambda p: p[0], default=pts[0])
    hi = min((p for p in pts if p[0] >= fraction), key=lambda p: p[0], default=pts[-1])
    t = 0.0 if hi[0] == lo[0] else (fraction - lo[0]) / (hi[0] - lo[0])
    w = np.array([(1 - t) * lo[1].get(c, 0.0) + t * hi[1].get(c, 0.0) for c in names], dtype=np.float64)
    if w.sum() <= 0:
        raise ValueError(f"the mix at fraction {fraction} has no weight")
    return w / w.sum()


class Batch:
    """One rank's rows for one step (numpy, CPU): ids [n, T] int64, labels [n, T] int64 (IGNORE where the loss mask is 0),
    document_starts [n, T] bool (only for rows with document masking, else all False) and the category of each row."""

    def __init__(self, ids, labels, document_starts, categories):
        self.ids, self.labels, self.document_starts, self.categories = ids, labels, document_starts, categories
        self.kd = None          # the teacher's targets (a handle with .result()), set by the trainer when distilling

    def micro(self, start, rows, device):
        """Rows start..start+rows as tensors on `device`: (input_ids, labels, document_starts or None)."""
        sl = slice(start, start + rows)
        ds = self.document_starts[sl]
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)
        return to(self.ids[sl]), to(self.labels[sl]), (to(ds) if ds[:, 1:].any() else None)


class TokenSampler:
    """Windows of the manifest's shards; see the module docstring. shape_at(step) -> (rows, seq_len) of this rank at
    `step` (the trainer's length curriculum and batch ramp), stage_steps the stage's length (the mix is a function of
    the fraction done). `stage_index` keys the random streams so stages never replay each other's draws."""

    def __init__(self, data_dir, mix, bos_id, shape_at, stage_steps, rank=0, world=1, holdout_fraction=0.01, data_seed=0,
                 stage_index=0, document_mask=None, pool_dir=None, log=print):
        with open(os.path.join(data_dir, "manifest.json")) as f:
            manifest = json.load(f)
        self.dtype = np.dtype(manifest.get("dtype", "uint32"))
        cats = manifest["categories"]
        wanted = [] if pool_dir else sorted({c for _, w in mix for c, v in w.items() if v > 0})
        absent = [c for c in wanted if c not in cats]
        if absent:
            raise ValueError(f"categories in the stage's mix but not in {data_dir}/manifest.json: {absent}")
        self.names, self.mix, self.bos = wanted, mix, bos_id
        self.shape_at, self.stage_steps = shape_at, stage_steps
        self.rank, self.world, self.holdout, self.seed = rank, world, holdout_fraction, (data_seed, stage_index)
        self.files = {c: cats[c]["files"] for c in wanted}
        p = {c: np.array([f["num_tokens"] for f in self.files[c]], dtype=np.float64) for c in wanted}
        self.file_p = {c: v / v.sum() for c, v in p.items()}
        hit = re.compile(document_mask) if document_mask else None
        self.doc_mask = np.array([bool(hit and hit.search(c)) for c in wanted])
        self._maps = {}
        self.log = log
        self.pool = (open_pool(pool_dir) if isinstance(pool_dir, (str, os.PathLike)) else pool_dir) if pool_dir else None
        self.anchor = (0, 0)      # (step, stream tokens read before it): where T(s) is counted from (module docstring)
        if self.pool is not None:
            self.pool_names = [n.split(":", 1)[-1] for n in self.pool.names]     # "fim:code_fim" masks as code_fim
            self.pool_doc_mask = np.array([bool(hit and hit.search(c)) for c in self.pool_names])
            log(f"data: stage pool {pool_dir}: {len(self.pool)} windows of {self.pool.seq_len} tokens over "
                f"{len(self.pool.names)} categories, read in order (the stage's mix is the pool's)")

    # ------------------------------------------------------------------ files
    def _array(self, path, dtype=None):
        key = (path, dtype)
        if key not in self._maps:
            self._maps[key] = np.memmap(path, dtype=dtype or self.dtype, mode="r")
        return self._maps[key]

    # ------------------------------------------------------------------ state
    def state_dict(self, step):
        """What a checkpoint taken before `step` keeps: the pool stream position at that step."""
        return {"step": step, "pool_tokens": self.pool_tokens(step) if self.pool is not None else 0}

    def load_state_dict(self, state):
        self.anchor = (int(state["step"]), int(state.get("pool_tokens", 0)))

    def pool_tokens(self, step):
        """T(step): pool stream tokens read by all ranks before `step` (counted from the resume anchor, continuing from
        the last step asked for when it lies between)."""
        s0, t = self.anchor
        if step < s0:
            raise ValueError(f"step {step} is before the resumed step {s0}")
        last = getattr(self, "_last_t", None)
        if last is not None and s0 <= last[0] <= step and last[2] == self.anchor:
            s0, t = last[0], last[1]
        for s in range(s0, step):
            rows, n = self.shape_at(s)
            t += rows * n * self.world
        self._last_t = (step, t, self.anchor)
        return t

    # ------------------------------------------------------------------ windows
    def _random_window(self, rng, c, seq_len):
        f = self.files[c][int(rng.choice(len(self.files[c]), p=self.file_p[c]))]
        end = int(f["num_tokens"] * (1.0 - self.holdout))
        if end < seq_len:
            raise ValueError(f"{f['path']}: {end} trainable tokens, fewer than one {seq_len}-token window")
        start = int(rng.integers(0, end - seq_len + 1))
        return f, start, start + seq_len

    def _pool_rows(self, step, rows, seq_len):
        """This rank's rows of `step` from the stage pool: (ids [rows, n] int64, loss mask or None, document starts
        [rows, n] bool, category index of each row)."""
        L = self.pool.seq_len
        if L % seq_len and seq_len % L:
            raise ValueError(f"rows of {seq_len} tokens cannot be cut from a pool of {L}-token windows")
        first = self.pool_tokens(step) + self.rank * rows * seq_len
        ids = np.empty((rows, seq_len), np.int64)
        mask = np.ones((rows, seq_len), np.uint8)
        starts = np.zeros((rows, seq_len), bool)
        cats = np.empty(rows, np.int64)
        for i in range(rows):
            a = first + i * seq_len
            for g in range(a // L, (a + seq_len - 1) // L + 1):
                if g >= len(self.pool):
                    raise IndexError(f"the stage pool holds {len(self.pool)} windows; step {step} needs window {g} "
                                     f"(the stage reads more tokens than the pool was built for)")
                w_ids, w_mask, j = self.pool.window(g)
                lo, hi = max(a, g * L), min(a + seq_len, (g + 1) * L)
                ids[i, lo - a:hi - a] = w_ids[lo - g * L:hi - g * L]
                if w_mask is not None:
                    mask[i, lo - a:hi - a] = w_mask[lo - g * L:hi - g * L]
                if lo > a:
                    starts[i, lo - a] = True                       # a joint between windows: a document start
                if lo == a:
                    cats[i] = j
            if self.pool_doc_mask[cats[i]] or starts[i].any():
                starts[i] |= ids[i] == self.bos
                starts[i, 0] = True
        return ids, (mask if (mask == 0).any() else None), starts, cats

    def _read(self, pieces):
        ids = np.concatenate([self._array(f["path"])[s:e] for f, s, e in pieces]).astype(np.int64)
        if any("mask" in f for f, _, _ in pieces):
            mask = np.concatenate([self._array(f["mask"], np.uint8)[s:e] if "mask" in f else np.ones(e - s, np.uint8)
                                   for f, s, e in pieces])
        else:
            mask = None
        return ids, mask

    def batch(self, step):
        """This rank's rows for `step` (a Batch), shaped by shape_at(step); a function of the step number alone."""
        rows, seq_len = self.shape_at(step)
        if self.pool is not None:
            ids, mask, starts, cats = self._pool_rows(step, rows, seq_len)
            labels = ids.copy() if mask is None else np.where(mask > 0, ids, IGNORE)
            return Batch(ids, labels, starts, cats)
        rng = np.random.default_rng([self.seed[0], self.seed[1], self.rank, step])
        p = mix_at(self.mix, step / max(1, self.stage_steps), self.names)
        cats = rng.choice(len(self.names), size=rows, p=p)
        ids = np.empty((rows, seq_len), np.int64)
        labels = np.empty((rows, seq_len), np.int64)
        starts = np.zeros((rows, seq_len), bool)
        for i, k in enumerate(cats):
            ids[i], mask = self._read([self._random_window(rng, self.names[k], seq_len)])
            labels[i] = ids[i] if mask is None else np.where(mask > 0, ids[i], IGNORE)
            if self.doc_mask[k]:
                starts[i] = ids[i] == self.bos
                starts[i, 0] = True
        return Batch(ids, labels, starts, cats)


def open_pool(pool_dir):
    """The data component's StagePool (budgie2.data.reader) of `pool_dir`. Anything with len(), .seq_len, .names and
    .window(g) -> (ids, mask or None, category index) works (the tests use a small stand-in)."""
    try:
        from ..data.reader import StagePool
    except ImportError as e:
        raise ImportError(f"stage pool {pool_dir}: budgie2.data.reader (the data component) is not in this checkout") from e
    return StagePool(pool_dir)


def load_eval_windows(path, n, seq_len):
    """The first n windows of an eval set ([windows, length] ids, .npy), cut to seq_len: int64 tensor [n, seq_len], and
    the source of each window (eval_set.sources.json beside it lists the sources; window i is source i % len), or None."""
    arr = np.load(path, mmap_mode="r")
    if arr.shape[1] < seq_len:
        raise ValueError(f"{path} holds {arr.shape[1]}-token windows, shorter than eval_seq_len {seq_len}")
    windows = torch.from_numpy(np.ascontiguousarray(arr[:n, :seq_len]).astype(np.int64))
    src_path = os.path.splitext(path)[0] + ".sources.json"
    sources = json.load(open(src_path)) if os.path.exists(src_path) else None
    return windows, sources


def holdout_windows(data_dir, names, n, seq_len, holdout_fraction, seed=0):
    """An eval set when the data root has none: n windows of seq_len tokens from the held-out tails of the shards of
    categories `names` (the last holdout_fraction of every shard, never trained on), window i from category
    names[i % len(names)], each at a seeded random place in a tail long enough to hold one. Returns (int64 array
    [n, seq_len], the source names) in the layout of eval_set.npy + eval_set.sources.json."""
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    dtype = np.dtype(manifest.get("dtype", "uint32"))
    rng = np.random.default_rng([seed, 7])
    tails = {}
    for c in names:
        spans = []
        for f in manifest["categories"].get(c, {}).get("files", []):
            lo = int(f["num_tokens"] * (1.0 - holdout_fraction))
            if f["num_tokens"] - lo >= seq_len:
                spans.append((f["path"], lo, f["num_tokens"]))
        if spans:
            tails[c] = spans
    usable = [c for c in dict.fromkeys(names) if c in tails]
    if not usable:
        raise ValueError(f"no shard of {names} has a held-out tail of {seq_len} tokens; give an eval_set")
    out = np.empty((n, seq_len), np.int64)
    for i in range(n):
        path, lo, hi = tails[usable[i % len(usable)]][int(rng.integers(len(tails[usable[i % len(usable)]])))]
        start = int(rng.integers(lo, hi - seq_len + 1))
        out[i] = np.memmap(path, dtype=dtype, mode="r")[start:start + seq_len]
    return out, usable
