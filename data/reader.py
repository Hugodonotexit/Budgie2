"""Reads a stage pool's windows in order, for the trainer (pools.py writes the pools; docs/data.md).

    pool = StagePool("/home/hugo/dolma_data/budgie2/stages/1")
    ids, mask, cats = pool.batch(step, rows_per_step=48, rank=0, world=3)   # this rank's 16 windows of the step

Global window g of the run is the pool's g-th window; step s with R rows per step reads windows s * R ... s * R + R - 1
and rank r of W takes the r-th contiguous share of them. Nothing is random except FIM, which is seeded by (seed, g), so
a resumed run reads exactly what it would have read. Returns token ids as uint32 (Budgie 2 ids reach 140,374), the
loss mask (1 = the token takes loss; all ones for categories without masks) and each row's category index
(pool.names). A window starts wherever its category's stream is, usually inside a document; document starts are the
<|endoftext|> tokens (140333) in it.
"""

import json
import os
import pathlib

import numpy as np

from .fim import fim_window


class StagePool:
    def __init__(self, pool_dir, check_files=True):
        self.dir = pathlib.Path(pool_dir)
        self.info = json.loads((self.dir / "pool.json").read_text())
        if self.info.get("version") != 1:
            raise ValueError(f"{pool_dir}: pool version {self.info.get('version')}, this reader reads version 1")
        self.seq_len, self.names = int(self.info["seq_len"]), list(self.info["names"])
        self.rows = np.load(self.dir / "rows.npy")
        if len(self.rows) != self.info["windows"]:
            raise ValueError(f"{pool_dir}: rows.npy has {len(self.rows)} windows, pool.json {self.info['windows']}")
        # the occurrence number of every window within its category: window g is window nth[g] of names[rows[g]]
        self.nth = np.empty(len(self.rows), np.int64)
        for j in range(len(self.names)):
            at = np.flatnonzero(self.rows == j)
            self.nth[at] = np.arange(len(at))
        self.cats = []
        for name in self.names:
            e = self.info["categories"][name]
            runs = np.load(self.dir / e["runs"])
            ends = np.cumsum(runs[:, 2] - runs[:, 1])
            if check_files:
                changed = [f["path"] for f in e["files"] if os.path.getsize(f["path"]) != 4 * f["num_tokens"]]
                if changed:
                    raise ValueError(f"{pool_dir}: {name}'s files changed size since the pool was built: {changed[:3]} "
                                     f"(rebuild the pool)")
            self.cats.append({"name": name, "runs": runs, "ends": ends, "files": e["files"], "fim": name.startswith("fim:")})
        self.spm_rate, self.seed = float(self.info.get("fim_spm_rate", 0.5)), int(self.info.get("seed", 0))
        self._maps = {}

    def __len__(self):
        return len(self.rows)

    def num_steps(self, rows_per_step):
        return len(self.rows) // rows_per_step

    def _array(self, path, dtype):
        if path not in self._maps:
            self._maps[path] = np.memmap(path, dtype=dtype, mode="r")
        return self._maps[path]

    def window(self, g):
        """(ids uint32 [seq_len], mask uint8 [seq_len] or None, category index) of global window g."""
        j, L = int(self.rows[g]), self.seq_len
        c = self.cats[j]
        total = int(c["ends"][-1])
        a = (int(self.nth[g]) * L) % total                   # wraps only in a pool built with --allow-repeat
        ids, masks, has_mask, need = [], [], False, L
        i = int(np.searchsorted(c["ends"], a, side="right"))
        while need:
            if i >= len(c["runs"]):                          # wrap inside the window (repeat pools)
                i, a = 0, 0
            fi, s, e = (int(v) for v in c["runs"][i])
            off = a - (int(c["ends"][i]) - (e - s))
            n = min(need, e - s - off)
            f = c["files"][fi]
            ids.append(self._array(f["path"], np.uint32)[s + off:s + off + n])
            if "mask" in f:
                has_mask = True
                masks.append(self._array(f["mask"], np.uint8)[s + off:s + off + n])
            else:
                masks.append(np.ones(n, np.uint8))
            a, need, i = a + n, need - n, i + 1
        ids = np.concatenate(ids).astype(np.uint32)
        if c["fim"]:
            return fim_window(ids, np.random.default_rng([self.seed, g]), self.spm_rate), None, j
        return ids, (np.concatenate(masks) if has_mask else None), j

    def batch(self, step, rows_per_step, rank=0, world=1):
        """(ids uint32 [n, seq_len], mask uint8 [n, seq_len], category index [n]) of rank `rank`'s share of a step."""
        if rows_per_step % world:
            raise ValueError(f"rows_per_step {rows_per_step} is not a multiple of world {world}")
        n = rows_per_step // world
        first = step * rows_per_step + rank * n
        if first + n > len(self.rows):
            raise IndexError(f"step {step} needs windows up to {first + n}, the pool has {len(self.rows)}")
        ids = np.empty((n, self.seq_len), np.uint32)
        mask = np.ones((n, self.seq_len), np.uint8)
        cats = np.empty(n, np.int64)
        for k in range(n):
            ids[k], m, cats[k] = self.window(first + k)
            if m is not None:
                mask[k] = m
        return ids, mask, cats
