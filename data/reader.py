"""Reads a stage pool's blocks in order, cut into windows of any length of the stage's schedule (pools.py writes the
pools; docs/data.md).

    pool = StagePool("/home/hugo/dolma_data/budgie2/stages/1")
    L = pool.seq_len_at(block)                                   # 1,024 / 2,048 / 4,096 by the stage's schedule
    ids, mask, cats = pool.read(block, 48, L, rank=0, world=3)   # this rank's third of 48 blocks, as L-token windows
    block += 48                                                  # the run's position: blocks read (keep it in checkpoints)

The pool is a fixed sequence of blocks (each `block` tokens of one category). A trainer reads n blocks per step (any n,
so the batch can grow during the stage) as n * block / L windows of length L, and rank r of W takes the r-th contiguous
share of those windows. A window longer than a block is L / block consecutive blocks of one category (their tokens are
contiguous in the category's stream); the pool lays the phases of such lengths out that way (stages.block_categories).
Its position is the number of blocks read, the same at every window length; nothing is random
except FIM, which is seeded by (seed, block, window within the block), so a resumed run reads exactly what it would have
read. Returns token ids as uint32 (Budgie 2 ids reach 140,374), the loss mask (1 = the token takes loss; all ones for
categories without masks) and each window's category index (pool.names). A window starts wherever its category's stream
is, usually inside a document; document starts are the <|endoftext|> tokens (140333) in it.
"""

import bisect
import json
import os
import pathlib

import numpy as np

from .fim import fim_window


class StagePool:
    def __init__(self, pool_dir, check_files=True):
        self.dir = pathlib.Path(pool_dir)
        self.info = json.loads((self.dir / "pool.json").read_text())
        if self.info.get("version") != 1 or "block" not in self.info:
            raise ValueError(f"{pool_dir}: not a block pool of version 1 (data/pools.py)")
        self.block, self.names = int(self.info["block"]), list(self.info["names"])
        self.phases = [tuple(p) for p in self.info["phases"]]
        self.blocks = np.load(self.dir / "blocks.npy")
        if len(self.blocks) != self.info["blocks"]:
            raise ValueError(f"{pool_dir}: blocks.npy has {len(self.blocks)} blocks, pool.json {self.info['blocks']}")
        # the occurrence number of every block within its category: block g is block nth[g] of names[blocks[g]]
        self.nth = np.empty(len(self.blocks), np.int64)
        for j in range(len(self.names)):
            at = np.flatnonzero(self.blocks == j)
            self.nth[at] = np.arange(len(at))
        self.cats = []
        for name in self.names:
            e = self.info["categories"][name]
            runs = np.load(self.dir / e["runs"])
            if check_files:
                changed = [p for p, n in zip(e["files"], e["file_tokens"]) if os.path.getsize(p) != 4 * n]
                if changed:
                    raise ValueError(f"{pool_dir}: {name}'s files changed size since the pool was built: {changed[:3]} "
                                     f"(rebuild the pool)")
            self.cats.append({"name": name, "runs": runs, "ends": np.cumsum(runs[:, 2] - runs[:, 1]),
                              "files": e["files"], "masks": e["masks"], "fim": name.startswith("fim:")})
        self.spm_rate, self.seed = float(self.info.get("fim_spm_rate", 0.5)), int(self.info.get("seed", 0))
        self._maps = {}

    def __len__(self):
        return len(self.blocks)

    def set_phases(self, phases):
        """Replace the window-length schedule [(first block, end block, seq_len)] (what seq_len_at answers and what a
        cache fill cuts by) with another that tiles the pool from block 0: the trainer's own, derived from its step
        tables (train_config.Stage.pool_phases), when it differs from the pool.json proposal. The pool itself is the
        same at every window length; only the length asked for by default changes. pool.json is not touched."""
        phases = [tuple(int(x) for x in p) for p in phases]
        if not phases or phases[0][0] != 0 or any(a[1] != b[0] for a, b in zip(phases, phases[1:])) \
                or any(a >= b for a, b, _ in phases):
            raise ValueError(f"window schedule {phases} does not tile the pool from block 0")
        bad = [L for _, _, L in phases if self.block % L and L % self.block]
        if bad:
            raise ValueError(f"window lengths {bad} neither divide the {self.block}-token block nor are multiples of it")
        self.phases = phases

    def seq_len_at(self, block):
        """The window length of the stage's schedule at a block (the last phase's past the end)."""
        i = bisect.bisect_right([a for a, _, _ in self.phases], block) - 1
        return self.phases[max(i, 0)][2]

    def _array(self, path, dtype):
        if path not in self._maps:
            self._maps[path] = np.memmap(path, dtype=dtype, mode="r")
        return self._maps[path]

    def _tokens(self, c, a, n):
        """(ids, mask or None) of tokens [a, a + n) of category c's stream (wrapping around in a repeat pool)."""
        total = int(c["ends"][-1])
        a %= total
        ids, masks, has_mask = [], [], False
        i = int(np.searchsorted(c["ends"], a, side="right"))
        while n:
            if i >= len(c["runs"]):                          # wrap inside the window (repeat pools)
                i, a = 0, 0
            fi, s, e = (int(v) for v in c["runs"][i])
            off = a - (int(c["ends"][i]) - (e - s))
            k = min(n, e - s - off)
            ids.append(self._array(c["files"][fi], np.uint32)[s + off:s + off + k])
            if c["masks"][fi]:
                has_mask = True
                masks.append(self._array(c["masks"][fi], np.uint8)[s + off:s + off + k])
            else:
                masks.append(np.ones(k, np.uint8))
            a, n, i = a + k, n - k, i + 1
        return np.concatenate(ids).astype(np.uint32), (np.concatenate(masks) if has_mask else None)

    def window(self, g, sub=0, seq_len=None):
        """(ids uint32 [seq_len], mask uint8 [seq_len] or None, category index) of window `sub` of block g, or, for a
        seq_len longer than a block, of the window that starts at block g (sub 0)."""
        L = seq_len or self.block
        j = int(self.blocks[g])
        if L > self.block:
            k = L // self.block
            if L % self.block or sub or g + k > len(self.blocks) or (self.blocks[g:g + k] != j).any():
                raise ValueError(f"a {L}-token window at block {g} (sub {sub}) is not {k} blocks of one category")
        elif self.block % L or not 0 <= sub < self.block // L:
            raise ValueError(f"window {sub} of length {L} is not in a {self.block}-token block")
        c = self.cats[j]
        ids, mask = self._tokens(c, int(self.nth[g]) * self.block + sub * L, L)
        if c["fim"]:
            return fim_window(ids, np.random.default_rng([self.seed, g, sub]), self.spm_rate), None, j
        return ids, mask, j

    def read(self, first_block, n_blocks, seq_len=None, rank=0, world=1):
        """(ids uint32 [n, seq_len], mask uint8 [n, seq_len], category index [n]): rank `rank`'s contiguous share of the
        windows of blocks first_block ... first_block + n_blocks - 1 cut at seq_len (default: the schedule's length at
        first_block)."""
        L = seq_len or self.seq_len_at(first_block)
        per, span = max(1, self.block // L), max(1, L // self.block)      # windows per block, blocks per window
        if self.block % L and L % self.block:
            raise ValueError(f"seq_len {L} neither divides the block ({self.block}) nor is a multiple of it")
        if n_blocks % span:
            raise ValueError(f"{n_blocks} blocks are not whole {L}-token windows")
        rows = n_blocks // span * per
        if rows % world:
            raise ValueError(f"{n_blocks} blocks as {rows} windows do not split over {world} ranks")
        if first_block + n_blocks > len(self.blocks):
            raise IndexError(f"blocks up to {first_block + n_blocks} asked for, the pool has {len(self.blocks)}")
        n = rows // world
        ids = np.empty((n, L), np.uint32)
        mask = np.ones((n, L), np.uint8)
        cats = np.empty(n, np.int64)
        for k in range(n):
            r = rank * n + k
            ids[k], m, cats[k] = self.window(first_block + r // per * span, r % per, L)
            if m is not None:
                mask[k] = m
        return ids, mask, cats
