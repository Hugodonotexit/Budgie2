"""The offline teacher cache: the teachers' targets for a stage's windows, computed ahead of training and read back by
the trainer instead of asking live teachers (docs/distillation.md, "Offline cache").

The live teacher pool (~0.8k tokens/s from Qwen4-35B-A3B, a few k from each Qwen3.5) is slower than the trainer early
in stage 1. Teacher servers can fill a cache whenever they are free, days ahead, and the trainer then distills on every
row instead of a fraction.

WRITING. A cache directory holds the targets of one stage pool (data/reader.py's StagePool), filled in the order the
trainer reads it: block by block, each block cut into windows at the schedule's length there (pool.seq_len_at; with
--stage N the trainer's own schedule for stage N, which is what the trainer asks for, not pool.json's proposal). The
blocks are grouped into shards; a writer claims a shard (an flock on <shard>.lock, so several writer processes, each
with its own teacher servers, fill disjoint shards at once), scores its windows through a TeacherPool (submit / result,
`depth` requests in flight) and publishes the shard by renaming: <shard>.bin, <shard>.json, then <shard>.idx.npy last,
whose presence marks the shard complete. A writer that dies leaves a .tmp file and a released lock; the next run
redoes that shard (resume = skip complete shards).

    python kd/cache.py fill --pool /home/hugo/dolma_data/budgie2/stages/1 --cache /data/kd-cache/stage1 \\
        --stage 1 --teachers second:7341,localhost:7342 [--first-block 0 --last-block 20000]
    python kd/cache.py status --cache /data/kd-cache/stage1

READING. Rows are found by CONTENT: the index key of a window is a 64-bit BLAKE2b hash of its token ids (as uint32), so
the trainer needs no window numbering, and a row whose ids differ in any way from what was cached (another window
length, another pool, a changed FIM seed) is simply not found, never given someone else's targets. CachedTeacher has
the TeacherPool interface (submit / result / depth): cached rows are read from the memory-mapped shards on a thread,
the rest go to a live TeacherPool (or a fraction of them, or none) and come back without targets otherwise.

    client = CachedTeacher(CacheReader("/data/kd-cache/stage1"), fallback=TeacherPool(addresses))
    for batch, kd in prefetch(client, batches): ...                 # as with a TeacherPool

ON DISK, per shard: <shard>.bin, one record per window of length L, 8-byte aligned:
    logp     fp16  [L, k]   the teacher's top-k log-probabilities (descending; -inf = no such entry)
    rest     fp16  [L]      log of the mass outside them (-inf: none); NaN = position not valid (no target)
    target   fp16  [L]      log-probability of the actual next token (NaN where invalid or unknown)
    ids      uint8 [L, k, 3] the student ids, 24-bit little-endian (Budgie ids < 2^24)
= 5k + 4 bytes per token (164 at k = 32); <shard>.idx.npy (INDEX_DTYPE, one entry per window: hash, block, sub,
seq_len, byte offset, teacher = index into <shard>.json's "teachers"); <shard>.json (teachers, counts, seconds).
Position t holds the distribution of token t + 1, exactly as the live teachers return it (kd/teacher.py).
"""

if __name__ == "__main__" and not __package__:
    # Run as a file: the repository root becomes the package `budgie2` without its __init__ (see teacher_server.py).
    import importlib.util, pathlib, runpy, sys
    _root = pathlib.Path(__file__).resolve().parents[1]
    _spec = importlib.util.spec_from_loader("budgie2", loader=None, is_package=True)
    sys.modules["budgie2"] = importlib.util.module_from_spec(_spec)
    sys.modules["budgie2"].__path__ = [str(_root)]
    runpy.run_module("budgie2.kd.cache", run_name="__main__", alter_sys=True)
    sys.exit(0)

import argparse
import collections
import concurrent.futures
import fcntl
import hashlib
import json
import os
import pathlib
import threading
import time

import numpy as np

from .teacher_server import TeacherPool, empty_targets, kd_rows

VERSION = 1
CACHE_K = 32                         # top-k kept per position
INDEX_DTYPE = np.dtype([("hash", "<u8"), ("block", "<i8"), ("sub", "<i4"), ("seq_len", "<i4"), ("offset", "<i8"),
                        ("teacher", "<i2")])
SOURCE_NONE, SOURCE_CACHE, SOURCE_LIVE = 0, 1, 2      # CachedTeacher's per-row "source"


# ---- the record format ----

def row_hashes(ids):
    """64-bit BLAKE2b of each row of ids [n, T] taken as little-endian uint32: the cache's key of a window."""
    ids = np.ascontiguousarray(np.asarray(ids), dtype="<u4")
    return np.array([int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little") for r in ids],
                    dtype=np.uint64)


def record_bytes(L, k):
    """Bytes of one window's record (module docstring), rounded up to 8."""
    return -(-L * (5 * k + 4) // 8) * 8


def cut_k(out, k):
    """A teacher result with any k -> exactly k entries per position: extra entries' mass moves into the rest bucket
    (log-sum-exp in fp32), missing ones are padded with id 0 at -inf."""
    have = out["ids"].shape[-1]
    if have == k:
        return out
    out = dict(out)
    if have > k:
        extra = out["logp"][..., k:].astype(np.float32)
        top = extra.max(-1)
        safe = np.where(np.isfinite(top), top, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lse = safe + np.log(np.exp(extra - safe[..., None]).sum(-1))
        lse = np.where(np.isfinite(top), lse, -np.inf)
        out["logp_rest"] = np.logaddexp(out["logp_rest"].astype(np.float32), lse).astype(np.float16)
        out["ids"], out["logp"] = out["ids"][..., :k], out["logp"][..., :k]
    else:
        pad = [(0, 0)] * (out["ids"].ndim - 1) + [(0, k - have)]
        out["ids"] = np.pad(out["ids"], pad)
        out["logp"] = np.pad(out["logp"], pad, constant_values=-np.inf)
    return out


def encode(row, k):
    """One window's teacher outputs (ids [L, k], logp [L, k], logp_rest [L], valid [L], optional target_logp [L]) ->
    its record bytes."""
    ids = np.asarray(row["ids"])
    L = ids.shape[0]
    if ids.min(initial=0) < 0 or ids.max(initial=0) >= 1 << 24:
        raise ValueError("student ids must lie in [0, 2^24) for the 24-bit cache format")
    rest = np.where(row["valid"], row["logp_rest"].astype(np.float16), np.float16(np.nan))
    target = row.get("target_logp")
    target = np.full(L, np.nan, np.float16) if target is None else np.asarray(target).astype(np.float16)
    target = np.where(row["valid"], target, np.float16(np.nan))
    ids24 = np.ascontiguousarray(ids, dtype="<u4").view(np.uint8).reshape(L, k, 4)[..., :3]
    buf = bytearray(record_bytes(L, k))
    parts = [np.ascontiguousarray(row["logp"], dtype="<f2").tobytes(), rest.astype("<f2").tobytes(),
             target.astype("<f2").tobytes(), np.ascontiguousarray(ids24).tobytes()]
    data = b"".join(parts)
    buf[:len(data)] = data
    return bytes(buf)


def decode(buf, L, k):
    """Record bytes (any buffer) -> dict ids int32 [L, k], logp fp16 [L, k], logp_rest fp16 [L], target_logp fp32
    [L], valid bool [L], as the live teachers return them (logp_rest is 0 where not valid)."""
    b = np.frombuffer(buf, np.uint8, count=L * (5 * k + 4))
    at = 0
    def take(n, dtype):
        nonlocal at
        x = b[at:at + n].view(dtype)
        at += n
        return x
    logp = take(2 * L * k, "<f2").reshape(L, k)
    rest = take(2 * L, "<f2")
    target = take(2 * L, "<f2")
    b24 = take(3 * L * k, np.uint8).reshape(L, k, 3).astype(np.int32)
    ids = b24[..., 0] | (b24[..., 1] << 8) | (b24[..., 2] << 16)
    valid = ~np.isnan(rest)
    return {"ids": ids, "logp": logp.astype(np.float16), "logp_rest": np.where(valid, rest, np.float16(0)),
            "target_logp": target.astype(np.float32), "valid": valid}


# ---- writing ----

def pool_windows(pool, first_block, last_block):
    """(block, sub, ids [L]) of every window of blocks [first_block, last_block) of a stage pool, in the trainer's
    reading order: each block cut into windows of the schedule's length at that block. `pool` is anything with the
    StagePool interface used here (data/reader.py): .block (tokens per block), seq_len_at(block) and
    window(block, sub, seq_len) -> (ids, mask, category)."""
    for g in range(first_block, last_block):
        L = pool.seq_len_at(g)
        if L > pool.block:
            raise ValueError(f"block {g}: {L}-token windows span several blocks; the offline cache holds windows inside "
                             f"one block only (distillation is a stage-1 feature)")
        for sub in range(pool.block // L):
            yield g, sub, pool.window(g, sub, L)[0]


def shard_name(first_block, last_block):
    return f"{first_block:010d}-{last_block:010d}"


class CacheWriter:
    """Writes shards into a cache directory (module docstring). k: entries kept per position (teachers returning more
    have the extra mass moved into the rest bucket). `source`: a description of what is cached (e.g. the pool's
    directory and pool.json), recorded in cache.json and checked on reopening, so one directory never mixes pools."""

    def __init__(self, cache_dir, k=CACHE_K, source=None):
        self.dir = pathlib.Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.dir / "cache.json"
        meta = {"version": VERSION, "k": int(k), "source": source}
        fd = os.open(self.dir / ".cache.json.lock", os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)             # several writers may create the cache at once
            if meta_path.exists():
                old = json.loads(meta_path.read_text())
                if old["version"] != VERSION or old["k"] != int(k) or (source is not None and old["source"] != source):
                    raise ValueError(f"{cache_dir} holds a different cache: {old} (this writer: {meta})")
            else:
                _write_atomic(meta_path, json.dumps(meta, indent=1).encode())
        finally:
            os.close(fd)
        self.k = int(k)

    def done(self, name):
        return (self.dir / f"{name}.idx.npy").exists()

    def write_shard(self, name, windows, teacher, rows_per_request=8, log=None):
        """Scores `windows` (an iterable of (block, sub, ids [L])) with `teacher` (a TeacherPool or TeacherClient:
        submit / result / depth, or a plain function ids [B, T] -> result) and publishes them as shard `name`.
        Consecutive windows of one length go to the teacher rows_per_request at a time. Rows no teacher scored
        (TeacherPool's teacher -1) are left out: the reader treats them as not cached. Returns the shard's summary, or
        None when the shard is complete already or another writer holds it."""
        lock = open(self.dir / f"{name}.lock", "a")
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            if self.done(name):
                return None
            return self._write(name, windows, teacher, rows_per_request, log)
        finally:
            lock.close()

    def _write(self, name, windows, teacher, rows_per_request, log):
        submit, result, depth = _teacher_calls(teacher)
        tmp = self.dir / f"{name}.bin.tmp"
        index, teachers = [], []
        missing, tokens = 0, 0
        t0 = time.monotonic()
        inflight = collections.deque()

        def requests():
            group = []
            for g, sub, ids in windows:
                ids = np.asarray(ids)
                if group and (len(group) == rows_per_request or len(ids) != len(group[0][2])):
                    yield group
                    group = []
                group.append((g, sub, ids))
            if group:
                yield group

        reqs = requests()
        with open(tmp, "wb") as f:
            def send():
                group = next(reqs, None)
                if group is None:
                    return False
                inflight.append((group, submit(np.stack([w[2] for w in group]))))
                return True

            while len(inflight) < depth and send():
                pass
            while inflight:
                group, ticket = inflight.popleft()
                out = cut_k(result(ticket), self.k)
                send()
                names = _member_names(teacher)
                rows = out["teacher"] if "teacher" in out else np.zeros(len(group), np.int16)
                for r, (g, sub, ids) in enumerate(group):
                    if rows[r] < 0:
                        missing += 1
                        continue
                    who = names[rows[r]] if rows[r] < len(names) else f"teacher{rows[r]}"
                    if who not in teachers:
                        teachers.append(who)
                    rec = encode({key: x[r] for key, x in out.items() if key != "teacher"}, self.k)
                    index.append((int(row_hashes(ids[None])[0]), g, sub, len(ids), f.tell(), teachers.index(who)))
                    f.write(rec)
                    tokens += len(ids)
            f.flush()
            os.fsync(f.fileno())
        seconds = time.monotonic() - t0
        os.replace(tmp, self.dir / f"{name}.bin")
        summary = {"rows": len(index), "missing_rows": missing, "tokens": tokens, "k": self.k, "teachers": teachers,
                   "seconds": round(seconds, 3), "tokens_per_s": round(tokens / max(seconds, 1e-9), 1),
                   "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write_atomic(self.dir / f"{name}.json", json.dumps(summary, indent=1).encode())
        idx = np.array(index, dtype=INDEX_DTYPE)
        with open(self.dir / f"{name}.idx.npy.tmp", "wb") as f:
            np.save(f, idx)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.dir / f"{name}.idx.npy.tmp", self.dir / f"{name}.idx.npy")    # the shard is complete
        if log:
            log(f"shard {name}: {len(index)} windows, {tokens:,} tokens, {missing} unscored, "
                f"{summary['tokens_per_s']:,.0f} tokens/s")
        return summary


def fill(writer, pool, teacher, first_block=0, last_block=None, blocks_per_shard=None, rows_per_request=8, log=None):
    """Fills the cache with blocks [first_block, last_block) of a stage pool, shard by shard in reading order, skipping
    shards that are complete or held by another writer. Shards cover blocks_per_shard blocks (default: ~1M tokens),
    aligned to multiples of it, so every writer cuts the same shards. Returns the summaries of the shards written."""
    last_block = len(pool) if last_block is None else min(last_block, len(pool))
    bps = blocks_per_shard or max(1, (1 << 20) // pool.block)
    written = []
    for a in range(first_block // bps * bps, last_block, bps):
        lo, hi = max(a, first_block), min(a + bps, last_block)
        name = shard_name(a, a + bps)
        if lo != a or hi != a + bps:
            name = shard_name(lo, hi)              # a partial shard at the range's ends: its own name
        s = writer.write_shard(name, pool_windows(pool, lo, hi), teacher, rows_per_request, log)
        if s is not None:
            written.append(s)
    return written


def _teacher_calls(teacher):
    if hasattr(teacher, "submit"):
        return teacher.submit, teacher.result, max(1, int(getattr(teacher, "depth", 1)))
    return (lambda ids: teacher(ids)), (lambda value: value), 1


def _member_names(teacher):
    if hasattr(teacher, "members"):
        return [m.name or f"{m.address[0]}:{m.address[1]}" for m in teacher.members]
    return [getattr(teacher, "name", None) or "teacher"]


def _write_atomic(path, data):
    tmp = pathlib.Path(f"{path}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ---- reading ----

class CacheReader:
    """The complete shards of a cache directory, found by window content (row_hashes). Shards published after
    opening are picked up by refresh() (CachedTeacher calls it every refresh_seconds), so a cache may be filled while
    the trainer runs."""

    def __init__(self, cache_dir, refresh_seconds=60.0):
        self.dir = pathlib.Path(cache_dir)
        meta = json.loads((self.dir / "cache.json").read_text())
        if meta["version"] != VERSION:
            raise ValueError(f"{cache_dir}: cache version {meta['version']}, this reader reads {VERSION}")
        self.k, self.source = int(meta["k"]), meta.get("source")
        self.refresh_seconds = refresh_seconds
        self.shards = []                           # (name, index, teacher names)
        self.teachers = []                         # every teacher name in the cache; "teacher" indexes this
        self._bins = {}
        self._lock = threading.Lock()
        self._hash = np.zeros(0, np.uint64)
        self._where = np.zeros((0, 2), np.int64)   # (shard, entry) of each sorted hash
        self._last_refresh = -np.inf
        self.refresh()

    def refresh(self):
        """Loads shards completed since the last call; returns how many were added."""
        known = {s[0] for s in self.shards}
        new = sorted(p.name[:-len(".idx.npy")] for p in self.dir.glob("*.idx.npy") if p.name[:-len(".idx.npy")] not in known)
        for name in new:
            idx = np.load(self.dir / f"{name}.idx.npy")
            names = json.loads((self.dir / f"{name}.json").read_text())["teachers"]
            for n in names:
                if n not in self.teachers:
                    self.teachers.append(n)
            self.shards.append((name, idx, [self.teachers.index(n) for n in names]))
        if new:
            hashes = np.concatenate([s[1]["hash"] for s in self.shards])
            where = np.concatenate([np.stack([np.full(len(s[1]), i), np.arange(len(s[1]))], 1)
                                    for i, s in enumerate(self.shards)]).astype(np.int64)
            order = np.argsort(hashes, kind="stable")
            with self._lock:
                self._hash, self._where = hashes[order], where[order]
        self._last_refresh = time.monotonic()
        return len(new)

    def maybe_refresh(self):
        if time.monotonic() - self._last_refresh > self.refresh_seconds:
            self.refresh()

    def find(self, ids):
        """For rows ids [n, T]: (found bool [n], where int64 [n, 2] = (shard, entry), meaningful where found)."""
        h = row_hashes(ids)
        with self._lock:
            keys, where = self._hash, self._where
        at = np.searchsorted(keys, h).clip(0, max(len(keys) - 1, 0))
        found = (keys[at] == h) if len(keys) else np.zeros(len(h), bool)
        w = where[at] if len(keys) else np.zeros((len(h), 2), np.int64)
        T = np.asarray(ids).shape[1]
        for r in np.flatnonzero(found):            # a hash collision with another length would be caught here
            found[r] = self.shards[w[r, 0]][1][w[r, 1]]["seq_len"] == T
        return found, w

    def _bin(self, shard):
        name = self.shards[shard][0]
        if name not in self._bins:
            self._bins[name] = np.memmap(self.dir / f"{name}.bin", np.uint8, mode="r")
        return self._bins[name]

    def read(self, where, T):
        """The cached targets of entries where [n, 2] (all of length T): the live result dict plus "teacher" [n]
        (index into self.teachers)."""
        n, k = len(where), self.k
        out = {"ids": np.zeros((n, T, k), np.int32), "logp": np.empty((n, T, k), np.float16),
               "logp_rest": np.empty((n, T), np.float16), "target_logp": np.empty((n, T), np.float32),
               "valid": np.empty((n, T), bool), "teacher": np.empty(n, np.int16)}
        size = record_bytes(T, k)
        for r, (s, e) in enumerate(where):
            entry = self.shards[s][1][e]
            rec = decode(self._bin(s)[entry["offset"]:entry["offset"] + size], T, k)
            for key, x in rec.items():
                out[key][r] = x
            out["teacher"][r] = self.shards[s][2][entry["teacher"]]
        return out

    def stats(self):
        """{"shards", "windows", "tokens", "bytes", "teachers"} of the complete shards loaded."""
        windows = sum(len(s[1]) for s in self.shards)
        tokens = sum(int(s[1]["seq_len"].sum()) for s in self.shards)
        size = sum((self.dir / f"{s[0]}.bin").stat().st_size for s in self.shards)
        return {"shards": len(self.shards), "windows": windows, "tokens": tokens, "bytes": size,
                "teachers": list(self.teachers)}


class CachedTeacher:
    """A KD client with TeacherPool's interface (submit / result / depth / stats / close) that serves rows from an
    offline cache and the rest from `fallback`, a live TeacherPool or TeacherClient (or None: uncached rows get no
    targets, so the trainer uses the next-token loss alone for them). live_fraction: the share of uncached rows sent to
    the fallback (kd_rows picks them, rotating), for when the live teachers cannot keep up with all of them.

    Results have the cache's k (live results are cut or padded to it: cut_k), so a row's loss does not depend on
    where its targets came from, plus "source" int8 [B] (SOURCE_NONE / SOURCE_CACHE / SOURCE_LIVE) and "teacher"
    int16 [B]: for cached rows an index into reader.teachers, for live rows the fallback's member index, else -1."""

    def __init__(self, reader, fallback=None, live_fraction=1.0, depth=2, threads=2):
        self.reader, self.fallback, self.live_fraction = reader, fallback, float(live_fraction)
        self.depth = max(int(depth), int(getattr(fallback, "depth", 0)))
        self._pool = concurrent.futures.ThreadPoolExecutor(threads, thread_name_prefix="kd-cache")
        self._requests = 0
        self.rows = {"cache": 0, "live": 0, "none": 0}

    def submit(self, ids):
        ids = np.asarray(ids)
        self.reader.maybe_refresh()
        found, where = self.reader.find(ids)
        missing = np.flatnonzero(~found)
        live = np.zeros(0, np.int64)
        if self.fallback is not None and len(missing) and self.live_fraction > 0:
            live = missing[np.sort(kd_rows(len(missing), self.live_fraction, self._requests))]
        self._requests += 1
        hit = np.flatnonzero(found)
        return {"B": len(ids), "T": ids.shape[1], "hit": hit, "live": live,
                "cached": self._pool.submit(self.reader.read, where[hit], ids.shape[1]) if len(hit) else None,
                "ticket": self.fallback.submit(ids[live]) if len(live) else None}

    def result(self, ticket):
        B, T, k = ticket["B"], ticket["T"], self.reader.k
        out = empty_targets(B, T, k)
        out["source"] = np.full(B, SOURCE_NONE, np.int8)
        for rows, value, source in ((ticket["hit"], ticket["cached"], SOURCE_CACHE),
                                    (ticket["live"], ticket["ticket"], SOURCE_LIVE)):
            if value is None:
                continue
            got = value.result() if source == SOURCE_CACHE else cut_k(self.fallback.result(value), k)
            if "teacher" not in got:                       # a single TeacherClient: member 0
                got = dict(got, teacher=np.zeros(len(rows), np.int16))
            for key in ("ids", "logp", "logp_rest", "target_logp", "valid", "teacher"):
                if key in got:
                    out[key][rows] = got[key]
            scored = rows if source == SOURCE_CACHE else rows[got["teacher"] >= 0]
            out["source"][scored] = source
        self.rows["cache"] += len(ticket["hit"])
        self.rows["live"] += int((out["source"] == SOURCE_LIVE).sum())
        self.rows["none"] += int((out["source"] == SOURCE_NONE).sum())
        return out

    def teacher_ce(self, windows):
        """The fallback's teacher CE on eval windows, when it has one (the trainer's stop rule)."""
        if self.fallback is None or not hasattr(self.fallback, "teacher_ce"):
            raise AttributeError("teacher_ce needs a live fallback with teacher_ce; set the KD config's teacher_ce")
        return self.fallback.teacher_ce(windows)

    def stats(self):
        s = {"rows": dict(self.rows), "cache": self.reader.stats()}
        if self.fallback is not None and hasattr(self.fallback, "stats"):
            s["live"] = self.fallback.stats()
        return s

    def close(self):
        self._pool.shutdown(wait=True)
        if self.fallback is not None:
            self.fallback.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---- command line ----

def _addresses(text):
    out = []
    for a in text.split(","):
        host, _, port = a.strip().rpartition(":")
        out.append((host, int(port)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["fill", "status"])
    p.add_argument("--cache", required=True, help="the cache directory (one per stage pool)")
    p.add_argument("--pool", help="fill: the stage pool directory (data/pools.py)")
    p.add_argument("--teachers", help="fill: host:port,host:port,... of teacher servers (BUDGIE2_KD_AUTHKEY)")
    p.add_argument("--first-block", type=int, default=0)
    p.add_argument("--last-block", type=int, default=None)
    p.add_argument("--blocks-per-shard", type=int, default=None, help="default: ~1M tokens per shard")
    p.add_argument("--rows-per-request", type=int, default=8)
    p.add_argument("--stage", default=None, help="fill: cut the windows by this trainer stage's schedule (train_config.STAGES "
                   "name, e.g. 1) instead of pool.json's proposal: the trainer asks for 1,024 / 2,048 / 4,096-token windows "
                   "at the blocks its own step tables reach (Stage.pool_phases); without it a block cached at another length "
                   "than the trainer asks for is never found. Always give it for a real run.")
    p.add_argument("--k", type=int, default=CACHE_K)
    p.add_argument("--depth", type=int, default=3, help="requests in flight per teacher server")
    a = p.parse_args(argv)
    if a.command == "status":
        print(json.dumps(CacheReader(a.cache).stats(), indent=1))
        return
    if not (a.pool and a.teachers):
        p.error("fill needs --pool and --teachers")
    from ..data.reader import StagePool
    pool = StagePool(a.pool)
    pool_json = pathlib.Path(a.pool) / "pool.json"
    source = {"pool": str(pathlib.Path(a.pool).resolve()),
              "pool_json_sha256": hashlib.sha256(pool_json.read_bytes()).hexdigest()}
    if a.stage:
        from ..train.train_config import STAGES
        pool.set_phases(STAGES[a.stage].pool_phases(pool.block))
        source["window_schedule"] = [list(p) for p in pool.phases]
    writer = CacheWriter(a.cache, a.k, source)
    with TeacherPool(_addresses(a.teachers), depth=a.depth, wait_for_teacher=float("inf")) as teachers:
        written = fill(writer, pool, teachers, a.first_block, a.last_block, a.blocks_per_shard, a.rows_per_request,
                       log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    print(f"{len(written)} shards written; {json.dumps(CacheReader(a.cache).stats())}")


if __name__ == "__main__":
    main()
