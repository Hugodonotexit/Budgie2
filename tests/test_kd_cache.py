"""The offline teacher cache (kd/cache.py) on the CPU: the record format, cutting k, filling a cache from a stage-pool
stand-in through a real TeacherServer + TeacherPool, reading it back by content exactly as the live path returns it
(position t = the distribution of token t + 1), resume after a crash, shards held by another writer, partial coverage
with and without live fallback, picking up shards written while reading, and make_client's switch."""

import fcntl
import threading

import numpy as np
import pytest

from budgie2.kd import cache as kc
from budgie2.kd.teacher_server import TeacherPool, TeacherServer, make_client

KEY = b"cache-test"


class FakePool:
    """The StagePool interface kd.cache uses: `blocks` blocks of `block` tokens, windows of 8 tokens in the first
    half and 16 in the second (a length curriculum), deterministic ids from the block, window and position."""

    def __init__(self, blocks=12, block=32, vocab=140_000):
        self.block, self.n, self.vocab = block, blocks, vocab

    def __len__(self):
        return self.n

    def seq_len_at(self, g):
        return 8 if g < self.n // 2 else 16

    def window(self, g, sub, L):
        rng = np.random.default_rng([g, sub, L])
        return rng.integers(0, self.vocab, L).astype(np.uint32), None, 0

    def read(self, first, n_blocks, L, rank=0, world=1):
        """As data/reader.py: rank's contiguous share of the windows of n_blocks blocks."""
        per = self.block // L
        rows = n_blocks * per // world
        return np.stack([self.window(first + r // per, r % per, L)[0] for r in range(rank * rows, (rank + 1) * rows)])


def next_token_teacher(ids, k=40):
    """A stand-in for Teacher.numpy with the live alignment: position t's top entry is token t + 1 (probability
    falling geometrically over k entries, plus a rest), the last position is not valid."""
    ids = np.asarray(ids).astype(np.int64)
    B, T = ids.shape
    nxt = np.roll(ids, -1, 1)
    out_ids = (nxt[..., None] + np.arange(k) * 977) % 140_000
    scale = 0.2 + (ids % 7)[..., None] * 0.05
    logits = np.concatenate([-scale * np.arange(k), -scale[..., :1] * k], -1)
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    valid = np.ones((B, T), bool)
    valid[:, -1] = False
    target = np.where(valid, logp[..., 0], np.nan).astype(np.float32)
    return {"ids": out_ids.astype(np.int32), "logp": logp[..., :k].astype(np.float16),
            "logp_rest": logp[..., k].astype(np.float16), "target_logp": target, "valid": valid}


class Counting:
    """A teacher function that counts the rows it scored."""

    def __init__(self, fn=next_token_teacher):
        self.fn, self.rows = fn, 0

    def __call__(self, ids):
        self.rows += len(ids)
        return self.fn(ids)


@pytest.fixture
def server():
    s = TeacherServer(next_token_teacher, ("127.0.0.1", 0), KEY, name="fake-qwen")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.close()


def test_record_round_trip_is_exact():
    rng = np.random.default_rng(0)
    L, k = 24, 32
    row = {"ids": rng.integers(0, 1 << 24, (L, k)).astype(np.int32),
           "logp": np.sort(rng.normal(-5, 2, (L, k)), -1)[:, ::-1].astype(np.float16),
           "logp_rest": rng.normal(-3, 1, L).astype(np.float16),
           "target_logp": rng.normal(-2, 1, L).astype(np.float32), "valid": rng.random(L) > 0.2}
    row["logp"][3, 20:] = -np.inf                  # fewer than k entries
    row["logp_rest"][4] = -np.inf                  # no rest
    buf = kc.encode(row, k)
    assert len(buf) == kc.record_bytes(L, k) and len(buf) % 8 == 0 and kc.record_bytes(2048, 32) == 2048 * 164
    out = kc.decode(buf, L, k)
    v = row["valid"]
    assert (out["ids"] == row["ids"]).all() and (out["valid"] == v).all()
    np.testing.assert_array_equal(out["logp"], row["logp"])
    np.testing.assert_array_equal(out["logp_rest"][v], row["logp_rest"][v])
    assert (out["logp_rest"][~v] == 0).all()
    np.testing.assert_array_equal(out["target_logp"][v], row["target_logp"][v].astype(np.float16).astype(np.float32))
    assert np.isnan(out["target_logp"][~v]).all()
    with pytest.raises(ValueError):
        kc.encode(dict(row, ids=row["ids"] + (1 << 24)), k)


def test_cut_k_moves_the_extra_mass_into_the_rest():
    out = next_token_teacher(np.arange(20).reshape(2, 10), k=40)
    cut = kc.cut_k(out, 32)
    total = lambda o: np.logaddexp(np.logaddexp.reduce(o["logp"].astype(np.float64), -1), o["logp_rest"].astype(np.float64))
    np.testing.assert_allclose(total(cut), total(out), atol=2e-3)
    assert cut["ids"].shape[-1] == 32 and (cut["ids"] == out["ids"][..., :32]).all()
    pad = kc.cut_k(out, 48)
    assert pad["ids"].shape[-1] == 48 and np.isneginf(pad["logp"][..., 40:]).all()


def fill_cache(tmp_path, pool, teacher, **kw):
    writer = kc.CacheWriter(tmp_path / "cache", k=32, source={"pool": "fake"})
    return writer, kc.fill(writer, pool, teacher, blocks_per_shard=4, rows_per_request=3, **kw)


def test_cache_matches_the_live_path_and_is_aligned(tmp_path, server):
    pool = FakePool()
    with TeacherPool([server.address], KEY, depth=2) as teachers:
        _, written = fill_cache(tmp_path, pool, teachers)
        assert len(written) == 3 and all(s["teachers"] == ["fake-qwen"] and s["missing_rows"] == 0 for s in written)
        reader = kc.CacheReader(tmp_path / "cache")
        assert reader.stats()["windows"] == 6 * 4 + 6 * 2 and reader.stats()["tokens"] == 12 * 32
        for first, L in ((0, 8), (2, 8), (6, 16), (8, 16)):         # as the trainer reads: rank 1 of 2
            ids = pool.read(first, 4, L, rank=1, world=2)
            with kc.CachedTeacher(reader) as client:
                got = client.result(client.submit(ids.astype(np.int64)))
            live = kc.cut_k(teachers.result(teachers.submit(ids)), 32)
            assert (got["source"] == kc.SOURCE_CACHE).all() and (got["teacher"] == 0).all()
            for key in ("ids", "logp", "valid"):
                np.testing.assert_array_equal(got[key], live[key])
            v = live["valid"]
            np.testing.assert_array_equal(got["logp_rest"][v], live["logp_rest"][v])
            np.testing.assert_allclose(got["target_logp"][v], live["target_logp"][v], atol=1e-3)
            # alignment: position t's most likely token is token t + 1 of the row
            assert (got["ids"][:, :-1, 0] == ids[:, 1:]).all() and not got["valid"][:, -1].any()


def test_resume_redoes_only_unfinished_shards(tmp_path):
    pool = FakePool()
    first = Counting()
    writer, written = fill_cache(tmp_path, pool, first, last_block=8)
    assert len(written) == 2 and first.rows == 4 * 4 + (2 * 4 + 2 * 2)
    # a writer killed in shard 2: its partial file is left behind, its lock released
    (tmp_path / "cache" / f"{kc.shard_name(8, 12)}.bin.tmp").write_bytes(b"partial")
    again = Counting()
    _, written = fill_cache(tmp_path, pool, again)
    assert len(written) == 1 and again.rows == 4 * 2
    assert not list((tmp_path / "cache").glob("*.tmp"))
    reader = kc.CacheReader(tmp_path / "cache")
    ids = pool.read(8, 4, 16)
    found, _ = reader.find(ids)
    assert found.all() and kc.CacheReader(tmp_path / "cache").stats()["windows"] == 36


def test_a_shard_held_by_another_writer_is_skipped(tmp_path):
    pool = FakePool()
    (tmp_path / "cache").mkdir()
    with open(tmp_path / "cache" / f"{kc.shard_name(4, 8)}.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        t = Counting()
        _, written = fill_cache(tmp_path, pool, t)
        assert len(written) == 2 and t.rows == 4 * 4 + 4 * 2       # shards 0-4 and 8-12
    _, written = fill_cache(tmp_path, pool, Counting())        # the other writer died: now this one does it
    assert len(written) == 1


def test_another_pool_is_refused(tmp_path):
    kc.CacheWriter(tmp_path / "c", k=32, source={"pool": "a"})
    with pytest.raises(ValueError):
        kc.CacheWriter(tmp_path / "c", k=32, source={"pool": "b"})
    with pytest.raises(ValueError):
        kc.CacheWriter(tmp_path / "c", k=16, source={"pool": "a"})


def test_partial_coverage_falls_back_to_live_or_to_no_targets(tmp_path, server):
    pool = FakePool()
    fill_cache(tmp_path, pool, Counting(), last_block=4)      # blocks 0-3 cached, 4-7 not
    reader = kc.CacheReader(tmp_path / "cache")
    ids = np.concatenate([pool.read(2, 2, 8), pool.read(4, 2, 8)])      # 8 cached rows, then 8 uncached
    ids[3, 5] += 1                                                       # one cached window changed: not found
    cached = np.r_[np.ones(8, bool), np.zeros(8, bool)]
    cached[3] = False
    with kc.CachedTeacher(reader) as client:
        got = client.result(client.submit(ids))
    assert ((got["source"] == kc.SOURCE_CACHE) == cached).all() and not got["valid"][~cached].any()
    assert (got["teacher"][~cached] == -1).all() and client.rows == {"cache": 8 - 1, "live": 0, "none": 9}
    live = kc.cut_k(next_token_teacher(ids), 32)
    with kc.CachedTeacher(reader, TeacherPool([server.address], KEY)) as client:
        got = client.result(client.submit(ids))
        assert ((got["source"] == kc.SOURCE_LIVE) == ~cached).all() and (got["teacher"][~cached] == 0).all()
        for key in ("ids", "logp", "valid"):
            np.testing.assert_array_equal(got[key], live[key])
    with kc.CachedTeacher(reader, TeacherPool([server.address], KEY), live_fraction=0.5) as client:
        sources = [client.result(client.submit(ids))["source"] for _ in range(2)]
    for s in sources:                                   # half of the 9 uncached rows (ceil), rotating
        assert (s == kc.SOURCE_LIVE).sum() == 5 and (s[cached] == kc.SOURCE_CACHE).all()
    assert ((sources[0] == kc.SOURCE_LIVE) | (sources[1] == kc.SOURCE_LIVE)).sum() == 9


def test_reader_picks_up_shards_written_later(tmp_path):
    pool = FakePool()
    fill_cache(tmp_path, pool, Counting(), last_block=4)
    reader = kc.CacheReader(tmp_path / "cache", refresh_seconds=0)
    ids = pool.read(4, 2, 8)
    with kc.CachedTeacher(reader) as client:
        assert (client.result(client.submit(ids))["source"] == kc.SOURCE_NONE).all()
        fill_cache(tmp_path, pool, Counting(), first_block=4, last_block=8)
        assert (client.result(client.submit(ids))["source"] == kc.SOURCE_CACHE).all()


def test_make_client_switches_between_live_and_cache(tmp_path, server, monkeypatch):
    class Cfg:
        addresses = (f"127.0.0.1:{server.address[1]}",)
    monkeypatch.setenv("BUDGIE2_KD_AUTHKEY", KEY.decode())
    monkeypatch.delenv(kc_env := "BUDGIE2_KD_CACHE", raising=False)
    live = make_client(Cfg())
    assert isinstance(live, TeacherPool)
    live.close()
    fill_cache(tmp_path, FakePool(), Counting(), last_block=4)
    monkeypatch.setenv(kc_env, str(tmp_path / "cache"))
    with make_client(Cfg()) as client:
        assert isinstance(client, kc.CachedTeacher) and isinstance(client.fallback, TeacherPool)
    monkeypatch.setenv("BUDGIE2_KD_CACHE_FALLBACK", "none")
    with make_client(Cfg()) as client:
        assert client.fallback is None


def test_stop_rule_teacher_ce_through_a_cached_client_with_a_pool_fallback(tmp_path, server):
    """The trainer's stop rule asks distill.teacher_ce(client, eval windows): CachedTeacher has a teacher_ce method that used
    to raise AttributeError when its fallback is a TeacherPool (which has none), crashing rank 0 inside the first eval while
    the other ranks waited in a broadcast. The eval windows are not in the cache, so they go to the live pool and the CE is
    the mean target_logp, as without a cache; with no fallback at all it is NaN (the stop rule is off), not an error."""
    from budgie2.train import distill
    pool = FakePool()
    fill_cache(tmp_path, pool, Counting(), last_block=4)
    reader = kc.CacheReader(tmp_path / "cache")
    windows = pool.read(6, 2, 8)                                    # not cached
    live = next_token_teacher(windows)
    want = -float(live["target_logp"][live["valid"]].astype(np.float64).mean())
    with kc.CachedTeacher(reader, TeacherPool([server.address], KEY)) as client:
        assert distill.teacher_ce(client, windows, batch=2) == pytest.approx(want, rel=1e-3)
    with kc.CachedTeacher(reader) as client:
        assert np.isnan(distill.teacher_ce(client, windows, batch=2))
