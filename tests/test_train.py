"""CPU tests of the trainer (train/) on the tiny model: optimizer (Muon, stochastic rounding, ZeRO-1 sharding), data
sampler (determinism, document masking, SFT masks, length switches, pools), depth growth, stochastic depth, KD, the
weight EMA, checkpoint averaging, and whole runs: a step lowers the loss, and a resumed run equals the uninterrupted
one bit for bit across a growth, a length change, stochastic depth and distillation."""

import dataclasses
import json
import os
import shutil
import types

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from budgie2 import Budgie2Config, Budgie2ForCausalLM
from budgie2.train import data, distill, drop_path, growth, hooks, muon, optim, synthetic, train
from budgie2.train.average import average_last, export_ema
from budgie2.train.checkpointing import checkpoint_dirs
from budgie2.train.train_config import STAGES, load_config, piecewise, step_table, wsd


@pytest.fixture(autouse=True)
def few_threads():
    """A handful of threads: the tiny model's ops are too small for more, and on a loaded host many threads are 40x
    slower (measured), not faster."""
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("data"))
    synthetic.write_shards(root, {"web": (2, 40_000, False), "sft": (1, 20_000, True)})
    return root


def tiny(blocks=2, seed=0, **kw):
    torch.manual_seed(seed)
    base = dict(synthetic.TINY_MODEL, **kw)
    return Budgie2ForCausalLM(Budgie2Config(**growth.model_kwargs(base, blocks))), base


# ---------------------------------------------------------------------------------------------------- schedules
def test_schedules():
    assert piecewise(((0, 0.0), (10, 1.0)), 5) == 0.5 and piecewise(((0, 0.0), (10, 1.0)), 20) == 1.0
    assert step_table(((0, 4), (6, 7), (14, 10)), 5) == 4 and step_table(((0, 4), (6, 7), (14, 10)), 14) == 10
    lr = wsd(1e-3, 100, 1000, decay_fraction=0.1)
    assert piecewise(lr, 50) == 5e-4 and piecewise(lr, 500) == 1e-3 and piecewise(lr, 1000) == pytest.approx(1e-4)
    st = STAGES["1"]
    assert st.seq_len_at(0) == 1024 and st.seq_len_at(10 ** 9) == 1024
    assert st.blocks_at(0, 10) == 1 and st.blocks_at(15_749, 10) == 1 and st.blocks_at(st.steps - 1, 10) == 2
    for s in st.change_points():                 # every shape splits into whole rows on 3 ranks
        assert st.tokens_at(s) % (st.seq_len_at(s) * 3) == 0


def test_growth_rewarm_is_one_linear_ramp():
    """Stage 1 has no freeze after a growth: the LR re-warm over growth_warmup_steps must be ONE linear ramp (a loop over
    (growth step, end of the freeze) that matched twice squared it)."""
    st = STAGES["1"]
    assert st.growth_freeze_steps == 0 and st.growth_warmup_steps == 200
    t = types.SimpleNamespace(stage=st, last_growth=(8000, 4))
    peak = piecewise(st.lr, 8100)
    assert train.Trainer.lr_at(t, 8099) == pytest.approx(peak * 100 / 200)
    assert train.Trainer.lr_at(t, 8000) == pytest.approx(piecewise(st.lr, 8000) / 200)
    assert train.Trainer.lr_at(t, 8199) == pytest.approx(piecewise(st.lr, 8199)) and train.Trainer.lr_at(t, 8200) == piecewise(st.lr, 8200)
    frozen = dataclasses.replace(st, growth_freeze_steps=300)         # with a freeze: a second ramp after it
    t = types.SimpleNamespace(stage=frozen, last_growth=(8000, 4))
    assert train.Trainer.lr_at(t, 8299) == pytest.approx(piecewise(st.lr, 8299))
    assert train.Trainer.lr_at(t, 8300) == pytest.approx(piecewise(st.lr, 8300) / 200)


def test_checkpointed_and_offloaded_layers():
    assert train.checkpointed_layers(10, 0.0) == [] and train.checkpointed_layers(10, 1.0) == list(range(10))
    half = train.checkpointed_layers(10, 0.5)
    assert len(half) == 5 and half == [1, 3, 5, 7, 9]
    off = hooks.offload_layers(10, half, 1.0)
    assert off == [0, 2, 4, 6, 8] and hooks.offload_layers(10, half, 0.0) == []


def test_load_config_overrides():
    cfg = load_config("1", {"stage.kd.enabled": True, "stage.phases": [[5, 64]], "micro_tokens": 128})
    assert cfg.stage.kd.enabled and cfg.stage.phases[0].seq_len == 64 and cfg.micro_tokens == 128
    assert not STAGES["1"].kd.enabled                     # the table itself is untouched
    with pytest.raises(KeyError):
        load_config("1", {"no_such_field": 1})


# ---------------------------------------------------------------------------------------------------- optimizer
def test_newton_schulz_orthogonalizes():
    torch.manual_seed(0)
    c = torch.randn(3, 48, 80)
    u = muon.newton_schulz(c, 5, torch.float32)
    sv = torch.linalg.svdvals(u)
    assert u.shape == c.shape and sv.min() > 0.5 and sv.max() < 1.3       # the quintic's band around 1
    tall = muon.newton_schulz(c.mT, 5, torch.float32)
    torch.testing.assert_close(tall, u.mT, atol=1e-5, rtol=1e-5)
    assert muon.update_scale((1600, 1280), "rms", 0.2) == pytest.approx(0.2 * 40)
    assert muon.update_scale((1600, 800), "shape", 0.2) == pytest.approx(2 ** 0.5)


def test_stochastic_rounding_is_unbiased():
    x = torch.full((200_000,), 1.0 + 2.0 ** -13)          # a quarter of fp16's spacing above 1.0
    dst = torch.empty(200_000, dtype=torch.float16)
    optim.stochastic_round_(dst, x, torch.Generator().manual_seed(0))
    assert set(dst.float().unique().tolist()) == {1.0, 1.0 + 2.0 ** -10}
    assert dst.float().mean().item() == pytest.approx(1.0 + 2.0 ** -13, abs=2e-6)
    y = torch.tensor([-3.0001, 0.0, 7e-8, 65504.0 * 2])                       # negative, zero, subnormal, beyond range
    out = torch.empty(4, dtype=torch.float16)
    optim.stochastic_round_(out, y, torch.Generator().manual_seed(1))
    assert out[1] == 0 and out[3] == 65504 and abs(float(out[0]) + 3.0001) < 2e-3


def test_parameter_groups():
    model, _ = tiny()
    groups = {n: g for n, _, g in optim.route(model)}
    assert groups["head.cluster_vectors"] == "embed"
    assert all(g == "embed" for n, g in groups.items() if n.startswith("model.embed.adaptive."))
    assert all(g == "engram_tables" for n, g in groups.items() if ".engram.tables." in n)
    assert any(g == "indexer" for g in groups.values()) and any(g == "kda_gates" for g in groups.values())
    for n, p in model.named_parameters():
        if groups[n] == "muon":                                            # only matrices with both sides >= 32
            assert p.dim() == 2 and min(p.shape) >= optim.MUON_MIN_DIM
    assert any(g == "muon" for g in groups.values())


def _cfg(tmp, **kw):
    return load_config("smoke", synthetic.tiny_overrides(str(tmp), str(tmp), **kw))


def test_normuon_direction_norm_and_row_normalisation():
    """NorMuon's update has the orthogonalized update's norm (so one LR serves both), and with beta2 = 0 (v = this
    step's mean_cols(O^2)) every row of it has the same RMS: the neuron-wise normalisation."""
    torch.manual_seed(0)
    c = torch.randn(3, 24, 40) * torch.rand(3, 24, 1) * 5          # rows of very different sizes
    O = muon.newton_schulz(c, 5, torch.float32)
    assert (O.pow(2).mean(-1).sqrt().amax(-1) / O.pow(2).mean(-1).sqrt().amin(-1)).min() > 1.1      # Muon's rows are uneven
    v = torch.zeros(3, 24)
    Oh = muon.normuon_direction(O, v, beta2=0.0, eps=0.0)
    torch.testing.assert_close(Oh.norm(dim=(-2, -1)), O.norm(dim=(-2, -1)))
    rms = Oh.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, rms[..., :1].expand_as(rms))
    torch.testing.assert_close(v, O.pow(2).mean(-1))                # updated in place
    # with the default beta2 the second moment averages over steps and the norm still matches
    v = torch.zeros(3, 24)
    for k in range(3):
        O2 = muon.newton_schulz(c + torch.randn_like(c), 5, torch.float32)
        Oh = muon.normuon_direction(O2, v, 0.95, 1e-8)
        torch.testing.assert_close(Oh.norm(dim=(-2, -1)), O2.norm(dim=(-2, -1)))


def test_normuon_optimizer_step_has_muons_norm(monkeypatch):
    """Through the trainer's optimizer: the same gradients give NorMuon and Muon updates of the same Frobenius norm per
    matrix (no weight decay), different directions, and a per-row state."""
    monkeypatch.setitem(__import__("budgie2.train.train_config", fromlist=["GROUPS"]).GROUPS["muon"], "weight_decay", 0.0)
    deltas = {}
    for name in ("muon", "normuon"):
        model, _ = tiny(seed=3)
        cfg = load_config("smoke", {"model_config": synthetic.TINY_MODEL, "optimizer": name})
        opt = optim.Optimizer(model, cfg)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        ids = torch.from_numpy(synthetic.documents(np.random.default_rng(1), 2 * 48, 300, 1).reshape(2, 48))
        loss, _ = train.forward_loss(model, ids, ids, None, 0.0)
        loss.backward()
        opt.step(1e-2, 1.0, {n for n, p in model.named_parameters() if p.grad is not None})
        deltas[name] = {n: (p.detach() - before[n]) for n, p in model.named_parameters()}
        if name == "normuon":
            rows = {n: st["nv"]["v"].shape for n, st in opt.state.items() if "nv" in st}
            assert rows and all(shape == (dict(model.named_parameters())[n].shape[0],) for n, shape in rows.items())
        else:
            assert not any("nv" in st for st in opt.state.values())
    matrices = [n for n, _, g in optim.route(model) if g == "muon"]
    assert matrices
    for n in matrices:
        a, b = deltas["muon"][n].norm(), deltas["normuon"][n].norm()
        assert a > 0 and abs(a - b) / a < 1e-4, n
        assert not torch.allclose(deltas["muon"][n], deltas["normuon"][n])


def test_one_step_lowers_the_loss(tmp_path):
    cfg = _cfg(tmp_path)
    model, _ = tiny()
    opt = optim.Optimizer(model, cfg)
    ids = torch.from_numpy(synthetic.documents(np.random.default_rng(0), 4 * 64, 300, 1).reshape(4, 64))
    losses = []
    for _ in range(3):
        for p in model.parameters():
            p.grad = None
        loss, _ = train.forward_loss(model, ids, ids, None, 0.0)
        loss.backward()
        losses.append(loss.item())
        _, _, coef = optim.grad_stats([p for p in model.parameters() if p.grad is not None], 1.0, 1.0)
        opt.step(3e-3, coef, {n for n, p in model.named_parameters() if p.grad is not None})
    assert losses[1] < losses[0] and losses[2] < losses[1]


# optimizer state formats (opt_state.py) the sharded and resume tests run over: today's default, and the new ones
STATE_CFGS = {"default": {}, "q8-f32": {"muon_state_dtype": "int8"},
              "q8-f16r": {"muon_state_dtype": "int8", "adam_state_dtype": "float16_row"},
              "f16t-f16r": {"adam_state_dtype": "float16_row"}}


def _sharded_worker(rank, world, port, out, optimizer, state_cfg):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        cfg = load_config("smoke", {"model_config": synthetic.TINY_MODEL, "optimizer": optimizer, **STATE_CFGS[state_cfg]})
        results, owned = [], 0
        for w, shard in ((world, True), (1, False)):
            cfg.shard_optimizer = shard
            model, _ = tiny()
            opt = optim.Optimizer(model, cfg, rank if shard else 0, w)
            owned = owned or len(opt.owned())
            ids = torch.from_numpy(synthetic.documents(np.random.default_rng(1), 2 * 48, 300, 1).reshape(2, 48))
            for _ in range(2):
                for p in model.parameters():
                    p.grad = None
                loss, _ = train.forward_loss(model, ids, ids, None, 0.0)
                loss.backward()
                opt.step(1e-3, 1.0, {n for n, p in model.named_parameters() if p.grad is not None})
            results.append({n: p.detach().clone() for n, p in model.named_parameters()})
        same = all(torch.equal(results[0][n], results[1][n]) for n in results[0])
        if rank == 0:
            torch.save({"same": same, "owned": owned}, out)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("state_cfg", list(STATE_CFGS))
@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_sharded_step_equals_unsharded(tmp_path, optimizer, state_cfg):
    """ZeRO-1 over 2 gloo ranks: each rank steps its own parameters and broadcasts them; the weights equal those of
    one process stepping everything, bit for bit (the stochastic rounding is seeded per parameter, not per rank)."""
    if torch.cuda.is_initialized():
        # fork()ing after CUDA was initialised in this process (an earlier GPU test of the same session) aborts the
        # children: run the test again in a fresh interpreter that cannot see a GPU (the ranks are gloo / CPU anyway).
        import subprocess, sys
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            f"{__file__}::test_sharded_step_equals_unsharded[{optimizer}-{state_cfg}]"],
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        return
    out = str(tmp_path / "r.pt")
    # fork: the children inherit the `budgie2` package that conftest.py loaded (spawn would have to import it anew)
    port = 29000 + os.getpid() % 1000 + (optimizer == 'normuon') + 2 * list(STATE_CFGS).index(state_cfg)
    mp.start_processes(_sharded_worker, args=(2, port, out, optimizer, state_cfg), nprocs=2, start_method="fork")
    r = torch.load(out)
    assert r["same"] and 0 < r["owned"] < len(optim.route(tiny()[0]))


def _window_worker(rank, world, port, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        sums = {"loss": 2.0, "ce": 2.0} if rank else {"loss": 4.0, "ce": 2.0, "kd": 1.0, "kd_kl": 0.5, "kd_cover": 1.0}
        got = train.reduce_window({"n": 1, "sums": sums}, rank, True, "cpu")
        torch.save(got, f"{out}.{rank}")
    finally:
        dist.destroy_process_group()


def test_the_window_reduction_survives_a_rank_without_teacher_scores(tmp_path):
    """One rank with KD keys and one without (its teachers scored nothing): the collective still matches."""
    if torch.cuda.is_initialized():
        pytest.skip("fork after CUDA initialisation")
    out = str(tmp_path / "w")
    mp.start_processes(_window_worker, args=(2, 27000 + os.getpid() % 1000, out), nprocs=2, start_method="fork")
    a, b = torch.load(f"{out}.0"), torch.load(f"{out}.1")
    assert a == b == ({"ce": 2.0, "kd": 0.5, "kd_cover": 0.5, "kd_kl": 0.25, "loss": 3.0}, 1)


# ---------------------------------------------------------------------------------------------------- data
def _sampler(root, shape=(4, 64), rank=0, mix=None, doc_mask=r"^sft", pool_dir=None, world=1):
    mix = mix or [(0.0, {"web": 0.5, "sft": 0.5})]
    shape_at = shape if callable(shape) else (lambda s: shape)
    return data.TokenSampler(root, mix, synthetic.TINY_BOS, shape_at, 100, rank, world, 0.01, 7, 0, doc_mask, pool_dir,
                             log=lambda *a: None)


def test_sampler_deterministic_and_rank_dependent(shards):
    a, b = _sampler(shards).batch(5), _sampler(shards).batch(5)
    assert np.array_equal(a.ids, b.ids) and np.array_equal(a.labels, b.labels)
    assert not np.array_equal(a.ids, _sampler(shards, rank=1).batch(5).ids)
    assert not np.array_equal(a.ids, _sampler(shards).batch(6).ids)


def test_sampler_document_and_loss_masks(shards):
    b = _sampler(shards, shape=(16, 128)).batch(0)
    names, masked = ["sft", "web"], 0
    for i, k in enumerate(b.categories):
        if names[k] == "sft":
            assert b.document_starts[i, 0] and np.array_equal(b.document_starts[i, 1:], b.ids[i, 1:] == synthetic.TINY_BOS)
            keep = b.labels[i] != data.IGNORE
            assert np.array_equal(b.labels[i][keep], b.ids[i][keep])
            masked += int((~keep).sum())                                 # the masked half of the SFT documents
        else:
            assert not b.document_starts[i].any() and np.array_equal(b.labels[i], b.ids[i])
    assert masked > 0
    ids, labels, starts = b.micro(0, 16, "cpu")
    assert ids.shape == (16, 128) and starts is not None


def test_sampler_length_switch_and_holdout(shards):
    s = _sampler(shards, shape=lambda step: (4, 32) if step < 3 else (2, 64))
    assert s.batch(2).ids.shape == (4, 32) and s.batch(3).ids.shape == (2, 64)
    w, names = data.holdout_windows(shards, ["web", "sft"], 4, 64, 0.01, seed=0)
    assert w.shape == (4, 64) and names == ["web", "sft"]


class FakePool:
    """A stand-in for the data component's block StagePool (data/reader.py): block g = tokens g * B ... (g + 1) * B - 1
    of a counting stream (so every token says where it came from), category rows[g]; every block of category 1 has a
    loss mask (alternating 0 / 1 by block). read() cuts the blocks into windows and gives rank r its contiguous share,
    as the real reader does."""

    def __init__(self, block=128, blocks=40):
        self.block, self.names = block, ["web", "fim:sft"]
        self.rows = np.arange(blocks) % 3 == 2

    def __len__(self):
        return len(self.rows)

    def read(self, first_block, n_blocks, seq_len, rank=0, world=1):
        per = self.block // seq_len
        rows = n_blocks * per // world
        ids = np.empty((rows, seq_len), np.uint32)
        mask = np.ones((rows, seq_len), np.uint8)
        cats = np.empty(rows, np.int64)
        for k in range(rows):
            r = rank * rows + k
            g, sub = first_block + r // per, r % per
            lo = g * self.block + sub * seq_len
            ids[k] = np.arange(lo, lo + seq_len) % 250 + 3
            cats[k] = int(self.rows[g])
            if self.rows[g]:
                mask[k] = g % 2
        return ids, mask, cats


def test_stage_pool_rows_follow_the_stream(shards):
    """Rows of 32, 64 and 128 tokens from a pool of 128-token blocks read the pool's stream in order, split over ranks
    without gaps or overlaps; the position comes from the step alone, and a resume anchor continues it."""
    shape = lambda step: (4, 32) if step < 2 else (2, 64) if step < 4 else (1, 128)
    world, got = 2, {}
    for r in range(world):
        s = _sampler(shards, shape=shape, rank=r, world=world, doc_mask=r"^sft", pool_dir=FakePool())
        got[r] = [s.batch(i) for i in range(6)]
    stream = []
    for i in range(6):
        for r in range(world):
            stream.append(got[r][i].ids.reshape(-1))
    stream = np.concatenate(stream)
    assert np.array_equal(stream, np.arange(len(stream)) % 250 + 3)
    sft_rows = [(b, i) for r in got for b in got[r] for i in range(len(b.categories)) if b.categories[i] == 1]
    assert sft_rows and all(b.document_starts[i, 0] for b, i in sft_rows)          # document masking by category
    assert any((b.labels[i] == data.IGNORE).any() for b, i in sft_rows)            # the pool's loss mask is applied
    web = [(b, i) for r in got for b in got[r] for i in range(len(b.categories)) if b.categories[i] == 0]
    assert web and not any(b.document_starts[i].any() for b, i in web)
    s = _sampler(shards, shape=shape, world=world, pool_dir=FakePool())
    state = s.state_dict(3)
    s2 = _sampler(shards, shape=shape, world=world, pool_dir=FakePool())
    s2.load_state_dict(state)
    assert np.array_equal(s2.batch(5).ids, got[0][5].ids)
    with pytest.raises(ValueError, match="whole"):                      # a step must read whole blocks
        _sampler(shards, shape=lambda step: (3, 32), world=world, pool_dir=FakePool()).batch(0)


def test_stage_one_pool_schedule_and_demand():
    """Stage 1 (Budgie 1's: 3.0B tokens at 1,024) in the units of the data component's pool (4,096-token blocks): every step
    reads whole blocks, the stage fits the pool of data/stages.py, the growth to 2 blocks is midway by tokens."""
    from budgie2.data import stages
    st = STAGES["1"]
    assert st.total_tokens() == 2_999_943_168 and st.total_tokens() % 4096 == 0
    assert st.pool_phases(4096) == [(0, 732_408, 1024)] and st.pool_phases(1024)[0][1] == 2_929_632
    assert st.total_tokens() // 4096 <= stages.num_blocks("1")
    before = sum(st.tokens_at(s) for s in range(15_750))
    assert abs(before / st.total_tokens() - 0.5) < 1e-3
    with pytest.raises(ValueError, match="multiple"):
        st.pool_phases(5000)


class SchedulePool(FakePool):
    """FakePool plus what check_pool needs of a real StagePool: a window schedule and category blocks."""

    def __init__(self, block=128, blocks=40, phases=((0, 40, 32),)):
        super().__init__(block, blocks)
        self.phases, self.blocks = [tuple(p) for p in phases], np.arange(blocks) % 2

    def set_phases(self, phases):
        self.phases = [tuple(p) for p in phases]


def test_check_pool_replaces_the_pool_schedule_and_refuses_a_stage_that_runs_past_it():
    import dataclasses
    from budgie2.train.train_config import Phase, Stage
    st = Stage(name="t", phases=(Phase(3, 32), Phase(2, 64)), tokens_per_step=256, mix=((0.0, {"a": 1.0}),), lr=((0, 1e-3),),
               batch_ramp=((0, 128), (2, 256)))
    # steps 0-1 read 128 tokens, 2-4 read 256: the 3 steps at 32 read 128 + 128 + 256 = 4 blocks, the 2 at 64 read 512 = 4 more
    assert st.total_tokens() == 128 * 2 + 256 * 3 and st.pool_phases(128) == [(0, 4, 32), (4, 8, 64)]
    messages = []
    pool = SchedulePool(blocks=40, phases=((0, 20, 16), (20, 40, 128)))
    data.check_pool(pool, st, 2, messages.append)
    assert pool.phases == [(0, 4, 32), (4, 8, 64)] and "pool.json proposes" in messages[0]
    assert "blocks 0-8 of the pool's 40" in messages[0]
    with pytest.raises(ValueError, match="past its pool"):
        data.check_pool(SchedulePool(blocks=7), st, 2, messages.append)
    with pytest.raises(ValueError, match="whole blocks|do not fit"):
        data.check_pool(SchedulePool(), dataclasses.replace(st, tokens_per_step=100, batch_ramp=()), 2, messages.append)


# ---------------------------------------------------------------------------------------------------- growth
def test_growth_model_kwargs_follow_depth():
    base = dict(synthetic.TINY_MODEL, num_blocks=3, engram_layers=[0, 6, 23])
    k1, k3 = growth.model_kwargs(base, 1), growth.model_kwargs(base, 3)
    assert k1["engram_layers"] == [0, 6] and k3["engram_layers"] == [0, 6, 23]
    assert all(r < 10 for r in k1["kv_share"]) and k1["kda_half_life_layers"] == k3["kda_half_life_layers"]
    m1, m3 = (Budgie2ForCausalLM(Budgie2Config(**k)) for k in (k1, k3))
    from budgie2.kda import kda_half_lives
    assert kda_half_lives(m1.config, 2) == kda_half_lives(m3.config, 2)         # half-lives unchanged by depth
    assert growth.source_block(1, 1, 2) == 0 and [growth.source_block(b, 4, 7) for b in (4, 5, 6)] == [0, 1, 2]
    assert [growth.source_block(b, 7, 10) for b in (7, 8, 9)] == [3, 4, 5]


def test_stack_zero_growth_preserves_the_function():
    model, base = tiny(blocks=1, num_blocks=3, engram_layers=[0, 6, 23])
    ids = torch.from_numpy(synthetic.documents(np.random.default_rng(2), 2 * 48, 300, 1).reshape(2, 48))
    hidden = lambda m: m.model(input_ids=ids).last_hidden_state      # (the loss would add the new CSA's indexer KL)
    before = hidden(model)
    for blocks in (2, 3):                                             # 1 -> 2 (even) -> 3 blocks (odd: an unread owner)
        model, sources, fresh = growth.grow(model, blocks, base, "stack_zero", seed=blocks)
        torch.testing.assert_close(hidden(model), before, atol=1e-5, rtol=1e-5)
    stacked, _, _ = growth.grow(tiny(blocks=1, num_blocks=3, engram_layers=[0, 6, 23])[0], 2, base, "stack")
    assert not torch.allclose(hidden(stacked), before, atol=1e-3)     # plain stacking changes it
    w_old = stacked.state_dict()["model.layers.0.mixer.o_proj.weight"]
    assert torch.equal(stacked.state_dict()["model.layers.10.mixer.o_proj.weight"], w_old)
    assert stacked.model.embed.adaptive.rank_of.equal(model.model.embed.adaptive.rank_of)


def test_new_block_regex():
    model, base = tiny(blocks=2, num_blocks=3, engram_layers=[0, 6, 23])
    import re
    rx = re.compile(growth.new_block_regex(model.config, 1))
    names = [n for n, _ in model.named_parameters() if rx.search(n)]
    assert names and all(n.startswith("model.layers.1") for n in names)


# ---------------------------------------------------------------------------------------------------- stochastic depth
def test_drop_mask_same_everywhere_and_protects_kv_owners():
    a = drop_path.drop_mask(77, 5, 20, 0.5, protected=[9])
    assert a == drop_path.drop_mask(77, 5, 20, 0.5, protected=[9]) and 9 not in a[0]
    assert drop_path.drop_mask(77, 5, 20, 0.0)[0] == []
    hits = np.zeros(20)
    for s in range(400):
        for i in drop_path.drop_mask(77, s, 20, 0.4)[0]:
            hits[i] += 1
    assert hits[:5].mean() < hits[-5:].mean()                         # deeper layers dropped more often


def test_skipped_layer_gets_no_gradient():
    model, _ = tiny()
    dp = drop_path.DropPath(model)
    skip = [i for i in range(len(model.model.layers)) if i not in dp.protected][:2]
    dp.set(skip, [1.0] * len(model.model.layers))
    ids = torch.randint(3, 300, (2, 32))
    model(input_ids=ids, labels=ids).loss.backward()
    for i, layer in enumerate(model.model.layers):
        got = [p.grad is not None for p in layer.parameters()]
        assert (not any(got)) if i in skip else any(got)
    model.eval()                                                         # never at eval: every layer runs
    model.zero_grad(set_to_none=True)
    model(input_ids=ids, labels=ids).loss.backward()
    assert all(any(p.grad is not None for p in layer.parameters()) for layer in model.model.layers)
    dp.remove()
    assert not any(type(layer).__name__.startswith("Droppable") for layer in model.model.layers)


# ---------------------------------------------------------------------------------------------------- distillation
def test_kd_targets_and_loss():
    model, _ = tiny()
    ids = np.random.default_rng(0).integers(3, 300, (2, 16))
    stub = distill.StubClient(k=4, vocab_size=300)
    kd = distill.unpack(distill.request(stub, ids).result())
    labels = torch.from_numpy(ids)
    t = distill.targets_for(kd, slice(0, 2), labels, "cpu")
    assert t[0].shape == (2 * 15, 4) and torch.equal(t[0][:, 0], labels[:, 1:].reshape(-1))   # aligned with t + 1
    hidden = model.model(input_ids=labels).last_hidden_state
    kd_ce, ent = distill.kd_loss(model.head, hidden[:, :-1].reshape(-1, 32), model.model.embed.adaptive, *t)
    assert kd_ce.item() > ent.item() > 0                                 # cross-entropy >= the teacher's entropy
    kd_ce.backward()
    loss, parts = train.forward_loss(model, labels, labels, None, 0.5, t)
    assert {"ce", "kd", "kd_kl", "loss"} <= set(parts)


def test_kd_rows_without_teacher_keep_their_next_token_loss():
    """request(fraction) sends a rotating subset of rows and returns the rest with valid False; forward_loss then
    trains those positions on the plain NLL at every alpha (also at alpha 1), exactly as the model's own
    _distill_loss does, and the plain loss when no position was scored."""
    model, _ = tiny()
    ids = np.random.default_rng(1).integers(3, 300, (4, 16))
    stub = distill.StubClient(k=4, vocab_size=300)
    got = [distill.unpack(distill.request(stub, ids, 0.5, step).result())[3].any(1) for step in range(3)]
    assert [g.tolist() for g in got] == [[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0]]
    labels = torch.from_numpy(ids)
    kd = distill.unpack(distill.request(stub, ids, 0.5, 0).result())
    t = distill.targets_for(kd, slice(0, 4), labels, "cpu")
    table = model.model.embed.adaptive
    for alpha in (0.5, 1.0):
        model.zero_grad()
        loss, parts = train.forward_loss(model, labels, labels, None, alpha, t)
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad()
        hidden = model.model(input_ids=labels).last_hidden_state
        kd_dict = {"ids": torch.from_numpy(kd[0]), "logp": torch.from_numpy(kd[1]), "logp_rest": torch.from_numpy(kd[2]),
                   "valid": torch.from_numpy(kd[3])}
        ref = model._distill_loss(hidden, labels, table, kd_dict, alpha)
        ref.backward()
        mine = loss.item() - model.config.indexer_loss_weight * parts.get("indexer", torch.zeros(())).item()
        assert abs(mine - ref.item()) < 1e-5 * max(1.0, abs(ref.item())), (alpha, mine, ref.item())
        assert grads["model.embed.adaptive.tok.0.weight"].abs().sum() > 0
        assert parts["kd_cover"].item() == pytest.approx(0.5)
    none = distill.targets_for(distill.unpack(distill._no_targets(4, 16, 4)), slice(0, 4), labels, "cpu")
    plain, _ = train.forward_loss(model, labels, labels, None, 0.0)
    unscored, _ = train.forward_loss(model, labels, labels, None, 1.0, none)
    assert abs(plain.item() - unscored.item()) < 1e-6


def test_teacher_ce_from_a_pool_result():
    """The stop rule's teacher CE for a client without teacher_ce(): the mean -target_logp over valid positions."""
    class Pool:                                  # submit / result, like kd.teacher_server.TeacherPool
        def submit(self, ids):
            B, T = ids.shape
            return {"target_logp": np.full((B, T), -2.0, np.float32), "valid": np.arange(T)[None].repeat(B, 0) < T - 1,
                    "ids": np.zeros((B, T, 1)), "logp": np.zeros((B, T, 1)), "logp_rest": np.zeros((B, T))}

        def result(self, ticket):
            return ticket
    assert distill.teacher_ce(Pool(), np.zeros((6, 8), np.int64), batch=4) == pytest.approx(2.0)
    assert distill.teacher_ce(distill.StubClient(), np.zeros((2, 8), np.int64)) == pytest.approx(-np.log(0.7))


def test_recompute_plan_fits_and_prefers_cheap_kinds():
    """train/recompute.plan: the estimated peak of the chosen (micro-batch, kinds) fits the budget; a roomy budget
    recomputes nothing at the largest micro-batch, a tight one recomputes KDA first (the most memory per microsecond of
    recompute) and only then the dearer kinds; impossible budgets raise."""
    from budgie2.train import recompute as rc
    G = 2.0 ** 30
    pattern = ["KDA", "SWD", "KDA", "HCA", "KDA", "SWA", "KDA", "CSA", "KDA", "MQA"]
    layers = pattern * 4
    roomy = rc.plan(layers, 8, 1024, 2 * G, 200 * G)
    assert roomy.kinds == () and roomy.micro_rows == 8
    for budget in (9, 12, 14.6):
        p = rc.plan(layers, 16, 1024, 3.9 * G, budget * G)
        assert p.peak_gib <= budget and 16 % p.micro_rows == 0
        assert p.kinds == tuple(rc.ORDER[:len(p.kinds)])             # always a prefix of the cheapest-first order
        assert rc.estimate_peak(layers, p.kinds, p.micro_rows * 1024, 3.9 * G) / G == pytest.approx(p.peak_gib)
    tight = rc.plan(layers, 4, 4096, 9.8 * G, 14.0 * G)
    assert tight.kinds[:1] == ("KDA",) and tight.micro_rows >= 1
    assert rc.plan(layers, 12, 4096, 9.8 * G, 14.0 * G, forced=("KDA", "CSA", "HCA", "MQA", "SWA", "SWD")).kinds[:2] == ("KDA", "CSA")
    with pytest.raises(MemoryError):
        rc.plan(layers, 4, 4096, 14 * G, 14.5 * G)
    # more memory never costs time
    times = [rc.plan(layers * 2, 12, 2048, 6 * G, b * G).us_per_token for b in (10, 12, 14.6, 40)]
    assert times == sorted(times, reverse=True)


def test_checkpointing_by_layer_kind():
    model, _ = tiny()
    on = train.set_checkpointing(model, kinds=("KDA",))
    pattern = model.config.block_pattern
    assert on == [i for i in range(len(model.model.layers)) if pattern[i % len(pattern)] == "KDA"]
    assert all(layer.gradient_checkpointing == (i in on) for i, layer in enumerate(model.model.layers))
    assert train.set_checkpointing(model, kinds=()) == [] and train.set_checkpointing(model, 1.0) == list(range(len(model.model.layers)))


def test_a_skipped_step_still_logs_its_loss(shards, tmp_path):
    """An fp16 gradient overflow skips the update but not the forward: the log shows the real loss, not nan."""
    tr = _run(shards, str(tmp_path / "o"), steps=2, scaler_init=2.0 ** 126, scaler_max=2.0 ** 126)
    rows = [json.loads(x) for x in open(tmp_path / "o" / "metrics.jsonl")]
    first = [r for r in rows if r.get("kind") == "train"][0]
    assert first["skipped"] == 1 and first["loss"] == first["loss"] and first["loss"] > 0      # not nan


@pytest.mark.parametrize("stats", ["pool", "cached", "cached_without_fallback"])
def test_the_window_log_handles_every_kd_client_stats_shape(shards, tmp_path, monkeypatch, stats):
    """The trainer logs the teachers' state every log window from client.stats(): a TeacherPool's ({members, rows_dropped,
    last_error}) and a CachedTeacher's ({rows, cache, live: the fallback's stats or absent}) must both work."""
    member = {"address": ("host", 7341), "name": "t", "connected": True, "tokens_per_s": 1234.0, "rows": 5}
    pool = {"members": [member], "rows_dropped": 0, "last_error": None}
    shape = {"pool": pool, "cached": {"rows": {"cache": 3, "live": 1, "none": 0}, "cache": {}, "live": pool},
             "cached_without_fallback": {"rows": {"cache": 3, "live": 0, "none": 4}, "cache": {}}}[stats]
    monkeypatch.setattr(distill.StubClient, "stats", lambda self: shape, raising=False)
    _run(shards, str(tmp_path / "o"), steps=2, **{"stage.kd.enabled": True, "stage.kd.client": "stub",
                                                     "stage.kd.alpha_points": [[0, 1.0], [2, 0.0]]})
    log = open(tmp_path / "o" / "train.log").read()
    assert ("teachers (rank 0" in log) == (stats != "cached_without_fallback")
    assert ("offline cache (rank 0" in log) == (stats != "pool")


def test_embedding_init_only_on_a_fresh_model(monkeypatch, tmp_path):
    """build_model starts the adaptive tables from Qwen (embed_init) after the vocabulary order is set, and only for a
    fresh model: a resumed or init_from model brings its own tables."""
    order = np.random.default_rng(0).permutation(synthetic.TINY_VOCAB)
    np.save(tmp_path / "order.npy", order)
    seen = []
    import budgie2.embed_init as ei
    monkeypatch.setattr(ei, "init_adaptive_from_qwen",
                        lambda model, source=None: seen.append((source, bool(model.model.embed.adaptive.rank_of.ne(torch.arange(300)).any())))
                        or {"scale": 1.0, "clusters": [{"rows_set": 1, "rows_kept_random": 0, "energy_kept": 1.0}]})
    cfg = _cfg(tmp_path, vocab_order=str(tmp_path / "order.npy"), embed_init="Qwen/Qwen3.5-2B")
    train.build_model(cfg, 1, torch.device("cpu"), fresh=True)
    train.build_model(cfg, 1, torch.device("cpu"), fresh=False)
    train.build_model(cfg, 1, torch.device("cpu"), fresh=True, embed=False)      # ranks > 0: rank 0's tables are broadcast
    assert seen == [("Qwen/Qwen3.5-2B", True)]


# ---------------------------------------------------------------------------------------------------- whole runs
def _run(data_dir, out, **kw):
    ov = synthetic.tiny_overrides(data_dir, out, **kw)
    return train.main("smoke", ov)


@pytest.mark.parametrize("state_cfg", list(STATE_CFGS))
@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_resume_equals_uninterrupted_run(shards, tmp_path, optimizer, state_cfg, monkeypatch):
    """3 steps in one go vs 1 step, checkpoint, resume, 2 more: identical weights, EMA and loss scale. The run crosses
    a length change and a growth (at step 1: the resumed run grows after loading), with stochastic depth, the stub
    teacher, document masking and the EMA on. Runs on the CPU even where a GPU exists: bit equality needs deterministic
    kernels, and the GPU backward of the CSA / HCA / KDA layers uses atomics (run-to-run noise ~1e-4)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kw = dict(steps=3, seq_len=32, mix=[[0.0, {"web": 0.6, "sft": 0.4}]], save_interval=1, ema_decay=0.9, ema_interval=1,
              optimizer=optimizer,
              model_config=dict(synthetic.TINY_MODEL, num_blocks=2),
              **{"stage.phases": [[1, 32], [2, 64]], "stage.tokens_per_step": 256, "stage.growth": [[0, 1], [1, 2]],
                 "stage.drop_path": [[0, 0.5], [3, 0.0]], "stage.kd.enabled": True, "stage.kd.client": "stub",
                 "stage.kd.alpha_points": [[0, 1.0], [3, 0.0]], "stage.document_mask": "^sft",
                 "stage.growth_warmup_steps": 2}, **STATE_CFGS[state_cfg])
    full = _run(shards, str(tmp_path / "full"), **kw)
    first = checkpoint_dirs(str(tmp_path / "full"))[0]
    assert first.endswith("checkpoint-00000001")
    os.makedirs(tmp_path / "res")
    shutil.copytree(first, tmp_path / "res" / os.path.basename(first))
    res = _run(shards, str(tmp_path / "res"), **kw)
    assert res.model.config.num_blocks == full.model.config.num_blocks == 2
    for (n, a), (_, b) in zip(full.model.state_dict().items(), res.model.state_dict().items()):
        assert torch.equal(a, b), n
    for n, v in full.ema.avg.items():
        assert torch.equal(v, res.ema.avg[n]), n
    assert full.scaler.state_dict() == res.scaler.state_dict()
    for n, st in full.opt.state.items():                      # every moment, NorMuon's per-row second moments included
        for k, buf in st.items():
            if isinstance(buf, dict):
                for kk, vv in buf.items():
                    assert torch.equal(vv, res.opt.state[n][k][kk]), (n, k)
    if optimizer == "normuon":
        nv = [st["nv"]["v"] for st in full.opt.state.values() if "nv" in st]
        assert nv and all(v.abs().sum() > 0 for v in nv)      # the second moments exist, were stepped, and were resumed
    log = open(tmp_path / "full" / "train.log").read()
    assert "GROWTH 1 -> 2" in log and "distillation" in log
    # checkpoint averaging and the EMA export load as models
    avg_dir, ema_dir = str(tmp_path / "avg"), str(tmp_path / "ema")
    assert len(average_last(str(tmp_path / "full"), 2, avg_dir)) == 2
    assert export_ema(checkpoint_dirs(str(tmp_path / "full"))[-1], ema_dir) > 0
    from safetensors.torch import load_file
    a2, a3 = (load_file(os.path.join(d, "model.safetensors")) for d in checkpoint_dirs(str(tmp_path / "full"))[-2:])
    avg = load_file(os.path.join(avg_dir, "model.safetensors"))
    k = "model.layers.0.mixer.o_proj.weight"
    torch.testing.assert_close(avg[k], (a2[k].double() + a3[k].double()).div(2).to(a2[k].dtype))


@pytest.mark.parametrize("staleness", [0, 1])
def test_offloaded_engram_in_the_trainer_resumes_exactly(shards, tmp_path, monkeypatch, staleness):
    """Engram tables in host memory through the trainer: a batch ramp, a length change, a growth and a checkpoint, then
    a resume from it. With staleness 1 the next step's rows are queued only where its micro-batches are known and no
    checkpoint falls in between; BUDGIE2_ENGRAM_CHECK makes every forward compare its ids with the queued ones."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("BUDGIE2_ENGRAM_CHECK", "1")
    queued, real = [], train.Trainer._prefetch_engram

    def spy(self, step, batch, micro):
        real(self, step, batch, micro)
        queued.append((step, self.engram.ahead, self.engram.store.staleness))

    monkeypatch.setattr(train.Trainer, "_prefetch_engram", spy)
    grown, real_grow = [], train.Trainer.grow_to

    def grow_spy(self, blocks, step):
        before = self.engram.state_dict()
        real_grow(self, blocks, step)
        after = self.engram.state_dict()
        grown.append(all(torch.equal(before[k], after[k]) and before[k].abs().sum() > 0 for k in before))

    monkeypatch.setattr(train.Trainer, "grow_to", grow_spy)
    # micro_tokens above every batch: one micro-batch of all rows, so its size changes with the batch ramp; the "sft"
    # rows get document masking, so the queued rows have to carry document starts
    kw = dict(steps=6, seq_len=32, save_interval=3, engram_staleness=staleness, micro_tokens=1024,
              mix=[[0.0, {"web": 0.5, "sft": 0.5}]],
              model_config=dict(synthetic.TINY_MODEL, num_blocks=2, engram_offload=True),
              **{"stage.phases": [[2, 32], [4, 64]], "stage.tokens_per_step": 256,
                 "stage.batch_ramp": [[0, 128], [1, 256]], "stage.growth": [[0, 1], [4, 2]],
                 "stage.document_mask": "^sft"})
    full = _run(shards, str(tmp_path / "full"), **kw)
    assert grown == [True]                      # the growth kept the Engram moments and per-row step counts
    ahead = [1, None, None, None, 5, None] if staleness else [None] * 6
    assert queued == [(i, a, staleness) for i, a in enumerate(ahead)]
    first = checkpoint_dirs(str(tmp_path / "full"))[0]
    assert first.endswith("checkpoint-00000003")
    os.makedirs(tmp_path / "res")
    shutil.copytree(first, tmp_path / "res" / os.path.basename(first))
    res = _run(shards, str(tmp_path / "res"), **kw)
    assert full.model.config.num_blocks == res.model.config.num_blocks == 2
    tables = 0
    for (n, a), (_, b) in zip(full.model.state_dict().items(), res.model.state_dict().items()):
        assert torch.equal(a, b), n
        tables += "engram.tables" in n
    assert tables == 3
    for key in ("exp_avg", "exp_avg_sq", "steps"):
        a, b = getattr(full.engram.store, key), getattr(res.engram.store, key)
        assert torch.equal(a, b) and a.abs().sum() > 0, key


def test_engram_moments_survive_a_change_of_the_number_of_ranks(shards, tmp_path, monkeypatch):
    """A checkpoint written by 3 ranks resumed on 4 (here: its trainer state says 2 ranks, the run has 1): the optimizer
    shards are re-balanced, and the Engram moments (a full replica on every rank) must still come back, not restart at
    zero. The resumed run does no step (steps = the checkpoint's), so what it holds is what it loaded."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kw = dict(steps=3, seq_len=32, save_interval=3, micro_tokens=1024, mix=[[0.0, {"web": 1.0}]],
              model_config=dict(synthetic.TINY_MODEL, num_blocks=2, engram_offload=True),
              **{"stage.phases": [[3, 32]], "stage.tokens_per_step": 128})
    _run(shards, str(tmp_path / "full"), **kw)
    ck = checkpoint_dirs(str(tmp_path / "full"))[-1]
    os.makedirs(tmp_path / "res")
    shutil.copytree(ck, tmp_path / "res" / os.path.basename(ck))
    path = os.path.join(tmp_path, "res", os.path.basename(ck), "trainer_state.pt")
    ts = torch.load(path, map_location="cpu", weights_only=False)
    assert ts["world"] == 1
    ts["world"] = 2
    torch.save(ts, path)
    saved = torch.load(os.path.join(ck, "rank0.pt"), map_location="cpu", weights_only=False)["engram"]
    res = _run(shards, str(tmp_path / "res"), **kw)
    assert res.step == 3
    for key in ("exp_avg", "exp_avg_sq", "steps"):
        a = getattr(res.engram.store, key)
        assert a.abs().sum() > 0 and torch.equal(a, saved[key]), key


def test_old_checkpoints_lose_their_optimizer_state(shards, tmp_path, monkeypatch):
    """keep_checkpoints 3, keep_full_checkpoints 2 over 5 saves: three directories, the oldest of them weights only. It
    still averages with the others, the newest still resumes, and resuming from the stripped one fails with the reason."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kw = dict(steps=5, seq_len=32, save_interval=1, keep_checkpoints=3, keep_full_checkpoints=2)
    _run(shards, str(tmp_path / "run"), **kw)
    dirs = checkpoint_dirs(str(tmp_path / "run"))
    assert [d[-1] for d in dirs] == ["3", "4", "5"]
    ranks = [sorted(f for f in os.listdir(d) if f.startswith("rank")) for d in dirs]
    assert ranks == [[], ["rank0.pt"], ["rank0.pt"]]
    assert all(os.path.exists(os.path.join(d, "model.safetensors")) for d in dirs)
    assert len(average_last(str(tmp_path / "run"), 3, str(tmp_path / "avg"))) == 3
    os.makedirs(tmp_path / "res")
    shutil.copytree(dirs[0], tmp_path / "res" / os.path.basename(dirs[0]))
    with pytest.raises(FileNotFoundError, match="optimizer state was removed"):
        _run(shards, str(tmp_path / "res"), **kw)


def test_resume_from_a_stage_pool_continues_the_stream(shards, tmp_path, monkeypatch):
    """The same equality as above for a stage that reads a block pool: a batch ramp (128 -> 256 tokens per step), a length
    change and a growth between the checkpoint and the end. The resumed run must read the very next blocks (the stream
    position is saved in the checkpoint and continues the ramp), so its weights, EMA and the rows it saw are the
    uninterrupted run's."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(data, "open_pool", lambda path: FakePool(128, 40))
    seen = []
    real = data.TokenSampler.batch

    def spy(self, step):
        b = real(self, step)
        seen.append((step, b.ids.copy()))
        return b
    monkeypatch.setattr(data.TokenSampler, "batch", spy)
    kw = dict(steps=3, seq_len=32, save_interval=1, ema_decay=0.9, ema_interval=1, optimizer="normuon",
              model_config=dict(synthetic.TINY_MODEL, num_blocks=2),
              **{"stage.phases": [[1, 32], [2, 64]], "stage.tokens_per_step": 256, "stage.batch_ramp": [[0, 128], [1, 256]],
                 "stage.growth": [[0, 1], [1, 2]], "stage.growth_warmup_steps": 2, "stage.pool_dir": "fake-pool",
                 "stage.document_mask": "^sft"})
    full = _run(shards, str(tmp_path / "full"), **kw)
    full_seen, seen[:] = dict(seen), []
    first = checkpoint_dirs(str(tmp_path / "full"))[0]
    state = torch.load(os.path.join(first, "rank0.pt"), weights_only=False)["sampler"]
    assert state == {"step": 1, "pool_tokens": 128}                      # one 128-token step read so far
    os.makedirs(tmp_path / "res")
    shutil.copytree(first, tmp_path / "res" / os.path.basename(first))
    res = _run(shards, str(tmp_path / "res"), **kw)
    assert sorted(step for step, _ in seen if step >= 1) == [1, 2]       # resumed at step 1 (the prefetch asks no further)
    for step, ids in seen:
        assert np.array_equal(ids, full_seen[step]), step
    for (n, a), (_, b) in zip(full.model.state_dict().items(), res.model.state_dict().items()):
        assert torch.equal(a, b), n
    for n, v in full.ema.avg.items():
        assert torch.equal(v, res.ema.avg[n]), n
    assert full.scaler.state_dict() == res.scaler.state_dict()


def _eval_set_worker(rank, world, port, data_dir, out_dir, result):
    """Both ranks call Trainer._eval_set on an output directory without an eval set; rank 1 arrives late, after rank 0 has
    already written the file (the race that used to leave rank 0 alone in a barrier)."""
    import datetime
    import time
    import types
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=30))
    try:
        cfg = load_config("smoke", {"data_dir": data_dir, "output_dir": out_dir, "eval_windows": 4, "eval_seq_len": 64,
                                    "eval_set": os.path.join(data_dir, "no_such_eval_set.npy")})
        me = types.SimpleNamespace(cfg=cfg, rt=types.SimpleNamespace(rank=rank), log=lambda *a: None, _barrier=dist.barrier,
                                   sampler=types.SimpleNamespace(names=["web"], pool_names=[]))
        if rank == 1:
            time.sleep(2.0)
        windows, _ = train.Trainer._eval_set(me)
        dist.barrier()                       # every rank reached the same collective: no pairing mismatch
        torch.save(windows, f"{result}.{rank}")
    finally:
        dist.destroy_process_group()


def test_eval_set_drawn_without_a_barrier_race(shards, tmp_path):
    out = str(tmp_path / "o")
    os.makedirs(out)
    mp.start_processes(_eval_set_worker, args=(2, 29300 + os.getpid() % 500, shards, out, str(tmp_path / "w")), nprocs=2,
                       start_method="fork")
    a, b = torch.load(str(tmp_path / "w.0")), torch.load(str(tmp_path / "w.1"))
    assert a.shape == (4, 64) and torch.equal(a, b)


def test_eval_and_kd_stop_rule(shards, tmp_path):
    """The stub teacher's CE (-log 0.7) is far below a fresh model's: with teacher_ce set above the student's, the
    first eval stops distillation for good. (No stage uses the rule since 2026-12-08: it is switched on here, with a plan
    that ends at 0 as it requires.)"""
    tr = _run(shards, str(tmp_path / "o"), steps=2, eval_interval=1, eval_windows=4, ema_decay=0.0,
              **{"stage.kd.enabled": True, "stage.kd.client": "stub", "stage.kd.teacher_ce": 100.0,
                 "stage.kd.stop_on_teacher_ce": True, "stage.kd.alpha_points": [[0, 1.0], [6000, 0.0]]})
    assert tr.kd_state["stopped"] and tr.kd_state["stopped_at"] == 1
    lines = [json.loads(x) for x in open(tmp_path / "o" / "metrics.jsonl")]
    assert any(r["kind"] == "eval" for r in lines) and any(r["kind"] == "train" for r in lines)


def test_compiled_checkpointed_layers_match_eager():
    """compile=True with activation checkpointing (set_checkpointing wraps checkpoint(layer) in one compiled function; a
    layer compiled on its own and then checkpointed raised CheckpointError in backward on the V100) gives the eager
    gradients: one layer checkpointed, the others not."""
    ids = torch.from_numpy(synthetic.documents(np.random.default_rng(0), 2 * 32, 300, 1).reshape(2, 32))
    grads = []
    for compiled in (False, True):
        model, _ = tiny(blocks=1)
        train.set_checkpointing(model, 0.5, compiled)
        loss, _ = train.forward_loss(model, ids, ids, None, 0.0)
        loss.backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for n in grads[0]:
        torch.testing.assert_close(grads[1][n], grads[0][n], rtol=1e-3, atol=1e-5, msg=n)


def test_expandable_segments_set_after_cuda_init(monkeypatch):
    """The PYTORCH_CUDA_ALLOC_CONF variable is read when CUDA initialises, which importing torchao already did by the time
    init_runtime runs (found in a real run: the allocator was not expandable and 1.9 GiB sat reserved but unusable until
    the 7 x 2,048 step ran out of memory), so init_runtime also hands the setting to the allocator."""
    calls = []
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: calls.append(s))
    monkeypatch.setenv("WORLD_SIZE", "1")
    train.init_runtime(load_config())
    assert calls == ["expandable_segments:True"] and os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    calls.clear()
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")      # the user's own setting wins
    train.init_runtime(load_config())
    assert calls == [] and os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512"
    calls.clear()
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    train.init_runtime(load_config(overrides={"expandable_segments": False}))
    assert calls == []
