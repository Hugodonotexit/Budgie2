"""CPU tests of the ported stage plan (docs/stages.md): the stage tables against Budgie 1's token budgets, the user's depth
plan, the LR schedules, the pool layouts (windows longer than a block), depth growth at every step of the plan on a tiny
model with the real block pattern, and the trainer's chaining of stages: optimizer and Engram state carried, growth right
after loading the smaller model, a start from an average, the rope extension switching on inside a stage."""

import dataclasses
import json
import os
import pathlib
import shutil
import types

import numpy as np
import pytest
import torch

from budgie2 import Budgie2Config, Budgie2ForCausalLM
from budgie2.configuration_budgie2 import DEFAULT_PATTERN
from budgie2.data import pools, reader, stages
from budgie2.data.budgie1_plan import PLAN
from budgie2.train import checkpointing, data, growth, synthetic, train
from budgie2.train.average import average_last
from budgie2.train.train_config import KD_ALPHA_FLOOR, ROPE_1M, STAGES, default_output_dir, load_config, piecewise

PORTED = stages.PLAN_STAGES
CHAIN = ("1", "2", "2b", "3", "4", "5", "6", "7", "8", "9", "11", "12a", "12b", "14")
# the user's depth plan (2026-12-07): blocks at the start of each stage and, where it grows midway, from the middle on
DEPTH = {"1": (1, 2), "2": (3,), "2b": (3,), "3": (4, 5), "4": (6,), "5": (7, 8), "6": (9,), "7": (10,), "8": (10,),
         "9": (10,), "11": (10,), "12a": (10,), "12b": (10,), "14": (10,)}


@pytest.fixture(autouse=True)
def few_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("data"))
    synthetic.write_shards(root, {"web": (2, 40_000, False)})
    return root


# ---------------------------------------------------------------------------------------------------- the tables
def test_every_stage_of_the_plan_is_there():
    assert set(CHAIN) | {"smoke"} == set(STAGES)
    assert stages.ORDER == ("1", "2", "2b", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12a", "12b", "13", "14")
    assert "10" not in STAGES and "13" not in STAGES          # averaging; DPO (no trainer)
    for name in CHAIN:
        assert STAGES[name].name == name and load_config(name).stage.name == name
        assert STAGES[name].pool_dir == f"/home/hugo/dolma_data/budgie2/stages/{name}"
        assert load_config(name).output_dir == default_output_dir(name)


@pytest.mark.parametrize("name", PORTED)
def test_tokens_per_length_are_budgie1s_without_1m(name):
    st = STAGES[name]
    b1 = [(n, tokens) for n, tokens, _ in PLAN[name] if n <= 524_288]
    assert [p.seq_len for p in st.phases] == [n for n, _ in b1]
    assert max(p.seq_len for p in st.phases) <= 524_288
    step = 0
    for phase, (n, tokens) in zip(st.phases, b1):
        per_step = st.tokens_at(step)
        assert per_step == stages.step_tokens(n)
        assert per_step % (3 * n) == 0 and per_step % 4096 == 0            # whole rows on 3 ranks, whole pool blocks
        assert abs(phase.steps * per_step - tokens) <= per_step / 2        # Budgie 1's tokens, to the nearest step
        assert st.tokens_at(step + phase.steps - 1) == per_step
        step += phase.steps
    # the pool of data/stages.py has exactly the stage's tokens and phase boundaries
    assert st.pool_phases(4096) == stages.phases(name) and st.total_tokens() == stages.total_tokens(name)


def test_the_batch_rule():
    assert [stages.step_tokens(1 << k) for k in range(10, 20)] == [
        98_304, 147_456, 147_456, 147_456, 147_456, 98_304, 196_608, 393_216, 786_432, 1_572_864]


def test_only_the_1m_phases_are_gone():
    gone = {name: sum(t for n, t, _ in PLAN[name] if n > 524_288) for name in PLAN}
    assert {name for name, t in gone.items() if t} == {"11", "12a", "12b"}
    assert gone["11"] == 192 * 1_048_576 and gone["12a"] == 61 * 1_048_576 and gone["12b"] == 41 * 1_048_576
    totals = {name: STAGES[name].total_tokens() / 1e9 for name in PORTED}
    want = {"2": 6.0, "2b": 6.0, "3": 9.41, "4": 9.89, "5": 9.89, "6": 7.25, "7": 3.90, "8": 2.65, "9": 11.31,
            "11": 1.55, "12a": 4.49, "12b": 3.18, "14": 0.224}
    assert totals == pytest.approx(want, abs=0.006)


def test_depth_plan():
    for name, depth in DEPTH.items():
        st = STAGES[name]
        assert st.blocks_at(0, 10) == depth[0] and st.blocks_at(st.steps - 1, 10) == depth[-1]
        assert len(st.growth) == len(depth) and st.growth_init == "stack_zero"
        assert st.growth_warmup_steps == 200 and st.growth_freeze_steps == 0
        if len(depth) == 2:                                      # "midway": by tokens
            at = st.growth[1][0]
            before = sum(st.tokens_at(s) for s in range(at))
            assert abs(before / st.total_tokens() - 0.5) < 2e-3, name
    for a, b in zip(CHAIN, CHAIN[1:]):                            # a stage never starts below where the last one ended
        assert STAGES[b].blocks_at(0, 10) >= STAGES[a].blocks_at(STAGES[a].steps - 1, 10)


def test_chaining_kd_and_per_stage_settings():
    inits = {name: STAGES[name].init_from for name in CHAIN}
    assert inits == {"1": None, "2": "stage:1", "2b": "stage:2", "3": "stage:2b", "4": "stage:3", "5": "stage:4",
                     "6": "stage:5", "7": "stage:6", "8": "stage:7", "9": "stage:8", "11": "stage:10", "12a": "stage:11",
                     "12b": "stage:12a", "14": "stage:13"}
    assert STAGES["11"].init_optimizer_from == "stage:9"
    for name in PORTED:
        st = STAGES[name]
        assert st.init_optimizer_state and st.csa_dense_steps == 0 and not st.drop_path
        # off until a launch enables it; then the floor from the first step to the last, and no stop rule
        assert not st.kd.enabled and st.kd.alpha_points == ((0, KD_ALPHA_FLOOR),) and not st.kd.stop_on_teacher_ce
    assert STAGES["1"].csa_dense_steps == 1000 and STAGES["1"].kd.alpha_points == ((0, 1.0), (10_000, KD_ALPHA_FLOOR))
    assert KD_ALPHA_FLOOR == 0.3 and not STAGES["1"].kd.stop_on_teacher_ce
    assert not STAGES["1"].kd.enabled
    # Budgie 1's save intervals; stage 9 keeps 16 for the average, stage 11 keeps 30 as Budgie 1 did
    assert {n: STAGES[n].save_interval for n in CHAIN if STAGES[n].save_interval} == {
        "7": 200, "8": 50, "9": 250, "11": 25, "12a": 250, "12b": 250, "14": 100}
    assert {n: STAGES[n].keep_checkpoints for n in CHAIN if STAGES[n].keep_checkpoints} == {"9": 16, "11": 30}
    assert not any(STAGES[n].init_from_unfinished for n in CHAIN)
    assert load_config("9").keep_checkpoints == 10 and load_config("9").keep_full_checkpoints == 5


def test_rope_extension_as_budgie1():
    for name in ("1", "2", "2b", "3", "4", "5", "6", "7"):
        assert "rope_extension" not in STAGES[name].model
    st = STAGES["8"]
    assert st.model["rope_extension"] == ROPE_1M and ROPE_1M["factor"] == 8.0
    assert st.seq_len_at(st.rope_from_step) == 131_072 and st.seq_len_at(st.rope_from_step - 1) == 16_384
    for name in ("9", "11", "12a", "12b", "14"):
        assert STAGES[name].model["rope_extension"] == ROPE_1M and STAGES[name].rope_from_step == 0
    Budgie2Config(**STAGES["9"].model)                            # a valid config


def test_lr_schedules():
    lr = lambda name, step: piecewise(STAGES[name].lr, step)
    end = lambda name: lr(name, STAGES[name].steps)
    # stage 2 starts where stage 1 ends, then Budgie 1's two hand drops, then its line
    assert lr("2", 0) == pytest.approx(end("1"), rel=1e-3)
    first = stages.step_at("2", 18_000 * 131_072)
    second = stages.step_at("2", 24_000 * 131_072)
    assert lr("2", first) == pytest.approx(3.897e-4, rel=1e-3) and lr("2", first + 1) == pytest.approx(1e-4)
    assert lr("2", second) == pytest.approx(1e-4) and lr("2", second + 1) == pytest.approx(8e-5)
    assert end("2") == pytest.approx(7.824258e-5)
    assert lr("2b", 0) == end("2b") == pytest.approx(7.824258e-5)
    assert lr("3", 0) == pytest.approx(end("2b")) and end("3") == pytest.approx(6e-5)
    for a, b in (("3", "4"), ("4", "5"), ("5", "6"), ("6", "7"), ("7", "8")):
        assert lr(b, 0) == pytest.approx(end(a), rel=1e-4), (a, b)
    assert end("8") == pytest.approx(5e-5)
    assert lr("9", 0) == pytest.approx(8e-5) and end("9") == pytest.approx(5e-5)
    # warm-ups of Budgie 1's length in tokens, then a cosine to the same floor over the stage (1M phases gone)
    for name, peak, floor, warm in (("11", 4e-5, 1e-5, 100), ("12a", 2e-5, 5e-6, 300), ("12b", 1e-5, 1e-6, 100),
                                    ("14", 3e-6, 1e-6, 50)):
        at = stages.step_at(name, warm * 131_072)
        assert lr(name, 0) == 0.0 and lr(name, at) == pytest.approx(peak, rel=2e-2), name
        assert end(name) == pytest.approx(floor), name
        assert max(v for _, v in STAGES[name].lr) <= peak
        mid = stages.step_at(name, stages.budgie1_tokens(name) // 2)
        assert lr(name, mid) == pytest.approx((peak + floor) / 2, rel=2e-2), name
    for name in CHAIN:
        steps = [s for s, _ in STAGES[name].lr]
        assert steps == sorted(set(steps)) and steps[-1] <= STAGES[name].steps


def test_stage_14_has_budgie1s_pooled_budget():
    """Budgie 1 planned and pooled stage 14 with image input on (0.224B); Budgie 2 keeps those tokens per length and reads
    the image shares as text, so sft_synth (read once there) repeats."""
    (_, short, _), (_, long, _) = PLAN["14"]
    assert (short, long) == (1367 * 131_072, 342 * 131_072)
    assert [(p.seq_len, p.steps) for p in STAGES["14"].phases] == [(4096, 1215), (32_768, 456)]
    assert set(stages.STAGES["14"]["repeat_ok"]) == {"sft_identity", "sft_synth"}
    for _, mix in stages.stage("14")["points"]:
        assert mix["sft_synth"] == pytest.approx(0.323, abs=1e-6) and not any(c.startswith("img_") for c in mix)


def test_load_config_output_dir_in_both_places(monkeypatch, tmp_path):
    """run_stage.sh always exports BUDGIE2_OUTPUT_DIR: an override of the same field wins instead of a TypeError."""
    for env, value in (("BUDGIE2_OUTPUT_DIR", str(tmp_path / "env")), ("BUDGIE2_DATA_DIR", str(tmp_path / "d")),
                       ("BUDGIE2_COMPILE", "0")):
        monkeypatch.setenv(env, value)
    monkeypatch.delenv("BUDGIE2_TRAIN_OVERRIDES", raising=False)
    cfg = load_config("2")
    assert (cfg.output_dir, cfg.data_dir, cfg.compile) == (str(tmp_path / "env"), str(tmp_path / "d"), False)
    cfg = load_config("2", {"output_dir": str(tmp_path / "ov"), "data_dir": str(tmp_path / "e"), "compile": True})
    assert (cfg.output_dir, cfg.data_dir, cfg.compile) == (str(tmp_path / "ov"), str(tmp_path / "e"), True)
    with pytest.raises(KeyError, match="stage"):
        load_config("2", {"stage": "3"})


def test_no_teacher_client_when_alpha_is_zero_throughout(shards, tmp_path, monkeypatch):
    """The stage-1 launch overrides copied to a later stage: distillation enabled, alpha pinned to 0, so no client (no
    teacher address or key needed) and the stop rule stays out of the way."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def no_client(*args):
        raise AssertionError("a teacher client was built")
    monkeypatch.setattr(train.distill, "make_client", no_client)
    out = tmp_path / "o"
    tr = train.main("smoke", synthetic.tiny_overrides(
        shards, str(out), steps=2, seq_len=32, eval_interval=1,
        **{"stage.kd.enabled": True, "stage.kd.alpha_points": [[0, 0.0]], "stage.kd.stop_on_teacher_ce": True}))
    assert tr.step == 2 and tr.kd_client is None
    assert "alpha is 0 throughout" in open(out / "train.log").read()


def test_stage_one_is_unchanged_and_matches_the_generated_plan():
    """Stage 1 is written out in data/stages.py; the generator reads the same mix out of Budgie 1's config."""
    (n, tokens, knots), = PLAN["1"]
    assert n == 1024 and tokens == pytest.approx(3.0e9, rel=1e-4)
    for fraction, mix in knots:
        want = stages.weights_at("1", fraction * stages.S1_BILLIONS)
        assert {c: v for c, v in mix.items() if v > 1e-3} == pytest.approx({c: v for c, v in want.items() if v > 1e-3}, abs=5e-4)       # (the knots sit within one step of the table's fractions)
    pool = pathlib.Path(STAGES["1"].pool_dir) / "blocks.npy"
    if pool.exists():                                         # the pool that is built: the table must still describe it
        assert np.array_equal(np.load(pool), stages.block_categories("1"))


@pytest.mark.parametrize("name", PORTED)
def test_pool_layout_passes_the_trainers_check(name):
    """A pool laid out by data/stages.py passes data.check_pool for 3 ranks: whole windows of one category in the long
    phases, the mix of the table in every phase."""
    class Pool:
        block, names = 4096, stages.categories(name)
        blocks, phases = stages.block_categories(name), stages.phases(name)

        def __len__(self):
            return len(self.blocks)

        def set_phases(self, phases):
            self.phases = [tuple(p) for p in phases]
    data.check_pool(Pool(), STAGES[name], 3, lambda msg: None)
    assert len(Pool.blocks) == stages.num_blocks(name)
    for a, b, n in stages.phases(name):
        k = max(1, n // 4096)
        got = np.bincount(Pool.blocks[a:b], minlength=len(Pool.names)) * 4096 / ((b - a) * 4096)
        mid = (np.arange(a, b, k) + k / 2) * 4096 / 1e9
        sample = mid[:: max(1, len(mid) // 400)]
        want = np.array([np.mean([stages.weights_at(name, x).get(c, 0.0) for x in sample]) for c in Pool.names])
        assert np.abs(got - want).max() < 0.01 + 2 * k / (b - a), (name, n)


def test_sources_exist_in_the_converted_manifest():
    path = pathlib.Path("/home/hugo/dolma_data/budgie2/budgie_mix/manifest.json")
    if not path.exists():
        pytest.skip("the converted corpus is not here")
    have = json.loads(path.read_text())["categories"]
    for name in CHAIN:
        for c in stages.categories(name):
            for s in stages.sources(name, c):
                assert s in have, (name, c, s)
                if c.startswith("fim:"):
                    assert not any("mask" in f for f in have[s]["files"]), c


# ---------------------------------------------------------------------------------------------------- long windows
def write_tree(root, cats):
    manifest = synthetic.write_shards(str(root / "budgie_data"), cats, vocab=5000, bos=140_333, high=5000)
    (root / "budgie_mix").mkdir(parents=True, exist_ok=True)
    (root / "budgie_mix" / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_windows_longer_than_a_block(tmp_path, monkeypatch):
    """A phase of 256-token windows over 64-token blocks: each window is four blocks of one category and reads their
    category's stream without a gap; short phases keep a category per block; a wrong schedule is refused."""
    monkeypatch.setitem(stages.STAGES, "long", {
        "block": 64, "seq_lens": [(0.0, 32), (64 * 40 / 1e9, 256)],
        "points": [(0.0, {"a": 0.5, "b": 0.5}), (64 * 200 / 1e9, {"a": 0.25, "b": 0.75})], "repeat_ok": ("b",)})
    write_tree(tmp_path / "d", {"a": (1, 40_000, False), "b": (1, 4_000, True)})
    info = pools.build("long", data=tmp_path / "d", root=tmp_path / "pools")       # "b" is short and may repeat
    assert info["categories"]["b"]["repeat"] > 1 and info["categories"]["a"]["repeat"] == 1.0
    pool = reader.StagePool(tmp_path / "pools" / "long")
    assert pool.phases == [(0, 40, 32), (40, 200, 256)]
    units = pool.blocks[40:].reshape(-1, 4)
    assert (units == units[:, :1]).all() and 0 < units[:, 0].mean() < 1
    assert len(set(pool.blocks[:40].tolist())) == 2
    ids, mask, cats = pool.read(40, 12, 256)
    assert ids.shape == (3, 256) and mask.shape == (3, 256)
    for row in range(3):
        g = 40 + 4 * row
        parts = [pool.window(g + i)[0] for i in range(4)]
        assert np.array_equal(ids[row], np.concatenate(parts)) and cats[row] == pool.blocks[g]
    parts = [pool.read(40, 12, 256, rank=r, world=3)[0] for r in range(3)]
    assert np.array_equal(np.concatenate(parts), ids)
    edge = next(g for g in range(40, 196, 4) if pool.blocks[g + 4] != pool.blocks[g])
    with pytest.raises(ValueError, match="one category"):
        pool.window(edge + 1, 0, 256)
    with pytest.raises(ValueError, match="whole"):
        pool.read(40, 6, 256)
    from budgie2.train.train_config import Phase, Stage
    st = Stage(name="long", phases=(Phase(5, 32), Phase(10, 256)), tokens_per_step=1024, batch_ramp=((0, 512), (5, 1024)),
               mix=((0.0, {"a": 1.0}),), lr=((0, 1e-3),))
    data.check_pool(pool, st, 1, lambda msg: None)
    shifted = dataclasses.replace(st, phases=(Phase(4, 32), Phase(10, 256)), batch_ramp=((0, 512), (4, 1024)))
    with pytest.raises(ValueError, match="another window schedule"):
        data.check_pool(pool, shifted, 1, lambda msg: None)


# ---------------------------------------------------------------------------------------------------- growth
def real_pattern_model():
    """The tiny model of the tests with the real block pattern (SWD included), 10 blocks and the Engram injections in
    front of layers 0, 20 and 60 as the real model has them."""
    mixers = dict(synthetic.TINY_MODEL["mixer_types"])
    mixers["SWD"] = {"mixer": "attention", "window": 3, "dilation": 4, "kv_heads": 1, "head_dim": 16, "rope_dims": 16,
                     "extend": False, "conv": 4}
    return dict(synthetic.TINY_MODEL, mixer_types=mixers, block_pattern=list(DEFAULT_PATTERN), num_blocks=10,
                engram_layers=[0, 20, 60])


def hidden(model, ids):
    with torch.no_grad():
        return model.model(input_ids=ids, use_cache=False).last_hidden_state


def test_every_growth_of_the_plan_preserves_the_function():
    """1 -> 2 -> ... -> 10 with stack_zero: each grown model computes what the old one did, a new block copies a block of
    its own parity (an owner an owner, a reader a reader), and 1 -> 2 builds a reader from the only owner."""
    base = real_pattern_model()
    torch.manual_seed(0)
    model = Budgie2ForCausalLM(Budgie2Config(**growth.model_kwargs(base, 1)))
    ids = torch.from_numpy(synthetic.documents(np.random.default_rng(3), 2 * 40, 300, 1).reshape(2, 40))
    with torch.no_grad():                       # outputs of their own, so "unchanged" is not trivially true of zeros
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    before = hidden(model, ids)
    per = len(DEFAULT_PATTERN)
    for blocks in range(2, 11):
        old = {k: v.clone() for k, v in model.state_dict().items()}
        model, sources, fresh = growth.grow(model, blocks, base, "stack_zero", seed=blocks)
        new = blocks - 1
        src = sources[new]
        assert list(sources) == [new] and src % 2 == new % 2 if new > 1 else src == 0
        torch.testing.assert_close(hidden(model, ids), before, atol=1e-4, rtol=1e-4)
        config = model.config
        assert config.num_blocks == blocks
        assert all(o // per == r // per - 1 and (r // per) % 2 == 1 for r, o in config.kv_share.items())
        assert any(r // per == new for r in config.kv_share) == (new % 2 == 1)
        assert config.engram_layers == [i for i in (0, 20, 60) if i < blocks * per]
        sd = model.state_dict()
        for k, v in sd.items():
            if k.startswith(f"model.layers.{new * per + 1}.mixer.") and not k.endswith("o_proj.weight"):
                source_key = k.replace(f"model.layers.{new * per + 1}.", f"model.layers.{src * per + 1}.")
                assert torch.equal(v, old[source_key]), k
        engram_new = {k for k in sd if k.startswith("model.engram.") and k not in old}
        assert set(fresh) == engram_new                                  # nothing but a new injection starts fresh
        for k, v in old.items():
            assert torch.equal(sd[k], v), k                              # every old weight carried over
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        assert torch.isfinite(loss)
        model.zero_grad(set_to_none=True)
        with torch.no_grad():                    # "train" the new block a little before the next growth
            for n, p in model.named_parameters():
                if n.startswith(tuple(f"model.layers.{i}." for i in range(new * per, blocks * per))):
                    p.add_(0.02 * torch.randn_like(p))
        before = hidden(model, ids)


# ---------------------------------------------------------------------------------------------------- chaining
def run_stage(shards, out, blocks, init=None, base=None, spy=None, **extra):
    ov = synthetic.tiny_overrides(shards, out, steps=2, seq_len=32, tokens_per_step=64, micro_tokens=64,
                                  model_config=dict(base or real_pattern_model(), engram_offload=True),
                                  **{"stage.growth": [[0, blocks]], "stage.growth_init": "stack_zero",
                                     "stage.growth_warmup_steps": 200, "stage.init_from": init,
                                     "stage.init_optimizer_state": True, "stage.lr": [[0, 1e-3]]})
    ov.update(extra)
    return train.main("smoke", ov)


def trainer_state_of(out):
    last = checkpointing.latest(out)
    ranks = checkpointing.load_rank_files(last)
    return last, ranks[0]["optimizer"]["state"], ranks[0]["engram"]


def test_stages_chain_through_every_growth(shards, tmp_path, monkeypatch):
    """The whole depth plan through the trainer, Engram tables in host memory as the launch has them: each run loads the
    smaller checkpoint, carries optimizer, loss-scale and Engram moments, grows at step 0 without changing the function,
    and re-warms the LR."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    grown, real_grow = [], train.Trainer.grow_to
    probe = torch.from_numpy(synthetic.documents(np.random.default_rng(5), 32, 300, 1).reshape(1, 32))

    def grow_spy(self, blocks, step):
        self.engram.synchronize()
        before, moments = hidden(self.model.eval(), probe), self.engram.state_dict()
        old = {n: st["t"] for n, st in self.opt.state.items()}
        real_grow(self, blocks, step)
        after = self.engram.state_dict()
        torch.testing.assert_close(hidden(self.model.eval(), probe), before, atol=1e-4, rtol=1e-4)
        self.model.train()
        assert all(torch.equal(moments[k], after[k]) for k in moments)
        assert {n: self.opt.state[n]["t"] for n in old} == old
        grown.append((step, blocks, old, moments))

    monkeypatch.setattr(train.Trainer, "grow_to", grow_spy)
    out = str(tmp_path / "b1")
    run_stage(shards, out, 1)
    previous = trainer_state_of(out)
    for blocks in range(2, 11):
        out = str(tmp_path / f"b{blocks}")
        run_stage(shards, out, blocks, init=previous[0])
        step, grew_to, loaded_t, loaded_engram = grown[-1]
        assert (step, grew_to) == (0, blocks)
        # what the growth started from is the previous run's optimizer and Engram state
        assert loaded_t and all(loaded_t[n] == st["t"] for n, st in previous[1].items() if n in loaded_t)
        assert max(loaded_t.values()) == 2 * (blocks - 1)
        for key in loaded_engram:
            assert torch.equal(loaded_engram[key], previous[2][key]), key
        assert loaded_engram["exp_avg"].abs().sum() > 0
        records = [json.loads(x) for x in open(os.path.join(out, "metrics.jsonl"))]
        rates = [r["lr"] for r in records if r["kind"] == "train"]
        assert rates == pytest.approx([1e-3 / 200, 2e-3 / 200])
        assert checkpointing.saved_blocks(checkpointing.latest(out)) == blocks
        previous = trainer_state_of(out)
    assert len(grown) == 9


def test_stage_names_average_and_optimizer_source(shards, tmp_path, monkeypatch):
    """init_from "stage:<name>" is that stage's default directory (not this run's BUDGIE2_OUTPUT_DIR); stage 10's average
    is loaded as a bare model with the optimizer state of another checkpoint; a missing one says what to do."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "default_output_dir", lambda name: str(tmp_path / f"stage{name}"))
    base = dict(real_pattern_model(), num_blocks=2, engram_layers=[0, 6, 13])
    run_stage(shards, str(tmp_path / "stage9"), 2, base=base, save_interval=1, **{"stage.keep_checkpoints": 2})
    assert len(checkpointing.checkpoint_dirs(str(tmp_path / "stage9"))) == 2
    warned = []
    probe = types.SimpleNamespace(log=warned.append, stage=types.SimpleNamespace(init_from_unfinished=True))
    with monkeypatch.context() as m:             # run_stage.sh exports the RUNNING stage's output directory
        m.setenv("BUDGIE2_OUTPUT_DIR", str(tmp_path / "next"))
        found = train.Trainer._source(probe, "stage:9")
    assert found == checkpointing.latest(str(tmp_path / "stage9")) and "has not finished" in warned[0]
    # that run stopped at step 2 of stage 9's table: refused, as the weights and as the optimizer source
    with pytest.raises(RuntimeError, match="has not finished.*init_from_unfinished"):
        run_stage(shards, str(tmp_path / "early"), 2, init="stage:9", base=base)
    probe.stage.init_from_unfinished = False
    with pytest.raises(RuntimeError, match="has not finished"):
        train.Trainer._source(probe, "stage:9")
    with monkeypatch.context() as m:             # at the stage's last step it is taken without a word
        m.setitem(STAGES, "9", dataclasses.replace(STAGES["9"], phases=(type(STAGES["9"].phases[0])(2, 32),)))
        assert train.Trainer._source(probe, "stage:9") == found and len(warned) == 1
    with pytest.raises(FileNotFoundError, match="average of stage 9 first"):
        run_stage(shards, str(tmp_path / "next"), 2, init="stage:10", base=base)
    with pytest.raises(FileNotFoundError, match="stage:12b"):
        run_stage(shards, str(tmp_path / "next14"), 2, init="stage:13", base=base)
    average_last(str(tmp_path / "stage9"), 2, str(tmp_path / "stage10"))
    with pytest.raises(FileNotFoundError, match="no optimizer"):
        run_stage(shards, str(tmp_path / "next"), 2, init="stage:10", base=base)
    with pytest.raises(RuntimeError, match="has not finished"):
        run_stage(shards, str(tmp_path / "next"), 2, init="stage:10", base=base,
                  **{"stage.init_optimizer_from": "stage:9"})
    tr = run_stage(shards, str(tmp_path / "next"), 2, init="stage:10", base=base,
                   **{"stage.init_optimizer_from": "stage:9", "stage.init_from_unfinished": True})
    assert max(st["t"] for st in tr.opt.state.values()) == 4
    log = open(tmp_path / "next" / "train.log").read()
    assert f"weights from {tmp_path / 'stage10'}" in log and "optimizer state and loss scale from" in log


def test_per_stage_checkpoint_settings(shards, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kw = dict(steps=4, seq_len=32, save_interval=1000, keep_checkpoints=1, keep_full_checkpoints=2,
              **{"stage.keep_checkpoints": 3, "stage.save_interval": 1})
    train.main("smoke", synthetic.tiny_overrides(shards, str(tmp_path / "o"), **kw))
    dirs = checkpointing.checkpoint_dirs(str(tmp_path / "o"))
    assert [d[-1] for d in dirs] == ["2", "3", "4"]
    assert [any(f.startswith("rank") for f in os.listdir(d)) for d in dirs] == [False, True, True]


def test_rope_extension_switches_on_inside_a_stage(shards, tmp_path, monkeypatch):
    """Before rope_from_step the run trains without the extension (and says so in its checkpoints), from it on with it;
    the switched model equals one built with it, and a resumed run takes the same path."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ext = {"type": "yarn", "factor": 8.0, "original_max_position_embeddings": 16, "beta_fast": 32, "beta_slow": 1}
    base = dict(real_pattern_model(), num_blocks=2, engram_layers=[0, 6, 13])
    torch.manual_seed(0)
    plain = Budgie2ForCausalLM(Budgie2Config(**base))
    torch.manual_seed(0)
    stretched = Budgie2ForCausalLM(Budgie2Config(**dict(base, rope_extension=ext)))
    ids = torch.from_numpy(synthetic.documents(np.random.default_rng(1), 48, 300, 1).reshape(1, 48))
    off = hidden(plain.eval(), ids)
    assert train.set_rope_extension(plain, ext) and not train.set_rope_extension(plain, ext)
    torch.testing.assert_close(hidden(plain, ids), hidden(stretched.eval(), ids))
    assert not torch.allclose(hidden(plain, ids), off, atol=1e-6)
    assert train.set_rope_extension(plain, None)
    torch.testing.assert_close(hidden(plain, ids), off)

    kw = dict(steps=4, seq_len=32, save_interval=2, model_config=base,
              **{"stage.model": {"rope_extension": ext}, "stage.rope_from_step": 3})
    full = train.main("smoke", synthetic.tiny_overrides(shards, str(tmp_path / "full"), **kw))
    first, last = checkpointing.checkpoint_dirs(str(tmp_path / "full"))
    read = lambda d: json.loads(open(os.path.join(d, "config.json")).read()).get("rope_extension")
    assert read(first) is None and read(last) == ext and full.model.config.rope_extension == ext
    assert "step 3: rope extension on" in open(tmp_path / "full" / "train.log").read()
    os.makedirs(tmp_path / "res")
    shutil.copytree(first, tmp_path / "res" / os.path.basename(first))
    res = train.main("smoke", synthetic.tiny_overrides(shards, str(tmp_path / "res"), **kw))
    for (n, a), (_, b) in zip(full.model.state_dict().items(), res.model.state_dict().items()):
        assert torch.equal(a, b), n
