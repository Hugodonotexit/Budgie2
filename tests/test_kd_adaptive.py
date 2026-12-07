"""Distillation in every stage: the alpha plan (a floor of KD_ALPHA_FLOOR, nothing for rows the teachers cannot read) and
the adaptive number of rows sent to the teachers (stage.kd.row_fraction "auto", distill.AutoRows)."""

import os
import shutil
import types

import numpy as np
import pytest
import torch

from budgie2.train import distill, synthetic, train, train_config
from budgie2.train.checkpointing import checkpoint_dirs
from test_train import _run, shards  # noqa: F401  (the fixture of synthetic data shards)


def _simulate(ctrl, steps, capacity, B=32, row_seconds=0.5, start=0):
    """A pool that answers `capacity` rows within one step; every row past that costs row_seconds of waiting. The answer to
    the rows picked for a step is waited for in that step. Returns (mean rows, mean wait) over the last half."""
    rows, waits = [], []
    for step in range(start, start + steps):
        n = len(ctrl.pick(step, B))
        wait = max(0.0, (n - capacity) * row_seconds)
        ctrl.observe(wait, B)
        rows.append(n), waits.append(wait)
    return np.mean(rows[steps // 2:]), np.mean(waits[steps // 2:])


def test_auto_rows_settles_near_what_the_teachers_manage_and_follows_them():
    ctrl = distill.AutoRows(wait_target=0.05, max_fraction=0.5)
    rows, wait = _simulate(ctrl, 600, capacity=8.0)
    assert 7.3 < rows < 8.4 and wait < 0.1                      # close to the capacity, hardly waiting
    rows, wait = _simulate(ctrl, 600, capacity=3.0, start=600)  # a teacher left
    assert 2.4 < rows < 3.4 and wait < 0.1
    rows, wait = _simulate(ctrl, 600, capacity=11.0, start=1200)    # it came back, with another one
    assert 10.0 < rows < 11.4 and wait < 0.1


def test_auto_rows_reacts_to_a_lost_teacher_within_a_hundred_steps():
    ctrl = distill.AutoRows(0.05, 0.5, rows=8.0)
    for step in range(100):
        n = len(ctrl.pick(step, 32))
        ctrl.observe(max(0.0, (n - 4) * 0.5), 32)
    assert ctrl.rows < 5.0


def test_auto_rows_bounds_and_one_stall_counts_little():
    ctrl = distill.AutoRows(0.05, 0.25)
    assert ctrl.count(32) == 4.0 and ctrl.count(4) == 1.0       # starts at an eighth, never below one row
    _simulate(ctrl, 2000, capacity=1000.0)
    assert ctrl.rows == 8.0                                     # at most max_fraction of the batch
    _simulate(ctrl, 2000, capacity=0.0)
    assert ctrl.rows == 1.0                                     # at least one row, whatever the wait
    ctrl = distill.AutoRows(0.05, 0.5, rows=6.0)
    for wait in [300.0] + [0.0] * 9:                            # one hung request in a window of ten
        ctrl.observe(wait, 32)
    assert ctrl.rows == pytest.approx(6.0 * 0.85)               # one cut, not a collapse
    ctrl.rows = 6.0
    for wait in [0.04] * 10:                                    # between half the target and the target: no change
        ctrl.observe(wait, 32)
    assert ctrl.rows == 6.0


def test_auto_rows_picks_consecutive_rows_that_cover_the_batch():
    ctrl = distill.AutoRows(0.05, 0.5, rows=2.5)
    picked = [ctrl.pick(step, 8) for step in range(16)]
    assert [len(p) for p in picked[:4]] == [2, 3, 2, 3]
    flat = np.concatenate(picked)
    assert (flat == np.arange(len(flat)) % 8).all()             # each step continues where the one before stopped
    assert np.bincount(flat, minlength=8).tolist() == [5] * 8   # every row as often as any other


def test_alpha_never_drops_below_the_floor_where_the_teachers_can_read():
    floor = train_config.KD_ALPHA_FLOOR
    assert floor == 0.3
    seen_long = False
    for name, stage in train_config.STAGES.items():
        if name == "smoke":
            continue
        st = train_config.load_config(name, {"stage.kd.enabled": True}).stage
        assert not st.kd.stop_on_teacher_ce, name
        fake = types.SimpleNamespace(stage=st, kd_state={"stopped": False})
        first = 0
        for ph in st.phases:
            for step in {first, first + ph.steps // 2, first + ph.steps - 1}:
                alpha = train.Trainer.alpha(fake, step)
                if ph.seq_len > st.kd.max_seq_len:
                    assert alpha == 0.0, (name, step, ph.seq_len)
                    seen_long = True
                else:
                    assert floor <= alpha <= 1.0, (name, step, ph.seq_len, alpha)
            first += ph.steps
    assert seen_long
    stage1 = train_config.load_config("1", {"stage.kd.enabled": True}).stage
    fake = types.SimpleNamespace(stage=stage1, kd_state={"stopped": False})
    got = [train.Trainer.alpha(fake, s) for s in (0, 5_000, 10_000, 31_000)]
    assert got == pytest.approx([1.0, 0.65, floor, floor])


@pytest.mark.parametrize("bad", [{"stage.kd.row_fraction": "often"}, {"stage.kd.row_fraction": 1.5},
                                 {"stage.kd.max_seq_len": 0}, {"stage.kd.auto_max_fraction": 0},
                                 {"stage.kd.stop_on_teacher_ce": True}])
def test_kd_settings_are_checked(bad):
    with pytest.raises(ValueError, match="stage.kd"):
        train_config.load_config("1", bad)


def test_trainer_auto_rows_is_saved_resumed_and_skips_long_rows(shards, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    asked = []
    real = distill.request

    def spy(client, ids, *args, **kwargs):
        asked.append((ids.shape[1], None if kwargs.get("rows") is None else len(kwargs["rows"])))
        return real(client, ids, *args, **kwargs)

    monkeypatch.setattr(distill, "request", spy)
    monkeypatch.setattr(distill.AutoRows, "WINDOW", 1)          # adjust after every step
    kw = dict(steps=6, seq_len=32, save_interval=3, mix=[[0.0, {"web": 1.0}]],
              **{"stage.phases": [[4, 32], [2, 64]], "stage.tokens_per_step": 256, "stage.kd.enabled": True,
                 "stage.kd.client": "stub", "stage.kd.alpha_points": [[0, 1.0], [6, 0.3]], "stage.kd.row_fraction": "auto",
                 "stage.kd.auto_max_fraction": 1.0, "stage.kd.auto_wait_target": 10.0, "stage.kd.max_seq_len": 32})
    run = _run(shards, str(tmp_path / "full"), **kw)
    assert [length for length, _ in asked] == [32] * 4          # the 64-token steps ask no teacher
    assert all(n >= 1 for _, n in asked)
    assert run.kd_state["rows"] == pytest.approx(2.0)           # 8 rows: starts at 1, +0.25 per quiet step, 4 steps
    first = checkpoint_dirs(str(tmp_path / "full"))[0]
    os.makedirs(tmp_path / "res")
    shutil.copytree(first, tmp_path / "res" / os.path.basename(first))
    ts = torch.load(os.path.join(first, "trainer_state.pt"), map_location="cpu", weights_only=False)
    assert ts["kd"]["rows"] == pytest.approx(1.75)
    res = _run(shards, str(tmp_path / "res"), **kw)
    assert res.kd_state["rows"] == pytest.approx(2.0)           # went on from the checkpoint's 1.75, one more KD step
