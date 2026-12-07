"""The weight EMA's pinned, double-buffered device-to-host copy (train/ema.py): the average equals, bit for bit, the one a
synchronous snapshot-and-lerp gives, even though the weights change right after each update (the guard orders the
optimizer's write after the copy); state_dict / load_state_dicts and a growth (attach with new parameters) keep working. The
CPU case (no pinned path) runs everywhere; the CUDA cases need a GPU."""

import pytest
import torch

from budgie2.train.ema import WeightEMA

CUDA = torch.cuda.is_available()


class FakeOpt:
    def __init__(self, params):
        self.params = params

    def owned(self):
        return [(n, p, "muon") for n, p in self.params.items()]

    def _broadcast(self, active):
        pass


def make_params(device, shapes, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    return {f"w{i}": torch.nn.Parameter((torch.randn(s, device=device, generator=g) * 0.1).half(), requires_grad=False)
            for i, s in enumerate(shapes)}


def run_updates(device, interval=1, n=7, shapes=((1 << 22,), (3000, 700), (50,), (1 << 20,))):
    """n optimizer-step-like writes with an EMA update after each; returns (ema, params, reference averages)."""
    params = make_params(device, shapes)
    ema = WeightEMA(0.9, interval, FakeOpt(params))
    ref = {k: v.clone() for k, v in ema.avg.items()}
    weight = 1.0 - 0.9 ** interval
    g = torch.Generator(device=device).manual_seed(1)
    for step in range(1, n + 1):
        if device == "cuda":
            ema.guard()                              # what Trainer.train_step does before the optimizer step
        for p in params.values():                    # the "optimizer step": every weight changes
            p.data.add_(torch.randn(p.shape, device=device, generator=g).half() * 0.01)
        if step % interval == 0:
            snap = {k: p.detach().to("cpu", copy=True) for k, p in params.items()}   # synchronous reference snapshot
            for k in ref:
                ref[k].lerp_(snap[k].float(), weight)
        ema.update(step)
    ema.wait()
    return ema, params, ref


@pytest.mark.parametrize("interval", [1, 3])
def test_cpu_average_equals_the_synchronous_fold(interval):
    ema, _, ref = run_updates("cpu", interval, shapes=((4096,), (30, 40)))
    for k, v in ref.items():
        assert torch.equal(ema.avg[k], v), k


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
@pytest.mark.parametrize("interval", [1, 3])
def test_pinned_average_equals_the_synchronous_fold(interval):
    ema, _, ref = run_updates("cuda", interval)
    assert ema.updates == 7 // interval
    assert ema._pins is not None and all(b.is_pinned() for pins in ema._pins for b in pins.values())
    for k, v in ref.items():
        assert torch.equal(ema.avg[k], v), k


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_the_snapshot_is_the_weights_at_update_time():
    """Without the guard the next write could race the copy; with it the average folds exactly the weights at update time
    (a large tensor, so the copy is still in flight when the write is enqueued)."""
    params = make_params("cuda", [(1 << 26,)])
    ema = WeightEMA(0.5, 1, FakeOpt(params))
    before = params["w0"].detach().to("cpu", copy=True)
    avg0 = ema.avg["w0"].clone()
    ema.update(1)
    ema.guard()
    params["w0"].data.add_(5.0)                      # the write right behind the copy
    ema.wait()
    want = avg0.clone().lerp_(before.float(), 0.5)
    assert torch.equal(ema.avg["w0"], want)


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_state_dict_roundtrip_and_growth_attach():
    ema, params, ref = run_updates("cuda", 1, n=3, shapes=((1000,), (20, 30)))
    sd = ema.state_dict()
    fresh = WeightEMA(0.9, 1, FakeOpt(params))
    fresh.load_state_dicts([sd])
    assert fresh.updates == ema.updates
    for k in ref:
        assert torch.equal(fresh.avg[k], ref[k])
    # a growth: a new parameter joins, an old one leaves; the layout is rebuilt and the next update works
    new = dict(params)
    new["w_new"] = torch.nn.Parameter(torch.ones(77, device="cuda").half(), requires_grad=False)
    new.pop("w1")
    opt = FakeOpt(new)
    fresh.attach(opt)
    assert set(fresh.avg) == set(new) and float(fresh.avg["w_new"].mean()) == 1.0
    fresh.update(1)
    fresh.wait()
    assert float(fresh.avg["w_new"].mean()) == 1.0
