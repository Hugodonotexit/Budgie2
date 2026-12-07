"""GPU tests of the fused optimizer kernels (train/fused_optim.py): the stochastic-rounding store equals the reference
bit for bit given the same random draws and is unbiased; AdamW, the Muon apply and the Muon momentum equal the reference
optimizer (same arithmetic, the reference given the kernels' draws) to fp32 rounding; multi-step trajectories match the
reference path's; a parameter rounds the same whichever others are stepped with it; a checkpointed state resumes bit for
bit. Runs on a GPU, or without one with TRITON_INTERPRET=1 in the environment (the same kernels on CPU tensors
through Triton's interpreter: slow, and it neither contracts multiply-adds nor shows what the V100 compile does); skipped
otherwise. The CPU suite (test_train.py) keeps running the reference path. The int8 and per-row formats: test_optim_state.py."""

import pytest
import torch

from budgie2.train import fused_optim as F
from budgie2.train import optim
from budgie2.train.train_config import load_config

pytestmark = pytest.mark.skipif(F.TRITON_ERROR is not None or not (torch.cuda.is_available() or F.INTERPRET),
                                reason="needs Triton and a GPU (or TRITON_INTERPRET=1)")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
INTERP = DEV == "cpu"


def reference_sr(x, seed):
    """optim.stochastic_round_ with the draws fused_optim makes for `seed`."""
    dst = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    optim.stochastic_round_(dst, x, None, noise=F.uniform(x.numel(), seed, x.device).view(x.shape))
    return dst


def hard_values(n=1 << 18, seed=0):
    """fp32 values over every fp16 regime: random scales across 16 decades, subnormals, the fp16 grid itself and its
    mid-points, powers of two and their neighbours (spacing changes there), zeros, the range edge, beyond it."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    scale = torch.exp2(torch.randint(-30, 17, (n,), device=DEV, generator=g).float())
    x = torch.randn(n, device=DEV, generator=g) * scale
    grid = torch.randn(4096, device=DEV, generator=g).half().float() * torch.exp2(torch.randint(-24, 15, (4096,), device=DEV, generator=g).float())
    pw = torch.exp2(torch.arange(-26, 16, device=DEV).float())
    edge = torch.cat([pw, -pw, pw * (1 + 2.0 ** -12), pw * (1 - 2.0 ** -13), -pw * (1 + 2.0 ** -12), -pw * (1 - 2.0 ** -13),
                      torch.tensor([0.0, -0.0, 65504.0, -65504.0, 65519.0, 65520.0, 1e9, -1e9, 2.0 ** -24 * 0.5, 2.0 ** -24 * 1.5,
                                    -(2.0 ** -25), 2.0 ** -25 * 1.01], device=DEV)])
    return torch.cat([x, grid, grid + torch.exp2(torch.floor(torch.log2(grid.abs().clamp_min(2.0 ** -24)))) * 2.0 ** -11, edge])


def test_sr_store_equals_the_reference_given_the_same_draws():
    x = hard_values()
    for seed in (1, 12345, 0x7FFFFFFF, 2 ** 20):
        dst = torch.empty(x.shape, dtype=torch.float16, device=DEV)
        F.sr_store(dst, x, seed)
        ref = reference_sr(x, seed)
        assert torch.equal(dst.view(torch.int16), ref.view(torch.int16)), seed


def test_sr_store_is_unbiased_and_lands_on_the_neighbours():
    for scale in (1.0, 3e-5) if INTERP else (1.0, 1e-3, 3e-5, 100.0):          # the full set takes ~11 min interpreted
        x = torch.randn(1 << 16, device=DEV) * scale
        acc = torch.zeros(x.shape, dtype=torch.float64, device=DEV)
        n = 24 if INTERP else 200
        dst = torch.empty(x.shape, dtype=torch.float16, device=DEV)
        for s in range(n):
            F.sr_store(dst, x, 100 + s)
            acc += dst.double()
        err = (acc / n - x.double())
        rn = (x.half().double() - x.double()).abs()
        ulp = torch.exp2(torch.floor(torch.log2(x.abs().clamp_min(2.0 ** -14)))) * 2.0 ** -10
        # one draw's variance is at most (ulp / 2)^2, so the mean of n draws of all elements has a z-score bound:
        assert float((err / ulp).abs().max()) < 6 / (2 * n ** 0.5) + 1e-6, scale
        z = float(err.sum() / ((ulp.double() ** 2 / 4 / n).sum().sqrt()))
        assert abs(z) < 4.0, (scale, z)
        assert float(rn.mean()) > 0
    d = torch.empty(1, dtype=torch.float16, device=DEV)
    F.sr_store(d, torch.full((1,), 1.0 + 2.0 ** -13, device=DEV), 9)
    assert float(d) in (1.0, 1.0 + 2.0 ** -10)
    exact = torch.tensor([0.5, 1.0, -2.0, 0.0, 65504.0, 1e9, -1e9], device=DEV)
    d = torch.empty(7, dtype=torch.float16, device=DEV)
    F.sr_store(d, exact, 1)
    assert d.tolist() == [0.5, 1.0, -2.0, 0.0, 65504.0, 65504.0, -65504.0]


def test_uniform_draws():
    a, b = F.uniform(1 << 20, 5, DEV), F.uniform(1 << 20, 5, DEV)
    c = F.uniform(1 << 20, 6, DEV)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert 0.0 <= float(a.min()) and float(a.max()) < 1.0
    assert abs(float(a.mean()) - 0.5) < 2e-3 and abs(float(a.var()) - 1 / 12) < 2e-3
    assert abs(float(torch.corrcoef(torch.stack([a, c]))[0, 1])) < 5e-3


# ---------------------------------------------------------------------------------------------------- optimizer level
class Fake(torch.nn.Module):
    """A model of named fp16 parameters with the shapes of every optimizer route: Muon matrices (two of one shape, so they
    batch), AdamW groups with and without decay, a 1-D scalar."""

    def __init__(self, seed=0, rows=96, cols=64):
        super().__init__()
        g = torch.Generator(device=DEV).manual_seed(seed)
        shapes = {"model.layers.0.mixer.o_proj.weight": (rows, cols), "model.layers.1.mixer.o_proj.weight": (rows, cols),
                  "model.layers.2.mixer.q_proj.weight": (cols, 2 * cols), "model.layers.0.mixer.dt_bias": (40,),
                  "model.embed.adaptive.0.weight": (500, 24), "model.norm.weight": (cols,)}
        self.p = {n: torch.nn.Parameter((torch.randn(s, device=DEV, generator=g) * 0.05).half()) for n, s in shapes.items()}

    def named_parameters(self, *a, **k):
        return iter(self.p.items())

    def parameters(self, *a, **k):
        return iter(self.p.values())

    def give_grads(self, step, scale=64.0):
        g = torch.Generator(device=DEV).manual_seed(1000 + step)
        for p in self.p.values():
            p.grad = (torch.randn(p.shape, device=DEV, generator=g) * 0.01 * scale).half()


def make_cfg(**kw):
    if INTERP:                                     # CPU: the reference path runs Newton-Schulz in fp32, so the stack must too
        kw.setdefault("muon_ns_dtype", "float32")
    return load_config("smoke", dict(kw))


def run(model, cfg, steps, lr=2e-3, opt=None, start=0, active=None):
    opt = opt or optim.Optimizer(model, cfg)
    for s in range(start, start + steps):
        model.give_grads(s)
        opt.step(lr, 1.0 / 64, active)
    return opt


@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_fused_steps_equal_the_reference_given_the_same_draws(optimizer, monkeypatch):
    """Three optimizer steps on every route: the fused path against the reference path whose rounding takes the kernels'
    draws. Moments agree to fp32 rounding (the reference lerps and divides with different instruction sequences); a weight
    can differ only where a value falls within fp32 rounding of a rounding threshold (rare), and then by one fp16 step."""
    def noisy(dst, x, gen, noise=None):
        n = x.numel()
        return orig(dst, x, gen, noise=F.uniform(n, gen.initial_seed() & 0x7FFFFFFF, x.device).view(x.shape))
    orig = optim.stochastic_round_
    cfg = make_cfg(optimizer=optimizer)
    fused_model, ref_model = Fake(), Fake()
    fused = run(fused_model, cfg, 3)
    assert fused.fused
    cfg_ref = make_cfg(optimizer=optimizer)
    cfg_ref.fused_optimizer = False
    monkeypatch.setattr(optim, "stochastic_round_", noisy)
    ref = run(ref_model, cfg_ref, 3)
    assert not ref.fused
    assert fused.step_count == ref.step_count == 3
    for n, p in fused_model.p.items():
        q = ref_model.p[n]
        differ = (p.view(torch.int16) != q.view(torch.int16))
        assert differ.float().mean() < 2e-3, (n, float(differ.float().mean()))
        step_apart = (p.float() - q.float()).abs()
        ulp = torch.exp2(torch.floor(torch.log2(p.float().abs().clamp_min(2.0 ** -14)))) * 2.0 ** -10
        bound = 1.01 * ulp * 2
        if INTERP:       # fp32 Newton-Schulz keeps the 1-ulp lerp difference that the GPU's fp16 one rounds away
            bound = bound.clamp_min(5e-6)
        assert bool((step_apart <= bound).all()), n
    for n, st in fused.state.items():
        for k, buf in st.items():
            if not isinstance(buf, dict):
                assert buf == ref.state[n][k]
                continue
            a, b = buf["v"], ref.state[n][k]["v"]
            if optim.Stored.kind(buf) == "f16t":  # fp16 momentum with its scale: scale to rounding, values to an fp16 step
                torch.testing.assert_close(buf["s"], ref.state[n][k]["s"], rtol=1e-5, atol=0)
                assert float((a.float() - b.float()).abs().max()) <= 2.0, (n, k)
                assert (a != b).float().mean() < 2e-3
            else:
                torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-8)


def test_momentum_kernel_equals_stored_reference():
    torch.manual_seed(0)
    for shape, zero_state in (((96, 64), False), ((70, 33), False), ((40, 40), True)):
        g = (torch.randn(shape, device=DEV) * 3).half()
        buf_ref = optim.Stored.new(shape, "float16", DEV)
        if not zero_state:
            optim.Stored.put(buf_ref, torch.randn(shape, device=DEV) * 0.2)
        buf_f = {k: v.clone() for k, v in buf_ref.items()}
        coef, beta = 1 / 64, 0.95
        gg = g.float().mul_(coef)
        m = optim.Stored.get(buf_ref).lerp_(gg, 1 - beta)
        optim.Stored.put(buf_ref, m)
        c_ref = torch.lerp(m, gg, 1 - beta).to(torch.float16)
        out = torch.empty(shape, dtype=torch.float16, device=DEV)
        F.muon_momentum(g, buf_f, coef, beta, out, torch.empty(g.numel(), device=DEV), torch.zeros(1, device=DEV))
        torch.testing.assert_close(buf_f["s"], buf_ref["s"], rtol=1e-6, atol=0)
        assert float((buf_f["v"].float() - buf_ref["v"].float()).abs().max()) <= 1.0
        assert (buf_f["v"] != buf_ref["v"]).float().mean() < 1e-3
        assert float((out.float() - c_ref.float()).abs().max()) <= float(c_ref.float().abs().max()) * 2.0 ** -10
    # an all-zero momentum and gradient keeps scale 1, as Stored.put does
    z = {"v": torch.zeros(16, dtype=torch.float16, device=DEV), "s": torch.full((), 3.0, device=DEV)}
    F.muon_momentum(torch.zeros(16, dtype=torch.float16, device=DEV), z, 1.0, 0.95, torch.empty(16, dtype=torch.float16, device=DEV),
                    torch.empty(16, device=DEV), torch.zeros(1, device=DEV))
    assert float(z["s"]) == 1.0 and float(z["v"].abs().max()) == 0.0


def test_trajectories_match_the_reference_path_in_distribution():
    """30 steps from the same start and the same gradients, fused vs native torch rounding (different random streams):
    the weights drift apart only by the (zero-mean) rounding noise, which is a few percent of the total movement."""
    cfg_f, cfg_r = make_cfg(), make_cfg()
    cfg_r.fused_optimizer = False
    mf, mr = Fake(), Fake()
    start = {n: p.detach().clone() for n, p in mf.p.items()}
    run(mf, cfg_f, 30)
    run(mr, cfg_r, 30)
    for n in start:
        moved_f, moved_r = mf.p[n].float() - start[n].float(), mr.p[n].float() - start[n].float()
        assert float(moved_f.abs().mean()) > 0
        diff = float((moved_f - moved_r).norm() / (moved_r.norm() + 1e-12))
        assert diff < 0.06, (n, diff)
        assert abs(float((moved_f.mean() - moved_r.mean()) / (moved_r.abs().mean() + 1e-12))) < 0.05, n


def test_a_parameter_rounds_the_same_whatever_is_stepped_with_it():
    """The rounding seed is (seed, step, name): stepping one AdamW parameter alone gives the very bits of stepping it in
    the full set (what lets a sharded step equal the unsharded one, and a resumed run equal the uninterrupted one)."""
    name = "model.layers.0.mixer.dt_bias"
    cfg = make_cfg()
    a, b = Fake(), Fake()
    run(a, cfg, 2)
    run(b, cfg, 2, active={name})
    assert torch.equal(a.p[name], b.p[name])
    c = Fake()
    opt = optim.Optimizer(c, cfg)
    assert opt.rounding_seed(name) != opt.rounding_seed("model.norm.weight")
    opt.step_count = 1
    assert opt.rounding_seed(name) != optim.Optimizer(c, cfg).rounding_seed(name)


@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_resume_is_bit_exact(optimizer):
    """2 steps, state_dict, a new optimizer loaded from it (and the weights copied), 2 more steps: identical to 4 steps in
    a row, every weight and every state buffer, on the fused path."""
    cfg = make_cfg(optimizer=optimizer)
    full, first = Fake(), Fake()
    ofull = run(full, cfg, 4)
    o1 = run(first, cfg, 2)
    sd = o1.state_dict()
    second = Fake()
    for n, p in second.p.items():
        p.data.copy_(first.p[n].data)
    o2 = optim.Optimizer(second, cfg)
    o2.load_state_dicts([sd])
    assert o2.step_count == 2 and o2.fused
    run(second, cfg, 2, opt=o2, start=2)
    for n, p in full.p.items():
        assert torch.equal(p, second.p[n]), n
    for n, st in ofull.state.items():
        for k, buf in st.items():
            if isinstance(buf, dict):
                for kk, vv in buf.items():
                    assert torch.equal(vv, o2.state[n][k][kk]), (n, k)


def test_switch_off_and_fallbacks(monkeypatch):
    cfg = make_cfg()
    cfg.fused_optimizer = False
    m = Fake()
    assert not optim.Optimizer(m, cfg).fused
    monkeypatch.setattr(F, "ENV_ENABLED", False)
    assert not optim.Optimizer(m, make_cfg()).fused and not F.available(DEV)
    monkeypatch.setattr(F, "ENV_ENABLED", True)
    assert F.available(DEV) and (F.INTERPRET or not F.available("cpu"))
    # fp16 AdamW moments and fp32 Muon momentum stay on the reference path; int8 momentum and per-row moments have kernels
    # of their own: all of them still step
    for kw in ({"adam_state_dtype": "float16"}, {"muon_state_dtype": "float32"}, {"muon_state_dtype": "int8"},
               {"adam_state_dtype": "float16_row"}):
        m = Fake()
        before = {n: p.detach().clone() for n, p in m.p.items()}
        run(m, make_cfg(**kw), 2)
        assert all(not torch.equal(p, before[n]) for n, p in m.p.items()), kw
