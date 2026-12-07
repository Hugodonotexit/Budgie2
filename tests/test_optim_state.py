"""Tests of the optimizer's state formats (train/opt_state.py): the int8 block codec, the per-row fp16 AdamW moments,
conversion on load, config validation, memory accounting, growth, quality on synthetic momentum, and a bit pin of the
default path. All of that runs on the CPU (reference path). The last section compares the fused kernels with their
reference twins and runs on a GPU, or on the CPU with TRITON_INTERPRET=1 (Triton's interpreter: no multiply-add
contraction, so bit equality there does not prove it for the V100 compile; tools/validate_opt_state.py checks that).
Sharded == unsharded and resume == uninterrupted for the new formats: test_train.py (STATE_CFGS)."""

import hashlib
import json
import math
import pathlib

import numpy as np
import pytest
import torch

from budgie2 import Budgie2Config, Budgie2ForCausalLM
from budgie2.train import fused_optim as F
from budgie2.train import growth, muon, opt_state, optim, synthetic, train
from budgie2.train.opt_state import Stored
from budgie2.train.train_config import load_config

GOLDEN = pathlib.Path(__file__).with_name("golden_optim_state.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
fused = pytest.mark.skipif(F.TRITON_ERROR is not None or not (torch.cuda.is_available() or F.INTERPRET),
                           reason="needs Triton and a GPU (or TRITON_INTERPRET=1)")

O_PROJ = "model.layers.0.mixer.o_proj.weight"
EMBED = "model.embed.adaptive.0.weight"
SHAPES = {O_PROJ: (96, 64), "model.layers.1.mixer.o_proj.weight": (96, 64), "model.layers.2.mixer.q_proj.weight": (64, 128),
          "model.layers.0.mixer.dt_bias": (40,), EMBED: (500, 24), "model.norm.weight": (64,)}


class Fake(torch.nn.Module):
    """A model of named fp16 parameters with a shape for every optimizer route (as tests/test_fused_optim.py)."""

    def __init__(self, shapes=SHAPES, seed=0, device="cpu"):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.p = {n: torch.nn.Parameter((torch.randn(s, generator=g) * 0.05).half().to(device)) for n, s in shapes.items()}

    def named_parameters(self, *a, **k):
        return iter(self.p.items())

    def parameters(self, *a, **k):
        return iter(self.p.values())

    def give_grads(self, step, scale=64.0):
        g = torch.Generator().manual_seed(1000 + step)
        for p in self.p.values():
            p.grad = (torch.randn(p.shape, generator=g) * 0.01 * scale).half().to(p.device)


def reference_cfg(**kw):
    kw.setdefault("fused_optimizer", False)
    return load_config("smoke", kw)


def run(model, cfg, steps, opt=None, start=0, active=None, lr=2e-3):
    opt = opt or optim.Optimizer(model, cfg)
    for s in range(start, start + steps):
        model.give_grads(s)
        opt.step(lr, 1.0 / 64, active)
    return opt


def heavy_tailed(shape, seed=0, scale=1e-3):
    """A row-envelope x column-envelope x Gaussian matrix: the structure of a real momentum matrix (its heavy tails)."""
    g = torch.Generator().manual_seed(seed)
    if len(shape) != 2:
        return torch.randn(shape, generator=g) * scale
    rows = torch.exp(torch.randn(shape[0], 1, generator=g))
    cols = torch.exp(torch.randn(1, shape[1], generator=g))
    return rows * cols * torch.randn(shape, generator=g) * scale


# ---------------------------------------------------------------------------------------------------- T1, T2: the codec
@pytest.mark.parametrize("block", opt_state.Q8_BLOCKS)
@pytest.mark.parametrize("numel", [1, 63, 64, 65, 1000, 64 * 1024 + 17])
def test_q8_codec_round_trip(numel, block):
    """T1. Catches: padding in the absmax, a scale off by 127 or 127^2, a sign error, a code of -128."""
    x = heavy_tailed((numel,), seed=numel + block) * torch.exp(3 * torch.randn(numel, generator=torch.Generator().manual_seed(1)))
    if numel > 3 * 128:
        x[128:256] = 0.0                                       # whole zero blocks for every block size
    buf = Stored.new((numel,), "int8", "cpu", block)
    opt_state.q8_put(buf, x)
    assert buf["q"].dtype == torch.int8 and buf["q"].shape == (numel,) and buf["a"].shape == (math.ceil(numel / block),)
    assert int(buf["b"]) == block and int(buf["q"].int().min()) >= -127 and int(buf["q"].int().max()) <= 127
    a = buf["a"].repeat_interleave(block)[:numel]
    assert torch.equal(buf["a"], torch.stack([c.abs().max() for c in x.split(block)]))
    err = (opt_state.q8_get(buf) - x).abs()
    assert bool((err <= 0.0079 * a).all()), float((err / a.clamp_min(1e-30)).max())
    top = (x.abs() == a) & (a > 0)
    assert bool(top.any()) and bool((buf["q"].int().abs()[top] == 127).all())
    if numel > 3 * 128:
        assert float(buf["a"][128 // block]) == 0.0 and not bool(buf["q"][128:256].any())
    # odd: encode(-x, u) == -encode(x, u)
    u = torch.rand(numel, generator=torch.Generator().manual_seed(2))
    pos, neg = (Stored.new((numel,), "int8", "cpu", block) for _ in range(2))
    opt_state.q8_put(pos, x, u)
    opt_state.q8_put(neg, -x, u)
    assert torch.equal(neg["q"], -pos["q"]) and torch.equal(neg["a"], pos["a"])
    # the padding of the last block does not leak: it equals the codec of the unpadded tail
    tail = numel - (numel - 1) // block * block
    alone = Stored.new((tail,), "int8", "cpu", block)
    opt_state.q8_put(alone, x[-tail:], u[-tail:])
    assert torch.equal(alone["q"], pos["q"][-tail:]) and torch.equal(alone["a"], pos["a"][-1:])


def test_q8_floor():
    """T1. A block whose absmax is under 1e-30 stores zeros (no denormal division); one above it does not."""
    buf = Stored.new((128,), "int8", "cpu", 64)
    x = torch.cat([torch.full((64,), 1e-35), torch.full((64,), 1e-29)])
    opt_state.q8_put(buf, x, torch.zeros(128))
    assert float(buf["a"][0]) == 0.0 and not bool(buf["q"][:64].any())
    assert float(buf["a"][1]) > 0 and bool((buf["q"][64:] == 127).all())
    assert not bool(opt_state.q8_get(buf)[:64].any())


def test_q8_stochastic_rounding_is_unbiased():
    """T2. Catches: rounding to nearest, neighbours taken in the sqrt domain (biased), a clamp error at codes 126 / 127."""
    values = [1e-6, 3e-5, 0.01, 0.3, 0.9, 0.995, -0.3, -3e-5]          # 3e-5 is below the smallest level 6.2e-5
    n = 20_000
    x = torch.zeros(n, 32)
    x[:, 0] = 1.0                                                       # sets a = 1 in every block
    x[:, 1:1 + len(values)] = torch.tensor(values)
    buf = Stored.new((n * 32,), "int8", "cpu", 32)
    opt_state.q8_put(buf, x, torch.rand(n * 32, generator=torch.Generator().manual_seed(0)))
    mean = opt_state.q8_get(buf).view(n, 32).double().mean(0)
    for i, v in enumerate(values, start=1):
        k = min(math.floor(math.sqrt(abs(v)) * 127), 126)
        gap = ((k + 1) ** 2 - k ** 2) / 127 ** 2
        assert abs(float(mean[i]) - v) <= 5 * gap / (2 * n ** 0.5) + 1e-9, (v, float(mean[i]))
    assert float(mean[0]) == 1.0


# ---------------------------------------------------------------------------------------------------- T3: seeds
def test_state_seed():
    """T3. Catches: a missing term of the seed, reuse of the weight stream's seed."""
    model, cfg = Fake(), reference_cfg()
    opt, again = optim.Optimizer(model, cfg), optim.Optimizer(model, cfg)
    s = opt.state_seed(O_PROJ, "m")
    assert s == again.state_seed(O_PROJ, "m") and 0 <= s <= 0x7FFFFFFF
    assert s != opt.rounding_seed(O_PROJ) & 0x7FFFFFFF
    assert s != opt.state_seed(O_PROJ, "v") and s != opt.state_seed(EMBED, "m")
    opt.step_count = 1
    assert s != opt.state_seed(O_PROJ, "m")
    other = optim.Optimizer(model, reference_cfg(update_rounding_seed=cfg.update_rounding_seed + 1))
    assert s != other.state_seed(O_PROJ, "m")


# ---------------------------------------------------------------------------------------------------- T6, T7: conversion
MUON_KINDS = [("float32", 64), ("float16", 64), ("int8", 32), ("int8", 64), ("int8", 128)]
ADAM_KINDS = [("float32", 64), ("float16", 64), ("float16_row", 64)]


def make_buffer(fmt, x):
    buf = Stored.new(x.shape, fmt[0], "cpu", fmt[1])
    Stored.put(buf, x)
    return buf


@pytest.mark.parametrize("kinds", [MUON_KINDS, ADAM_KINDS], ids=["muon", "adam"])
def test_conversion_matrix(kinds):
    """T6. Catches: KeyError 's' (today's fp16 -> fp32 load), a raw cast without rescaling, broadcasting, a wrong scale."""
    shape = (37, 70)
    x = heavy_tailed(shape, seed=5, scale=1e-9)                  # the absolute size of a real momentum
    for a in kinds:
        src = make_buffer(a, x)
        decoded = Stored.get(src, shape)
        for b in kinds:
            dst = Stored.new(shape, b[0], "cpu", b[1])
            changed = opt_state.load_buffer(dst, src, shape, "w.m")
            if a == b or (a[0] == b[0] != "int8"):
                assert changed is None and all(torch.equal(dst[k], src[k]) for k in src), (a, b)
                continue
            assert changed == (opt_state.format_name(src), opt_state.format_name(dst))
            want = make_buffer(b, decoded)
            assert all(torch.equal(dst[k], want[k]) for k in want), (a, b)
            got = Stored.get(dst, shape)
            if b[0] == "float32":
                assert torch.equal(got, decoded), (a, b)
            else:
                assert float((got - decoded).norm() / decoded.norm()) < (0.05 if b[0] == "int8" else 1e-3), (a, b)
    f16t = make_buffer(("float16", 64), x)
    plain = Stored.new(shape, "float32", "cpu")
    opt_state.load_buffer(plain, f16t, shape, "w.m")
    assert torch.equal(plain["v"], f16t["v"].float() * f16t["s"])
    scaled = Stored.new(shape, "float16", "cpu")
    opt_state.load_buffer(scaled, make_buffer(("float32", 64), x), shape, "w.m")
    assert float(scaled["s"]) == float(x.abs().max() / 16384.0) != 1.0


def test_q8_round_trip_through_fp32():
    """T6. q8 -> fp32 -> q8 at the same block size stays within the codec's bound of the first decode."""
    x = heavy_tailed((50, 41), seed=6)
    first = make_buffer(("int8", 64), x)
    back = Stored.new(x.shape, "int8", "cpu", 64)
    opt_state.load_buffer(back, make_buffer(("float32", 64), Stored.get(first, x.shape)), x.shape, "w.m")
    bound = 0.0079 * first["a"].repeat_interleave(64)[:x.numel()]
    assert bool(((opt_state.q8_get(back) - opt_state.q8_get(first)).abs() <= bound).all())


@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
@pytest.mark.parametrize("src,dst", [
    ({}, {"muon_state_dtype": "int8", "adam_state_dtype": "float16_row"}),
    ({"muon_state_dtype": "int8", "adam_state_dtype": "float16_row"}, {}),
    ({"adam_state_dtype": "float16"}, {"muon_state_dtype": "float32"}),
    ({"muon_state_dtype": "int8"}, {"muon_state_dtype": "int8", "muon_state_block": 32}),
])
def test_a_checkpoint_of_one_format_loads_into_another(optimizer, src, dst):
    """T6 through the optimizer: step, state_dict, load into the other format, compare the decoded values, step on."""
    model = Fake()
    old = run(model, reference_cfg(optimizer=optimizer, **src), 2)
    sd = old.state_dict()
    new = optim.Optimizer(model, reference_cfg(optimizer=optimizer, **dst))
    assert new.load_state_dicts([sd]) == [] and new.step_count == 2
    changed = 0
    for name, st in old.state.items():
        assert new.state[name]["t"] == st["t"]
        for k in ("m", "v", "nv"):
            if k not in st:
                continue
            shape = tuple(model.p[name].shape) if k != "nv" else (model.p[name].shape[0],)
            a, b = Stored.get(st[k], shape), Stored.get(new.state[name][k], shape)
            if opt_state.format_name(st[k]) == opt_state.format_name(new.state[name][k]):
                assert all(torch.equal(st[k][kk], new.state[name][k][kk]) for kk in st[k]), (name, k)
            else:
                changed += 1
                assert float((a - b).norm() / a.norm()) < 0.05, (name, k)
    assert changed and sum(new.converted.values()) == changed
    assert "converted on load" in new.describe()
    run(model, new.cfg, 1, opt=new, start=2)


def _broken(kind):
    def f(buf):
        if kind == "q":
            buf["q"] = buf["q"][:-1]
        elif kind == "a":
            buf["a"] = buf["a"][:1]                      # would broadcast
        elif kind == "r":
            buf["r"] = buf["r"][:1]
        elif kind == "s":
            buf["s"] = buf["s"].repeat(4)
        else:
            buf["v"] = buf["v"][:1]
    return f


@pytest.mark.parametrize("src,name,key,kind", [
    ({"muon_state_dtype": "int8"}, O_PROJ, "m", "q"), ({"muon_state_dtype": "int8"}, O_PROJ, "m", "a"),
    ({"adam_state_dtype": "float16_row"}, EMBED, "v", "r"), ({}, O_PROJ, "m", "s"), ({}, O_PROJ, "nv", "v")])
@pytest.mark.parametrize("same_format", [True, False])
def test_size_mismatches_raise(src, name, key, kind, same_format):
    """T7. Catches: a silent broadcast or a silent skip of a buffer that does not fit its parameter."""
    if key == "nv" and not same_format:
        pytest.skip("nv has one format")
    cfg = reference_cfg(optimizer="normuon", **src)
    sd = run(Fake(), cfg, 1).state_dict()
    _broken(kind)(sd["state"][name][key])
    dst = cfg if same_format else reference_cfg(optimizer="normuon", muon_state_dtype="float32")
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        optim.Optimizer(Fake(), dst).load_state_dicts([sd])


# ---------------------------------------------------------------------------------------------------- T8, T9, T10
@pytest.mark.parametrize("override", [
    {"muon_state_dtype": "int9"}, {"muon_state_dtype": "fp16"}, {"muon_state_block": 48}, {"adam_state_dtype": "int8"},
    {"adam_state_dtype": "fp32"}, {"adam_state_dtype": "float16_row", "adam_betas": [0.9, 0.999]}])
def test_config_validation(override):
    """T8. Catches: the silent fp16 fallback of an unknown name."""
    with pytest.raises(ValueError):
        load_config("smoke", override)
    cfg = reference_cfg()
    for k, v in override.items():
        setattr(cfg, k, v)
    with pytest.raises(ValueError):
        optim.Optimizer(Fake(), cfg)


def test_unknown_state_dtype_raises():
    with pytest.raises(ValueError, match="int4"):
        Stored.new((4, 4), "int4", "cpu")
    with pytest.raises(ValueError, match="int8"):
        load_config("smoke", {"adam_state_dtype": "int8"})
    assert load_config("smoke", {"adam_betas": [0.9, 0.999]}).muon_state_dtype == "float16"   # the guard is f16r's only


@pytest.mark.parametrize("block", opt_state.Q8_BLOCKS)
def test_state_bytes(block):
    """T9. The memory planner's number. Catches: a buffer left out or counted at the wrong width."""
    shapes = dict(SHAPES, **{"model.embed.adaptive.1.weight": (3, 8200), "model.layers.3.mixer.o_proj.weight": (33, 35)})
    opt = optim.Optimizer(Fake(shapes), reference_cfg(optimizer="normuon", muon_state_dtype="int8", muon_state_block=block,
                                                      adam_state_dtype="float16_row"))
    opt.init_state()
    want = 0
    for name, p, group in opt.owned():
        if group == "muon":
            want += p.numel() + 4 * math.ceil(p.numel() / block) + 4 + 4 * p.shape[0]      # q, a, b; NorMuon's nv
        elif p.dim() >= 2 and p.numel() // p.shape[0] <= 8192:
            want += 2 * (2 * p.numel() + 4 * p.shape[0])
        else:
            want += 2 * 4 * p.numel()
    assert opt.state_bytes() == want
    assert Stored.kind(opt.state["model.embed.adaptive.1.weight"]["m"]) == "f32"           # rows over 8192
    assert Stored.kind(opt.state["model.norm.weight"]["m"]) == "f32"                       # 1-D
    assert Stored.kind(opt.state[EMBED]["m"]) == "f16r"
    assert opt.adam_f32 == [3, 40 + 64 + 3 * 8200] and "kept fp32" in opt.describe()


def test_growth_keeps_the_buffers():
    """T10. Catches: a format lost (or a copy made) at a depth growth."""
    cfg = reference_cfg(muon_state_dtype="int8", adam_state_dtype="float16_row")
    model = Fake()
    old = run(model, cfg, 1)
    grown = Fake(dict(SHAPES, **{"model.layers.3.mixer.o_proj.weight": (96, 64)}))
    grown.p.update(model.p)
    new = optim.Optimizer(grown, cfg, owners=old.owner_map())
    new.adopt(old)
    new.init_state()
    for name, st in old.state.items():
        for k, buf in st.items():
            if isinstance(buf, dict):
                for kk, t in buf.items():
                    assert new.state[name][k][kk].data_ptr() == t.data_ptr(), (name, k, kk)
    st = new.state["model.layers.3.mixer.o_proj.weight"]
    assert Stored.kind(st["m"]) == "q8" and not bool(st["m"]["q"].any()) and new.step_count == 1


# ---------------------------------------------------------------------------------------------------- T11, T12: quality
def _direction(m):
    return muon.newton_schulz(m[None], 5, torch.float32)[0]


def test_q8_quality_on_synthetic_momentum():
    """T11 (the gate-A lines on the study's envelope model). Catches: far too large blocks, a linear grid, a bad codec."""
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        errs, coss = [], []
        for i, shape in enumerate(((128, 640), (320, 320), (256, 640))):
            m = heavy_tailed(shape, seed=20 + i, scale=1e-10)
            buf = Stored.new(shape, "int8", "cpu", 64)
            opt_state.q8_put(buf, m, torch.rand(m.numel(), generator=torch.Generator().manual_seed(i)))
            U, Uq = _direction(m), _direction(Stored.get(buf, shape))
            errs.append(float((Uq - U).norm() / U.norm()))
            coss.append(1 - float((Uq * U).sum() / (Uq.norm() * U.norm())))
        assert sum(errs) / len(errs) <= 0.07 and sum(coss) / len(coss) <= 3e-3, (errs, coss)
        # 150 steps of pure noise: the stored trajectory against the fp32 one
        beta, shape = 0.95, (128, 640)
        env = heavy_tailed(shape, seed=40, scale=1.0).abs() + 1e-3
        g = torch.Generator().manual_seed(41)
        sigma = env * 1e-10 / math.sqrt((1 - beta) / (1 + beta))
        ref = env * 1e-10 * torch.randn(shape, generator=g)
        buf = Stored.new(shape, "int8", "cpu", 64)
        opt_state.q8_put(buf, ref)
        late, energy = [], []
        for step in range(1, 151):
            grad = sigma * torch.randn(shape, generator=g)
            ref = torch.lerp(ref, grad, 1 - beta)
            c_ref = torch.lerp(ref, grad, 1 - beta)
            c = opt_state.q8_momentum(buf, grad.view(-1), 1 - beta, torch.rand(grad.numel(), generator=g)).view(shape)
            if step > 100 and step % 10 == 0:
                U, Uq = _direction(c_ref), _direction(c)
                late.append(float((Uq - U).norm() / U.norm()))
                energy.append(float(Stored.get(buf, shape).norm() / ref.norm()))
        assert sum(late) / len(late) <= 0.10, late
        assert 0.99 <= sum(energy) / len(energy) <= 1.01, energy
    finally:
        torch.set_num_threads(old)


def test_q8_training_loss_close_to_fp32():
    """T12. 30 steps of the tiny model: gross errors of the int8 momentum path show in the loss."""
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        ids = torch.from_numpy(synthetic.documents(np.random.default_rng(0), 4 * 64, 300, 1).reshape(4, 64))
        final = {}
        for dtype in ("float32", "int8"):
            torch.manual_seed(0)
            model = Budgie2ForCausalLM(Budgie2Config(**growth.model_kwargs(dict(synthetic.TINY_MODEL), 2)))
            opt = optim.Optimizer(model, load_config("smoke", {"model_config": synthetic.TINY_MODEL, "muon_state_dtype": dtype}))
            for _ in range(30):
                for p in model.parameters():
                    p.grad = None
                loss, _ = train.forward_loss(model, ids, ids, None, 0.0)
                loss.backward()
                _, _, coef = optim.grad_stats([p for p in model.parameters() if p.grad is not None], 1.0, 1.0)
                opt.step(1e-3, coef, {n for n, p in model.named_parameters() if p.grad is not None})
            final[dtype] = (loss.item(), opt)
        assert any(Stored.kind(st["m"]) == "q8" for st in final["int8"][1].state.values())
        assert abs(final["int8"][0] - final["float32"][0]) <= 0.06 * final["float32"][0], {k: v[0] for k, v in final.items()}
    finally:
        torch.set_num_threads(old)


# ---------------------------------------------------------------------------------------------------- T13: golden pin
# golden_digests() and its model use nothing newer than commit 2a175e4: golden_optim_state.json was generated by running
# this very function against that commit's code. It pins the DEFAULT formats on the reference path, bit for bit.
class GoldenModel(torch.nn.Module):
    SHAPES = {"model.layers.0.mixer.o_proj.weight": (48, 40), "model.layers.1.mixer.o_proj.weight": (48, 40),
              "model.layers.2.mixer.q_proj.weight": (40, 64), "model.layers.0.mixer.dt_bias": (24,),
              "model.embed.adaptive.0.weight": (100, 16), "model.norm.weight": (40,)}

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.p = {n: torch.nn.Parameter((torch.randn(s, generator=g) * 0.05).half()) for n, s in self.SHAPES.items()}

    def named_parameters(self, *a, **k):
        return iter(self.p.items())

    def parameters(self, *a, **k):
        return iter(self.p.values())


def golden_digests(optim, load_config):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        out = {}
        for name in ("muon", "normuon"):
            model = GoldenModel()
            cfg = load_config("smoke", {"optimizer": name, "fused_optimizer": False})
            opt = optim.Optimizer(model, cfg)
            for step in range(3):
                g = torch.Generator().manual_seed(100 + step)
                for p in model.p.values():
                    p.grad = (torch.randn(p.shape, generator=g) * 0.64).half()
                opt.step(2e-3, 1.0 / 64)
            sha = lambda t: hashlib.sha256(t.detach().contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
            for n, p in model.p.items():
                out[f"{name}|{n}|weight"] = sha(p)
            for n, st in opt.state_dict()["state"].items():
                for k, buf in st.items():
                    if isinstance(buf, dict):
                        for kk, t in buf.items():
                            out[f"{name}|{n}|{k}.{kk}"] = sha(t.reshape(-1))
        return out
    finally:
        torch.set_num_threads(old)


def test_default_path_is_bit_identical_to_the_previous_code():
    """T13. Catches: any change of the default formats' arithmetic, seeds or buffer layout (what a live run restarts on).
    The digests are of this machine's CPU kernels; regenerate from commit 2a175e4 if they differ on another one."""
    want = json.loads(GOLDEN.read_text())
    got = golden_digests(optim, load_config)
    assert sorted(got) == sorted(want)
    assert [k for k in want if got[k] != want[k]] == []


# ---------------------------------------------------------------------------------------------------- T14: fallbacks
@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_new_formats_step_without_kernels(monkeypatch, optimizer):
    """T14. Catches: an unavailable kernel crashing a run instead of using the reference path."""
    monkeypatch.setattr(F, "available", lambda *a, **k: False)
    model = Fake()
    before = {n: p.detach().clone() for n, p in model.p.items()}
    opt = run(model, load_config("smoke", {"optimizer": optimizer, "muon_state_dtype": "int8",
                                           "adam_state_dtype": "float16_row"}), 2)
    assert opt.fused and all(not torch.equal(p, before[n]) for n, p in model.p.items())


def test_a_failing_family_leaves_the_others_on(monkeypatch):
    """T14. The availability logic itself (the checks are stubbed: no kernel runs here)."""
    if F.TRITON_ERROR is not None:
        pytest.skip("no Triton")

    def broken(device):
        raise AssertionError("broken kernel")

    monkeypatch.setattr(F, "ENV_ENABLED", True)
    monkeypatch.setattr(F, "INTERPRET", True)
    monkeypatch.setattr(F, "_STATUS", {})
    monkeypatch.setattr(F, "_SELF_CHECKS", {"base": lambda d: None, "q8": broken, "f16r": lambda d: None})
    with pytest.warns(UserWarning, match="q8"):
        assert not F.available("cpu", "q8")
    assert F.available("cpu", "base") and F.available("cpu", "f16r") and not F.available("cpu", "q8")


# ==================================================================================================== fused kernels
def bits(t):
    return t.contiguous().view(-1).view(torch.uint8)


def fused_cfg(**kw):
    if DEV == "cpu":
        kw.setdefault("muon_ns_dtype", "float32")     # the reference path runs Newton-Schulz in fp32 on CPU tensors
    return load_config("smoke", kw)


@fused
@pytest.mark.parametrize("block", opt_state.Q8_BLOCKS)
@pytest.mark.parametrize("n", [1, 1000, 1025, 4096])
def test_f1_q8_kernel_equals_the_reference(n, block):
    """F1: codes, scales and the Nesterov input bit for bit over three steps from a nonzero state, given the same draws."""
    g = torch.Generator().manual_seed(n + block)
    for regime, (coef, zero) in enumerate([(1.0 / 64, False), (1.0, True), (1e-12, False), (1e-35, False), (1e3, False)]):
        ref = Stored.new((n,), "int8", DEV, block)
        if not zero:
            Stored.put(ref, (torch.randn(n, generator=g) * coef * 3).to(DEV), torch.rand(n, generator=g).to(DEV))
        buf = {k: t.clone() for k, t in ref.items()}
        for step in range(3):
            grad = torch.zeros(n) if zero else torch.randn(n, generator=g) * torch.exp(2 * torch.randn(n, generator=g))
            grad = grad.clamp(-6e4, 6e4).half().to(DEV)
            seed = 1000 * regime + step + 1
            dtype = torch.float16 if step % 2 == 0 else torch.float32
            out = torch.empty(n, dtype=dtype, device=DEV)
            F.muon_momentum_q8(grad, buf, coef, 0.95, out, seed)
            c = opt_state.q8_momentum(ref, grad.float() * coef, 1 - 0.95, F.uniform(n, seed, DEV))
            what = (n, block, regime, step)
            assert torch.equal(buf["q"], ref["q"]), (what, int((buf["q"] != ref["q"]).sum()))
            assert torch.equal(bits(buf["a"]), bits(ref["a"])), what
            assert torch.equal(bits(out), bits(c.to(dtype))), what
        if zero:
            assert not bool(buf["q"].any()) and not bool(buf["a"].any())


@fused
@pytest.mark.parametrize("rows,cols", [(1, 100), (5, 160), (13, 1024), (13, 100), (5, 8192), (13, 8192)])
def test_f2_f16r_kernel_equals_the_reference(rows, cols, monkeypatch):
    """F2: fp16 codes, row scales and weights bit for bit against the reference path (given the kernel's draws), and the
    weights against the fp32-moment kernel fed the decoded state."""
    orig = optim.stochastic_round_
    monkeypatch.setattr(optim, "stochastic_round_",
                        lambda dst, x, gen, noise=None: orig(dst, x, gen, noise=F.uniform(x.numel(), gen.initial_seed() & 0x7FFFFFFF,
                                                                                          x.device).view(x.shape)))
    g = torch.Generator().manual_seed(rows * 10_000 + cols)
    p0 = (torch.randn(rows, cols, generator=g) * 0.05).half().to(DEV)
    st = {k: Stored.new((rows, cols), "float16_row", DEV) for k in ("m", "v")}
    Stored.put(st["m"], (torch.randn(rows, cols, generator=g) * 1e-3).to(DEV))
    Stored.put(st["v"], (torch.rand(rows, cols, generator=g) * 1e-6).to(DEV))
    lr, wd, coef, step, eps = 1e-2, 0.1, 1.0 / 64, 4, 1e-8
    cfg = reference_cfg()
    opt = optim.Optimizer(Fake({EMBED: (rows, cols)}, device=DEV), cfg)
    fp32 = {k: Stored.get(st[k]) for k in st}                       # the base kernel's state: the decoded moments
    pk, pr, pb = p0.clone(), torch.nn.Parameter(p0.clone()), p0.clone()
    grad = (torch.randn(rows, cols, generator=g) * 0.64).half().to(DEV)
    grad[rows // 2] = 0                                              # a row without a gradient
    pr.grad = grad
    stk = {k: {kk: t.clone() for kk, t in st[k].items()} for k in st}
    seed = opt.rounding_seed(EMBED) & 0x7FFFFFFF
    F.adamw_f16r_sr(pk, grad, stk["m"], stk["v"], seed, coef, lr, wd, cfg.adam_betas, step, eps)
    opt._adamw_rows(pr, dict(st, t=step), lr, wd, coef, EMBED)       # updates st in place
    for k in ("m", "v"):
        for kk in ("v", "r"):
            assert torch.equal(bits(stk[k][kk]), bits(st[k][kk])), (k, kk)
    assert torch.equal(bits(pk), bits(pr.data))
    F.adamw_sr(pb, grad, fp32["m"], fp32["v"], seed, coef, lr, wd, cfg.adam_betas, step, eps)
    if DEV == "cpu":
        assert torch.equal(bits(pk), bits(pb))
    else:
        ulp = torch.exp2(torch.floor(torch.log2(pk.float().abs().clamp_min(2.0 ** -14)))) * 2.0 ** -10
        assert float((pk != pb).float().mean()) < 2e-3 and bool(((pk.float() - pb.float()).abs() <= 1.01 * ulp).all())


def decayed_rows(rows=8, cols=100):
    """AdamW state as the step-6999 checkpoint holds it in places: rows whose moments have decayed to fp32 denormals."""
    m, v = torch.full((rows, cols), 1e-5), torch.full((rows, cols), 1e-9)
    m[1], v[1] = 5.6e-45, 1.3e-44
    m[2], v[2] = 1e-36, 1e-36
    m[3], v[3] = 0.0, 0.0
    m[4], v[4] = 1e-29, 1e-29                    # just above the floor: kept
    return m, v


def test_f16r_rows_of_denormal_moments_stay_finite():
    """Catches: a row scale amax / 2^14 that underflows to 0 and turns the row into NaN (found on the real checkpoint)."""
    m, v = decayed_rows()
    for x in (m, v):
        buf = Stored.new(x.shape, "float16_row", "cpu")
        Stored.put(buf, x)
        got = Stored.get(buf)
        assert bool(torch.isfinite(got).all()) and bool((buf["r"] > 0).all())
        assert not bool(got[1:4].any()) and bool((got[4] > 0).all())
        torch.testing.assert_close(got[0], x[0], rtol=1e-3, atol=0)
    model = Fake({EMBED: (8, 100)})
    cfg = reference_cfg(adam_state_dtype="float16_row")
    opt = optim.Optimizer(model, cfg)
    opt.load_state_dicts([{"step": 6999, "state": {EMBED: {"t": 6999, "m": {"v": m}, "v": {"v": v}}}}])
    p = model.p[EMBED]
    p.grad = torch.zeros_like(p)
    for _ in range(2):
        opt.step(1e-3, 1.0)
    assert bool(torch.isfinite(p).all())
    assert all(bool(torch.isfinite(Stored.get(opt.state[EMBED][k])).all()) for k in ("m", "v"))


@fused
def test_f2_kernel_on_denormal_rows():
    """The kernel's floor equals the reference's: rows under it end as zero codes with scale 1, bit for bit."""
    rows, cols = 8, 100
    m, v = decayed_rows(rows, cols)
    ref = {k: Stored.new((rows, cols), "float16_row", DEV) for k in ("m", "v")}
    for k, x in (("m", m), ("v", v)):
        Stored.put(ref[k], x.to(DEV))
        for i in (1, 2):                                     # codes under a tiny scale: the update stays under the floor
            ref[k]["v"][i], ref[k]["r"][i] = 16384.0, 1e-44
    got = {k: {kk: t.clone() for kk, t in ref[k].items()} for k in ref}
    p = (torch.randn(rows, cols, generator=torch.Generator().manual_seed(0)) * 0.05).half().to(DEV)
    grad = torch.zeros_like(p)
    b1, b2, lr, wd, step, eps = 0.9, 0.95, 1e-3, 0.1, 7000, 1e-8
    pk = p.clone()
    F.adamw_f16r_sr(pk, grad, got["m"], got["v"], 3, 1.0, lr, wd, (b1, b2), step, eps)
    W, mm, vv = opt_state.adamw_update(p.float(), grad.float(), Stored.get(ref["m"]), Stored.get(ref["v"]), 1 - lr * wd,
                                       lr / (1 - b1 ** step), 1 - b1, b2, 1 - b2, 1 - b2 ** step, eps)
    Stored.put(ref["m"], mm)
    Stored.put(ref["v"], vv)
    want = torch.empty_like(p)
    optim.stochastic_round_(want, W, None, noise=F.uniform(p.numel(), 3, DEV).view(p.shape))
    assert bool(torch.isfinite(pk).all()) and torch.equal(bits(pk), bits(want))
    for k in ("m", "v"):
        for kk in ("v", "r"):
            assert torch.equal(bits(got[k][kk]), bits(ref[k][kk])), (k, kk)
        assert bool((got[k]["r"][1:4] == 1).all()) and not bool(got[k]["v"][1:4].any())


def test_f2_rows_too_wide_or_1d_stay_fp32():
    assert Stored.choose_adam((4, 8200), "float16_row") == "float32" and Stored.choose_adam((40,), "float16_row") == "float32"
    assert Stored.choose_adam((4, 8192), "float16_row") == "float16_row" and Stored.choose_adam((40,), "float16") == "float16"


@fused
def test_f3_state_draws_are_independent_of_the_weight_draws():
    opt = optim.Optimizer(Fake(), reference_cfg())
    n = 8192
    a = F.uniform(n, opt.rounding_seed(O_PROJ) & 0x7FFFFFFF, DEV)
    b = F.uniform(n, opt.state_seed(O_PROJ, "m"), DEV)
    assert not torch.equal(a, b)
    assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 5 / math.sqrt(n)


@fused
@pytest.mark.parametrize("adam", ["float32", "float16_row"])
@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_f4_whole_steps_equal_the_reference(optimizer, adam, monkeypatch):
    """F4: three steps on every route, the fused path against the reference path given the kernels' draws. The int8 and
    per-row buffers do not depend on Newton-Schulz and are bit-equal; the weights as in test_fused_optim.py."""
    kw = dict(optimizer=optimizer, muon_state_dtype="int8", adam_state_dtype=adam)
    calls = []
    for fn in ("muon_momentum_q8", "adamw_f16r_sr"):
        real = getattr(F, fn)
        monkeypatch.setattr(F, fn, lambda *a, _real=real, _fn=fn: (calls.append(_fn), _real(*a))[1])
    assert F.available(DEV, "base") and F.available(DEV, "q8") and F.available(DEV, "f16r")
    calls.clear()
    fm, rm = Fake(device=DEV), Fake(device=DEV)
    fo = run(fm, fused_cfg(**kw), 3)
    assert fo.fused and calls.count("muon_momentum_q8") == 9                # the fused kernels did run
    assert calls.count("adamw_f16r_sr") == (3 if adam == "float16_row" else 0)
    calls.clear()
    orig = optim.stochastic_round_
    monkeypatch.setattr(optim, "stochastic_round_",
                        lambda dst, x, gen, noise=None: orig(dst, x, gen, noise=F.uniform(x.numel(), gen.initial_seed() & 0x7FFFFFFF,
                                                                                          x.device).view(x.shape)))
    monkeypatch.setattr(optim, "state_noise", lambda n, seed, device: F.uniform(n, seed, device))
    ro = run(rm, fused_cfg(fused_optimizer=False, **kw), 3)
    assert not calls
    for n, p in fm.p.items():
        q = rm.p[n]
        assert float((p.view(torch.int16) != q.view(torch.int16)).float().mean()) < 2e-3, n
        ulp = torch.exp2(torch.floor(torch.log2(p.float().abs().clamp_min(2.0 ** -14)))) * 2.0 ** -10
        bound = 1.01 * ulp * 2
        if DEV == "cpu":
            bound = bound.clamp_min(5e-6)
        assert bool(((p.float() - q.float()).abs() <= bound).all()), n
    for n, st in fo.state.items():
        for k, buf in st.items():
            if not isinstance(buf, dict):
                continue
            other = ro.state[n][k]
            if Stored.kind(buf) in ("q8", "f16r"):
                for kk in buf:
                    assert torch.equal(bits(buf[kk]), bits(other[kk])), (n, k, kk)
            else:                                       # fp32 moments (base kernel) and NorMuon's nv
                torch.testing.assert_close(buf["v"], other["v"], rtol=2e-5 if k != "nv" else 1e-3, atol=1e-8)


@fused
@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_f5_resume_is_bit_exact(optimizer):
    kw = dict(optimizer=optimizer, muon_state_dtype="int8", adam_state_dtype="float16_row")
    cfg = fused_cfg(**kw)
    full, first, second = Fake(device=DEV), Fake(device=DEV), Fake(device=DEV)
    ofull = run(full, cfg, 4)
    sd = run(first, cfg, 2).state_dict()
    for n, p in second.p.items():
        p.data.copy_(first.p[n].data)
    o2 = optim.Optimizer(second, cfg)
    o2.load_state_dicts([sd])
    assert o2.step_count == 2 and o2.fused and not o2.converted
    run(second, cfg, 2, opt=o2, start=2)
    for n, p in full.p.items():
        assert torch.equal(p, second.p[n]), n
    for n, st in ofull.state.items():
        for k, buf in st.items():
            if isinstance(buf, dict):
                for kk, t in buf.items():
                    assert torch.equal(t, o2.state[n][k][kk]), (n, k, kk)


@fused
def test_f6_same_bits_whatever_else_is_stepped():
    cfg = fused_cfg(muon_state_dtype="int8")
    a = run(Fake(device=DEV), cfg, 2)
    b = run(Fake(device=DEV), cfg, 2, active={O_PROJ})              # alone, not batched with its same-shape neighbour
    for kk, t in a.state[O_PROJ]["m"].items():
        assert torch.equal(t, b.state[O_PROJ]["m"][kk]), kk
    small = Fake({O_PROJ: SHAPES[O_PROJ]}, device=DEV)              # an optimizer with a different tensor set
    c = run(small, cfg, 2)
    # (Fake draws its gradients in order and O_PROJ is first, so it sees the same ones)
    assert torch.equal(a.state[O_PROJ]["m"]["q"], c.state[O_PROJ]["m"]["q"])


@fused
@pytest.mark.parametrize("failure", ["raises", "garbage"])
def test_f7_a_broken_q8_kernel_falls_back(monkeypatch, failure):
    real = F.muon_momentum_q8

    def broken(grad, buf, grad_coef, beta, out, seed):
        if failure == "raises":
            raise RuntimeError("no such kernel")
        real(grad, buf, grad_coef, beta, out, seed)
        buf["q"].fill_(5)

    monkeypatch.setattr(F, "_STATUS", {})
    monkeypatch.setattr(F, "muon_momentum_q8", broken)
    model, ref_model = Fake(device=DEV), Fake(device=DEV)
    with pytest.warns(UserWarning, match=r"\(q8\) unavailable"):
        opt = run(model, fused_cfg(muon_state_dtype="int8"), 2)
    assert F.available(DEV, "base") and not F.available(DEV, "q8")
    assert bool((opt.state[O_PROJ]["m"]["q"] != 5).any())           # the reference path wrote the state
    run(ref_model, fused_cfg(muon_state_dtype="int8", fused_optimizer=False), 2)
    ro = run(Fake(device=DEV), fused_cfg(muon_state_dtype="int8", fused_optimizer=False), 2)
    assert torch.equal(opt.state[O_PROJ]["m"]["q"], ro.state[O_PROJ]["m"]["q"])
