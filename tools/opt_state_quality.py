"""Numerical acceptance of the optimizer-state formats on a real checkpoint, CPU only (gate A of docs/training.md).

    CUDA_VISIBLE_DEVICES="" python tools/opt_state_quality.py --ckpt-dir <folder with rank*.pt> [--parts static,adam,drift,restart]

The checkpoint is only read. Its Muon momentum is fp16 + scale, so the "truth" for the int8 format is that; its AdamW
moments are exact fp32.
  static   the int8 codec (the repo's, stochastic rounding, fixed seed) on up to two Muon matrices per shape: error of m
           and of the Newton-Schulz direction U
  adam     float16_row on every AdamW tensor: error of the step direction d = (m / c1) / (sqrt(v / c2) + eps)
  drift    int8 momentum inside its own recursion on synthetic gradients with the matrix's row x column envelope
           (N: pure noise; S: a persistent signal + noise; R: the signal jumps, little noise), against the fp32 trajectory
  restart  the whole optimizer state loaded into the Optimizer: default formats (must be bit-equal) and int8 +
           float16_row (conversion error, peak host memory)
Every part prints PASS / FAIL against the gate; exit status 1 on a FAIL. It says nothing about training quality.
"""

import argparse
import glob
import importlib.util
import math
import os
import pathlib
import resource
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["budgie2"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["budgie2"])

import torch

from budgie2.train import muon, opt_state, optim
from budgie2.train.opt_state import Stored
from budgie2.train.train_config import load_config

FAILS = []


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def rank_files(folder):
    files = sorted(glob.glob(os.path.join(folder, "rank*.pt")))
    if not files:
        sys.exit(f"no rank*.pt in {folder}")
    return files


def entries(files):
    """(name, state entry) of every parameter, one rank file in memory at a time."""
    for f in files:
        part = torch.load(f, map_location="cpu", weights_only=False)["optimizer"]
        yield from part["state"].items()
        del part


def direction(m):
    return muon.newton_schulz(m[None], 5, torch.float32)[0]


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def worse(a, b):
    """max(a, b) that keeps a NaN: Python's max() would drop one and let a broken tensor PASS."""
    return b if b != b or b > a else a


def chosen_matrices(files):
    """Up to two Muon matrices per shape: {name: (decoded fp32 momentum)}."""
    by_shape = {}
    for name, st in entries(files):
        if "v" not in st and st["m"].get("v") is not None and st["m"]["v"].dim() == 2:
            by_shape.setdefault(tuple(st["m"]["v"].shape), []).append((name, {k: t.clone() for k, t in st["m"].items()}))
    out = []
    for shape, found in sorted(by_shape.items()):
        picks = [found[0]] + ([found[len(found) // 2]] if len(found) > 1 else [])
        out += [(name, Stored.get(buf)) for name, buf in picks]
    return out


# ---------------------------------------------------------------------------------------------------- static
def static(files, block, seed):
    mats = chosen_matrices(files)
    errs, coss, ms = [], [], []
    for i, (name, m) in enumerate(mats):
        buf = Stored.new(m.shape, "int8", "cpu", block)
        opt_state.q8_put(buf, m, torch.rand(m.numel(), generator=torch.Generator().manual_seed(seed + i)))
        q = Stored.get(buf, m.shape)
        U, Uq = direction(m), direction(q)
        errs.append(rel(Uq, U))
        coss.append(1 - float((Uq.double() * U.double()).sum() / (Uq.double().norm() * U.double().norm())))
        ms.append(rel(q, m))
        print(f"      {name} {tuple(m.shape)}: relFro(U) {errs[-1]:.4f}  1-cos {coss[-1]:.2e}  m relL2 {ms[-1]:.4f}", flush=True)
    mean = lambda x: sum(x) / len(x)
    report(f"static, int8 B{block}, {len(mats)} matrices (gate: relFro(U) mean <= 0.07, max <= 0.12, 1-cos <= 3e-3, m <= 2%)",
           mean(errs) <= 0.07 and max(errs) <= 0.12 and mean(coss) <= 3e-3 and mean(ms) <= 0.02,
           f"relFro(U) mean {mean(errs):.4f} max {max(errs):.4f} | 1-cos mean {mean(coss):.2e} | m relL2 mean {mean(ms):.4f} "
           f"(range {min(ms):.4f}-{max(ms):.4f})")


# ---------------------------------------------------------------------------------------------------- adam
def adam(files, cfg):
    b1, b2 = cfg.adam_betas
    worst, off, flushed, floored, count, kept, widths, broken = 0.0, 0, 0, 0, 0, [], {}, []
    for name, st in entries(files):
        if "v" not in st:
            continue
        m, v = st["m"]["v"].float(), st["v"]["v"].float()
        shape = tuple(m.shape)
        count += 1
        if len(shape) >= 2:
            widths[shape[1:]] = max(widths.get(shape[1:], 0), m.numel() // shape[0])
        if Stored.choose_adam(shape, "float16_row") != "float16_row":
            kept.append((name, shape))
            continue
        dec = []
        for x in (m, v):
            buf = Stored.new(shape, "float16_row", "cpu")
            Stored.put(buf, x)
            dec.append(Stored.get(buf))
        if not all(bool(torch.isfinite(x).all()) for x in dec):
            broken.append(name)
        c1, c2 = 1 - b1 ** st["t"], 1 - b2 ** st["t"]
        d = (m / c1) / ((v / c2).sqrt() + cfg.adam_eps)
        dq = (dec[0] / c1) / ((dec[1] / c2).sqrt() + cfg.adam_eps)
        r = rel(dq, d)
        worst = worse(worst, r)
        big = d.abs() > 0.05 * d.pow(2).mean().sqrt()
        n_off = int((((dq - d).abs() > 0.1 * d.abs()) & big).sum())
        off += n_off
        lost = (dec[1] == 0) & (v > 0)
        small_row = (v.reshape(shape[0], -1).amax(1) <= opt_state.ROW_FLOOR).view(-1, *([1] * (len(shape) - 1)))
        floored += int((lost & small_row).sum())
        flushed += int((lost & ~small_row).sum())
        if m.numel() > 1_000_000:
            print(f"      {name} {shape}: relL2(d) {r:.2e}, off by > 10%: {n_off}", flush=True)
    wide = [(n, s) for n, s in kept if len(s) >= 2]
    print(f"      {count} AdamW tensors; {len(kept)} stay fp32 ({len(kept) - len(wide)} 1-D, {len(wide)} with rows over "
          f"{opt_state.ROW_MAX_COLS}: {wide[:5]}); widest row {max(widths.values(), default=0)}", flush=True)
    report("adam float16_row (gate: relL2(d) <= 1e-3 on every tensor, no element off by > 10%, all finite)",
           worst <= 1e-3 and off == 0 and not broken,
           f"worst relL2(d) {worst:.2e}, elements off > 10%: {off}, v entries stored as zero: {floored} in rows under the {opt_state.ROW_FLOOR:g} floor and {flushed} elsewhere, non-finite: {broken[:3]}")


# ---------------------------------------------------------------------------------------------------- drift
def drift_one(m0, scenario, steps, every, block, beta, seed):
    rms = m0.pow(2).mean().sqrt()
    env = m0.pow(2).mean(1).sqrt()[:, None] * m0.pow(2).mean(0).sqrt()[None, :]
    env = env / env.pow(2).mean().sqrt()
    noise = env * rms / math.sqrt((1 - beta) / (1 + beta))                   # stationary rms of m = the snapshot's
    signal, sigma = {"N": (torch.zeros_like(m0), noise), "S": (m0, 0.5 * noise),
                     "R": (torch.roll(m0, 17, 0), 0.05 * noise)}[scenario]
    g = torch.Generator().manual_seed(seed)
    draws = torch.Generator().manual_seed(seed + 1)
    ref = m0.clone()
    buf = Stored.new(m0.shape, "int8", "cpu", block)
    opt_state.q8_put(buf, m0, torch.rand(m0.numel(), generator=draws))
    late = {"fro": [], "recovery": [], "energy": [], "unchanged": []}
    for t in range(1, steps + 1):
        grad = signal + sigma * torch.randn(m0.shape, generator=g)
        ref = torch.lerp(ref, grad, 1 - beta)
        c_ref = torch.lerp(ref, grad, 1 - beta)
        measure = t >= steps // 2 and t % every == 0
        before = Stored.get(buf, m0.shape) if measure else None
        c = opt_state.q8_momentum(buf, grad.view(-1), 1 - beta, torch.rand(m0.numel(), generator=draws)).view(m0.shape)
        if measure:
            q = Stored.get(buf, m0.shape)
            U, Uq = direction(c_ref), direction(c)
            late["fro"].append(rel(Uq, U))
            late["recovery"].append(float((q.double() * ref.double()).sum() / ref.double().pow(2).sum()))
            late["energy"].append(float(q.norm() / ref.norm()))
            late["unchanged"].append(float((q == before).float().mean()))
    return {k: sum(v) / len(v) for k, v in late.items()}


def drift(files, block, beta, seed, matrices, steps_scale):
    mats = sorted(chosen_matrices(files), key=lambda x: x[1].numel())
    picks = [mats[round(i * (len(mats) - 1) / max(1, matrices - 1))] for i in range(matrices)]
    for scenario, steps, every in (("N", 400, 50), ("S", 400, 50), ("R", 100, 10)):
        steps = max(20, int(steps * steps_scale))
        every = max(1, min(every, steps // 4))
        res = [drift_one(m, scenario, steps, every, block, beta, seed + 7 * i) for i, (_, m) in enumerate(picks)]
        mean = {k: sum(r[k] for r in res) / len(res) for k in res[0]}
        report(f"drift {scenario}, int8 B{block}, {len(picks)} matrices, {steps} steps (gate: relFro(U) <= 0.10, recovery 1 "
               "+- 0.005, energy 1 +- 0.01, unchanged <= 1%)",
               mean["fro"] <= 0.10 and abs(mean["recovery"] - 1) <= 0.005 and abs(mean["energy"] - 1) <= 0.01
               and mean["unchanged"] <= 0.01,
               f"late relFro(U) {mean['fro']:.4f}, recovery {mean['recovery']:.4f}, energy {mean['energy']:.4f}, unchanged "
               f"{100 * mean['unchanged']:.2f}%")


# ---------------------------------------------------------------------------------------------------- restart
class Shell(torch.nn.Module):
    """Parameters with the checkpoint's names and shapes (their values are never read)."""

    def __init__(self, shapes):
        super().__init__()
        self.p = {n: torch.nn.Parameter(torch.empty(s, dtype=torch.float16)) for n, s in shapes.items()}

    def named_parameters(self, *a, **k):
        return iter(self.p.items())

    def parameters(self, *a, **k):
        return iter(self.p.values())


def model_shapes(blocks):
    """{name: shape} of the optimizer's parameters of the stage-1 model at `blocks` blocks (built on the meta device)."""
    from budgie2.configuration_budgie2 import Budgie2Config
    from budgie2.modeling_budgie2 import Budgie2ForCausalLM
    from budgie2.train import growth, train
    cfg = load_config("1")
    with torch.device("meta"):
        model = Budgie2ForCausalLM(Budgie2Config(**growth.model_kwargs(train.base_model_kwargs(cfg), blocks)))
    return {n: tuple(p.shape) for n, p, _ in optim.route(model)}


def restart(files, blocks, block):
    parts = [torch.load(f, map_location="cpu", weights_only=False)["optimizer"] for f in files]
    saved = {n: st for p in parts for n, st in p["state"].items()}
    shapes = {n: tuple(st["m"]["v"].shape) for n, st in saved.items()}
    real = model_shapes(blocks)
    foreign = [n for n, s in shapes.items() if real.get(n) != s]
    missing = sorted(set(real) - set(shapes))
    report(f"restart: every saved tensor is a parameter of the {blocks}-block model with that shape", not foreign,
           f"{len(shapes)} saved; not in the model: {foreign[:4]}; model parameters without saved state: {len(missing)} "
           f"{missing[:3]}")
    shell = Shell({n: shapes[n] for n in real if n in shapes})
    for label, kw in (("default formats", {}), (f"int8 B{block} + float16_row", {"muon_state_dtype": "int8", "muon_state_block": block,
                                                                                "adam_state_dtype": "float16_row"})):
        opt = optim.Optimizer(shell, load_config("1", dict(kw, fused_optimizer=False)))
        fresh = opt.load_state_dicts(parts)
        print(f"      {opt.describe()}", flush=True)
        if not kw:
            bad = [f"{n}.{k}.{kk}" for n, st in opt.state.items() for k, buf in st.items() if isinstance(buf, dict)
                   for kk, t in buf.items() if t.dtype != saved[n][k][kk].dtype or not torch.equal(t, saved[n][k][kk])]
            bad += [f"{n}.t" for n, st in opt.state.items() if st["t"] != saved[n]["t"]]
            report(f"restart, {label}: every buffer bit-equal to the file", not bad and not fresh and not opt.converted,
                   f"step {opt.step_count}, state {opt.state_bytes() / 2 ** 30:.3f} GiB; differing: {bad[:4]}")
        else:
            worst = {"muon m": 0.0, "adam m": 0.0, "adam v": 0.0}
            for n, st in opt.state.items():
                for k in ("m", "v"):
                    if k not in st:
                        continue
                    old = Stored.get(saved[n][k], shapes[n])
                    key = f"{'adam' if 'v' in st else 'muon'} {k}"
                    worst[key] = worse(worst[key], rel(Stored.get(st[k], shapes[n]), old))
            report(f"restart, {label}: loads, Muon relative dequantization error <= 0.02",
                   not fresh and worst["muon m"] <= 0.02 and all(v == v for v in worst.values()),
                   f"worst per-tensor relative error {', '.join(f'{k} {v:.2e}' for k, v in worst.items())}; state "
                   f"{opt.state_bytes() / 2 ** 30:.3f} GiB")
        del opt
    print(f"      peak host memory of this process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GiB "
          "(all rank files loaded, one optimizer state, no weights)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", required=True, help="folder holding rank*.pt (read only)")
    ap.add_argument("--parts", default="static,adam,drift,restart")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=1, help="restart: the checkpoint's depth")
    ap.add_argument("--matrices", type=int, default=4, help="drift: matrices, spread over the sizes")
    ap.add_argument("--steps-scale", type=float, default=1.0, help="drift: multiplier of the 400 / 400 / 100 steps")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    files, cfg = rank_files(args.ckpt_dir), load_config("1")
    for part in args.parts.split(","):
        if part == "static":
            static(files, args.block, args.seed)
        elif part == "adam":
            adam(files, cfg)
        elif part == "drift":
            drift(files, args.block, cfg.muon_momentum, args.seed, args.matrices, args.steps_scale)
        elif part == "restart":
            restart(files, args.blocks, args.block)
        else:
            sys.exit(f"unknown part {part!r}")
    print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
