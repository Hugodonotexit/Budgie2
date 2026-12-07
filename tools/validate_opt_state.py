"""One-command validation of the optimizer-state formats (train/opt_state.py) and their fused kernels on a GPU.

    # on a free V100 (nvidia-smi index N; takes /tmp/claude-1000/budgie2-gpu<N>.lock and exits if it is held):
    /home/hugo/aienv/bin/python tools/validate_opt_state.py --gpu N [--ckpt-dir <folder with copies of rank*.pt>]
    # no GPU at all: CPU tensors through the Triton interpreter (tiny sizes; timings and part D mean nothing there):
    CUDA_VISIBLE_DEVICES="" TRITON_INTERPRET=1 OMP_NUM_THREADS=6 /home/hugo/aienv/bin/python tools/validate_opt_state.py --interpret

Parts, each printing PASS / FAIL / SKIP lines; exit status 1 when anything FAILs:
  0  tests/test_fused_optim.py and tests/test_optim_state.py in a pytest subprocess (the fused tests F1-F7 included)
  A  kernels against their reference twins given the kernels' random draws, at real sizes: bit equality first; if the
     compiled code differs, the fallback criterion (scales to 1e-6 relative, codes within one step on < 1e-3 of the
     entries, weights within 2 fp16 steps on < 2e-3) and the line says which applied. The old formats as a regression.
  B  convergence on a small synthetic problem (residual linear teacher-student, several seeds): a smoke test, NOT gate B
  C  time of Optimizer.step on one rank's third of the 10-block model (--frac of it), state bytes and peak memory;
     int8 fused must not be more than 10% slower than today's fused fp16
  D  real fp16-state rank files loaded into an int8 / float16_row optimizer on the device (needs --ckpt-dir)

Arms: ref32 (reference path, fp32 state), ref16 (reference, today's formats), fused16 (today's default), q8 (int8
momentum, reference), q8f (int8, fused), a16r (fused, fp16 momentum + float16_row AdamW).
"""

import argparse
import fcntl
import importlib.util
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, help="nvidia-smi index (PCI order) of the card to test on; takes its lock")
    ap.add_argument("--interpret", action="store_true", help="CPU tensors through the Triton interpreter (needs TRITON_INTERPRET=1 in the environment)")
    ap.add_argument("--lock-dir", default="/tmp/claude-1000")
    ap.add_argument("--dry-run", action="store_true", help="take the lock, print the plan, stop")
    ap.add_argument("--parts", default="0ABCD")
    ap.add_argument("--arms", default="ref32,ref16,fused16,q8,q8f,a16r")
    ap.add_argument("--steps", type=int, help="part B steps (default 400; interpreter 20)")
    ap.add_argument("--seeds", type=int, help="part B seeds (default 3; interpreter 2)")
    ap.add_argument("--dim", type=int, help="part B width (default 256; interpreter 64)")
    ap.add_argument("--tol", type=float, default=0.05, help="part B: an arm passes when its mean final loss <= (1 + tol) x ref32's + 2 sd")
    ap.add_argument("--frac", default="0.15,1.0", help="part C: fractions of ONE RANK's third of the 10-block model, comma separated")
    ap.add_argument("--ckpt-dir", help="part D: folder with COPIES of rank*.pt in the fp16 formats (read only)")
    ap.add_argument("--blocks", type=int, default=1, help="part D: the depth of that checkpoint")
    return ap.parse_args()


args = parse()
args.steps = args.steps or (20 if args.interpret else 400)
args.seeds = args.seeds or (2 if args.interpret else 3)
args.dim = args.dim or (64 if args.interpret else 256)
if args.interpret:
    assert os.environ.get("TRITON_INTERPRET") == "1", "--interpret needs TRITON_INTERPRET=1 in the environment (read at triton import)"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
elif args.gpu is None:
    sys.exit("give --gpu <nvidia-smi index> (or --interpret): this script never picks a card itself")
else:
    os.makedirs(args.lock_dir, exist_ok=True)
    LOCK = open(os.path.join(args.lock_dir, f"budgie2-gpu{args.gpu}.lock"), "w")      # held until the process exits
    try:
        fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"GPU {args.gpu} is locked by another job ({LOCK.name}): not starting")      # status 1; run_stage.sh uses 3
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
if args.dry_run:
    print(f"dry run: would run parts {args.parts} arms {args.arms} on {'CPU interpreter' if args.interpret else 'GPU ' + str(args.gpu)}")
    sys.exit(0)

if "budgie2" not in sys.modules:
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["budgie2"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["budgie2"])

import torch

from budgie2.train import fused_optim as F
from budgie2.train import opt_state, optim
from budgie2.train.opt_state import Stored
from budgie2.train.train_config import load_config

DEV = "cpu" if args.interpret else "cuda"
FAILS = []


def report(part, name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {part} {name} {detail}", flush=True)
    if not ok:
        FAILS.append((part, name))


def skip(part, name, why):
    print(f"[SKIP] {part} {name}: {why}", flush=True)


# ---------------------------------------------------------------------------------------------------- arms
ARMS = {"ref32": dict(fused_optimizer=False, muon_state_dtype="float32"),
        "ref16": dict(fused_optimizer=False),
        "fused16": dict(),
        "q8": dict(fused_optimizer=False, muon_state_dtype="int8"),
        "q8f": dict(muon_state_dtype="int8"),
        "a16r": dict(adam_state_dtype="float16_row")}
if args.interpret:
    for a in ARMS.values():                    # CPU: the reference path runs Newton-Schulz in fp32, so the stack must too
        a["muon_ns_dtype"] = "float32"


def make_cfg(arm, **extra):
    return load_config("smoke", dict(ARMS[arm], **extra))


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def reference_draws():
    """Make the reference path use the kernels' draws (and one chunk per tensor, so the draw index is the element's)."""
    saved = optim.stochastic_round_, optim.state_noise, optim.ADAM_CHUNK

    def noisy(dst, x, gen, noise=None):
        return saved[0](dst, x, gen, noise=F.uniform(x.numel(), gen.initial_seed() & 0x7FFFFFFF, x.device).view(x.shape))

    optim.stochastic_round_ = noisy
    optim.state_noise = lambda n, seed, device: F.uniform(n, seed, device)
    optim.ADAM_CHUNK = 1 << 40

    def restore():
        optim.stochastic_round_, optim.state_noise, optim.ADAM_CHUNK = saved
    return restore


# ---------------------------------------------------------------------------------------------------- part 0
def part0():
    env = dict(os.environ)                     # the card's CUDA_VISIBLE_DEVICES, or the interpreter's environment
    cmd = [sys.executable, "-m", "pytest", str(ROOT / "tests" / "test_fused_optim.py"), str(ROOT / "tests" / "test_optim_state.py"),
           "-q", "-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning"]
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=str(ROOT))
    lines = r.stdout.strip().splitlines()
    if r.returncode:
        print("\n".join(l for l in lines if l.startswith(("FAILED", "ERROR")) or l.startswith("E "))[-4000:])
    report("0", "tests/test_fused_optim.py + tests/test_optim_state.py", r.returncode == 0,
           f"({time.time() - t:.0f} s) {lines[-1] if lines else r.stderr[-300:]}")


# ---------------------------------------------------------------------------------------------------- part A
def load_test_module():
    spec = importlib.util.spec_from_file_location("budgie2_tests_fused", ROOT / "tests" / "test_fused_optim.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.DEV = DEV                                # the test helpers read this global at call time
    return m


def bit_equal(a, b):
    return torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8))


def buffers_agree(got, want):
    """(bit-exact, within the fallback criterion, text) of two state buffers of the int8 or per-row format."""
    exact = all(bit_equal(got[k], want[k]) for k in got)
    if exact:
        return True, True, ""
    ok, notes = True, []
    for k in got:
        if k in ("a", "r", "s"):
            same = torch.allclose(got[k], want[k], rtol=1e-6, atol=0)
            ok &= same
            if not bit_equal(got[k], want[k]):
                notes.append(f"{k}: scales differ ({'within' if same else 'beyond'} 1e-6)")
        elif k in ("q", "v") and got[k].dtype != torch.float32:
            ints = torch.int8 if got[k].dtype == torch.int8 else torch.int16
            diff = (got[k].contiguous().view(ints).int() - want[k].contiguous().view(ints).int()).abs()
            frac = float((diff != 0).float().mean())
            ok &= int(diff.max()) <= 1 and frac < 1e-3
            if frac:
                notes.append(f"{k}: {frac:.2e} differ, max {int(diff.max())} steps")
        else:
            ok &= bit_equal(got[k], want[k])
    return False, bool(ok), "; ".join(notes)


def weights_agree(p, q, steps=2.02):
    ulp = torch.exp2(torch.floor(torch.log2(p.float().abs().clamp_min(2.0 ** -14)))) * 2.0 ** -10
    frac = float((p.view(torch.int16) != q.view(torch.int16)).float().mean())
    return frac, float(((p.float() - q.float()).abs() / ulp).max())


def regime(exact, ok, note):
    return "bit-exact" if exact else f"{'fallback criterion' if ok else 'beyond the fallback criterion'}: {note}"


def part_a_q8():
    n = 1000 + 25 if args.interpret else (1 << 22) + 17
    for block in opt_state.Q8_BLOCKS:
        g = torch.Generator(device=DEV).manual_seed(block)
        exact_all, ok_all, notes = True, True, []
        ref = Stored.new((n,), "int8", DEV, block)
        Stored.put(ref, torch.randn(n, device=DEV, generator=g) * 1e-3, torch.rand(n, device=DEV, generator=g))
        buf = {k: t.clone() for k, t in ref.items()}
        for step, coef in enumerate((1.0 / 64, 1e-12, 1e-35, 1e3, 1.0)):
            grad = (torch.randn(n, device=DEV, generator=g) * 3).half()
            grad[: n // 8] = 0
            out = torch.empty(n, dtype=torch.float16, device=DEV)
            F.muon_momentum_q8(grad, buf, coef, 0.95, out, step + 1)
            c = opt_state.q8_momentum(ref, grad.float() * coef, 1 - 0.95, F.uniform(n, step + 1, DEV)).half()
            sync()
            exact, ok, note = buffers_agree(buf, ref)
            if not bit_equal(out, c):
                exact = False
                far = float((out.float() - c.float()).abs().nan_to_num().max())
                limit = float(c.float().nan_to_num().abs().max()) * 2.0 ** -10
                ok &= far <= limit
                note += f"; Nesterov input differs by up to {far:.2e}"
            exact_all, ok_all = exact_all and exact, ok_all and ok
            if note:
                notes.append(f"step {step}: {note}")
            buf = {k: t.clone() for k, t in ref.items()}
        report("A", f"q8 momentum kernel, B{block}, n {n}, 5 regimes", ok_all, regime(exact_all, ok_all, " | ".join(notes)))


def part_a_f16r():
    shapes = ((13, 100), (5, 1024), (3, 8192)) if args.interpret else ((87127, 160), (28672, 320), (12288, 1280), (13, 100), (64, 8192))
    name = "model.embed.adaptive.0.weight"
    for rows, cols in shapes:
        g = torch.Generator(device=DEV).manual_seed(rows + cols)
        p0 = (torch.randn(rows, cols, device=DEV, generator=g) * 0.05).half()
        ref = {k: Stored.new((rows, cols), "float16_row", DEV) for k in ("m", "v")}
        Stored.put(ref["m"], torch.randn(rows, cols, device=DEV, generator=g) * 1e-3)
        Stored.put(ref["v"], torch.rand(rows, cols, device=DEV, generator=g) * 1e-6)
        got = {k: {kk: t.clone() for kk, t in ref[k].items()} for k in ref}
        grad = (torch.randn(rows, cols, device=DEV, generator=g) * 0.64).half()
        pk, pr = p0.clone(), torch.nn.Parameter(p0.clone())
        pr.grad = grad
        shell = Shell({name: (rows, cols)})
        cfg = make_cfg("a16r", fused_optimizer=False)
        opt = optim.Optimizer(shell, cfg)
        lr, wd, step = 1e-2, 0.1, 4
        F.adamw_f16r_sr(pk, grad, got["m"], got["v"], opt.rounding_seed(name) & 0x7FFFFFFF, 1.0 / 64, lr, wd, cfg.adam_betas,
                        step, cfg.adam_eps)
        restore = reference_draws()
        try:
            opt._adamw_rows(pr, dict(ref, t=step), lr, wd, 1.0 / 64, name)
        finally:
            restore()
        sync()
        exact, ok, notes = True, True, []
        for k in ("m", "v"):
            e, o, note = buffers_agree(got[k], ref[k])
            exact, ok = exact and e, ok and o
            notes += [f"{k}: {note}"] if note else []
        frac, far = weights_agree(pk, pr.data)
        if frac:
            exact = False
            ok &= frac < 2e-3 and far <= 2.02
            notes.append(f"weights: {frac:.2e} differ, max {far:.1f} fp16 steps")
        report("A", f"f16r AdamW kernel, {rows} x {cols}", ok, regime(exact, ok, " | ".join(notes)))


def part_a_steps():
    T = load_test_module()
    for arm, extra in (("fused16", {}), ("q8f", {}), ("a16r", {}), ("q8f", {"adam_state_dtype": "float16_row"})):
        for opt_name in ("muon", "normuon"):
            label = f"{arm}{' + float16_row' if extra else ''} {opt_name}: 3 whole steps, fused == reference (same draws)"
            fm, rm = T.Fake(), T.Fake()
            fo = T.run(fm, make_cfg(arm, optimizer=opt_name, **extra), 3)
            cr = make_cfg(arm, optimizer=opt_name, **extra)
            cr.fused_optimizer = False
            restore = reference_draws()
            try:
                ro = T.run(rm, cr, 3)
            finally:
                restore()
            sync()
            frac, far = 0.0, 0.0
            for name, p in fm.p.items():
                f, d = weights_agree(p, rm.p[name])
                frac, far = max(frac, f), max(far, d)
            bad, exact = [], True
            for name, st in fo.state.items():
                for k, buf in st.items():
                    if not isinstance(buf, dict):
                        continue
                    rb = ro.state[name][k]
                    kind = Stored.kind(buf)
                    if kind in ("q8", "f16r"):
                        e, o, note = buffers_agree(buf, rb)
                        exact &= e
                        if not o:
                            bad.append(f"{name}.{k}: {note}")
                    elif kind == "f16t":                    # today's tolerance (tests/test_fused_optim.py)
                        if (not torch.allclose(buf["s"], rb["s"], rtol=1e-5, atol=0)
                                or float((buf["v"].float() - rb["v"].float()).abs().max()) > 2.0
                                or float((buf["v"] != rb["v"]).float().mean()) >= 2e-3):
                            bad.append(f"{name}.{k}")
                    elif not torch.allclose(buf["v"], rb["v"], rtol=1e-3 if k == "nv" else 2e-5, atol=1e-8):
                        bad.append(f"{name}.{k}")
            limit = 100.0 if args.interpret else 2.02     # CPU fp32 Newton-Schulz keeps the 1-ulp lerp difference
            detail = f"weights differing {frac:.2e}, max {far:.1f} fp16 steps; "
            if any(Stored.kind(st["m"]) in ("q8", "f16r") for st in fo.state.values()):
                detail += f"new-format state {'bit-exact' if exact else 'not bit-exact'}; "
            report("A", label, frac < 2e-3 and far <= limit and not bad, detail + f"state out of tolerance: {bad[:3] or 'none'}")


def partA():
    T = load_test_module()
    x = T.hard_values(1 << 12 if args.interpret else 1 << 18)
    ok = True
    for seed in (1, 12345, 0x7FFFFFFF):
        dst = torch.empty(x.shape, dtype=torch.float16, device=DEV)
        F.sr_store(dst, x, seed)
        ok &= torch.equal(dst.view(torch.int16), T.reference_sr(x, seed).view(torch.int16))
    report("A", f"sr_store == reference given the same draws, bitwise ({x.numel()} hard values x 3 seeds)", ok)
    if F.available(DEV, "q8"):
        part_a_q8()
    if F.available(DEV, "f16r"):
        part_a_f16r()
    part_a_steps()


# ---------------------------------------------------------------------------------------------------- part B
class Student(torch.nn.Module):
    """y = g * (x + sum_l  W_l x / sqrt(L)) with fp16 W_l (Muon matrices), an fp16 gain g (AdamW) and an AdamW 'embedding'
    matrix E (rows -> features): the routes of the real model at toy size."""

    def __init__(self, dim, layers, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.p = {f"model.layers.{i}.mixer.o_proj.weight": torch.nn.Parameter((torch.randn(dim, dim, generator=g) * 0.02).half().to(DEV))
                  for i in range(layers)}
        self.p["model.norm.weight"] = torch.nn.Parameter(torch.ones(dim).half().to(DEV))
        self.p["model.embed.adaptive.0.weight"] = torch.nn.Parameter((torch.randn(64, dim, generator=g) * 0.1).half().to(DEV))

    def named_parameters(self, *a, **k):
        return iter(self.p.items())

    def parameters(self, *a, **k):
        return iter(self.p.values())

    def forward(self, ids, w):
        h = w["model.embed.adaptive.0.weight"][ids]
        mats = [v for k, v in w.items() if ".o_proj." in k]
        for m in mats:
            h = h + h @ m.T / len(mats) ** 0.5
        return h * w["model.norm.weight"]


def partB(arms):
    dim, layers, scale = args.dim, 3, 64.0
    results = {}
    for arm in arms:
        finals = []
        for seed in range(args.seeds):
            teacher = Student(dim, layers, 1000 + seed)
            tw = {k: v.detach().float() * (1.0 + 0.5 * (k.startswith("model.layers"))) for k, v in teacher.p.items()}   # a different target
            model = Student(dim, layers, seed)
            opt = optim.Optimizer(model, make_cfg(arm))
            gen = torch.Generator().manual_seed(7 + seed)
            first = None
            for step in range(args.steps):
                lr = 2e-3 * 0.5 * (1 + torch.cos(torch.tensor(step / args.steps * 3.14159265)).item())
                ids = torch.randint(0, 64, (64,), generator=gen).to(DEV)
                w = {k: v.detach().float().requires_grad_() for k, v in model.p.items()}
                with torch.no_grad():
                    y = teacher.forward(ids, tw)
                loss = ((model.forward(ids, w) - y) ** 2).mean()
                loss.backward()
                first = float(loss) if first is None else first
                for k, v in model.p.items():
                    v.grad = (w[k].grad * scale).half()
                opt.step(lr, 1.0 / scale)
            with torch.no_grad():                # held-out loss on fresh ids, same for every arm
                ids = torch.arange(64, device=DEV)
                w = {k: v.detach().float() for k, v in model.p.items()}
                finals.append(float(((model.forward(ids, w) - teacher.forward(ids, tw)) ** 2).mean()))
        results[arm] = finals
        print(f"      B {arm:8s} (start loss of the last seed {first:.4g}) final held-out loss per seed {['%.7g' % f for f in finals]}", flush=True)
    if "ref32" not in results:
        return
    base = results["ref32"]
    lim = (1 + args.tol) * statistics.mean(base) + 2 * (statistics.pstdev(base) if len(base) > 1 else 0.0)
    for arm, f in results.items():
        if arm != "ref32":
            report("B", f"{arm} converges like ref32 (tol {args.tol:.0%} + 2 sd)", statistics.mean(f) <= lim,
                   f"mean {statistics.mean(f):.4g} vs ref32 {statistics.mean(base):.4g} (limit {lim:.4g})")


# ---------------------------------------------------------------------------------------------------- parts C, D
class Shell(torch.nn.Module):
    def __init__(self, shapes):
        super().__init__()
        self.p = {n: torch.nn.Parameter((torch.randn(s, device=DEV) * 0.02).half()) for n, s in shapes.items()}

    def named_parameters(self, *a, **k):
        return iter(self.p.items())

    def parameters(self, *a, **k):
        return iter(self.p.values())


def quality_module():
    spec = importlib.util.spec_from_file_location("budgie2_opt_state_quality", ROOT / "tools" / "opt_state_quality.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rank_shapes(frac):
    """{name: shape} of `frac` of rank 0's parameters of the 10-block model on 3 ranks (Engram tables left out: they are
    offloaded to the host): every k-th Muon matrix and every k-th AdamW tensor, k = 1 / frac."""
    real = {n: s for n, s in quality_module().model_shapes(10).items() if ".engram.tables." not in n}

    class Meta(torch.nn.Module):
        def named_parameters(self, *a, **k):
            return iter((n, torch.nn.Parameter(torch.empty(s, device="meta"))) for n, s in real.items())

    owner = optim.Optimizer(Meta(), load_config("1"), rank=0, world=3).owner_map()
    mine = [n for n in real if owner.get(n, 0) == 0]
    return {n: real[n] for i, n in enumerate(mine) if int((i + 1) * frac) > int(i * frac)}


def partC(arms):
    for frac in ([None] if args.interpret else [float(x) for x in args.frac.split(",")]):
        if frac is None:                                    # tiny shapes: the point is that the code runs
            shapes = {f"model.layers.{i}.mixer.o_proj.weight": (64, 64) for i in range(4)} | {"model.embed.adaptive.0.weight": (128, 32)}
            warm, reps, label = 1, 2, "interpreter: times meaningless"
        else:
            # rank 0's third holds almost no AdamW elements: add one embedding table so the AdamW formats are timed too
            shapes = rank_shapes(frac) | {"model.embed.adaptive.tok.1.weight": (12288, 640)}
            warm, reps, label = 3, 10, f"rank 0 of 3 at 10 blocks, fraction {frac}, plus the 7.9M embedding table tok.1"
        nparams = sum(torch.Size(s).numel() for s in shapes.values())
        print(f"      C {len(shapes)} parameters, {nparams / 1e6:.0f}M elements ({label})", flush=True)
        times = {}
        for arm in arms:
            torch.manual_seed(0)
            model = Shell(shapes)
            for p in model.p.values():
                p.grad = (torch.randn(p.shape, device=DEV) * 0.01).half()
            opt = optim.Optimizer(model, make_cfg(arm))
            opt.init_state()
            ts = []
            for it in range(warm + reps):
                if it == warm and DEV == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                sync()
                t = time.perf_counter()
                opt.step(1e-4, 1.0)
                sync()
                ts.append(time.perf_counter() - t)
            times[arm] = statistics.median(ts[warm:])
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == "cuda" else 0.0
            print(f"      C {arm:8s} step {times[arm] * 1e3:9.1f} ms (median of {reps}) | state {opt.state_bytes() / 2 ** 30:6.3f} GiB "
                  f"| peak {peak:5.2f} GiB", flush=True)
            del opt, model
            if DEV == "cuda":
                torch.cuda.empty_cache()
        if "fused16" in times and "q8f" in times and not args.interpret:
            report("C", f"q8f step time vs fused16, fraction {frac}", times["q8f"] <= 1.10 * times["fused16"],
                   f"{times['q8f'] * 1e3:.1f} vs {times['fused16'] * 1e3:.1f} ms (must not be > 10% slower)")


def partD():
    if args.interpret or not args.ckpt_dir:
        return skip("D", "conversion of real rank files on the device", "needs a GPU and --ckpt-dir")
    Q = quality_module()
    parts = [torch.load(f, map_location="cpu", weights_only=False)["optimizer"] for f in Q.rank_files(args.ckpt_dir)]
    saved = {n: st for p in parts for n, st in p["state"].items()}
    shapes = {n: tuple(st["m"]["v"].shape) for n, st in saved.items()}
    real = Q.model_shapes(args.blocks)
    model = Shell({n: shapes[n] for n in real if n in shapes})
    for p in model.p.values():
        p.grad = torch.zeros_like(p)
    torch.cuda.reset_peak_memory_stats()
    opt = optim.Optimizer(model, load_config("1", {"muon_state_dtype": "int8", "adam_state_dtype": "float16_row"}))
    t = time.time()
    fresh = opt.load_state_dicts(parts)
    sync()
    t = time.time() - t
    worst = {}
    for n, st in opt.state.items():
        for k in ("m", "v"):
            if k in st:
                old = Stored.get(saved[n][k], shapes[n])
                new = Stored.get({kk: x.cpu() for kk, x in st[k].items()}, shapes[n])
                key = f"{'adam' if 'v' in st else 'muon'} {k}"
                worst[key] = Q.worse(worst.get(key, 0.0), float((new - old).norm() / old.norm().clamp_min(1e-30)))
    print(f"      {opt.describe()}")
    report("D", "fp16 rank files into an int8 + float16_row optimizer",
           not fresh and worst.get("muon m", 0.0) <= 0.02 and all(x == x for x in worst.values()),
           f"largest relative dequantization error {', '.join(f'{k} {v:.2e}' for k, v in worst.items())}; load {t:.1f} s; peak "
           f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB (weights and gradients included)")
    opt.step(1e-5, 1.0)
    sync()
    bad = [n for n, p in model.p.items() if not bool(torch.isfinite(p).all())]
    report("D", "one fused step on the converted state leaves every weight finite", not bad, f"{bad[:3]}")


def main():
    arms = [a for a in args.arms.split(",") if a]
    print(f"device {'cpu (Triton interpreter)' if args.interpret else torch.cuda.get_device_name(0)}; torch {torch.__version__}; "
          f"triton error: {F.TRITON_ERROR}")
    for family in ("base", "q8", "f16r"):
        report("pre", f"fused kernel family {family!r} passes its first-use self-check", F.available(DEV, family))
    for part, fn in (("0", part0), ("A", partA), ("B", lambda: partB(arms)), ("C", lambda: partC(arms)), ("D", partD)):
        if part in args.parts:
            t = time.time()
            try:
                fn()
            except Exception as e:                  # one part failing must not hide the others
                traceback.print_exc()
                report(part, "raised", False, f"{type(e).__name__}: {e}")
            print(f"      part {part} took {time.time() - t:.0f} s", flush=True)
    print("FAILED: " + json.dumps(FAILS) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
