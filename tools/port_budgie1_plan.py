"""Writes data/budgie1_plan.py from Budgie 1's config.py: per stage, every window length's tokens and the category mix
inside that phase (its 1-GPU step layout).

The TOKENS are what Budgie 1 planned and built its pools with, which had image input on for IMAGE_STAGES (its
stage_pools/build_pools.py, VISION_FROM): the user chose "the same token budgets as Budgie 1". The MIX is Budgie 1's
with image input off: Budgie 2 has no image trainer, so image shares stay with the text mix, exactly as Budgie 1's
config does with VISION off. Only stage 14's length depends on this (Budgie 1 sized it by reading sft_synth once at its
share, which is smaller with images: 0.224B against 0.162B), so here sft_synth is read about 1.39 times.

    python tools/port_budgie1_plan.py [--budgie1 /home/hugo/hsa-transformers] [--out data/budgie1_plan.py]

Budgie 1's config reads its own data manifest for a few mixes (which categories are built, and the size of the ones a
stage reads exactly once). That tree has been deleted since the retokenization, so its token counts are rebuilt from
Budgie 2's manifest (every converted file records its Budgie 1 token count, old_tokens). Read-only on everything but
--out; each stage's config is imported in its own CPU process.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
STAGES = ("1", "2", "2b", "3", "4", "5", "6", "7", "8", "9", "11", "12a", "12b", "14")
IMAGE_STAGES = ("9", "11", "12a", "12b", "14")     # Budgie 1's pools of these were built with image input on
B1_MANIFEST = "/home/hugo/dolma_data/budgie_mix/manifest.json"

CHILD = r'''
import builtins, json, os, sys
sys.dont_write_bytecode = True
_open = builtins.open
def _patched(path, *a, **k):
    if str(path) == os.environ["B1_MANIFEST"]:
        path = os.environ["B1_MANIFEST_REBUILT"]
    return _open(path, *a, **k)
builtins.open = _patched
sys.path.insert(0, os.environ["B1_REPO"])
import config as C
key = C._KEY
print(json.dumps({"phases": C._PHASES[key], "step_tokens": [C._step_tokens(n) for n, _ in C._PHASES[key]],
                  "mix": C.CATEGORY_SCHEDULE, "tokens": C._TOKENS[key], "vision": C.VISION}))
'''


def rebuilt_manifest(data):
    cats = json.loads((pathlib.Path(data) / "budgie_mix" / "manifest.json").read_text())["categories"]
    return {"categories": {c: {"total_tokens": sum(f.get("old_tokens", 0) for f in e["files"]), "files": []}
                           for c, e in cats.items()}}


def mix_at(points, f):
    """Budgie 1's train.category_weights_at: linear between the surrounding points, normalised."""
    pts = sorted(points, key=lambda p: p[0])
    lo = max((p for p in pts if p[0] <= f), key=lambda p: p[0], default=pts[0])
    hi = min((p for p in pts if p[0] >= f), key=lambda p: p[0], default=pts[-1])
    t = 0.0 if hi[0] == lo[0] else (f - lo[0]) / (hi[0] - lo[0])
    mix = {c: (1 - t) * lo[1].get(c, 0.0) + t * hi[1].get(c, 0.0) for c in set(lo[1]) | set(hi[1])}
    total = sum(mix.values())
    return {c: v / total for c, v in mix.items() if v / total > 5e-7}


def thin(knots, tol=2e-5):
    """Drop knots that lie on the straight line between their neighbours."""
    out = [knots[0]]
    for i in range(1, len(knots) - 1):
        (u0, a), (u, m), (u1, b) = out[-1], knots[i], knots[i + 1]
        t = 0.0 if u1 == u0 else (u - u0) / (u1 - u0)
        if any(abs((1 - t) * a.get(c, 0.0) + t * b.get(c, 0.0) - m.get(c, 0.0)) > tol for c in set(a) | set(b) | set(m)):
            out.append(knots[i])
    out.append(knots[-1])
    return out


def phase_knots(cfg):
    """[(window length, Budgie 1 tokens, [(fraction of the phase, mix)])]: the mix of the phase's first to its last step
    (a one-step ramp between two phases' mixes, as Budgie 1 writes a switch, becomes a step change here)."""
    steps = sum(k for _, k in cfg["phases"])
    out, first = [], 0
    for (length, k), per_step in zip(cfg["phases"], cfg["step_tokens"]):
        last = first + k - 1
        inside = [f * steps for f, _ in cfg["mix"] if first + 2.5 < f * steps < last - 2.5]
        knots = [((s - first) / max(1, last - first), mix_at(cfg["mix"], s / steps)) for s in sorted({first, last, *inside})]
        out.append((length, k * per_step, thin(knots)))
        first += k
    return out


def pooled_tokens(knots, planned):
    """`knots` (phase_knots of the run with image input off: the mix) with the tokens per phase of `planned`, the run
    Budgie 1 pooled. The mix sits at fractions of each phase, so it carries over."""
    if [n for n, _, _ in knots] != [n for n, _ in planned["phases"]]:
        raise SystemExit(f"other window lengths with image input on: {planned['phases']}")
    return [(n, k * per_step, mix) for (n, _, mix), (_, k), per_step
            in zip(knots, planned["phases"], planned["step_tokens"])]


def fmt_mix(mix):
    return "{" + ", ".join(f'"{c}": {round(v, 6)!r}' for c, v in sorted(mix.items(), key=lambda kv: (-kv[1], kv[0]))
                           if round(v, 6) > 0) + "}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--budgie1", default="/home/hugo/hsa-transformers")
    ap.add_argument("--data", default="/home/hugo/dolma_data/budgie2")
    ap.add_argument("--out", default=str(ROOT / "data" / "budgie1_plan.py"))
    a = ap.parse_args(argv)
    commit = subprocess.run(["git", "-C", a.budgie1, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    lines = ['"""GENERATED by tools/port_budgie1_plan.py: do not edit; edit data/stages.py, which builds the stages from it.', "",
             f"Budgie 1's stages (config.py of hsa-transformers{' at ' + commit if commit else ''}): its tokens per window length as",
             "pooled, its mix with image input off. PLAN[stage] is [(window length, Budgie 1 tokens at that length,",
             "[(fraction of the phase, {category: share})])], linear between the knots. Stage 10 trains nothing and stage 13 is",
             'DPO: neither has a table."""', "", "PLAN = {"]
    with tempfile.TemporaryDirectory() as tmp:
        man = pathlib.Path(tmp) / "manifest.json"
        man.write_text(json.dumps(rebuilt_manifest(a.data)))
        def budgie1_config(stage, vision):
            env = dict(os.environ, BUDGIE_STAGE=stage, B1_REPO=a.budgie1, B1_MANIFEST=B1_MANIFEST,
                       B1_MANIFEST_REBUILT=str(man), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
            for k in ("BUDGIE_VISION", "BUDGIE_VISION_ALIGN", "BUDGIE_GPUS", "BUDGIE_TOKENS_PER_GPU"):
                env.pop(k, None)
            if vision:
                env["BUDGIE_VISION"] = "1"
            r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"stage {stage}: {r.stderr}")
            cfg = json.loads(r.stdout.strip().splitlines()[-1])
            if cfg["vision"] != vision:
                raise SystemExit(f"stage {stage}: Budgie 1's config did not take BUDGIE_VISION")
            return cfg

        for stage in STAGES:
            cfg = budgie1_config(stage, False)
            phases, total = phase_knots(cfg), cfg["tokens"]
            if stage in IMAGE_STAGES:
                planned = budgie1_config(stage, True)
                phases, total = pooled_tokens(phases, planned), planned["tokens"]
            lines.append(f'    "{stage}": [          # {total / 1e9:.4f}B tokens')
            for length, tokens, knots in phases:
                lines.append(f"        ({length}, {tokens}, [")
                lines += [f"            ({round(u, 6)!r}, {fmt_mix(m)})," for u, m in knots]
                lines.append("        ]),")
            lines.append("    ],")
    lines.append("}")
    pathlib.Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
