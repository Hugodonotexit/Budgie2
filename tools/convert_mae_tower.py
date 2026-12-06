"""Budgie 1's masked-autoencoder vision tower -> a Budgie 2 tower weights file (docs/vision.md).

    python tools/convert_mae_tower.py                                  # newest checkpoint of the MAE run -> ASSETS
    python tools/convert_mae_tower.py --checkpoint RUN/checkpoint-00433594 --out tower.safetensors
    python tools/convert_mae_tower.py --check img1.jpg img2.png --reference DIR    # also compare patch features

Budgie 1's train_tower_mae.py trained the tower alone as a masked autoencoder. Each of its checkpoints holds
tower.safetensors: the tower's state dict (budgie.vision.BudgieViT), always fp32, upcast from the fp16 weights the run
trained (it had no fp32 master copy). Budgie 2's default tower (DEFAULT_VISION_CONFIG["tower"], vision.Budgie2ViT) is the
same network with the same parameter names, so the conversion is a copy: the config and every name and shape are
checked, the values are checked to be exactly fp16 (stored as fp16 by default, half the size, nothing lost) and against
the fp16 copy in mae.safetensors, and the MAE decoder is dropped. The projector is not in the file: it maps into Budgie
2's residual width and is trained against Budgie 2 (add_vision makes it new).

--check runs the converted tower (vision.load_tower_weights into a Budgie2ViT) on real images, sized by the
processor's rules at a few token budgets, all images of a budget in one padded batch. With --reference DIR (a
directory holding Budgie 1's `budgie` package) the original encoder, BudgieViT with the checkpoint's tower.safetensors,
runs on the same input and the patch features are compared (both fp32, on --device).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:                       # the repository root as the package, as tests/conftest.py does
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["budgie2"] = module
    spec.loader.exec_module(module)

from budgie2.configuration_budgie2 import DEFAULT_VISION_CONFIG  # noqa: E402
from budgie2.processing_budgie2 import fit_image, image_patches  # noqa: E402
from budgie2.vision import Budgie2ViT, load_tower_weights, save_tower_weights, tower_shape_config  # noqa: E402

MAE_RUN = "/home/hugo/ai/budgie-tower-mae2-b2"           # Budgie 1's MAE run (finished at step 433,594)
ASSETS = "/home/hugo/Budgie2-assets/vision_tower_mae.safetensors"   # outside git: 166 MB at fp16


def newest_checkpoint(run):
    """The complete checkpoint-<step> directory of `run` with the highest step (one being written is
    checkpoint-<step>.partial and never matches)."""
    found = [(int(m.group(1)), d) for d in os.listdir(run)
             if (m := re.fullmatch(r"checkpoint-(\d+)", d))
             and all(os.path.exists(os.path.join(run, d, f)) for f in ("tower.safetensors", "config.json"))]
    if not found:
        raise FileNotFoundError(f"{run}: no checkpoint-<step> with tower.safetensors and config.json")
    return os.path.join(run, max(found)[1])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def convert(ckpt, out, dtype):
    """Check the checkpoint's tower against Budgie 2's default tower and write it to `out`. -> (state dict as stored,
    metadata)."""
    from safetensors.torch import load_file
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg = json.load(f)
    ours = DEFAULT_VISION_CONFIG["tower"]
    if tower_shape_config(cfg["tower"]) != tower_shape_config(ours):
        raise SystemExit(f"{ckpt}: tower config {cfg['tower']} differs from DEFAULT_VISION_CONFIG's tower {ours}")
    src = os.path.join(ckpt, "tower.safetensors")
    state = load_file(src)
    expected = {k: tuple(v.shape) for k, v in Budgie2ViT(ours).state_dict().items()}
    got = {k: tuple(v.shape) for k, v in state.items()}
    if got != expected:
        raise SystemExit(f"{src}: names / shapes differ from Budgie2ViT's: missing {sorted(set(expected) - set(got))}, "
                         f"extra {sorted(set(got) - set(expected))}, "
                         f"shapes {[(k, got[k], expected[k]) for k in got if k in expected and got[k] != expected[k]]}")
    if dtype == torch.float16:
        inexact = [k for k, v in state.items() if not v.half().float().equal(v.float())]
        if inexact:
            raise SystemExit(f"{src}: {len(inexact)} tensors are not exactly fp16 (e.g. {inexact[:3]}); use --dtype fp32")
    mae = os.path.join(ckpt, "mae.safetensors")         # the same weights in the training dtype, tower + decoder
    if os.path.exists(mae):
        full = load_file(mae)
        differ = [k for k, v in state.items() if not full["tower." + k].float().equal(v.float())]
        if differ:
            raise SystemExit(f"{src} and {mae} disagree on {len(differ)} tower tensors (e.g. {differ[:3]})")
        dropped = sum(v.numel() for k, v in full.items() if not k.startswith("tower."))
        print(f"mae.safetensors agrees on all {len(state)} tower tensors; MAE decoder dropped ({dropped:,} parameters)")
    stored = {k: v.to(dtype) for k, v in state.items()}
    meta = {"source": os.path.abspath(ckpt), "source_file": "tower.safetensors", "source_sha256": sha256(src),
            "step": cfg.get("step", ""), "trained_by": "Budgie 1 train_tower_mae.py (masked autoencoder)",
            "dtype": str(dtype).removeprefix("torch.")}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    partial = out + ".partial"                          # renamed only once complete
    save_tower_weights(stored, partial, ours, **meta)
    os.replace(partial, out)
    n = sum(v.numel() for v in stored.values())
    print(f"wrote {out}: {len(stored)} tensors, {n:,} parameters, {os.path.getsize(out) / 2**20:.1f} MiB "
          f"({meta['dtype']}), from {ckpt} (step {meta['step']})")
    return stored, meta


def batch(images, max_tokens, patch=16, shuffle=2):
    """PIL images -> pixel_values / pixel_attention_mask / spatial_shapes as Budgie2Processor.images makes them."""
    grids = [fit_image(im.height, im.width, patch * shuffle, DEFAULT_VISION_CONFIG["min_image_tokens"], max_tokens)
             for im in images]
    patches = [image_patches(im, r, c, patch, shuffle) for im, (r, c) in zip(images, grids)]
    longest = max(len(p) for p in patches)
    pixels = torch.zeros(len(patches), longest, patches[0].shape[1])
    mask = torch.zeros(len(patches), longest, dtype=torch.int32)
    for i, p in enumerate(patches):
        pixels[i, :len(p)], mask[i, :len(p)] = p, 1
    shapes = torch.tensor([[r * shuffle, c * shuffle] for r, c in grids], dtype=torch.long)
    return pixels, mask, shapes


def check(out, image_paths, budgets, reference, device):
    """Patch features of the converted tower on real images, and against Budgie 1's encoder (with --reference) loaded
    from the checkpoint the file names as its source."""
    from PIL import Image
    tower = Budgie2ViT(DEFAULT_VISION_CONFIG["tower"])
    meta = load_tower_weights(tower, out)
    tower = tower.to(device).eval()
    ckpt = meta["source"]
    print(f"loaded {out} into Budgie2ViT (step {meta['step']}, source {ckpt})")
    ref = None
    if reference:
        from safetensors.torch import load_file
        sys.path.insert(0, os.path.abspath(reference))
        from budgie.vision import BudgieViT          # Budgie 1's tower
        with open(os.path.join(ckpt, "config.json")) as f:
            ref = BudgieViT(json.load(f)["tower"])
        ref.load_state_dict(load_file(os.path.join(ckpt, "tower.safetensors")), strict=True)
        ref = ref.to(device).eval()
        print(f"reference: Budgie 1's BudgieViT from {sys.modules['budgie.vision'].__file__}")
    images = [Image.open(p).convert("RGB") for p in image_paths]
    worst = 0.0
    for tokens in budgets:
        px, mask, shapes = (t.to(device) for t in batch(images, tokens))
        with torch.no_grad():
            t0 = time.time()
            ours = tower(px, mask, shapes)
            line = (f"budget {tokens:5d} tokens: {len(images)} images, grids {[tuple(s) for s in (shapes // 2).tolist()]}, "
                    f"{ours.shape[0]:,} patches, features std {ours.float().std():.4f} ({time.time() - t0:.1f} s)")
            if ref is not None:
                theirs = ref(px, mask, shapes)
                diff = (ours.float() - theirs.float()).abs().max().item()
                worst = max(worst, diff)
                line += (f"; vs Budgie 1: max |diff| {diff:.3g} (max |feature| {theirs.abs().max():.3g}), "
                         f"bitwise {'equal' if torch.equal(ours, theirs) else 'NOT equal'}")
        print(line)
    if ref is not None:
        print(f"largest difference over all budgets: {worst:.3g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=MAE_RUN, help="the MAE run directory; its newest checkpoint is used")
    ap.add_argument("--checkpoint", help="a checkpoint directory (overrides --run)")
    ap.add_argument("--out", default=ASSETS)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16",
                    help="stored dtype (fp16 is exact: the MAE run's weights were fp16)")
    ap.add_argument("--check", nargs="*", metavar="IMAGE", help="images to run the converted tower on")
    ap.add_argument("--budgets", default="64,256,1024,2048",
                    help="token budgets for --check (above 384 tokens = 1,536 patches the global layers go sparse)")
    ap.add_argument("--reference", help="directory holding Budgie 1's `budgie` package: compare against its encoder")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-convert", action="store_true", help="only --check an existing --out")
    args = ap.parse_args()
    if not args.no_convert:
        convert(args.checkpoint or newest_checkpoint(args.run), args.out,
                torch.float16 if args.dtype == "fp16" else torch.float32)
    if args.check:
        check(args.out, args.check, [int(b) for b in args.budgets.split(",")], args.reference, args.device)


if __name__ == "__main__":
    main()
