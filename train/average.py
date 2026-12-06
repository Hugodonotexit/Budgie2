"""Averaged weights from a run's checkpoints, as a loadable checkpoint (docs/training.md, "Averaging").

    python train/average.py last  <output_dir> --n 8 --out <dir>      # mean of the newest n checkpoints' weights
    python train/average.py ema   <checkpoint> --out <dir>            # the EMA of one checkpoint (train/ema.py)

Both write a directory like a checkpoint's model part (config.json, the model's code, tokenizer files and
model.safetensors in the source dtype), which from_pretrained(trust_remote_code=True) loads, or a
stage's init_from can start from. `last` needs checkpoints of the same depth (it refuses to mix a pre-growth one);
averaging is done in fp64.
"""

if __name__ == "__main__" and not __package__:
    import importlib.util, pathlib, runpy, sys
    _root = pathlib.Path(__file__).resolve().parents[1]
    if "budgie2" not in sys.modules:
        _spec = importlib.util.spec_from_file_location("budgie2", _root / "__init__.py", submodule_search_locations=[str(_root)])
        sys.modules["budgie2"] = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(sys.modules["budgie2"])
    runpy.run_module("budgie2.train.average", run_name="__main__", alter_sys=True)
    sys.exit(0)

import argparse
import os
import shutil

import torch

from .checkpointing import TRAINER_STATE, checkpoint_dirs, load_rank_files


def _copy_small_files(src, out):
    """Everything of checkpoint `src` but its weights, optimizer and trainer state."""
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(src):
        if f == "model.safetensors" or f == TRAINER_STATE or (f.startswith("rank") and f.endswith(".pt")):
            continue
        s = os.path.join(src, f)
        (shutil.copytree(s, os.path.join(out, f), dirs_exist_ok=True) if os.path.isdir(s) else shutil.copy2(s, out))


def average_last(output_dir, n, out):
    """Mean of the weights of the newest `n` checkpoints of `output_dir` into `out`; returns the sources."""
    from safetensors.torch import load_file, save_file
    dirs = checkpoint_dirs(output_dir)[-n:]
    if not dirs:
        raise FileNotFoundError(f"no checkpoint in {output_dir}")
    total, dtypes = None, {}
    for d in dirs:
        sd = load_file(os.path.join(d, "model.safetensors"))
        if total is None:
            total = {k: v.double() if v.is_floating_point() else v for k, v in sd.items()}
            dtypes = {k: v.dtype for k, v in sd.items()}
            continue
        if sd.keys() != total.keys():
            raise ValueError(f"{d} has other parameters than {dirs[0]} (a growth in between?); average fewer")
        for k, v in sd.items():
            if v.is_floating_point():
                total[k] += v.double()
    avg = {k: (v / len(dirs)).to(dtypes[k]) if v.is_floating_point() else v for k, v in total.items()}
    _copy_small_files(dirs[-1], out)
    save_file({k: v.contiguous() for k, v in avg.items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    return dirs


def export_ema(checkpoint, out):
    """The EMA (every rank's shard of rank<r>.pt["ema"]) of `checkpoint` as a model in `out`; parameters without an
    average (none, normally) and buffers keep the checkpoint's values."""
    from safetensors.torch import load_file, save_file
    sd = load_file(os.path.join(checkpoint, "model.safetensors"))
    found = 0
    for part in load_rank_files(checkpoint).values():
        for name, v in part.get("ema", {}).get("avg", {}).items():
            if name in sd:
                sd[name] = v.to(sd[name].dtype)
                found += 1
    if not found:
        raise ValueError(f"{checkpoint} holds no EMA (TrainConfig.ema_decay was 0)")
    _copy_small_files(checkpoint, out)
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["last", "ema"])
    ap.add_argument("source", help="output_dir (last) or checkpoint directory (ema)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "last":
        print(f"averaged {[os.path.basename(d) for d in average_last(a.source, a.n, a.out)]} into {a.out}")
    else:
        print(f"wrote the EMA of {export_ema(a.source, a.out)} parameters into {a.out}")
