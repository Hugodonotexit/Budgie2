"""GPU checks of the trainer, run under torchrun on the V100s (docs/training.md):

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2
    torchrun --nproc_per_node=2 train/gpu_smoke.py tiny       # 2-rank DDP of the tiny model with growth, stochastic
                                                              # depth, a length change and KD (stub): ranks agree, a
                                                              # resumed run continues bit for bit
    torchrun --nproc_per_node=3 train/gpu_smoke.py real --blocks 10 --seq 4096 --rows 4 --micro 1 --ckpt 1
                                                              # the real model: memory and step time

Both write synthetic shards (synthetic.py) into --workdir and train on them with the real trainer (train.main), so
what is measured is the code path of a real run. `real` takes the default Budgie2Config cut to --blocks blocks, the
real vocabulary order and stage 1's knobs, --rows rows of --seq tokens per rank per step in micro-batches of --micro
rows, --ckpt of the layers recomputed in backward; the memory line of train.log (first step) and the s/step lines are
the result. Extra trainer fields as JSON: --overrides '{"compile": true}'.
"""

if __name__ == "__main__" and not __package__:
    import importlib.util, pathlib, runpy, sys
    _root = pathlib.Path(__file__).resolve().parents[1]
    if "budgie2" not in sys.modules:
        _spec = importlib.util.spec_from_file_location("budgie2", _root / "__init__.py", submodule_search_locations=[str(_root)])
        sys.modules["budgie2"] = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(sys.modules["budgie2"])
    runpy.run_module("budgie2.train.gpu_smoke", run_name="__main__", alter_sys=True)
    sys.exit(0)

import argparse
import json
import os
import shutil

import torch
import torch.distributed as dist

from . import synthetic, train
from .checkpointing import checkpoint_dirs
from .train_config import load_config


def _setup(workdir, name, categories, **kw):
    """Process group up, rank 0 writes the shards (once, into <workdir>/data-<name>), everyone waits."""
    rt = train.init_runtime(load_config("smoke"))
    data_dir = os.path.join(workdir, f"data-{name}")
    if rt.rank == 0 and not os.path.exists(os.path.join(data_dir, "manifest.json")):
        synthetic.write_shards(data_dir, categories, **kw)
    if rt.distributed:
        dist.barrier()
    return rt, data_dir


def tiny(args):
    rt, data_dir = _setup(args.workdir, "tiny", {"web": (2, 200_000, False), "sft": (1, 100_000, True)})
    out = os.path.join(args.workdir, "tiny")
    if rt.rank == 0:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out + "-resumed", ignore_errors=True)
    dist.barrier()
    ov = synthetic.tiny_overrides(data_dir, out, steps=6, seq_len=256, tokens_per_step=8 * 256 * rt.world,
                                  mix=[[0.0, {"web": 0.7, "sft": 0.3}]], save_interval=3, eval_interval=3,
                                  checkpoint_fraction=0.5, kernels=["loss"], scaler_init=2.0 ** 12,
                                  model_config=dict(synthetic.TINY_MODEL, num_blocks=3, engram_layers=[0, 6, 23]),
                                  **{"stage.document_mask": "^sft", "stage.kd.enabled": True, "stage.kd.client": "stub",
                                     "stage.kd.alpha_points": [[0, 1.0], [6, 0.0]], "stage.phases": [[2, 128], [4, 256]],
                                     "stage.growth": [[0, 1], [2, 2], [4, 3]], "stage.drop_path": [[0, 0.3], [5, 0.0]],
                                     "stage.growth_freeze_steps": 1, "stage.growth_warmup_steps": 2},
                                  **json.loads(args.overrides))
    full = train.main("smoke", ov)
    # resume: a new directory holding only the step-3 checkpoint, run to the end, compare with the full run
    if rt.rank == 0:
        first = checkpoint_dirs(out)[0]
        os.makedirs(out + "-resumed")
        shutil.copytree(first, os.path.join(out + "-resumed", os.path.basename(first)))
    dist.barrier()
    resumed = train.main("smoke", {**ov, "output_dir": out + "-resumed"})
    same = all(torch.equal(a, b) for a, b in zip(full.model.state_dict().values(), resumed.model.state_dict().values()))
    sums = [None] * rt.world
    dist.all_gather_object(sums, train.weight_checksum(full.model))
    if rt.rank == 0:
        print(f"tiny DDP x{rt.world}: weight checksums per rank {sums} (equal: {len(set(sums)) == 1}); "
              f"resumed run equals the uninterrupted one: {same}", flush=True)
    assert len(set(sums)) == 1 and same


def real(args):
    from ..configuration_budgie2 import Budgie2Config
    vocab = Budgie2Config().vocab_size
    if args.data:                              # a real data root (one category "web"): no synthetic shards
        rt, data_dir = train.init_runtime(load_config("smoke")), args.data
    else:
        rt, data_dir = _setup(args.workdir, "real", {"web": (2, 20_000_000, False)}, vocab=vocab,
                              bos=Budgie2Config().bos_token_id, high=vocab, mean_len=3000)
    out = os.path.join(args.workdir, f"real-{args.tag}")
    if rt.rank == 0 and not args.resume:
        shutil.rmtree(out, ignore_errors=True)
    if rt.distributed:                         # a single rank (one GPU, plain python / torchrun --nproc_per_node=1) has no group
        dist.barrier()
    ov = {"data_dir": data_dir, "output_dir": out, "stage.phases": [[args.steps, args.seq]],
          "stage.tokens_per_step": args.rows * args.seq * rt.world, "stage.batch_ramp": [], "stage.mix": [[0.0, {"web": 1.0}]],
          "stage.pool_dir": None,
          "stage.growth": [[0, args.blocks]], "stage.drop_path": [[0, args.drop]] if args.drop else [],
          "stage.csa_dense_steps": args.dense_steps, "eval_interval": 0, "save_interval": 10 ** 9, "log_interval": 1,
          "recompute": "manual",
          "depth_settings": {f"{args.blocks}x{args.seq}": {"micro_tokens": args.micro * args.seq, "checkpoint": args.ckpt,
                                                            "offload": args.offload}}}
    ov.update(json.loads(args.overrides))
    train.main("1", ov)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tiny", "real"])
    ap.add_argument("--workdir", default="/tmp/budgie2-gpu-smoke")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--rows", type=int, default=2, help="rows of --seq tokens per rank per step")
    ap.add_argument("--micro", type=int, default=1, help="rows per micro-batch")
    ap.add_argument("--ckpt", type=float, default=1.0, help="fraction of the layers recomputed in backward")
    ap.add_argument("--offload", type=float, default=0.0, help="fraction of the other layers offloaded to host memory")
    ap.add_argument("--drop", type=float, default=0.0, help="stochastic depth p_max")
    ap.add_argument("--dense-steps", type=int, default=1, help="first steps with every CSA layer dense")
    ap.add_argument("--tag", default="default", help="output subdirectory name of a real run")
    ap.add_argument("--resume", action="store_true", help="keep the run directory: continue from its newest checkpoint")
    ap.add_argument("--data", default="", help="data root with a category 'web' to train on instead of synthetic shards")
    ap.add_argument("--overrides", default="{}")
    args = ap.parse_args()
    {"tiny": tiny, "real": real}[args.mode](args)
    if dist.is_initialized():                 # not after an error: see train.py's __main__
        dist.destroy_process_group()
