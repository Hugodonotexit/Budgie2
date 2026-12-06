"""Activation memory and time of each Budgie 2 layer kind at the real width, one GPU, fp16 weights (as the trainer runs
them): what TrainConfig.depth_settings (micro-batch size, activation checkpointing) is sized from (docs/training.md).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 python tools/profile_layers.py --seq 1024 --rows 4

For every layer of one block (KDA, SWA, KDA, HCA, KDA, SWA, KDA, CSA, KDA, MQA), on rows x seq random fp32 residual
inputs: the memory the forward keeps for backward (allocated after the forward minus before, without the output), and
the forward and backward times (median of --reps). Per token and layer, so it scales to any depth and length (the
attention kinds grow with the length; run each length).
"""

import argparse
import importlib.util
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["budgie2"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["budgie2"])

import torch

from budgie2 import Budgie2Config, Budgie2ForCausalLM
from budgie2.retention import document_positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--dense", action="store_true", help="CSA dense (the indexer warm-up)")
    ap.add_argument("--compile", action="store_true", help="torch.compile each layer first")
    args = ap.parse_args()
    dev = torch.device("cuda")
    cfg = Budgie2Config(num_blocks=1, engram_layers=[0], csa_dense=args.dense)
    torch.manual_seed(0)
    model = Budgie2ForCausalLM(cfg).to(dev, torch.float16).train()
    B, T, d = args.rows, args.seq, cfg.hidden_size
    pos = torch.arange(T, device=dev)[None]
    rope = {key: rot(pos) for key, rot in model.model.rotary.items()}
    is_bos = torch.zeros(B, T, dtype=torch.bool, device=dev)
    is_bos[:, 0] = True
    doc_pos = document_positions(is_bos)
    print(f"{B} x {T} tokens, fp16 weights{', CSA dense' if args.dense else ''}{', compiled' if args.compile else ''}")
    print(f"{'layer':>6} {'kind':>4} | {'KiB/token kept':>14} | {'fwd us/token':>12} | {'bwd us/token':>12}")
    tot = [0.0, 0.0, 0.0]
    for i, layer in enumerate(model.model.layers):
        if args.compile:
            layer.compile()
        kind = cfg.layer_kinds[i]
        kept, tf, tb = [], [], []
        for _ in range(args.reps + 1):
            x = torch.randn(B, T, d, device=dev, requires_grad=True)
            g = torch.randn(B, T, d, device=dev)
            torch.cuda.synchronize()
            m0 = torch.cuda.memory_allocated()
            t0 = time.time()
            y, _ = layer(x, rope, None, None, None, None, 0, None, doc_pos)
            torch.cuda.synchronize()
            t1 = time.time()
            kept.append(torch.cuda.memory_allocated() - m0 - y.numel() * y.element_size())
            y.backward(g)
            torch.cuda.synchronize()
            tf.append(t1 - t0)
            tb.append(time.time() - t1)
            if hasattr(layer.mixer, "aux"):
                layer.mixer.aux = None             # the CSA indexer KL of this forward (not trained here)
            del x, y, g
            model.zero_grad(set_to_none=True)
        med = lambda v: sorted(v[1:])[len(v[1:]) // 2]
        n = B * T
        row = (med(kept) / n / 1024, med(tf) / n * 1e6, med(tb) / n * 1e6)
        tot = [a + b for a, b in zip(tot, row)]
        print(f"{i:>6} {kind:>4} | {row[0]:14.2f} | {row[1]:12.3f} | {row[2]:12.3f}")
    print(f"{'block':>11} | {tot[0]:14.2f} | {tot[1]:12.3f} | {tot[2]:12.3f}   -> {1e6 / (tot[1] + tot[2]):.0f} tokens/s "
          f"per GPU per block without recompute")


if __name__ == "__main__":
    main()
