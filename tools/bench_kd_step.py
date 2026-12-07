"""Whole-model forward + backward of one KD micro-batch on one GPU (2026-12-07), package importable as `budgie2`:

    python tools/bench_kd_step.py [--blocks 4 --seq 1024 --rows 16 --alpha 0.5 --fraction 0.8 --reps 5]

The real model cut to --blocks blocks as the trainer builds it (fp16, kernels, every layer recomputed in backward), real
cluster mix of the targets, synthetic teacher targets (top-8 with a real teacher's cluster mix, `fraction` of the rows scored), and
`train.forward_loss` + backward as the trainer runs them. Prints milliseconds (CUDA events, median) of forward and
backward and the peak allocated memory, with --alpha 0 for the loss without KD (the head alone: tools/bench_head.py). Run it with the package
of two checkouts (PYTHONPATH) to compare them.
"""

import argparse
import os
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from budgie2 import Budgie2Config, Budgie2ForCausalLM, kernels  # noqa: E402
from budgie2.train import growth  # noqa: E402
from budgie2.train import train as trainer  # noqa: E402
from budgie2.train.train_config import TrainConfig  # noqa: E402
from bench_head import CUTS, ranks, teacher_like_ranks  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--fraction", type=float, default=0.8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--targets", choices=["teacher", "neighbours"], default="teacher",
                    help="top-k tokens as a real teacher's (many tail hits) or the target's neighbours (few)")
    a = ap.parse_args()
    cfg = TrainConfig()
    kernels.configure(**{k: True for k in cfg.kernels})
    torch.manual_seed(1234)
    model = Budgie2ForCausalLM(Budgie2Config(**growth.model_kwargs(trainer.base_model_kwargs(cfg), a.blocks)))
    order = torch.as_tensor(np.load(os.path.join(ROOT, "tokenizer", "vocab_order.npy")), dtype=torch.long)
    model.model.embed.set_vocab_order(order.numpy())
    trainer.place(model, cfg, torch.device("cuda"))
    model.train()
    trainer.set_checkpointing(model, fraction=1.0)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    g = torch.Generator().manual_seed(0)
    B, T, k = a.rows, a.seq, 8
    ids = order[ranks(B * T, g)].view(B, T)
    ids[:, 0] = Budgie2Config().bos_token_id
    rank_k = (teacher_like_ranks(B * T, k, g) if a.targets == "teacher" else
              (ranks(B * T, g)[:, None] + torch.tensor([1, 3, 7, 19, 41, 97, 211, 509])[None]) % CUTS[-1])
    scored = torch.rand(B, generator=g) < a.fraction
    valid = scored[:, None].expand(B, T).clone()
    valid[:, -1] = False
    logp = torch.log_softmax(torch.randn(B, T, k + 1, generator=g) * 2, -1)
    ids = ids.cuda()
    ok = (valid.cuda()[:, :-1] & (ids[:, 1:] >= 0))
    targets = (order[rank_k].view(B, T, k)[:, :-1].reshape(-1, k).cuda(), logp[..., :k][:, :-1].reshape(-1, k).cuda(),
               logp[..., k][:, :-1].reshape(-1).cuda(), ok.reshape(-1))

    def run():
        e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        e[0].record()
        loss, _ = trainer.forward_loss(model, ids, ids, None, a.alpha, targets if a.alpha > 0 else None)
        e[1].record()
        (loss * 64).backward()
        e[2].record()
        torch.cuda.synchronize()
        return e[0].elapsed_time(e[1]), e[1].elapsed_time(e[2]), loss.item()

    run()
    run()
    torch.cuda.reset_peak_memory_stats()
    rs = [run() for _ in range(a.reps)]
    f, b = statistics.median(r[0] for r in rs), statistics.median(r[1] for r in rs)
    print(f"{a.blocks} blocks x {a.rows} rows x {a.seq}, alpha {a.alpha}, {a.fraction:.0%} of the rows scored: forward {f:.0f} ms, backward {b:.0f} ms, "
          f"total {f + b:.0f} ms (min {min(r[0] + r[1] for r in rs):.0f}), loss {rs[-1][2]:.5f}, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
