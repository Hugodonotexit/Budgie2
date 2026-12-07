"""Timing, launches, peak memory and accuracy of the output head's loss on one GPU (2026-12-07), package importable as
`budgie2` (see kda_gpu_check.py):

    python tools/bench_head.py ce [--rows 16 --seq 1024]    CE: Liger's lean chunking (BUDGIE2_FLCE_ALIGNED=0) against the
                                                            aligned one (minimum chunk, weight padded to a multiple of 8)
    python tools/bench_head.py kd [--rows 16 --seq 1024 --alpha 0.5 --fraction 0.8 --targets teacher|neighbours]
                                                            the loss of a KD micro-batch: model._distill_loss (three head
                                                            passes, the reference) against train.head_terms

Both use the real 1-block default model's head and tables in fp16 on random hidden states of the live cluster mix (90 /
5.2 / 3.9 / 0.95 % of the tokens by frequency rank); the head does not depend on the depth. Prints milliseconds of
forward + backward (CUDA events, median), GPU kernel launches, peak allocated MiB, and the relative error of the loss and
of the gradients of the hidden states, the first cluster, a tail cluster and the cluster vectors against float64.
"""

import argparse
import os
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from budgie2 import Budgie2Config, kernels  # noqa: E402
from budgie2.train import train as trainer  # noqa: E402
from budgie2.train.train_config import TrainConfig  # noqa: E402
from model_gpu_check import build  # noqa: E402

CUTS = [0, 12288, 24576, 53248, 140375]
SHARE = torch.tensor([0.900, 0.0515, 0.039, 0.0095])


def ranks(n, g):
    """n target ranks in the live cluster mix, Zipf-ish inside a cluster."""
    cl = torch.multinomial(SHARE, n, replacement=True, generator=g)
    lo, hi = torch.tensor(CUTS[:-1])[cl], torch.tensor(CUTS[1:])[cl]
    return lo + ((hi - lo) * torch.rand(n, generator=g) ** 2).long()


def teacher_like_ranks(n, k, g):
    """[n, k] ranks of a teacher's top-k tokens: a real teacher's alternatives are rarer than the text (measured on the live
    Qwen3.5 teachers at step ~5 of the stage-1 run: 92% / 81% / 36% of the scored rows have a top-8 token in cluster 1 / 2 / 3,
    where the target token alone would give 5% / 4% / 1%), so ~49 / 27 / 19 / 5.4% of the entries by cluster."""
    share = torch.tensor([0.486, 0.27, 0.19, 0.054])
    cl = torch.multinomial(share, n * k, replacement=True, generator=g)
    lo, hi = torch.tensor(CUTS[:-1])[cl], torch.tensor(CUTS[1:])[cl]
    return (lo + ((hi - lo) * torch.rand(n * k, generator=g) ** 2).long()).view(n, k)


def timed(fn, reps=7, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def launches(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def setup(args):
    cfg = Budgie2Config(num_blocks=1, engram_layers=(0,))
    kernels.configure(**{k: True for k in TrainConfig().kernels})
    model = build(cfg, "cuda", torch.float16)
    g = torch.Generator().manual_seed(0)
    order = torch.as_tensor(np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "tokenizer", "vocab_order.npy")), dtype=torch.long)
    n = args.rows * args.seq
    labels = order[ranks(n, g)].view(args.rows, args.seq).cuda()
    hidden = (torch.randn(args.rows, args.seq, cfg.hidden_size, device="cuda", generator=None) * 0.5).half().requires_grad_(True)
    return model, hidden, labels, g, order


def grads_of(model, hidden):
    t = model.model.embed.adaptive
    return [hidden.grad, t.tok[0].weight.grad, t.tok[3].weight.grad, model.head.cluster_vectors.grad]


def clear(model, hidden):
    for p in model.parameters():
        p.grad = None
    hidden.grad = None


def float64_reference(model, hidden, loss_fn):
    """loss_fn evaluated on a float64 copy of the head's inputs and tables with the plain chunked path."""
    kernels.configure(loss=False)
    ref = {}
    saved = {}
    t = model.model.embed.adaptive
    params = [t.tok[0].weight, t.tok[3].weight, model.head.cluster_vectors] + [p for p in t.proj.parameters()] + [t.tok[1].weight, t.tok[2].weight]
    for p in params:
        saved[p] = p.data
        p.data = p.data.double()
    h = hidden.detach().double().requires_grad_(True)
    clear(model, h)
    loss = loss_fn(h)
    loss.backward()
    ref = (loss.item(), grads_of(model, h))
    for p in params:
        p.data = saved[p]
    clear(model, hidden)
    kernels.configure(loss=True)
    return ref


def report(name, fn, model, hidden, ref):
    def step():
        clear(model, hidden)
        loss = fn(hidden)
        loss.backward()
        return loss
    loss = step()
    errs = [rel(a, b) for a, b in zip(grads_of(model, hidden), ref[1])]
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ms = timed(step)
    n = launches(step)
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
    print(f"{name:34s} fwd+bwd {ms:8.2f} ms  launches {n:5d}  peak +{peak:7.0f} MiB  loss rel err {abs(loss.item() - ref[0]) / abs(ref[0]):.2e}"
          f"  grad rel err h {errs[0]:.2e} W0 {errs[1]:.2e} W3 {errs[2]:.2e} cv {errs[3]:.2e}", flush=True)


def ce(args):
    model, hidden, labels, _, _ = setup(args)
    table = model.model.embed.adaptive
    ref = float64_reference(model, hidden, lambda h: model.head.loss(h, labels, table))
    for aligned in (False, True):
        kernels.FLCE_ALIGNED = aligned
        report(f"CE, aligned chunks {'on ' if aligned else 'off'}", lambda h: model.head.loss(h, labels, table), model, hidden, ref)


def kd(args):
    model, hidden, labels, g, order = setup(args)
    table, k = model.model.embed.adaptive, 8
    B, T = labels.shape
    if args.targets == "teacher":
        rank_k = teacher_like_ranks(B * T, k, g)
    else:                                  # the target's neighbours: few tail hits
        rank_k = (ranks(B * T, g)[:, None] + torch.tensor([1, 3, 7, 19, 41, 97, 211, 509])[None]) % CUTS[-1]
    scored = torch.rand(B, generator=g) < args.fraction
    kd_ids = order[rank_k].view(B, T, k).cuda()
    logp = torch.log_softmax(torch.randn(B, T, k + 1, generator=g) * 2, -1)
    valid = scored[:, None].expand(B, T).clone().cuda()
    valid[:, -1] = False
    kdt = {"ids": kd_ids, "logp": logp[..., :k].cuda(), "logp_rest": logp[..., k].cuda(), "valid": valid}

    def make_targets():
        ok = kdt["valid"][:, :-1] & (labels[:, 1:] >= 0)
        return (kdt["ids"][:, :-1].reshape(-1, k), kdt["logp"][:, :-1].reshape(-1, k).float(),
                kdt["logp_rest"][:, :-1].reshape(-1).float(), ok.reshape(-1))

    targets = make_targets()
    print(f"{int(targets[3].sum())} of {int((labels[:, 1:] >= 0).sum())} positions scored, alpha {args.alpha}")

    def old(h):
        return model._distill_loss(h, labels, table, kdt, args.alpha)

    def new(h):
        terms, _ = trainer.head_terms(model, h, labels, args.alpha, targets)
        return sum(terms[1:], terms[0])

    ref = float64_reference(model, hidden, old)
    for name, fn in (("three head passes (_distill_loss)", old), ("head_terms (one pass per row)", new)):
        report(name, fn, model, hidden, ref)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ce", "kd"])
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--fraction", type=float, default=0.8)
    ap.add_argument("--targets", choices=["teacher", "neighbours"], default="teacher",
                    help="top-k tokens as a real teacher's (many tail hits) or the target's neighbours (few)")
    a = ap.parse_args()
    {"ce": ce, "kd": kd}[a.mode](a)
