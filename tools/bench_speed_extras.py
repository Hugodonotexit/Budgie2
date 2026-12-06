"""Timing and memory of the two speed extras (2026-12-06), one GPU, package importable as `budgie2`:

    python tools/bench_speed_extras.py graph   [--blocks 4 --seq 1024 --batches 1 2 4]   eager vs captured layer stack
    python tools/bench_speed_extras.py offload [--blocks 10 --seq 4096]                  recompute vs host-RAM offload
    python tools/bench_speed_extras.py pcie                                              pinned host <-> GPU bandwidth

`graph`: fp16 model of --blocks blocks, forward + backward of one micro-batch (loss scale 1024, gradients accumulated,
no optimizer), eager against cuda_graph.capture_body, wall milliseconds per micro-step with a synchronize at the end of
each (what a trainer sees) and the gradient difference between the two.

`offload`: one forward + backward at (blocks, seq), batch 1, under several memory plans: no checkpointing, a full
checkpoint of every layer (what GradientCheckpointingLayer does), a checkpoint of only some layers ("selective
recompute": every layer of the kinds named by --recompute, the rest kept), and offload.ActivationOffload on all layers
or on the same subset. Prints ms per step and the peak memory above the weights and gradients; a plan that does not
fit prints OOM.
"""

import argparse
import gc
import time

import torch

from budgie2 import Budgie2Config, cuda_graph, offload
from model_gpu_check import build, real_tokens  # run from the tools directory, or with tools on sys.path


def make_cfg(blocks):
    layers = 10 * blocks
    return Budgie2Config(num_blocks=blocks, engram_layers=tuple(l for l in (0, 20, 60) if l < layers))


def wall(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000


def graph(args):
    print(f"{torch.cuda.get_device_name()} | {args.blocks} blocks, {args.seq} tokens per row, fp16, loss scale 1024, "
          f"gradient checkpointing {'on' if args.ckpt else 'off'}")
    for B in args.batches:
        model = build(make_cfg(args.blocks), "cuda", torch.float16)
        model.train()
        if args.ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False})
        ids = real_tokens(B, args.seq).cuda()

        def step():
            out = model(input_ids=ids, labels=ids, use_cache=False)
            (out.loss * 1024.0).backward()
            return out.loss

        eager_ms = wall(step, args.iters)
        model.zero_grad(set_to_none=True)
        step()
        ref = {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step()
        torch.cuda.synchronize()
        eager_peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
        cuda_graph.capture_body(model, B, args.seq)
        model.zero_grad(set_to_none=True)
        graph_ms = wall(step, args.iters)
        model.zero_grad(set_to_none=True)
        step()
        worst = max(((p.grad.float().cpu() - ref[n].float()).norm() / ref[n].float().norm().clamp_min(1e-30)).item()
                    for n, p in model.named_parameters() if p.grad is not None)
        torch.cuda.synchronize()
        print(f"batch {B}: eager {eager_ms:7.1f} ms, graphed {graph_ms:7.1f} ms ({eager_ms / graph_ms:.2f}x); "
              f"eager peak +{eager_peak:.2f} GiB, now allocated {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB "
              f"(weights+grads+graph pool); worst gradient difference vs eager {worst:.1e}")
        del model, ids
        gc.collect()
        torch.cuda.empty_cache()


def pcie(args):
    n = 1 << 30
    host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(n, dtype=torch.uint8, device="cuda")
    for name, fn in (("device -> host", lambda: host.copy_(dev, non_blocking=True)), ("host -> device", lambda: dev.copy_(host, non_blocking=True))):
        ms = wall(fn, 10)
        print(f"{name}: {n / ms * 1000 / 1e9:.1f} GB/s (1 GiB pinned)")


PLANS = ("none", "ckpt all", "ckpt subset", "offload all", "offload subset")


def offload_bench(args):
    cfg = make_cfg(args.blocks)
    model = build(cfg, "cuda", torch.float16)
    model.train()
    layers = model.model.layers
    kinds = set(args.recompute)
    chosen = [i for i in range(len(layers)) if cfg.layer_kinds[i] in kinds]       # layers recomputed (or offloaded) in the "subset" plans
    ids = real_tokens(1, args.seq).cuda()
    print(f"{torch.cuda.get_device_name()} | {args.blocks} blocks ({len(layers)} layers), batch 1 x {args.seq}, fp16; "
          f"subset = layers of kinds {sorted(kinds)}: {len(chosen)} of {len(layers)}")
    for plan in args.plans:
        model.zero_grad(set_to_none=True)
        for l in layers:
            l.gradient_checkpointing = False
        off = None
        if plan == "ckpt all":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        elif plan == "ckpt subset":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            for i, l in enumerate(layers):
                l.gradient_checkpointing = i in chosen
        elif plan.startswith("offload"):
            model.gradient_checkpointing_disable()
            off = offload.ActivationOffload().enable(layers, only=None if plan == "offload all" else (lambda j: j in chosen))
        else:
            model.gradient_checkpointing_disable()

        def step():
            out = model(input_ids=ids, labels=ids, use_cache=False)
            (out.loss * 1024.0).backward()

        try:
            step()                                           # warm-up (Triton, pinned pool)
            model.zero_grad(set_to_none=False)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            ms = wall(step, args.iters, warmup=1)
            peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
            extra = f", pinned pool {off.pool.total / 2 ** 30:.1f} GiB, offloaded {off.stats['offloaded_bytes'] / 2 ** 30 / (args.iters + 2):.1f} GiB/step" if off else ""
            print(f"{plan:15s} {ms:8.0f} ms/step, peak +{peak:.2f} GiB over weights and grads{extra}")
        except torch.OutOfMemoryError:
            print(f"{plan:15s} OOM")
        if off:
            off.disable()
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("graph")
    a.add_argument("--blocks", type=int, default=4)
    a.add_argument("--seq", type=int, default=1024)
    a.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    a.add_argument("--iters", type=int, default=10)
    a.add_argument("--ckpt", action="store_true", help="gradient checkpointing on every layer, eager and captured")
    sub.add_parser("pcie")
    b = sub.add_parser("offload")
    b.add_argument("--blocks", type=int, default=10)
    b.add_argument("--seq", type=int, default=4096)
    b.add_argument("--iters", type=int, default=3)
    b.add_argument("--recompute", nargs="+", default=["CSA", "HCA", "SWA", "MQA"], help="layer kinds of the subset plans")
    b.add_argument("--plans", nargs="+", default=list(PLANS), choices=PLANS)
    args = p.parse_args()
    {"graph": graph, "pcie": pcie, "offload": offload_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
