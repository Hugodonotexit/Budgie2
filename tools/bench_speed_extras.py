"""Timing and memory of the two speed extras (2026-12-06), one GPU, package importable as `budgie2`:

    python tools/bench_speed_extras.py graph   [--blocks 4 --seq 1024 --batches 1 2 4]   eager vs captured layer stack
    python tools/bench_speed_extras.py offload [--blocks 10 --seq 4096]                  recompute vs host-RAM offload
    python tools/bench_speed_extras.py pcie                                              pinned host <-> GPU bandwidth
    python tools/bench_speed_extras.py overlap [--blocks 4 --seq 1024]                   do the offload copies overlap compute?
    python tools/bench_speed_extras.py saved   [--seq 4096]                              forward ms and saved-for-backward MiB per layer

`graph`: fp16 model of --blocks blocks, forward + backward of one micro-batch (--scale loss scale, 32 by default: the
default init overflows fp16 gradients above ~256, docs/gpu-validation.md; gradients accumulated, no optimizer), eager
against cuda_graph.capture_body, wall milliseconds per micro-step with a synchronize at the end of each (what a trainer
sees), and the worst per-parameter relative gradient difference eager-vs-graph next to eager-vs-eager (the run-to-run
noise of atomics-based backward kernels, which the graph cannot be expected to beat).

`offload`: one forward + backward at (blocks, seq), batch 1 (gradients freed before each step), under several memory plans: no checkpointing, a full
checkpoint of every layer (what GradientCheckpointingLayer does), a checkpoint of only some layers ("selective
recompute": every layer of the kinds named by --recompute, the rest kept), and offload.ActivationOffload on all layers
or on the same subset. Prints ms per step and the peak allocated memory (weights are in it); a plan that does not
fit prints OOM. Run one plan per process: an OOM leaves memory behind.
"""

import argparse
import gc
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # model_gpu_check.py lies next to this file
from budgie2 import Budgie2Config, cuda_graph, offload  # noqa: E402
from model_gpu_check import build, real_tokens  # noqa: E402


LOSS_SCALE = 32.0                       # the default init overflows fp16 gradients at 512 (docs/gpu-validation.md)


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


def worst_difference(model, ref):
    """Largest relative difference (norm of the difference over the norm of the reference) of any parameter's gradient."""
    return max(((p.grad.float().cpu() - ref[n].float()).norm() / ref[n].float().norm().clamp_min(1e-30)).item()
               for n, p in model.named_parameters() if p.grad is not None)


def graph(args):
    print(f"{torch.cuda.get_device_name()} | {args.blocks} blocks, {args.seq} tokens per row, fp16, loss scale {args.scale:g}, "
          f"gradient checkpointing {'on' if args.ckpt else 'off'}")
    for B in args.batches:
        model = build(make_cfg(args.blocks), "cuda", torch.float16)
        model.train()
        if args.ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False})
        ids = real_tokens(B, args.seq).cuda()

        def step():
            out = model(input_ids=ids, labels=ids, use_cache=False)
            (out.loss * args.scale).backward()
            return out.loss

        eager_ms = wall(step, args.iters)
        model.zero_grad(set_to_none=True)
        step()
        ref = {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        step()
        noise = worst_difference(model, ref)                  # a second eager step: the run-to-run noise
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
        worst = worst_difference(model, ref)
        torch.cuda.synchronize()
        print(f"batch {B}: eager {eager_ms:7.1f} ms, graphed {graph_ms:7.1f} ms ({eager_ms / graph_ms:.2f}x); "
              f"eager peak +{eager_peak:.2f} GiB, now allocated {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB "
              f"(weights+grads+graph pool); worst gradient difference vs eager {worst:.1e} (eager vs eager {noise:.1e})")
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


def saved(args):
    """What a layer costs to keep (MiB its forward leaves saved for backward) and to recompute (ms of its forward), one
    block (10 layers, one of each position of the pattern) at batch 1 x --seq: the numbers that decide which layers a
    selective-recompute plan should keep. Measured with forward hooks that synchronize, so the times are GPU times."""
    cfg = make_cfg(1)
    model = build(cfg, "cuda", torch.float16)
    model.train()
    ids = real_tokens(1, args.seq).cuda()
    rows = {}
    marks = {}

    def pre(i):
        def hook(mod, inp):
            torch.cuda.synchronize()
            marks[i] = (torch.cuda.memory_allocated(), time.perf_counter())
        return hook

    def post(i):
        def hook(mod, inp, out):
            torch.cuda.synchronize()
            mem0, t0 = marks[i]
            rows[i] = (torch.cuda.memory_allocated() - mem0, (time.perf_counter() - t0) * 1000)
        return hook

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(pre(i))
        layer.register_forward_hook(post(i))
    for _ in range(3):                                            # the last pass is the one reported
        out = model(input_ids=ids, labels=ids, use_cache=False)
        out.loss.backward()
        model.zero_grad(set_to_none=True)
    print(f"{torch.cuda.get_device_name()} | one block, batch 1 x {args.seq}, fp16: per layer, the saved-for-backward memory and the forward time")
    for i, (mem, ms) in sorted(rows.items()):
        print(f"  layer {i} {cfg.layer_kinds[i]:4s} saved {mem / 2 ** 20:7.0f} MiB   forward {ms:6.1f} ms")
    print(f"  block total: saved {sum(m for m, _ in rows.values()) / 2 ** 20:.0f} MiB, forward {sum(t for _, t in rows.values()):.0f} ms")


def merged(intervals):
    """Sorted, disjoint union of (start, end) intervals."""
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlap_of(xs, ys):
    """Total length of the intersection of two disjoint sorted interval lists."""
    i = j = 0
    total = 0.0
    while i < len(xs) and j < len(ys):
        lo, hi = max(xs[i][0], ys[j][0]), min(xs[i][1], ys[j][1])
        total += max(hi - lo, 0.0)
        if xs[i][1] < ys[j][1]:
            i += 1
        else:
            j += 1
    return total


def overlap(args):
    """One offloaded step under torch.profiler: how long the copies and the kernels were busy, and how much of the copy
    time ran at the same time as a kernel (read from the GPU timeline of the profiler's chrome trace)."""
    import json
    import tempfile
    from torch.profiler import ProfilerActivity, profile
    cfg = make_cfg(args.blocks)
    model = build(cfg, "cuda", torch.float16)
    model.train()
    ids = real_tokens(1, args.seq).cuda()
    off = offload.ActivationOffload().enable(model.model.layers)

    def step():
        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        (out.loss * LOSS_SCALE).backward()

    step()
    step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t = time.perf_counter()
        step()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t) * 1000
    path = tempfile.mktemp(suffix=".json")
    prof.export_chrome_trace(path)
    events = json.load(open(path))["traceEvents"]
    kernels, d2h, h2d, copy_bytes = [], [], [], {"DtoH": 0, "HtoD": 0}
    for e in events:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        iv = (e["ts"], e["ts"] + e["dur"])
        if e.get("cat") == "kernel":
            kernels.append(iv)
        elif e.get("cat") == "gpu_memcpy" and "DtoH" in e["name"]:
            d2h.append(iv)
            copy_bytes["DtoH"] += e.get("args", {}).get("bytes", 0)
        elif e.get("cat") == "gpu_memcpy" and "HtoD" in e["name"]:
            h2d.append(iv)
            copy_bytes["HtoD"] += e.get("args", {}).get("bytes", 0)
    k, c = merged(kernels), merged(d2h + h2d)
    busy = lambda iv: sum(b - a for a, b in iv) / 1000
    both = overlap_of(k, c) / 1000
    print(f"{torch.cuda.get_device_name()} | {args.blocks} blocks, batch 1 x {args.seq}, offload of all layers; one step {wall_ms:.0f} ms wall")
    print(f"kernels busy {busy(k):.0f} ms; copies busy {busy(c):.0f} ms (DtoH {copy_bytes['DtoH'] / 2 ** 30:.2f} GiB in {busy(merged(d2h)):.0f} ms, "
          f"HtoD {copy_bytes['HtoD'] / 2 ** 30:.2f} GiB in {busy(merged(h2d)):.0f} ms); copy time overlapping a kernel {both:.0f} ms "
          f"({100 * both / max(busy(c), 1e-9):.0f}% of the copy time)")
    off.disable()


PLANS = ("none", "ckpt all", "ckpt subset", "offload all", "offload subset")


def offload_bench(args):
    cfg = make_cfg(args.blocks)
    model = build(cfg, "cuda", torch.float16)
    model.train()
    layers = model.model.layers
    kinds = set(args.recompute)
    chosen = [i for i in range(len(layers)) if cfg.layer_kinds[i] in kinds]       # layers recomputed (or offloaded) in the "subset" plans
    ids = real_tokens(1, args.seq).cuda()
    weights = torch.cuda.memory_allocated() / 2 ** 30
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
            model.zero_grad(set_to_none=True)               # gradients are allocated during backward, as in a first step
            out = model(input_ids=ids, labels=ids, use_cache=False)
            (out.loss * LOSS_SCALE).backward()

        try:
            step()                                           # warm-up (Triton, pinned pool)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ms = wall(step, args.iters, warmup=1)
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            extra = f", pinned pool {off.pool.total / 2 ** 30:.1f} GiB, offloaded {off.stats['offloaded_bytes'] / 2 ** 30 / (args.iters + 2):.1f} GiB/step" if off else ""
            print(f"{plan:15s} {ms:8.0f} ms/step, peak {peak:.2f} GiB allocated (weights alone {weights:.2f}){extra}")
        except torch.OutOfMemoryError as e:
            print(f"{plan:15s} OOM ({str(e).split('.')[0]}; {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB allocated, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f})")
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
    a.add_argument("--scale", type=float, default=LOSS_SCALE)
    a.add_argument("--ckpt", action="store_true", help="gradient checkpointing on every layer, eager and captured")
    sub.add_parser("pcie")
    d = sub.add_parser("saved")
    d.add_argument("--seq", type=int, default=4096)
    c = sub.add_parser("overlap")
    c.add_argument("--blocks", type=int, default=4)
    c.add_argument("--seq", type=int, default=1024)
    b = sub.add_parser("offload")
    b.add_argument("--blocks", type=int, default=10)
    b.add_argument("--seq", type=int, default=4096)
    b.add_argument("--iters", type=int, default=3)
    b.add_argument("--recompute", nargs="+", default=["CSA", "HCA", "SWA", "MQA"], help="layer kinds of the subset plans")
    b.add_argument("--plans", nargs="+", default=list(PLANS), choices=PLANS)
    args = p.parse_args()
    {"graph": graph, "pcie": pcie, "overlap": overlap, "saved": saved, "offload": offload_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
