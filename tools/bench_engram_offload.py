"""Cost of Engram host offload (engram_offload.py) on one GPU: what each step's jobs take, and how much of it shows up
in the step time, against the tables kept on the GPU with a fused AdamW.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 python tools/bench_engram_offload.py [--batch 3 --seq 4096]

The token ids are real text: Budgie 1 documents (read-only, from --data) decoded and retokenized with Budgie 2's
tokenizer, packed with a document start in front of each, so the number of distinct rows per batch is realistic. The
rest of the model is stood in for by fixed amounts of GPU matmul work (--compute-ms for forward + backward,
--optimizer-ms for the dense optimizer step), so the step time shows what the offload leaves on the critical path.
"""

import argparse
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:                       # the repository root as the package, as tests/conftest.py does
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["budgie2"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["budgie2"])

from budgie2 import Budgie2Config  # noqa: E402
from budgie2.configuration_budgie2 import DOC_START_ID  # noqa: E402
from budgie2.engram import EngramMemory  # noqa: E402
from budgie2.engram_offload import HostEngramStore  # noqa: E402


def real_batches(data, steps, B, T):
    """`steps` batches [B, T] of retokenized Budgie 1 text, and their document starts."""
    from tokenizers import Tokenizer
    old = Tokenizer.from_file("/home/hugo/hsa-transformers/tokenizer/tokenizer.json")
    new = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
    arr = np.memmap(data, dtype=np.uint16, mode="r")
    docs = np.load(data + ".docs.npy", mmap_mode="r")
    need, ids = steps * B * T, []
    for a, b in docs:
        text = old.decode(arr[a:b].tolist(), skip_special_tokens=True)
        ids += [DOC_START_ID] + new.encode(text, add_special_tokens=False).ids
        if len(ids) >= need:
            break
    ids = torch.tensor(ids[:need]).view(steps, B, T)
    return [(i, i == DOC_START_ID) for i in ids]


def burn(ms, a):
    """About `ms` of GPU work (calibrated fp16 matmuls)."""
    for _ in range(max(1, round(ms / burn.ms_per))):
        a = torch.mm(a, a) * 1e-3
    return a


def calibrate(a):
    for _ in range(20):                            # warm-up (cuBLAS initialisation, clocks)
        a = torch.mm(a, a) * 1e-3
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        a = torch.mm(a, a) * 1e-3
    torch.cuda.synchronize()
    burn.ms_per = (time.perf_counter() - t0) * 1000 / 50


def run(mode, cfg, batches, args, dev, threads):
    """Mean step time of `mode` ("none", "gpu", "sync", "stale") over the batches after warm-up, plus the store's
    per-step stats (profiled run) and peak memory."""
    torch.manual_seed(0)
    mem = EngramMemory(cfg)
    proj = torch.nn.Linear(mem.out_dim, cfg.hidden_size, bias=False).to(dev, torch.float16)
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    store = opt = None
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    if mode == "gpu":
        mem.to(dev)
        opt = torch.optim.AdamW(mem.parameters(), lr=1e-3, weight_decay=0.0, fused=True)
    elif mode in ("sync", "stale"):
        store = HostEngramStore(mem, dev, lr=1e-3, staleness=int(mode == "stale"), dtype=torch.float16,
                                threads=threads, profile=args.profile)
    times, stats = [], []
    if store is not None:
        store.prefetch(batches[0][0])
    for k, (ids, starts) in enumerate(batches):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nxt = batches[(k + 1) % len(batches)]
        if store is not None:
            # Before this step's forward (the documented call order): the next step's rows are planned now; with
            # staleness 1 also gathered now, synchronously only after this step's update is queued.
            store.prefetch(nxt[0])
        x = ids.to(dev, non_blocking=True)
        if mode != "none":
            m = mem(x)                             # no document masking (as in pretraining)
            loss = proj(m.to(torch.float16)).float().square().mean()
        a = burn(args.compute_ms / 2, a)           # the rest of the forward
        if mode != "none":
            loss.backward()
        a = burn(args.compute_ms / 2, a)           # the rest of the backward
        if store is not None:
            store.step()
        elif opt is not None:
            opt.step()
            opt.zero_grad(set_to_none=True)
        a = burn(args.optimizer_ms, a)             # the dense optimizer step
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if store is not None and k > 0:
            stats.append(dict(store.stats))
    if store is not None:
        store.synchronize()
        store.close()
    peak = torch.cuda.max_memory_allocated(dev) - base
    warm = args.warmup
    out = {"mode": mode, "threads": threads, "step_ms": 1000 * float(np.mean(times[warm:])),
           "step_ms_std": 1000 * float(np.std(times[warm:])), "peak_gpu_mib": peak / 2**20}
    if stats:
        keys = [k for k in stats[0] if isinstance(stats[0][k], (int, float))]
        out["stats"] = {k: float(np.mean([s[k] for s in stats[warm:] if k in s])) for k in keys}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--compute-ms", type=float, default=400.0)
    p.add_argument("--optimizer-ms", type=float, default=100.0)
    p.add_argument("--threads", type=int, nargs="+", default=[8, torch.get_num_threads()],
                   help="the store's CPU threads (each value is one run per mode)")
    p.add_argument("--profile", action="store_true", help="time the copies with CUDA events (adds synchronizations)")
    p.add_argument("--data", default="/home/hugo/dolma_data/budgie_data/fineweb_edu/fineweb_edu_0000.bin")
    p.add_argument("--json", help="write the results here")
    args = p.parse_args()
    dev = torch.device("cuda")
    cfg = Budgie2Config(engram_offload=True)
    batches = real_batches(args.data, args.steps, args.batch, args.seq)
    calibrate(torch.randn(4096, 4096, device=dev, dtype=torch.float16))
    print(f"{torch.cuda.get_device_name(dev)}; {burn.ms_per:.2f} ms per burn matmul; batch {args.batch} x {args.seq}",
          flush=True)
    results = []
    for mode, threads in [("none", args.threads[0]), ("gpu", args.threads[0])] + \
            [(m, t) for t in args.threads for m in ("sync", "stale")]:
        cfg.engram_offload = mode in ("sync", "stale")
        r = run(mode, cfg, batches, args, dev, threads)
        results.append(r)
        print(json.dumps(r), flush=True)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({"args": vars(args), "results": results}, indent=1))


if __name__ == "__main__":
    main()
