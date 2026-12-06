"""Time one CSA and one HCA layer (the default config's: d 1280, 24 heads x 128, CSA 4:1 top 512, HCA 128:1, window
128) forward + backward, Triton kernels (compressed_kernels.py) against the PyTorch reference (compressed._attend).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python tools/bench_compressed.py
    ... --lengths 4096 32768 131072 --kinds CSA HCA --impl kernel reference --dtype float16

Per (kind, length, implementation): ms per forward (training mode, indexer loss on) and per forward + backward, and
the peak memory above the layer's parameters, or OOM. The input is one sequence (batch 1) from position 0, gradient
into x and every parameter; the loss is sum(y * g) + the indexer KL. Each case runs in a fresh CUDA memory state.
"""

import argparse
import importlib.util
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:   # the checkout this script is in, whatever its directory is called
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["budgie2"] = module
    spec.loader.exec_module(module)

from budgie2 import Budgie2Config, compressed_kernels  # noqa: E402
from budgie2.compressed import CompressedAttention  # noqa: E402
from budgie2.rotary import RotaryEmbedding  # noqa: E402


def make_layer(kind, dtype):
    cfg = Budgie2Config()
    i = list(cfg.block_pattern).index(kind)
    torch.manual_seed(0)
    mod = CompressedAttention(cfg, i).cuda().to(dtype).train()
    with torch.no_grad():                     # random (not zero) sinks, pooling biases and indexer weights
        for n, p in mod.named_parameters():
            if p.dim() == 2 and "pool_bias" not in n:
                torch.nn.init.normal_(p, std=p.shape[1] ** -0.5)
            else:
                p.normal_(std=0.3)
    key = mod.rope_key
    rot = RotaryEmbedding(key[0], cfg.rope_theta, cfg.rope_extension if key[1] else None)
    return cfg, mod, rot


def step(mod, rot, T, dtype, backward):
    x = torch.randn(1, T, mod.q_proj.in_features, device="cuda", dtype=dtype, requires_grad=backward)
    pos = torch.arange(T, device="cuda")[None]
    rope = {mod.rope_key: rot(pos)}
    mod.aux = None
    with torch.set_grad_enabled(backward):
        y = mod(x, rope, None, None, None, None, 0)[0]
        if backward:
            loss = (y.float() * 1e-3).sum()
            if mod.aux is not None:
                loss = loss + mod.aux[0] / mod.aux[1]
            loss.backward()
    mod.aux = None


def measure(kind, T, impl, dtype, reps):
    compressed_kernels.ENABLED = impl == "kernel"
    cfg, mod, rot = make_layer(kind, dtype)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    res = {}
    try:
        for backward in (False, True):
            step(mod, rot, T, dtype, backward)                 # warm-up (compiles)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            for _ in range(reps):
                step(mod, rot, T, dtype, backward)
            torch.cuda.synchronize()
            res["fwd+bwd" if backward else "fwd"] = (time.perf_counter() - t) / reps * 1e3
            res["peak_gib" + ("" if backward else "_fwd")] = (torch.cuda.max_memory_allocated() - base) / 2**30
            mod.zero_grad(set_to_none=True)
    except torch.OutOfMemoryError:
        res["oom"] = True
    del mod
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 32768, 131072])
    ap.add_argument("--kinds", nargs="+", default=["CSA", "HCA"])
    ap.add_argument("--impl", nargs="+", default=["kernel", "reference"])
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    print(f"{torch.cuda.get_device_name()}, {args.dtype}, batch 1")
    for kind in args.kinds:
        for T in args.lengths:
            for impl in args.impl:
                r = measure(kind, T, impl, dtype, args.reps)
                if r.get("oom") and "fwd" not in r:
                    print(f"{kind} T={T:>7} {impl:>9}: OOM", flush=True)
                    continue
                line = f"{kind} T={T:>7} {impl:>9}: fwd {r['fwd']:9.1f} ms  peak {r['peak_gib_fwd']:6.2f} GiB"
                line += "  | fwd+bwd OOM" if r.get("oom") else f"  | fwd+bwd {r['fwd+bwd']:9.1f} ms  peak {r['peak_gib']:6.2f} GiB"
                print(line, flush=True)


if __name__ == "__main__":
    main()
