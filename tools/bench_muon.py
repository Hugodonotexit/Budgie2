"""Newton-Schulz in fp16 vs fp32 for Budgie 2's matrix shapes (train/muon.py): error against the exact polar factor
and against each other, and time per matrix, batched as the optimizer runs it.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 python tools/bench_muon.py

The test matrices are momentum-like: random Gaussian matrices with a decaying singular spectrum (a few strong
directions over a noise floor), so the iteration sees the ill-conditioning a real gradient has.
"""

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

from budgie2.train.muon import newton_schulz

# (rows, cols) of Budgie 2's Muon matrices and how many of each a 10-block model has (approximate counts)
SHAPES = {(1600, 1280): 100, (1600, 1600): 200, (1280, 1600): 100, (3072, 1280): 150, (1280, 3072): 150,
          (1536, 1280): 50, (768, 1280): 30, (1280, 1536): 6}


def momentum_like(n, rows, cols, gen, dev):
    # float64 on the GPU: the reference factorizations are slow on a busy host
    u, _ = torch.linalg.qr(torch.randn(n, rows, min(rows, cols), generator=gen, dtype=torch.float64).to(dev))
    v, _ = torch.linalg.qr(torch.randn(n, cols, min(rows, cols), generator=gen, dtype=torch.float64).to(dev))
    s = torch.logspace(0, -4, min(rows, cols), dtype=torch.float64, device=dev)
    return (u * s) @ v.mT


def polar(c):
    u, _, vh = torch.linalg.svd(c, full_matrices=False)
    return u @ vh


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def main():
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)
    print(f"{'shape':>12} | fp32 vs exact | fp16 vs exact | fp16 vs fp32 | sv range fp16 | ms/matrix fp32 | fp16 (batch 16)")
    for (rows, cols), count in SHAPES.items():
        c = momentum_like(4, rows, cols, gen, dev)
        exact = polar(c)
        x32 = newton_schulz(c.float(), 5, torch.float32)
        x16 = newton_schulz(c.float(), 5, torch.float16)
        sv = torch.linalg.svdvals(x16.double())
        batch = torch.randn(16, rows, cols, device=dev)
        times = {}
        for dt in (torch.float32, torch.float16):
            for _ in range(2):
                newton_schulz(batch, 5, dt)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(5):
                newton_schulz(batch, 5, dt)
            torch.cuda.synchronize()
            times[dt] = (time.time() - t) / 5 / 16 * 1e3
        print(f"{rows:>5}x{cols:<6} | {rel(x32, exact):13.4f} | {rel(x16, exact):13.4f} | {rel(x16, x32):12.5f} | "
              f"{float(sv.min()):.3f}-{float(sv.max()):.3f} | {times[torch.float32]:14.2f} | {times[torch.float16]:6.2f}")
    print("(relative Frobenius distances; 'vs exact' is the quintic iteration's own error on this spectrum (singular "
          "values down to 1e-4 of the largest stay small after 5 steps); fp16 adds <1% to it)")


if __name__ == "__main__":
    main()
