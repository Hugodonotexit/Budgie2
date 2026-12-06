"""GPU checks of KDA's fast paths at Budgie 2's real shapes (2026-12-06). Run it on one GPU, from the repository's parent
directory or with the package importable as `budgie2`:

    python tools/kda_gpu_check.py layer  [--tokens 4096 --batch 1 --ordinal 0]   accuracy + time + memory of one KDA layer
    python tools/kda_gpu_check.py decode [--batches 1 8 32]                      the decode kernel against the eager step

`layer` builds the default model's KDAMixer (24 heads x 128, chunk 128, width 1280) with fp16 weights and runs the same
weights and input through

    fast      all switches on (manual backward + fused CUDA chunk kernels + fp16 matmuls + Triton scan), the default
    manual    the same without the fused kernels (BUDGIE2_BRANCH_FUSED=0)
    plain     autograd through retention.kda_chunked in fp32 (BUDGIE2_BRANCH_MANUAL=0, BUDGIE2_BRANCH_MM="")
    fp64      the same chunked code on fp64 copies of the weights: the reference (falls back to `plain` if it does not fit)

and prints the relative errors of the output, of the input gradient and of every parameter's gradient against the
reference (norm of the difference over norm of the reference), forward + backward milliseconds and the peak memory
above the weights. `decode` runs kda_decode.step on random states at batch sizes 1 / 8 / 32 against the eager path
(retention.kda_chunked with one token) for fp16 and fp32 cached state, and times both per layer-step.
"""

import argparse
import copy
import time

import torch

from budgie2 import Budgie2Config, gated_delta_manual as G, kda_decode, kda_manual, retention as R
from budgie2.kda import KDAMixer, load_state, store_state


def make_layer(ordinal, seed=0):
    """A default-config KDAMixer, fp16 weights, with the decay / write-strength / gate parameters made non-trivial (their
    initial zeros would make every channel of a head decay at the same rate)."""
    cfg = Budgie2Config()
    layer = KDAMixer(cfg, cfg.kda_layers()[ordinal])
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if "conv" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.4)
            elif name == "dt_bias":
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            elif name in ("a_proj.weight", "a_up.weight", "head_gate.weight", "b_proj.weight"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.025)
            elif name in ("gain", "g"):
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=g))
    return layer.half().cuda()


def configure(path):
    """Set the module-level switches (they are read at call time) for one of the paths above."""
    fast = path in ("fast", "manual")
    R.CHUNK_MANUAL = fast
    G.FUSED = path == "fast"
    R.CHUNK_MM_DTYPE = torch.float16 if fast else None


def run(layer, x, cot, timing=None, doc_pos=None):
    """One forward + backward; returns (y, dx, {name: grad}), all fp32 on the GPU. timing: (iterations, warmup) to also
    time it with CUDA events and track the memory: returns (..., ms, peak MiB above the weights, MiB saved by forward)."""
    x = x.clone().requires_grad_()

    def once():
        layer.zero_grad(set_to_none=True)
        x.grad = None
        y = layer(x, None, doc_pos)
        saved = torch.cuda.memory_allocated()
        (y * cot).sum().backward()
        return y, saved

    B, T = x.shape[:2]
    if doc_pos is None:
        doc_pos = torch.arange(1, T + 1, device=x.device)[None].expand(B, T)       # one document per row
    if timing is None:
        y, _ = once()
    else:
        iters, warmup = timing
        for _ in range(warmup):
            once()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            y, saved = once()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / iters
        peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
        saved = (saved - base) / 2 ** 20
    grads = {n: p.grad.detach().float().clone() for n, p in layer.named_parameters() if p.grad is not None}
    out = (y.detach().float(), x.grad.detach().float(), grads)
    return out if timing is None else out + (ms, peak, saved)


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def layer_check(args):
    layer = make_layer(args.ordinal)
    B, T, d = args.batch, args.tokens, layer.q_proj.in_features
    g = torch.Generator().manual_seed(1)
    x = torch.randn(B, T, d, generator=g).half().cuda()
    cot = torch.randn(B, T, d, generator=g).cuda()
    print(f"{torch.cuda.get_device_name()} | KDA layer {layer.layer_idx} (ordinal {args.ordinal}), B {B} x T {T}, "
          f"{layer.heads} heads x {layer.head_dim}, chunk {layer.chunk}")
    doc_pos = None
    if args.docs:                                         # packed documents: a start every ~200 - 3000 tokens, not on chunk edges
        starts = torch.rand(B, T, generator=g) < 1 / 700
        starts[:, 0] = True
        starts[:, 1::128][:, ::3] = True                  # and some right after a chunk's first token
        doc_pos = R.document_positions(starts.cuda())
    run_ = lambda layer, x, cot, timing=None: run(layer, x, cot, timing, doc_pos)
    configure("plain")
    for ref_name, dtype in (("fp64", torch.float64), ("fp32 weights and projections", torch.float32)):
        try:
            lref = copy.deepcopy(layer).to(dtype)
            ref = run_(lref, x.to(dtype), cot.to(dtype))
            ref = (ref[0].float(), ref[1].float(), {n: v.float() for n, v in ref[2].items()})
            break
        except torch.OutOfMemoryError:
            print(f"the {ref_name} reference does not fit")
        finally:
            lref = None
            torch.cuda.empty_cache()
    results = {}
    for path in ("fast", "manual", "plain"):
        configure(path)
        kda_manual.PATHS.clear()
        lay = layer if path != "plain" else copy.deepcopy(layer)
        results[path] = run_(lay, x, cot, timing=(args.iters, 2))
        print(f"  {path:7s} kernels used: {dict(kda_manual.PATHS) or 'autograd through kda_chunked'}")
        torch.cuda.empty_cache()
    print(f"errors against {ref_name} (norm of the difference / norm of the reference)")
    names = sorted(ref[2])
    for path, res in results.items():
        gerr = {n: rel(res[2][n], ref[2][n]) for n in names}
        worst = max(gerr, key=gerr.get)
        print(f"  {path:7s} output {rel(res[0], ref[0]):.2e}  dx {rel(res[1], ref[1]):.2e}  "
              f"param grads: median {sorted(gerr.values())[len(gerr) // 2]:.2e}, worst {gerr[worst]:.2e} ({worst})")
        if args.verbose:
            print("          " + " ".join(f"{n}:{e:.1e}" for n, e in gerr.items()))
    print("fwd+bwd per layer")
    for path, res in results.items():
        print(f"  {path:7s} {res[3]:8.1f} ms   peak {res[4]:8.0f} MiB above the weights   kept by forward {res[5]:8.0f} MiB")
    fin = all(torch.isfinite(res[0]).all() and torch.isfinite(res[1]).all() for res in results.values())
    print("all finite:", bool(fin))


def eager_step(S_stored, q, k, v, lam, beta, reset, state_dtype, dtype=torch.float32):
    """The eager one-token update (retention.kda_chunked, the cached decoding path without the kernel), from a stored
    state, in `dtype`; -> (o [B, H, dv], new stored state)."""
    B = q.shape[0]
    S = load_state(S_stored)
    dp = torch.where(reset, torch.ones(B, dtype=torch.int64, device=q.device), torch.full((B,), 2, dtype=torch.int64, device=q.device))
    args = [t[:, None].to(dtype) for t in (q, k, v, lam, beta)]
    o, S2 = R.kda_chunked(*args, dp[:, None], S.to(dtype), 1)
    return o[:, 0].float(), store_state(S2.float(), state_dtype)


def decode_check(args):
    print(f"{torch.cuda.get_device_name()} | kda_decode.step vs the eager step, 24 heads x 128; errors are against the fp64 "
          "eager step on the same stored state (norm of the difference / norm of the reference)")
    H, dk = 24, 128
    for state_dtype in ("float16", "float32"):
        for B in args.batches:
            g = torch.Generator().manual_seed(B)
            r = lambda *s: torch.randn(*s, generator=g).cuda()
            S0 = r(B, H, dk, dk) * 0.3
            q, k = torch.nn.functional.normalize(r(B, H, dk), dim=-1), torch.nn.functional.normalize(r(B, H, dk), dim=-1)
            v, beta = r(B, H, dk), torch.sigmoid(r(B, H))
            lam = (torch.rand(B, H, dk, generator=g).cuda() * 1.25).clamp(min=1e-6)
            reset = torch.zeros(B, dtype=torch.bool).cuda()
            reset[::5] = True                                         # some rows start a document at this token
            stored = store_state(S0, state_dtype)
            configure("plain")                                        # no fp16 matmul operands in the reference
            o_true, new_true = eager_step(stored, q, k, v, lam, beta, reset, state_dtype, torch.float64)
            configure("fast")                                         # the eager path as the model runs it (fp16 operands)
            o_eager, new_eager = eager_step(stored, q, k, v, lam, beta, reset, state_dtype)
            S, scale = stored[0].clone(), None if stored[1] is None else stored[1].clone()
            o = kda_decode.step(S, scale, q, k, v, lam, beta, reset)
            S_true = load_state(new_true)
            row = (f"  {state_dtype:8s} B {B:3d}: kernel output {rel(o, o_true):.1e} state {rel(load_state((S, scale)), S_true):.1e}"
                   f" | eager output {rel(o_eager, o_true):.1e} state {rel(load_state(new_eager), S_true):.1e}")

            def wall(fn, iters=100):
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
                return (time.perf_counter() - t) / iters * 1e6

            def graphed(fn, iters=200):
                """GPU time of fn alone: captured once, replayed back to back (no Python or launch cost)."""
                fn()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    fn()
                return wall(graph.replay, iters)

            step = lambda: kda_decode.step(S, scale, q, k, v, lam, beta, reset)
            t_wall, t_gpu = wall(step), graphed(step)
            t_eager = wall(lambda: eager_step(stored, q, k, v, lam, beta, reset, state_dtype))
            print(row + f"\n{'':14s}   {t_wall:6.1f} us wall / {t_gpu:6.1f} us GPU per layer-step (kernel) vs {t_eager:7.1f} us wall (eager)")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("layer")
    a.add_argument("--tokens", type=int, default=4096)
    a.add_argument("--batch", type=int, default=1)
    a.add_argument("--ordinal", type=int, default=0, help="which of the 50 KDA layers (sets the half-lives)")
    a.add_argument("--iters", type=int, default=5)
    a.add_argument("--docs", action="store_true", help="pack several documents per row (state restarts, also inside chunks)")
    a.add_argument("--verbose", action="store_true")
    b = sub.add_parser("decode")
    b.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    args = p.parse_args()
    {"layer": layer_check, "decode": decode_check}[args.cmd](args)


if __name__ == "__main__":
    main()
