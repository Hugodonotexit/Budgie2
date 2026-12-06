"""Whole-model GPU checks (2026-12-06). Package importable as `budgie2` (see kda_gpu_check.py), one GPU:

    python tools/model_gpu_check.py full  [--seq 4096 --batch 1 --no-checkpoint]   the default 2.2B model, fp16 weights
    python tools/model_gpu_check.py small [--blocks 2 --seq 1024]                  GPU fp16 / fp32 against the CPU path

`full` builds the default Budgie2Config model directly on the GPU in fp16 (4.4 GB of weights, 4.4 GB of gradients),
runs forward + backward on real text (the repository's docs, tokenized), and prints loss, peak memory, ms per step and
whether any gradient is non-finite. Gradient checkpointing (one layer's activations at a time) is on unless
--no-checkpoint; the loss is multiplied by --scale first, the trainer's fp16 loss scale.

`small` builds a shallower model of the real widths (--blocks blocks of the default pattern) on the CPU in fp32 and
compares its loss, final hidden state and gradients with the same weights on the GPU in fp32 and in fp16 (the training
dtype, all fast paths on), which take the GPU paths: fused KDA kernels, manual backward, causal-conv1d, SDPA kernels.
"""

import argparse
import pathlib
import time

import numpy as np
import torch

from budgie2 import Budgie2Config, Budgie2ForCausalLM, gated_delta_manual as G, retention as R

ROOT = pathlib.Path(__file__).resolve().parents[1]


def real_tokens(n_rows, seq):
    """[n_rows, seq] ids of the repository's markdown docs, tokenized by the model's tokenizer (rows are different slices)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
    text = "\n\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"])
    ids = tok.encode(text).ids
    ids = (ids * (n_rows * seq // len(ids) + 2))[: n_rows * seq + n_rows]
    bos = Budgie2Config().bos_token_id
    return torch.tensor([[bos] + ids[r * seq: r * seq + seq - 1] for r in range(n_rows)])


def build(cfg, device, dtype, seed=0):
    torch.manual_seed(seed)
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = Budgie2ForCausalLM(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    model.model.embed.set_vocab_order(np.load(ROOT / "tokenizer" / "vocab_order.npy"))
    return model


def full(args):
    cfg = Budgie2Config()
    t0 = time.time()
    model = build(cfg, "cuda", torch.float16)
    n = sum(p.numel() for p in model.parameters())
    print(f"{torch.cuda.get_device_name()} | default model {n / 1e9:.3f}B parameters, fp16, built in {time.time() - t0:.0f} s; "
          f"weights {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB")
    if not args.no_checkpoint:
        model.gradient_checkpointing_enable()
    model.train()
    ids = real_tokens(args.batch, args.seq).cuda()
    print(f"batch {args.batch} x {args.seq} tokens, gradient checkpointing {'off' if args.no_checkpoint else 'on'}, loss scale {args.scale}")
    for step in range(args.steps):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        out = model(input_ids=ids, labels=ids, use_cache=False)
        (out.loss * args.scale).backward()
        torch.cuda.synchronize()
        dt = time.time() - t
        bad = [nme for nme, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        none = [nme for nme, p in model.named_parameters() if p.grad is None]
        print(f"step {step}: loss {out.loss.item():.4f} (lm {model.lm_loss.item():.4f}), {dt * 1000:.0f} ms, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB "
              f"(+{(torch.cuda.max_memory_allocated() - base) / 2 ** 30:.2f} over the weights), non-finite grads: {len(bad)}, parameters without a grad: {len(none)}")
        if bad:
            print("  non-finite:", bad[:8])
        if none and step == 0:
            print("  no grad:", none[:8])


def relerr(a, b):
    return ((a.float().cpu() - b.float().cpu()).norm() / b.float().cpu().norm().clamp_min(1e-30)).item()


def small(args):
    layers = 10 * args.blocks
    cfg = Budgie2Config(num_blocks=args.blocks, engram_layers=tuple(l for l in (0, 20, 60) if l < layers))
    cpu = build(cfg, "cpu", torch.float32)
    n = sum(p.numel() for p in cpu.parameters())
    ids = real_tokens(1, args.seq)
    print(f"{torch.cuda.get_device_name()} | {args.blocks} blocks ({cfg.num_hidden_layers} layers, {n / 1e9:.2f}B parameters), "
          f"{args.seq} tokens of real text; the reference is the CPU fp32 path")

    def go(model, ids):
        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        out.loss.backward()
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state.detach()
        grads = {nme: p.grad.detach().float().cpu() for nme, p in model.named_parameters() if p.grad is not None}
        return out.loss.item(), model.lm_loss.item(), hidden, grads

    ref = go(cpu, ids)
    print(f"CPU fp32: loss {ref[0]:.5f} (lm {ref[1]:.5f})")

    def group(name):
        """The kind of parameter, to see where a gradient error comes from."""
        if ".mixer" in name:
            return "mixer " + cfg.layer_kinds[int(name.split(".")[2])]
        for key in ("ffn", "engram", "embed", "head"):
            if key in name:
                return key
        return "norms etc."

    groups = sorted({group(k) for k in ref[3]})
    for name, dtype, path in (("GPU fp32, plain KDA path", torch.float32, "plain"), ("GPU fp32, fast KDA path", torch.float32, "fast"),
                              ("GPU fp16, fast KDA path", torch.float16, "fast")):
        R.CHUNK_MANUAL, G.FUSED, R.CHUNK_MM_DTYPE = (path == "fast", path == "fast", torch.float16 if path == "fast" else None)
        model = build(cfg, "cuda", dtype)
        model.load_state_dict(cpu.state_dict())         # the same weights (rounded to the dtype)
        res = go(model, ids.cuda())

        def gerr(keys):
            num = sum(((res[3][k] - ref[3][k]) ** 2).sum() for k in keys)
            return (num / sum((ref[3][k] ** 2).sum() for k in keys)).sqrt().item()

        print(f"{name}: loss {res[0]:.5f} (lm {res[1]:.5f}), |dloss| {abs(res[0] - ref[0]):.1e}; final hidden relative error "
              f"{relerr(res[2], ref[2]):.1e}; all gradients finite: {all(torch.isfinite(g).all() for g in res[3].values())}")
        print(f"    gradient relative error, whole vector {gerr(list(ref[3])):.1e}; by group: "
              + ", ".join(f"{g} {gerr([k for k in ref[3] if group(k) == g]):.1e}" for g in groups))
        del model
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("full")
    a.add_argument("--seq", type=int, default=4096)
    a.add_argument("--batch", type=int, default=1)
    a.add_argument("--steps", type=int, default=3)
    a.add_argument("--scale", type=float, default=1024.0)
    a.add_argument("--no-checkpoint", action="store_true")
    b = sub.add_parser("small")
    b.add_argument("--blocks", type=int, default=2)
    b.add_argument("--seq", type=int, default=1024)
    args = p.parse_args()
    {"full": full, "small": small}[args.cmd](args)


if __name__ == "__main__":
    main()
