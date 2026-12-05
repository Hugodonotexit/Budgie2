"""Budgie 2 size report: parameters by group, decoding-cache bytes (per token and in total at several lengths) and an
estimate of forward FLOPs per token, for the default config or a config.json.

    python tools/count_params.py                 # Budgie2Config()
    python tools/count_params.py path/to/dir     # a saved model's config.json

The model is built on the meta device, so nothing is allocated. Cache bytes assume bf16 / fp16 K/V and entries (2
bytes), the KDA state as config.kda_state_dtype (fp16 + one fp32 scale per row, or fp32), conv states in 2 bytes.
"""

import argparse
import importlib.util
import pathlib
import sys
from collections import defaultdict

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:                       # the repository root as the package, as tests/conftest.py does
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["budgie2"] = module
    spec.loader.exec_module(module)

from budgie2 import Budgie2Config, Budgie2ForCausalLM  # noqa: E402
from budgie2.patterns import AttentionPattern  # noqa: E402

LENGTHS = (4096, 32768, 131072, 524288)
B2 = 2   # bytes per cached element


def params(model):
    groups = defaultdict(int)
    for name, p in model.named_parameters():
        n = p.numel()
        if name.startswith("model.embed.adaptive") or name.startswith("head."):
            groups["embedding + head (adaptive, tied)"] += n
        elif name.startswith("model.embed.engram") or name.startswith("model.engram."):
            groups["engram tables" if "tables" in name else "engram projections + norms"] += n
        elif name.startswith("model.vision"):
            groups["vision"] += n
        elif name.startswith("model.layers."):
            i = int(name.split(".")[2])
            part = name.split(".")[3]
            kind = model.config.layer_kinds[i]
            groups[f"FFN" if part in ("ffn", "ffn_norm") else f"{kind} mixers"] += n
        else:
            groups["other"] += n
    return groups


def cache_bytes(cfg, T):
    """(bytes growing with T, fixed bytes) of one sequence's cache after T tokens."""
    grow = fixed = 0
    d = cfg.hidden_size
    for i in range(cfg.num_hidden_layers):
        spec = cfg.layer_spec(i)
        owner = cfg.kv_owner(i) is None
        mixer = spec["mixer"]
        fixed += (cfg.ffn_conv_kernel - 1) * d * B2                                     # FFN conv
        if mixer == "kda":
            H, dk = cfg.kda_heads, cfg.kda_head_dim
            fixed += H * dk * dk * (B2 if cfg.kda_state_dtype == "float16" else 4)
            fixed += H * dk * 4 if cfg.kda_state_dtype == "float16" else 0             # per-row scales
            fixed += (cfg.kda_conv_kernel - 1) * d * B2
            continue
        fixed += (spec["conv"] - 1) * d * B2 * (2 if owner else 1)                     # Q conv (+ K/V conv)
        if not owner:
            continue
        if mixer == "attention":
            per = 2 * spec["kv_heads"] * spec["head_dim"] * B2
            keep = AttentionPattern(spec["window"], spec["dilation"]).keep_past
            grow += per * (T if keep is None else min(T, keep))
        else:
            m, D = spec["compress"], spec["head_dim"]
            Di = spec.get("index_dim", 0) if mixer == "csa" else 0
            grow += (T // m) * (D + Di) * B2
            sets = 2 if spec["overlap"] else 1
            feat = 2 * sets * (D + Di)
            fixed += (spec["window"] - 1) * D * B2 + 2 * m * feat * B2                  # window tokens + pooling tail
    return grow, fixed


def long_range_bytes(cfg, lo=1 << 17, hi=1 << 19):
    """Cache bytes each token adds between lo and hi (past every SWA window, inside MQA's reach)."""
    return (cache_bytes(cfg, hi)[0] - cache_bytes(cfg, lo)[0]) / (hi - lo)


def per_token_bytes(cfg, T=1 << 19):
    """Cache bytes per token, averaged over the first T tokens (512k: the whole context, past SWA's window)."""
    return cache_bytes(cfg, T)[0] / T


def flops_per_token(cfg, matmul_params, T):
    """Forward FLOPs per token, averaged over a T-token sequence: 2 * matmul weights + the token mixing."""
    f = 2.0 * matmul_params
    H = cfg.num_attention_heads
    for i in range(cfg.num_hidden_layers):
        spec = cfg.layer_spec(i)
        mixer = spec["mixer"]
        if mixer == "kda":
            Hk, dk, C = cfg.kda_heads, cfg.kda_head_dim, cfg.kda_chunk
            f += Hk * (6 * dk * dk + 4 * C * dk)                       # state read/update + intra-chunk terms
        elif mixer == "attention":
            reach = T / 2 if spec["window"] is None else min(T / 2, spec["window"])
            f += 4 * H * spec["head_dim"] * reach
        else:
            entries = T / 2 / spec["compress"]
            seen = min(entries, spec["top_k"]) if mixer == "csa" else entries
            f += 4 * H * spec["head_dim"] * (seen + spec["window"])
            if mixer == "csa":
                f += 2 * spec["index_heads"] * spec["index_dim"] * entries
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", help="a directory with config.json (default: Budgie2Config())")
    args = ap.parse_args()
    cfg = Budgie2Config.from_pretrained(args.config) if args.config else Budgie2Config()
    with torch.device("meta"):
        model = Budgie2ForCausalLM(cfg)
    groups = params(model)
    total = sum(groups.values())
    print(f"Budgie 2: {cfg.num_blocks} blocks x {len(cfg.block_pattern)} layers {cfg.block_pattern}, d {cfg.hidden_size}")
    print("\nparameters")
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<36} {v / 1e6:9.1f} M")
    print(f"  {'total':<36} {total / 1e6:9.1f} M  ({total / 1e9:.3f} B)")
    ffn = groups.get("FFN", 0)
    attn = sum(v for k, v in groups.items() if k.endswith("mixers"))
    print(f"  FFN / mixers: {ffn / attn:.2f}x")

    print(f"\ndecoding cache (one sequence; KDA state {cfg.kda_state_dtype})")
    b, a = long_range_bytes(cfg), per_token_bytes(cfg)
    print(f"  per token past the SWA windows: {b:,.0f} B = {b / 1024:.2f} KiB (average over the first 512k: {a:,.0f} B)")
    _, fixed = cache_bytes(cfg, 0)
    print(f"  fixed (KDA states, conv states, compressed windows and tails): {fixed / 2**20:.1f} MiB")
    for T in LENGTHS:
        g, fx = cache_bytes(cfg, T)
        print(f"  {T:>9,} tokens: {(g + fx) / 2**30:7.3f} GiB")

    lookup = sum(p.numel() for n, p in model.named_parameters()
                 if "embed." in n or n.startswith("head.") or "pool_bias" in n or n.endswith("sinks"))
    matmul = total - lookup - groups.get("vision", 0)
    print("\nforward FLOPs per token (estimate; training ~3x)")
    for T in LENGTHS:
        print(f"  {T:>9,} context: {flops_per_token(cfg, matmul, T) / 1e9:6.2f} GFLOP")


if __name__ == "__main__":
    main()
