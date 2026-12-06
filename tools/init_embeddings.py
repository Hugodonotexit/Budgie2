"""Build (and cache) the Qwen-derived table embed_init uses, and print what the initialisation keeps.

    python tools/init_embeddings.py                         # Qwen3.5-2B from the HF cache, default config + vocab order
    python tools/init_embeddings.py --qwen /path/to/snapshot --power 0.5
    python tools/init_embeddings.py --no-cache --json report.json

Runs init_adaptive_from_qwen on a freshly built AdaptiveInput of Budgie2Config() (only the embedding tables, not the
whole model) with tokenizer/vocab_order.npy, so the table lands in cache/embed_init/ (git-ignored) under the key the
trainer's call computes for the same Qwen source, vocabulary order and weighting: the trainer then never reads Qwen's
~1 GB tensor. Prints the share of the (weighted) energy the PCA keeps at 1280 / 640 / 320 / 160 components and, per
adaptive cluster, the share its width keeps.
"""

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:                       # the repository root as the package, as tests/conftest.py does
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["budgie2"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["budgie2"])
from budgie2 import Budgie2Config  # noqa: E402
from budgie2.embed_init import CACHE_DIR, DEFAULT_POWER, DEFAULT_QWEN, init_adaptive_from_qwen  # noqa: E402
from budgie2.embeddings import AdaptiveInput  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qwen", default=DEFAULT_QWEN, help="Hub id in the local HF cache, snapshot dir or .safetensors file")
    ap.add_argument("--power", type=float, default=DEFAULT_POWER, help="PCA weight = token frequency ** power")
    ap.add_argument("--order", type=pathlib.Path, default=ROOT / "tokenizer" / "vocab_order.npy")
    ap.add_argument("--cache-dir", type=pathlib.Path, default=CACHE_DIR)
    ap.add_argument("--no-cache", action="store_true", help="compute without reading or writing the cache")
    ap.add_argument("--json", type=pathlib.Path, help="also write the report here")
    args = ap.parse_args()

    cfg = Budgie2Config()
    ada = AdaptiveInput(cfg)
    with torch.no_grad():
        for p in ada.parameters():
            p.normal_(0.0, cfg.initializer_range)
    ada.set_vocab_order(np.load(args.order))
    info = init_adaptive_from_qwen(ada, power=args.power, init_std=cfg.initializer_range, source=args.qwen,
                                   cache_dir=None if args.no_cache else args.cache_dir)
    print(f"Qwen {info.get('source', args.qwen)}: {info['qwen_dim']} -> {info['dim']} dims, {info['kept_tokens']:,} kept "
          f"tokens, weight = frequency ** {args.power}, scale {info['scale']:.4f} (row RMS {info['init_std']})")
    for k in sorted(info["energy_kept"], key=int, reverse=True):
        print(f"  top {int(k):>4} components keep {100 * info['energy_kept'][k]:5.1f}% of the weighted energy "
              f"({100 * info['energy_kept_unweighted'][k]:5.1f}% unweighted)")
    for c in info["clusters"]:
        print(f"  cluster {c['cluster']} ranks {c['ranks'][0]:>6}-{c['ranks'][1]:<6} width {c['width']:>4}: "
              f"{c['rows_set']:,} rows from Qwen, {c['rows_kept_random']} random, "
              f"{100 * c['energy_kept']:.1f}% of its 1280-dim vectors' weighted energy kept")
    if args.json:
        args.json.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
