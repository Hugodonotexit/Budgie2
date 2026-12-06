"""Synthetic data in the Budgie 2 shard format, and a tiny model, for the trainer's tests and gpu_smoke.py.

write_shards() writes a data root like the real one (data.py's FORMAT): manifest.json, <cat>_<nnnn>.bin (uint32),
<file>.bin.docs.npy, and <file>.mask for masked categories. Documents start with the document-start id and follow a
regular pattern with a little noise (documents()), so a model can learn them within a few steps (a loss that falls
shows the update is wired right).
"""

import json
import os

import numpy as np

# A tiny Budgie 2 with every layer kind, small enough for CPU tests (the same shape as tests/test_model.py's).
TINY_VOCAB, TINY_BOS = 300, 1
TINY_MODEL = dict(
    vocab_size=TINY_VOCAB, hidden_size=32, num_attention_heads=4, num_blocks=2, intermediate_size=[40, 40, 40],
    adaptive_cutoffs=[20, 80], kda_heads=2, kda_head_dim=8, kda_chunk=8, kda_gate_rank=4, kda_half_life_range=[2, 256],
    engram_orders=[2, 3, 4], engram_heads=2, engram_buckets=64, engram_dim=4, engram_layers=[0, 6, 13],
    max_position_embeddings=4096, kda_state_dtype="float32", pad_token_id=0, bos_token_id=TINY_BOS, eos_token_id=2,
    mixer_types={
        "KDA": {"mixer": "kda"},
        "SWA": {"mixer": "attention", "window": 6, "dilation": 2, "kv_heads": 2, "head_dim": 16, "rope_dims": 16,
                "extend": False, "conv": 4},
        "CSA": {"mixer": "csa", "head_dim": 16, "compress": 4, "overlap": True, "top_k": 3, "window": 6,
                "index_heads": 2, "index_dim": 8, "rope_dims": 8, "extend": True, "conv": 4},
        "HCA": {"mixer": "hca", "head_dim": 16, "compress": 8, "overlap": False, "window": 5, "rope_dims": 8,
                "extend": True, "conv": 3},
        "MQA": {"mixer": "attention", "window": 9, "dilation": 2, "kv_heads": 1, "head_dim": 16, "rope_dims": 8,
                "extend": True, "conv": 4},
    },
    block_pattern=["KDA", "SWA", "KDA", "HCA", "KDA", "SWA", "KDA", "CSA", "KDA", "MQA"],
)


def documents(rng, n_tokens, vocab, bos, low=3, high=None, mean_len=200, noise=0.05):
    """A token stream of whole documents (each starting with bos), n_tokens long (the last document cut). Within a
    document token j is low + (start + j * stride) mod (high - low), with a random start and stride per document, and a
    fraction `noise` of the tokens replaced by random ones: predictable from context, not from the token alone."""
    high = min(vocab, high or vocab)
    span = high - low
    lengths = np.maximum(2, rng.exponential(mean_len, size=n_tokens // 2 + 2).astype(np.int64))
    cut = int(np.searchsorted(np.cumsum(lengths), n_tokens)) + 1
    lengths = lengths[:cut]
    first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    doc = np.repeat(np.arange(len(lengths)), lengths)[:n_tokens]
    j = np.arange(n_tokens) - first[doc]
    start, stride = rng.integers(0, span, size=len(lengths)), rng.integers(1, 17, size=len(lengths))
    out = low + (start[doc] + (j - 1) * stride[doc]) % span
    flip = rng.random(n_tokens) < noise
    out[flip] = rng.integers(low, high, size=int(flip.sum()))
    out[j == 0] = bos
    return out.astype(np.int64)


def write_shards(root, categories, vocab=TINY_VOCAB, bos=TINY_BOS, seed=0, mean_len=200, high=None):
    """categories: {name: (files, tokens per file, masked)}. Masked categories get a .mask with every other document
    unmasked (loss) and the rest masked (no loss), as SFT prompts / answers alternate. Returns the manifest."""
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(seed)
    cats = {}
    for name, (n_files, n_tokens, masked) in categories.items():
        os.makedirs(os.path.join(root, name), exist_ok=True)
        files = []
        for k in range(n_files):
            path = os.path.join(root, name, f"{name}_{k:04d}.bin")
            ids = documents(rng, n_tokens, vocab, bos, mean_len=mean_len, high=high)
            ids.astype(np.uint32).tofile(path)
            starts = np.flatnonzero(ids == bos)
            ends = np.append(starts[1:], len(ids))
            np.save(path + ".docs.npy", np.stack([starts, ends], 1).astype(np.int64))
            entry = {"path": path, "num_tokens": int(n_tokens)}
            if masked:
                doc = np.cumsum(ids == bos) - 1
                (doc % 2 == 0).astype(np.uint8).tofile(path[:-4] + ".mask")
                entry["mask"] = path[:-4] + ".mask"
            files.append(entry)
        cats[name] = {"num_files": n_files, "total_tokens": int(n_files * n_tokens), "files": files}
    manifest = {"tokenizer_dir": "synthetic", "vocab_size": vocab, "dtype": "uint32", "categories": cats}
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return manifest


def tiny_overrides(data_dir, output_dir, steps=3, seq_len=64, tokens_per_step=None, mix=None, **extra):
    """BUDGIE2_TRAIN_OVERRIDES-style fields for a CPU run of the tiny model on write_shards() data (stage "smoke")."""
    out = {
        "data_dir": data_dir, "output_dir": output_dir, "model_config": TINY_MODEL, "vocab_order": "", "embed_init": "",
        "stage.phases": [[steps, seq_len]], "stage.tokens_per_step": tokens_per_step or 4 * seq_len,
        "stage.mix": mix or [[0.0, {"web": 1.0}]], "stage.lr": [[0, 3e-3]], "stage.csa_dense_steps": 0,
        "micro_tokens": 2 * seq_len, "eval_interval": 0, "eval_windows": 8, "eval_seq_len": seq_len,
        "save_interval": 1000, "log_interval": 1, "kernels": [], "scaler_init": 1.0, "checkpoint_fraction": 0.0, "recompute": "manual",
    }
    out.update(extra)
    return out
