"""Start Budgie 2's adaptive embedding tables from a Qwen3.5 model's token embeddings (docs/embedding-init.md).

Budgie 2's tokenizer is Qwen3.5's, trimmed (docs/tokenizer.md), so every Budgie token but the 16 Budgie-only ones has a
row in Qwen's (tied) embedding matrix. Those rows are mapped linearly into Budgie's tables:

1. A weighted, uncentered PCA of the kept tokens' Qwen embeddings (2048 dims for Qwen3.5-2B) gives the best
   hidden_size-dimensional subspace; every kept token's vector in it (`qwen_table`) is the starting point.
   Uncentered (second-moment) because Budgie's tables and projections have no bias and the tied head scores tokens
   by dot products: what has to survive is each vector itself, the common mean included, not its deviation from
   the mean. Tokens are weighted by frequency**power (default sqrt), the frequency estimated from their rank
   (`rank_frequencies`), so the subspace favours the tokens the model sees without ignoring the rare ones.
2. One scale makes the kept rows' RMS equal config.initializer_range, the RMS the random init gives every row of
   the first cluster, so the residual stream and the tied, soft-capped logits start at the usual size.
3. First cluster (full width): its rows are those vectors. Cluster i > 0 (width w): the rank-w subspace that best
   approximates that cluster's vectors (weighted uncentered SVD, V_i with orthonormal columns) gives its rows,
   x V_i / c, and its projection, weight = c V_i, so projecting a row up gives x V_i V_i^T, the best rank-w
   approximation of x, and the head (which projects the hidden state DOWN through the same Linear) scores it
   against exactly that vector. c makes the projection's RMS initializer_range.

Budgie-only tokens (student_to_qwen == -1) keep their random rows, and no other parameter changes.

    model = Budgie2ForCausalLM(config)
    model.model.embed.set_vocab_order(np.load("tokenizer/vocab_order.npy"))
    info = init_adaptive_from_qwen(model)        # Qwen3.5-2B from the HF cache, or the cached table
"""

import hashlib
import json
import os
import pathlib

import numpy as np
import torch

from .embeddings import AdaptiveInput

ROOT = pathlib.Path(__file__).resolve().parent
TOKENIZER_DIR = ROOT / "tokenizer"
CACHE_DIR = ROOT / "cache" / "embed_init"             # git-ignored
DEFAULT_QWEN = "Qwen/Qwen3.5-2B"
EMBED_KEY = "model.language_model.embed_tokens.weight"
DEFAULT_POWER = 0.5


def load_qwen_embeddings(source=DEFAULT_QWEN, key=EMBED_KEY):
    """Qwen's token embedding matrix [rows, d] as fp32, reading only that tensor. source: a .safetensors file, a
    snapshot directory, or a Hub repo id already in the local HF cache (never downloaded)."""
    from safetensors import safe_open
    path = pathlib.Path(source)
    if not path.exists():
        from huggingface_hub import snapshot_download
        path = pathlib.Path(snapshot_download(str(source), local_files_only=True,
                                              allow_patterns=["*.json", "*.safetensors"]))
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.exists():
            path = path / json.loads(index.read_text())["weight_map"][key]
        else:
            path = next(path.glob("*.safetensors"))
    with safe_open(str(path), "pt") as f:
        return f.get_tensor(key).float()


def rank_frequencies(vocab_size, counts_json=TOKENIZER_DIR / "vocab_counts.json"):
    """Estimated share of tokens [vocab_size] at each frequency rank (sums to 1), from tools/vocab_order.py's summary:
    the exact share of every block of 1,024 ranks (from `top_rank_share`, cumulative), spread over the block in
    proportion to 1/(rank+1) (Zipf), and 0 for the `unseen_tokens` ranks at the end, which never appeared. For a
    vocabulary of another size than the summary's (test configurations): a plain Zipf law over all ranks."""
    d = json.loads(pathlib.Path(counts_json).read_text())
    if d.get("vocab_size") != vocab_size:
        z = 1.0 / np.arange(1, vocab_size + 1)
        return z / z.sum()
    cum = {int(k): float(v) for k, v in d["top_rank_share"].items()}
    edges = [0] + sorted(r for r in cum if r < vocab_size) + [vocab_size]
    share = [0.0] + [cum[r] for r in edges[1:-1]] + [1.0]
    seen = vocab_size - int(d.get("unseen_tokens", 0))
    f = np.zeros(vocab_size)
    for lo, hi, a, b in zip(edges[:-1], edges[1:], share[:-1], share[1:]):
        hi_seen = min(hi, seen)
        if hi_seen > lo and b > a:
            z = 1.0 / np.arange(lo + 1, hi_seen + 1)
            f[lo:hi_seen] = (b - a) * z / z.sum()
    return f / f.sum()


def token_weights(rank_of, power=DEFAULT_POWER, counts_json=TOKENIZER_DIR / "vocab_counts.json"):
    """PCA weight of every token id [V]: its rank's estimated frequency ** power (power 0 = uniform); tokens never
    seen get the smallest weight of the seen ones."""
    rank_of = torch.as_tensor(rank_of).cpu().numpy()
    if power == 0:
        return np.ones(len(rank_of))
    f = rank_frequencies(len(rank_of), counts_json)[rank_of]
    w = np.where(f > 0, f, 0.0) ** power
    w[f <= 0] = w[f > 0].min()
    return w


def _weighted_basis(x, w, k):
    """Top-k eigenvectors [d, k] (descending) of the weighted second moment sum_t w_t x_t x_t^T, and the share of the
    weighted energy sum_t w_t |x_t|^2 they keep for every k' <= d (cumulative, [d])."""
    x64, w64 = x.double(), torch.as_tensor(w, dtype=torch.float64)
    m = (x64 * w64[:, None]).t() @ x64 / w64.sum()
    ev, vec = torch.linalg.eigh(m)
    ev, vec = ev.flip(0).clamp_min(0), vec.flip(1)
    return vec[:, :k].float(), (ev.cumsum(0) / ev.sum()).float()


def qwen_table(qwen_embeddings, student_to_qwen, weights, dim):
    """The kept tokens' Qwen embeddings in their best `dim`-dim subspace (weighted uncentered PCA): (table [V, dim]
    fp32 indexed by student id, zero rows for Budgie-only tokens; info dict). The columns are the principal
    directions in descending order, so column j of every row is its coordinate on the j-th component."""
    s2q = torch.as_tensor(np.asarray(student_to_qwen), dtype=torch.long)
    kept = s2q >= 0
    x = qwen_embeddings[s2q[kept]].float()
    if dim > x.shape[1]:
        raise ValueError(f"cannot project {x.shape[1]}-dim Qwen embeddings up to {dim} dims")
    w = np.asarray(weights)[kept.numpy()]
    basis, kept_energy = _weighted_basis(x, w, dim)
    table = torch.zeros(len(s2q), dim)
    table[kept] = x @ basis
    marks = sorted({dim // 2**i for i in range(4)})
    info = {"qwen_dim": int(x.shape[1]), "dim": dim, "kept_tokens": int(kept.sum()),
            "energy_kept": {str(k): float(kept_energy[k - 1]) for k in marks},
            "energy_kept_unweighted": energy_kept(x, np.ones(len(x)), basis, marks)}
    return table, info


def energy_kept(x, w, basis, marks):
    """{str(k): share of the w-weighted energy sum_t w_t |x_t|^2 kept by the first k columns of basis} for k in marks."""
    x64, w64 = x.double(), torch.as_tensor(np.asarray(w), dtype=torch.float64)
    tot = (w64 * x64.pow(2).sum(1)).sum()
    per = (w64[:, None] * (x64 @ basis.double()).pow(2)).sum(0).cumsum(0) / tot
    return {str(k): float(per[k - 1]) for k in marks}


def _adaptive(model):
    if isinstance(model, AdaptiveInput):
        return model
    for m in model.modules():
        if isinstance(m, AdaptiveInput):
            return m
    raise ValueError("no AdaptiveInput in this model")


def _cache_key(source, student_to_qwen, weights, dim):
    h = hashlib.sha256()
    h.update(str(source).encode())
    h.update(np.ascontiguousarray(np.asarray(student_to_qwen), dtype=np.int64).tobytes())
    h.update(np.round(np.asarray(weights, dtype=np.float64), 12).tobytes())
    h.update(str(dim).encode())
    return h.hexdigest()[:16]


def cached_qwen_table(student_to_qwen, weights, dim, source=DEFAULT_QWEN, cache_dir=CACHE_DIR, qwen_embeddings=None):
    """qwen_table, stored as fp16 under cache_dir (git-ignored) keyed by the source, the map, the weights and dim, so
    later runs need not read Qwen's ~1 GB tensor. Returns (table fp32, info)."""
    cache_dir = pathlib.Path(cache_dir)
    key = _cache_key(source, student_to_qwen, weights, dim)
    npy, meta = cache_dir / f"qwen_table_{key}.npy", cache_dir / f"qwen_table_{key}.json"
    if npy.exists() and meta.exists():
        return torch.from_numpy(np.load(npy).astype(np.float32)), json.loads(meta.read_text())
    if qwen_embeddings is None:
        qwen_embeddings = load_qwen_embeddings(source)
    table, info = qwen_table(qwen_embeddings, student_to_qwen, weights, dim)
    info["source"] = str(source)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_suffix(".tmp.npy")
    np.save(tmp, table.numpy().astype(np.float16))
    os.replace(tmp, npy)
    meta.write_text(json.dumps(info, indent=1))
    return table, info


@torch.no_grad()
def init_adaptive_from_qwen(model, qwen_embeddings=None, student_to_qwen=None, *, table=None, power=DEFAULT_POWER,
                            init_std=None, per_cluster=True, source=DEFAULT_QWEN, cache_dir=CACHE_DIR):
    """Overwrite the adaptive embedding tables and cluster projections of a freshly built model, whose vocabulary
    order is already set (set_vocab_order), from Qwen's token embeddings. Call once, before training (step 0).

    model: a Budgie2ForCausalLM / Budgie2Model / Budgie2Embedding / AdaptiveInput.
    qwen_embeddings: Qwen's embedding matrix [rows, d] (load_qwen_embeddings); None = the cached table for `source`
        (built, and cached under cache_dir, on first use; cache_dir None = no cache).
    student_to_qwen: Qwen id of each Budgie token, -1 for Budgie-only ones (default tokenizer/student_to_qwen.npy).
    table: a precomputed qwen_table [V, hidden_size] instead of the two above.
    power: PCA weight = estimated token frequency ** power (rank_frequencies; 0 = uniform).
    init_std: target RMS of the kept rows and of the projections (default config.initializer_range).
    per_cluster: a tail cluster's subspace is the best one for that cluster's own vectors (default) rather than the
        first `width` principal components of all tokens.

    Returns a dict: the scale applied, the energy of the PCA kept at 1280 / 640 / 320 / 160 components, and per
    cluster the share of its (weighted) vectors' energy its width keeps."""
    ada = _adaptive(model)
    dev = ada.tok[0].weight.device
    rank_of = ada.rank_of.cpu()
    V, hidden = len(rank_of), ada.tok[0].weight.shape[1]
    if torch.equal(rank_of, torch.arange(V)):
        raise ValueError("call set_vocab_order before init_adaptive_from_qwen: the clusters depend on the frequency order")
    if init_std is None:
        cfg = getattr(model, "config", None)
        init_std = getattr(cfg, "initializer_range", None) or 0.025
    if student_to_qwen is None:
        student_to_qwen = np.load(TOKENIZER_DIR / "student_to_qwen.npy")
    s2q = torch.as_tensor(np.asarray(student_to_qwen), dtype=torch.long)
    if len(s2q) != V:
        raise ValueError(f"student_to_qwen has {len(s2q)} entries, the model's vocabulary {V}")
    weights = token_weights(rank_of, power)
    info = {}
    if table is None:
        if qwen_embeddings is not None:
            table, info = qwen_table(qwen_embeddings, s2q, weights, hidden)
        elif cache_dir is None:
            table, info = qwen_table(load_qwen_embeddings(source), s2q, weights, hidden)
        else:
            table, info = cached_qwen_table(s2q, weights, hidden, source, cache_dir)
    table = torch.as_tensor(table, dtype=torch.float32).cpu()
    if table.shape != (V, hidden):
        raise ValueError(f"table is {tuple(table.shape)}, expected {(V, hidden)}")
    kept = s2q >= 0
    scale = init_std / table[kept].pow(2).mean().sqrt().item()
    info.update(scale=scale, init_std=init_std, power=power, per_cluster=per_cluster, clusters=[])

    order = torch.empty_like(rank_of)
    order[rank_of] = torch.arange(V)                      # order[r] = token id of rank r
    w_all = torch.as_tensor(weights, dtype=torch.float64)
    c = init_std * hidden ** 0.5                          # projection = c * orthonormal columns: element RMS init_std
    for i, tab in enumerate(ada.tok):
        lo, hi = ada.cuts[i], ada.cuts[i + 1]
        ids = order[lo:hi]
        mine = kept[ids]
        local = torch.nonzero(mine).squeeze(1)
        x = table[ids[local]] * scale
        width = tab.weight.shape[1]
        entry = {"cluster": i, "ranks": [lo, hi], "width": width, "rows_set": int(len(local)), "rows_kept_random": int((~mine).sum())}
        if i == 0:
            tab.weight[local.to(dev)] = x.to(dev, tab.weight.dtype)
            entry["energy_kept"] = 1.0
        else:
            w = w_all[ids[local]]
            if per_cluster:
                basis, cum = _weighted_basis(x, w, width)
                entry["energy_kept"] = float(cum[width - 1])
            else:
                basis = torch.eye(hidden)[:, :width]
                tot = (w[:, None] * x.double().pow(2)).sum()
                entry["energy_kept"] = float((w[:, None] * x[:, :width].double().pow(2)).sum() / tot)
            proj = ada.proj[i - 1]
            proj.weight.copy_((basis * c).to(dev, proj.weight.dtype))
            tab.weight[local.to(dev)] = (x @ basis / c).to(dev, tab.weight.dtype)
        info["clusters"].append(entry)
    return info
