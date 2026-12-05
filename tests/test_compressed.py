"""CPU tests of CSA / HCA (compressed.py) against a plain per-query float64 reference written from the description in
the module docstring: overlapping / plain pooling, entry visibility, the window, the sink, the indexer's top-k with
ties to the most recent entry, partial RoPE with YaRN and the inverse rotation of the output; plus the indexer loss's
gradient isolation, the dense switch and invariance to a shift of every position."""

import math

import pytest
import torch

from budgie2.compressed import CompressedAttention
from test_model import PATTERN, exact_model, tokens

YARN = {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 16}


def layer_and_input(kind, T=37, seed=0, **kw):
    model = exact_model(rope_extension=YARN, **kw)
    i = PATTERN.index(kind)
    layer = model.model.layers[i]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, T, model.config.hidden_size, generator=g, dtype=torch.float64)
    return model, layer.mixer, x


def rotate(v, pos, rot):
    """mscale * R(pos) on the last r dims of v [..., D] (half-split pairs), r = rot.head_dim."""
    inv, ms = rot.inv_freq(v.device)
    r = rot.head_dim
    ang = pos * inv
    a, b = v[..., -r:][..., : r // 2], v[..., -r:][..., r // 2:]
    c, s = torch.cos(ang) * ms, torch.sin(ang) * ms
    return torch.cat([v[..., :-r], a * c - b * s, b * c + a * s], -1)


def unrotate(v, pos, rot):
    """R(-pos) / mscale on the last r dims: undoes the mscale of the rotated values as well as this rotation's."""
    _, ms = rot.inv_freq(v.device)
    r = rot.head_dim
    back = rotate(v, -pos, rot)
    return torch.cat([back[..., :-r], back[..., -r:] / ms**2], -1)


def reference(mod: CompressedAttention, x, rot, top_k=None):
    """The layer's output [B, T, d], one query at a time."""
    B, T, d = x.shape
    H, D, m, w = mod.heads, mod.head_dim, mod.m, mod.window
    uq = mod.q_conv(x)
    q = mod.q_norm(mod.q_proj(uq).view(B, T, H, D))
    u = mod.kv_conv(x)
    f = mod.kv_proj(u)
    ca, za = f[..., :D], f[..., D:2 * D]
    cb, zb = (f[..., 2 * D:3 * D], f[..., 3 * D:4 * D]) if mod.overlap else (None, None)
    bias = mod.pool_bias
    nb = T // m
    ents, iks = [], []
    for i in range(nb):
        cs, zs = [], []
        for j in range(m * i, m * i + m):
            cs.append(ca[:, j]), zs.append(za[:, j] + bias[(m if mod.overlap else 0) + j - m * i])
        if mod.overlap and i > 0:
            for j in range(m * (i - 1), m * i):
                cs.append(cb[:, j]), zs.append(zb[:, j] + bias[j - m * (i - 1)])
        wgt = torch.softmax(torch.stack(zs, 1), 1)
        e = mod.k_norm((wgt * torch.stack(cs, 1)).sum(1))
        ents.append(rotate(e, m * i + m - 1, rot))
        if mod.indexed:
            Di = mod.index_dim
            fi = mod.idx_kv_proj(u)
            ia, iza = fi[..., :Di], fi[..., Di:2 * Di]
            ib, izb = (fi[..., 2 * Di:3 * Di], fi[..., 3 * Di:]) if mod.overlap else (None, None)
            cs, zs = [], []
            for j in range(m * i, m * i + m):
                cs.append(ia[:, j]), zs.append(iza[:, j] + mod.idx_pool_bias[(m if mod.overlap else 0) + j - m * i])
            if mod.overlap and i > 0:
                for j in range(m * (i - 1), m * i):
                    cs.append(ib[:, j]), zs.append(izb[:, j] + mod.idx_pool_bias[j - m * (i - 1)])
            iks.append((torch.softmax(torch.stack(zs, 1), 1) * torch.stack(cs, 1)).sum(1))
    toks = [rotate(mod.k_norm(ca[:, j]), j, rot) for j in range(T)]
    out = torch.zeros(B, T, H, D, dtype=x.dtype)
    for b in range(B):
        for t in range(T):
            vis = [i for i in range(nb) if m * i + m - 1 <= t]
            if mod.indexed and top_k is not None and len(vis) > top_k:
                iq = mod.idx_q(uq[b, t]).view(mod.index_heads, mod.index_dim)
                iw = mod.idx_w(uq[b, t])
                score = {i: float((iw * (iq @ iks[i][b]).relu()).sum()) for i in vis}
                vis = sorted(vis, key=lambda i: (score[i], i), reverse=True)[:top_k]
            keys = [ents[i][b] for i in vis] + [toks[j][b] for j in range(max(0, t - w + 1), t + 1)]
            K = torch.stack(keys)
            qr = rotate(q[b, t], t, rot)                                           # [H, D]
            logits = torch.cat([qr @ K.T * D**-0.5, mod.sinks[:, None]], 1)
            o = torch.softmax(logits, 1)[:, :-1] @ K
            out[b, t] = unrotate(o, t, rot)
    return mod.o_proj(out.reshape(B, T, H * D))


def run_layer(model, mod, x, shift=0):
    B, T, _ = x.shape
    pos = (torch.arange(T) + shift)[None].expand(B, T)
    rope = {k: r(pos) for k, r in model.model.rotary.items()}
    return mod(x, rope, None, None, None, None, 0)[0]


@pytest.mark.parametrize("kind", ["HCA", "CSA"])
def test_matches_per_query_reference(kind):
    model, mod, x = layer_and_input(kind)
    rot = model.model.rotary[mod.rope_key]
    with torch.no_grad():
        got = run_layer(model, mod, x)
        want = reference(mod, x, rot, mod.top_k if kind == "CSA" else None)
    assert (got - want).abs().max() < 1e-6     # fp32 rotary tables against the reference's fp64 angles


def test_selection_is_active_and_dense_switch_matches_large_top_k():
    model, mod, x = layer_and_input("CSA")
    with torch.no_grad():
        sparse = run_layer(model, mod, x)
        mod.top_k = 10**6
        big = run_layer(model, mod, x)
        mod.top_k, mod.dense = 3, True
        dense = run_layer(model, mod, x)
    assert torch.equal(big, dense)
    assert not torch.allclose(sparse, dense)              # 37 tokens / 4 = 9 entries, 3 selected
    assert torch.equal(sparse[:, :15], dense[:, :15])     # up to 3 visible entries: nothing to select


@pytest.mark.parametrize("kind", ["HCA", "CSA", "SWA", "MQA"])
def test_shifting_every_position_changes_nothing(kind):
    model, mod, x = layer_and_input(kind)
    with torch.no_grad():
        a, b = run_layer(model, mod, x), run_layer(model, mod, x, shift=1000)
    assert (a - b).abs().max() < 1e-6          # the rotary tables are fp32: ~1e-7 rounding of the angles


def test_indexer_loss_trains_only_the_indexer():
    model = exact_model().train()
    ids = tokens(2, 40)
    out = model(ids, labels=ids, use_cache=False)
    idx = lambda n: ".idx_" in n
    model.zero_grad()
    model.model.indexer_loss.backward(retain_graph=True)
    got = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert got and all(idx(n) for n in got), sorted(n for n in got if not idx(n))
    assert {n.split(".mixer.")[1] for n in got} == {"idx_q.weight", "idx_w.weight", "idx_kv_proj.weight", "idx_pool_bias"}
    model.zero_grad()
    (out.loss - model.config.indexer_loss_weight * model.model.indexer_loss).backward()
    leaked = [n for n, p in model.named_parameters() if idx(n) and p.grad is not None and p.grad.abs().sum() > 0]
    assert not leaked, leaked


def test_indexer_loss_is_zero_when_the_indexer_matches_the_attention():
    """KL(target || softmax(I)) is >= 0, and 0 exactly when every query selects at most one entry."""
    model = exact_model().train()
    ids = tokens(1, 9)                                     # entries end at 3 and 7: queries see at most 2
    model(ids, labels=ids, use_cache=False)
    assert model.model.indexer_loss >= 0
    model2 = exact_model().train()
    model2(tokens(1, 7), labels=tokens(1, 7), use_cache=False)   # at most one visible entry per query
    assert abs(float(model2.model.indexer_loss)) < 1e-12
