"""embed_init: adaptive tables from (here synthetic) Qwen embeddings. Shapes, Budgie-only rows, the first cluster equal to
the PCA projection up to one scale, tail projections that reproduce the best rank-limited approximation, the init
scale, the tied head, the cache, and the frequency estimate from tokenizer/vocab_counts.json."""

import json
import pathlib

import numpy as np
import pytest
import torch

from budgie2 import Budgie2Config, Budgie2ForCausalLM
from budgie2 import embed_init
from budgie2.embed_init import init_adaptive_from_qwen, qwen_table, rank_frequencies, token_weights

VOCAB, HIDDEN, QDIM, QROWS = 300, 32, 48, 340
CUTS = (20, 80)                                   # clusters of 20 / 60 / 220 ranks, widths 32 / 16 / 8
TYPES = {"SWA": {"mixer": "attention", "window": 6, "dilation": 1, "kv_heads": 2, "head_dim": 16, "rope_dims": 16,
                 "extend": False, "conv": 4}}
BUDGIE_ONLY = (3, 150, 299)                       # token ids with no Qwen row


def config(**kw):
    base = dict(vocab_size=VOCAB, hidden_size=HIDDEN, num_attention_heads=4, mixer_types=TYPES, block_pattern=("SWA",),
                num_blocks=1, intermediate_size=(40,), ffn_hidden_layers=1, adaptive_cutoffs=CUTS, engram_orders=(),
                max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    base.update(kw)
    return Budgie2Config(**base)


def setup(seed=0):
    """(model with a random vocab order, synthetic Qwen embeddings [QROWS, QDIM] with a common mean and an uneven
    spectrum, student_to_qwen with BUDGIE_ONLY tokens at -1, the order)."""
    torch.manual_seed(seed)
    model = Budgie2ForCausalLM(config())
    g = torch.Generator().manual_seed(seed + 1)
    order = torch.randperm(VOCAB, generator=g)
    # one Budgie-only token in each cluster: ranks 5, 40 and 200
    for r, tok in zip((5, 40, 200), BUDGIE_ONLY):
        j = int((order == tok).nonzero())
        order[j], order[r] = order[r].clone(), tok
    model.model.embed.set_vocab_order(order)
    qwen = torch.randn(QROWS, QDIM, generator=g) * torch.logspace(0, -1.5, QDIM) + 0.3 * torch.randn(QDIM, generator=g)
    s2q = torch.randperm(QROWS, generator=g)[:VOCAB]
    s2q[list(BUDGIE_ONLY)] = -1
    return model, qwen, s2q.numpy(), order


def ada(model):
    return model.model.embed.adaptive


def test_shapes_and_other_parameters_unchanged():
    model, qwen, s2q, _ = setup()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    info = init_adaptive_from_qwen(model, qwen, s2q, power=0)
    after = model.state_dict()
    assert before.keys() == after.keys()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {f"model.embed.adaptive.tok.{i}.weight" for i in range(3)} | {
        f"model.embed.adaptive.proj.{i}.weight" for i in range(2)}
    for k in changed:
        assert after[k].shape == before[k].shape and after[k].dtype == before[k].dtype
    assert [c["width"] for c in info["clusters"]] == [32, 16, 8]
    assert [c["rows_kept_random"] for c in info["clusters"]] == [1, 1, 1]


def test_budgie_only_rows_keep_their_random_init():
    model, qwen, s2q, _ = setup()
    a = ada(model)
    rank = a.rank_of
    before = [t.weight.clone() for t in a.tok]
    init_adaptive_from_qwen(model, qwen, s2q, power=0.5)
    for tok in BUDGIE_ONLY:
        r = int(rank[tok])
        i = int(np.searchsorted(a.cuts, r, side="right") - 1)
        assert torch.equal(a.tok[i].weight[r - a.cuts[i]], before[i][r - a.cuts[i]])
    # every kept row did change
    for i, t in enumerate(a.tok):
        moved = (t.weight != before[i]).any(1)
        assert int((~moved).sum()) == 1


def test_first_cluster_is_the_pca_projection_up_to_one_scale():
    model, qwen, s2q, order = setup()
    w = token_weights(ada(model).rank_of, 0.5)
    table, _ = qwen_table(qwen, s2q, w, HIDDEN)
    info = init_adaptive_from_qwen(model, qwen, s2q, power=0.5)
    ids = order[:CUTS[0]]
    kept = torch.as_tensor(s2q)[ids] >= 0
    rows = ada(model).tok[0].weight[kept]
    torch.testing.assert_close(rows, table[ids[kept]] * info["scale"], rtol=1e-5, atol=1e-6)


def test_pca_table_is_an_orthogonal_projection_ordered_by_weighted_energy():
    _, qwen, s2q, _ = setup()
    kept = torch.as_tensor(s2q) >= 0
    x = qwen[torch.as_tensor(s2q)[kept]]
    w = np.random.default_rng(0).random(VOCAB) + 0.1
    full, _ = qwen_table(qwen, s2q, w, QDIM)                  # all components: inner products preserved
    torch.testing.assert_close(full[kept] @ full[kept].t(), x @ x.t(), rtol=1e-4, atol=1e-4)
    assert (full[~kept] == 0).all()
    part, info = qwen_table(qwen, s2q, w, HIDDEN)
    torch.testing.assert_close(part, full[:, :HIDDEN], rtol=1e-4, atol=1e-4)
    wk = torch.as_tensor(w[kept.numpy()], dtype=torch.float64)
    energy = (wk[:, None] * full[kept].double().pow(2)).sum(0)
    assert (energy[:-1] >= energy[1:] - 1e-9).all()           # columns in descending weighted energy
    assert info["energy_kept"][str(HIDDEN)] == pytest.approx(float(energy[:HIDDEN].sum() / energy.sum()), rel=1e-4)


@pytest.mark.parametrize("per_cluster", [True, False])
def test_tail_projection_reproduces_the_best_rank_limited_approximation(per_cluster):
    model, qwen, s2q, order = setup()
    a = ada(model)
    w = token_weights(a.rank_of, 0.5)
    table, _ = qwen_table(qwen, s2q, w, HIDDEN)
    info = init_adaptive_from_qwen(model, qwen, s2q, power=0.5, per_cluster=per_cluster)
    c = info["init_std"] * HIDDEN ** 0.5
    for i in (1, 2):
        lo, hi = a.cuts[i], a.cuts[i + 1]
        width = a.tok[i].weight.shape[1]
        P = a.proj[i - 1].weight                                # [HIDDEN, width]
        torch.testing.assert_close(P.t() @ P, c**2 * torch.eye(width), rtol=1e-4, atol=1e-6)
        ids = order[lo:hi]
        kept = torch.as_tensor(s2q)[ids] >= 0
        x = table[ids[kept]] * info["scale"]                    # the 1280-dim (here 32) vectors of this cluster
        up = a.proj[i - 1](a.tok[i].weight[kept]).detach()
        proj_x = x @ P @ P.t() / c**2                           # orthogonal projection onto the cluster's subspace
        torch.testing.assert_close(up, proj_x, rtol=1e-4, atol=1e-6)
        if per_cluster:                                         # optimal: the top-width weighted eigenvectors
            wk = torch.as_tensor(w[ids[kept].numpy()], dtype=torch.float64)
            ev = torch.linalg.eigvalsh((x.double() * wk[:, None]).t() @ x.double()).flip(0)
            kept_energy = (wk[:, None] * up.double().pow(2)).sum()
            assert float(kept_energy) == pytest.approx(float(ev[:width].sum()), rel=1e-4)
            assert info["clusters"][i]["energy_kept"] == pytest.approx(float(ev[:width].sum() / ev.sum()), rel=1e-4)
        else:                                                   # the first `width` principal components
            torch.testing.assert_close(P, c * torch.eye(HIDDEN)[:, :width])


def test_scale_matches_the_random_init():
    model, qwen, s2q, order = setup()
    std = model.config.initializer_range
    info = init_adaptive_from_qwen(model, qwen, s2q)
    a = ada(model)
    assert info["init_std"] == std
    assert a.tok[0].weight.pow(2).mean().sqrt().item() == pytest.approx(std, rel=0.25)
    for p in a.proj:
        assert p.weight.pow(2).mean().sqrt().item() == pytest.approx(std, rel=1e-4)
    # the effective (projected-up) vector of every kept token: RMS init_std over all of them before rank limiting,
    # so no row is far above it
    kept = torch.as_tensor(s2q) >= 0
    eff = a(torch.arange(VOCAB))[kept]
    assert eff.pow(2).mean().sqrt().item() <= std * 1.0001


def test_tied_head_scores_tokens_against_their_effective_vectors():
    model, qwen, s2q, order = setup()
    init_adaptive_from_qwen(model, qwen, s2q)
    model.eval()
    a = ada(model)
    ids = torch.randint(3, VOCAB, (2, 17), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        logp = model(ids).logits
        loss = model(ids, labels=ids).loss
        hidden = model.model(ids).last_hidden_state
    assert torch.isfinite(loss) and torch.allclose(logp.exp().sum(-1), torch.ones(2, 17), atol=1e-4)
    # inside a tail cluster, log-probability differences are dot products with the projected-up embeddings
    h = hidden[0, -1]
    for i in (1, 2):
        toks = order[a.cuts[i]:a.cuts[i] + 2]
        eff = a(toks)
        cap = model.config.logit_softcap
        logits = cap * torch.tanh(eff @ h / cap)
        torch.testing.assert_close(logp[0, -1, toks[0]] - logp[0, -1, toks[1]], logits[0] - logits[1], rtol=1e-4, atol=1e-4)
    # and training still works
    model.train()
    model(ids, labels=ids).loss.backward()
    assert all(p.grad is not None for p in a.parameters())


def test_needs_the_vocab_order():
    torch.manual_seed(0)
    model = Budgie2ForCausalLM(config())
    _, qwen, s2q, _ = setup()
    with pytest.raises(ValueError, match="set_vocab_order"):
        init_adaptive_from_qwen(model, qwen, s2q)


def test_cached_table_round_trip(tmp_path, monkeypatch):
    model, qwen, s2q, _ = setup()
    w = token_weights(ada(model).rank_of, 0.5)
    loads = []
    monkeypatch.setattr(embed_init, "load_qwen_embeddings", lambda source: loads.append(source) or qwen)
    t1, info1 = embed_init.cached_qwen_table(s2q, w, HIDDEN, "synthetic", tmp_path)
    t2, info2 = embed_init.cached_qwen_table(s2q, w, HIDDEN, "synthetic", tmp_path)
    assert loads == ["synthetic"] and info1 == info2
    torch.testing.assert_close(t2, t1, rtol=2e-3, atol=1e-3)   # stored as fp16
    # through init_adaptive_from_qwen: no Qwen tensor given, the cache is used
    m2, _, _, _ = setup()
    init_adaptive_from_qwen(m2, None, s2q, source="synthetic", cache_dir=tmp_path)
    assert loads == ["synthetic"]


def test_rank_frequencies_follow_vocab_counts():
    path = pathlib.Path(embed_init.TOKENIZER_DIR) / "vocab_counts.json"
    d = json.loads(path.read_text())
    V = d["vocab_size"]
    f = rank_frequencies(V, path)
    assert f.shape == (V,) and f.sum() == pytest.approx(1.0) and (f >= 0).all()
    cum = np.cumsum(f)
    for r in (1024, 12288, 53248):
        assert cum[r - 1] == pytest.approx(d["top_rank_share"][str(r)], abs=1e-9)
    assert (f[V - d["unseen_tokens"]:] == 0).all()
    w = token_weights(torch.arange(V), 0.5, path)
    assert w.min() > 0 and w[0] == pytest.approx(f[0] ** 0.5)
