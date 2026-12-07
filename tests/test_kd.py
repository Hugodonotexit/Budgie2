"""Distillation (kd/, head.kd_loss, forward(kd_targets=...)) on the CPU: the loss against a brute-force full-softmax
reference on a tiny model (every cluster, soft cap, chunking), its gradients, the rest bucket at k = vocabulary, the
alpha mix; the teacher's validity mask and pipeline (a tiny random Qwen3.5 with attention layers only); the TCP
transport with a fake teacher (prefetch, depth, errors, a wrong key, a server restart)."""

import threading
import time

import numpy as np
import pytest
import torch

from budgie2 import head as head_module
from budgie2.kd.teacher import IMAGE_START_ID, kd_valid
from budgie2.kd.teacher_server import (TeacherClient, TeacherError, TeacherPool, TeacherServer, full_targets,
                                       kd_row_fraction, kd_rows, prefetch)
from budgie2.configuration_budgie2 import DEFAULT_VISION_CONFIG, DOC_START_ID, PAD_ID
from test_model import VOCAB, exact_model, tokens


def teacher_targets(N, k, seed=0, sharp=3.0):
    """A random teacher distribution over the tiny vocabulary [N, VOCAB] and its top-k cut: (full logp, ids, logp,
    logp_rest)."""
    g = torch.Generator().manual_seed(seed)
    full = torch.log_softmax(torch.randn(N, VOCAB, generator=g, dtype=torch.float64) * sharp, -1)
    logp, ids = full.topk(k, -1)
    rest = torch.log(-torch.expm1(torch.logsumexp(logp, -1).clamp(max=0)))
    return full, ids, logp, rest


def full_log_probs(model, h):
    """The student's log-probabilities over the whole vocabulary [N, VOCAB] in token-id order, by brute force in
    float64: every cluster's soft-capped logits, P(token) = P(cluster) * P(token | cluster)."""
    table, head, cap = model.model.embed.adaptive, model.head, model.config.logit_softcap
    capped = lambda x: cap * torch.tanh(x / cap)
    cuts = head.cuts
    top = torch.log_softmax(capped(torch.cat([h @ table.tok[0].weight.t(), h @ head.cluster_vectors.t()], -1)), -1)
    parts = [top[:, :cuts[1]]]
    for i in range(1, len(table.tok)):
        inside = torch.log_softmax(capped((h @ table.proj[i - 1].weight) @ table.tok[i].weight.t()), -1)
        parts.append(inside + top[:, cuts[1] + i - 1:cuts[1] + i])
    return torch.cat(parts, -1)[:, table.rank_of]


def reference(model, h, ids, logp, rest):
    """The KD cross-entropy per row from the student's full softmax."""
    ls = full_log_probs(model, h)
    ps = ls.gather(1, ids)
    rest_s = torch.log1p(-ps.exp().sum(1).clamp(max=1 - 1e-12))
    p_rest = rest.exp()
    return -(logp.exp() * ps).sum(1) - torch.where(p_rest > 0, p_rest * rest_s, torch.zeros_like(rest_s))


def kd(model, h, ids, logp, rest, valid):
    return model.head.kd_loss(h, model.model.embed.adaptive, ids, logp, rest, valid)


@pytest.mark.parametrize("scale", [1.0, 300.0])     # 300: logits far past the soft cap of 50
def test_kd_loss_equals_the_full_softmax_reference(scale):
    model = exact_model()
    N, k = 37, 12
    h = torch.randn(N, model.config.hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(1)) * scale
    _, ids, logp, rest = teacher_targets(N, k)
    ranks = model.model.embed.adaptive.rank_of[ids]
    assert (ranks < 20).any() and ((ranks >= 20) & (ranks < 80)).any() and (ranks >= 80).any()   # every cluster
    if scale > 1:
        head = h @ model.model.embed.adaptive.tok[0].weight.t()
        assert head.abs().max() > 50
    valid = torch.ones(N, dtype=torch.bool)
    valid[[3, 20]] = False
    logp_bad, rest_bad = logp.clone(), rest.clone()
    logp_bad[3], rest_bad[20] = float("nan"), float("nan")        # invalid rows may hold anything
    got = kd(model, h, ids, logp_bad, rest_bad, valid)
    want = reference(model, h, ids, logp, rest)[valid].mean()
    assert torch.allclose(got, want, rtol=1e-10, atol=1e-10)


def test_kd_loss_gradients_match_the_reference():
    model = exact_model()
    N, k = 23, 9
    h = torch.randn(N, model.config.hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(3), requires_grad=True)
    _, ids, logp, rest = teacher_targets(N, k, seed=4)
    valid = torch.ones(N, dtype=torch.bool)
    params = [p for p in model.parameters() if p.requires_grad]
    got = torch.autograd.grad(kd(model, h, ids, logp, rest, valid), [h] + params, allow_unused=True)
    want = torch.autograd.grad(reference(model, h, ids, logp, rest).mean(), [h] + params, allow_unused=True)
    n_nonzero = 0
    for a, b in zip(got, want):
        if b is None:
            assert a is None or not a.any()
            continue
        assert torch.allclose(a, b, rtol=1e-8, atol=1e-11)
        n_nonzero += bool(b.any())
    assert n_nonzero >= 6        # h, the cluster vectors, every table and projection


def test_kd_loss_gradcheck():
    model = exact_model()
    _, ids, logp, rest = teacher_targets(4, 5, seed=5)
    h = torch.randn(4, model.config.hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(6), requires_grad=True)
    valid = torch.tensor([True, True, False, True])
    assert torch.autograd.gradcheck(lambda x: kd(model, x, ids, logp, rest, valid), (h,))


def test_k_equal_to_the_vocabulary_is_the_full_cross_entropy_and_kl():
    model = exact_model()
    N = 11
    h = torch.randn(N, model.config.hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    full, ids, logp, rest = teacher_targets(N, VOCAB, seed=8)
    assert torch.isinf(rest).all() or (rest.exp() < 1e-12).all()
    rest = torch.full_like(rest, float("-inf"))
    valid = torch.ones(N, dtype=torch.bool)
    got = kd(model, h, ids, logp, rest, valid)
    ls = full_log_probs(model, h)
    ce = -(full.exp() * ls).sum(1).mean()
    assert torch.allclose(got, ce, rtol=1e-10)
    kl = (full.exp() * (full - ls)).sum(1).mean()
    ent = model.head.teacher_entropy(logp, rest, valid)
    assert torch.allclose(got - ent, kl, rtol=1e-8, atol=1e-12)


def test_teacher_zero_probability_tokens_are_not_counted():
    """A token at -inf (only when k exceeds the teacher's support) neither adds to the loss nor to the student's
    top-k mass, even when its id repeats one of the others."""
    model = exact_model()
    h = torch.randn(5, model.config.hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    _, ids, logp, rest = teacher_targets(5, 6, seed=10)
    valid = torch.ones(5, dtype=torch.bool)
    base = kd(model, h, ids, logp, rest, valid)
    ids2 = torch.cat([ids, ids[:, :2]], 1)
    logp2 = torch.cat([logp, torch.full_like(logp[:, :2], float("-inf"))], 1)
    assert torch.allclose(kd(model, h, ids2, logp2, rest, valid), base, rtol=1e-12)


def test_kd_loss_chunks_do_not_change_it(monkeypatch):
    model = exact_model()
    h = torch.randn(50, model.config.hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(11), requires_grad=True)
    _, ids, logp, rest = teacher_targets(50, 7, seed=12)
    valid = torch.rand(50, generator=torch.Generator().manual_seed(13)) > 0.3
    whole = kd(model, h, ids, logp, rest, valid)
    g_whole, = torch.autograd.grad(whole, h)
    monkeypatch.setattr(head_module, "KD_CHUNK", 7)
    monkeypatch.setattr(head_module, "KD_TAIL_LOGITS", 300)     # tail clusters in chunks of their own (a few rows each)
    chunked = kd(model, h, ids, logp, rest, valid)
    g_chunked, = torch.autograd.grad(chunked, h)
    assert torch.allclose(whole, chunked, rtol=1e-12) and torch.allclose(g_whole, g_chunked, rtol=1e-10, atol=1e-14)


def forward_targets(model, ids, k=8, seed=20):
    """Teacher targets [B, T, ...] for a batch: a random distribution's top k, every position but the last valid."""
    B, T = ids.shape
    _, top, logp, rest = teacher_targets(B * T, k, seed=seed)
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[:, -1] = False
    return {"ids": top.view(B, T, k).int(), "logp": logp.view(B, T, k).half(), "logp_rest": rest.view(B, T).half(),
            "valid": valid}


def test_alpha_zero_is_exactly_the_plain_loss():
    model = exact_model().train()
    ids = tokens(2, 30, bos_at=(11,))
    kdt = forward_targets(model, ids)
    plain = model(ids, labels=ids).loss
    same = model(ids, labels=ids, kd_targets=kdt, kd_alpha=0.0).loss
    assert torch.equal(plain, same) and model.kd_loss is None


def test_alpha_mixes_the_next_token_and_distillation_losses():
    model = exact_model().train()
    model.config.indexer_loss_weight = 0.0
    ids = tokens(2, 30, bos_at=(11,))
    labels = ids.clone()
    labels[0, 5:9] = -100                                         # ignored labels are not distilled either
    kdt = forward_targets(model, ids)
    kdt["valid"][1, 3] = False
    nll = model(ids, labels=labels).loss
    out = model(ids, labels=labels, kd_targets=kdt, kd_alpha=0.25)
    hidden = model.model(ids).last_hidden_state[:, :-1].reshape(-1, model.config.hidden_size)
    valid = (kdt["valid"][:, :-1] & (labels[:, 1:] >= 0)).reshape(-1)
    want_kd = model.head.kd_loss(hidden, model.model.embed.adaptive, kdt["ids"][:, :-1].reshape(-1, 8),
                                 kdt["logp"][:, :-1].reshape(-1, 8), kdt["logp_rest"][:, :-1].reshape(-1), valid)
    assert torch.allclose(model.lm_loss, nll.detach(), rtol=1e-12)
    assert torch.allclose(model.kd_loss, want_kd.detach(), rtol=1e-12)
    assert model.kd_kl < model.kd_loss                           # minus the teacher's entropy
    out.loss.backward()
    # Per position: (1 - alpha) * NLL + alpha * KD where there are targets, the plain NLL where there are none (here
    # position 3 of row 1), averaged over the labelled positions.
    table = model.model.embed.adaptive
    each, rank = model.head.token_nll(model.model(ids).last_hidden_state, labels, table)
    k = kdt["ids"].shape[-1]
    pos_kd = reference(model, hidden, kdt["ids"][:, :-1].reshape(-1, k).long(), kdt["logp"][:, :-1].reshape(-1, k).double(),
                       kdt["logp_rest"][:, :-1].reshape(-1).double())
    for alpha in (0.25, 1.0):
        got = model(ids, labels=labels, kd_targets=kdt, kd_alpha=alpha)
        a = torch.where(valid, torch.tensor(alpha, dtype=each.dtype), torch.zeros_like(each))
        per_position = (1 - a) * each + a * pos_kd
        assert torch.allclose(got.loss, per_position[rank >= 0].mean(), rtol=1e-6) and got.loss.requires_grad
    assert torch.allclose(model.kd_loss, want_kd.detach(), rtol=1e-12)     # logged over the covered positions only


def test_uncovered_rows_train_on_the_next_token_loss_even_at_alpha_one():
    """kd_row_fraction / a dead teacher pool leave rows without targets: they must keep their plain NLL gradient
    (a loss averaged over the covered positions alone would drop them, and be 0 when no row has a teacher)."""
    model = exact_model().train()
    model.config.indexer_loss_weight = 0.0
    ids = tokens(2, 30)
    kdt = forward_targets(model, ids)
    kdt["valid"][1] = False                                      # row 1 has no teacher
    model(ids, labels=ids, kd_targets=kdt, kd_alpha=1.0).loss.backward()
    # a row-1-only labelled batch is the plain NLL of row 1
    only1 = ids.clone()
    only1[0] = -100
    mixed = model(ids, labels=only1, kd_targets=kdt, kd_alpha=1.0).loss
    assert torch.allclose(mixed, model(ids, labels=only1).loss.double(), rtol=1e-12)   # (the float64 test model's NLL is fp32)
    kdt["valid"][:] = False                                      # nobody does: exactly the plain loss
    none = model(ids, labels=ids, kd_targets=kdt, kd_alpha=1.0).loss
    assert torch.allclose(none, model(ids, labels=ids).loss.double(), rtol=1e-12) and none.requires_grad


def flat_targets(kdt, labels):
    """distill.targets_for on tensors: the trainer's flat KD targets of a batch (position t predicts token t + 1)."""
    k = kdt["ids"].shape[-1]
    ok = kdt["valid"][:, :-1].bool() & (labels[:, 1:] >= 0)
    return (kdt["ids"][:, :-1].reshape(-1, k).long(), kdt["logp"][:, :-1].reshape(-1, k).double(),
            kdt["logp_rest"][:, :-1].reshape(-1).double(), ok.reshape(-1))


@pytest.mark.parametrize("alpha", [0.3, 1.0])
@pytest.mark.parametrize("scored", ["all", "most", "one row", "none"])
def test_head_terms_is_the_three_pass_loss_with_one_pass_per_row(alpha, scored, monkeypatch):
    """train.head_terms (CE of the unscored rows, CE of the scored rows weighted 1 - alpha, KD of the scored rows, each on
    its own gathered rows) against Budgie2ForCausalLM._distill_loss (N CE_all - alpha K CE_scored + alpha K KD over N, the
    reference): the same loss, the same gradient of every parameter and of the hidden states, with ignored labels and in
    small chunks, in float64."""
    from budgie2.train import train
    monkeypatch.setattr(head_module, "KD_CHUNK", 5)
    monkeypatch.setattr(head_module, "LOSS_CHUNK", 7)
    model = exact_model().train()
    model.config.indexer_loss_weight = 0.0
    ids = tokens(3, 30, bos_at=(11,))
    labels = ids.clone()
    labels[0, 5:9] = -100
    labels[2, :3] = -100
    kdt = forward_targets(model, ids)
    kdt["valid"][1, 3] = False
    kdt["valid"][2, 7:12] = False
    if scored == "all":
        kdt["valid"][:] = True
        kdt["valid"][:, -1] = False
    elif scored == "one row":
        keep = kdt["valid"][1].clone()
        kdt["valid"][:] = False
        kdt["valid"][1] = keep
    elif scored == "none":
        kdt["valid"][:] = False
    table = model.model.embed.adaptive
    targets = flat_targets(kdt, labels)
    n_scored, n_label = int(targets[3].sum()), int((labels[:, 1:] >= 0).sum())
    assert (n_scored == n_label) == (scored == "all")        # "all" is the covered case: the rows are not split
    hidden_a = model.model(ids).last_hidden_state.detach().requires_grad_(True)
    hidden_b = hidden_a.detach().clone().requires_grad_(True)
    model.zero_grad()
    ref = model._distill_loss(hidden_a, labels, table, kdt, alpha)
    ref.backward()
    want = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    terms, parts = train.head_terms(model, hidden_b, labels, alpha, targets)
    got = sum(terms[1:], terms[0])
    got.backward()
    assert torch.allclose(got.double(), ref.double(), rtol=1e-6, atol=1e-7), (got.item(), ref.item())      # (the NLL's soft-cap runs in fp32)
    assert torch.allclose(hidden_b.grad, hidden_a.grad, rtol=1e-5, atol=1e-8)
    for n, g in want.items():
        assert torch.allclose(model.get_parameter(n).grad, g, rtol=1e-5, atol=1e-8), n
    assert torch.allclose(parts["ce"], model.head.loss(hidden_a.detach(), labels, table).float(), rtol=1e-6)   # logged over every labelled position
    if n_scored:
        assert parts["kd_cover"].item() == pytest.approx(n_scored / n_label)
    else:
        assert "kd" not in parts


def test_head_terms_covered_rows_are_not_split_and_alpha_one_logs_the_ce_without_gradient():
    from budgie2.train import train
    model = exact_model().train()
    ids = tokens(2, 20)
    kdt = forward_targets(model, ids)
    kdt["valid"][:, -1] = True                       # (the last position has no next token: dropped by the slicing)
    targets = flat_targets(kdt, ids)
    assert bool(targets[3].all())
    hidden = model.model(ids).last_hidden_state
    terms, parts = train.head_terms(model, hidden, ids, 1.0, targets)
    assert len(terms) == 1 and "kd" in parts and parts["ce"].requires_grad is False
    terms, _ = train.head_terms(model, hidden, ids, 0.4, targets)
    assert len(terms) == 2


def test_forward_logs_the_teacher_nll_on_the_distilled_positions():
    model = exact_model()
    ids = tokens(2, 12)
    kdt = forward_targets(model, ids)
    kdt["target_logp"] = torch.full((2, 12), -2.0)
    kdt["target_logp"][0, 0] = -5.0
    kdt["valid"][0, 0] = False                                       # not distilled, not counted
    kdt["target_logp"][1, 2] = float("nan")                          # a NaN never reaches the mean
    model(ids, labels=ids, kd_targets=kdt, kd_alpha=0.5)
    assert torch.allclose(model.kd_teacher_nll, torch.tensor(2.0, dtype=model.kd_teacher_nll.dtype))
    model(ids, labels=ids)
    assert model.kd_teacher_nll is None


def test_kd_schedule_ramp_and_stop_rule():
    from budgie2.kd.schedule import KDSchedule
    s = KDSchedule(ramp_tokens=1000, teacher_ce=2.5, patience=2, min_tokens=100)
    assert s.alpha(0) == 1.0 and s.alpha(250) == 0.75 and s.alpha(5000) == 0.0
    assert not s.update(2.4, 50)                                      # before min_tokens
    assert not s.update(2.4, 200) and not s.update(2.6, 300)          # the streak resets
    assert not s.update(2.5, 400) and s.update(2.45, 500)             # two in a row at or below the teacher
    assert s.stopped_at == 500 and s.alpha(600) == 0.0 and s.update(9.0, 700)
    t = KDSchedule(ramp_tokens=1000)
    t.load_state_dict(s.state_dict())                                 # a restart keeps the decision and teacher CE
    assert t.alpha(0) == 0.0 and t.teacher_ce == 2.5
    assert not KDSchedule(10, teacher_ce=None).update(0.1, 5)         # no teacher CE: only the ramp


def test_teacher_ce_averages_valid_positions():
    from budgie2.kd.teacher_server import teacher_ce

    class Fake:
        def numpy(self, ids):
            B, T = ids.shape
            valid = np.ones((B, T), bool)
            valid[:, -1] = False
            target = np.where(valid, -np.log(2.0), np.nan).astype(np.float32)
            return {"target_logp": target, "valid": valid}

    ce, n = teacher_ce(Fake(), np.zeros((5, 4), np.int64), batch=2)
    assert n == 15 and abs(ce - np.log(2.0)) < 1e-6


def test_kd_targets_need_labels():
    model = exact_model()
    ids = tokens(1, 10)
    with pytest.raises(ValueError):
        model(ids, kd_targets=forward_targets(model, ids), kd_alpha=0.5)


def test_valid_mask():
    vis = DEFAULT_VISION_CONFIG
    D, S, P, E, R = DOC_START_ID, IMAGE_START_ID, vis["image_token_id"], vis["image_end_id"], vis["image_row_id"]
    ids = torch.tensor([[D, 5, 6, D, 7, S, P, R, E, 8, D, 9, 10, PAD_ID, PAD_ID]])
    kd_mask = ~torch.isin(ids, torch.tensor([R, PAD_ID]))       # what teacher_input_ids gives
    got = kd_valid(ids, kd_mask)[0].tolist()
    #          D  5  6  D  7  S  P  R  E  8  D  9  10 pad pad
    want = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0]
    assert got == [bool(x) for x in want]


def test_kd_rows_and_full_targets():
    assert kd_rows(8, 1.0, 5).tolist() == list(range(8))
    assert kd_rows(8, 0.25, 0).tolist() == [0, 1] and kd_rows(8, 0.25, 3).tolist() == [6, 7]
    assert kd_rows(8, 0.3, 1).tolist() == [3, 4, 5] and len(kd_rows(8, 0.0, 1)) == 0
    part = {"ids": np.ones((2, 4, 3), np.int32), "logp": np.zeros((2, 4, 3), np.float16),
            "logp_rest": np.zeros((2, 4), np.float16), "valid": np.ones((2, 4), bool)}
    full = full_targets(part, np.array([1, 3]), 5)
    assert full["valid"][:, 0].tolist() == [False, True, False, True, False] and full["ids"][3].sum() == 12
    assert np.isnan(full["target_logp"]).all()                        # the teacher sent none
    part["target_logp"] = np.full((2, 4), -1.5, np.float32)
    full = full_targets(part, np.array([0, 2]), 3)
    assert (full["target_logp"][[0, 2]] == -1.5).all() and np.isnan(full["target_logp"][1]).all()


# ---- the teacher pipeline on a tiny random Qwen3.5 (attention layers only, so no fla kernels: runs on the CPU) ----

@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                            num_key_value_heads=1, head_dim=16, layer_types=["full_attention"] * 2,
                            tie_word_embeddings=True, max_position_embeddings=512)
    model = Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        model.model.embed_tokens.weight.normal_(0, 1.0)            # spread-out logits
    path = tmp_path_factory.mktemp("tiny_qwen")
    model.save_pretrained(path)
    return path, model.eval()


def test_teacher_outputs_are_the_mapped_distribution(tiny_qwen):
    from budgie2.kd.teacher import Teacher
    path, ref = tiny_qwen
    teacher = Teacher(str(path), device="cpu", dtype=torch.float32, k=16, tokens_per_forward=40, head_chunk=13)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, DOC_START_ID, (3, 24), generator=g)
    ids[:, 0] = DOC_START_ID
    ids[1, 10] = DOC_START_ID
    ids[2, -3:] = PAD_ID
    out = teacher(ids)
    assert out["ids"].shape == (3, 24, 16) and out["ids"].dtype == torch.int32 and out["logp"].dtype == torch.float16
    qwen, mask = teacher.maps.teacher_input_ids(ids)
    with torch.no_grad():
        logits = ref(qwen).logits.float()
    dense = teacher.maps.map_teacher_logprobs(logits.view(-1, logits.shape[-1])).view(3, 24, -1)
    want_logp, _ = dense.topk(16, -1)
    assert torch.allclose(out["logp"].float(), want_logp, rtol=1e-3, atol=1e-3)     # fp16 rounding
    picked = dense.gather(-1, out["ids"].long())                     # the ids carry those probabilities
    assert torch.allclose(picked, want_logp, atol=1e-5)
    total = torch.logaddexp(torch.logsumexp(out["logp"].float(), -1), out["logp_rest"].float())
    assert torch.allclose(total, torch.zeros_like(total), atol=5e-3)  # top-k + rest = 1
    # target_logp: the mapped log-probability of the actual next token, NaN where the position is not valid
    nxt = torch.roll(ids, -1, 1)
    want_target = dense.gather(-1, nxt[..., None])[..., 0]
    v = out["valid"]
    assert torch.allclose(out["target_logp"][v], want_target[v], atol=1e-5) and out["target_logp"][~v].isnan().all()
    # the same through vocab_map.topk_student (the llama.cpp teacher's path)
    flat = logits.view(-1, logits.shape[-1])
    top, lp, rest, target = teacher.maps.topk_student(flat, 16, nxt.reshape(-1))
    assert torch.allclose(target.view(3, 24)[v], want_target[v], atol=1e-5)
    assert torch.allclose(lp.view(3, 24, 16), want_logp, atol=1e-5)
    assert out["valid"][2, -4:].tolist() == [False] * 4 and out["valid"][0, :-1].all() and not out["valid"][:, -1].any()
    assert (teacher.numpy(ids.numpy().astype(np.int32))["ids"] == out["ids"].numpy()).all()


# ---- transport ----

def fake_teacher(ids):
    """A deterministic stand-in for Teacher.numpy: k = 2, values derived from the ids."""
    ids = np.asarray(ids)
    if (ids < 0).any():
        raise ValueError("negative id")
    B, T = ids.shape
    return {"ids": np.stack([ids, ids + 1], -1).astype(np.int32), "logp": np.full((B, T, 2), -1.0, np.float16),
            "logp_rest": np.full((B, T), -0.5, np.float16), "valid": np.ones((B, T), bool)}


def slow_teacher(seconds_per_token, k=2, fail=False):
    """fake_teacher taking seconds_per_token per token (or always failing), with k candidates."""
    def run(ids):
        time.sleep(np.asarray(ids).size * seconds_per_token)
        if fail:
            raise RuntimeError("out of memory")
        out = fake_teacher(ids)
        B, T = out["valid"].shape
        return dict(out, ids=np.repeat(out["ids"][..., :1], k, -1), logp=np.full((B, T, k), -1.0, np.float16))
    return run


def start_server(port=0, key=b"test-key", teacher=fake_teacher, name="fake"):
    server = TeacherServer(teacher, ("127.0.0.1", port), key, name=name)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_client_server_round_trip_and_prefetch():
    server = start_server()
    with TeacherClient(server.address, b"test-key", depth=2, retry=0.05, timeout=20) as client:
        ids = np.arange(12).reshape(3, 4)
        out = client(ids)
        assert out["ids"].dtype == np.int32 and out["logp"].dtype == np.float16
        assert (out["ids"][..., 0] == ids).all()
        tickets = [client.submit(ids + i) for i in range(2)]          # depth 2: both go out at once
        assert len(client.pending) <= 2
        assert [int(client.result(t)["ids"][0, 0, 0]) for t in reversed(tickets)] == [1, 0]
        with pytest.raises(TeacherError, match="negative id"):
            client(-ids)
        batches = [{"input_ids": np.full((4, 3), i)} for i in range(5)]
        seen = []
        for batch, kd in prefetch(client, batches, fraction=0.5):
            assert kd["valid"].sum(1).tolist().count(3) == 2              # two of the four rows are distilled
            assert (kd["ids"][kd["valid"]][:, 0] == batch["input_ids"][0, 0]).all()
            seen.append(int(batch["input_ids"][0, 0]))
        assert seen == list(range(5))
        assert [kd for _, kd in prefetch(client, batches[:2], fraction=0.0)] == [None, None]
    server.close()


def test_client_reconnects_after_a_server_restart():
    server = start_server()
    port = server.address[1]
    client = TeacherClient(server.address, b"test-key", depth=3, retry=0.05, timeout=30)
    assert client(np.zeros((1, 2), np.int64))["ids"].shape == (1, 2, 2)
    server.close()
    ticket = client.submit(np.full((2, 3), 7))                         # sent into the void, or queued
    server = start_server(port)                                       # a new process would bind the same port
    assert int(client.result(ticket)["ids"][0, 0, 0]) == 7
    assert client.connects >= 2
    client.close()
    server.close()


def test_wrong_key_is_refused():
    server = start_server()
    client = TeacherClient(server.address, b"wrong", retry=0.05, timeout=20)
    with pytest.raises(TeacherError, match="rejected"):
        client(np.zeros((1, 2)))
    client.close()
    server.close()


def test_pool_split_is_proportional_to_rate():
    pool = TeacherPool([], b"k")
    pool.members = [type("M", (), {"rate": r})() for r in (3000.0, 1000.0, None)]   # the third not yet measured
    assert pool.split(12, [0, 1]) == [(0, 9), (1, 3)]
    assert pool.split(10, [0, 1, 2]) == [(0, 5), (1, 2), (2, 3)]        # unmeasured: the mean of the others (2000)
    assert pool.split(1, [0, 1]) == [(0, 1)]
    assert kd_row_fraction(3000, 12000) == 0.25 and kd_row_fraction(5e4, 1e4) == 1.0


def test_pool_splits_rows_by_measured_speed_and_records_the_teacher():
    fast, slow = start_server(teacher=slow_teacher(1e-5), name="fast"), start_server(teacher=slow_teacher(4e-5), name="slow")
    with TeacherPool([fast.address, slow.address], b"test-key", retry=0.05) as pool:
        ids = np.arange(20 * 50).reshape(20, 50)
        for _ in range(4):                                              # the first requests measure the rates
            out = pool.result(pool.submit(ids))
            assert (out["ids"][..., 0] == ids).all() and out["valid"].all()
        assert pool.members[0].name == "fast" and pool.members[0].rate > 2 * pool.members[1].rate
        counts = np.bincount(out["teacher"], minlength=2)
        assert counts[0] > 2 * counts[1] > 0                            # ~4:1 by speed
        assert (out["teacher"][:counts[0]] == 0).all()                  # one contiguous block per server
        assert sum(m["rows"] for m in pool.stats()["members"]) == 80
    fast.close(), slow.close()


def test_pool_survives_a_server_dropping_out_and_uses_one_that_joins():
    a = start_server(teacher=slow_teacher(2e-4), name="a")
    b = start_server(teacher=slow_teacher(2e-4), name="b")
    pool = TeacherPool([a.address, b.address], b"test-key", retry=0.05, wait_for_teacher=30)
    ids = np.arange(8 * 100).reshape(8, 100)
    pool.result(pool.submit(ids))
    request = pool.submit(ids)                                          # in flight on both...
    b.close()                                                           # ...when b goes away
    out = pool.result(request)
    assert (out["ids"][..., 0] == ids).all() and out["valid"].all() and (out["teacher"] == 0).all()
    c_port = pool.members[1].address[1]
    c = start_server(port=c_port, teacher=slow_teacher(2e-4), name="c")  # a server comes (back) on b's address
    deadline = time.time() + 20
    while not pool.members[1].connected and time.time() < deadline:
        time.sleep(0.05)
    out = pool.result(pool.submit(ids))
    assert set(out["teacher"].tolist()) == {0, 1} and pool.members[1].name == "c"
    d = start_server(teacher=slow_teacher(2e-4), name="d")              # and a new one is added
    pool.add(d.address)
    while not pool.members[2].connected and time.time() < deadline:
        time.sleep(0.05)
    out = pool.result(pool.submit(ids))
    assert set(out["teacher"].tolist()) == {0, 1, 2}
    pool.retire(1)                                                      # retired for good: its rows go elsewhere
    out = pool.result(pool.submit(ids))
    assert set(out["teacher"].tolist()) == {0, 2} and out["valid"].all()
    pool.close()
    for server in (a, c, d):
        server.close()


def test_pool_without_any_server_returns_rows_without_targets():
    with TeacherPool([("127.0.0.1", 1)], b"test-key", retry=0.05, wait_for_teacher=0.3) as pool:
        out = pool.result(pool.submit(np.zeros((3, 4))))
        assert not out["valid"].any() and (out["teacher"] == -1).all() and pool.stats()["rows_dropped"] == 3


def test_pool_retries_failed_rows_elsewhere_and_pads_k():
    bad = start_server(teacher=slow_teacher(0, fail=True), name="bad")
    good = start_server(teacher=slow_teacher(0, k=3), name="good")
    with TeacherPool([bad.address, good.address], b"test-key", retry=0.05) as pool:
        while not all(m.connected for m in pool.members):
            time.sleep(0.02)
        ids = np.arange(6 * 5).reshape(6, 5)
        out = pool.result(pool.submit(ids))
        assert (out["teacher"] == 1).all() and out["valid"].all() and out["ids"].shape == (6, 5, 3)
        assert "out of memory" in pool.stats()["last_error"]
    good.close()
    with TeacherPool([bad.address], b"test-key", retry=0.05, max_errors=2) as pool:
        out = pool.result(pool.submit(ids))                              # only a failing server: rows go without
        assert not out["valid"].any() and (out["teacher"] == -1).all()
    bad.close()


def test_pool_with_mixed_k_pads_with_no_mass():
    small, big = start_server(teacher=slow_teacher(0, k=2)), start_server(teacher=slow_teacher(0, k=4))
    with TeacherPool([small.address, big.address], b"test-key", retry=0.05) as pool:
        while not all(m.connected for m in pool.members):
            time.sleep(0.02)
        out = pool.result(pool.submit(np.arange(40).reshape(4, 10)))
        assert out["ids"].shape[-1] == 4 and set(out["teacher"].tolist()) == {0, 1}
        rows = out["teacher"] == 0
        assert np.isneginf(out["logp"][rows][..., 2:]).all() and np.isfinite(out["logp"][~rows]).all()
    small.close(), big.close()


def test_pool_outage_costs_one_wait_not_one_per_request():
    """Found in a real run with every teacher address down: each request waited wait_for_teacher from its own submission, so
    the trainer stalled ~60 s on every second step for the whole outage. The outage is timed from when a server was last up."""
    import time
    with TeacherPool([("127.0.0.1", 1)], b"test-key", retry=0.05, wait_for_teacher=0.5) as pool:
        t0 = time.monotonic()
        pool.result(pool.submit(np.zeros((3, 4))))
        first = time.monotonic() - t0
        t0 = time.monotonic()
        for _ in range(5):
            out = pool.result(pool.submit(np.zeros((3, 4))))
        later = time.monotonic() - t0
        assert not out["valid"].any() and pool.stats()["rows_dropped"] == 18
        assert first >= 0.4 and later < 0.25


def test_tune_socket_sets_keepalive_and_user_timeout():
    import socket
    from budgie2.kd.teacher_server import tune_socket
    with socket.socket() as sock:
        tune_socket(sock, (7, 3, 2), 45.0)
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
        if hasattr(socket, "TCP_KEEPIDLE"):
            got = [sock.getsockopt(socket.IPPROTO_TCP, getattr(socket, n)) for n in ("TCP_KEEPIDLE", "TCP_KEEPINTVL", "TCP_KEEPCNT")]
            assert got == [7, 3, 2]
        if hasattr(socket, "TCP_USER_TIMEOUT"):
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 45000


def test_stall_limit_follows_the_members_rate_and_is_capped():
    pool = TeacherPool([], b"k", stall_seconds=300.0, stall_floor=45.0, stall_factor=8.0, stall_unmeasured=120.0)
    cv = threading.Condition()
    member = type("M", (), {"rate": None, "pending": {}, "cv": cv})()
    assert pool.stall_limit(member) == 120.0                            # not measured yet
    member.rate = 1000.0
    member.pending = {0: np.zeros((4, 1024), np.int32)}                 # 4096 tokens: 4.1 s of work -> 33 s -> the floor
    assert pool.stall_limit(member) == 45.0
    member.pending = {i: np.zeros((8, 1024), np.int32) for i in range(10)}   # 82k tokens: 8 * 82 s, capped at 300
    assert pool.stall_limit(member) == 300.0
    member.rate = 2000.0
    member.pending = {i: np.zeros((8, 1024), np.int32) for i in range(3)}    # 24.6k tokens: 8 * 12.3 s = 98 s
    assert abs(pool.stall_limit(member) - 8 * 24576 / 2000.0) < 1e-9


def test_pool_gives_a_hung_server_s_rows_to_the_others_within_the_stall_limit():
    """A server that accepts, says hello and then never answers (a frozen machine whose TCP connection stays open): its
    rows are re-sent to the working one after stall_unmeasured seconds, not after stall_seconds (300)."""
    release = threading.Event()

    def hung(ids):
        release.wait(60)
        return fake_teacher(ids)

    good, stuck = start_server(teacher=slow_teacher(1e-5), name="good"), start_server(teacher=hung, name="stuck")
    with TeacherPool([good.address, stuck.address], b"test-key", retry=0.05, stall_seconds=300.0,
                     stall_floor=0.5, stall_unmeasured=1.0) as pool:
        ids = np.arange(8 * 50).reshape(8, 50)
        t0 = time.time()
        out = pool.result(pool.submit(ids))
        elapsed = time.time() - t0
        assert (out["ids"][..., 0] == ids).all() and out["valid"].all() and (out["teacher"] == 0).all()
        assert 0.8 < elapsed < 15                                       # waited about stall_unmeasured, not minutes
    release.set()
    good.close(), stuck.close()


def test_serve_writes_a_ready_line_and_survives_an_unwritable_event_file(tmp_path, capsys):
    from budgie2.kd.teacher_server import append_event, run_until_interrupted
    append_event(str(tmp_path / "pc.log"), "ready: serving x on port 1")
    append_event(str(tmp_path / "pc.log"), "again")
    lines = (tmp_path / "pc.log").read_text().splitlines()
    assert len(lines) == 2 and lines[0].endswith("ready: serving x on port 1")
    append_event(str(tmp_path / "no" / "dir.log"), "x")                  # unwritable: reported, not raised
    assert "cannot write" in capsys.readouterr().out
    append_event(None, "x")
    server = TeacherServer(fake_teacher, ("127.0.0.1", 0), b"test-key", name="loop")
    runner = threading.Thread(target=run_until_interrupted, args=(server,), daemon=True)
    runner.start()
    with TeacherClient(server.address, b"test-key", retry=0.05, timeout=20) as client:
        assert client(np.zeros((1, 2), np.int64))["ids"].shape == (1, 2, 2)
    server.close()
    runner.join(10)
    assert not runner.is_alive()
