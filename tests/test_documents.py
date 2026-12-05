"""CPU tests of document masking (documents.py) through every layer kind: packed documents come out exactly as each
document alone, gradients equal the sum over the documents alone, and the masking refuses a cache and padding."""

import pytest
import torch

from test_model import exact_model, tokens

ROW_STARTS = [[0, 9, 30], [0, 22]]      # row 0: three documents (9, 21, 14 tokens), row 1: two (22, 22)
T = 44


def packed():
    ids = tokens(2, T, seed=5)
    starts = torch.zeros(2, T, dtype=torch.bool)
    for b, ss in enumerate(ROW_STARTS):
        starts[b, ss] = True
    return ids, starts


def pieces():
    for b, ss in enumerate(ROW_STARTS):
        for s, e in zip(ss, ss[1:] + [T]):
            yield b, s, e


def test_each_document_comes_out_as_if_alone():
    model = exact_model()
    ids, starts = packed()
    with torch.no_grad():
        out = model(ids, document_starts=starts, use_cache=False).logits
        for b, s, e in pieces():
            alone = model(ids[b:b + 1, s:e], use_cache=False).logits[0]
            assert (out[b, s:e] - alone).abs().max() < 1e-10, (b, s, e)


def test_without_masking_the_documents_do_see_each_other():
    model = exact_model()
    ids, starts = packed()
    with torch.no_grad():
        masked = model(ids, document_starts=starts, use_cache=False).logits
        plain = model(ids, use_cache=False).logits
    assert torch.equal(masked[:, :9], plain[:, :9])
    assert not torch.allclose(masked[0, 9:], plain[0, 9:])


def test_no_start_after_position_0_is_an_ordinary_forward():
    model = exact_model()
    ids = tokens(2, 20)
    starts = torch.zeros(2, 20, dtype=torch.bool)
    starts[:, 0] = True
    with torch.no_grad():
        assert torch.equal(model(ids, document_starts=starts, use_cache=False).logits, model(ids, use_cache=False).logits)


def test_gradients_equal_the_sum_over_documents_alone():
    model = exact_model(indexer_loss_weight=0.0).train()     # loss = the LM loss alone
    ids, starts = packed()
    labels = ids.clone()
    for b, s, e in pieces():
        labels[b, s] = -100                 # the first token of a document is not predicted from the one before it
    out = model(ids, labels=labels, document_starts=starts, use_cache=False)
    n_tokens = int((labels[:, 1:] != -100).sum())
    (out.loss * n_tokens).backward()
    packed_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    for b, s, e in pieces():
        doc = ids[b:b + 1, s:e]
        (model(doc, labels=doc, use_cache=False).loss * (e - s - 1)).backward()
    for n, p in model.named_parameters():
        if n in packed_grads:
            # relative 1e-6: the head's soft-cap runs in fp32 (head.py), whatever the model's dtype
            assert (packed_grads[n] - p.grad).abs().max() < 1e-6 * max(1.0, p.grad.abs().max()), n
    assert torch.isfinite(out.loss)


def test_document_masking_refuses_a_cache_and_padding():
    model = exact_model()
    ids, starts = packed()
    with pytest.raises(ValueError):
        model(ids, document_starts=starts, use_cache=True)
    mask = torch.ones(2, T, dtype=torch.long)
    mask[0, :2] = 0
    with pytest.raises(ValueError):
        model(ids, attention_mask=mask, document_starts=starts, use_cache=False)
