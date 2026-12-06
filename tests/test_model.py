"""CPU tests of the whole model on a tiny configuration with every layer kind: shapes, causality, gradients, cached
decoding (every prefill / step size, bit-exact in float64), generate, KV sharing, save/load, configuration."""

import json

import pytest
import torch

from budgie2 import Budgie2Cache, Budgie2Config, Budgie2ForCausalLM, Budgie2Model
from budgie2.compressed import CompressedAttention

BOS = 1
VOCAB = 300
# Small windows, compression and top-k, so caches drop tokens, entries complete and the indexer selects within a short
# test sequence.
TYPES = {
    "KDA": {"mixer": "kda"},
    "SWA": {"mixer": "attention", "window": 6, "dilation": 2, "kv_heads": 2, "head_dim": 16, "rope_dims": 16,
            "extend": False, "conv": 4},
    "CSA": {"mixer": "csa", "head_dim": 16, "compress": 4, "overlap": True, "top_k": 3, "window": 6,
            "index_heads": 2, "index_dim": 8, "rope_dims": 8, "extend": True, "conv": 4},
    "HCA": {"mixer": "hca", "head_dim": 16, "compress": 8, "overlap": False, "window": 5, "rope_dims": 8,
            "extend": True, "conv": 3},
    "MQA": {"mixer": "attention", "window": 9, "dilation": 2, "kv_heads": 1, "head_dim": 16, "rope_dims": 8,
            "extend": True, "conv": 4},
}
PATTERN = ("KDA", "SWA", "KDA", "HCA", "KDA", "SWA", "KDA", "CSA", "KDA", "MQA")


def tiny_config(**kw):
    base = dict(vocab_size=VOCAB, hidden_size=32, num_attention_heads=4, mixer_types=TYPES, block_pattern=PATTERN,
                num_blocks=2, intermediate_size=(40, 40, 40), adaptive_cutoffs=(20, 80), kda_heads=2, kda_head_dim=8,
                kda_chunk=8, kda_gate_rank=4, kda_half_life_range=(2, 256), engram_orders=(2, 3, 4), engram_heads=2,
                engram_buckets=64, engram_dim=4, engram_layers=(0, 6, 13), max_position_embeddings=4096,
                kda_state_dtype="float32", pad_token_id=0, bos_token_id=BOS, eos_token_id=2)   # the tiny vocabulary's ids
    base.update(kw)
    return Budgie2Config(**base)


def tiny_model(seed=0, **kw):
    """A tiny model whose zero-initialized parameters (sinks, conv taps, KDA gates, pooling biases) are randomized,
    since their starting values would hide wiring mistakes."""
    torch.manual_seed(seed)
    model = Budgie2ForCausalLM(tiny_config(**kw))
    g = torch.Generator().manual_seed(seed + 7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "conv" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif any(s in name for s in ("sinks", "pool_bias", "a_up", "dt_bias", "a_proj", "b_proj.bias", "cluster_vectors")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            elif name.endswith("gain") or name.endswith(".g"):
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.3)
    model.model.embed.set_vocab_order(torch.randperm(VOCAB, generator=g))
    return model.eval()


def tokens(B, T, seed=2, bos_at=()):
    ids = torch.randint(3, VOCAB, (B, T), generator=torch.Generator().manual_seed(seed))
    for p in bos_at:
        ids[:, p] = BOS
    return ids


def exact_model(**kw):
    """float64 throughout (fp32_residual off), for bit-exact comparisons."""
    return tiny_model(fp32_residual=False, **kw).double()


def test_forward_returns_log_probabilities():
    model = tiny_model()
    with torch.no_grad():
        out = model(tokens(2, 23)).logits
    assert out.shape == (2, 23, VOCAB)
    assert torch.allclose(out.exp().sum(-1), torch.ones(2, 23), atol=1e-4)


def test_loss_and_every_parameter_gets_a_gradient():
    model = tiny_model().train()
    ids = tokens(2, 40, bos_at=(17,))
    out = model(ids, labels=ids, use_cache=False)
    assert torch.isfinite(out.loss) and model.model.indexer_loss is not None
    assert torch.allclose(out.loss.detach(), model.lm_loss + model.config.indexer_loss_weight * model.model.indexer_loss.detach())
    out.loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing, missing


def test_causal():
    model = exact_model()
    a, b = tokens(1, 40), tokens(1, 40, seed=5)
    b[:, :25] = a[:, :25]
    with torch.no_grad():
        la, lb = model(a, use_cache=False).logits, model(b, use_cache=False).logits
    assert torch.equal(la[:, :25], lb[:, :25])
    assert not torch.allclose(la[:, 25:], lb[:, 25:])


@pytest.mark.parametrize("prefill,step", [(1, 1), (13, 1), (8, 3), (21, 5), (40, 4)])
def test_prefill_then_decode_equals_full_forward(prefill, step):
    model = exact_model()
    ids = tokens(2, 61, bos_at=(30,))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        out = model(ids[:, :prefill], use_cache=True)
        cache, parts = out.past_key_values, [out.logits]
        for t in range(prefill, ids.shape[1], step):
            out = model(ids[:, t:t + step], past_key_values=cache, use_cache=True)
            parts.append(out.logits)
    assert isinstance(cache, Budgie2Cache) and cache.get_seq_length() == ids.shape[1]
    assert (torch.cat(parts, 1) - full).abs().max() < 1e-10


def test_fp16_kda_state_decodes_close_to_the_full_forward():
    model = tiny_model(kda_state_dtype="float16")
    ids = tokens(2, 61)
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        out = model(ids[:, :5], use_cache=True)
        cache, parts = out.past_key_values, [out.logits]
        for t in range(5, ids.shape[1]):
            parts.append(model(ids[:, t:t + 1], past_key_values=cache, use_cache=True).logits)
    assert all(S.dtype == torch.float16 for S, _ in cache.kda_state.values())
    d = torch.cat(parts, 1) - full
    # measured 2026-12-05: max 0.007, mean KL 4e-7 nats (an fp32 state: 2.5e-5, 5e-9); the random tiny model amplifies
    assert d.abs().max() < 0.02 and (full.exp() * -d).sum(-1).mean() < 1e-5


def test_cache_keeps_only_what_later_tokens_see():
    model = exact_model()
    with torch.no_grad():
        cache = model(tokens(1, 70), use_cache=True).past_key_values
    cfg = model.config
    for i, layer in enumerate(cache.layers):
        spec = cfg.layer_spec(i)
        if spec["mixer"] == "attention" and cfg.kv_owner(i) is None:
            assert layer.keys.shape[2] == (spec["window"] - 1) * spec["dilation"]
        elif spec["mixer"] in ("csa", "hca") and cfg.kv_owner(i) is None:
            st = cache.compressed[i]
            assert st["E"].shape[1] == 70 // spec["compress"] and st["tok"].shape[1] == spec["window"] - 1
            assert st["tail"].shape[1] < 2 * spec["compress"]
    readers = [i for i in range(cfg.num_hidden_layers) if cfg.kv_owner(i) is not None]
    assert readers and not any(i in cache.compressed for i in readers)
    assert len(cache.kda_state) == len(cfg.kda_layers())


def test_generate_matches_greedy_full_forwards():
    model = tiny_model()
    prompt = tokens(1, 11)
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=12, do_sample=False, pad_token_id=0)
        ids = prompt
        for _ in range(12):
            nxt = model(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
    assert torch.equal(out, ids)


def test_base_model_returns_hidden_states():
    torch.manual_seed(0)
    model = Budgie2Model(tiny_config()).eval()
    with torch.no_grad():
        h = model(tokens(2, 9), use_cache=False).last_hidden_state
    assert h.shape == (2, 9, 32)


def test_default_kv_sharing_pairs_consecutive_blocks():
    cfg = tiny_config()
    size = len(PATTERN)
    assert cfg.kv_share == {size + 7: 7, size + 9: 9}             # the 2nd block's CSA and MQA read the 1st block's
    model = tiny_model()
    names = {n for n, _ in model.named_parameters()}
    assert f"model.layers.{size + 9}.mixer.q_proj.weight" in names
    assert f"model.layers.{size + 9}.mixer.k_proj.weight" not in names
    assert f"model.layers.{size + 7}.mixer.kv_proj.weight" not in names
    assert f"model.layers.{size + 7}.mixer.idx_q.weight" in names           # a reader has its own indexer queries
    unshared = tiny_model(kv_share={})
    assert sum(p.numel() for p in unshared.parameters()) > sum(p.numel() for p in model.parameters())


def test_csa_reader_uses_its_owner_for_pooling():
    model = tiny_model()
    reader = model.model.layers[len(PATTERN) + 7].mixer
    assert isinstance(reader, CompressedAttention) and not reader.owner
    assert reader._owner_ref[0] is model.model.layers[7].mixer


@pytest.mark.parametrize("kw", [
    dict(block_pattern=("KDA", "XYZ")),
    dict(kv_share={3: 13}),                                    # an HCA layer cannot be shared
    dict(kv_share={19: 7}),                                    # different kinds (MQA <- CSA)
    dict(engram_layers=(0, 99)),
    dict(engram_buckets=63),
    dict(kda_state_dtype="bfloat16"),
    dict(mixer_types={**TYPES, "SWA": {**TYPES["SWA"], "rope_dims": 3}}),
    dict(mixer_types={**TYPES, "CSA": {**TYPES["CSA"], "extra": 1}}),
])
def test_invalid_configs_are_rejected(kw):
    with pytest.raises(ValueError):
        tiny_config(**kw)


def test_padded_batches_are_refused_by_compressed_layers():
    model = tiny_model()
    mask = torch.ones(2, 10, dtype=torch.long)
    mask[0, :3] = 0
    with pytest.raises(NotImplementedError):
        model(tokens(2, 10), attention_mask=mask, use_cache=False)


def test_save_and_reload(tmp_path):
    model = tiny_model()
    model.save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["model_type"] == "budgie2" and cfg["block_pattern"] == list(PATTERN)
    again = Budgie2ForCausalLM.from_pretrained(tmp_path).eval()
    ids = tokens(2, 30)
    with torch.no_grad():
        assert torch.equal(model(ids).logits, again(ids).logits)
    assert Budgie2Config.from_dict(model.config.to_dict()).to_dict() == model.config.to_dict()


def test_default_config():
    cfg = Budgie2Config()
    assert cfg.num_hidden_layers == 100 and cfg.hidden_size == 1280 and cfg.num_attention_heads == 24
    assert cfg.block_pattern == ["KDA", "SWD", "KDA", "HCA", "KDA", "SWA", "KDA", "CSA", "KDA", "MQA"]
    assert len(cfg.kda_layers()) == 50 and cfg.kda_heads == 24 and cfg.kda_head_dim == 128
    assert cfg.kv_share == {b * 10 + p: (b - 1) * 10 + p for b in (1, 3, 5, 7, 9) for p in (7, 9)}
    assert cfg.rope_tables() == [(32, True), (64, False)]
    assert cfg.engram_layers == [0, 20, 60] and cfg.model_type == "budgie2"
