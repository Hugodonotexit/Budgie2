"""GPU tests of the CSA / HCA Triton kernels (compressed_kernels.py) against the PyTorch reference (compressed._attend):
selection (with exact ties), forward output, gradients (x, every parameter, the indexer's own loss), packed documents,
and the whole model. Skipped without CUDA. The long-length smoke test (32k tokens, 128k with
BUDGIE2_CSA_LONG_TESTS=1) takes a good part of a 16 GB card: run it alone or under the card's lock."""

import os

import pytest
import torch

from budgie2 import Budgie2Config, compressed_kernels as ck
from budgie2.compressed import CompressedAttention
from budgie2.rotary import RotaryEmbedding
from test_model import tiny_model, tokens

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or ck.TRITON_ERROR is not None, reason="needs CUDA and Triton")

DEV = "cuda"
# A small CSA / HCA of the model's shape (4:1 overlap, 128:1 is replaced by 8:1 so short sequences have entries):
# head_dim 48 and index_dim 24 are not powers of two (the kernels pad them), 6 heads pad to 8.
SPECS = {
    "CSA": {"mixer": "csa", "head_dim": 48, "compress": 4, "overlap": True, "top_k": 16, "window": 24,
            "index_heads": 3, "index_dim": 24, "rope_dims": 16, "extend": True, "conv": 4},
    "HCA": {"mixer": "hca", "head_dim": 48, "compress": 8, "overlap": False, "window": 24, "rope_dims": 16,
            "extend": True, "conv": 3},
}


def layer(kind, dtype=torch.float32, seed=0):
    cfg = Budgie2Config(hidden_size=96, num_attention_heads=6, mixer_types=SPECS, block_pattern=(kind,), num_blocks=1,
                        intermediate_size=(64,), vocab_size=300, adaptive_cutoffs=(20, 80), engram_layers=(0,),
                        max_position_embeddings=4096)
    torch.manual_seed(seed)
    mod = CompressedAttention(cfg, 0).to(DEV).train()
    with torch.no_grad():                                  # zero-initialized parameters would hide wiring mistakes
        for n, p in mod.named_parameters():
            p.normal_(std=0.3) if ("bias" in n or "sinks" in n or "conv" in n) else p.normal_(std=p.shape[-1] ** -0.5)
    mod = mod.to(dtype)
    spec = cfg.layer_spec(0)
    rot = RotaryEmbedding(spec["rope_dims"], cfg.rope_theta, cfg.rope_extension if spec["extend"] else None).to(DEV)
    return mod, rot


def run(mod, rot, x, kernel, seed=1):
    """Forward + backward of one layer; returns (y, x.grad, {name: grad}, indexer loss or None)."""
    ck.ENABLED = kernel
    try:
        x = x.detach().clone().requires_grad_()
        mod.zero_grad(set_to_none=True)
        mod.aux = None
        rope = {mod.rope_key: rot(torch.arange(x.shape[1], device=DEV)[None].expand(x.shape[0], -1))}
        y = mod(x, rope, None, None, None, None, 0)[0]
        g = torch.randn(y.shape, device=DEV, generator=torch.Generator(DEV).manual_seed(seed), dtype=y.dtype)
        loss = (y * g).sum()
        kl = None
        if mod.aux is not None:
            kl = mod.aux[0] / mod.aux[1]
            loss = loss + 100 * kl                         # a sizeable indexer loss weight so its gradients are visible
        loss.backward()
        grads = {n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}
        return y.detach(), x.grad, grads, kl
    finally:
        ck.ENABLED = True


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@pytest.fixture(autouse=True)
def _strict_fp32():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = old


# ---------------------------------------------------------------------------------------------------- selection
def reference_select(iq, iw, IK, m, top_k, scale):
    """compressed._attend's choice (stable sort of the reversed scores), as ascending idx [B, T, top_k] with -1 after."""
    B, T = iq.shape[:2]
    N = IK.shape[1]
    I = (torch.einsum("bthd,bnd->bthn", iq, IK).relu() * iw[..., None]).sum(2) * scale
    vis = (torch.arange(N, device=iq.device)[None] < ((torch.arange(T, device=iq.device) + 1) // m)[:, None])[None]
    I = I.masked_fill(~vis, float("-inf"))
    order = torch.sort(I.flip(-1), dim=-1, descending=True, stable=True).indices[..., :top_k]
    top = N - 1 - order
    sel = torch.zeros(B, T, N, dtype=torch.bool, device=iq.device).scatter_(-1, top, True) & vis
    cols = torch.arange(N, device=iq.device).expand(B, T, N)
    key = torch.where(sel, cols, torch.full_like(cols, N + 1)).sort(-1).values[..., :top_k]
    key = torch.where(key > N, torch.full_like(key, -1), key).to(torch.int32)
    return torch.nn.functional.pad(key, (0, top_k - key.shape[-1]), value=-1)       # fewer entries than top_k


@pytest.mark.parametrize("T,m,top_k,budget", [(300, 4, 16, None), (257, 4, 16, 1 << 14), (512, 2, 40, None), (96, 4, 100, None)])
@pytest.mark.parametrize("ties,dtype", [("random", torch.float32), ("integer", torch.float32), ("integer", torch.float16)])
def test_selection_equals_reference_including_ties(T, m, top_k, budget, ties, dtype):
    """`integer`: small integer inputs make the scores exact, with many exact ties among the relu zeros and equal
    positive scores; the kernel's choice must be the reference's (ties to the more recent entry), whatever the chunking."""
    B, Hi, Di, N = 2, 3, 8, T // m
    g = torch.Generator(DEV).manual_seed(3)
    if ties == "integer":
        r = lambda *s: torch.randint(-1, 2, s, device=DEV, generator=g).float()
    else:
        r = lambda *s: torch.randn(*s, device=DEV, generator=g)
    iq, iw, IK = r(B, T, Hi, Di), r(B, T, Hi), r(B, N, Di)
    if ties == "integer":
        iw = iw.abs()
    # fp16 inputs: on a V100 the scores come from a cuBLAS fp16 matmul (compressed_kernels._tensor_core_index); integers
    # keep every dot product exact there, so the choice still has to be the reference's
    got = ck.select(iq.to(dtype), iw.to(dtype), IK.to(dtype), m, top_k, 0.25, budget=budget)
    assert torch.equal(got, reference_select(iq, iw, IK, m, top_k, 0.25))
    if ties == "integer":                                  # the case is a tie-heavy one: most queries have a tie at the cut
        I = (torch.einsum("bthd,bnd->bthn", iq, IK).relu() * iw[..., None]).sum(2)
        assert (I[:, -1].unique(dim=-1).shape[-1] < N) if N > top_k else True


# ---------------------------------------------------------------------------------------------------- layers
@pytest.mark.parametrize("kind", ["CSA", "HCA"])
@pytest.mark.parametrize("T", [1, 3, 5, 24, 63, 200, 517])      # 1..7: fewer tokens than one block, so no entry at all
def test_layer_matches_reference_fp32(kind, T):
    mod, rot = layer(kind)
    x = torch.randn(2, T, 96, device=DEV, generator=torch.Generator(DEV).manual_seed(T))
    y0, gx0, gp0, kl0 = run(mod, rot, x, False)
    y1, gx1, gp1, kl1 = run(mod, rot, x, True)
    assert rel(y1, y0) < 1e-4 and rel(gx1, gx0) < 5e-4, (rel(y1, y0), rel(gx1, gx0))
    assert gp0.keys() == gp1.keys()
    for n in gp0:
        assert rel(gp1[n], gp0[n]) < 5e-4, (n, rel(gp1[n], gp0[n]))
    if kind == "CSA" and T < 4:                            # no entry yet: no indexer loss on either path
        assert kl0 is None and kl1 is None
    elif kind == "CSA":
        assert kl0 is not None and abs(float(kl1 - kl0)) < 1e-4 * max(1.0, abs(float(kl0)))
        if T >= 24:                                        # one entry: the KL of a single slot is 0, no gradient
            assert any(n.startswith("idx_") and gp1[n].abs().sum() > 0 for n in gp1)
    else:
        assert kl0 is None and kl1 is None


@pytest.mark.parametrize("kind", ["CSA", "HCA"])
def test_attention_gives_the_indexer_no_gradient(kind):
    """Gradients reach the indexer's parameters only through its own loss: without it (eval-mode loss off) none."""
    mod, rot = layer(kind)
    x = torch.randn(1, 130, 96, device=DEV)
    ck.ENABLED = True
    rope = {mod.rope_key: rot(torch.arange(130, device=DEV)[None])}
    y = mod(x, rope, None, None, None, None, 0)[0]
    mod.aux = None
    y.sum().backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for n, p in mod.named_parameters() if "idx_" in n)
    assert mod.q_proj.weight.grad.abs().sum() > 0


def test_fp16_layer_close_to_reference():
    """The model's real dtype: fp16 inputs and weights, fp32 accumulation. Both paths round their own way (the
    reference promotes to fp32, the kernels feed fp16 probabilities to the tensor cores), so compare with an fp16 margin."""
    mod, rot = layer("CSA", torch.float16)
    x = torch.randn(2, 600, 96, device=DEV, dtype=torch.float16)
    y0, gx0, gp0, _ = run(mod, rot, x, False)
    y1, gx1, gp1, _ = run(mod, rot, x, True)
    assert rel(y1, y0) < 2e-2 and rel(gx1, gx0) < 5e-2, (rel(y1, y0), rel(gx1, gx0))
    for n in gp0:
        assert rel(gp1[n], gp0[n]) < 8e-2, (n, rel(gp1[n], gp0[n]))


@pytest.mark.parametrize("kind", ["CSA", "HCA"])
def test_autocast_mixed_dtypes_run_and_match_fp16(kind):
    """fp32 weights under fp16 autocast hand the kernels an fp32 query next to fp16 entries (a norm weight in fp32 times
    an fp16 activation): the wrapper must unify them (a Triton dot of fp32 x fp16 does not compile)."""
    mod, rot = layer(kind)
    x = torch.randn(2, 300, 96, device=DEV)
    rope = {mod.rope_key: rot(torch.arange(300, device=DEV)[None].expand(2, -1))}
    res = []
    for kernel in (False, True):
        ck.ENABLED = kernel
        mod.zero_grad(set_to_none=True)
        mod.aux = None
        xx = x.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.float16):
            y = mod(xx, rope, None, None, None, None, 0)[0]
            loss = y.float().sum() + (mod.aux[0] / mod.aux[1] if mod.aux is not None else 0)
        loss.backward()
        res.append((y.detach(), xx.grad, mod.q_proj.weight.grad.clone()))
    ck.ENABLED = True
    assert rel(res[1][0], res[0][0]) < 2e-2 and rel(res[1][1], res[0][1]) < 5e-2 and rel(res[1][2], res[0][2]) < 8e-2


def test_dense_switch_and_few_entries_match_reference():
    """csa_dense, and a sequence with at most top_k entries, take the no-selection kernel path (the visible prefix)."""
    mod, rot = layer("CSA")
    x = torch.randn(1, 120, 96, device=DEV)
    for top_k, dense in ((16, True), (1000, False)):
        mod.top_k, mod.dense = top_k, dense
        a, b = run(mod, rot, x, False), run(mod, rot, x, True)
        assert rel(b[0], a[0]) < 1e-4 and rel(b[1], a[1]) < 5e-4
        assert abs(float(b[3] - a[3])) < 1e-4 * max(1.0, abs(float(a[3])))


# ---------------------------------------------------------------------------------------------------- whole model
@pytest.mark.parametrize("T,doc_at", [(45, ()), (64, (23, 41)), (64, (1, 3, 30, 31))])   # last: documents of 1-3 tokens
def test_model_loss_and_gradients_match_reference(T, doc_at):
    """The tiny model (CSA top 3 + a CSA reader layer + HCA), loss and every gradient, with and without packed documents."""
    ids = tokens(2, T, seed=4).to(DEV)
    starts = torch.zeros(2, T, dtype=torch.bool, device=DEV)
    starts[:, list(doc_at)] = True
    ids[starts] = 1
    results = []
    for kernel in (False, True):
        ck.ENABLED = kernel
        model = tiny_model(seed=0).to(DEV).train()
        out = model(ids, labels=ids, use_cache=False, document_starts=starts if doc_at else None)
        out.loss.backward()
        results.append((out.loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}))
    ck.ENABLED = True
    (l0, g0), (l1, g1) = results
    assert abs(float(l1 - l0)) < 1e-4, (float(l0), float(l1))
    assert g0.keys() == g1.keys()
    # The layers agree to ~1e-7 on the same input (test_layer_matches_reference_fp32), but through a whole model the two
    # runs' 1e-7 differences can flip a near-tied indexer choice (a selection is discontinuous), hence the margin.
    total = sum(float(g.float().norm()) ** 2 for g in g0.values()) ** 0.5   # tiny gradients: a floor of 1e-3 of all
    for n in g0:
        err = float((g1[n].float() - g0[n].float()).norm())
        assert err < 2e-2 * float(g0[n].float().norm()) + 1e-3 * float(total), (n, err, float(g0[n].norm()))


def test_cached_decoding_keeps_the_reference():
    """A prefill + decode steps (the cache path) gives the same logits with the kernels on or off."""
    ids = tokens(1, 50, seed=6).to(DEV)
    outs = []
    for kernel in (False, True):
        ck.ENABLED = kernel
        model = tiny_model(seed=0).to(DEV)
        with torch.no_grad():
            o = model(ids[:, :30], use_cache=True)
            parts = [o.logits]
            for t in range(30, 50, 5):
                o = model(ids[:, t:t + 5], past_key_values=o.past_key_values, use_cache=True)
                parts.append(o.logits)
        outs.append(torch.cat(parts, 1))
    ck.ENABLED = True
    assert rel(outs[1], outs[0]) < 1e-4


def test_failing_kernel_falls_back_to_the_reference_with_a_warning(monkeypatch):
    monkeypatch.setattr(ck, "_STATUS", {})
    monkeypatch.setattr(ck, "_self_test", lambda device: (_ for _ in ()).throw(RuntimeError("no compiler")))
    mod, rot = layer("CSA")
    x = torch.randn(1, 70, 96, device=DEV)
    with pytest.warns(UserWarning, match="using the PyTorch reference"):
        y, *_ = run(mod, rot, x, True)
    assert rel(y, run(mod, rot, x, False)[0]) == 0.0
    assert not ck.available(torch.device(DEV))             # remembered: no second warning, no second try


# ---------------------------------------------------------------------------------------------------- long smoke
LONG = [32768] + ([131072] if os.environ.get("BUDGIE2_CSA_LONG_TESTS") == "1" else [])


@pytest.mark.parametrize("kind", ["CSA", "HCA"])
@pytest.mark.parametrize("T", LONG)
def test_long_sequence_smoke(kind, T):
    """The model's real CSA / HCA layer at 32k / 128k tokens in fp16: finite output and gradients, bounded memory."""
    cfg = Budgie2Config()
    mod = CompressedAttention(cfg, list(cfg.block_pattern).index(kind)).to(DEV).half().train()
    with torch.no_grad():
        for n, p in mod.named_parameters():
            p.normal_(std=0.3) if p.dim() < 2 or "bias" in n else p.normal_(std=p.shape[-1] ** -0.5)
    spec = cfg.layer_spec(list(cfg.block_pattern).index(kind))
    rot = RotaryEmbedding(spec["rope_dims"], cfg.rope_theta, cfg.rope_extension if spec["extend"] else None).to(DEV)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(1, T, cfg.hidden_size, device=DEV, dtype=torch.float16, requires_grad=True)
    rope = {mod.rope_key: rot(torch.arange(T, device=DEV)[None])}
    y = mod(x, rope, None, None, None, None, 0)[0]
    loss = (y.float() * 1e-3).sum() + (mod.aux[0] / mod.aux[1] if mod.aux is not None else 0)
    loss.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    assert peak < (6 if T <= 32768 else 12), peak


def test_first_availability_check_inside_a_checkpointed_forward():
    """available() is first called inside the model's first forward, which under activation checkpointing runs in
    torch.utils.checkpoint's saved-tensor hooks: the self-test must not trip them (it used to be declared a failure
    there, and the recompute then took the kernels while the original forward took the reference: CheckpointError)."""
    from torch.utils.checkpoint import checkpoint
    ck._STATUS.pop(str(torch.device(DEV)), None)
    x = torch.randn(4, 4, device=DEV, requires_grad=True)

    def fn(v):
        assert ck.available(torch.device(DEV)), ck._STATUS
        return v * 2

    checkpoint(fn, x, use_reentrant=False).sum().backward()
    assert ck._STATUS[str(torch.device(DEV))] is None
