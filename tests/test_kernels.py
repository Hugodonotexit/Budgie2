"""The optional fused kernels (kernels.py: Liger RMSNorm / RoPE / cross entropy, xformers attention) against the
plain PyTorch paths, on the real model code in fp16 (the training dtype) at the live model's proportions (head_dim 128,
adaptive softmax, fp32 residual stream). Each test runs the model with the kernels off, then on, and compares
loss, per-token NLL and every parameter's gradient; the fp32 model is the yardstick, so "no worse than PyTorch's own fp16
error" is what is asserted, not bitwise equality.

Needs a CUDA GPU and the packages (liger-kernel, xformers); skipped without them. From the repository root:
python -m pytest tests/test_kernels.py -s        (on a busy box pick a free GPU: CUDA_VISIBLE_DEVICES=2 ...)
"""

import copy
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

from budgie2 import Budgie2Config, Budgie2ForCausalLM, kernels  # noqa: E402

if kernels.LIGER_ERROR or kernels.XFORMERS_ERROR:
    pytest.skip(f"kernel packages unusable: {kernels.LIGER_ERROR or kernels.XFORMERS_ERROR}", allow_module_level=True)

DEV = "cuda"
AT_IMPORT_ALIGNED = kernels.FLCE_ALIGNED
AT_IMPORT = dict(kernels.FLAGS)   # what the package does by itself, before any test configures anything
TYPES = {   # windows shorter than the 192-token test sequences, so the windowed paths really cut keys; 128-dim heads
    "KDA": {"mixer": "kda"},
    "SWA": {"mixer": "attention", "window": 32, "dilation": 4, "kv_heads": 2, "head_dim": 128, "rope_dims": 128,
            "extend": False, "conv": 4},
    "SWD": {"mixer": "attention", "window": 16, "dilation": 4, "kv_heads": 1, "head_dim": 128, "rope_dims": 128,
            "extend": False, "conv": 4},
    "CSA": {"mixer": "csa", "head_dim": 128, "compress": 4, "overlap": True, "top_k": 16, "window": 32,
            "index_heads": 2, "index_dim": 64, "rope_dims": 32, "extend": True, "conv": 4},
    "HCA": {"mixer": "hca", "head_dim": 128, "compress": 16, "overlap": False, "window": 32, "rope_dims": 32,
            "extend": True, "conv": 4},
    "MQA": {"mixer": "attention", "window": 40, "dilation": 4, "kv_heads": 1, "head_dim": 128, "rope_dims": 32,
            "extend": True, "conv": 4},
}


@pytest.fixture(autouse=True)
def restore_flags():
    saved = dict(kernels.FLAGS)
    yield
    kernels.FLAGS.update(saved)


def make_model(dtype=torch.float16, seed=0, **kw):
    cfg = dict(vocab_size=6000, hidden_size=256, num_attention_heads=4, mixer_types=TYPES, num_blocks=1,
               intermediate_size=(512, 512, 512), adaptive_cutoffs=(256, 1024), kda_heads=2, kda_head_dim=128,
               engram_buckets=4096, engram_heads=4, engram_dim=16, engram_layers=(0, 5), max_position_embeddings=1024,
               pad_token_id=0, bos_token_id=1, eos_token_id=2)
    cfg.update(kw)
    torch.manual_seed(seed)
    m = Budgie2ForCausalLM(Budgie2Config(**cfg))
    with torch.no_grad():   # identity convs, zero sinks and a zero cluster table would hide wiring mistakes
        for n, p in m.named_parameters():
            if "conv" in n:
                p.add_(torch.randn_like(p) * 0.3)
            elif "sinks" in n:
                p.normal_(0, 1.0)
            elif "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    return m.to(DEV, dtype)


def batch(B=2, T=192, vocab=6000, seed=1, ignore=True):
    g = torch.Generator().manual_seed(seed)
    # a skewed, Zipf-like draw so every adaptive cluster is hit, with some ignored labels
    ids = (torch.rand(B, T, generator=g) ** 3 * vocab).long().clamp_max(vocab - 1)
    labels = ids.clone()
    if ignore:
        labels[:, ::13] = -100
    return ids.to(DEV), labels.to(DEV)


def run(model, ids, labels, scale=1.0):
    """(loss, {parameter: gradient}) of one forward/backward at loss scale `scale`."""
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    (loss * scale).backward()
    return loss.detach().float(), {n: p.grad.detach().float() / scale for n, p in model.named_parameters() if p.grad is not None}


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def global_rel(grads, truth):
    """Relative error of the whole gradient vector: sqrt(sum |g - truth|^2 / sum |truth|^2) over every parameter."""
    num = sum(((grads[n] - t) ** 2).sum() for n, t in truth.items())
    return (num / sum((t ** 2).sum() for t in truth.values())).sqrt().item()


def compare(name, kernel_run, torch_run, truth):
    """Gradient error of the kernel run against the fp32 truth must be no worse than PyTorch's own fp16 error.

    Measured on the V100 (2026-12-06, five seeds): PyTorch's own fp16 gradient of a small-signal parameter (the KDA
    dt_bias, the head-gate bias) is off by 0.003 .. 0.4 of its norm depending on the seed, and a kernel that rounds a
    little differently lands anywhere in the same range, so a per-parameter "1.5x PyTorch" bound failed on noise. The
    assertion is therefore on the whole gradient vector (the kernel's error <= 1.5x PyTorch's + 0.01; Liger's RMSNorm
    was usually the more accurate: 0.016 / 0.060 / 0.013 against 0.029 / 0.110 / 0.041 on three seeds), with a loose
    per-parameter bound that still catches a wrong kernel (error ~1). Returns the worst per-parameter error."""
    worst = 0.0
    for n, g_truth in truth.items():
        e_torch, e_kernel = rel(torch_run[n], g_truth), rel(kernel_run[n], g_truth)
        assert torch.isfinite(kernel_run[n]).all(), f"{name}: non-finite gradient for {n}"
        assert e_kernel <= max(3 * e_torch, 0.5), f"{name}: {n} gradient error {e_kernel:.4f} vs PyTorch fp16's {e_torch:.4f}"
        worst = max(worst, e_kernel)
    g_torch, g_kernel = global_rel(torch_run, truth), global_rel(kernel_run, truth)
    assert g_kernel <= 1.5 * g_torch + 0.01, f"{name}: gradient error {g_kernel:.4f} vs PyTorch fp16's {g_torch:.4f}"
    return worst


@pytest.fixture(scope="module")
def reference():
    """fp16 and fp32 runs with the kernels off (the fp32 weights are the fp16 ones, so the two models are the same function)."""
    kernels.configure(liger=False, xformers=False)
    m16 = make_model()
    ids, labels = batch()
    m32 = copy.deepcopy(m16).float()
    loss16, g16 = run(m16, ids, labels)
    loss32, g32 = run(m32, ids, labels)
    return dict(model=m16, model32=m32, ids=ids, labels=labels, loss16=loss16, g16=g16, loss32=loss32, g32=g32)


@pytest.mark.parametrize("which", ["rms_norm", "rope", "loss", "embedding", "attention", "all"])
def test_training_step_matches_pytorch(reference, which):
    kernels.configure(liger=False, xformers=False)
    kernels.configure(**({"liger": True, "xformers": True} if which == "all" else {which: True}))
    loss, grads = run(reference["model"], reference["ids"], reference["labels"], scale=8192.0)   # the trainer's initial fp16 loss scale
    assert abs(loss.item() - reference["loss32"].item()) <= max(2 * abs(reference["loss16"].item() - reference["loss32"].item()), 2e-3), \
        f"{which}: loss {loss.item():.5f}, fp32 {reference['loss32'].item():.5f}, PyTorch fp16 {reference['loss16'].item():.5f}"
    worst = compare(which, grads, reference["g16"], reference["g32"])
    print(f"\n  {which:10s} loss {loss.item():.5f} (fp32 {reference['loss32'].item():.5f}, PyTorch fp16 {reference['loss16'].item():.5f}); worst gradient error vs fp32 {worst:.4f}")


def overflowing(model, ids, labels, scale):
    model.zero_grad(set_to_none=True)
    (model(input_ids=ids, labels=labels, use_cache=False).loss * scale).backward()
    return {n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()}


def test_kernels_add_no_fp16_overflow_at_a_high_loss_scale(reference):
    """An untrained model at loss scale 65536 overflows fp16 in some gradients with plain PyTorch too (the trainer's scaler
    would skip that step). The kernels must overflow in the same parameters and no others."""
    m, ids, labels = reference["model"], reference["ids"], reference["labels"]
    kernels.configure(liger=False, xformers=False)
    plain = overflowing(m, ids, labels, 65536.0)
    kernels.configure(liger=True, xformers=True)
    fused = overflowing(m, ids, labels, 65536.0)
    print(f"\n  loss scale 65536: {len(plain)} parameters overflow in PyTorch, {len(fused)} with the kernels")
    assert fused <= plain, f"new overflow in {sorted(fused - plain)}"


def test_embedding_gradient_with_heavily_repeated_rows():
    """Liger's embedding backward adds into the table's own dtype (fp16) with atomics; F.embedding sums each row in fp32.
    Zipf-skewed ids make a few rows collect thousands of terms, the case where that difference would show."""
    from budgie2.kernels import embedding
    torch.manual_seed(5)
    N, V, d = 8192, 2048, 128
    ids = (torch.rand(N, device=DEV) ** 6 * V).long().clamp_max(V - 1)      # row 0 gets a large share
    table = torch.randn(V, d, device=DEV, dtype=torch.float16)
    g = (torch.randn(N, d, device=DEV, dtype=torch.float16) * 0.05)
    truth = torch.zeros(V, d, device=DEV, dtype=torch.float32).index_add_(0, ids, g.float())
    errors = {}
    for name, fn in (("F.embedding", lambda w: torch.nn.functional.embedding(ids, w)), ("Liger", lambda w: embedding(ids, w))):
        w = table.clone().requires_grad_()
        fn(w).backward(g)
        errors[name] = rel(w.grad.float(), truth)
    print(f"\n  embedding gradient error vs fp32 sum (most-repeated row {int((ids == 0).sum())} of {N} tokens): {errors}")
    assert errors["Liger"] <= max(2 * errors["F.embedding"], 5e-3), errors


def test_per_token_nll_matches_pytorch(reference):
    """Per-token NLL of the fp16 model with the kernels on against the fp32 model: no worse than PyTorch's own fp16 error.
    (The fp16 model, 10 layers deep with KDA's fp16 matmuls, is itself 0.022 off the fp32 NLL at the worst token and 0.0027
    RMS, so a bound on the kernel-vs-PyTorch difference at 2e-3 fails on rounding alone; the same RMS 0.0023 - 0.0033 for
    every kernel.)"""
    m, m32, ids, labels = reference["model"], reference["model32"], reference["ids"], reference["labels"]
    out = {}
    for name, model, on in (("fp32", m32, False), ("torch", m, False), ("liger", m, True)):
        kernels.configure(liger=on)
        with torch.no_grad():
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            nll, rank = model.head.token_nll(hidden, labels, model.model.embed.adaptive)
        out[name] = (nll.float(), rank)
    assert torch.equal(out["liger"][1], out["torch"][1])                  # same ranks
    valid = out["torch"][1] >= 0
    rms = {k: (out[k][0] - out["fp32"][0])[valid].pow(2).mean().sqrt().item() for k in ("torch", "liger")}
    assert rms["liger"] <= 1.5 * rms["torch"] + 1e-3, f"per-token NLL error vs fp32: {rms}"
    assert (out["liger"][0] - out["fp32"][0])[valid].abs().max().item() < 0.1
    assert out["liger"][0][~valid].abs().max().item() == 0.0
    print(f"\n  per-token NLL RMS error vs fp32 over {int(valid.sum())} tokens: PyTorch fp16 {rms['torch']:.1e}, kernels {rms['liger']:.1e}")


def test_loss_without_adaptive_clusters_and_all_ignored_rows():
    m = make_model(adaptive_cutoffs=())          # one cluster: an ordinary tied full softmax
    ids, labels = batch(ignore=True)
    all_ignored = labels.clone()
    all_ignored[1] = -100                          # a whole sequence ignored
    for name, lab in (("ignored every 13th", labels), ("one sequence ignored", all_ignored)):
        losses = {}
        for on in (False, True):
            kernels.configure(liger=on)
            losses[on] = run(m, ids, lab)[0].item()
        assert abs(losses[True] - losses[False]) < 2e-3, f"{name}: {losses}"


@pytest.mark.parametrize("V,H,N", [(1003, 64, 40), (1003, 64, 1300), (12291, 160, 700), (4096, 64, 600), (87127, 160, 37)])
def test_fused_loss_with_aligned_chunks_and_padded_weight(V, H, N):
    """The lean fused loss with a minimum chunk size and the weight zero-padded to a multiple of 8 rows
    (kernels.FLCE_ALIGNED) against Liger's chunking without padding and against float64: the same loss, the same
    gradients of the input and of the weight (the weight's gradient has V rows: the pad rows never come back), no
    fp16-noise-sized difference, and the table's own gradient buffer is not touched. V odd, V a multiple of 8, a chunk
    of 1 row (N small, V large: Liger's chunk is 1) and several chunks."""
    g = torch.Generator(device=DEV).manual_seed(V + N)
    h0 = (torch.randn(N, H, device=DEV, generator=g) * 0.7).half()
    w0 = (torch.randn(V, H, device=DEV, generator=g) * 0.3).half()
    target = torch.randint(0, V, (N,), device=DEV, generator=g)
    target[::11] = kernels.IGNORE
    out = {}
    for name, aligned in (("lean", False), ("aligned", True)):
        kernels.FLCE_ALIGNED = aligned
        try:
            h, w = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
            loss = kernels.linear_cross_entropy(h, w, target, 50.0, "sum")
            loss.backward()
            with torch.no_grad():
                each = kernels.linear_cross_entropy(h0, w0, target, 50.0, "none")
        finally:
            kernels.FLCE_ALIGNED = AT_IMPORT_ALIGNED
        assert w.grad.shape == w0.shape and h.grad.shape == h0.shape
        out[name] = (loss.item(), h.grad.float(), w.grad.float(), each.float())
    h, w = h0.double().requires_grad_(True), w0.double().requires_grad_(True)
    logits = 50.0 * torch.tanh((h @ w.t()) / 50.0)
    nll = torch.nn.functional.cross_entropy(logits, target.clamp_min(0), reduction="none") * (target >= 0)
    nll.sum().backward()
    truth = (nll.sum().item(), h.grad, w.grad, nll.detach())
    for name, (loss, gh, gw, each) in out.items():
        assert abs(loss - truth[0]) <= 2e-4 * abs(truth[0]), (name, loss, truth[0])
        assert rel(gh, truth[1].float()) < 5e-3 and rel(gw, truth[2].float()) < 5e-3, (name, rel(gh, truth[1].float()), rel(gw, truth[2].float()))
        assert torch.allclose(each, truth[3].float(), rtol=2e-3, atol=2e-3)
    assert abs(out["aligned"][0] - out["lean"][0]) <= 1e-4 * abs(truth[0])
    assert rel(out["aligned"][1], out["lean"][1]) < 5e-3 and rel(out["aligned"][2], out["lean"][2]) < 5e-3
    print(f"\n  V {V} N {N}: gradient error vs float64 lean {rel(out['lean'][1], truth[1].float()):.1e} / {rel(out['lean'][2], truth[2].float()):.1e}, "
          f"aligned {rel(out['aligned'][1], truth[1].float()):.1e} / {rel(out['aligned'][2], truth[2].float()):.1e}")


def test_rms_norm_and_rope_leave_their_inputs_alone():
    from budgie2.norms import QKNorm, RMSNorm
    from budgie2.rotary import RotaryEmbedding
    kernels.configure(liger=True)
    x = torch.randn(2, 50, 4, 128, device=DEV, dtype=torch.float16)
    before = x.clone()
    norm = QKNorm(128).to(DEV, torch.float16)
    y = norm(x)
    assert y.dtype == torch.float16 and torch.equal(x, before)
    cos, sin = RotaryEmbedding(128, 10000.0)(torch.arange(50, device=DEV)[None])
    z = RotaryEmbedding.apply(y.transpose(1, 2), cos, sin)
    assert torch.equal(x, before) and z.shape == (2, 4, 50, 128) and z.dtype == torch.float16
    res = torch.randn(2, 50, 256, device=DEV)                                  # the fp32 residual stream
    out = RMSNorm(256).to(DEV, torch.float16)(res)
    assert out.dtype == torch.float16 and out.shape == res.shape


def test_rope_gradient_with_batch_expanded_tables():
    """compressed.py hands the kernel batch-expanded (stride 0) cos / sin tables. Liger's backward steps over the batch as
    if the table were contiguous [B, T, D] and read past the real data (NaN / garbage gradients on the V100, 2026-12-06)
    until the wrapper made the tables contiguous."""
    from budgie2.rotary import RotaryEmbedding
    B, H, T, D = 3, 2, 40, 64
    cos, sin = RotaryEmbedding(D, 10000.0)(torch.arange(T, device=DEV)[None])
    cos, sin = cos.expand(B, -1, -1), sin.expand(B, -1, -1)
    assert cos.stride(0) == 0
    torch.manual_seed(7)
    x = torch.randn(B, H, T, D, device=DEV, dtype=torch.float16)
    g = torch.randn_like(x)
    got = {}
    for on in (False, True):
        kernels.configure(rope=on)
        a = x.clone().requires_grad_()
        out = RotaryEmbedding.apply(a, cos, sin)
        out.backward(g)
        got[on] = (out.detach(), a.grad)
    for label, kernel, plain in zip(("output", "gradient"), got[True], got[False]):
        assert torch.isfinite(kernel).all() and rel(kernel.float(), plain.float()) < 5e-3, label


@pytest.mark.parametrize("window,tail", [(None, False), (48, False), (None, True)])
def test_xformers_attention_equals_the_aten_kernel(window, tail):
    from budgie2.sdpa import sdpa_window
    B, H, T, D = 2, 4, 200, 128
    torch.manual_seed(3)
    q, k, v = (torch.randn(B, H, T, D, device=DEV, dtype=torch.float16) for _ in range(3))
    sinks, g = torch.randn(H, device=DEV), torch.randn(B, H, T, D, device=DEV, dtype=torch.float16)
    got = {}
    for on in (False, True):
        kernels.configure(attention=on)
        a, b, c, s = (t.clone().requires_grad_() for t in (q, k, v, sinks))
        out = sdpa_window(a, b, c, D ** -0.5, s, window, tail=tail)
        out.backward(g)
        got[on] = (out.detach(), a.grad, b.grad, c.grad, s.grad)
    for label, x, y in zip(("output", "dq", "dk", "dv", "dsink"), got[True], got[False]):
        assert rel(x.float(), y.float()) < 5e-3, f"{label}: {rel(x.float(), y.float())}"
    print(f"\n  window {window} tail {tail}: output max |diff| {(got[True][0] - got[False][0]).abs().max().item():.1e}")


def test_kernels_survive_torch_compile_without_new_graph_breaks():
    """The trainer compiles every layer (config.COMPILE_LAYERS); each kernel is a custom op, so it must not add graph breaks."""
    from torch._dynamo.utils import counters
    breaks = {}
    for on in (False, True):
        kernels.configure(liger=on, xformers=on)
        torch._dynamo.reset()
        counters["graph_break"].clear()
        m = make_model()
        for layer in m.model.layers:
            layer.compile()
        ids, labels = batch()
        loss, grads = run(m, ids, labels)
        breaks[on] = sum(counters["graph_break"].values())
        assert torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads.values())
        if on:
            ref_loss = loss
        else:
            plain = loss
    assert abs(ref_loss.item() - plain.item()) < 5e-3
    assert breaks[True] <= breaks[False], f"graph breaks: {breaks[False]} without the kernels, {breaks[True]} with"
    print(f"\n  compiled layers: graph breaks {breaks[False]} without, {breaks[True]} with the kernels; loss {plain.item():.5f} vs {ref_loss.item():.5f}")


def test_cached_decoding_and_generate_are_unchanged():
    """Greedy generation with the kernels on follows the same tokens as with them off, up to rounding: the two runs'
    scores agree step by step while the tokens do, and the first step where the tokens differ is one whose two best
    scores were a near tie. (The untrained fp16 model has such ties after ~17 tokens; comparing the token ids alone
    failed on 2026-12-06 on the V100 with a margin of 0.0x.)"""
    kernels.configure(liger=False, xformers=False)
    m = make_model().eval()
    ids, _ = batch(B=2, T=40, ignore=False)
    outs = {}
    for on in (False, True):
        kernels.configure(liger=on, xformers=on)
        with torch.no_grad():
            outs[on] = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=24, do_sample=False,
                                  pad_token_id=0, output_scores=True, return_dict_in_generate=True)
    seq_off, seq_on = outs[False].sequences, outs[True].sequences
    for b in range(ids.shape[0]):
        differ = (seq_off[b] != seq_on[b]).nonzero()
        steps = int(differ[0]) - ids.shape[1] if len(differ) else 24
        for t in range(steps + 1 if len(differ) else steps):
            s_off, s_on = outs[False].scores[t][b].float(), outs[True].scores[t][b].float()
            top2 = s_off.topk(2).values
            if t < steps:
                assert (s_off - s_on).abs().max() < 0.05, f"row {b} step {t}: scores differ by {(s_off - s_on).abs().max():.3f}"
            else:
                assert top2[0] - top2[1] < 0.1, f"row {b}: tokens diverge at step {t} with a clear margin {(top2[0] - top2[1]):.3f}"


def test_self_check_passes_on_this_gpu():
    kernels.configure(liger=True, xformers=True)
    expected = {n: "ok" for n in kernels.active()}      # self_check reports the enabled kernels only (flash, fla, flex stay off)
    assert set(expected) == {"rms_norm", "rope", "loss", "embedding", "attention"}
    assert kernels.self_check(torch.device(DEV)) == expected


def test_everything_is_off_unless_asked_for(monkeypatch):
    assert not any(AT_IMPORT.values()) or os.environ.get("BUDGIE2_KERNELS"), f"kernels on without being asked: {AT_IMPORT}"
    for name in kernels.FLAGS:
        kernels.FLAGS[name] = False
    monkeypatch.delenv("BUDGIE2_KERNELS", raising=False)
    kernels._from_environment()
    assert kernels.active() == []
    monkeypatch.setenv("BUDGIE2_KERNELS", "rms_norm, xformers")
    kernels._from_environment()
    assert kernels.active() == ["rms_norm", "attention"]
    with pytest.raises(ValueError):
        kernels.configure(swiglu=True)
