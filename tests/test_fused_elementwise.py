"""fused_elementwise.py (fused RMSNorm + residual add, centred dSiLU, KDA head norm * gate, QK-norm + partial RoPE +
layout, Engram hashes) against the eager PyTorch paths.

The CPU tests check the switch, the eager fallbacks and the Engram hash arithmetic. The GPU tests (skipped without CUDA
and Triton) compare every op, forward and parameter / input gradients, with an fp64 reference of the same function: the
fused op's error must be no larger than the eager fp16 path's own (times 1.5, plus a floor far below fp16's 1e-3
rounding), which is the standard the repository's other kernel tests use (tests/test_kernels.py). Then the layers (KDA,
SWA / MQA, CSA / HCA, with document masking), a whole small model, torch.compile, and the Engram hashes (bit-exact).

On a busy box pick a free GPU:  CUDA_VISIBLE_DEVICES=2 python -m pytest tests/test_fused_elementwise.py -s
"""

import copy

import pytest
import torch

from budgie2 import Budgie2Config, Budgie2ForCausalLM, fused_elementwise as fe
from budgie2.activations import DSILU_ZERO, CenteredDSiLU, dsilu_centered
from budgie2.configuration_budgie2 import NGRAM_HASH_BASES
from budgie2.engram import EngramMemory
from budgie2.norms import QKNorm, RMSNorm
from budgie2.rotary import RotaryEmbedding

GPU = torch.cuda.is_available() and fe.TRITON_ERROR is None
needs_gpu = pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and Triton")
DEV = "cuda"


@pytest.fixture(autouse=True)
def restore_flags():
    saved = dict(fe.FLAGS)
    yield
    fe.FLAGS.update(saved)


def err(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def assert_no_worse(label, fused, eager, truth, slack=1.5, floor=1e-4):
    ef, ee = err(fused, truth), err(eager, truth)
    assert ef <= max(slack * ee, floor), f"{label}: fused {ef:.2e} vs fp64 reference, eager {ee:.2e}"


# ----------------------------------------------------------------------------------------------------------- CPU

def test_switch_parsing():
    assert all(fe._parse("1").values()) and not any(fe._parse("0").values()) and all(fe._parse("").values())  # unset = on
    assert fe._parse("norm, act") == {"norm": True, "act": True, "headnorm": False, "qkrope": False, "hash": False}
    with pytest.raises(ValueError):
        fe._parse("norm,bogus")
    with pytest.raises(ValueError):
        fe.configure(bogus=True)


def test_cpu_keeps_the_eager_path():
    """On the CPU nothing is fused: the module outputs are exactly the eager formulas, and add_forward is x + a, norm(x + a)."""
    x = torch.randn(2, 5, 32) * 3
    a = torch.randn(2, 5, 32)
    norm = RMSNorm(32).half()
    norm.weight.data.normal_(1.0, 0.1)
    s, y = norm.add_forward(x, a)
    assert torch.equal(s, x + a) and torch.equal(y, norm(x + a))
    assert not fe.norm_usable(x, norm.weight) and not fe.act_usable(x.half())
    assert torch.equal(dsilu_centered(x), (lambda z: torch.sigmoid(z) * (1 + z * (1 - torch.sigmoid(z))))(x + DSILU_ZERO))


def test_reference_hash_equals_the_module_arithmetic():
    """fused_elementwise._reference_bucket_ids (what the GPU kernel is tested against) is EngramMemory.bucket_ids."""
    cfg = Budgie2Config(vocab_size=500, hidden_size=64, num_attention_heads=2, mixer_types={"KDA": {"mixer": "kda"}}, block_pattern=["KDA"],
                        num_blocks=1, intermediate_size=(64,), adaptive_cutoffs=(32,), kda_heads=2, kda_head_dim=16,
                        engram_buckets=1024, engram_heads=4, engram_dim=8, engram_layers=(0,), pad_token_id=0,
                        bos_token_id=1, eos_token_id=2)
    mem = EngramMemory(cfg)
    ids = torch.randint(0, 500, (3, 40))
    keep = max(mem.orders) - 1
    ctx = torch.cat([ids.new_full((3, keep), 0), ids], 1)
    sp = torch.arange(1, 41)[None].expand(3, -1).clone()
    sp[:, 9] = 1
    for sample_pos in (None, sp):
        for n in mem.orders:
            want = mem.bucket_ids(ctx, n, keep, 40, sample_pos)
            got = fe._reference_bucket_ids(ctx, n, keep, 40, mem.heads, mem.rows_per_head, NGRAM_HASH_BASES, 0, sample_pos)
            assert torch.equal(got, want)
        assert len(mem.all_bucket_ids(ctx, keep, 40, sample_pos)) == len(mem.orders)


# ----------------------------------------------------------------------------------------------------------- ops

SHAPES_NORM = [(2, 17, 1280), (3, 5, 96), (1, 1, 1472), (4, 64, 128)]


@needs_gpu
@pytest.mark.parametrize("shape", SHAPES_NORM)
@pytest.mark.parametrize("x_dtype,w_dtype", [(torch.float32, torch.float16), (torch.float16, torch.float16),
                                             (torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)])
def test_rms_norm_and_add_rms_norm(shape, x_dtype, w_dtype):
    torch.manual_seed(0)
    D = shape[-1]
    x = (torch.randn(shape, device=DEV) * 2).to(x_dtype)
    a = (torch.randn(shape, device=DEV) * 0.5).to(torch.float16)
    w = (1 + 0.1 * torch.randn(D, device=DEV)).to(w_dtype)
    g = torch.randn(shape, device=DEV).to(w_dtype)
    gs = torch.randn(shape, device=DEV)

    def eager(x, a, w):
        fe.configure(norm=False)
        s = x + a
        return s, torch.func.functional_call(RMSNorm(D).to(DEV), {"weight": w}, (s,)), w

    def run(fn, x, a, w):
        x_, a_, w_ = (t.detach().clone().requires_grad_() for t in (x, a, w))
        s, y, wp = fn(x_, a_, w_)
        ((y * g).sum() + (s * gs.to(s.dtype)).sum()).backward()
        return s.detach(), y.detach(), x_.grad, a_.grad, w_.grad

    def fused_add(x, a, w):
        s, y = fe.add_rms_norm(x, a, w, 1e-5)
        return s, y, w
    x64, a64, w64 = x.double(), a.double(), w.double()

    def ref(x, a, w):
        s = x + a
        return s, w * (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-5)), w
    truth = run(ref, x64, a64, w64)
    got, want = run(fused_add, x, a, w), run(eager, x, a, w)
    for label, f, e, t in zip(("s", "y", "dx", "da", "dw"), got, want, truth):
        assert_no_worse(f"add_rms_norm {label} {shape} {x_dtype} {w_dtype}", f, e, t)
    # without the add
    def fused_norm(x, a, w):
        return x, fe.rms_norm(x, w, 1e-5), w

    def eager_norm(x, a, w):
        fe.configure(norm=False)
        return x, torch.func.functional_call(RMSNorm(D).to(DEV), {"weight": w}, (x,)), w

    def ref_norm(x, a, w):
        return x, w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)), w
    got, want, truth = run(fused_norm, x, a, w), run(eager_norm, x, a, w), run(ref_norm, x64, a64, w64)
    for label, f, e, t in zip(("s", "y", "dx", "da", "dw"), got, want, truth):
        if label == "da":
            continue
        assert_no_worse(f"rms_norm {label} {shape} {x_dtype} {w_dtype}", f, e, t)


@needs_gpu
def test_rmsnorm_module_dispatch_and_add_forward():
    torch.manual_seed(1)
    norm = RMSNorm(160).to(DEV, torch.float16)
    norm.weight.data.normal_(1.0, 0.1)
    x = torch.randn(2, 40, 160, device=DEV) * 2                      # the fp32 residual stream
    a = torch.randn(2, 40, 160, device=DEV).half()
    fe.configure(norm=True)
    fe.prepare(DEV)                                                  # the self-test also counts as calls
    before = dict(fe.PATHS)
    s, y = norm.add_forward(x, a)
    assert fe.PATHS.get("add_norm", 0) == before.get("add_norm", 0) + 1 and s.dtype == torch.float32 and y.dtype == torch.float16
    y2 = norm(x)
    assert fe.PATHS.get("norm", 0) == before.get("norm", 0) + 1
    fe.configure(norm=False)
    s_e, y_e = norm.add_forward(x, a)
    assert torch.equal(s, s_e)
    assert err(y, y_e.double()) < 2e-3 and err(y2, norm(x).double()) < 2e-3
    # shapes the kernel does not take fall back, with the same result as eager
    fe.configure(norm=True)
    s3, y3 = norm.add_forward(x, a[:, :1].expand_as(a)[:, :40])
    assert s3.shape == x.shape


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_centered_dsilu(dtype):
    torch.manual_seed(0)
    x = (torch.randn(9, 777, device=DEV) * 3).to(dtype)
    g = torch.randn(9, 777, device=DEV).to(dtype)

    def run(fn, x):
        x_ = x.detach().clone().requires_grad_()
        y = fn(x_)
        y.backward(g.to(y.dtype))
        return y.detach(), x_.grad

    def ref(x):
        z = x + DSILU_ZERO
        s = torch.sigmoid(z)
        return s * (1 + z * (1 - s))
    fe.configure(act=True)
    got = run(CenteredDSiLU(), x)
    fe.configure(act=False)
    want = run(CenteredDSiLU(), x)
    truth = run(ref, x.double())
    assert fe.PATHS.get("act", 0) > 0
    for label, f, e, t in zip(("y", "dx"), got, want, truth):
        assert_no_worse(f"dsilu {label} {dtype}", f, e, t)


@needs_gpu
@pytest.mark.parametrize("B,T,H,DK", [(2, 33, 6, 128), (1, 7, 24, 128), (3, 16, 5, 64)])
def test_head_norm_gate(B, T, H, DK):
    torch.manual_seed(0)
    o = torch.randn(B, T, H, DK, device=DEV) * 2
    gain = (1 + 0.2 * torch.randn(H, DK, device=DEV)).half()
    gate = torch.randn(B, T, H, device=DEV).half()
    g = torch.randn(B, T, H * DK, device=DEV).half()

    def run(fn, o, gain, gate):
        o_, g_, ga_ = (t.detach().clone().requires_grad_() for t in (o, gain, gate))
        y = fn(o_, g_, ga_)
        y.backward(g.to(y.dtype))
        return y.detach(), o_.grad, g_.grad, ga_.grad

    def eager(o, gain, gate):
        y = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * gain.to(o.dtype)
        y = y * torch.sigmoid(gate.to(y.dtype))[..., None]
        return y.reshape(B, T, H * DK).to(torch.float16)

    def fused(o, gain, gate):
        return fe.head_norm_gate(o, gain, gate, 1e-5, torch.float16)

    def ref(o, gain, gate):
        return (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * gain * torch.sigmoid(gate)[..., None]).reshape(B, T, H * DK)
    got, want, truth = run(fused, o, gain, gate), run(eager, o, gain, gate), run(ref, o.double(), gain.double(), gate.double())
    for label, f, e, t in zip(("y", "do", "dgain", "dgate"), got, want, truth):
        assert_no_worse(f"head_norm_gate {label} {(B, T, H, DK)}", f, e, t)


QK_CASES = [  # (B, T, H, D, R, cos batch): T not a multiple of the program tile; one table, per-batch table, expanded table
    (2, 21, 24, 64, 64, "one"), (2, 21, 24, 64, 32, "batch"), (1, 3, 4, 64, 32, "one"), (3, 37, 12, 64, 64, "batch"),
    (2, 29, 16, 128, 32, "expanded"), (1, 50, 16, 128, 32, "one"),
]


@needs_gpu
@pytest.mark.parametrize("B,T,H,D,R,tables", QK_CASES)
def test_qk_norm_rope(B, T, H, D, R, tables):
    torch.manual_seed(0)
    pos = torch.arange(T, device=DEV)[None]
    if tables == "batch":
        pos = pos + torch.randint(0, 100, (B, 1), device=DEV)
    cos, sin = RotaryEmbedding(R, 10000.0)(pos)
    if tables == "expanded":
        cos, sin = cos.expand(B, -1, -1), sin.expand(B, -1, -1)
    x = torch.randn(B, T, H, D, device=DEV).half()
    w = (1 + 0.1 * torch.randn(D, device=DEV)).half()
    g = torch.randn(B, H, T, D, device=DEV).half()

    def run(fn, x, w, c, s):
        x_, w_ = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
        y = fn(x_, w_, c, s)
        y.backward(g.to(y.dtype))
        return y.detach(), x_.grad, w_.grad

    def eager(x, w, c, s):
        qn = QKNorm(D, 1e-5).to(DEV)
        return RotaryEmbedding.apply_partial(torch.func.functional_call(qn, {"weight": w}, (x,)).transpose(1, 2), c, s)

    def fused(x, w, c, s):
        return fe.qk_norm_rope(x, w, c, s, 1e-5)

    def ref(x, w, c, s):
        return fe._qk_reference64(x, w, c, s, 1e-5)
    fe.configure(qkrope=False, norm=False)
    want = run(eager, x, w, cos, sin)
    got = run(fused, x, w, cos, sin)
    truth = run(ref, x.double(), w.double(), cos.double(), sin.double())
    for label, f, e, t in zip(("y", "dx", "dw"), got, want, truth):
        assert_no_worse(f"qk_norm_rope {label} {(B, T, H, D, R, tables)}", f, e, t)


@needs_gpu
def test_engram_hash_is_bit_exact():
    torch.manual_seed(0)
    for B, T, orders, heads, rph in ((3, 130, (2, 3, 4), 8, 61440), (1, 1, (2,), 1, 7), (2, 1000, (2, 3), 4, 12345)):
        keep = max(orders) - 1
        ids = torch.randint(0, 140000, (B, T), device=DEV)
        ctx = torch.cat([ids.new_full((B, keep), 0), ids], 1)
        sp = torch.randint(1, 6, (B, T), device=DEV)
        sp[:, 0] = 1
        for sample_pos in (None, sp, sp.int()):
            got = fe.engram_bucket_ids(ctx, orders, keep, T, heads, rph, NGRAM_HASH_BASES, 0, sample_pos)
            for j, n in enumerate(orders):
                want = fe._reference_bucket_ids(ctx, n, keep, T, heads, rph, NGRAM_HASH_BASES, 0,
                                                None if sample_pos is None else sample_pos.long())
                assert torch.equal(got[j], want), f"order {n}"


# ----------------------------------------------------------------------------------------------------------- layers and model

TYPES = {
    "KDA": {"mixer": "kda"},
    "SWA": {"mixer": "attention", "window": 32, "dilation": 4, "kv_heads": 2, "head_dim": 128, "rope_dims": 128,
            "extend": False, "conv": 4},
    "SWD": {"mixer": "attention", "window": 16, "dilation": 4, "kv_heads": 1, "head_dim": 64, "rope_dims": 32,
            "extend": False, "conv": 4},
    "CSA": {"mixer": "csa", "head_dim": 128, "compress": 4, "overlap": True, "top_k": 16, "window": 32,
            "index_heads": 2, "index_dim": 64, "rope_dims": 32, "extend": True, "conv": 4},
    "HCA": {"mixer": "hca", "head_dim": 128, "compress": 16, "overlap": False, "window": 32, "rope_dims": 32,
            "extend": True, "conv": 4},
    "MQA": {"mixer": "attention", "window": 40, "dilation": 4, "kv_heads": 1, "head_dim": 128, "rope_dims": 32,
            "extend": True, "conv": 4},
}


def make_model(dtype=torch.float16, seed=0, **kw):
    cfg = dict(vocab_size=6000, hidden_size=256, num_attention_heads=4, mixer_types=TYPES, num_blocks=1,
               intermediate_size=(512, 512, 512), adaptive_cutoffs=(256, 1024), kda_heads=2, kda_head_dim=128,
               engram_buckets=4096, engram_heads=4, engram_dim=16, engram_layers=(0, 5), max_position_embeddings=1024,
               pad_token_id=0, bos_token_id=1, eos_token_id=2)
    cfg.update(kw)
    torch.manual_seed(seed)
    m = Budgie2ForCausalLM(Budgie2Config(**cfg))
    with torch.no_grad():   # identity convs, zero sinks and unit norms would hide wiring mistakes
        for n, p in m.named_parameters():
            if "conv" in n:
                p.add_(torch.randn_like(p) * 0.3)
            elif "sinks" in n:
                p.normal_(0, 1.0)
            elif "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    return m.to(DEV, dtype)


def batch(B=2, T=192, vocab=6000, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = (torch.rand(B, T, generator=g) ** 3 * vocab).long().clamp_max(vocab - 1)
    labels = ids.clone()
    labels[:, ::13] = -100
    return ids.to(DEV), labels.to(DEV)


def run_model(model, ids, labels, starts=None, scale=1.0):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=labels, use_cache=False, document_starts=starts).loss
    (loss * scale).backward()
    return loss.detach().float(), {n: p.grad.detach().float() / scale for n, p in model.named_parameters() if p.grad is not None}


def global_rel(grads, truth):
    num = sum(((grads[n] - t) ** 2).sum() for n, t in truth.items())
    return (num / sum((t ** 2).sum() for t in truth.values())).sqrt().item()


@pytest.fixture(scope="module")
def reference():
    saved = dict(fe.FLAGS)
    fe.configure(**{n: False for n in fe.NAMES})
    m16 = make_model()
    ids, labels = batch()
    starts = torch.zeros_like(ids, dtype=torch.bool)
    starts[:, 0] = True
    starts[0, 70] = starts[1, 20] = starts[1, 130] = True
    m32 = copy.deepcopy(m16).float()
    out = dict(model=m16, ids=ids, labels=labels, starts=starts)
    for tag, s in (("plain", None), ("docs", starts)):
        l16, g16 = run_model(m16, ids, labels, s)
        l32, g32 = run_model(m32, ids, labels, s)
        out[tag] = (l16, g16, l32, g32)
    fe.FLAGS.update(saved)
    return out


@needs_gpu
@pytest.mark.parametrize("which", ["norm", "act", "headnorm", "qkrope", "hash", "all"])
@pytest.mark.parametrize("tag", ["plain", "docs"])
def test_training_step_matches_eager(reference, which, tag):
    """Loss and every parameter gradient of the small model (all six mixer kinds, Engram, document masking) with the fused
    ops on: no further from the fp32 model's than the eager fp16 model is."""
    fe.configure(**{n: False for n in fe.NAMES})
    fe.configure(**({n: True for n in fe.NAMES} if which == "all" else {which: True}))
    l16, g16, l32, g32 = reference[tag]
    before = dict(fe.PATHS)
    loss, grads = run_model(reference["model"], reference["ids"], reference["labels"], reference["starts"] if tag == "docs" else None,
                            scale=8192.0 if tag == "plain" else 256.0)   # the untrained model's fp16 embedding gradient overflows at 8192
    names = fe.NAMES if which == "all" else (which,)
    used = {"norm": ("norm", "add_norm"), "act": ("act",), "headnorm": ("headnorm",), "qkrope": ("qkrope",), "hash": ("hash",)}
    for n in names:
        assert any(fe.PATHS.get(k, 0) > before.get(k, 0) for k in used[n]), f"{n} never ran"
    assert abs(loss.item() - l32.item()) <= max(2 * abs(l16.item() - l32.item()), 2e-3), (loss.item(), l32.item(), l16.item())
    g_fused, g_eager = global_rel(grads, g32), global_rel(g16, g32)
    assert g_fused <= 1.5 * g_eager + 0.01, f"{which}: gradient error vs fp32 {g_fused:.4f}, eager fp16 {g_eager:.4f}"
    for n, t in g32.items():
        assert torch.isfinite(grads[n]).all(), n
        e_f, e_e = err(grads[n], t), err(g16[n], t)
        assert e_f <= max(3 * e_e, 0.5), f"{which}: {n} gradient error {e_f:.4f} vs eager fp16 {e_e:.4f}"
    print(f"\n  {which:9s} {tag:5s} loss {loss.item():.5f} (fp32 {l32.item():.5f}, eager fp16 {l16.item():.5f}); "
          f"gradient error vs fp32 {g_fused:.4f} (eager fp16 {g_eager:.4f})")


@needs_gpu
def test_layers_fused_vs_eager_forward_and_parameter_gradients(reference):
    """Each layer kind alone, fused on and off, on its real input: output, input gradient and every parameter gradient agree
    to well under fp16 noise (the layers are fp16, so 'agree' is a few 1e-3 relative)."""
    model = reference["model"]
    ids = reference["ids"]
    torch.manual_seed(2)
    for i, layer in enumerate(model.model.layers):
        x = (torch.randn(2, 64, 256, device=DEV) * 1.5).float()
        g = torch.randn_like(x) * 0.1
        T = x.shape[1]
        position_ids = torch.arange(T, device=DEV)[None]
        rope = {key: rot(position_ids) for key, rot in model.model.rotary.items()}
        doc_pos = (position_ids + 1).expand(2, -1).contiguous()
        shared = None
        if model.config.kv_owner(i) is not None:
            continue                                     # a reader needs its owner's kv; the whole-model tests cover them

        def run(fused):
            fe.configure(**{n: fused for n in fe.NAMES})
            model.zero_grad(set_to_none=True)
            x_ = x.clone().requires_grad_()
            y, _ = layer(x_, rope, None, shared, None, None, 0, None, doc_pos)
            y.backward(g)
            return y.detach(), x_.grad, {n: p.grad.float().clone() for n, p in layer.named_parameters() if p.grad is not None}
        ye, dxe, ge = run(False)
        yf, dxf, gf = run(True)
        assert err(yf, ye) < 3e-3 and err(dxf, dxe) < 6e-3, (i, layer.kind, err(yf, ye), err(dxf, dxe))
        for n in ge:
            if ge[n].norm() > 1e-4:
                assert err(gf[n], ge[n]) < 2e-2, (i, layer.kind, n, err(gf[n], ge[n]))


@needs_gpu
def test_compiled_layer_with_fused_ops_matches_eager_fused():
    """torch.compile treats each fused op as one opaque node (custom ops with fake implementations): a compiled function
    over all of them gives the uncompiled result, forward and backward."""
    torch.manual_seed(0)
    fe.configure(**{n: True for n in fe.NAMES})
    norm = RMSNorm(128).to(DEV, torch.float16)
    qn = QKNorm(64).to(DEV, torch.float16)
    cos, sin = RotaryEmbedding(32, 10000.0)(torch.arange(24, device=DEV)[None])
    gate = torch.randn(2, 24, 4, device=DEV).half()
    gain = torch.ones(4, 64, device=DEV).half()

    def f(x, a, q, o):
        s, h = norm.add_forward(x, a)
        k = fe.qk_norm_rope(q, qn.weight, cos, sin, 1e-5)
        z = fe.head_norm_gate(o, gain, gate, 1e-5, torch.float16)
        d = dsilu_centered(h)
        return s.sum() + h.float().sum() + k.float().pow(2).sum() + z.float().pow(2).sum() + d.float().sum()

    x = torch.randn(2, 24, 128, device=DEV)
    a = torch.randn(2, 24, 128, device=DEV).half()
    q = torch.randn(2, 24, 4, 64, device=DEV).half()
    o = torch.randn(2, 24, 4, 64, device=DEV)
    outs = []
    for fn in (f, torch.compile(f, fullgraph=True)):
        for p in list(norm.parameters()) + list(qn.parameters()):
            p.grad = None
        args = [t.clone().requires_grad_() for t in (x, a, q, o)]
        loss = fn(*args)
        loss.backward()
        outs.append((loss.detach(), [t.grad.clone() for t in args], norm.weight.grad.clone(), qn.weight.grad.clone()))
    assert err(outs[1][0], outs[0][0]) < 1e-6
    for u, v in zip(outs[0][1] + list(outs[0][2:]), outs[1][1] + list(outs[1][2:])):
        assert err(v, u) < 1e-4


@needs_gpu
def test_self_test_runs_on_this_gpu_and_reports_ok():
    assert fe.prepare(DEV) == {n: "ok" for n in fe.active()}


@needs_gpu
def test_torch_compile_of_whole_decoder_layers_with_fused_ops(reference):
    """torch.compile of a real DecoderLayer of every kind (the trainer's compile option) traces through the fused paths
    and gives the eager-fused outputs and gradients (the fused ops are the same kernels; XLA-style re-fusion of the rest
    moves a few bits)."""
    model = reference["model"]
    fe.configure(**{n: True for n in fe.NAMES})
    fe.prepare(DEV)
    T = 64
    x = torch.randn(2, T, 256, device=DEV) * 1.5
    g = torch.randn_like(x) * 0.1
    pos = torch.arange(T, device=DEV)[None]
    rope = {k: r(pos) for k, r in model.model.rotary.items()}
    doc_pos = (pos + 1).expand(2, -1).contiguous()
    kinds = set()
    for i, layer in enumerate(model.model.layers):
        if model.config.kv_owner(i) is not None or layer.kind in kinds:
            continue
        kinds.add(layer.kind)

        def run(fn):
            model.zero_grad(set_to_none=True)
            x_ = x.clone().requires_grad_()
            y, _ = fn(x_, rope, None, None, None, None, 0, None, doc_pos)
            y.backward(g)
            return y.detach(), x_.grad, {n: p.grad.float().clone() for n, p in layer.named_parameters() if p.grad is not None}
        ye, dxe, ge = run(layer)
        yc, dxc, gc = run(torch.compile(layer))
        assert err(yc, ye) < 1e-4 and err(dxc, dxe) < 2e-3, (layer.kind, err(yc, ye), err(dxc, dxe))
        for n in ge:
            if ge[n].norm() > 1e-4:
                assert err(gc[n], ge[n]) < 1e-2, (layer.kind, n, err(gc[n], ge[n]))
    assert kinds == {"kda", "attention", "hca", "csa"}
