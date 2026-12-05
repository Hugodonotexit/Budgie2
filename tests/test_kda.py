"""CPU tests of KDA (Kimi Delta Attention): the chunked recurrence against its token-by-token fp64 reference (outputs,
state and gradients, with document starts inside chunks and a carried state), equal channels == Gated DeltaNet, the
per-token cap KDA_LAM_MAX (from Budgie 1's branch tests); and the Budgie 2 layer (kda.KDAMixer): its output against
the reference built from its own projections, the half-life grid over all KDA layers, and the fp16 + scale state of
a decoding cache (round trip and drift over 64k tokens)."""

import json
import math

import pytest
import torch
from torch.nn import functional as F

from budgie2 import Budgie2Config
from budgie2.kda import KDAMixer, kda_half_lives, load_state, store_state
from budgie2.retention import (KDA_LAM_MAX, document_positions, gated_delta_chunked, gated_delta_reference, kda_chunked,
                              kda_reference)
from test_model import exact_model, tiny_config


def inputs(B, T, H, dk, dv, starts=(), seed=0, low=-7.0, high=-0.3):
    """Normalized q, k, random v, per-channel decays exp(U(low, high)) per token, beta, doc_pos (fp64)."""
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, dk, generator=g, dtype=torch.float64), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dk, generator=g, dtype=torch.float64), dim=-1)
    v = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    lam = torch.exp(torch.empty(B, T, H, dk, dtype=torch.float64).uniform_(low, high, generator=g))
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g, dtype=torch.float64))
    is_bos = torch.zeros(B, T, dtype=torch.bool)
    for b, t in starts:
        is_bos[b, t] = True
    return q, k, v, lam, beta, document_positions(is_bos)


def run(fn, tensors, dp, seed=3):
    """fn(q, k, v, lam, beta, dp, S0) -> (outputs, state, gradients of q k v lam beta S0) for a fixed random loss."""
    leaves = [t.detach().clone().requires_grad_() for t in tensors]
    o, S = fn(*leaves[:5], dp, leaves[5])
    g = torch.Generator().manual_seed(seed)
    loss = (o * torch.randn(o.shape, generator=g, dtype=o.dtype)).sum() + (S * torch.randn(S.shape, generator=g, dtype=S.dtype)).sum()
    loss.backward()
    return o.detach(), S.detach(), [t.grad for t in leaves]


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize("chunk", [1, 7, 16, 45, 64])
def test_chunked_matches_reference_with_documents_and_carried_state(chunk):
    B, T, H, dk, dv = 2, 45, 3, 8, 6
    q, k, v, lam, beta, dp = inputs(B, T, H, dk, dv, starts=[(0, 0), (0, 20), (1, 31), (1, 33)])
    S0 = torch.randn(B, H, dk, dv, generator=torch.Generator().manual_seed(9), dtype=torch.float64) * 0.3
    ref = run(kda_reference, (q, k, v, lam, beta, S0), dp)
    out = run(lambda *a: kda_chunked(*a, chunk=chunk), (q, k, v, lam, beta, S0), dp)
    assert (out[0] - ref[0]).abs().max() < 1e-10
    assert (out[1] - ref[1]).abs().max() < 1e-10
    for name, a, b in zip(("q", "k", "v", "lam", "beta", "S0"), out[2], ref[2]):
        assert rel(a, b) < 1e-9, name


def test_chunked_fp32_and_near_the_cap():
    """fp32 at chunk 128 with half the channels at 1.0 per token for whole chunks (factors up to ~e^64): finite and
    close to the fp64 reference."""
    q, k, v, _, beta, dp = inputs(1, 300, 2, 16, 8, starts=[(0, 0)], seed=9)
    lam = torch.full((1, 300, 2, 16), 1.0, dtype=torch.float64)
    lam[..., ::2] = 1e-3
    o_ref, S_ref = kda_reference(q, k, v, lam, beta, dp)
    o, S = kda_chunked(*(t.float() for t in (q, k, v, lam, beta)), dp, chunk=128)
    assert torch.isfinite(o).all() and torch.isfinite(S).all()
    assert rel(o.double(), o_ref) < 1e-5 and rel(S.double(), S_ref) < 1e-5


def test_equal_channels_are_gated_deltanet():
    B, T, H, dk, dv = 2, 45, 3, 8, 6
    q, k, v, _, beta, dp = inputs(B, T, H, dk, dv, starts=[(0, 0), (0, 20), (1, 31)])
    g = torch.Generator().manual_seed(5)
    lam_h = torch.exp(torch.empty(B, T, H, dtype=torch.float64).uniform_(-7, -0.3, generator=g))
    lam_c = lam_h[..., None].expand(B, T, H, dk)
    S0 = torch.randn(B, H, dk, dv, generator=g, dtype=torch.float64) * 0.3
    pairs = [(gated_delta_reference(q, k, v, lam_h, beta, dp, S0), kda_reference(q, k, v, lam_c, beta, dp, S0)),
             (gated_delta_chunked(q, k, v, lam_h, beta, dp, S0, chunk=16), kda_chunked(q, k, v, lam_c, beta, dp, S0, chunk=16))]
    for (o_g, S_g), (o_k, S_k) in pairs:
        assert (o_g - o_k).abs().max() < 1e-12 and (S_g - S_k).abs().max() < 1e-12


def test_decay_is_capped_at_kda_lam_max():
    assert KDA_LAM_MAX == 1.25
    B, T, H, dk, dv = 2, 40, 2, 8, 4
    q, k, v, lam, beta, dp = inputs(B, T, H, dk, dv, starts=[(1, 13)], seed=4, low=-6.0, high=1.5)   # up to e^1.5 = 4.5
    over = lam > KDA_LAM_MAX
    assert over.any() and (~over).any()
    S0 = torch.zeros(B, H, dk, dv, dtype=torch.float64)
    out = run(lambda *a: kda_chunked(*a, chunk=16), (q, k, v, lam, beta, S0), dp)
    capped = run(kda_reference, (q, k, v, lam.clamp(max=KDA_LAM_MAX), beta, S0), dp)
    uncapped = run(kda_reference, (q, k, v, lam, beta, S0), dp)
    assert (out[0] - capped[0]).abs().max() < 1e-10           # the chunked form caps; the reference does not
    assert (out[0] - uncapped[0]).abs().max() > 1e-6
    dlam = out[2][3]
    assert (dlam[over] == 0).all() and dlam[~over].abs().max() > 0
    assert rel(dlam[~over], capped[2][3][~over]) < 1e-9


def test_layer_matches_reference_built_from_its_projections():
    model = exact_model()
    layer = model.model.layers[0]
    mix: KDAMixer = layer.mixer
    B, T = 2, 37
    x = torch.randn(B, T, model.config.hidden_size, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    is_bos = torch.zeros(B, T, dtype=torch.bool)
    is_bos[1, 11] = True
    dp = document_positions(is_bos)
    with torch.no_grad():
        got = mix(x, None, dp)
        H, dk = mix.heads, mix.head_dim
        u = mix.conv(x)
        q = F.normalize(mix.q_proj(u).view(B, T, H, dk), dim=-1)
        k = F.normalize(mix.k_proj(u).view(B, T, H, dk), dim=-1)
        v = mix.v_proj(u).view(B, T, H, dk)
        lam_h = math.log(2) / torch.tensor(mix._half_life, dtype=torch.float64)
        lam = lam_h[:, None] * F.softplus(mix.a_proj(u)[..., None] + mix.dt_bias[:, None]
                                          + mix.a_up(mix.a_down(u)).view(B, T, H, dk)) / math.log(2)
        o, _ = kda_reference(q, k, v, lam.clamp(max=KDA_LAM_MAX), torch.sigmoid(mix.b_proj(u)), dp)
        y = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + mix.eps) * mix.gain
        y = y * torch.sigmoid(mix.head_gate(u))[..., None]
        want = mix.g * mix.o_proj(y.reshape(B, T, H * dk))
    assert (got - want).abs().max() < 1e-8         # the layer's half-life table is fp32


def test_new_layer_starts_at_its_heads_half_lives():
    torch.manual_seed(0)
    from budgie2 import Budgie2ForCausalLM
    mix = Budgie2ForCausalLM(tiny_config()).model.layers[0].mixer
    for t in (mix.a_proj.weight, mix.dt_bias, mix.a_up.weight, mix.a_up.bias, mix.b_proj.bias):
        assert (t == 0).all()
    assert (mix.gain == 1).all() and (mix.g == tiny_config().kda_output_init).all()


def test_half_lives_of_all_layers_form_one_even_grid():
    cfg = Budgie2Config()
    n = len(cfg.kda_layers())
    every = sorted(h for o in range(n) for h in kda_half_lives(cfg, o))
    assert len(every) == n * cfg.kda_heads == 1200
    logs = torch.tensor([math.log2(h) for h in every], dtype=torch.float64)
    step = (math.log2(cfg.kda_half_life_range[1]) - math.log2(cfg.kda_half_life_range[0])) / len(every)
    assert logs[0] == math.log2(cfg.kda_half_life_range[0])
    assert (logs.diff() - step).abs().max() < 1e-9


def test_fp16_state_round_trip():
    g = torch.Generator().manual_seed(0)
    S = torch.randn(2, 3, 8, 16, generator=g) * torch.logspace(-6, 3, 8)[None, None, :, None]   # rows of any scale
    S[0, 0, 2] = 0
    stored = store_state(S, "float16")
    assert stored[0].dtype == torch.float16 and stored[1].shape == (2, 3, 8, 1)
    back = load_state(stored)
    rows = S.abs().amax(-1, keepdim=True)
    assert ((back - S).abs() <= rows * 2.0**-11 + 1e-30).all()          # half an fp16 ulp of each row's largest entry
    assert load_state(store_state(S, "float32")) is S


def test_fp16_state_drift_over_64k_decoded_tokens():
    """The decoding cache rounds the state to fp16 (+ per-row scale) after every token; over 65,536 tokens the outputs
    stay within 1% (relative RMS) of an fp32 state, with half-lives from 16 to 1M tokens."""
    B, H, dk, dv, T = 1, 4, 16, 16, 65536
    g = torch.Generator().manual_seed(0)
    half = torch.tensor([16.0, 1024.0, 65536.0, 1048576.0])
    lam = (math.log(2) / half)[None, :, None].expand(B, H, dk) * torch.exp(torch.randn(B, H, dk, generator=g) * 0.3)
    S32 = torch.zeros(B, H, dk, dv)
    S16 = store_state(S32.clone(), "float16")
    err = ref = 0.0
    for t in range(T):
        q = F.normalize(torch.randn(B, H, dk, generator=g), dim=-1)
        k = F.normalize(torch.randn(B, H, dk, generator=g), dim=-1)
        v = torch.randn(B, H, dv, generator=g)
        beta = torch.sigmoid(torch.randn(B, H, generator=g))
        outs = []
        for which in (0, 1):
            S = S32 if which == 0 else load_state(S16)
            S = torch.exp(-lam)[..., None] * S
            S = S + beta[..., None, None] * k[..., :, None] * (v - torch.einsum("bhk,bhkv->bhv", k, S))[..., None, :]
            outs.append(torch.einsum("bhk,bhkv->bhv", q, S))
            if which == 0:
                S32 = S
            else:
                S16 = store_state(S, "float16")
        if t >= T - 4096:
            err += (outs[1] - outs[0]).pow(2).sum().item()
            ref += outs[0].pow(2).sum().item()
    print(f"fp16 state: relative RMS error {math.sqrt(err / ref):.2e} over the last 4096 of {T} tokens")
    assert math.sqrt(err / ref) < 0.01, math.sqrt(err / ref)


def _emulated_16bit_kda(mm_dtype, state_dtype, T=4096, H=4, dk=128, chunk=128):
    """retention.kda_chunked in fp32 with every chunk matmul fed mm_dtype operands (fp32 accumulation, as tensor cores
    do) and the carried state rounded to state_dtype after every chunk; relative RMS error of the last 1,024 outputs
    against fp64. Heads at half-lives 16, 1k, 64k and 1M tokens."""
    from budgie2 import retention as R
    g = torch.Generator().manual_seed(1)
    q = F.normalize(torch.randn(1, T, H, dk, generator=g, dtype=torch.float64), dim=-1)
    k = F.normalize(torch.randn(1, T, H, dk, generator=g, dtype=torch.float64), dim=-1)
    v = torch.randn(1, T, H, dk, generator=g, dtype=torch.float64)
    lam_h = math.log(2) / torch.tensor([16.0, 1024.0, 65536.0, 1048576.0], dtype=torch.float64)
    lam = lam_h[None, None, :, None] * F.softplus(torch.randn(1, T, H, dk, generator=g, dtype=torch.float64) * 0.5) / math.log(2)
    beta = torch.sigmoid(torch.randn(1, T, H, generator=g, dtype=torch.float64))
    dp = torch.arange(1, T + 1)[None]
    ref, _ = R.kda_chunked(q, k, v, lam, beta, dp, chunk=chunk)
    orig_mm, orig_scan = R._mm, R._scan_terms

    def scan(O_intra, Q_eff, M, N, S):
        prev = []
        for Mc, Nc in zip(M.unbind(1), N.unbind(1)):
            prev.append(S)
            S = torch.baddbmm(Nc.flatten(0, 1), Mc.flatten(0, 1), S.flatten(0, 1)).view_as(S).to(state_dtype).to(Mc.dtype)
        O = O_intra + R._mm(Q_eff, torch.stack(prev, 1))
        return O.transpose(2, 3).flatten(1, 2), S
    R._mm = lambda a, b: (a.to(mm_dtype).float() @ b.to(mm_dtype).float()).to(a.dtype)
    R._scan_terms = scan
    try:
        o, _ = R.kda_chunked(*(t.float() for t in (q, k, v, lam, beta)), dp, chunk=chunk)
    finally:
        R._mm, R._scan_terms = orig_mm, orig_scan
    return ((o[:, -1024:].double() - ref[:, -1024:]).pow(2).mean() / ref[:, -1024:].pow(2).mean()).sqrt().item()


def test_16bit_matmuls_and_state_keep_kda_accurate():
    """The GPU training path's precision (retention.py: fp16 matmul operands, fp32 log decay): measured 2026-12-05 at
    4.9e-4 (fp16) and 4.0e-3 (bf16) relative RMS over 8k tokens, the same at every half-life up to 1M."""
    fp16 = _emulated_16bit_kda(torch.float16, torch.float16)
    bf16 = _emulated_16bit_kda(torch.bfloat16, torch.bfloat16)
    assert fp16 < 1e-3, fp16
    assert bf16 < 1e-2, bf16


def test_fast_kda_paths_are_on_by_default_and_cuda_only():
    from budgie2 import gated_delta_manual, kda_manual, retention
    flags = ("BUDGIE2_BRANCH_MANUAL", "BUDGIE2_BRANCH_MM", "BUDGIE2_BRANCH_INV", "BUDGIE2_BRANCH_SCAN", "BUDGIE2_BRANCH_FUSED")
    import os
    if not any(f in os.environ for f in flags):
        assert retention.CHUNK_MANUAL and retention.CHUNK_MM_DTYPE == torch.float16
        assert gated_delta_manual.INVERSE and gated_delta_manual.SCAN_TRITON and gated_delta_manual.FUSED
    x = torch.zeros(2, 2)
    assert retention._mm(x, x).dtype == torch.float32                   # CPU: no 16-bit operands
    assert not kda_manual._fused_usable(x)                              # CPU: the fused kernels are never loaded


_DECODE_KERNEL_SCRIPT = r'''
import math, sys, torch
import torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
import conftest  # noqa: loads budgie2
from budgie2 import kda_decode
from budgie2.kda import load_state, store_state
from budgie2.retention import KDA_LAM_MAX, kda_reference
from test_model import tiny_model, tokens
assert kda_decode.INTERPRET and kda_decode.usable(torch.zeros(1), 16, 16)

# one step against the fp64 reference, a document start in one row, fp32 and fp16 (scaled) state
g = torch.Generator().manual_seed(0)
B, H, dk = 3, 2, 16
S0 = torch.randn(B, H, dk, dk, generator=g, dtype=torch.float64) * torch.logspace(-3, 1, dk, dtype=torch.float64)[:, None]
q = F.normalize(torch.randn(B, H, dk, generator=g, dtype=torch.float64), dim=-1)
k = F.normalize(torch.randn(B, H, dk, generator=g, dtype=torch.float64), dim=-1)
v = torch.randn(B, H, dk, generator=g, dtype=torch.float64)
lam = torch.rand(B, H, dk, generator=g, dtype=torch.float64).clamp(max=KDA_LAM_MAX)
beta = torch.rand(B, H, generator=g, dtype=torch.float64)
reset = torch.tensor([False, True, False])
dp = torch.where(reset, 1, 5)[:, None]
o_ref, S_ref = kda_reference(q[:, None], k[:, None], v[:, None], lam[:, None], beta[:, None], dp, S0)
for dtype, tol in (("float32", 1e-5), ("float16", 2e-3)):
    S, scale = store_state(S0.float(), dtype)
    S, scale = S.contiguous().clone(), None if scale is None else scale.contiguous().clone()
    o = kda_decode.step(S, scale, q, k, v, lam, beta, reset)
    rel = lambda a, b: ((a.double() - b).abs().max() / b.abs().max()).item()
    assert rel(o, o_ref[:, 0]) < tol, (dtype, rel(o, o_ref[:, 0]))
    assert rel(load_state((S, scale)), S_ref) < tol, (dtype, rel(load_state((S, scale)), S_ref))

# the whole model: decoding with the kernel against the eager path, both state dtypes
for dtype, tol in (("float32", 1e-4), ("float16", 2e-2)):
    ids = tokens(2, 30, bos_at=(17,))
    runs, calls, step = [], [0], kda_decode.step
    def counted(*a):
        calls[0] += 1
        return step(*a)
    kda_decode.step = counted
    for on in (True, False):
        kda_decode.ENABLED = on
        model = tiny_model(kda_state_dtype=dtype, kda_head_dim=16)      # the kernel needs power-of-2 dims >= 16
        with torch.no_grad():
            out = model(ids[:, :6], use_cache=True)
            cache, parts = out.past_key_values, [out.logits]
            for t in range(6, 30):
                parts.append(model(ids[:, t:t + 1], past_key_values=cache, use_cache=True).logits)
        runs.append(torch.cat(parts, 1))
    kda_decode.step = step
    assert calls[0] == 24 * 10, calls                                   # 24 steps x 10 KDA layers, every one fused
    d = (runs[0] - runs[1]).abs().max().item()
    assert d < tol, (dtype, d)
    print(dtype, "max |d logp|", d)
print("OK")
'''


def test_decode_kernel_matches_the_reference_and_the_eager_path(tmp_path):
    """kda_decode's Triton kernel, run on the CPU through Triton's interpreter (TRITON_INTERPRET=1, set before Triton is
    imported, hence a subprocess): one step against kda_reference in fp64 (with a document start, fp32 and fp16 state),
    and whole-model cached decoding against the eager path."""
    import os
    import pathlib
    import subprocess
    import sys
    pytest.importorskip("triton")
    script = tmp_path / "decode_kernel.py"
    script.write_text(_DECODE_KERNEL_SCRIPT)
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    here = str(pathlib.Path(__file__).resolve().parent)
    res = subprocess.run([sys.executable, str(script), here], env=env, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-3000:]
    print(res.stdout)
