"""Fused Triton kernels for the optimizer's weight update (optim.py): stochastic-rounding store, AdamW + store, Muon apply +
store, and the Muon momentum (2026-12-07).

WHY. The reference path (optim.stochastic_round_: frexp, ldexp, where, rand, ... ~25 small torch kernels per parameter) issues
~13.5k kernels per rank at 4 blocks and ~33k at 10, each with its own pass over the data. Here the whole elementwise update
of one parameter is one kernel: the fp32 result never exists in memory, it is rounded to fp16 in registers and stored.
Measured 2026-12-07 (docs/training.md): switching the fused optimizer off raises the optimizer phase of a real step from 0.27 to
0.52 s at 4 blocks and from 0.65 to 1.25 s at 10. In Optimizer.step alone on one V100 the CPU issue time of the reference path
equalled its wall time (443 ms at 4 blocks, 1,117 ms at 10: launch-bound); fused, it was 101 of 212 ms at 4 blocks (device-bound,
Newton-Schulz's GEMMs the largest part) and 460 of 526 ms at 10. That is no claim about the training step as a whole, and the
int8 / per-row kernels below were not timed on a GPU at all.

    sr_store         dst_fp16 <- SR(x_fp32)
    adamw_sr         m, v (fp32, in place), W <- SR(W (1 - lr wd) - lr / c1 * m / (sqrt(v / c2) + eps))
    muon_apply_sr    W <- SR(W decay - coef U)                               (U: the orthogonalized update, fp32)
    muon_momentum    m <- lerp(m, g coef, 1 - beta), c <- lerp(m, g coef, 1 - beta) as fp16 into the Newton-Schulz stack,
                     m stored fp16 with a per-tensor fp32 scale (opt_state.Stored); two kernels and an amax cell instead of ~15
    muon_momentum_q8 the same with m stored as int8 in blocks (opt_state.py), stochastically rounded; one kernel, no scratch
    adamw_f16r_sr    AdamW with fp16 moments and a scale per row (opt_state.py): decode, update, re-encode, in one kernel

STOCHASTIC ROUNDING is optim.stochastic_round_'s rule exactly (the nearest fp16 value and its neighbour on the far side of x,
chosen with probability proportional to closeness; the spacing halves going down across a power of two; subnormals and
zero handled; beyond fp16's range clamped), only the uniform draw differs: Triton's Philox `tl.rand(seed, element index)`
instead of torch's Philox stream. `uniform` writes exactly the draws a kernel makes for a seed, so the tests compare the
two bit for bit with the same draws. A parameter's seed comes from (seed, step, name) alone (optim.Optimizer.rounding_seed),
so every rank rounds it identically, a sharded step equals the unsharded one bit for bit, and a resumed run (same step
count, same state) rounds as the uninterrupted one did.

The q8 and f16r kernels equal their reference twins (opt_state.py, optim.py) bit for bit given the same draws, which needs
every operation correctly rounded: they are launched without multiply-add contraction (enable_fp_fusion=False) and use
div_rn / sqrt_rn; the f16r kernel takes 1 - beta as arguments computed in double, as the reference does. The state draws
come from a stream of their own (optim.Optimizer.state_seed).

Scope: CUDA fp16 weights with contiguous tensors; AdamW with fp32 moments (the default) or per-row fp16 moments
(adam_state_dtype "float16_row"; per-tensor fp16 moments stay on the reference path); Muon momentum stored fp16 with a
scale (muon_state_dtype "float16", the default) or int8 in blocks ("int8"; fp32 momentum stays on the reference path); anything
else, and a device where the first-use self-check of a kernel family ("base", "q8", "f16r") fails (the module warns once
and only that family is off), uses the reference path in optim.py. BUDGIE2_FUSED_OPT=0 or TrainConfig.fused_optimizer =
False: the reference everywhere. TRITON_INTERPRET=1 (set before Python starts) runs the same kernels on CPU tensors through
Triton's interpreter, which is how the CPU tests exercise them (slow: ~50k elements per second per launch).
"""

import os
import threading
import warnings

import torch

from . import opt_state

try:
    import triton
    import triton.language as tl
    TRITON_ERROR = None
except Exception as e:                     # no Triton: the reference path
    TRITON_ERROR = f"{type(e).__name__}: {e}"

ENV_ENABLED = os.environ.get("BUDGIE2_FUSED_OPT", "1") != "0"
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
BLOCK = 1024
FP16_MAX = 65504.0
_STATUS = {}                               # (device, family) -> None (works) or the error message
_LOCK = threading.Lock()


if TRITON_ERROR is None:
    @triton.jit
    def _round16(x, offs, seed):
        """fp32 -> fp16 with stochastic rounding, E[result] = clamp(x); one uniform per element from (seed, offs)."""
        x = tl.minimum(tl.maximum(x, -65504.0), 65504.0)
        r16 = x.to(tl.float16)                                   # round to nearest even
        rf = r16.to(tl.float32)
        bits = r16.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        mag = bits & 0x7FFF
        key = tl.where((bits >> 15) == 1, -mag, mag)             # fp16 values as an ordered integer line
        nkey = tl.where(x > rf, key + 1, key - 1)                # the neighbour on the far side of x
        nbits = tl.where(nkey >= 0, nkey, 0x8000 | (-nkey))
        o16 = nbits.to(tl.int16).to(tl.float16, bitcast=True)
        gap = tl.abs(o16.to(tl.float32) - rf)                    # the local spacing (a power of two: the ratio is exact)
        prob = tl.minimum(tl.abs(x - rf) / tl.maximum(gap, 1e-30), 1.0)
        pick = (tl.rand(seed, offs) < prob) & (x != rf)
        return tl.where(pick, o16, r16)

    @triton.jit(do_not_specialize=["seed"])
    def _sr_store_kernel(dst, x, n, seed, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(dst + offs, _round16(tl.load(x + offs, mask=m, other=0.0), offs, seed), mask=m)

    @triton.jit(do_not_specialize=["seed"])
    def _uniform_kernel(out, n, seed, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(out + offs, tl.rand(seed, offs), mask=offs < n)

    @triton.jit(do_not_specialize=["seed"])
    def _adamw_kernel(p, g, mm, vv, n, seed, grad_coef, decay, step_size, b1, b2, c2, eps, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        msk = offs < n
        pv = tl.load(p + offs, mask=msk, other=0.0).to(tl.float32)
        gv = tl.load(g + offs, mask=msk, other=0.0).to(tl.float32) * grad_coef
        m = tl.load(mm + offs, mask=msk, other=0.0)
        v = tl.load(vv + offs, mask=msk, other=0.0)
        m = m + (gv - m) * (1.0 - b1)                            # lerp(m, g, 1 - b1)
        v = v * b2 + gv * gv * (1.0 - b2)
        tl.store(mm + offs, m, mask=msk)
        tl.store(vv + offs, v, mask=msk)
        denom = tl.math.sqrt_rn(v / c2) + eps
        w = pv * decay - step_size * tl.math.div_rn(m, denom)
        tl.store(p + offs, _round16(w, offs, seed), mask=msk)

    @triton.jit(do_not_specialize=["seed"])
    def _muon_apply_kernel(p, u, n, seed, decay, coef, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        msk = offs < n
        pv = tl.load(p + offs, mask=msk, other=0.0).to(tl.float32)
        uv = tl.load(u + offs, mask=msk, other=0.0).to(tl.float32)
        tl.store(p + offs, _round16(pv * decay - coef * uv, offs, seed), mask=msk)

    @triton.jit
    def _momentum_a_kernel(g, mbuf, scale, mnew, c, amax, n, grad_coef, w, BLOCK: tl.constexpr):
        """m_new = lerp(m_old, g coef, w) (kept fp32 in `mnew`), the Nesterov combination c = lerp(m_new, g coef, w)
        rounded to c's dtype, and amax <- max(amax, max |m_new|) (an exact, order-independent max: the stored scale is
        deterministic)."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        msk = offs < n
        gv = tl.load(g + offs, mask=msk, other=0.0).to(tl.float32) * grad_coef
        m = tl.load(mbuf + offs, mask=msk, other=0.0).to(tl.float32) * tl.load(scale)
        m = m + (gv - m) * w
        tl.store(mnew + offs, m, mask=msk)
        tl.store(c + offs, (m + (gv - m) * w).to(c.dtype.element_ty), mask=msk)
        tl.atomic_max(amax, tl.max(tl.abs(tl.where(msk, m, 0.0)), axis=0))

    @triton.jit
    def _momentum_b_kernel(mnew, mbuf, scale, amax, n, BLOCK: tl.constexpr):
        """Store m_new in fp16 with the scale optim.Stored.put picks (amax / 2^14, or 1 for an all-zero tensor)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        msk = offs < n
        a = tl.load(amax)
        s = tl.where(a > 0, a / 16384.0, 1.0)
        tl.store(mbuf + offs, tl.math.div_rn(tl.load(mnew + offs, mask=msk, other=0.0), s).to(tl.float16), mask=msk)
        if pid == 0:
            tl.store(scale, s)

    @triton.jit
    def _q8_level(k):
        """The q8 level of code magnitude k (fp32): (k / 127)^2, opt_state._level's operations."""
        t = tl.math.div_rn(k, 127.0)
        return t * t

    @triton.jit(do_not_specialize=["seed"])
    def _momentum_q8_kernel(g, q, a, c, n, nb, seed, grad_coef, w, BLOCK: tl.constexpr, QB: tl.constexpr):
        """opt_state.q8_momentum for one matrix: a program owns BLOCK // QB whole q8 blocks (a [blocks, QB] tile). Decode
        m_old, m = m_old + (g coef - m_old) w, the Nesterov input c = m + (g coef - m) w stored into c's dtype from the
        UNrounded m, then m re-encoded with the block's new absmax, stochastically rounded with tl.rand(seed, element
        index) (opt_state.q8_put's rule)."""
        blk = tl.program_id(0) * (BLOCK // QB) + tl.arange(0, BLOCK // QB)
        offs = blk[:, None] * QB + tl.arange(0, QB)[None, :]
        msk = offs < n
        gv = tl.load(g + offs, mask=msk, other=0.0).to(tl.float32) * grad_coef
        code = tl.load(q + offs, mask=msk, other=0).to(tl.float32)
        scale = tl.load(a + blk, mask=blk < nb, other=0.0)
        old = scale[:, None] * _q8_level(tl.abs(code))
        m_old = tl.where(code < 0, -old, old)
        m = m_old + (gv - m_old) * w
        tl.store(c + offs, (m + (gv - m) * w).to(c.dtype.element_ty), mask=msk)
        amax = tl.max(tl.abs(tl.where(msk, m, 0.0)), axis=1)
        live = amax > 1e-30
        r = tl.minimum(tl.math.div_rn(tl.abs(m), tl.where(live, amax, 1.0)[:, None]), 1.0)
        k = tl.minimum(tl.floor(tl.math.sqrt_rn(r) * 127.0), 126.0)
        lo, hi = _q8_level(k), _q8_level(k + 1.0)
        p = tl.minimum(tl.maximum(tl.math.div_rn(r - lo, hi - lo), 0.0), 1.0)
        k = k + tl.where(tl.rand(seed, offs) < p, 1.0, 0.0)
        k = tl.where(m > 0, k, tl.where(m < 0, -k, 0.0))
        tl.store(q + offs, tl.where(live[:, None], k, 0.0).to(tl.int8), mask=msk)
        tl.store(a + blk, tl.where(live, amax, 0.0), mask=blk < nb)

    @triton.jit(do_not_specialize=["seed"])
    def _adamw_f16r_kernel(p, g, mq, vq, mr, vr, rows, cols, seed, grad_coef, decay, step_size, b1, b2, b1_w, b2_w, c2, eps,
                           RB: tl.constexpr, CB: tl.constexpr):
        """AdamW with per-row fp16 moments: a program owns RB whole rows (a [RB, CB] tile, CB >= cols). Decode m and v with
        their row scales, _adamw_kernel's update (one rounding per operation, div_rn; b1_w = 1 - beta1 and b2_w = 1 - beta2
        come in from double precision as in the reference), the weights rounded stochastically exactly as there (draw
        index = row * cols + col), then m and v re-encoded with their new row scales (opt_state.Stored.put)."""
        row = tl.program_id(0) * RB + tl.arange(0, RB)
        offs = row[:, None] * cols + tl.arange(0, CB)[None, :]
        rmsk = row < rows
        msk = rmsk[:, None] & (tl.arange(0, CB)[None, :] < cols)
        pv = tl.load(p + offs, mask=msk, other=0.0).to(tl.float32)
        gv = tl.load(g + offs, mask=msk, other=0.0).to(tl.float32) * grad_coef
        m = tl.load(mq + offs, mask=msk, other=0.0).to(tl.float32) * tl.load(mr + row, mask=rmsk, other=1.0)[:, None]
        v = tl.load(vq + offs, mask=msk, other=0.0).to(tl.float32) * tl.load(vr + row, mask=rmsk, other=1.0)[:, None]
        m = m + (gv - m) * b1_w
        v = v * b2 + gv * gv * b2_w
        denom = tl.math.sqrt_rn(tl.math.div_rn(v, c2)) + eps
        w = pv * decay - step_size * tl.math.div_rn(m, denom)
        tl.store(p + offs, _round16(w, offs, seed), mask=msk)
        m_amax = tl.max(tl.abs(tl.where(msk, m, 0.0)), axis=1)
        v_amax = tl.max(tl.abs(tl.where(msk, v, 0.0)), axis=1)
        # opt_state.ROW_FLOOR: a row this small stores zeros (scale 1); amax / 2^14 of a denormal row would be 0
        m_scale = tl.where(m_amax > 1e-30, tl.math.div_rn(m_amax, 16384.0), 1.0)
        v_scale = tl.where(v_amax > 1e-30, tl.math.div_rn(v_amax, 16384.0), 1.0)
        tl.store(mq + offs, tl.math.div_rn(m, m_scale[:, None]).to(tl.float16), mask=msk)
        tl.store(vq + offs, tl.math.div_rn(v, v_scale[:, None]).to(tl.float16), mask=msk)
        tl.store(mr + row, m_scale, mask=rmsk)
        tl.store(vr + row, v_scale, mask=rmsk)


def _grid(n):
    return (triton.cdiv(n, BLOCK),)


def uniform(n, seed, device):
    """The n uniform draws in [0, 1) a kernel of this module makes with `seed` (for the tests' reference comparison)."""
    out = torch.empty(n, dtype=torch.float32, device=device)
    _uniform_kernel[_grid(n)](out, n, int(seed), BLOCK=BLOCK)
    return out


def sr_store(dst, x, seed):
    """dst (fp16, CUDA, contiguous) <- stochastic rounding of x (fp32, same shape, contiguous), drawing from `seed`."""
    _sr_store_kernel[_grid(dst.numel())](dst, x, dst.numel(), int(seed), BLOCK=BLOCK)


def adamw_sr(p, g, m, v, seed, grad_coef, lr, wd, betas, step, eps):
    """One AdamW step of fp16 weights p in place (m, v fp32 moments in place; g the loss-scaled gradient, times grad_coef):
    optim.Optimizer._adamw's arithmetic, `step` = the parameter's step count after this one."""
    b1, b2 = float(betas[0]), float(betas[1])
    _adamw_kernel[_grid(p.numel())](p, g, m, v, p.numel(), int(seed), float(grad_coef), 1.0 - float(lr) * float(wd),
                                    float(lr) / (1.0 - b1 ** step), b1, b2, 1.0 - b2 ** step, float(eps), BLOCK=BLOCK)


def muon_apply_sr(p, u, seed, decay, coef):
    """p (fp16) <- SR(p decay - coef u) in place; u fp32, same shape."""
    _muon_apply_kernel[_grid(p.numel())](p, u, p.numel(), int(seed), float(decay), float(coef), BLOCK=BLOCK)


def muon_momentum(grad, buf, grad_coef, beta, out, scratch, amax):
    """The Muon momentum of one matrix with optim.Stored's fp16 storage: updates buf = {"v": fp16, "s": fp32 scale} in
    place and writes the Nesterov combination into `out` (a contiguous slice of the Newton-Schulz stack, any float
    dtype). `scratch`: an fp32 buffer of at least grad.numel() elements; `amax`: a zeroed one-element fp32 tensor (one
    per matrix)."""
    n = grad.numel()
    _momentum_a_kernel[_grid(n)](grad, buf["v"], buf["s"], scratch, out, amax, n, float(grad_coef), 1.0 - float(beta), BLOCK=BLOCK)
    _momentum_b_kernel[_grid(n)](scratch, buf["v"], buf["s"], amax, n, BLOCK=BLOCK)


def _launch_options():
    """Launch keyword arguments of the kernels that must match their torch twins bit for bit: no multiply-add contraction
    (Triton contracts by default; torch's separate operations do not). The interpreter never contracts, and does not take
    the option."""
    return {} if INTERPRET else {"enable_fp_fusion": False}


def muon_momentum_q8(grad, buf, grad_coef, beta, out, seed):
    """The Muon momentum of one matrix with a q8 buffer (opt_state.py): updates buf = {"q", "a", "b"} in place, drawing the
    stochastic rounding from `seed` (< 2^31), and writes the Nesterov combination into `out` (a contiguous slice of the
    Newton-Schulz stack, any float dtype). One launch."""
    n, block = grad.numel(), int(buf["b"])
    assert buf["q"].numel() == n and buf["a"].numel() == opt_state.q8_blocks(n, block), (n, tuple(buf["q"].shape), tuple(buf["a"].shape))
    _momentum_q8_kernel[_grid(n)](grad, buf["q"], buf["a"], out, n, buf["a"].numel(), int(seed), float(grad_coef),
                                  1.0 - float(beta), BLOCK=BLOCK, QB=block, **_launch_options())


def adamw_f16r_sr(p, g, buf_m, buf_v, seed, grad_coef, lr, wd, betas, step, eps):
    """adamw_sr with per-row fp16 moments (buf_m, buf_v = {"v": fp16, "r": fp32 per row}, updated in place). Rows are
    dim 0 of p; a row (all the other dimensions) must fit one tile (opt_state.ROW_MAX_COLS)."""
    rows = p.shape[0]
    cols = p.numel() // rows
    assert cols <= opt_state.ROW_MAX_COLS, (tuple(p.shape), opt_state.ROW_MAX_COLS)
    cb = max(16, triton.next_power_of_2(cols))
    rb = max(1, 2048 // cb)
    b1, b2 = float(betas[0]), float(betas[1])
    _adamw_f16r_kernel[(triton.cdiv(rows, rb),)](
        p, g, buf_m["v"], buf_v["v"], buf_m["r"], buf_v["r"], rows, cols, int(seed), float(grad_coef), 1.0 - float(lr) * float(wd),
        float(lr) / (1.0 - b1 ** step), b1, b2, 1.0 - b1, 1.0 - b2, 1.0 - b2 ** step, float(eps), RB=rb, CB=cb,
        num_warps=min(16, max(4, cb // 256)), **_launch_options())


# ---------------------------------------------------------------------------------------------------- availability
def supports(t):
    """Whether the kernels may run on tensor t: a CUDA tensor, or any tensor under TRITON_INTERPRET=1."""
    return t.is_cuda or INTERPRET


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _self_check_base(device):
    x = torch.tensor([0.5, 1.0 + 2.0 ** -13, -2.0, 0.0, 70000.0, -3e-8, 3.3], device=device)
    d = torch.empty(x.shape, dtype=torch.float16, device=device)
    sr_store(d, x, 1)
    ok = d.tolist()
    assert ok[0] == 0.5 and ok[2] == -2.0 and ok[3] == 0.0 and ok[4] == FP16_MAX and ok[1] in (1.0, 1.0 + 2.0 ** -10), ok
    p = torch.ones(8, dtype=torch.float16, device=device)
    adamw_sr(p, torch.ones(8, dtype=torch.float16, device=device), torch.zeros(8, device=device),
             torch.zeros(8, device=device), 3, 1.0, 1e-2, 0.0, (0.9, 0.95), 1, 1e-8)
    assert bool(torch.isfinite(p).all()) and float(p.float().mean()) < 1.0
    buf = {"v": torch.zeros(8, dtype=torch.float16, device=device), "s": torch.ones((), device=device)}
    out = torch.empty(8, dtype=torch.float16, device=device)
    muon_momentum(torch.ones(8, dtype=torch.float16, device=device), buf, 1.0, 0.95, out,
                  torch.empty(8, device=device), torch.zeros(1, device=device))
    assert bool(torch.isfinite(out).all()) and float(out.float().min()) > 0
    _sync(device)


def _self_check_q8(device):
    """The q8 kernel against opt_state.q8_momentum given the kernel's own draws, on a ragged tensor (not a multiple of the
    block or of BLOCK) with a zero block, a block under the floor and a block of large values, two steps from a nonzero
    state. Bit equality is what the tests and tools/validate_opt_state.py demand; this guard accepts what the optimizer
    can live with: scales to 1e-6 relative, codes within one step on under 0.5% of the entries."""
    n, block, beta, seed = 1000, 64, 0.95, 7
    gen = torch.Generator(device="cpu").manual_seed(0)
    mag = torch.ones(n)
    mag[:64], mag[64:128], mag[128:192] = 0.0, 1e-36, 1e3
    grads = [(torch.randn(n, generator=gen) * mag).to(torch.float16).to(device) for _ in range(2)]
    ref = opt_state.Stored.new((n,), "int8", device, block)
    opt_state.Stored.put(ref, torch.randn(n, generator=gen).to(device) * mag.to(device), uniform(n, seed, device))
    buf = {k: t.clone() for k, t in ref.items()}
    for step, g in enumerate(grads):
        out = torch.empty(n, dtype=torch.float32, device=device)
        muon_momentum_q8(g, buf, 1.0, beta, out, seed + step)
        c = opt_state.q8_momentum(ref, g.float(), 1.0 - beta, uniform(n, seed + step, device))
        _sync(device)
        assert torch.allclose(buf["a"], ref["a"], rtol=1e-6, atol=0), "scales differ from the reference"
        assert float((buf["q"].int() - ref["q"].int()).abs().max()) <= 1 and float((buf["q"] != ref["q"]).float().mean()) < 5e-3, \
            "codes differ from the reference"
        assert torch.allclose(out, c, rtol=1e-5, atol=1e-30), "the Nesterov input differs from the reference"
        buf = {k: t.clone() for k, t in ref.items()}      # the next step starts from the same state


def _self_check_f16r(device):
    """The per-row fp16 AdamW kernel against opt_state.adamw_update (the weights' rounding aside) on rows that are not a
    multiple of the tile, with a zero row and a row of denormal moments (under opt_state.ROW_FLOOR): scales to 1e-6
    relative, decoded moments and weights to fp16 resolution."""
    rows, cols = 13, 100
    gen = torch.Generator(device="cpu").manual_seed(1)
    p = (torch.randn(rows, cols, generator=gen) * 0.05).to(torch.float16).to(device)
    g = (torch.randn(rows, cols, generator=gen) * 0.01).to(torch.float16).to(device)
    g[3] = 0
    buf_m, buf_v = (opt_state.Stored.new((rows, cols), "float16_row", device) for _ in range(2))
    opt_state.Stored.put(buf_m, torch.randn(rows, cols, generator=gen).to(device) * 1e-3)
    opt_state.Stored.put(buf_v, torch.rand(rows, cols, generator=gen).to(device) * 1e-6)
    g[5] = 0
    for buf in (buf_m, buf_v):
        buf["v"][5], buf["r"][5] = 16384.0, 1e-44
    ref_m, ref_v = ({k: t.clone() for k, t in b.items()} for b in (buf_m, buf_v))
    lr, wd, betas, step, eps = 1e-2, 0.1, (0.9, 0.95), 4, 1e-8
    w_ref, m, v = opt_state.adamw_update(p.float(), g.float(), opt_state.Stored.get(ref_m), opt_state.Stored.get(ref_v),
                                         1.0 - lr * wd, lr / (1.0 - betas[0] ** step), 1.0 - betas[0], betas[1], 1.0 - betas[1],
                                         1.0 - betas[1] ** step, eps)
    opt_state.Stored.put(ref_m, m)
    opt_state.Stored.put(ref_v, v)
    adamw_f16r_sr(p, g, buf_m, buf_v, 5, 1.0, lr, wd, betas, step, eps)
    _sync(device)
    for got, want in ((buf_m, ref_m), (buf_v, ref_v)):
        assert torch.allclose(got["r"], want["r"], rtol=1e-6, atol=0), "row scales differ from the reference"
        a, b = opt_state.Stored.get(got), opt_state.Stored.get(want)
        assert float((a - b).abs().max()) <= 2.0 ** -9 * float(b.abs().max()), "moments differ from the reference"
    assert float((p.float() - w_ref).abs().max()) <= 2.0 ** -9 * float(w_ref.abs().max()), "weights differ from the reference"


_SELF_CHECKS = {"base": _self_check_base, "q8": _self_check_q8, "f16r": _self_check_f16r}


def available(device, family="base"):
    """True when the kernels of `family` ("base": stochastic rounding, AdamW, Muon apply and fp16 momentum; "q8"; "f16r")
    compile and pass a tiny check on `device` (first use per device and family; warns once if not). One family failing
    leaves the others on."""
    device = torch.device(device)
    if not ENV_ENABLED or TRITON_ERROR is not None or not (device.type == "cuda" or INTERPRET):
        return False
    key = (str(device), family)
    with _LOCK:
        if key not in _STATUS:
            try:
                _SELF_CHECKS[family](device)
                _STATUS[key] = None
            except Exception as e:
                _STATUS[key] = f"{type(e).__name__}: {e}"
                warnings.warn(f"fused optimizer kernels ({family}) unavailable on {device} ({_STATUS[key]}); using the reference path")
        return _STATUS[key] is None
