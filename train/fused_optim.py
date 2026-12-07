"""Fused Triton kernels for the optimizer's weight update (optim.py): stochastic-rounding store, AdamW + store, Muon apply +
store, and the Muon momentum (2026-12-07).

WHY. The optimizer step is launch-bound, not bandwidth-bound: the reference path (optim.stochastic_round_, ~25 small torch
kernels per parameter; frexp, ldexp, where, rand, ...) issues ~13.5k kernels per rank at 4 blocks and ~33k at 10, so the CPU
that launches them is the bottleneck (docs/training.md has the measured step times). Here the whole elementwise update of one
parameter is one kernel: the fp32 result never exists in memory, it is rounded to fp16 in registers and stored.

    sr_store         dst_fp16 <- SR(x_fp32)
    adamw_sr         m, v (fp32, in place), W <- SR(W (1 - lr wd) - lr / c1 * m / (sqrt(v / c2) + eps))
    muon_apply_sr    W <- SR(W decay - coef U)                               (U: the orthogonalized update, fp32)
    muon_momentum    m <- lerp(m, g coef, 1 - beta), c <- lerp(m, g coef, 1 - beta) as fp16 into the Newton-Schulz stack,
                     m stored fp16 with a per-tensor fp32 scale (optim.Stored); two kernels and an amax cell instead of ~15

STOCHASTIC ROUNDING is optim.stochastic_round_'s rule exactly (the nearest fp16 value and its neighbour on the far side of x,
chosen with probability proportional to closeness; the spacing halves going down across a power of two; subnormals and
zero handled; beyond fp16's range clamped), only the uniform draw differs: Triton's Philox `tl.rand(seed, element index)`
instead of torch's Philox stream. `uniform` writes exactly the draws a kernel makes for a seed, so the tests compare the
two bit for bit with the same draws. A parameter's seed comes from (seed, step, name) alone (optim.Optimizer.rounding_seed),
so every rank rounds it identically, a sharded step equals the unsharded one bit for bit, and a resumed run (same step
count, same state) rounds as the uninterrupted one did.

Scope: CUDA fp16 weights with contiguous tensors; AdamW with fp32 moments (the default; fp16-with-scale moments stay on
the reference path); Muon momentum stored fp16 with a scale (muon_state_dtype "float16", the default; fp32 momentum stays on
the reference path); anything else, and a device where the first-use self-check fails (the module warns once), uses the
reference path in optim.py. BUDGIE2_FUSED_OPT=0 or TrainConfig.fused_optimizer = False: the reference everywhere.
"""

import os
import threading
import warnings

import torch

try:
    import triton
    import triton.language as tl
    TRITON_ERROR = None
except Exception as e:                     # no Triton: the reference path
    TRITON_ERROR = f"{type(e).__name__}: {e}"

ENV_ENABLED = os.environ.get("BUDGIE2_FUSED_OPT", "1") != "0"
BLOCK = 1024
FP16_MAX = 65504.0
_STATUS = {}                               # device -> None (works) or the error message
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


# ---------------------------------------------------------------------------------------------------- availability
def _self_check(device):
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
    torch.cuda.synchronize(device)


def available(device):
    """True when the kernels compile and pass a tiny check on `device` (first use per device; warns once if not)."""
    if not ENV_ENABLED or TRITON_ERROR is not None or torch.device(device).type != "cuda":
        return False
    key = str(torch.device(device))
    with _LOCK:
        if key not in _STATUS:
            try:
                _self_check(device)
                _STATUS[key] = None
            except Exception as e:
                _STATUS[key] = f"{type(e).__name__}: {e}"
                warnings.warn(f"fused optimizer kernels unavailable on {key} ({_STATUS[key]}); using the reference path")
        return _STATUS[key] is None
