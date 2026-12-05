"""One decoding step of KDA as a single Triton kernel (2026-12-05).

Per (sequence, head) one program holds the whole state S [dk, dv] in registers: it loads the cached state (fp16 with
one fp32 scale per key row, or fp32), restarts it at a document start, and in fp32

    S = Diag(exp(-lam)) S;   S += beta k (v - k^T S)^T;   o = q^T S

then stores S back in place (fp16: a fresh scale per row, the row's largest entry at 2^14, as kda.store_state). The
eager path (retention.kda_chunked with one token) reads the state, writes an fp32 copy, decays it, updates it, and
converts it back, each a pass over memory; decoding is bound by memory traffic, so the kernel reads the state once
and writes it once, and its fp32 arithmetic in registers costs nothing extra.

Used by kda.KDAMixer for single-token steps with a cache on CUDA (BUDGIE2_KDA_DECODE_KERNEL=0 turns it off). Same
math as the chunked form with one token, so results agree to rounding (tests/test_kda.py runs the kernel through
Triton's CPU interpreter, TRITON_INTERPRET=1).
"""

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:                     # no Triton: the eager path is used
    triton = None

ENABLED = os.environ.get("BUDGIE2_KDA_DECODE_KERNEL", "1") == "1"
INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def usable(x, dk, dv):
    """Whether step() can run for tensors like x: Triton present, CUDA (or Triton's CPU interpreter), power-of-2 dims."""
    if not (ENABLED and triton is not None) or not (x.is_cuda or INTERPRET):
        return False
    return dk & (dk - 1) == 0 and dv & (dv - 1) == 0 and dk >= 16 and dv >= 16


if triton is not None:
    @triton.jit
    def _kda_step(S_ptr, SC_ptr, Q_ptr, K_ptr, V_ptr, LAM_ptr, BETA_ptr, RESET_ptr, O_ptr, H,
                  DK: tl.constexpr, DV: tl.constexpr, SCALED: tl.constexpr):
        pid = tl.program_id(0)                                     # sequence * H + head
        b = pid // H
        r = tl.arange(0, DK)
        c = tl.arange(0, DV)
        offs = pid * DK * DV + r[:, None] * DV + c[None, :]
        S = tl.load(S_ptr + offs).to(tl.float32)
        if SCALED:
            S = S * tl.load(SC_ptr + pid * DK + r)[:, None]
        keep = (tl.load(RESET_ptr + b) == 0).to(tl.float32)         # 0 at a document start: the state restarts
        lam = tl.load(LAM_ptr + pid * DK + r).to(tl.float32)
        S = S * (tl.exp(-lam) * keep)[:, None]
        k = tl.load(K_ptr + pid * DK + r).to(tl.float32)
        q = tl.load(Q_ptr + pid * DK + r).to(tl.float32)
        v = tl.load(V_ptr + pid * DV + c).to(tl.float32)
        beta = tl.load(BETA_ptr + pid).to(tl.float32)
        err = v - tl.sum(k[:, None] * S, 0)                        # v - k^T S
        S = S + beta * k[:, None] * err[None, :]
        tl.store(O_ptr + pid * DV + c, tl.sum(q[:, None] * S, 0))
        if SCALED:
            amax = tl.max(tl.abs(S), 1)
            scale = tl.where(amax > 0, amax / 16384.0, 1.0)
            tl.store(SC_ptr + pid * DK + r, scale)
            tl.store(S_ptr + offs, (S / scale[:, None]).to(tl.float16))
        else:
            tl.store(S_ptr + offs, S)


def step(S, scale, q, k, v, lam, beta, reset):
    """One token for every sequence and head, updating the cached state in place.

    S [B, H, dk, dv] (fp16 with scale [B, H, dk, 1] fp32, or fp32 with scale None), contiguous; q, k [B, H, dk]
    (L2-normalized), v [B, H, dv], lam [B, H, dk] (capped), beta [B, H], reset [B] bool (True: a document starts at this
    token). Returns o [B, H, dv] fp32."""
    B, H, dk, dv = S.shape
    if not S.is_contiguous() or (scale is not None and not scale.is_contiguous()):
        raise ValueError("kda_decode.step updates the cached state in place: it must be contiguous")
    f32 = lambda t: t.float().contiguous()
    o = torch.empty(B, H, dv, device=S.device, dtype=torch.float32)
    _kda_step[(B * H,)](S, scale if scale is not None else S, f32(q), f32(k), f32(v), f32(lam), f32(beta),
                        reset.to(torch.int32).contiguous(), o, H, DK=dk, DV=dv, SCALED=scale is not None,
                        num_warps=8)
    return o
