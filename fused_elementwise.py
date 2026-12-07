"""Fused elementwise Triton kernels for the training forward and backward (2026-12-07): the chains of small PyTorch
ops around the matmuls and the recurrence, each one read of its inputs and one write of its outputs instead of 5-20
passes over a tensor that is far bigger than the GPU's cache. Measured on the V100s (docs/training.md): the step is
bound by memory traffic of these ops, not by arithmetic.

    norm      RMSNorm of the fp32 residual stream (and of any fp32 / fp16 input): normalise in fp32, round, scale,   (norms.py)
              round again, exactly the eager order of roundings. `add_rms_norm` folds the residual add in front of the
              layer's second norm (x + mixer output -> the new residual and its norm in one pass; the backward adds the
              two gradients that reach the residual in the same kernel).
    act       the centred dSiLU of the FFN's middle layer, one pass each way.                                  (activations.py)
    headnorm  KDA's tail: head-wise RMS norm of the recurrence output * gain * sigmoid(head gate), cast to    (kda.py)
              the o_proj's dtype, [B, T, H, dk] fp32 in, [B, T, H * dk] fp16 out.
    qkrope    QK-norm + partial RoPE + the [B, T, H, D] -> [B, H, T, D] layout change, for the queries and        (attention.py,
              keys of the windowed attention layers and the queries of CSA / HCA.                                  compressed.py)
    hash      the Engram n-gram hashes of every order and head in one launch (bit-identical to the eager integer  (engram.py)
              arithmetic) instead of ~150 tiny kernels at the start of the forward.

Numerics: the same roundings as the eager code where the eager code rounds (the normalised vector is rounded to the
weight's dtype before the scale, the scaled one before RoPE), fp32 everywhere else; the backward keeps fp32 where the
eager autograd rounds an intermediate gradient to fp16, so the fused gradients are, if anything, closer to the fp64
reference than the eager ones (tests/test_fused_elementwise.py measures both against it). Parameter gradients are summed
from per-program fp32 partials.

Every fused path is a `torch.library` custom op with a fake implementation, like Liger's in kernels.py: torch.compile
sees one opaque node and the model's eager PyTorch path is untouched (CPU, a cache, padding, other dtypes and shapes the
kernels do not take all fall back to it).

Switch: BUDGIE2_FUSED_ELEMENTWISE = "1" (default: all on for CUDA), "0" (all off: the eager path everywhere), or a comma
list of the names above (BUDGIE2_FUSED_ELEMENTWISE=norm,act). `configure(norm=False, ...)` does the same at run time.
The first use on each device compiles and runs every enabled kernel on a tiny case against the eager reference (forward
and backward); one that raises or disagrees is switched off, with a warning, and its call sites keep the eager path.
`prepare(device)` does that up front (the trainer calls it before step 0; torch.compile never triggers it).
"""

import os
import threading
import warnings

import torch

try:
    import triton
    import triton.language as tl
    TRITON_ERROR = None
except Exception as e:                       # no Triton: the eager path
    TRITON_ERROR = f"{type(e).__name__}: {e}"

NAMES = ("norm", "act", "headnorm", "qkrope", "hash")


def _parse(text):
    text = (text or "1").strip().lower()
    if text in ("1", "on", "all", "true"):
        return {n: True for n in NAMES}
    if text in ("0", "off", "none", "false", ""):
        return {n: False for n in NAMES}
    wanted = {t.strip() for t in text.split(",") if t.strip()}
    unknown = wanted - set(NAMES)
    if unknown:
        raise ValueError(f"BUDGIE2_FUSED_ELEMENTWISE: unknown {sorted(unknown)}; expected 0, 1 or a list of {NAMES}")
    return {n: n in wanted for n in NAMES}


FLAGS = _parse(os.environ.get("BUDGIE2_FUSED_ELEMENTWISE", "1"))
_STATUS = {}                                 # (device, name) -> None (works) or why not
PATHS = {}                                   # calls per fused op (counted when traced under torch.compile): the trainer logs it
_DT = {}
if TRITON_ERROR is None:
    _DT = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}
FLOATS = (torch.float16, torch.bfloat16, torch.float32)


def configure(**switches):
    """Switch fused ops on or off by name (norm, act, headnorm, qkrope, hash). Returns the enabled names."""
    for key, on in switches.items():
        if key not in FLAGS:
            raise ValueError(f"unknown fused op {key!r}; expected one of {NAMES}")
        FLAGS[key] = bool(on)
    return active()


def active():
    return [n for n in NAMES if FLAGS[n]]


def prepare(device):
    """Compile and self-test every enabled op on `device` now; returns {name: "ok" | why not}."""
    device = torch.device(device)
    return {n: (_status(n, device) or "ok") for n in active() if device.type == "cuda"}


def use(name, x):
    """Whether fused op `name` handles tensor x: switched on, CUDA, Triton importable, and the op passed its self-test
    on x's device (run once, in a thread of its own, the first time; never while torch.compile is tracing or a CUDA graph
    is being captured: those calls keep the eager path until a call outside them has run the test)."""
    if not FLAGS[name] or TRITON_ERROR is not None or not x.is_cuda:
        return False
    key = (_device_key(x.device), name)
    if key not in _STATUS:
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return False                        # no self-test (kernel launches in another thread) inside a trace or a graph capture
        _status(name, x.device)
    return _STATUS[key] is None


def _device_key(device):
    device = torch.device(device)
    return f"cuda:{device.index if device.index is not None else torch.cuda.current_device()}"


def _status(name, device):
    key = (_device_key(device), name)
    if key not in _STATUS:
        from .compressed_kernels import _isolated      # the thread that keeps the test out of checkpoint hooks
        try:
            _isolated(_SELF_TESTS[name], device)
            _STATUS[key] = None
        except Exception as e:                           # compile errors, unsupported GPU, out of resources, a wrong answer
            _STATUS[key] = f"{type(e).__name__}: {e}"
            warnings.warn(f"budgie2: fused {name} kernel unusable on {device} ({_STATUS[key]}); using the eager PyTorch path")
    return _STATUS[key]


def _count(name):
    PATHS[name] = PATHS.get(name, 0) + 1


def _block(d):
    return max(triton.next_power_of_2(d), 16)


def _warps(block):
    return 1 if block <= 128 else 2 if block <= 512 else 4 if block <= 1024 else 8


# =========================================================================== RMSNorm (+ residual add)

if TRITON_ERROR is None:
    @triton.jit
    def _norm_fwd(X, A, W, S, Y, R, D, eps, HAS_ADD: tl.constexpr, S_DT: tl.constexpr, Y_DT: tl.constexpr,
                  BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        m = cols < D
        off = row * D + cols
        x = tl.load(X + off, mask=m, other=0.).to(tl.float32)
        if HAS_ADD:
            x = (x + tl.load(A + off, mask=m, other=0.).to(tl.float32)).to(S_DT).to(tl.float32)   # the new residual, as stored
            tl.store(S + off, x.to(S_DT), mask=m)
        r = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        xh = (x * r).to(Y_DT).to(tl.float32)                       # eager: x.to(weight.dtype)
        w = tl.load(W + cols, mask=m, other=0.).to(tl.float32)
        tl.store(Y + off, (w * xh).to(Y_DT), mask=m)
        tl.store(R + row, r)

    @triton.jit
    def _norm_bwd(X, W, R, DY, DS, DX, DWp, N, D, ROWS: tl.constexpr, HAS_DS: tl.constexpr, X_DT: tl.constexpr,
                  Y_DT: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        m = cols < D
        w = tl.load(W + cols, mask=m, other=0.).to(tl.float32)
        dw = tl.zeros([BLOCK], tl.float32)
        for i in range(ROWS):
            row = (pid * ROWS + i).to(tl.int64)
            ok = row < N
            mm = m & ok
            off = row * D + cols
            x = tl.load(X + off, mask=mm, other=0.).to(tl.float32)
            dy = tl.load(DY + off, mask=mm, other=0.).to(tl.float32)
            r = tl.load(R + row, mask=ok, other=0.)
            xh = x * r
            dxh = dy * w
            dx = r * (dxh - xh * (tl.sum(dxh * xh, 0) / D))
            if HAS_DS:
                dx += tl.load(DS + off, mask=mm, other=0.).to(tl.float32)
            tl.store(DX + off, dx.to(X_DT), mask=mm)
            dw += dy * xh.to(Y_DT).to(tl.float32)                  # the eager weight gradient uses the rounded normalised x
        tl.store(DWp + pid * D + cols, dw, mask=m)


def _norm_forward(x, a, w, eps):
    D = x.shape[-1]
    x2 = x.reshape(-1, D).contiguous()
    N = x2.shape[0]
    y = torch.empty(N, D, dtype=w.dtype, device=x.device)
    r = torch.empty(N, dtype=torch.float32, device=x.device)
    block = _block(D)
    if a is None:
        _norm_fwd[(N,)](x2, x2, w, x2, y, r, D, eps, HAS_ADD=False, S_DT=_DT[x.dtype], Y_DT=_DT[w.dtype], BLOCK=block,
                        num_warps=_warps(block))
        return None, y.view(x.shape), r
    a2 = a.reshape(-1, D).contiguous()
    s = torch.empty(N, D, dtype=torch.promote_types(x.dtype, a.dtype), device=x.device)
    _norm_fwd[(N,)](x2, a2, w, s, y, r, D, eps, HAS_ADD=True, S_DT=_DT[s.dtype], Y_DT=_DT[w.dtype], BLOCK=block,
                    num_warps=_warps(block))
    return s.view(x.shape), y.view(x.shape), r


def _norm_backward(dy, ds, s, w, r):
    D = s.shape[-1]
    s2, dy2 = s.reshape(-1, D).contiguous(), dy.reshape(-1, D).contiguous()
    N = s2.shape[0]
    rows = max(16, triton.cdiv(N, 1024))                           # at most ~1024 partial weight gradients
    nb = triton.cdiv(N, rows)
    dx = torch.empty_like(s2)
    dwp = torch.empty(nb, D, dtype=torch.float32, device=s.device)
    block = _block(D)
    ds2 = ds.reshape(-1, D).contiguous() if ds is not None else s2
    _norm_bwd[(nb,)](s2, w, r, dy2, ds2, dx, dwp, N, D, ROWS=rows, HAS_DS=ds is not None, X_DT=_DT[s.dtype],
                     Y_DT=_DT[w.dtype], BLOCK=block, num_warps=_warps(block))
    return dx.view(s.shape), dwp.sum(0).to(w.dtype)


if TRITON_ERROR is None:
    @torch.library.custom_op("budgie2::fused_rms_norm", mutates_args=())
    def _fused_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """x [..., d] -> (x / rms(x) * w in w's dtype, the fp32 inverse rms of every row)."""
        _, y, r = _norm_forward(x, None, w, eps)
        return y, r

    @_fused_rms_norm.register_fake
    def _(x, w, eps):
        return torch.empty(x.shape, dtype=w.dtype, device=x.device), x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32)

    @torch.library.custom_op("budgie2::fused_rms_norm_backward", mutates_args=())
    def _fused_rms_norm_backward(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _norm_backward(dy, None, x, w, r)

    @_fused_rms_norm_backward.register_fake
    def _(dy, x, w, r):
        return torch.empty(x.shape, dtype=x.dtype, device=x.device), torch.empty_like(w)

    def _norm_setup(ctx, inputs, output):
        x, w, _ = inputs
        ctx.save_for_backward(x, w, output[1])

    def _norm_autograd(ctx, dy, _dr):
        x, w, r = ctx.saved_tensors
        dx, dw = _fused_rms_norm_backward(dy, x, w, r)
        return dx, dw, None

    _fused_rms_norm.register_autograd(_norm_autograd, setup_context=_norm_setup)

    @torch.library.custom_op("budgie2::fused_add_rms_norm", mutates_args=())
    def _fused_add_rms_norm(x: torch.Tensor, a: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(s = x + a, s / rms(s) * w in w's dtype, the fp32 inverse rms of every row of s)."""
        return _norm_forward(x, a, w, eps)

    @_fused_add_rms_norm.register_fake
    def _(x, a, w, eps):
        return (torch.empty(x.shape, dtype=torch.promote_types(x.dtype, a.dtype), device=x.device),
                torch.empty(x.shape, dtype=w.dtype, device=x.device),
                x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32))

    @torch.library.custom_op("budgie2::fused_add_rms_norm_backward", mutates_args=())
    def _fused_add_rms_norm_backward(ds: torch.Tensor, dy: torch.Tensor, s: torch.Tensor, w: torch.Tensor,
                                     r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The gradient of s: the norm's backward plus ds, the gradient that reaches s directly (the residual path)."""
        return _norm_backward(dy, ds, s, w, r)

    @_fused_add_rms_norm_backward.register_fake
    def _(ds, dy, s, w, r):
        return torch.empty(s.shape, dtype=s.dtype, device=s.device), torch.empty_like(w)

    def _add_norm_setup(ctx, inputs, output):
        x, a, w, _ = inputs
        ctx.x_dtype, ctx.a_dtype = x.dtype, a.dtype
        ctx.save_for_backward(output[0], w, output[2])

    def _add_norm_autograd(ctx, ds, dy, _dr):
        s, w, r = ctx.saved_tensors
        dxa, dw = _fused_add_rms_norm_backward(ds, dy, s, w, r)       # x and a enter s with weight 1: both get dxa
        return dxa.to(ctx.x_dtype), dxa.to(ctx.a_dtype), dw, None

    _fused_add_rms_norm.register_autograd(_add_norm_autograd, setup_context=_add_norm_setup)


def norm_usable(x, w):
    return use("norm", x) and x.dtype in FLOATS and w.dtype in FLOATS and x.shape[-1] == w.shape[0] and x.numel() > 0


def rms_norm(x, w, eps):
    """x / rms(x) * w: normalised in fp32, rounded to w's dtype, scaled, rounded again (norms.RMSNorm's eager order)."""
    _count("norm")
    return _fused_rms_norm(x, w, eps)[0]


def add_rms_norm(x, a, w, eps):
    """(x + a, rms_norm(x + a, w, eps)) in one pass."""
    _count("add_norm")
    s, y, _ = _fused_add_rms_norm(x, a, w, eps)
    return s, y


# =========================================================================== centred dSiLU

if TRITON_ERROR is None:
    @triton.jit
    def _dsilu_fwd(X, Y, n, Z, DT: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        x = tl.load(X + i, mask=m, other=0.).to(tl.float32) + Z
        s = tl.sigmoid(x)
        tl.store(Y + i, (s * (1. + x * (1. - s))).to(DT), mask=m)

    @triton.jit
    def _dsilu_bwd(X, DY, DX, n, Z, DT: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        x = tl.load(X + i, mask=m, other=0.).to(tl.float32) + Z
        dy = tl.load(DY + i, mask=m, other=0.).to(tl.float32)
        s = tl.sigmoid(x)
        tl.store(DX + i, (dy * (s * (1. - s) * (2. + x * (1. - 2. * s)))).to(DT), mask=m)

    @torch.library.custom_op("budgie2::fused_dsilu", mutates_args=())
    def _fused_dsilu(x: torch.Tensor, shift: float) -> torch.Tensor:
        """dSiLU(x + shift) in x's dtype (fp32 maths)."""
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        _dsilu_fwd[(triton.cdiv(n, 2048),)](x, y, n, shift, DT=_DT[x.dtype], BLOCK=2048, num_warps=8)
        return y

    @_fused_dsilu.register_fake
    def _(x, shift):
        return torch.empty_like(x)

    @torch.library.custom_op("budgie2::fused_dsilu_backward", mutates_args=())
    def _fused_dsilu_backward(dy: torch.Tensor, x: torch.Tensor, shift: float) -> torch.Tensor:
        x, dy = x.contiguous(), dy.contiguous()
        dx = torch.empty_like(x)
        n = x.numel()
        _dsilu_bwd[(triton.cdiv(n, 2048),)](x, dy, dx, n, shift, DT=_DT[x.dtype], BLOCK=2048, num_warps=8)
        return dx

    @_fused_dsilu_backward.register_fake
    def _(dy, x, shift):
        return torch.empty_like(x)

    def _dsilu_setup(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])
        ctx.shift = inputs[1]

    def _dsilu_autograd(ctx, dy):
        x, = ctx.saved_tensors
        return _fused_dsilu_backward(dy, x, ctx.shift), None

    _fused_dsilu.register_autograd(_dsilu_autograd, setup_context=_dsilu_setup)


def act_usable(x):
    return use("act", x) and x.dtype in FLOATS and x.numel() > 0


def dsilu_centered(x, zero):
    """activations.dsilu_centered(x): dSiLU(x + zero) with zero = DSILU_ZERO, in one pass each way."""
    _count("act")
    return _fused_dsilu(x, zero)


# =========================================================================== KDA tail: head norm * gain * sigmoid(gate)

if TRITON_ERROR is None:
    @triton.jit
    def _head_fwd(O, GAIN, GATE, Y, R, N, H, eps, DK: tl.constexpr, HB: tl.constexpr, Y_DT: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, HB)[:, None]
        c = tl.arange(0, DK)[None, :]
        m = h < H
        o = tl.load(O + t * H * DK + h * DK + c, mask=m, other=0.)
        r = tl.rsqrt(tl.sum(o * o, 1) / DK + eps)                                   # [HB]
        gain = tl.load(GAIN + h * DK + c, mask=m, other=0.).to(tl.float32)
        hh = tl.arange(0, HB)
        sg = tl.sigmoid(tl.load(GATE + t * H + hh, mask=hh < H, other=0.).to(tl.float32))
        tl.store(Y + t * H * DK + h * DK + c, (o * r[:, None] * gain * sg[:, None]).to(Y_DT), mask=m)
        tl.store(R + t * H + hh, r, mask=hh < H)

    @triton.jit
    def _head_bwd(O, GAIN, GATE, R, DY, DO, DG, DGAINp, N, H, DK: tl.constexpr, HB: tl.constexpr, TPP: tl.constexpr):
        pid = tl.program_id(0)
        h = tl.arange(0, HB)[:, None]
        c = tl.arange(0, DK)[None, :]
        hh = tl.arange(0, HB)
        m = h < H
        gain = tl.load(GAIN + h * DK + c, mask=m, other=0.).to(tl.float32)
        dgain = tl.zeros([HB, DK], tl.float32)
        for i in range(TPP):
            t = (pid * TPP + i).to(tl.int64)
            ok = t < N
            mm = m & ok
            mh = (hh < H) & ok
            o = tl.load(O + t * H * DK + h * DK + c, mask=mm, other=0.)
            dy = tl.load(DY + t * H * DK + h * DK + c, mask=mm, other=0.).to(tl.float32)
            r = tl.load(R + t * H + hh, mask=mh, other=0.)
            sg = tl.sigmoid(tl.load(GATE + t * H + hh, mask=mh, other=0.).to(tl.float32))
            n = o * r[:, None]
            z = n * gain
            dz = dy * sg[:, None]
            tl.store(DG + t * H + hh, tl.sum(dy * z, 1) * sg * (1. - sg), mask=mh)
            dn = dz * gain
            dgain += dz * n
            tl.store(DO + t * H * DK + h * DK + c, r[:, None] * (dn - n * (tl.sum(dn * n, 1) / DK)[:, None]), mask=mm)
        tl.store(DGAINp + pid * H * DK + h * DK + c, dgain, mask=m)

    @torch.library.custom_op("budgie2::fused_head_norm_gate", mutates_args=())
    def _fused_head_norm_gate(o: torch.Tensor, gain: torch.Tensor, gate: torch.Tensor, eps: float,
                              out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """o [B, T, H, dk] fp32, gain [H, dk], gate [B, T, H] (pre-sigmoid) -> (y [B, T, H * dk] in out_dtype, the fp32
        inverse rms of every (token, head))."""
        B, T, H, DK = o.shape
        o, gate = o.contiguous(), gate.contiguous()
        y = torch.empty(B, T, H * DK, dtype=out_dtype, device=o.device)
        r = torch.empty(B * T, H, dtype=torch.float32, device=o.device)
        _head_fwd[(B * T,)](o, gain, gate, y, r, B * T, H, eps, DK=DK, HB=triton.next_power_of_2(H),
                            Y_DT=_DT[out_dtype], num_warps=8)
        return y, r

    @_fused_head_norm_gate.register_fake
    def _(o, gain, gate, eps, out_dtype):
        B, T, H, DK = o.shape
        return torch.empty(B, T, H * DK, dtype=out_dtype, device=o.device), o.new_empty(B * T, H, dtype=torch.float32)

    @torch.library.custom_op("budgie2::fused_head_norm_gate_backward", mutates_args=())
    def _fused_head_norm_gate_backward(dy: torch.Tensor, o: torch.Tensor, gain: torch.Tensor, gate: torch.Tensor,
                                       r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, DK = o.shape
        N, TPP = B * T, 16
        nb = triton.cdiv(N, TPP)
        do = torch.empty_like(o)
        dg = torch.empty(N, H, dtype=torch.float32, device=o.device)
        dgp = torch.empty(nb, H, DK, dtype=torch.float32, device=o.device)
        _head_bwd[(nb,)](o, gain, gate, r, dy.contiguous(), do, dg, dgp, N, H, DK=DK, HB=triton.next_power_of_2(H),
                         TPP=TPP, num_warps=8)
        return do, dgp.sum(0).to(gain.dtype), dg.view(B, T, H).to(gate.dtype)

    @_fused_head_norm_gate_backward.register_fake
    def _(dy, o, gain, gate, r):
        return torch.empty_like(o), torch.empty_like(gain), torch.empty_like(gate)

    def _head_setup(ctx, inputs, output):
        o, gain, gate, _, _ = inputs
        ctx.save_for_backward(o.contiguous() if not o.is_contiguous() else o, gain, gate.contiguous(), output[1])

    def _head_autograd(ctx, dy, _dr):
        o, gain, gate, r = ctx.saved_tensors
        do, dgain, dgate = _fused_head_norm_gate_backward(dy, o, gain, gate, r)
        return do, dgain, dgate, None, None

    _fused_head_norm_gate.register_autograd(_head_autograd, setup_context=_head_setup)


def headnorm_usable(o, gain, gate, out_dtype):
    H, DK = o.shape[-2:]
    return (use("headnorm", o) and o.dtype == torch.float32 and o.dim() == 4 and gain.dtype in FLOATS
            and gate.dtype in FLOATS and gate.shape == o.shape[:3] and tuple(gain.shape) == (H, DK)
            and out_dtype in (torch.float16, torch.bfloat16, torch.float32) and DK == triton.next_power_of_2(DK)
            and DK <= 256 and H <= 64 and o.numel() > 0)


def head_norm_gate(o, gain, gate, eps, out_dtype):
    """y = o * rsqrt(mean(o^2 over dk) + eps) * gain * sigmoid(gate), flattened to [B, T, H * dk] in out_dtype."""
    _count("headnorm")
    return _fused_head_norm_gate(o, gain, gate, eps, out_dtype)[0]


# =========================================================================== QK-norm + partial RoPE + layout

if TRITON_ERROR is None:
    @triton.jit
    def _qk_fwd(X, W, COS, SIN, Y, NROWS, T, H, scs_b, eps, D: tl.constexpr, R: tl.constexpr, HB: tl.constexpr,
                TPP: tl.constexpr, DT: tl.constexpr):
        pid = tl.program_id(0)
        h = tl.arange(0, HB)[:, None]
        c = tl.arange(0, D)[None, :]
        hm = h < H
        w = tl.load(W + c).to(tl.float32)
        base: tl.constexpr = D - R
        rot = c >= base
        j = c - base
        half: tl.constexpr = R // 2
        pj = tl.where(j < half, c + half, c - half)               # the partner channel of rotate_half
        sgn = tl.where(j < half, -1.0, 1.0)
        wp = tl.load(W + pj).to(tl.float32)
        for i in range(TPP):
            row = (pid * TPP + i).to(tl.int64)                     # = b * T + t
            ok = row < NROWS
            b = row // T
            t = row % T
            mm = hm & ok
            x = tl.load(X + row * H * D + h * D + c, mask=mm, other=0.).to(tl.float32)
            xp = tl.load(X + row * H * D + h * D + pj, mask=mm, other=0.).to(tl.float32)
            r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)[:, None]
            n = (w * (x * r).to(DT).to(tl.float32)).to(DT).to(tl.float32)
            npart = (wp * (xp * r).to(DT).to(tl.float32)).to(DT).to(tl.float32)
            cs = tl.load(COS + b * scs_b + t * R + j, mask=rot & ok, other=1.)
            sn = tl.load(SIN + b * scs_b + t * R + j, mask=rot & ok, other=0.)
            y = tl.where(rot, n * cs + sgn * npart * sn, n)
            tl.store(Y + ((b * H + h) * T + t) * D + c, y.to(DT), mask=mm)

    @triton.jit
    def _qk_bwd(X, W, COS, SIN, DY, DX, DWp, NROWS, T, H, scs_b, eps, D: tl.constexpr, R: tl.constexpr, HB: tl.constexpr,
                TPP: tl.constexpr, DT: tl.constexpr):
        pid = tl.program_id(0)
        h = tl.arange(0, HB)[:, None]
        c = tl.arange(0, D)[None, :]
        hm = h < H
        w = tl.load(W + c).to(tl.float32)
        base: tl.constexpr = D - R
        rot = c >= base
        j = c - base
        half: tl.constexpr = R // 2
        pj = tl.where(j < half, c + half, c - half)
        sgn_p = tl.where(j < half, 1.0, -1.0)
        dw = tl.zeros([HB, D], tl.float32)
        for i in range(TPP):
            row = (pid * TPP + i).to(tl.int64)
            ok = row < NROWS
            b = row // T
            t = row % T
            mm = hm & ok
            x = tl.load(X + row * H * D + h * D + c, mask=mm, other=0.).to(tl.float32)
            r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)[:, None]
            n = (x * r).to(DT).to(tl.float32)                      # normalised, before the gain
            dyo = tl.load(DY + ((b * H + h) * T + t) * D + c, mask=mm, other=0.).to(tl.float32)
            dyp = tl.load(DY + ((b * H + h) * T + t) * D + pj, mask=mm, other=0.).to(tl.float32)
            cs = tl.load(COS + b * scs_b + t * R + j, mask=rot & ok, other=1.)
            snp = tl.load(SIN + b * scs_b + t * R + (pj - base), mask=rot & ok, other=0.)
            dn = tl.where(rot, dyo * cs + sgn_p * dyp * snp, dyo)  # the gradient of (gain * n)
            dw += dn * n
            dn16 = dn * w
            dx = r * (dn16 - n * (tl.sum(dn16 * n, 1) / D)[:, None])
            tl.store(DX + row * H * D + h * D + c, dx.to(DT), mask=mm)
        tl.store(DWp + pid * D + c, tl.sum(dw, 0)[None, :])

    def _tables(cos, sin, B):
        """cos, sin as a contiguous [Bc, T, R] and the batch stride (0 when one table serves every row). A table
        expanded over the batch (stride 0, compressed.py's _tables) is used as the single one it is."""
        if cos.shape[0] != 1 and cos.stride(0) == 0 and sin.stride(0) == 0:
            cos, sin = cos[:1], sin[:1]
        cos, sin = cos.float().contiguous(), sin.float().contiguous()
        return cos, sin, (0 if cos.shape[0] == 1 else cos.shape[1] * cos.shape[2])

    @torch.library.custom_op("budgie2::fused_qk_norm_rope", mutates_args=())
    def _fused_qk_norm_rope(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                            eps: float) -> torch.Tensor:
        """x [B, T, H, D] (the projection's output) -> QKNorm, then partial RoPE on the last cos.shape[-1] dims, as
        [B, H, T, D] in x's dtype. cos, sin [B or 1, T, R] fp32."""
        B, T, H, D = x.shape
        R = cos.shape[-1]
        x = x.contiguous()
        cos, sin, scs_b = _tables(cos, sin, B)
        y = torch.empty(B, H, T, D, dtype=x.dtype, device=x.device)
        n, TPP = B * T, 4
        _qk_fwd[(triton.cdiv(n, TPP),)](x, w, cos, sin, y, n, T, H, scs_b, eps, D=D, R=R, HB=triton.next_power_of_2(H),
                                        TPP=TPP, DT=_DT[x.dtype], num_warps=4)
        return y

    @_fused_qk_norm_rope.register_fake
    def _(x, w, cos, sin, eps):
        B, T, H, D = x.shape
        return torch.empty(B, H, T, D, dtype=x.dtype, device=x.device)

    @torch.library.custom_op("budgie2::fused_qk_norm_rope_backward", mutates_args=())
    def _fused_qk_norm_rope_backward(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor,
                                     sin: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D = x.shape
        R = cos.shape[-1]
        cos, sin, scs_b = _tables(cos, sin, B)
        n, TPP = B * T, 16
        nb = triton.cdiv(n, TPP)
        dx = torch.empty_like(x)
        dwp = torch.empty(nb, D, dtype=torch.float32, device=x.device)
        _qk_bwd[(nb,)](x, w, cos, sin, dy.contiguous(), dx, dwp, n, T, H, scs_b, eps, D=D, R=R,
                       HB=triton.next_power_of_2(H), TPP=TPP, DT=_DT[x.dtype], num_warps=4)
        return dx, dwp.sum(0).to(w.dtype)

    @_fused_qk_norm_rope_backward.register_fake
    def _(dy, x, w, cos, sin, eps):
        return torch.empty_like(x), torch.empty_like(w)

    def _qk_setup(ctx, inputs, output):
        x, w, cos, sin, eps = inputs
        ctx.save_for_backward(x.contiguous(), w, cos, sin)
        ctx.eps = eps

    def _qk_autograd(ctx, dy):
        x, w, cos, sin = ctx.saved_tensors
        dx, dw = _fused_qk_norm_rope_backward(dy, x, w, cos, sin, ctx.eps)
        return dx, dw, None, None, None

    _fused_qk_norm_rope.register_autograd(_qk_autograd, setup_context=_qk_setup)


def qkrope_usable(x, w, rot_dims):
    """x [B, T, H, D] with a QKNorm weight w [D] of x's dtype, and rotary tables on the last `rot_dims` dims (even, 2..D)."""
    if not (use("qkrope", x) and x.dim() == 4 and x.dtype in FLOATS and w.dtype == x.dtype and x.numel() > 0):
        return False
    D = x.shape[-1]
    return (D == triton.next_power_of_2(D) and D <= 256 and tuple(w.shape) == (D,) and 2 <= rot_dims <= D
            and rot_dims % 2 == 0 and x.shape[2] <= 64)


def qk_norm_rope(x, w, cos, sin, eps):
    """RotaryEmbedding.apply_partial(QKNorm(x).transpose(1, 2), cos, sin) for x [B, T, H, D], in one pass each way."""
    _count("qkrope")
    return _fused_qk_norm_rope(x, w, cos, sin, eps)


# =========================================================================== Engram hashes

if TRITON_ERROR is None:
    @triton.jit
    def _hash_kernel(CTX, SP, NS, BASES, OUT, BT, T, KEEP, CTXLEN, HEADS, NORD, ROWS_PER_HEAD, PAD, HAS_SP: tl.constexpr,
                     BLOCK: tl.constexpr):
        """OUT[j, b, t, k] = bucket row of the NS[j]-gram ending at (b, t) under head k's hash (engram.raw_hashes then
        % rows_per_head + k * rows_per_head), in int64 with the eager code's operations in the eager code's order."""
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        j = tl.program_id(1) // HEADS
        k = tl.program_id(1) % HEADS
        m = i < BT
        b = i // T
        t = i % T
        n = tl.load(NS + j)
        base = tl.load(BASES + k)
        h = tl.zeros([BLOCK], tl.int64) + 7919 * n
        sp = tl.zeros([BLOCK], tl.int64) + 1
        if HAS_SP:
            sp = tl.load(SP + i, mask=m, other=1).to(tl.int64)
        for jj in range(n):                                       # current token first, then one further back each time
            tok = tl.load(CTX + b * CTXLEN + KEEP - jj + t, mask=m, other=0)
            if HAS_SP:                                            # history from before the document's start is the pad id
                tok = tl.where((sp > jj) | (jj == 0), tok, PAD)
            h = (h * base + tok + 1) % 2147483647
        h = h ^ (h >> 15)
        h = (h * 0x2C1B3C6D) & 0x7FFFFFFF
        h = h ^ (h >> 12)
        h = (h * 0x297A2D39) & 0x7FFFFFFF
        h = h ^ (h >> 15)
        tl.store(OUT + ((j * BT + i) * HEADS + k), h % ROWS_PER_HEAD + k * ROWS_PER_HEAD, mask=m)


_HASH_CONSTANTS = {}


def _hash_constants(device, orders, bases):
    """(orders, hash multipliers) as device tensors, made once: a host-to-device copy cannot happen in a graph capture."""
    key = (str(device), orders, bases)
    if key not in _HASH_CONSTANTS:
        _HASH_CONSTANTS[key] = (torch.tensor(orders, dtype=torch.int64, device=device),
                                torch.tensor(bases, dtype=torch.int64, device=device))
    return _HASH_CONSTANTS[key]


def engram_bucket_ids(ctx, orders, keep, T, heads, rows_per_head, bases, pad_id, sample_pos=None):
    """The rows of every order at once: [len(orders), B, T, heads] int64, equal to
    engram.EngramMemory.bucket_ids(ctx, n, keep, T, sample_pos) for each n of `orders`. ctx [B, keep + T] int64."""
    _count("hash")
    B = ctx.shape[0]
    dev = ctx.device
    ns, bs = _hash_constants(dev, tuple(orders), tuple(bases[:heads]))
    out = torch.empty(len(orders), B, T, heads, dtype=torch.int64, device=dev)
    ctx = ctx.contiguous()
    sp = sample_pos.contiguous() if sample_pos is not None else ctx
    block = 256
    _hash_kernel[(triton.cdiv(B * T, block), len(orders) * heads)](
        ctx, sp, ns, bs, out, B * T, T, keep, ctx.shape[1], heads, len(orders), rows_per_head, pad_id,
        HAS_SP=sample_pos is not None, BLOCK=block, num_warps=4)
    return out


def hash_usable(ctx, sample_pos, orders, heads):
    return (use("hash", ctx) and ctx.dtype == torch.int64 and ctx.dim() == 2 and ctx.numel() > 0
            and (sample_pos is None or sample_pos.dtype in (torch.int64, torch.int32)) and heads >= 1 and len(orders) >= 1)


# =========================================================================== self tests (run once per device, in a thread)

def _err(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _self_test_norm(device):
    torch.manual_seed(0)
    for xd, wd in ((torch.float32, torch.float16), (torch.float16, torch.float16), (torch.float32, torch.float32)):
        x = (torch.randn(5, 33, 96, device=device, dtype=xd) * 2).requires_grad_()
        a = (torch.randn(5, 33, 96, device=device, dtype=torch.float16) * 0.5).requires_grad_()
        w = (1 + 0.1 * torch.randn(96, device=device)).to(wd).requires_grad_()
        g, gs = torch.randn(5, 33, 96, device=device).to(wd), torch.randn(5, 33, 96, device=device)
        x64, a64, w64 = (t.detach().double().requires_grad_() for t in (x, a, w))
        s64 = x64 + a64
        y64 = w64 * (s64 * torch.rsqrt(s64.pow(2).mean(-1, keepdim=True) + 1e-5))
        (y64 * g.double()).sum().add((s64 * gs.double()).sum()).backward()
        s, y = add_rms_norm(x, a, w, 1e-5)
        (y * g).sum().add((s * gs.to(s.dtype)).sum()).backward()
        for label, got, ref in (("s", s, s64), ("y", y, y64), ("dx", x.grad, x64.grad), ("da", a.grad, a64.grad),
                                ("dw", w.grad, w64.grad)):
            if not _err(got, ref) < 8e-3:
                raise RuntimeError(f"add_rms_norm {label} off (x {xd}, w {wd}): {_err(got, ref):.2e}")
        x2 = x.detach().clone().requires_grad_()
        w2 = w.detach().clone().requires_grad_()
        y2 = rms_norm(x2, w2, 1e-5)
        (y2 * g).sum().backward()
        xs64 = x64.detach().requires_grad_()
        ws64 = w64.detach().requires_grad_()
        yr = ws64 * (xs64 * torch.rsqrt(xs64.pow(2).mean(-1, keepdim=True) + 1e-5))
        (yr * g.double()).sum().backward()
        for label, got, ref in (("y", y2, yr), ("dx", x2.grad, xs64.grad), ("dw", w2.grad, ws64.grad)):
            if not _err(got, ref) < 8e-3:
                raise RuntimeError(f"rms_norm {label} off (x {xd}, w {wd}): {_err(got, ref):.2e}")


def _self_test_act(device):
    from .activations import DSILU_ZERO
    torch.manual_seed(0)
    for dt in (torch.float16, torch.float32):
        x = (torch.randn(7, 129, device=device) * 2).to(dt).requires_grad_()
        x64 = x.detach().double().requires_grad_()
        z = x64 + DSILU_ZERO
        s = torch.sigmoid(z)
        ref = s * (1 + z * (1 - s))
        g = torch.randn(7, 129, device=device).to(dt)
        y = dsilu_centered(x, DSILU_ZERO)
        y.backward(g)
        ref.backward(g.double())
        if not (_err(y, ref) < 2e-3 and _err(x.grad, x64.grad) < 4e-3):
            raise RuntimeError(f"dsilu off ({dt}): y {_err(y, ref):.2e} dx {_err(x.grad, x64.grad):.2e}")


def _self_test_headnorm(device):
    torch.manual_seed(0)
    B, T, H, DK = 2, 19, 6, 64
    o = torch.randn(B, T, H, DK, device=device).requires_grad_()
    gain = (1 + 0.2 * torch.randn(H, DK, device=device)).half().requires_grad_()
    gate = torch.randn(B, T, H, device=device).half().requires_grad_()
    g = torch.randn(B, T, H * DK, device=device).half()
    y = head_norm_gate(o, gain, gate, 1e-5, torch.float16)
    y.backward(g)
    o64, gain64, gate64 = (t.detach().double().requires_grad_() for t in (o, gain, gate))
    ref = (o64 * torch.rsqrt(o64.pow(2).mean(-1, keepdim=True) + 1e-5) * gain64 * torch.sigmoid(gate64)[..., None]).reshape(B, T, -1)
    ref.backward(g.double())
    for label, got, want in (("y", y, ref), ("do", o.grad, o64.grad), ("dgain", gain.grad, gain64.grad), ("dgate", gate.grad, gate64.grad)):
        if not _err(got, want) < 4e-3:
            raise RuntimeError(f"head_norm_gate {label} off: {_err(got, want):.2e}")


def _qk_reference64(x, w, cos, sin, eps):
    """QKNorm + partial RoPE + transpose in fp64 (no intermediate rounding): [B, H, T, D]."""
    n = (w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))).transpose(1, 2)
    D, R = n.shape[-1], cos.shape[-1]
    head, tail = n[..., :D - R], n[..., D - R:]
    rotated = torch.cat((-tail[..., R // 2:], tail[..., :R // 2]), -1)
    return torch.cat([head, tail * cos[:, None] + rotated * sin[:, None]], -1)


def _self_test_qkrope(device):
    from .rotary import RotaryEmbedding
    torch.manual_seed(0)
    for D, R, H, per_batch in ((64, 64, 3, False), (128, 32, 5, True)):
        B, T = 2, 21
        pos = torch.arange(T, device=device)[None].expand(B, -1) if per_batch else torch.arange(T, device=device)[None]
        cos, sin = RotaryEmbedding(R, 10000.0)(pos)
        x = torch.randn(B, T, H, D, device=device).half().requires_grad_()
        w = (1 + 0.1 * torch.randn(D, device=device)).half().requires_grad_()
        g = torch.randn(B, H, T, D, device=device).half()
        y = qk_norm_rope(x, w, cos, sin, 1e-5)
        y.backward(g)
        x64, w64 = x.detach().double().requires_grad_(), w.detach().double().requires_grad_()
        ref = _qk_reference64(x64, w64, cos.double(), sin.double(), 1e-5)
        ref.backward(g.double())
        for label, got, want in (("y", y, ref), ("dx", x.grad, x64.grad), ("dw", w.grad, w64.grad)):
            if not _err(got, want) < 4e-3:
                raise RuntimeError(f"qk_norm_rope {label} off (D={D}, R={R}): {_err(got, want):.2e}")


def _self_test_hash(device):
    from .configuration_budgie2 import NGRAM_HASH_BASES
    torch.manual_seed(0)
    B, T, orders, heads, keep, rph = 3, 37, (2, 3, 4), 4, 3, 1000
    ids = torch.randint(0, 140000, (B, T), device=device)
    ctx = torch.cat([ids.new_full((B, keep), 0), ids], 1)
    sp = torch.ones(B, T, dtype=torch.int64, device=device)
    sp[:, 1:] = sp[:, :-1].cumsum(1).clamp(max=5) + 1
    sp[:, 17] = 1
    for sample_pos in (None, sp):
        got = engram_bucket_ids(ctx, orders, keep, T, heads, rph, NGRAM_HASH_BASES, 0, sample_pos)
        for j, n in enumerate(orders):
            want = _reference_bucket_ids(ctx, n, keep, T, heads, rph, NGRAM_HASH_BASES, 0, sample_pos)
            if not torch.equal(got[j], want):
                raise RuntimeError(f"engram hash differs from the eager arithmetic (order {n})")


def _reference_bucket_ids(ctx, n, keep, T, heads, rows_per_head, bases, pad_id, sample_pos=None):
    """engram.EngramMemory.bucket_ids without the module (the same integer arithmetic)."""
    from .engram import _mix
    back = [ctx[:, keep - j: keep - j + T] for j in range(n)]
    if sample_pos is not None:
        back = [b if j == 0 else torch.where(sample_pos > j, b, pad_id) for j, b in enumerate(back)]
    out = []
    for k, base in enumerate(bases[:heads]):
        h = torch.full_like(ctx[:, keep:], 7919 * n)
        for b in back:
            h = (h * base + b + 1) % 2147483647
        out.append(_mix(h) % rows_per_head + k * rows_per_head)
    return torch.stack(out, -1)


_SELF_TESTS = {"norm": _self_test_norm, "act": _self_test_act, "headnorm": _self_test_headnorm,
               "qkrope": _self_test_qkrope, "hash": _self_test_hash}
