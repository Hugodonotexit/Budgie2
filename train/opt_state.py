"""Formats of the optimizer's state buffers (optim.py, fused_optim.py), their reference codecs, and conversion between them.

A state buffer is a dict of tensors; its key set says which format it is (`Stored.kind`):

    f32   {"v": fp32 [shape]}                                  plain
    f16t  {"v": fp16 [shape], "s": fp32 scalar}                fp16 with one fp32 scale per tensor (the largest entry
                                                                maps to 2^14); the legacy `float16` format
    f16r  {"v": fp16 [shape], "r": fp32 [shape[0]]}            the same with one scale per dim-0 row
    q8    {"q": int8 [numel], "a": fp32 [ceil(numel / B)],     8 bits per element, blocks of B consecutive elements of
           "b": int32 scalar = B}                               the flattened tensor with one fp32 absmax each

q8 is sqrt-companded: a code k in [-127, 127] stands for sign(k) a (|k| / 127)^2, a = the block's largest |x|, so the
levels are dense near zero where most of a momentum matrix's entries sit. Writing is stochastic rounding in the VALUE
domain (between the two neighbouring levels, with probability proportional to closeness: unbiased), so a small change of
a momentum entry is not lost to rounding on average; a conversion on load rounds to nearest (draw-free). A block whose
absmax is at most 1e-30 stores a = 0 and zero codes. Bytes per element 1 + 4 / B (B = 64: 1.0625; fp16 + scale: 2).
The reference functions here are the twins of fused_optim's kernels: the same operations in the same order (every
operation correctly rounded, no multiply-add contraction), so the kernels equal them bit for bit given the same draws.

AdamW `float16_row` (f16r): the same fp16 storage with a scale per dim-0 row, for tensors with at least two dimensions and
rows of at most ROW_MAX_COLS entries (the rest stays f32). Per-tensor scales flush the rare rows of an embedding table
(docs/training.md); a row scale cannot. A row whose largest |x| is at most ROW_FLOOR stores zeros.

Not offered: AdamW int8 (every variant measured misses the gate, docs/training.md), fp8 (the V100 has none).
"""

import math

import torch
import torch.nn.functional as F

MUON_DTYPES = ("float16", "float32", "int8")
ADAM_DTYPES = ("float32", "float16", "float16_row")
Q8_BLOCKS = (32, 64, 128)
Q8_FLOOR = 1e-30                 # a block whose largest |x| is at most this stores zeros
ROW_FLOOR = 1e-30                # f16r: a row whose largest |x| is at most this stores zeros (scale 1). Real checkpoints hold
#                                  AdamW rows decayed to ~1e-44, where amax / 2^14 underflows to 0 and x / 0 is NaN
ROW_MAX_COLS = 8192              # f16r: rows wider than this stay fp32 (the fused kernel holds a row in registers)
ROW_BETA_FLOOR = 2.0 ** -9       # f16r needs 1 - beta >= this: round-to-nearest state would stall a slower average
F16_SCALE_TARGET = 16384.0       # f16t / f16r: the largest entry of a tensor / row maps to 2^14
ADAM_INT8_WHY = ("AdamW state is not offered as int8: every variant measured misses the gate (best relative L2 error of "
                 "the update 1.6e-2 against 1e-3, at least 1% of the elements more than 10% off; a scale shared across "
                 "embedding rows flushes the rare rows); use float16_row")


def check_formats(muon_dtype, muon_block, adam_dtype, adam_betas):
    """Raise ValueError for a state format this module does not implement (TrainConfig.__post_init__, Optimizer)."""
    if muon_dtype not in MUON_DTYPES:
        raise ValueError(f"muon_state_dtype {muon_dtype!r}: one of {MUON_DTYPES}")
    if muon_block not in Q8_BLOCKS:
        raise ValueError(f"muon_state_block {muon_block!r}: one of {Q8_BLOCKS}")
    if adam_dtype == "int8":
        raise ValueError(ADAM_INT8_WHY)
    if adam_dtype not in ADAM_DTYPES:
        raise ValueError(f"adam_state_dtype {adam_dtype!r}: one of {ADAM_DTYPES}")
    if adam_dtype == "float16_row" and any(1 - b < ROW_BETA_FLOOR for b in adam_betas):
        raise ValueError(f"adam_state_dtype float16_row needs 1 - beta >= 2^-9 for both betas (got {tuple(adam_betas)}): the "
                         "state is rounded to nearest, which would stall a slower average")


def _div(x, c):
    """x / c as a true, correctly rounded fp32 division (the kernels' div_rn). The divisor is a tensor on x's device:
    torch's CUDA kernel computes `tensor / python_number` as a multiplication by the reciprocal."""
    return x / x.new_full((), c)


def _level(k):
    """The q8 level of code magnitude k (fp32 integers): (k / 127)^2, the kernel's operations."""
    t = _div(k, 127.0)
    return t * t


def q8_blocks(numel, block):
    return -(-numel // block)


def q8_get(buf):
    """fp32 flat [numel] decoded from a q8 buffer."""
    q, a, block = buf["q"], buf["a"], int(buf["b"])
    n = q.numel()
    code = F.pad(q.float(), (0, (-n) % block)).view(-1, block)
    x = a[:, None] * _level(code.abs())
    return torch.where(code < 0, -x, x).view(-1)[:n]


def q8_put(buf, x, noise=None):
    """Encode x (any shape, numel = the buffer's) into a q8 buffer. `noise`: uniform [0, 1) draws, one per element (flat
    or x's shape), for stochastic rounding; None rounds to nearest."""
    n, block = buf["q"].numel(), int(buf["b"])
    pad = (-n) % block
    x = F.pad(x.reshape(-1).float(), (0, pad)).view(-1, block)
    amax = x.abs().amax(dim=1)
    live = amax > Q8_FLOOR
    r = (x.abs() / torch.where(live, amax, torch.ones_like(amax))[:, None]).clamp_max(1.0)
    k = (r.sqrt() * 127.0).floor().clamp_max(126.0)
    lo, hi = _level(k), _level(k + 1.0)
    p = ((r - lo) / (hi - lo)).clamp(0.0, 1.0)
    u = torch.full_like(p, 0.5) if noise is None else F.pad(noise.reshape(-1), (0, pad)).view(-1, block)
    k = k + (u < p).float()
    k = torch.where(x > 0, k, torch.where(x < 0, -k, torch.zeros_like(k)))
    buf["q"].copy_(torch.where(live[:, None], k, torch.zeros_like(k)).view(-1)[:n].to(torch.int8))
    buf["a"].copy_(torch.where(live, amax, torch.zeros_like(amax)))


def q8_momentum(buf, g, w, noise):
    """The reference twin of fused_optim.muon_momentum_q8: g = the fp32 gradient (times its coefficient), flat. Stores
    m = m_old + (g - m_old) w (stochastically rounded with `noise`) and returns the Nesterov input c = m + (g - m) w
    from the unrounded m, flat fp32. Explicit multiply and add, not lerp, so the kernel (no contraction) matches."""
    m_old = q8_get(buf)
    m = m_old + (g - m_old) * w
    q8_put(buf, m, noise)
    return m + (g - m) * w


def adamw_update(W, g, m, v, decay, step_size, b1_w, b2, b2_w, c2, eps):
    """The f16r kernel's arithmetic (fused_optim._adamw_f16r_kernel) on decoded fp32 tensors, one correctly rounded
    operation at a time: returns the new weights (fp32, before rounding), m and v. b1_w = 1 - beta1, b2_w = 1 - beta2."""
    m = m + (g - m) * b1_w
    v = v * b2 + g * g * b2_w
    denom = _div(v, c2).sqrt() + eps
    return W * decay - step_size * (m / denom), m, v


def row_view(r, v):
    """r [rows] reshaped to broadcast over v [rows, ...]."""
    return r.view(-1, *([1] * (v.dim() - 1)))


class Stored:
    """State buffers: construction, kind detection, decode (`get`) and encode (`put`) of the reference path."""

    @staticmethod
    def kind(buf):
        keys = set(buf)
        if keys == {"v"} and buf["v"].dtype == torch.float32:
            return "f32"
        if keys == {"v", "s"} and buf["v"].dtype == torch.float16:
            return "f16t"
        if keys == {"v", "r"} and buf["v"].dtype == torch.float16:
            return "f16r"
        if keys == {"q", "a", "b"} and buf["q"].dtype == torch.int8:
            return "q8"
        raise ValueError(f"not a state buffer: keys {sorted(keys)}, dtypes {[str(t.dtype) for t in buf.values()]}")

    @staticmethod
    def choose_adam(shape, dtype):
        """The AdamW dtype a tensor of `shape` really gets: float16_row only where it applies, else float32."""
        if dtype == "float16_row" and (len(shape) < 2 or math.prod(shape) // shape[0] > ROW_MAX_COLS):
            return "float32"
        return dtype

    @staticmethod
    def new(shape, dtype, device, block=64):
        shape = tuple(shape)
        if dtype == "float32":
            return {"v": torch.zeros(shape, dtype=torch.float32, device=device)}
        if dtype == "float16":
            return {"v": torch.zeros(shape, dtype=torch.float16, device=device), "s": torch.ones((), device=device)}
        if dtype == "float16_row":
            return {"v": torch.zeros(shape, dtype=torch.float16, device=device), "r": torch.ones(shape[0], device=device)}
        if dtype == "int8":
            if block not in Q8_BLOCKS:
                raise ValueError(f"muon_state_block {block!r}: one of {Q8_BLOCKS}")
            n = math.prod(shape)
            return {"q": torch.zeros(n, dtype=torch.int8, device=device),
                    "a": torch.zeros(q8_blocks(n, block), device=device),
                    "b": torch.tensor(block, dtype=torch.int32, device=device)}
        raise ValueError(f"unknown state dtype {dtype!r}: one of {sorted(set(MUON_DTYPES) | set(ADAM_DTYPES))}")

    @staticmethod
    def get(buf, shape=None):
        """The buffer as a new fp32 tensor (a q8 buffer is flat: pass `shape` to reshape it)."""
        kind = Stored.kind(buf)
        if kind == "f32":
            return buf["v"].clone()
        if kind == "f16t":
            return buf["v"].float() * buf["s"]
        if kind == "f16r":
            return buf["v"].float() * row_view(buf["r"], buf["v"])
        x = q8_get(buf)
        return x if shape is None else x.view(shape)

    @staticmethod
    def put(buf, x, noise=None):
        """Store fp32 x. `noise`: the draws of a q8 buffer's stochastic rounding (None: nearest); no other format draws."""
        kind = Stored.kind(buf)
        if kind == "f32":
            buf["v"].copy_(x)
        elif kind == "f16t":
            amax = x.abs().max().float()
            s = torch.where(amax > 0, amax / F16_SCALE_TARGET, torch.ones_like(amax))
            buf["s"].copy_(s)
            buf["v"].copy_(x / s)
        elif kind == "f16r":
            amax = x.reshape(x.shape[0], -1).abs().amax(dim=1)
            r = torch.where(amax > ROW_FLOOR, amax / F16_SCALE_TARGET, torch.ones_like(amax))
            buf["r"].copy_(r)
            buf["v"].copy_(x / row_view(r, x))
        else:
            q8_put(buf, x, noise)


def format_name(buf):
    """The buffer's format as a short name: its kind, and for q8 its block size ("q8/B64")."""
    kind = Stored.kind(buf)
    return f"q8/B{int(buf['b'])}" if kind == "q8" else kind


def _check(src, shape, label):
    """The kind of the loaded buffer `src` of a tensor of `shape`, or a ValueError naming `label`, the kind and the shapes."""
    shape = tuple(shape)
    sizes = {k: tuple(t.shape) for k, t in src.items()}
    try:
        kind = Stored.kind(src)
    except ValueError as e:
        raise ValueError(f"{label}: {e}") from None
    numel = math.prod(shape)
    ok = {"f32": lambda: sizes["v"] == shape,
          "f16t": lambda: sizes["v"] == shape and sizes["s"] == (),
          "f16r": lambda: sizes["v"] == shape and sizes["r"] == (shape[0],),
          "q8": lambda: (sizes["q"] == (numel,) and sizes["b"] == () and int(src["b"]) in Q8_BLOCKS
                         and sizes["a"] == (q8_blocks(numel, int(src["b"])),))}[kind]()
    if not ok:
        raise ValueError(f"{label}: a {kind} state buffer with tensor shapes {sizes} does not fit a tensor of shape {shape}")
    return kind


def load_buffer(dst, src, shape, label):
    """Fill the buffer `dst` (the current format, on its device) from `src` (any format, any device) for a tensor of
    `shape`. The same format and parameters: an exact copy. Otherwise `src` is decoded to fp32 and encoded into dst (a q8
    destination rounds to nearest). Returns (source format, destination format) when it converted, else None. A
    mismatch of sizes raises ValueError naming `label`."""
    _check(src, shape, label)
    names = format_name(src), format_name(dst)
    if names[0] == names[1]:
        for k, t in dst.items():
            t.copy_(src[k])
        return None
    device = next(iter(dst.values())).device
    Stored.put(dst, Stored.get({k: t.to(device) for k, t in src.items()}, tuple(shape)))
    return names
