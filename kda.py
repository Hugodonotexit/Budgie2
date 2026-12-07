"""The KDA layer: Kimi Delta Attention as one of the model's token mixers.

The math is Budgie 1's KDA branch (retention.kda_reference is the fp64 oracle, retention.kda_chunked the PyTorch
chunked form, kda_manual.py the hand-written backward and fused CUDA path), here run as a pre-norm mixer of its own
layer instead of a branch beside a block. Per head h, key channel c and token t:

    u      = conv(x)                                   x = the layer's normed input
    q, k   = L2norm(W_q u), L2norm(W_k u);  v = W_v u
    lam    = lam_h softplus(a(u) + dt_bias + a_up(a_down(u))) / ln 2      capped at retention.KDA_LAM_MAX
    beta   = sigmoid(b(u))
    S_t    = Diag(e^-lam_t) S_{t-1};  S_t += beta_t k_t (v_t - k_t^T S_t)^T          zeroed at a document start
    o_t    = q_t^T S_t
    y      = g * W_o(gate_h(u) * gain * o / rms(o))

lam_h = ln 2 / half-life, a fixed float per head. The half-lives of every KDA layer's heads together form one
log-uniform grid over config.kda_half_life_range (kda_half_lives). a_proj, dt_bias and a_up start at zero, so each
channel starts exactly at its head's half-life.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .cache import Q_CONV
from .configuration_budgie2 import Budgie2Config
from .convolution import CausalConv
from . import fused_elementwise, kda_decode
from .retention import KDA_LAM_MAX, _recurrence


def kda_half_lives(config: Budgie2Config, ordinal: int):
    """Half-lives (tokens) of the heads of the `ordinal`-th KDA layer (0-based, of n = config.kda_half_life_layers or
    len(config.kda_layers())): head j at fraction (j + ordinal / n) / H of the way (log2) across kda_half_life_range.
    The layers are staggered, so the n * H heads together sit on one even grid of the range."""
    lo, hi = config.kda_half_life_range
    H, n = config.kda_heads, max(1, getattr(config, "kda_half_life_layers", None) or len(config.kda_layers()))
    span = math.log2(hi) - math.log2(lo)
    return [2.0 ** (math.log2(lo) + span * (j + ordinal / n) / H) for j in range(H)]


def store_state(S, dtype):
    """The KDA state S [B, H, dk, dv] fp32 as a decoding cache keeps it: (S, None) for "float32", or (fp16 S / scale,
    scale) with one fp32 scale [B, H, dk, 1] per (head, key row) for "float16" (each row's largest entry maps to 2^14,
    far inside fp16's range; a zero row keeps scale 1)."""
    if dtype == "float32":
        return S, None
    amax = S.abs().amax(-1, keepdim=True).float()
    scale = torch.where(amax > 0, amax / 16384.0, torch.ones_like(amax))
    return (S / scale).to(torch.float16), scale


def load_state(stored):
    S, scale = stored
    return S if scale is None else S.float() * scale


class KDAMixer(nn.Module):
    """One KDA layer's mixer (see the module docstring). Input: the layer's normed residual stream [B, T, d]; output:
    the residual term [B, T, d] in fp32. Everything from the L2 norm to the head norm is fp32 whatever the model
    dtype; the state is fp32 in compute, and stored as config.kda_state_dtype in a cache."""

    def __init__(self, config: Budgie2Config, layer_idx: int):
        super().__init__()
        d, H, dk = config.hidden_size, config.kda_heads, config.kda_head_dim
        self.layer_idx, self.heads, self.head_dim, self.chunk = layer_idx, H, dk, config.kda_chunk
        self.eps, self.state_dtype = config.rms_norm_eps, config.kda_state_dtype
        self.conv = CausalConv(d, config.kda_conv_kernel, layer_idx, Q_CONV)
        self.q_proj = nn.Linear(d, H * dk, bias=False)
        self.k_proj = nn.Linear(d, H * dk, bias=False)
        self.v_proj = nn.Linear(d, H * dk, bias=False)
        self.o_proj = nn.Linear(H * dk, d, bias=False)
        self.a_proj = nn.Linear(d, H, bias=False)
        self.b_proj = nn.Linear(d, H)
        self.dt_bias = nn.Parameter(torch.zeros(H))
        self.a_down = nn.Linear(d, config.kda_gate_rank, bias=False)
        self.a_up = nn.Linear(config.kda_gate_rank, H * dk)
        self.head_gate = nn.Linear(d, H) if config.kda_head_gate else None
        self.gain = nn.Parameter(torch.ones(H, dk))
        self.g = nn.Parameter(torch.full((d,), config.kda_output_init))
        # Plain floats, not a buffer: a buffer would be rounded by model.half() and left uninitialized by
        # from_pretrained's meta-device construction.
        self._half_life = kda_half_lives(config, config.kda_layers().index(layer_idx))
        self._half_life_on = {}

    def reset_kda_parameters(self, gate_init):
        """The starting values _init_weights gives (exactly the head's half-life everywhere, write strength ~0.5)."""
        with torch.no_grad():
            for t in (self.a_proj.weight, self.dt_bias, self.a_up.weight, self.a_up.bias, self.b_proj.bias):
                t.zero_()
            self.gain.fill_(1.0)
            self.g.fill_(gate_init)

    def half_life(self, device):
        """[H] fp32, in tokens. Not a parameter and not saved."""
        if device not in self._half_life_on:
            self._half_life_on[device] = torch.tensor(self._half_life, dtype=torch.float32, device=device)
        return self._half_life_on[device]

    def _decode_state(self, cache, B, device):
        """The cached state as kda_decode.step updates it in place: (S, scale), contiguous, in the cache's storage
        dtype (zeros if this layer has none yet)."""
        H, dk = self.heads, self.head_dim
        st = cache.kda_state.get(self.layer_idx)
        if st is None:
            st = store_state(torch.zeros(B, H, dk, dk, device=device), self.state_dtype)
        S, scale = st
        if self.state_dtype == "float32" and S.dtype != torch.float32:
            S = S.float()
        S, scale = S.contiguous(), (None if scale is None else scale.float().contiguous())
        cache.kda_state[self.layer_idx] = (S, scale)
        return S, scale

    def forward(self, x, cache, doc_pos, token_mask=None, sample_pos=None):
        """x [B, T, d] normed; doc_pos [B, T] (retention.document_positions: the state restarts where it is 1, padding
        is 0); sample_pos: document masking for the conv (documents.py)."""
        B, T, _ = x.shape
        H, dk = self.heads, self.head_dim
        u = self.conv(x, cache, token_mask, sample_pos)
        q, k, v = (p(u).view(B, T, H, dk) for p in (self.q_proj, self.k_proj, self.v_proj))
        # One token with a cache: the fused decode kernel (kda_decode.py) updates the stored state in place
        fast = cache is not None and T == 1 and token_mask is None and kda_decode.usable(x, dk, dk)
        S_init = None
        if cache is not None and self.layer_idx in cache.kda_state and not fast:
            S_init = load_state(cache.kda_state[self.layer_idx])
        with torch.autocast(device_type=x.device.type, enabled=False):
            from .retention import CHUNK_MANUAL
            from . import gated_delta_manual
            # BUDGIE2_BRANCH_MANUAL (GPU training): the raw projections go into the recurrence, which normalizes them
            # itself and keeps only the raw copies for backward.
            raw = CHUNK_MANUAL and cache is None and token_mask is None and q.is_cuda
            hi = torch.promote_types(q.dtype, torch.float32)       # fp32, or fp64 for a float64 model (tests)
            if not raw:
                q, k, v = F.normalize(q.to(hi), dim=-1, eps=1e-6), F.normalize(k.to(hi), dim=-1, eps=1e-6), v.to(hi)
            lam_h = math.log(2) / self.half_life(x.device)
            xh = self.a_proj(u).to(hi) + self.dt_bias.to(hi)                                 # [B, T, H]
            aup = self.a_up(self.a_down(u)).view(B, T, H, dk)
            if raw and gated_delta_manual.FUSED:          # the fused gate kernel takes the parts (kda_manual.KDAGate)
                lam = (xh.contiguous(), aup, lam_h.float().contiguous())
            else:
                lam = lam_h.to(hi)[:, None] * F.softplus(xh[..., None] + aup.to(hi)) / math.log(2)
            beta = torch.sigmoid(self.b_proj(u).to(hi))
            if fast:
                S, scale = self._decode_state(cache, B, x.device)
                o = kda_decode.step(S, scale, q[:, 0], k[:, 0], v[:, 0], lam[:, 0].clamp(max=KDA_LAM_MAX), beta[:, 0],
                                    doc_pos[:, 0] <= 1)[:, None].to(hi)
            else:
                o, S = _recurrence(q, k, v, lam, beta, doc_pos, S_init, self.chunk, False, raw)
        gate = self.head_gate(u) if self.head_gate is not None else None
        if gate is not None and fused_elementwise.headnorm_usable(o, self.gain, gate, self.o_proj.weight.dtype):
            # the head norm, gain, gate and the cast to o_proj's dtype in one pass each way (fused_elementwise.py)
            y16 = fused_elementwise.head_norm_gate(o, self.gain, gate, self.eps, self.o_proj.weight.dtype)
        else:
            y = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps) * self.gain.to(o.dtype)
            if gate is not None:
                y = y * torch.sigmoid(gate.to(y.dtype))[..., None]
            y16 = y.reshape(B, T, H * dk).to(self.o_proj.weight.dtype)
        if cache is not None and not fast:
            cache.kda_state[self.layer_idx] = store_state(S.detach(), self.state_dtype)
        out = self.o_proj(y16)
        return self.g.to(o.dtype) * out.to(o.dtype)
