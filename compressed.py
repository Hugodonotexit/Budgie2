"""Compressed attention, after DeepSeek-V4: CSA (compressed sparse) and HCA (heavily compressed).

Every `compress` (m) tokens are pooled into one entry of `head_dim` dims that is both the key and the value (one KV
"head" shared by all query heads). With `overlap` (CSA) entry i pools the 2m tokens of blocks i - 1 and i: the
tokens of block i through one pair of projections (a), those of block i - 1 through another (b):

    c_t^a = W_a u_t,  z_t^a = Z_a u_t      (and ^b)        u = conv(x), x = the layer's normed input
    w     = softmax over the 2m tokens of (z + B)          per channel; B = a learned bias per (slot, channel)
    e_i   = k_norm(sum w * c)                              then RoPE on its last rope_dims dims at the block's last position

An entry exists once its block is complete (a query at p sees entries whose block ends at or before p). Each query
attends, in one softmax with a learned sink, over
    CSA  the top_k entries picked by the lightning indexer (all of them while there are at most top_k), and
    HCA  every entry,
plus the last `window` tokens exactly (their c^a through k_norm and RoPE, the same K = V form). Because the values
carry rotated dims, the output's last rope_dims dims are rotated back by the query's position, which makes the
positional part relative (R(p_i) v rotated back by p_q is R(p_i - p_q) v).

Lightning indexer (CSA): index keys are pooled like the entries (own projections, index_dim wide, no norm or RoPE),
from a DETACHED input; per query, index_heads queries and weights (also from a detached input) score entry i as
    I(t, i) = sum_h w_th relu(q_th . k_i) / sqrt(index_dim * index_heads).
The indexer is trained only by its own loss (DeepSeek-V3.2's): KL from the attention's detached weights over the
selected entries (summed over heads, renormalized) to softmax(I) over the same entries. `aux` holds (sum of KL,
queries) after a training forward; the model adds the mean, times config.indexer_loss_weight, to the loss.

A reader layer (config.kv_share) has its own queries and indexer queries, and reads its owner's entries, index keys
and window tokens. Padding (attention_mask) is not supported; document masking (sample_pos) is.

_attend is the reference implementation in PyTorch: queries QUERY_CHUNK at a time, masked dense scores over every
entry, O(T * T / m) per layer. On CUDA, whole-sequence forwards (no cache past position 0) run the Triton kernels of
compressed_kernels.py instead (top-k indexer, attention over the selected entries + window + sink, forward and
backward; BUDGIE2_CSA_KERNEL=0 turns them off); cached decoding steps keep the reference.
"""

import torch
import torch.nn.functional as F
from torch import nn

from . import compressed_kernels
from .cache import KV_CONV, Q_CONV
from .configuration_budgie2 import Budgie2Config
from . import fused_elementwise
from .convolution import CausalConv
from .documents import per_document
from .norms import QKNorm
from .rotary import RotaryEmbedding

QUERY_CHUNK = 256
NEG = float("-inf")


def pool_blocks(c_a, z_a, c_b, z_b, bias, m):
    """Entries of the complete m-token blocks of a span that starts on a block boundary: c_a, z_a [B, L, C] (and c_b,
    z_b with overlap, else None), bias [m or 2m, C]. Block 0 of the span has no block before it (its b slots are left
    out). Returns [B, L // m, C] in fp32."""
    B, L, C = c_a.shape
    nb = L // m
    hi = torch.promote_types(c_a.dtype, torch.float32)
    if nb == 0:
        return c_a.new_zeros(B, 0, C, dtype=hi)
    blk = lambda t: t[:, :nb * m].to(hi).reshape(B, nb, m, C)
    ca, za = blk(c_a), blk(z_a) + bias[-m:].to(hi)
    if c_b is None:
        w = torch.softmax(za, 2)
        return (w * ca).sum(2)
    cb, zb = blk(c_b), blk(z_b) + bias[:m].to(hi)
    cb = torch.cat([torch.zeros_like(cb[:, :1]), cb[:, :-1]], 1)                     # block i - 1's, for entry i
    zb = torch.cat([torch.full_like(zb[:, :1], NEG), zb[:, :-1]], 1)
    w = torch.softmax(torch.cat([zb, za], 2), 2)
    return (w * torch.cat([cb, ca], 2)).sum(2)


class CompressedAttention(nn.Module):
    """A CSA or HCA layer (the kind's mixer, "csa" or "hca"); see the module docstring."""

    def __init__(self, config: Budgie2Config, layer_idx: int):
        super().__init__()
        spec = config.layer_spec(layer_idx)
        self.layer_idx, self.kind = layer_idx, spec["mixer"]
        self.owner = config.kv_owner(layer_idx) is None
        self.heads, self.head_dim = config.num_attention_heads, spec["head_dim"]
        self.m, self.overlap, self.window = spec["compress"], spec["overlap"], spec["window"]
        self.rope_key = (spec["rope_dims"], spec["extend"]) if spec["rope_dims"] else None
        self.scale = self.head_dim**-0.5
        self.top_k = spec.get("top_k")
        self.dense = bool(config.csa_dense)
        d, D = config.hidden_size, self.head_dim
        self.q_conv = CausalConv(d, spec["conv"], layer_idx, Q_CONV)
        self.q_proj = nn.Linear(d, self.heads * D, bias=False)
        self.o_proj = nn.Linear(self.heads * D, d, bias=False)
        self.q_norm = QKNorm(D, config.rms_norm_eps) if config.qk_norm else None
        self.sinks = nn.Parameter(torch.zeros(self.heads)) if config.attention_sinks else None
        sets = 2 if self.overlap else 1
        self.indexed = self.kind == "csa"
        if self.indexed:
            self.index_heads, self.index_dim = spec["index_heads"], spec["index_dim"]
            self.idx_q = nn.Linear(d, self.index_heads * self.index_dim, bias=False)
            self.idx_w = nn.Linear(d, self.index_heads, bias=False)
        if self.owner:
            self.kv_conv = CausalConv(d, spec["conv"], layer_idx, KV_CONV)
            # c^a | z^a (| c^b | z^b) in one matrix, then the indexer's the same way
            self.kv_proj = nn.Linear(d, 2 * sets * D, bias=False)
            self.pool_bias = nn.Parameter(torch.zeros(sets * self.m, D))
            self.k_norm = QKNorm(D, config.rms_norm_eps) if config.qk_norm else None
            if self.indexed:
                self.idx_kv_proj = nn.Linear(d, 2 * sets * self.index_dim, bias=False)
                self.idx_pool_bias = nn.Parameter(torch.zeros(sets * self.m, self.index_dim))
        self.aux = None

    # ------------------------------------------------------------------ owner side: entries, index keys, window tokens
    def _features(self, x, cache, token_mask, sample_pos):
        """Per-token features [B, T, F] the entries are pooled from: [c^a z^a (c^b z^b) | index ones]. The index part
        reads a detached input, so the indexer loss trains only the indexer."""
        u = self.kv_conv(x, cache, token_mask, sample_pos)
        f = self.kv_proj(u)
        if self.indexed:
            f = torch.cat([f, self.idx_kv_proj(u.detach()).to(f.dtype)], -1)
        return f

    def _split(self, f):
        D, Di = self.head_dim, (self.index_dim if self.indexed else 0)
        sets = 2 if self.overlap else 1
        main = f[..., :2 * sets * D].split(D, -1)
        idx = f[..., 2 * sets * D:].split(Di, -1) if self.indexed else None
        pad = lambda parts: (parts[0], parts[1], parts[2], parts[3]) if self.overlap else (parts[0], parts[1], None, None)
        return pad(main), (pad(idx) if idx is not None else None)

    def _normed(self, x):
        return self.k_norm(x) if self.k_norm is not None else x

    def _rotate(self, x, cos, sin):
        """x [B, N, D] at the positions cos/sin [B or 1, N, r] were made for."""
        if cos.shape[-1] == 0:
            return x
        return RotaryEmbedding.apply_partial(x[:, None], cos, sin)[:, 0]

    def _view(self, f, cos, sin, past, state):
        """The keys this call's queries see, (E [B, N, D], E_end [N], IK [B, N, Di] or None, tok [B, Tw, D], tok_pos
        [Tw], tok_start): every entry so far (rotated), and the window tokens (rotated; enough of them for this call's
        first query). tok_start is the position of tok[0] as a Python int when tok_pos is known to be the consecutive
        positions from it (no cache), else None: then _attend finds its window slices on the device and waits for it. f: this call's features from position `past`; cos/sin: this call's rotary tables. `state`: the
        cache's dict for this layer (None without a cache), updated in place."""
        B, T, _ = f.shape
        m, dev = self.m, f.device
        (ca, *_), _ = self._split(f)
        tok = self._rotate(self._normed(ca), cos, sin)
        tok_pos = torch.arange(past, past + T, device=dev)
        if state is not None and "tail" in state:
            span, start = torch.cat([state["tail"], f], 1), state["tail_start"]
            done = state["tail"].shape[1] // m                     # complete blocks of the tail: already entries
        else:
            span, start, done = f, past, 0
        main, idx = self._split(span)
        E = pool_blocks(*main, self.pool_bias, m)[:, done:]
        ends = start + m * torch.arange(done + 1, done + 1 + E.shape[1], device=dev) - 1
        rel = ends - past                                         # rows of this call's rotary tables
        E = self._rotate(self._normed(E).to(f.dtype), cos[:, rel], sin[:, rel])
        IK = pool_blocks(*idx, self.idx_pool_bias, m)[:, done:].to(f.dtype) if self.indexed else None
        if state is None:
            return E, ends, IK, tok, tok_pos, past
        if "E" in state:
            E, ends = torch.cat([state["E"], E], 1), torch.cat([state["E_end"], ends])
            IK = torch.cat([state["IK"], IK], 1) if self.indexed else None
            tok, tok_pos = torch.cat([state["tok"], tok], 1), torch.cat([state["tok_pos"], tok_pos])
        keep = self.window - 1
        nc = span.shape[1] // m
        cut = (nc - 1) * m if self.overlap and nc else nc * m          # keep the last complete block for the overlap
        state.update(E=E, E_end=ends, IK=IK, tok=tok[:, tok.shape[1] - min(keep, tok.shape[1]):],
                     tok_pos=tok_pos[tok_pos.shape[0] - min(keep, tok_pos.shape[0]):],
                     tail=span[:, cut:], tail_start=start + cut)
        return E, ends, IK, tok, tok_pos, None

    # ------------------------------------------------------------------ queries
    def _attend(self, q, iq, iw, view, q_pos, q_start):
        """q [B, H, Tq, D] (normed, rotated), iq [B, Tq, Hi, Di] / iw [B, Tq, Hi] (CSA) at positions q_pos [Tq].
        q_start: q_pos[0] as a Python int. Returns (out [B, H, Tq, D] before the inverse rotation, KL sum, queries counted)."""
        E, E_end, IK, tok, tok_pos, tok_start = view
        B, H, Tq, D = q.shape
        N, w = E.shape[1], self.window
        want_aux = self.indexed and torch.is_grad_enabled() and self.training
        kl_sum, kl_n = q.new_zeros((), dtype=torch.promote_types(q.dtype, torch.float32)), 0       # kl_n: int, or a tensor with aux
        outs = []
        hi = torch.promote_types(q.dtype, torch.float32)
        Ef, tokf = E.to(hi), tok.to(hi)
        for s in range(0, Tq, QUERY_CHUNK):
            e = min(s + QUERY_CHUNK, Tq)
            qp = q_pos[s:e]
            if tok_start is not None:       # consecutive positions known on the host: no device read-back (CUDA graphs)
                first, last = q_start + s, q_start + e - 1
                w_lo = min(max(first - w + 1 - tok_start, 0), tok.shape[1])
                w_hi = min(max(last - tok_start + 1, 0), tok.shape[1])
            else:
                w_lo = int(torch.searchsorted(tok_pos, qp[0] - w + 1))
                w_hi = int(torch.searchsorted(tok_pos, qp[-1], right=True))
            win_ok = (qp[:, None] - tok_pos[None, w_lo:w_hi] < w) & (tok_pos[None, w_lo:w_hi] <= qp[:, None])   # [Tc, Tw]
            vis = (E_end[None, :] <= qp[:, None])                                                       # [Tc, N]
            sel = vis[None].expand(B, -1, -1)
            I = None
            if self.indexed and N:
                I = torch.einsum("bthd,bnd->bthn", iq[:, s:e].to(hi), IK.to(hi)).relu()
                I = (I * iw[:, s:e].to(hi)[..., None]).sum(2) * (self.index_dim * self.index_heads) ** -0.5   # [B, Tc, N]
                I = I.masked_fill(~vis[None], NEG)
                if not self.dense and N > self.top_k:
                    # Ties (ReLU scores are often exactly 0) go to the more recent entry: a stable sort of the
                    # reversed scores, so an entry's rank never depends on how many entries exist after it (decoding
                    # sees fewer than a full forward does) the way topk's tie order would.
                    order = torch.sort(I.detach().flip(-1), dim=-1, descending=True, stable=True).indices[..., :self.top_k]
                    top = N - 1 - order
                    sel = torch.zeros_like(sel).scatter_(-1, top, True) & vis[None]
            keys = torch.cat([Ef, tokf[:, w_lo:w_hi]], 1)                                                    # [B, N + Tw, D]
            mask = torch.cat([sel, win_ok[None].expand(B, -1, -1)], -1)[:, None]                         # [B, 1, Tc, N+Tw]
            logits = torch.einsum("bhtd,bnd->bhtn", q[:, :, s:e].to(hi), keys) * self.scale
            logits = logits.masked_fill(~mask, NEG)
            if self.sinks is not None:
                logits = torch.cat([logits, self.sinks.to(hi)[None, :, None, None].expand(B, H, e - s, 1)], -1)
            P = torch.softmax(logits, -1)
            outs.append(torch.einsum("bhtn,bnd->bhtd", P[..., :keys.shape[1]], keys))
            if want_aux and I is not None:
                target = P[..., :N].detach().sum(1).masked_fill(~sel, 0)                                 # [B, Tc, N]
                total = target.sum(-1, keepdim=True)
                has = total[..., 0] > 0
                target = target / total.clamp_min(1e-30)
                logp = torch.log_softmax(I.masked_fill(~sel, NEG), -1)
                kl = torch.where(sel, target * (torch.log(target.clamp_min(1e-30)) - logp), torch.zeros_like(target)).sum(-1)
                kl_sum = kl_sum + (kl * has).sum()
                kl_n = kl_n + has.sum()                  # a tensor: counting on the host would stop the stream
        return torch.cat(outs, 2).to(q.dtype), kl_sum, kl_n

    def _queries(self, x, rope, cache, token_mask, sample_pos):
        B, T, _ = x.shape
        u = self.q_conv(x, cache, token_mask, sample_pos)
        q = self.q_proj(u).view(B, T, self.heads, self.head_dim)
        if self.q_norm is not None and not self._fused_q(q):
            q = self.q_norm(q)                      # else _run norms and rotates the raw queries in one kernel
        iq = iw = None
        if self.indexed:
            ud = u.detach()
            iq = self.idx_q(ud).view(B, T, self.index_heads, self.index_dim)
            iw = self.idx_w(ud)
        return q, iq, iw

    def _fused_q(self, q):
        """Whether the queries leave _queries un-normed because _run's QK-norm + partial RoPE + transpose is one fused
        kernel (fused_elementwise.py). Decided on the queries' device and dtype and the layer's rotary dims alone, so
        _queries and _run (which may see a document's slice of q) always agree."""
        return (self.q_norm is not None and self.rope_key is not None
                and fused_elementwise.qkrope_usable(q, self.q_norm.weight, self.rope_key[0]))

    def _tables(self, rope, x):
        if self.rope_key is None:
            z = x.new_zeros(x.shape[0], x.shape[1], 0, dtype=torch.float32)
            return z, z
        cos, sin = rope[self.rope_key]
        return cos.expand(x.shape[0], -1, -1), sin.expand(x.shape[0], -1, -1)

    def _run(self, q, iq, iw, view, cos, sin, past):
        """q [B, T, H, D] -> output [B, T, H * D] (before o_proj); adds to self.aux."""
        B, T = q.shape[:2]
        if self._fused_q(q):
            qh = fused_elementwise.qk_norm_rope(q, self.q_norm.weight, cos, sin, self.q_norm.eps)
        else:
            qh = self._rotate_heads(q.transpose(1, 2), cos, sin)
        if self._fused(qh, view, past):
            out, kl, n = self._attend_fused(qh, iq, iw, view)
        else:
            compressed_kernels.PATHS["reference"] = compressed_kernels.PATHS.get("reference", 0) + 1
            out, kl, n = self._attend(qh, iq, iw, view, torch.arange(past, past + T, device=q.device), past)
        if cos.shape[-1]:
            out = RotaryEmbedding.unapply_partial(out, cos, sin)
        # Not inside a backward pass: there this is a gradient-checkpoint recompute, whose KL was counted by the forward
        # and must still be computed (the recompute replays the forward's ops in order) but not kept, or its graph
        # would hold every query chunk's scores until the next forward (~2 GiB at 4k tokens on the full model).
        # n is a tensor when the indexer loss was computed (kdagpu: counting on the host would stop the stream)
        if (isinstance(n, torch.Tensor) or n) and torch._C._current_graph_task_id() == -1:
            s, c = self.aux if self.aux is not None else (0.0, 0)
            self.aux = (s + kl, c + n)
        return out.transpose(1, 2).reshape(B, T, -1)

    def _fused(self, qh, view, past):
        """Whether the Triton kernels (compressed_kernels.py, BUDGIE2_CSA_KERNEL) run this call: CUDA, and a whole
        sequence from position 0 (training, evaluation, prefill, each document of a document-masked batch). Cached
        decoding steps take the reference path."""
        E, tok, T = view[0], view[3], qh.shape[2]
        return (qh.is_cuda and past == 0 and tok.shape[1] == T and E.shape[1] == T // self.m
                and qh.dtype in (torch.float16, torch.bfloat16, torch.float32) and compressed_kernels.available(qh.device))

    def _attend_fused(self, qh, iq, iw, view):
        """_attend through the kernels; same returns."""
        E, _, IK, tok, *_ = view
        want_aux = self.indexed and torch.is_grad_enabled() and self.training
        scale_i = (self.index_dim * self.index_heads) ** -0.5 if self.indexed else None
        out, kl, n = compressed_kernels.attend(qh.transpose(1, 2), iq, iw, E, IK, tok, self.sinks, self.m, self.window,
                                               self.scale, self.top_k, self.dense, scale_i, want_aux)
        return out.transpose(1, 2), kl, n

    @staticmethod
    def _rotate_heads(q, cos, sin):
        return RotaryEmbedding.apply_partial(q, cos, sin) if cos.shape[-1] else q

    def forward(self, x, rope, cache, shared, token_mask, attention_mask, past, sample_pos=None):
        """As Attention.forward. Returns (output, kv): for an owner, what its readers need (the view, or the per-token
        features with document masking); None for a reader."""
        if attention_mask is not None:
            raise NotImplementedError("compressed attention (CSA / HCA) does not support padded batches")
        if sample_pos is not None and cache is not None:
            raise ValueError("document masking (sample_pos) is for forwards without a cache")
        B, T, _ = x.shape
        q, iq, iw = self._queries(x, rope, cache, token_mask, sample_pos)
        cos, sin = self._tables(rope, x)
        f = self._features(x, cache, token_mask, sample_pos) if self.owner else None
        if sample_pos is not None:
            feats = f if self.owner else shared
            dummy = q.new_zeros(B, T, 1)
            iq_, iw_ = (iq, iw) if self.indexed else (dummy, dummy)

            def one(q, iq, iw, feats, cos, sin):
                view = self._view_from(feats, cos, sin)
                return self._run(q, iq if self.indexed else None, iw if self.indexed else None, view, cos, sin, 0)
            out = per_document(one, sample_pos, q, iq_, iw_, feats, cos, sin, dim=1)
            kv = f
        else:
            if self.owner:
                state = None if cache is None else cache.compressed.setdefault(self.layer_idx, {})
                view = self._view(f, cos, sin, past, state)
            else:
                view = shared
            out = self._run(q, iq, iw, view, cos, sin, past)
            kv = view if self.owner else None
        return self.o_proj(out.to(self.o_proj.weight.dtype)), kv

    def _view_from(self, feats, cos, sin):
        """_view of a whole sequence from position 0, through the owner's pooling parameters (a reader has none: the
        document-masked path hands it the owner's features, so it needs the owner's module; see Budgie2Model)."""
        owner = self if self.owner else self._owner_ref[0]
        return owner._view(feats, cos, sin, 0, None)

    def set_owner(self, module):
        """A reader: its owner layer's CompressedAttention (kept outside the module tree, so no parameter is listed twice)."""
        self._owner_ref = (module,)
