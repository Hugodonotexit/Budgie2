"""Triton kernels for CSA / HCA (compressed.py): the lightning indexer's top-k, and attention over the selected (CSA)
or all visible (HCA) entries + the window + the sink in one softmax, forward and backward (2026-12-06).

compressed.py's reference scores every entry for every query and masks: [B, H, T, N + window] scores in chunks,
O(T^2 / m) memory traffic, out of memory on a V100 past ~32k tokens for CSA. Here nothing of size T x N is kept:

    indexer      _index_scores writes I(t, j) = scale * sum_h w_th relu(q_th . k_j) (fp32) for a chunk of queries and
                 the entries the chunk can see (-inf past each query's visible prefix, j < (t + 1) // m);
                 torch.topk gives each query's k-th largest score v; _select_kernel then keeps every entry above v
                 and, of the entries equal to v, the most recent ones, as many as top_k still needs. That is exactly
                 the reference's order (score descending, ties to the more recent entry: its stable sort of the
                 reversed scores), whatever order topk returns ties in. Output: idx [B, T, K] int32, each query's
                 selected entries in ascending order, -1 after the last (a query sees min(top_k, visible) entries).
                 Chunks are sized so the fp32 scores stay under BUDGIE2_CSA_INDEX_BUDGET bytes. On Volta (V100) the
                 scores come from a cuBLAS fp16 tensor-core matmul over the heads' dot products and _reduce_heads
                 (relu, weights, head sum, visibility): 3-4x faster than Triton's FMA-only tl.dot there.
    attention    _attn_fwd: one program per (query, batch row), the query's heads as the rows of the tile (24 heads
                 padded to 32), so the one shared K = V vector per key serves every head (MQA-like). Keys: the
                 selected entries (gathered through idx; or the visible prefix of the entries: HCA, and CSA while
                 there are at most top_k entries), then the query's window tokens, then the sink, with an online
                 softmax in fp32 (exp2). Saves O and the log-sum-exp; with the indexer loss on, a second pass writes
                 each selected entry's attention mass summed over the heads (the loss's target, before renormalizing).
                 _attn_bwd: per query again, dq directly; dE and dtok (fp32) by atomic adds, since every entry and
                 token is read by many queries (the sum order of atomics varies: gradients are not bitwise
                 reproducible, unlike the forward).
    indexer KL   _sel_fwd / _sel_bwd: the indexer scores of the selected entries only (differentiable, for the
                 indexer loss); the KL itself is a few [rows, K] ops in PyTorch, KL_CHUNK queries at a time and
                 recomputed in the backward (checkpoint), so no [T, K] temporaries pile up.

Partial RoPE is outside the kernels, as in the reference: the queries come in rotated by their positions, the entries
and window tokens rotated by theirs (compressed._view), and the caller rotates the output back (unapply_partial).

Scope: forwards from position 0 over a whole sequence (training, evaluation, prefill, and each document of a
document-masked batch, which compressed.py runs as its own sequence). Cached decoding steps keep the reference path.
fp16 / bf16 / fp32 inputs, fp32 accumulation; head_dim, heads, index dims padded to tensor-core tiles with masks.

BUDGIE2_CSA_KERNEL=0: the reference everywhere. The first use on each device compiles and runs a tiny case (forward
and backward); if that fails the module warns once and compressed.py keeps its reference path.
"""

import os
import threading
import warnings

import torch
import torch.utils.checkpoint

try:
    import triton
    import triton.language as tl
    TRITON_ERROR = None
except Exception as e:                     # no Triton: the reference path
    TRITON_ERROR = f"{type(e).__name__}: {e}"

ENABLED = os.environ.get("BUDGIE2_CSA_KERNEL", "1") == "1"
# bytes of fp32 indexer scores per chunk of queries (a [B, Tc, Nc] buffer, plus about as much inside topk)
INDEX_BUDGET = int(os.environ.get("BUDGIE2_CSA_INDEX_BUDGET", 1 << 28))
LOG2E = 1.4426950408889634
_STATUS = {}                               # device -> None (works) or the error message
PATHS = {}                                 # calls per path ("kernel" here, "reference" counted by compressed.py): the trainer logs it


def _pow2(n, lo=16):
    return max(lo, triton.next_power_of_2(int(n)))


if TRITON_ERROR is None:
    # ------------------------------------------------------------------------------------------------ attention
    @triton.jit
    def _attn_fwd(Q, E, TOK, IDX, SINK, O, LSE, T, K, scale2,
                  sq_b, sq_t, sq_h, se_b, se_n, sk_b, sk_t, si_b, si_t,
                  H: tl.constexpr, BH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, M: tl.constexpr,
                  W: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, GATHER: tl.constexpr,
                  HAS_SINK: tl.constexpr):
        t = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        h = tl.arange(0, BH)
        d = tl.arange(0, BD)
        hok, dok = h < H, d < D
        q = tl.load(Q + b * sq_b + t * sq_t + h[:, None] * sq_h + d[None, :], mask=hok[:, None] & dok[None, :], other=0.0)
        n = tl.minimum((t + 1) // M, K)                       # slots in use: min(top_k, visible entries)
        m_i = tl.full([BH], float("-inf"), tl.float32)
        l_i = tl.zeros([BH], tl.float32)
        acc = tl.zeros([BH, BD], tl.float32)
        for s0 in range(0, n, BN):
            s = s0 + tl.arange(0, BN)
            ok = s < n
            if GATHER:
                e = tl.load(IDX + b * si_b + t * si_t + s, mask=ok, other=0).to(tl.int64)
            else:
                e = s.to(tl.int64)
            k = tl.load(E + b * se_b + e[:, None] * se_n + d[None, :], mask=ok[:, None] & dok[None, :], other=0.0)
            x = tl.dot(q, tl.trans(k), input_precision="ieee") * scale2.to(tl.float32)
            x = tl.where(ok[None, :], x, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(x, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(x - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(k.dtype), k, input_precision="ieee")
            m_i = m_new
        lo = tl.maximum(t - W + 1, 0)
        for j0 in range(lo, t + 1, BW):                       # the window: tokens t - W + 1 .. t
            j = j0 + tl.arange(0, BW)
            ok = j <= t
            k = tl.load(TOK + b * sk_b + j[:, None].to(tl.int64) * sk_t + d[None, :], mask=ok[:, None] & dok[None, :], other=0.0)
            x = tl.dot(q, tl.trans(k), input_precision="ieee") * scale2.to(tl.float32)
            x = tl.where(ok[None, :], x, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(x, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(x - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(k.dtype), k, input_precision="ieee")
            m_i = m_new
        if HAS_SINK:                                          # a key with this logit and a zero value
            s2 = tl.load(SINK + h, mask=hok, other=0.0) * 1.4426950408889634
            m_new = tl.maximum(m_i, s2)
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.exp2(s2 - m_new)
            acc = acc * alpha[:, None]
            m_i = m_new
        row = (b * T + t) * H + h
        tl.store(O + row[:, None] * D + d[None, :], (acc / l_i[:, None]).to(O.dtype.element_ty), mask=hok[:, None] & dok[None, :])
        lse2 = m_i + tl.log2(l_i)                             # log2 units
        tl.store(LSE + row, lse2, mask=hok)
    @triton.jit
    def _attn_mass(Q, E, IDX, LSE, MASS, T, K, scale2,
                   sq_b, sq_t, sq_h, se_b, se_n, si_b, si_t,
                   H: tl.constexpr, BH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, M: tl.constexpr,
                   BN: tl.constexpr, GATHER: tl.constexpr):
        """MASS[b, t, s] = the attention weight of query t's slot s summed over the heads (the indexer loss's target
        before renormalizing), from the forward's log-sum-exp. A kernel of its own: inside _attn_fwd the extra pass
        made the whole kernel ~2x slower on the V100 (register pressure)."""
        t = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        h = tl.arange(0, BH)
        d = tl.arange(0, BD)
        hok, dok = h < H, d < D
        q = tl.load(Q + b * sq_b + t * sq_t + h[:, None] * sq_h + d[None, :], mask=hok[:, None] & dok[None, :], other=0.0)
        lse2 = tl.load(LSE + (b * T + t) * H + h, mask=hok, other=float("inf"))     # padded heads: weight 0
        n = tl.minimum((t + 1) // M, K)
        for s0 in range(0, n, BN):
            s = s0 + tl.arange(0, BN)
            ok = s < n
            if GATHER:
                e = tl.load(IDX + b * si_b + t * si_t + s, mask=ok, other=0).to(tl.int64)
            else:
                e = s.to(tl.int64)
            k = tl.load(E + b * se_b + e[:, None] * se_n + d[None, :], mask=ok[:, None] & dok[None, :], other=0.0)
            x = tl.dot(q, tl.trans(k), input_precision="ieee") * scale2.to(tl.float32)
            p = tl.exp2(x - lse2[:, None])
            tl.store(MASS + (b * T + t) * K + s, tl.sum(p, 0), mask=ok)

    @triton.jit
    def _attn_bwd(Q, E, TOK, IDX, O, DO, LSE, DELTA, DQ, DE, DTOK, T, K, N, scale2, scale,
                  sq_b, sq_t, sq_h, se_b, se_n, sk_b, sk_t, si_b, si_t,
                  H: tl.constexpr, BH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, M: tl.constexpr,
                  W: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, GATHER: tl.constexpr):
        t = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        h = tl.arange(0, BH)
        d = tl.arange(0, BD)
        hok, dok = h < H, d < D
        hd = hok[:, None] & dok[None, :]
        q = tl.load(Q + b * sq_b + t * sq_t + h[:, None] * sq_h + d[None, :], mask=hd, other=0.0)
        row = (b * T + t) * H + h
        do = tl.load(DO + row[:, None] * D + d[None, :], mask=hd, other=0.0)
        lse2 = tl.load(LSE + row, mask=hok, other=float("inf"))          # padded heads: p = 0
        o = tl.load(O + row[:, None] * D + d[None, :], mask=hd, other=0.0)
        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)          # sum_d dO * O, per head
        tl.store(DELTA + row, delta, mask=hok)                           # (the sink's gradient needs it too)
        dq = tl.zeros([BH, BD], tl.float32)
        n = tl.minimum((t + 1) // M, K)
        for s0 in range(0, n, BN):
            s = s0 + tl.arange(0, BN)
            ok = s < n
            if GATHER:
                e = tl.load(IDX + b * si_b + t * si_t + s, mask=ok, other=0).to(tl.int64)
            else:
                e = s.to(tl.int64)
            k = tl.load(E + b * se_b + e[:, None] * se_n + d[None, :], mask=ok[:, None] & dok[None, :], other=0.0)
            x = tl.dot(q, tl.trans(k), input_precision="ieee") * scale2.to(tl.float32)
            p = tl.where(ok[None, :], tl.exp2(x - lse2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(k), input_precision="ieee")
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k, input_precision="ieee")
            dk = tl.dot(tl.trans(ds.to(k.dtype)), q, input_precision="ieee") * scale.to(tl.float32) \
                + tl.dot(tl.trans(p.to(k.dtype)), do, input_precision="ieee")
            tl.atomic_add(DE + (b * N + e[:, None]) * D + d[None, :], dk, mask=ok[:, None] & dok[None, :], sem="relaxed")
        lo = tl.maximum(t - W + 1, 0)
        for j0 in range(lo, t + 1, BW):
            j = j0 + tl.arange(0, BW)
            ok = j <= t
            k = tl.load(TOK + b * sk_b + j[:, None].to(tl.int64) * sk_t + d[None, :], mask=ok[:, None] & dok[None, :], other=0.0)
            x = tl.dot(q, tl.trans(k), input_precision="ieee") * scale2.to(tl.float32)
            p = tl.where(ok[None, :], tl.exp2(x - lse2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(k), input_precision="ieee")
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k, input_precision="ieee")
            dk = tl.dot(tl.trans(ds.to(k.dtype)), q, input_precision="ieee") * scale.to(tl.float32) \
                + tl.dot(tl.trans(p.to(k.dtype)), do, input_precision="ieee")
            tl.atomic_add(DTOK + (b * T + j[:, None].to(tl.int64)) * D + d[None, :], dk, mask=ok[:, None] & dok[None, :], sem="relaxed")
        tl.store(DQ + row[:, None] * D + d[None, :], (dq * scale.to(tl.float32)).to(DQ.dtype.element_ty), mask=hd)

    # ------------------------------------------------------------------------------------------------ indexer
    @triton.jit
    def _index_scores(IQ, IW, IK, S, t0, Tc, Nc, scale,
                      sq_b, sq_t, sq_h, sw_b, sw_t, sk_b, sk_n,
                      HI: tl.constexpr, DI: tl.constexpr, BDI: tl.constexpr, M: tl.constexpr,
                      BQ: tl.constexpr, BN: tl.constexpr):
        """S[b, i, j] = scale * sum_h w[t, h] relu(iq[t, h] . ik[j]) for t = t0 + i, -inf for j >= (t + 1) // M."""
        pq, pn = tl.program_id(0), tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        i = pq * BQ + tl.arange(0, BQ)
        j = pn * BN + tl.arange(0, BN)
        t = t0 + i
        iok, jok = i < Tc, j < Nc
        vis = j[None, :] < ((t + 1) // M)[:, None]
        out = S + (b * Tc + i[:, None].to(tl.int64)) * Nc + j[None, :]
        if pn * BN >= (t0 + pq * BQ + BQ) // M:               # nothing visible in this tile
            tl.store(out, tl.full([BQ, BN], float("-inf"), tl.float32), mask=iok[:, None] & jok[None, :])
        else:
            c = tl.arange(0, BDI)
            cok = c < DI
            k = tl.load(IK + b * sk_b + j[:, None].to(tl.int64) * sk_n + c[None, :], mask=jok[:, None] & cok[None, :], other=0.0)
            acc = tl.zeros([BQ, BN], tl.float32)
            for hh in tl.static_range(HI):
                a = tl.load(IQ + b * sq_b + t[:, None].to(tl.int64) * sq_t + hh * sq_h + c[None, :],
                            mask=iok[:, None] & cok[None, :], other=0.0)
                w = tl.load(IW + b * sw_b + t.to(tl.int64) * sw_t + hh, mask=iok, other=0.0).to(tl.float32)
                x = tl.dot(a, tl.trans(k), input_precision="ieee")
                acc += tl.maximum(x, 0.0) * w[:, None]
            acc = acc * scale.to(tl.float32)
            tl.store(out, tl.where(vis, acc, float("-inf")), mask=iok[:, None] & jok[None, :])

    @triton.jit
    def _reduce_heads(X, IW, S, t0, Tc, Nc, scale, sw_b, sw_t,
                      HI: tl.constexpr, M: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr):
        """S[b, i, j] = scale * sum_h w[t, h] relu(X[b, i * HI + h, j]) for t = t0 + i, -inf for j >= (t + 1) // M: the
        second half of the indexer on tensor cores, X being the heads' dot products (a cuBLAS matmul, fp16)."""
        pq, pn = tl.program_id(0), tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        i = pq * BQ + tl.arange(0, BQ)
        j = pn * BN + tl.arange(0, BN)
        t = t0 + i
        iok, jok = i < Tc, j < Nc
        ok = iok[:, None] & jok[None, :]
        acc = tl.zeros([BQ, BN], tl.float32)
        for hh in tl.static_range(HI):
            x = tl.load(X + (b * Tc * HI + i[:, None].to(tl.int64) * HI + hh) * Nc + j[None, :], mask=ok, other=0.0).to(tl.float32)
            w = tl.load(IW + b * sw_b + t.to(tl.int64) * sw_t + hh, mask=iok, other=0.0).to(tl.float32)
            acc += tl.maximum(x, 0.0) * w[:, None]
        vis = j[None, :] < ((t + 1) // M)[:, None]
        tl.store(S + (b * Tc + i[:, None].to(tl.int64)) * Nc + j[None, :], tl.where(vis, acc * scale.to(tl.float32), float("-inf")), mask=ok)

    @triton.jit
    def _select_kernel(S, VK, IDX, t0, Tc, Nc, K, si_b, si_t,
                       M: tl.constexpr, BN: tl.constexpr):
        """One query (row r = b * Tc + i of S [B * Tc, Nc]): its selected entries, ascending, into IDX[b, t0 + i]."""
        r = tl.program_id(0).to(tl.int64)
        b = r // Tc
        t = t0 + r % Tc
        nv = tl.minimum((t + 1) // M, Nc)
        vk = tl.load(VK + r)
        gt = 0
        eq = 0
        for j0 in range(0, nv, BN):
            j = j0 + tl.arange(0, BN)
            s = tl.load(S + r * Nc + j, mask=j < nv, other=float("-inf"))
            ok = j < nv
            gt += tl.sum((ok & (s > vk)).to(tl.int32), 0)
            eq += tl.sum((ok & (s == vk)).to(tl.int32), 0)
        need = tl.maximum(K - gt, 0)                          # the ties still to take, the most recent first
        first_eq = eq - need                                  # tie ranks (in index order) from here on are taken
        seen_eq = 0
        taken = 0
        for j0 in range(0, nv, BN):
            j = j0 + tl.arange(0, BN)
            ok = j < nv
            s = tl.load(S + r * Nc + j, mask=ok, other=float("-inf"))
            is_eq = ok & (s == vk)
            rank = seen_eq + tl.cumsum(is_eq.to(tl.int32), 0) - 1
            sel = ok & ((s > vk) | (is_eq & (rank >= first_eq)))
            pos = taken + tl.cumsum(sel.to(tl.int32), 0) - 1
            tl.store(IDX + b * si_b + t * si_t + pos, j.to(tl.int32), mask=sel)
            seen_eq += tl.sum(is_eq.to(tl.int32), 0)
            taken += tl.sum(sel.to(tl.int32), 0)

    @triton.jit
    def _sel_fwd(IQ, IW, IK, IDX, OUT, T, K, t0, scale,
                 sq_b, sq_t, sq_h, sw_b, sw_t, sk_b, sk_n, si_b, si_t,
                 HI: tl.constexpr, BHI: tl.constexpr, DI: tl.constexpr, BDI: tl.constexpr, M: tl.constexpr,
                 BN: tl.constexpr, GATHER: tl.constexpr):
        """OUT[b, t, s] = the indexer score of query t0 + t (row t of IQ) for its slot s (0 for unused slots)."""
        t = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        h = tl.arange(0, BHI)
        c = tl.arange(0, BDI)
        hok, cok = h < HI, c < DI
        a = tl.load(IQ + b * sq_b + t * sq_t + h[:, None] * sq_h + c[None, :], mask=hok[:, None] & cok[None, :], other=0.0)
        w = tl.load(IW + b * sw_b + t * sw_t + h, mask=hok, other=0.0).to(tl.float32)
        n = tl.minimum((t0 + t + 1) // M, K)
        for s0 in range(0, K, BN):
            s = s0 + tl.arange(0, BN)
            ok = s < n
            if GATHER:
                e = tl.load(IDX + b * si_b + t * si_t + s, mask=ok, other=0).to(tl.int64)
            else:
                e = s.to(tl.int64)
            k = tl.load(IK + b * sk_b + e[:, None] * sk_n + c[None, :], mask=ok[:, None] & cok[None, :], other=0.0)
            x = tl.dot(a, tl.trans(k), input_precision="ieee")
            v = tl.sum(tl.maximum(x, 0.0) * w[:, None], 0) * scale.to(tl.float32)
            tl.store(OUT + (b * T + t) * K + s, tl.where(ok, v, 0.0), mask=s < K)

    @triton.jit
    def _sel_bwd(IQ, IW, IK, IDX, G, DIQ, DIW, DIK, T, K, N, t0, scale,
                 sq_b, sq_t, sq_h, sw_b, sw_t, sk_b, sk_n, si_b, si_t,
                 HI: tl.constexpr, BHI: tl.constexpr, DI: tl.constexpr, BDI: tl.constexpr, M: tl.constexpr,
                 BN: tl.constexpr, GATHER: tl.constexpr):
        t = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        h = tl.arange(0, BHI)
        c = tl.arange(0, BDI)
        hok, cok = h < HI, c < DI
        a = tl.load(IQ + b * sq_b + t * sq_t + h[:, None] * sq_h + c[None, :], mask=hok[:, None] & cok[None, :], other=0.0)
        w = tl.load(IW + b * sw_b + t * sw_t + h, mask=hok, other=0.0).to(tl.float32)
        n = tl.minimum((t0 + t + 1) // M, K)
        da = tl.zeros([BHI, BDI], tl.float32)
        dw = tl.zeros([BHI], tl.float32)
        for s0 in range(0, n, BN):
            s = s0 + tl.arange(0, BN)
            ok = s < n
            if GATHER:
                e = tl.load(IDX + b * si_b + t * si_t + s, mask=ok, other=0).to(tl.int64)
            else:
                e = s.to(tl.int64)
            k = tl.load(IK + b * sk_b + e[:, None] * sk_n + c[None, :], mask=ok[:, None] & cok[None, :], other=0.0)
            g = tl.load(G + (b * T + t) * K + s, mask=ok, other=0.0) * scale.to(tl.float32)
            x = tl.dot(a, tl.trans(k), input_precision="ieee")                     # [BHI, BN]
            dw += tl.sum(tl.maximum(x, 0.0) * g[None, :], 1)
            # fp32 products: the indexer loss's gradients are small (KL / queries counted) and would underflow
            # or lose most of their bits in fp16
            dx = tl.where(x > 0, w[:, None] * g[None, :], 0.0)
            da += tl.dot(dx, k.to(tl.float32), input_precision="ieee")
            dk = tl.dot(tl.trans(dx), a.to(tl.float32), input_precision="ieee")    # [BN, BDI]
            tl.atomic_add(DIK + (b * N + e[:, None]) * DI + c[None, :], dk, mask=ok[:, None] & cok[None, :], sem="relaxed")
        row = (b * T + t) * HI + h
        tl.store(DIQ + row[:, None] * DI + c[None, :], da, mask=hok[:, None] & cok[None, :])
        tl.store(DIW + row, dw, mask=hok)


# ---------------------------------------------------------------------------------------------------- wrappers
BN_SEL = 1024
# Tile sizes and warps per kernel: (key block BN, window block BW, warps). Volta (sm_70) has no tensor cores in Triton
# (tl.dot runs as FMA) and spills registers badly with larger tiles (a wrong choice is 10-20x slower, not a few
# percent); the Ampere values use mma. Swept by hand on a V100-SXM2 (16k tokens) and an RTX 3060, 2026-12-06.
TILES = {
    "volta": {"index": (32, 32, 4), "fwd": (64, 64, 8), "mass": (16, 0, 2), "bwd": (16, 16, 4), "sel": (32, 0, 2)},
    "ampere": {"index": (64, 64, 4), "fwd": (64, 64, 4), "mass": (64, 0, 4), "bwd": (32, 32, 4), "sel": (64, 0, 4)},
}


def _tiles(device, kernel):
    return TILES["ampere" if torch.cuda.get_device_capability(device)[0] >= 8 else "volta"][kernel]


class SparseAttention(torch.autograd.Function):
    """One softmax per query over its entry slots + its window tokens + the sink, K = V.

    q [B, T, H, D] (rotated; any strides with the last one 1), E [B, N, D] entries (rotated), tok [B, T, D] window
    tokens (rotated), sinks [H] or None, idx [B, T, K] int32 (the selected entries, ascending, -1 after) or None (the
    visible prefix of the entries: K = N). Query t sees slots s < min(K, (t + 1) // m) and tokens t - window + 1 .. t.
    Returns (out [B, T, H, D] in q's dtype, mass [B, T, K] fp32 or None): mass = the attention weights of each slot
    summed over the heads (want_mass; no gradient)."""

    @staticmethod
    def forward(ctx, q, E, tok, sinks, idx, m, window, scale, want_mass):
        B, T, H, D = q.shape
        N = E.shape[1]
        E, tok = E.contiguous(), tok.contiguous()
        K = idx.shape[-1] if idx is not None else N
        out = torch.empty(B, T, H, D, device=q.device, dtype=q.dtype)
        lse = torch.empty(B, T, H, device=q.device, dtype=torch.float32)
        mass = torch.zeros(B, T, K, device=q.device, dtype=torch.float32) if want_mass else lse
        sink = sinks.float().contiguous() if sinks is not None else lse
        ii = idx if idx is not None else lse
        si = (idx.stride(0), idx.stride(1)) if idx is not None else (0, 0)
        cst = _consts(H, D, m, window, _tiles(q.device, "fwd"))
        _attn_fwd[(T, B)](q, E, tok, ii, sink, out, lse, T, K, scale * LOG2E,
                          q.stride(0), q.stride(1), q.stride(2), E.stride(0), E.stride(1), tok.stride(0), tok.stride(1), *si,
                          GATHER=idx is not None, HAS_SINK=sinks is not None, **cst)
        if want_mass:
            cm = _consts(H, D, m, window, _tiles(q.device, "mass"))
            del cm["W"], cm["BW"]
            _attn_mass[(T, B)](q, E, ii, lse, mass, T, K, scale * LOG2E, q.stride(0), q.stride(1), q.stride(2),
                               E.stride(0), E.stride(1), *si, GATHER=idx is not None, **cm)
        ctx.save_for_backward(q, E, tok, sinks, idx, out, lse)
        ctx.m, ctx.window, ctx.scale = m, window, scale
        if want_mass:
            ctx.mark_non_differentiable(mass)
            return out, mass
        return out, None

    @staticmethod
    def backward(ctx, dout, _dmass):
        q, E, tok, sinks, idx, out, lse = ctx.saved_tensors
        B, T, H, D = q.shape
        N = E.shape[1]
        K = idx.shape[-1] if idx is not None else N
        dout = dout.contiguous()
        delta = torch.empty(B, T, H, device=q.device, dtype=torch.float32)             # written by _attn_bwd
        dq = torch.empty(B, T, H, D, device=q.device, dtype=q.dtype)
        dE = torch.zeros(B, N, D, device=q.device, dtype=torch.float32)
        dtok = torch.zeros(B, T, D, device=q.device, dtype=torch.float32)
        ii = idx if idx is not None else lse
        si = (idx.stride(0), idx.stride(1)) if idx is not None else (0, 0)
        _attn_bwd[(T, B)](q, E, tok, ii, out, dout, lse, delta, dq, dE, dtok, T, K, N, ctx.scale * LOG2E, ctx.scale,
                          q.stride(0), q.stride(1), q.stride(2), E.stride(0), E.stride(1), tok.stride(0), tok.stride(1), *si,
                          GATHER=idx is not None, **_consts(H, D, ctx.m, ctx.window, _tiles(q.device, "bwd")))
        dsink = None
        if sinks is not None:                         # the sink's logit: d = -sum P_sink * delta (its value is zero)
            p_sink = torch.exp2(sinks.float() * LOG2E - lse)
            dsink = -(p_sink * delta).sum((0, 1)).to(sinks.dtype)
        return dq, dE.to(E.dtype), dtok.to(tok.dtype), dsink, None, None, None, None, None


def _consts(H, D, m, window, tiles):
    bn, bw, warps = tiles
    return dict(H=H, BH=_pow2(H), D=D, BD=_pow2(D), M=m, W=window, BN=bn, BW=bw, num_warps=warps, num_stages=1)


class SelectedScores(torch.autograd.Function):
    """The indexer scores of each query's slots, [B, T, K] fp32 (0 at unused slots), differentiable in iq [B, T, Hi,
    Di], iw [B, T, Hi] and IK [B, N, Di]; idx as for SparseAttention (None: the visible prefix, K = N). Row t is the
    query at position t0 + t (the pieces of indexer_kl start at t0 > 0)."""

    @staticmethod
    def forward(ctx, iq, iw, IK, idx, t0, m, scale):
        B, T, Hi, Di = iq.shape
        N = IK.shape[1]
        K = idx.shape[-1] if idx is not None else N
        IK = IK.contiguous()
        out = torch.empty(B, T, K, device=iq.device, dtype=torch.float32)
        ii = idx if idx is not None else out
        si = (idx.stride(0), idx.stride(1)) if idx is not None else (0, 0)
        _sel_fwd[(T, B)](iq, iw, IK, ii, out, T, K, t0, scale, iq.stride(0), iq.stride(1), iq.stride(2), iw.stride(0),
                         iw.stride(1), IK.stride(0), IK.stride(1), *si, GATHER=idx is not None, **_sel_consts(Hi, Di, m, _tiles(iq.device, "sel")))
        ctx.save_for_backward(iq, iw, IK, idx)
        ctx.m, ctx.scale, ctx.t0 = m, scale, t0
        return out

    @staticmethod
    def backward(ctx, g):
        iq, iw, IK, idx = ctx.saved_tensors
        B, T, Hi, Di = iq.shape
        N = IK.shape[1]
        K = idx.shape[-1] if idx is not None else N
        g = g.contiguous().float()
        diq = torch.empty(B, T, Hi, Di, device=iq.device, dtype=torch.float32)
        diw = torch.empty(B, T, Hi, device=iq.device, dtype=torch.float32)
        dik = torch.zeros(B, N, Di, device=iq.device, dtype=torch.float32)
        ii = idx if idx is not None else g
        si = (idx.stride(0), idx.stride(1)) if idx is not None else (0, 0)
        _sel_bwd[(T, B)](iq, iw, IK, ii, g, diq, diw, dik, T, K, N, ctx.t0, ctx.scale, iq.stride(0), iq.stride(1), iq.stride(2),
                         iw.stride(0), iw.stride(1), IK.stride(0), IK.stride(1), *si, GATHER=idx is not None,
                         **_sel_consts(Hi, Di, ctx.m, _tiles(iq.device, "sel")))
        return diq.to(iq.dtype), diw.to(iw.dtype), dik.to(IK.dtype), None, None, None, None


def _sel_consts(Hi, Di, m, tiles):
    return dict(HI=Hi, BHI=_pow2(Hi), DI=Di, BDI=_pow2(Di), M=m, BN=tiles[0], num_warps=tiles[2], num_stages=1)


def _tensor_core_index(iq):
    """Whether the indexer scores go through cuBLAS (tensor cores) + _reduce_heads: Triton's tl.dot on Volta (sm_70)
    is plain FMA code, 3-4x slower than cuBLAS's fp16 tensor-core matmul for the indexer's [T * heads, dim] x
    [dim, entries] product, even counting the extra pass over the per-head dots. The fp16 per-head dots carry fp16
    rounding (~5e-4 relative), which can only change which of nearly tied entries is chosen."""
    return iq.dtype == torch.float16 and torch.cuda.get_device_capability(iq.device)[0] < 8


@torch.no_grad()
def select(iq, iw, IK, m, top_k, scale, budget=None):
    """The indexer's choice for every query: idx [B, T, top_k] int32, query t's selected entries in ascending order
    (the top_k highest scores among the visible entries, ties to the more recent entry; every visible entry while
    there are at most top_k), -1 after the last. iq [B, T, Hi, Di], iw [B, T, Hi], IK [B, N, Di], N = T // m."""
    B, T, Hi, Di = iq.shape
    N = IK.shape[1]
    IK = IK.contiguous()
    idx = torch.full((B, T, top_k), -1, device=iq.device, dtype=torch.int32)
    budget = budget or INDEX_BUDGET
    bq, bn, warps = _tiles(iq.device, "index")
    tc = _tensor_core_index(iq)
    if tc:
        iq = iq.contiguous()
    pair_bytes = 8 + (2 * Hi if tc else 0)            # per (query, entry): fp32 scores, topk's copy, the heads' dots
    t0 = 0
    while t0 < T:
        Tc = bq                                        # the most queries whose scores fit the budget, from t0
        while Tc < T - t0 and B * 2 * Tc * max(1, min(N, (t0 + 2 * Tc) // m)) * pair_bytes <= budget:
            Tc *= 2
        Tc = min(Tc, T - t0)
        Nc = min(N, (t0 + Tc) // m)                    # entries the chunk's last query sees
        if Nc == 0:
            t0 += Tc
            continue
        S = torch.empty(B, Tc, Nc, device=iq.device, dtype=torch.float32)
        if tc:
            X = torch.matmul(iq[:, t0:t0 + Tc].reshape(B, Tc * Hi, Di), IK[:, :Nc].transpose(1, 2))   # [B, Tc * Hi, Nc]
            _reduce_heads[(triton.cdiv(Tc, 16), triton.cdiv(Nc, 128), B)](
                X, iw, S, t0, Tc, Nc, scale, iw.stride(0), iw.stride(1), HI=Hi, M=m, BQ=16, BN=128, num_warps=4)
            del X
        else:
            grid = (triton.cdiv(Tc, bq), triton.cdiv(Nc, bn), B)
            _index_scores[grid](iq, iw, IK, S, t0, Tc, Nc, scale, iq.stride(0), iq.stride(1), iq.stride(2), iw.stride(0),
                                iw.stride(1), IK.stride(0), IK.stride(1), HI=Hi, DI=Di, BDI=_pow2(Di), M=m, BQ=bq,
                                BN=bn, num_warps=warps, num_stages=1)
        S2 = S.view(B * Tc, Nc)
        if Nc > top_k:
            vk = torch.topk(S2, top_k, dim=-1, sorted=False).values.amin(-1).contiguous()   # k-th largest (-inf: fewer visible)
        else:
            vk = torch.full((B * Tc,), float("-inf"), device=iq.device)                   # every visible entry
        _select_kernel[(B * Tc,)](S2, vk, idx, t0, Tc, Nc, top_k, idx.stride(0), idx.stride(1), M=m, BN=BN_SEL,
                                  num_warps=4)
        t0 += Tc
    return idx


KL_CHUNK = 8192                                # queries per piece of the indexer loss (its [rows, top_k] temporaries)


def _kl_piece(iq, iw, IK, idx, mass, t0, m, scale):
    """(sum of KL, queries counted) of the queries t0 .. t0 + rows of the slices iq, iw, idx, mass."""
    K = mass.shape[-1]
    scores = SelectedScores.apply(iq, iw, IK, idx, t0, m, scale)
    t = t0 + torch.arange(mass.shape[1], device=mass.device)
    used = torch.arange(K, device=mass.device)[None, :] < torch.clamp((t + 1) // m, max=K)[:, None]   # [rows, K]
    total = mass.sum(-1, keepdim=True)
    has = total[..., 0] > 0
    target = mass / total.clamp_min(1e-30)
    logits = scores.masked_fill(~used, float("-inf"))
    logits = torch.where(has[..., None], logits, torch.zeros_like(logits))  # a query with no slot: no NaN in backward
    logp = torch.log_softmax(logits, -1)
    kl = torch.where(used & has[..., None], target * (torch.log(target.clamp_min(1e-30)) - logp), torch.zeros_like(target))
    return kl.sum(), has.sum()


def indexer_kl(iq, iw, IK, idx, mass, m, scale):
    """The indexer loss of one layer, (sum of KL over queries, queries counted as a tensor), as compressed._attend computes it:
    target = the slots' attention mass (summed over heads) renormalized, KL(target || softmax(indexer scores over the
    same slots)). Differentiable in iq, iw, IK only. Computed KL_CHUNK queries at a time, each piece recomputed in
    the backward (checkpoint), so only a few [KL_CHUNK, top_k] temporaries exist, not [T, top_k] ones."""
    T = mass.shape[1]
    kl, n = 0.0, 0                 # n ends as a device tensor: counting on the host would stop the stream (CUDA graphs)
    for t0 in range(0, T, KL_CHUNK):
        sl = slice(t0, min(t0 + KL_CHUNK, T))
        args = (iq[:, sl], iw[:, sl], IK, None if idx is None else idx[:, sl], mass[:, sl], t0, m, scale)
        piece, has = torch.utils.checkpoint.checkpoint(_kl_piece, *args, use_reentrant=False)
        kl, n = kl + piece, n + has
    return kl, n


def available(device):
    """Whether the kernels run on `device`: BUDGIE2_CSA_KERNEL on, Triton imported, and a tiny forward + backward
    compiled and ran there (tried once per device; a failure warns once)."""
    if not ENABLED or TRITON_ERROR is not None or device.type != "cuda":
        return False
    key = str(device)
    if key not in _STATUS:
        try:
            _isolated(_self_test, device)
            _STATUS[key] = None
        except Exception as e:      # compile errors, unsupported GPU, out of resources
            _STATUS[key] = f"{type(e).__name__}: {e}"
            warnings.warn(f"budgie2: CSA / HCA Triton kernels unusable on {key} ({_STATUS[key]}); "
                          "using the PyTorch reference (compressed.py)")
    return _STATUS[key] is None


def _isolated(fn, device):
    """fn(device) in a thread of its own. The first call of available() happens inside the model's first forward, which
    under activation checkpointing runs in torch.utils.checkpoint's saved-tensor hooks (thread-local state): the
    self-test's own backward would trip them (_StopRecomputationError), the kernels would be declared unusable in the
    original forward, and the recompute would then take another path ("a different number of tensors was saved"). A
    new thread has no such state."""
    box = []

    def run():
        try:
            if device.index is not None:
                torch.cuda.set_device(device)
            fn(device)
        except BaseException as e:
            box.append(e)

    t = threading.Thread(target=run, name="csa-kernel-self-test")
    t.start()
    t.join()
    if box:
        raise box[0]


@torch.enable_grad()
def _self_test(device):
    g = torch.Generator(device=device).manual_seed(0)
    r = lambda *s: torch.randn(*s, device=device, generator=g, dtype=torch.float16)
    B, T, H, D, m = 1, 40, 4, 16, 4
    q, E, tok = r(B, T, H, D).requires_grad_(), r(B, T // m, D).requires_grad_(), r(B, T, D).requires_grad_()
    iq, iw, IK = r(B, T, 2, 16).requires_grad_(), r(B, T, 2).requires_grad_(), r(B, T // m, 16).requires_grad_()
    idx = select(iq, iw, IK, m, 3, 0.1)
    out, mass = SparseAttention.apply(q, E, tok, None, idx, m, 8, D**-0.5, True)
    kl, _ = indexer_kl(iq, iw, IK, idx, mass, m, 0.1)
    (out.float().sum() + kl).backward()
    torch.cuda.synchronize(device)


def _common(*tensors):
    """The tensors in one dtype: the half precision (fp16 / bf16) among them if any, else fp32."""
    dtypes = {t.dtype for t in tensors}
    if len(dtypes) == 1:
        return tensors
    half = next((d for d in dtypes if d != torch.float32), torch.float32)
    return tuple(t.to(half) for t in tensors)


def attend(q, iq, iw, E, IK, tok, sinks, m, window, scale, top_k, dense, index_scale, want_aux):
    """compressed._attend for a whole sequence from position 0, through the kernels. q [B, T, H, D] rotated; iq, iw,
    IK the indexer's (None for HCA); E [B, T // m, D], tok [B, T, D] rotated. Returns (out [B, T, H, D], KL sum or
    None, queries counted)."""
    PATHS["kernel"] = PATHS.get("kernel", 0) + 1
    N = E.shape[1]
    indexed = iq is not None
    out_dtype = q.dtype
    # Under autocast the pieces can arrive in different dtypes (fp32 query from an fp32 norm weight, fp16 entries): the
    # kernels need one dtype per dot product, so everything goes to the half precision present (the reference promotes
    # to fp32 instead, so the results differ at fp16 rounding only).
    q, E, tok = _common(q, E, tok)
    if indexed:
        iq, iw, IK = _common(iq, iw, IK)
    idx = None
    if indexed and not dense and N > top_k:
        idx = select(iq.detach(), iw.detach(), IK.detach(), m, top_k, index_scale)
    want_mass = want_aux and indexed and N > 0
    out, mass = SparseAttention.apply(q, E, tok, sinks, idx, m, window, scale, want_mass)
    if not want_mass:
        return out.to(out_dtype), None, 0
    kl, n = indexer_kl(iq, iw, IK, idx, mass, m, index_scale)
    return out.to(out_dtype), kl, n
