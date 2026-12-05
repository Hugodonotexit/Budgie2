"""Linear-attention recurrences (from Budgie 1's retention branch; Budgie 2 uses KDA, see kda.py). Three rules:

"gated_delta": Gated DeltaNet, see gated_delta_reference below; per-token decay and
write strength, and the delta rule replaces the value stored at a key instead of adding to it.

"kda" (Kimi Delta Attention): Gated DeltaNet with the decay per key channel instead of per head, see
kda_reference below; the state's rows (keys) forget at their own rates.

"retention": fixed-decay RetNet-style retention.
Per head, with decay lambda = ln2 / half_life and gamma = exp(-lambda) (fixed, not learned):

    S_t = gamma * S_{t-1} + (1 - gamma) * k_t v_t^T           fp32, zeroed at a document start
    o_t = q_t^T S_t / (1 - gamma^{n_t})                       n_t = tokens since the document start, t included

Dividing by (1 - gamma^n) turns S into a weighted average, so its scale stays bounded at any position
(unnormalized it would reach about 1e5 * |v| at a 64k half-life, past fp16's range). q and k are L2-
normalized. `retention_reference` is the token-by-token fp64 oracle; `retention_chunked` computes the same
thing `chunk` tokens at a time with every exponent <= 0.
"""

import functools
import math
import os

import torch
import torch.nn.functional as F

from . import kernels
if False:   # never runs: transformers copies only `from .x import` modules next to a saved checkpoint (save_pretrained)
    from .gated_delta_manual import __doc__ as _gated_delta_manual_doc  # noqa: F401
    from .kda_manual import __doc__ as _kda_manual_doc  # noqa: F401


def document_positions(is_bos, prev=None, valid=None):
    """1-based position of every token within its document: [B, T] int64.

    Counted from the last document start (`is_bos`) at or before the token, or from the start of the
    sequence if there has been none; `prev` [B] is the position of the last token of an earlier call
    (a cache), so a document continues across calls. Padding (`valid` False) is not counted and gets 0.
    Tokens j <= i are in the same document exactly when i - j < doc_pos[i]. With no ids at all
    (`inputs_embeds`), pass an all-False `is_bos`: the sequence is then one document."""
    valid = torch.ones_like(is_bos) if valid is None else valid.bool()
    count = valid.long().cumsum(1)  # real tokens so far in this call, 1-based
    last_start = torch.cummax(torch.where(is_bos & valid, count, torch.zeros_like(count)), dim=1).values
    prev = torch.zeros(is_bos.shape[0], dtype=torch.long, device=is_bos.device) if prev is None else prev.long()
    pos = torch.where(last_start > 0, count - last_start + 1, prev[:, None] + count)
    return torch.where(valid, pos, torch.zeros_like(pos))


def retention_reference(q, k, v, lam, doc_pos, S_init=None):
    """Token-by-token fp64 oracle. q, k: [B, T, H, dk]; v: [B, T, H, dv]; lam: [H]; doc_pos: [B, T].
    Returns (o [B, T, H, dv], S [B, H, dk, dv]). S is zeroed at every token with doc_pos == 1."""
    q, k, v, lam = (t.double() for t in (q, k, v, lam))
    B, T, H, dk = q.shape
    S = torch.zeros(B, H, dk, v.shape[-1], dtype=torch.float64, device=q.device) if S_init is None else S_init.double().clone()
    gamma, one_minus_gamma = torch.exp(-lam), -torch.expm1(-lam)
    out = []
    for t in range(T):
        S = torch.where((doc_pos[:, t] == 1)[:, None, None, None], torch.zeros_like(S), S)
        S = gamma[None, :, None, None] * S + one_minus_gamma[None, :, None, None] * k[:, t, :, :, None] * v[:, t, :, None, :]
        n = doc_pos[:, t].double().clamp_min(1)[:, None]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S) / (-torch.expm1(-lam[None, :] * n))[..., None])
    return torch.stack(out, 1), S


def _chunk_terms(q, k, v, dp, lam):
    """Everything about a batch of chunks that does not depend on the state carried into it. Shapes
    [B, n, L, H, d] for q, k, v and [B, n, L] for dp (n chunks of L tokens). Returns
        O_intra  [B, n, L, H, dv]  the within-chunk part of the output, not yet divided by 1 - gamma^n
        cross_w  [B, n, L, H]      weight of q_i^T S_prev: e^{-lam (i+1)}, or 0 for tokens outside the carried document
        denom    [B, n, L, H]      1 - gamma^{n_i}
        U        [B, n, H, dk, dv] what the chunk adds to the state
        a        [B, n, H]         factor the incoming state is multiplied by (0 if the chunk ends in a new document)."""
    L, dev, dt = q.shape[2], q.device, q.dtype
    one_minus_gamma = -torch.expm1(-lam)  # 1 - gamma, without cancellation
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    allowed = (lag >= 0) & (lag < dp[..., :, None])                                       # j <= i and the same document, [B, n, L, L]
    decay = torch.exp(-lam[:, None, None] * lag.clamp_min(0).to(dt))                      # [H, L, L]
    A = torch.einsum("bnihd,bnjhd->bnhij", q, k) * (decay * one_minus_gamma[:, None, None])[None, None] * allowed[:, :, None]
    O_intra = torch.einsum("bnhij,bnjhv->bnihv", A, v)
    cont = dp > (i + 1)                                                                   # in the document that spans into this chunk
    cross_w = torch.exp(-lam * (i + 1).to(dt)[:, None]) * cont[..., None]
    denom = -torch.expm1(-lam * dp.to(dt).clamp_min(1)[..., None])
    weight = one_minus_gamma * torch.exp(-lam * (L - 1 - i).to(dt)[:, None])              # [L, H]
    in_last_doc = (L - 1 - i) < dp[..., L - 1:L]                                          # [B, n, L]
    U = torch.einsum("bnjhd,bnjhv->bnhdv", k * (weight * in_last_doc[..., None])[..., None], v)
    a = torch.exp(-lam * L) * cont[:, :, L - 1, None]
    return O_intra, cross_w, denom, U, a


def _run_chunks(q, k, v, dp, lam, S):
    """Chunk terms for all n chunks at once, then the only sequential part: S_c = a_c S_{c-1} + U_c,
    one fused op per chunk. Returns (o [B, n*L, H, dv], S after the last chunk)."""
    O_intra, cross_w, denom, U, a = _chunk_terms(q, k, v, dp, lam)
    n = U.shape[1]
    a = a[..., None, None]
    prev = []
    for c in range(n):
        prev.append(S)
        S = torch.addcmul(U[:, c], a[:, c], S)
    prev = torch.stack(prev, 1)                                                           # state entering each chunk, [B, n, H, dk, dv]
    O = (O_intra + cross_w[..., None] * torch.einsum("bnihd,bnhdv->bnihv", q, prev)) / denom[..., None]
    return O.flatten(1, 2), S


def retention_chunked(q, k, v, lam, doc_pos, S_init=None, chunk=64):
    """The same recurrence, `chunk` tokens at a time; same arguments and results as retention_reference.

    Within a chunk (i, j = 0 .. L-1, every exponent <= 0):
        cross:  O_i  = e^{-lam (i+1)} q_i^T S_prev            only for tokens in the previous chunk's last document
        intra:  O_i += sum_{j<=i, same doc} (1-gamma) e^{-lam (i-j)} (q_i . k_j) v_j
        state:  S    = e^{-lam L} S_prev + sum_{j in the chunk's last doc} (1-gamma) e^{-lam (L-1-j)} k_j v_j^T
    S_prev is kept only if the chunk's last token is in that same document. Only the S recurrence runs
    chunk after chunk; every other term is computed for all chunks at once. The `T % chunk` tokens left
    over form one shorter chunk of their own -- never padded, so nothing spurious enters a carried state."""
    B, T, H, dk = q.shape
    dv, dt = v.shape[-1], q.dtype
    lam = lam.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            o, S = _run_chunks(q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk), v[:, lo:hi].reshape(B, n, L, H, dv),
                               doc_pos[:, lo:hi].reshape(B, n, L), lam, S)
            outs.append(o)
    return torch.cat(outs, 1), S


# ---------------------------------------------------------------------------
# Gated DeltaNet (lin_rule = "gated_delta")
# ---------------------------------------------------------------------------
#
# Per head, with a per-token decay alpha_t = exp(-lam_t) and write strength beta_t in (0, 1):
#
#     S_t = alpha_t S_{t-1} + beta_t k_t (v_t - alpha_t S_{t-1}^T k_t)^T  =  alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
#     o_t = q_t^T S_t
#
# S [dk, dv] maps a key to a value. Writing v_t at k_t first removes what S already returns for k_t (the delta
# rule), so a new value replaces the old one at that key instead of adding to it. With |k| = 1 and beta <= 1 every
# step is a contraction plus a bounded write, so S stays bounded with no normalization.


def gated_delta_reference(q, k, v, lam, beta, doc_pos, S_init=None):
    """Token-by-token fp64 oracle. q, k: [B, T, H, dk]; v: [B, T, H, dv]; lam, beta: [B, T, H]; doc_pos: [B, T].
    Returns (o [B, T, H, dv], S [B, H, dk, dv]). S is zeroed at every token with doc_pos == 1."""
    q, k, v, lam, beta = (t.double() for t in (q, k, v, lam, beta))
    B, T, H, dk = q.shape
    S = torch.zeros(B, H, dk, v.shape[-1], dtype=torch.float64, device=q.device) if S_init is None else S_init.double().clone()
    out = []
    for t in range(T):
        S = torch.where((doc_pos[:, t] == 1)[:, None, None, None], torch.zeros_like(S), S)
        S = torch.exp(-lam[:, t])[..., None, None] * S
        kt = k[:, t]
        err = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)                             # what to write minus what is there
        S = S + beta[:, t][..., None, None] * kt[..., :, None] * err[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


# The chunked Gated DeltaNet's matmuls in a lower precision (2026-11-29, for the V100: fla's kernel is slow on sm_70, so
# the branch runs this PyTorch path, whose fp32 matmuls miss the tensor cores). BUDGIE2_BRANCH_MM=fp16: the six chunk
# products and Q_eff @ S_prev take fp16 operands (fp32 accumulation in cuBLAS, result back to fp32); the decays, masks,
# the triangular solve and the state recurrence S = M S + N stay fp32. That is about the precision fla gets on the PC,
# where Triton runs these fp32 dots as TF32 (10-bit mantissa, as fp16). Unset: everything in the input dtype, as before.
# BUDGIE2_BRANCH_COMPILE=1: the chunk terms (element-wise work on [.., L, L] tensors) through torch.compile.
# The fast KDA training path is ON by default for CUDA inputs (Budgie 2, 2026-12-05); every switch below is also an
# environment variable, set to 0 / "" to fall back. CPU and decoding with a cache always use the plain fp32 path.
#   BUDGIE2_BRANCH_MANUAL=1     hand-written backward (kda_manual.py): raw projections in, only they kept for backward
#   BUDGIE2_BRANCH_FUSED=1      fused CUDA chunk kernels (fused/kda) for full 128-token chunks of fp16 heads of 128
#   BUDGIE2_BRANCH_MM=fp16      matmul operands in fp16, accumulated in fp32 (tensor cores); "bf16" or "" also possible
#   BUDGIE2_BRANCH_INV=1        (I + A)^-1 once per chunk, then matmuls (gated_delta_manual.py)
#   BUDGIE2_BRANCH_SCAN=triton  the chunk-to-chunk state recurrence as one Triton kernel (state_scan.py)
# What stays fp32 whatever the switches: the per-channel cumulative log decay and its exp (16-bit rounds a per-token
# decay of a long half-life to exactly 1), the triangular solve, the carried state and every matmul's accumulator.
# Measured by emulation on the CPU (tests/test_kda.py): fp16 matmul inputs and an fp16 carried state cost ~5e-4
# relative RMS output error; bf16 ~4e-3.
CHUNK_MM_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(os.environ.get("BUDGIE2_BRANCH_MM", "fp16"))
CHUNK_COMPILE = os.environ.get("BUDGIE2_BRANCH_COMPILE", "0") == "1"
# BUDGIE2_BRANCH_MANUAL=1 (2026-12-04, gdn_v100 project): the chunks as one autograd.Function with a hand-written
# backward (gated_delta_manual.py; gradcheck + fp64 reference exact). On by default for CUDA inputs (see above).
CHUNK_MANUAL = os.environ.get("BUDGIE2_BRANCH_MANUAL", "1") == "1"


def _mm(a, b):
    """a @ b, in CHUNK_MM_DTYPE when set (and the inputs are on a GPU), returned in a's dtype."""
    if CHUNK_MM_DTYPE is None or not a.is_cuda:
        return a @ b
    return (a.to(CHUNK_MM_DTYPE) @ b.to(CHUNK_MM_DTYPE)).to(a.dtype)


def _gated_delta_chunk_terms(q, k, v, dp, lam, beta):
    """Everything about a batch of chunks that does not depend on the state carried into it. q, k [B, n, L, H, dk],
    v [B, n, L, H, dv], dp [B, n, L], lam and beta [B, n, L, H]. With c_i the within-chunk cumulative log decay
    (Gamma_i = e^{c_i}) and r_ij = e^{c_i - c_j} for j <= i in the same document (0 otherwise), the per-token write
    u_i = beta_i (v_i - Gamma_i k_i^T S_prev - sum_{j<i} r_ij (k_j . k_i) u_j) is a unit lower-triangular system
    (I + A) U = beta V - beta Gamma K S_prev. Splitting it into U = Uv - W S_prev gives, all independent of S_prev:
        O_intra [B, n, H, L, dv]    P Uv, with P_ij = r_ij (q_i . k_j)
        Q_eff   [B, n, H, L, dk]    Gamma q - P W:  o = O_intra + Q_eff S_prev
        M       [B, n, H, dk, dk]   Gamma_L I - K~^T W  and
        N       [B, n, H, dk, dv]   K~^T Uv:  S_next = M S_prev + N, with K~_j = (Gamma_L / Gamma_j) k_j
    Every exponent is <= 0. Gamma (on S_prev) is 0 for tokens outside the document carried into the chunk, and K~
    covers only the chunk's last document, so a document start cuts the chain exactly as in the reference."""
    L, dev, dt = q.shape[2], q.device, q.dtype
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    same = (lag >= 0) & (lag < dp[..., :, None])                                         # j <= i and the same document, [B, n, L, L]
    c = (-lam).cumsum(2).transpose(2, 3)                                                  # [B, n, H, L]
    r = (c[..., :, None] - c[..., None, :]).masked_fill(~same[:, :, None], float("-inf")).exp()   # [B, n, H, L, L]
    qT, kT, vT = q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3)                  # [B, n, H, L, d]
    bT = beta.transpose(2, 3)                                                             # [B, n, H, L]
    A = (bT[..., :, None] * r * _mm(kT, kT.transpose(-1, -2))).tril(-1)                  # strictly below the diagonal
    P = r * _mm(qT, kT.transpose(-1, -2))
    cont = (dp > (i + 1))[:, :, None]                                                     # [B, n, 1, L]: in the carried document
    gam = c.exp() * cont                                                                  # [B, n, H, L]
    eye = torch.eye(L, device=dev, dtype=dt)
    rhs = torch.cat([bT[..., None] * vT, (bT * gam)[..., None] * kT], -1)
    X = torch.linalg.solve_triangular(A + eye, rhs, upper=False, unitriangular=True)
    Uv, W = X.split([vT.shape[-1], kT.shape[-1]], -1)
    O_intra = _mm(P, Uv)
    Q_eff = gam[..., None] * qT - _mm(P, W)
    in_last = ((L - 1 - i) < dp[..., L - 1:L])[:, :, None]                                # [B, n, 1, L]: in the chunk's last document
    Kt = ((c[..., L - 1:] - c).exp() * in_last)[..., None] * kT                           # [B, n, H, L, dk]
    a = (c[..., L - 1].exp() * cont[..., L - 1])[..., None, None]                         # [B, n, H, 1, 1]
    M = a * torch.eye(kT.shape[-1], device=dev, dtype=dt) - _mm(Kt.transpose(-1, -2), W)
    N = _mm(Kt.transpose(-1, -2), Uv)
    return O_intra, Q_eff, M, N


@functools.cache
def _compiled_chunk_terms():
    return torch.compile(_gated_delta_chunk_terms, dynamic=False)


def _gated_delta_run_chunks(q, k, v, dp, lam, beta, S):
    """Chunk terms for all n chunks at once, then the only sequential part, S_c = M_c S_{c-1} + N_c.
    Returns (o [B, n*L, H, dv], S after the last chunk)."""
    if CHUNK_MANUAL:
        from . import gated_delta_manual
        return gated_delta_manual.run_chunks(q, k, v, dp, lam, beta, S)
    terms = _compiled_chunk_terms() if CHUNK_COMPILE and q.is_cuda else _gated_delta_chunk_terms
    return _scan_terms(*terms(q, k, v, dp, lam, beta), S)


def _scan_terms(O_intra, Q_eff, M, N, S):
    """The only sequential part, S_c = M_c S_{c-1} + N_c, then the outputs. Returns (o [B, n*L, H, dv], last S)."""
    prev = []
    # unbind, not M[:, c] / N[:, c] (2026-12-04): each indexing's backward is a full-size zero tensor with one slice filled,
    # summed over the chunks (fp32 fill + add ~20 of 54 ms of a stage-4 branch fwd+bwd on the V100); unbind's backward is
    # one stack. Same values and gradients.
    for Mc, Nc in zip(M.unbind(1), N.unbind(1)):
        prev.append(S)
        S = torch.baddbmm(Nc.flatten(0, 1), Mc.flatten(0, 1), S.flatten(0, 1)).view_as(S)
    prev = torch.stack(prev, 1)                                                           # state entering each chunk, [B, n, H, dk, dv]
    O = O_intra + _mm(Q_eff, prev)                                                        # [B, n, H, L, dv]
    return O.transpose(2, 3).flatten(1, 2), S


def gated_delta_chunked(q, k, v, lam, beta, doc_pos, S_init=None, chunk=64):
    """The Gated DeltaNet recurrence `chunk` tokens at a time; same arguments and results as gated_delta_reference.
    Within a chunk it solves one L x L unit-triangular system per head (the WY form of the delta rule), so the
    cost and memory per chunk grow with chunk^2. As in retention_chunked, the `T % chunk` tokens left over form
    one shorter chunk of their own."""
    B, T, H, dk = q.shape
    dv, dt = v.shape[-1], q.dtype
    lam, beta = lam.to(dt), beta.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            o, S = _gated_delta_run_chunks(q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk),
                                           v[:, lo:hi].reshape(B, n, L, H, dv), doc_pos[:, lo:hi].reshape(B, n, L),
                                           lam[:, lo:hi].reshape(B, n, L, H), beta[:, lo:hi].reshape(B, n, L, H), S)
            outs.append(o)
    return torch.cat(outs, 1), S


# ---------------------------------------------------------------------------
# Kimi Delta Attention (lin_rule = "kda", 2026-12-05)
# ---------------------------------------------------------------------------
#
# Gated DeltaNet with a diagonal decay: per token, head AND key channel, alpha_t = exp(-lam_t), lam_t [dk]:
#
#     S_t = Diag(alpha_t) S_{t-1} + beta_t k_t (v_t - k_t^T Diag(alpha_t) S_{t-1})^T,    o_t = q_t^T S_t
#
# Row c of S (key channel c) forgets at its own rate. With every channel of a head at the same lam this is exactly
# gated_delta_reference. The chunked form is _gated_delta_chunk_terms' with the scalar decays turned into diagonals;
# the one new piece is the pairwise decay e^{g_i - g_j} (g = within-chunk cumulative log decay, per channel) inside
# q_i . k_j and k_i . k_j, which no longer factors out of the dot product. It is folded into the operands instead,
# relative to the chunk's middle token m: (q_i e^{g_i - g_m}) . (k_j e^{g_m - g_j}). Each factor can exceed 1 but
# their product is the true decay (<= 1 for j <= i); with lam capped at KDA_LAM_MAX per token, no factor passes
# e^{KDA_LAM_MAX * chunk / 2} = e^80 at chunk 128, inside fp32 (e^88), so those two products run in fp32 (at least);
# entries with j > i are masked. Measured on the stage-4 Gated DeltaNet at step 13,250 (gdn_v100/kda/probe_lam.py, 6
# held-out windows): per-token lam up to 0.30 (p99.99 0.27, block 0), at most 13.2 summed over 64 tokens, i.e. factors
# up to e^13 (fp16 would overflow) and a cap 4x above the largest decay seen, so the conversion is exact.
KDA_LAM_MAX = 1.25


def kda_reference(q, k, v, lam, beta, doc_pos, S_init=None):
    """Token-by-token fp64 oracle. q, k: [B, T, H, dk]; v: [B, T, H, dv]; lam: [B, T, H, dk]; beta: [B, T, H];
    doc_pos: [B, T]. Returns (o [B, T, H, dv], S [B, H, dk, dv]). S is zeroed at every token with doc_pos == 1."""
    q, k, v, lam, beta = (t.double() for t in (q, k, v, lam, beta))
    B, T, H, dk = q.shape
    S = torch.zeros(B, H, dk, v.shape[-1], dtype=torch.float64, device=q.device) if S_init is None else S_init.double().clone()
    out = []
    for t in range(T):
        S = torch.where((doc_pos[:, t] == 1)[:, None, None, None], torch.zeros_like(S), S)
        S = torch.exp(-lam[:, t])[..., None] * S                                         # row c by its own decay
        kt = k[:, t]
        err = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)
        S = S + beta[:, t][..., None, None] * kt[..., :, None] * err[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


def _kda_chunk_terms(q, k, v, dp, lam, beta):
    """_gated_delta_chunk_terms with a per-channel decay: q, k [B, n, L, H, dk], v [B, n, L, H, dv], dp [B, n, L],
    lam [B, n, L, H, dk], beta [B, n, L, H]. Same results (O_intra, Q_eff, M, N), with Gamma_i = Diag(e^{g_i}):
        u_i = beta_i (v_i - k_i^T Gamma_i S_prev - sum_{j<i} (k_i^T Gamma_i Gamma_j^-1 k_j) u_j)
        o_i = q_i^T Gamma_i S_prev + sum_{j<=i} (q_i^T Gamma_i Gamma_j^-1 k_j) u_j
        S_next = Gamma_L S_prev + sum_j Gamma_L Gamma_j^-1 k_j u_j^T    (each only within the carried / last document)."""
    L, dev, dt = q.shape[2], q.device, q.dtype
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    same = ((lag >= 0) & (lag < dp[..., :, None]))[:, :, None]                          # [B, n, 1, L, L]
    g = (-lam).cumsum(2).transpose(2, 3)                                                  # [B, n, H, L, dk], <= 0, falling
    qT, kT, vT = q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3)                  # [B, n, H, L, d]
    bT = beta.transpose(2, 3)                                                             # [B, n, H, L]
    gm = g[..., L // 2:L // 2 + 1, :]                                                     # the middle token's, [B, n, H, 1, dk]
    hi = torch.promote_types(dt, torch.float32)                                           # fp32 at least: factors up to e^80
    up, down = (g - gm).to(hi).exp(), (gm - g).to(hi).exp()
    kj = (kT.to(hi) * down).transpose(-1, -2)                                             # k_j e^{g_m - g_j}, as [.., dk, L]
    zero = torch.zeros((), device=dev, dtype=dt)
    KK = ((kT.to(hi) * up) @ kj).to(dt)                                                   # k_i^T Gamma_i Gamma_j^-1 k_j
    QK = ((qT.to(hi) * up) @ kj).to(dt)
    A = torch.where(same & (lag > 0), bT[..., :, None] * KK, zero)                        # strictly below the diagonal
    P = torch.where(same, QK, zero)
    cont = (dp > (i + 1))[:, :, None, :, None]                                            # [B, n, 1, L, 1]: in the carried document
    gam = g.exp() * cont                                                                  # [B, n, H, L, dk]
    eye = torch.eye(L, device=dev, dtype=dt)
    rhs = torch.cat([bT[..., None] * vT, bT[..., None] * gam * kT], -1)
    X = torch.linalg.solve_triangular(A + eye, rhs, upper=False, unitriangular=True)
    Uv, W = X.split([vT.shape[-1], kT.shape[-1]], -1)
    O_intra = _mm(P, Uv)
    Q_eff = gam * qT - _mm(P, W)
    in_last = ((L - 1 - i) < dp[..., L - 1:L])[:, :, None, :, None]                       # [B, n, 1, L, 1]: in the chunk's last document
    Kt = ((g[..., L - 1:, :] - g).exp() * in_last) * kT                                   # [B, n, H, L, dk]
    a = g[..., L - 1, :].exp() * cont[..., L - 1, :]                                      # [B, n, H, dk]
    M = torch.diag_embed(a) - _mm(Kt.transpose(-1, -2), W)
    N = _mm(Kt.transpose(-1, -2), Uv)
    return O_intra, Q_eff, M, N


@functools.cache
def _compiled_kda_terms():
    return torch.compile(_kda_chunk_terms, dynamic=False)


def kda_chunked(q, k, v, lam, beta, doc_pos, S_init=None, chunk=64):
    """The KDA recurrence `chunk` tokens at a time; same arguments and results as kda_reference (the `T % chunk`
    tokens left over form one shorter chunk). lam is capped at KDA_LAM_MAX per token (see above)."""
    B, T, H, dk = q.shape
    dv, dt = v.shape[-1], q.dtype
    lam, beta = lam.to(dt).clamp(max=KDA_LAM_MAX), beta.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    terms_fn = _compiled_kda_terms() if CHUNK_COMPILE and q.is_cuda else _kda_chunk_terms
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            terms = terms_fn(q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk),
                             v[:, lo:hi].reshape(B, n, L, H, dv), doc_pos[:, lo:hi].reshape(B, n, L),
                             lam[:, lo:hi].reshape(B, n, L, H, dk), beta[:, lo:hi].reshape(B, n, L, H))
            o, S = _scan_terms(*terms, S)
            outs.append(o)
    return torch.cat(outs, 1), S


def gated_delta_fla(q, k, v, lam, beta, doc_pos, S_init=None, backend=None):
    """gated_delta_chunked through flash-linear-attention's chunk_gated_delta_rule (kernels.py, "gated_delta"): same
    arguments and results up to rounding. No padding (every doc_pos >= 1). The rows are laid end to end and every
    document is one variable-length sequence (cu_seqlens), so a document start resets the state exactly; fla takes
    the decay as a natural log (g = -lam) and is told not to scale q (scale 1). `backend` replaces fla's function
    (tests). One small device-to-host copy per call, for the document starts."""
    backend = backend or kernels.fla_chunk_gated_delta_rule
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    starts = doc_pos == 1
    starts[:, 0] = True                                                                  # every row starts a sequence
    cu_cpu = torch.cat([starts.flatten().cpu().nonzero().squeeze(1), torch.tensor([B * T])])
    cu = cu_cpu.to(q.device, non_blocking=True)
    N = cu_cpu.numel() - 1
    first = torch.searchsorted(cu_cpu[:-1], torch.arange(B) * T)                         # each row's first sequence
    last = torch.cat([first[1:], torch.tensor([N])]) - 1                                 # ... and its last
    h0 = None
    if S_init is not None:                                                               # into each row's first sequence,
        keep = (doc_pos[:, 0] != 1).to(S_init.dtype)[:, None, None, None]                # unless the row starts a document
        h0 = S_init.new_zeros(N, H, dk, dv).index_copy(0, first.to(q.device), S_init * keep)
    flat = lambda t: t.reshape(1, B * T, *t.shape[2:])
    o, S_all = backend(flat(q), flat(k), flat(v), flat(-lam), flat(beta), scale=1.0, initial_state=h0,
                       output_final_state=True, cu_seqlens=cu, cu_seqlens_cpu=cu_cpu)
    # index_select, not S_all[last]: same values and gradients, but advanced indexing's backward is a sorted index_put
    # with accumulation (indexing_backward_kernel, ~0.3 s per call on the V100 at [sequences, 32, 128, 128] fp32);
    # index_select's is a plain index_add (`last` has no repeats)
    return o.reshape(B, T, H, dv), S_all[last.to(q.device)]


@torch.compiler.disable
def _recurrence(q, k, v, lam, beta, doc_pos, S_init, chunk, fla_ok, raw=False):
    """The branch's recurrence, kept out of torch.compile (a compiled branch, train.py COMPILE_BRANCH, becomes two
    graphs around it): fla's kernel reads the document starts back to the host and is its own Triton autograd
    function, and the PyTorch chunked fallbacks run as before. `beta` None: plain retention (lam is lam_h)."""
    if raw:                                                                              # q, k, v not yet normalized
        if isinstance(lam, tuple) or lam.dim() == q.dim():                               # KDA (2026-12-05; gate parts)
            from . import kda_manual
            if isinstance(lam, tuple):
                lam = kda_manual.KDAGate(*lam)
            return kda_manual.kda_chunked_manual(q, k, v, lam, beta, doc_pos, S_init, chunk, 1e-6)
        from . import gated_delta_manual
        return gated_delta_manual.gated_delta_chunked_raw(q, k, v, lam, beta, doc_pos, S_init, chunk, 1e-6)
    if beta is None:
        return retention_chunked(q, k, v, lam, doc_pos, S_init, chunk)
    if lam.dim() == q.dim():                                                             # per channel: KDA (no fla, no fused path)
        return kda_chunked(q, k, v, lam, beta, doc_pos, S_init, chunk)
    if fla_ok and kernels.use("gated_delta", q):
        return gated_delta_fla(q, k, v, lam, beta, doc_pos, S_init)
    return gated_delta_chunked(q, k, v, lam, beta, doc_pos, S_init, chunk)
