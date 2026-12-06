"""Muon (Keller Jordan, 2024) and NorMuon: the update of a 2-D weight is the orthogonalized Nesterov momentum of its gradient
(NorMuon: with a per-neuron second-moment normalization on top, `normuon_direction`).

    m <- beta m + (1 - beta) g                         one momentum buffer per matrix (beta 0.95)
    c  = beta m + (1 - beta) g                         Nesterov
    U  = NewtonSchulz5(c)                              ~ the orthogonal polar factor U V^T of c = U S V^T
    W <- W (1 - lr wd) - lr * scale(rows, cols) * U    decoupled weight decay

scale (TrainConfig.muon_scale):
    "rms"    muon_rms_scale * sqrt(max(rows, cols)): the update's RMS is muon_rms_scale (0.2), about AdamW's, so one
             LR serves the Muon and the AdamW parameters (Moonlight, Liu et al. 2025);
    "shape"  sqrt(max(1, rows / cols)) for W [rows = out, cols = in] (Keller Jordan's recipe; LR ~0.02).

Newton-Schulz uses Keller Jordan's quintic coefficients, five iterations, on the matrix normalized to Frobenius norm 1
(so its spectral norm is <= 1) and transposed to be wide. Matrices of the same shape are orthogonalized together as
one batch of matmuls (`newton_schulz` takes [..., rows, cols]), which is what makes ~1,000 matrices per step cheap.

Precision (docs/training.md, measured on a V100 for Budgie 2's shapes): fp16 iterations with fp32 accumulation run
on the tensor cores; the result's deviation from the fp32 iteration is far below the iteration's own distance from
the exact polar factor (its singular values land in ~[0.7, 1.2] by design), so fp16 is the default (muon_ns_dtype).
"""

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(c, steps=5, dtype=torch.float16, eps=1e-7):
    """The approximate orthogonal polar factor of every matrix of c [..., rows, cols], computed in `dtype`, returned as
    fp32."""
    a, b, k = NS_COEFFS
    X = c.float()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    X = X.to(dtype)
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + k * (A @ A)) @ X
    return (X.mT if tall else X).float()


def normuon_direction(O, v, beta2=0.95, eps=1e-8):
    """NorMuon (Li, Liu, Liang, Chen, Zhao 2025, arXiv 2510.05491, Algorithm 1) on the orthogonalized updates O
    [..., rows, cols] (newton_schulz output, fp32): a per-neuron (row) second moment of the update

        v <- beta2 v + (1 - beta2) mean_cols(O * O)            v [..., rows], updated in place, starts at zero
        O_hat = O / (sqrt(v) + eps)

    makes every output neuron's update the same size over time (the rows of an orthogonalized update are not equally
    long), and O_hat is then rescaled to the Frobenius norm of O, so the update has Muon's size and one learning rate
    serves both (the paper rescales to the Moonlight norm 0.2 sqrt(rows cols) instead, which is what muon_scale "rms" asks
    of Muon here as well). Applied after the orthogonalization, the paper's default. No bias correction: the rescale
    removes the first steps' small v. Returns O_hat, same shape."""
    v.mul_(beta2).add_((O * O).mean(dim=-1), alpha=1 - beta2)
    Oh = O / (v.sqrt().unsqueeze(-1) + eps)
    return Oh * (O.norm(dim=(-2, -1), keepdim=True) / (Oh.norm(dim=(-2, -1), keepdim=True) + 1e-30))


def update_scale(shape, mode, rms_scale):
    """The factor on U for a matrix of `shape` (rows, cols) (module docstring)."""
    rows, cols = shape
    if mode == "rms":
        return rms_scale * max(rows, cols) ** 0.5
    if mode == "shape":
        return max(1.0, rows / cols) ** 0.5
    raise ValueError(f"muon_scale must be 'rms' or 'shape', not {mode!r}")


def batches(items, limit):
    """`items` [(key, numel, x)] grouped by key, in first-seen order, each group cut into runs of at most `limit`
    elements (at least one item each): the batches newton_schulz runs."""
    groups = {}
    for key, n, x in items:
        groups.setdefault(key, []).append((n, x))
    out = []
    for run in groups.values():
        cur, size = [], 0
        for n, x in run:
            if cur and size + n > limit:
                out.append(cur)
                cur, size = [], 0
            cur.append(x)
            size += n
        out.append(cur)
    return out
