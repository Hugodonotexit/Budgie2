"""The distillation hook (train_config.KDConfig): a Qwen3.5 teacher's next-token distributions, mapped onto Budgie's
vocabulary, pull the student towards them early in stage 1.

    loss = (1 - alpha) * CE + alpha * KD + indexer_loss_weight * indexer KL

KD is the forward cross-entropy at temperature 1 from the teacher's distribution p to the student's q over the next
token, on the teacher's top-k entries plus one bucket holding the rest of its mass:

    KD = -sum_k p_k log q_k - p_rest log q_rest,          q_rest = 1 - sum_k q_k

which is KL(p || q) between the two distributions coarsened to {top-k ids, everything else} plus the teacher's entropy
(a constant, so the gradient is the KL's). The KL is what gets logged: KD - teacher_entropy.

THE CLIENT. KDConfig.client names a module; the trainer builds its client with module.make_client(kd_cfg) if it has
one, else module.TeacherPool(addresses) (the KD component's budgie2.kd.teacher_server: one or more teacher servers,
each request split across them by speed), else module.TeacherClient(address). Either protocol works:

    client.request(ids) -> handle with .result(), or the result itself          (this trainer's interface)
    client.submit(ids) -> ticket;  client.result(ticket) -> result                (kd.teacher_server.TeacherClient)

ids: [B, T] int64 numpy, Budgie token ids, each row as the student sees it. The result is a tuple or a dict:
    ids / topk_ids   [B, T, k] int   student ids of the teacher's top entries for the token AFTER position t
    logp             [B, T, k] float the teacher's log-probabilities of those ids (mapped: vocab_map.py; -inf = none)
    logp_rest        [B, T]    float log of the teacher's remaining mass (-inf: none)
    valid            [B, T]    bool  positions the teacher scored
The trainer asks from its prefetch thread, a step ahead, so the teacher's latency overlaps training. Optionally
client.teacher_ce(windows) gives the teacher's mean held-out CE (nats per token) on eval windows [N, L] for the stop
rule, when KDConfig.teacher_ce is not set.

StubClient implements the interface without a teacher (tests, dry runs).
"""

import importlib
import math

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .train_config import piecewise

KD_CHUNK = 512      # positions whose full-vocabulary student log-probabilities exist at once (fallback loss)


def alpha_at(points, step):
    """KDConfig.alpha_points [(step, alpha)] at `step`: linear between points, held past the ends."""
    return piecewise(points, step)


class StubClient:
    """The client interface without a teacher: probability `p_true` on the true next token, the rest spread evenly over
    the next k - 1 ids and the remainder bucket. Deterministic, so runs that use it resume exactly."""

    def __init__(self, k=8, p_true=0.7, vocab_size=None):
        self.k, self.p_true, self.vocab = k, p_true, vocab_size

    def request(self, ids):
        B, T = ids.shape
        nxt = np.concatenate([ids[:, 1:], ids[:, -1:]], 1)
        vocab = self.vocab or int(ids.max()) + self.k + 1
        topk = (nxt[..., None] + np.arange(self.k)) % vocab
        each = (1.0 - self.p_true) / self.k                     # k - 1 neighbours and the rest share the remainder
        logp = np.full((B, T, self.k), np.log(each), np.float32)
        logp[..., 0] = np.log(self.p_true)
        rest = np.full((B, T), np.log(each), np.float32)
        valid = np.ones((B, T), bool)
        valid[:, -1] = False
        return topk.astype(np.int64), logp, rest, valid

    def teacher_ce(self, windows):
        return float(-np.log(self.p_true))


class _Submitted:
    """A ticket of a submit/result client, as a handle with .result()."""

    def __init__(self, client, ticket):
        self.client, self.ticket = client, ticket

    def result(self):
        return self.client.result(self.ticket)


def make_client(kd_cfg, vocab_size):
    """The KD client named by kd_cfg.client: "stub" (StubClient), or a module path: module.make_client(kd_cfg) if it has
    one, else module.TeacherPool(addresses) (several teachers, or always when the module has it), else
    module.TeacherClient(address) (one)."""
    if kd_cfg.client == "stub":
        return StubClient(k=kd_cfg.top_k, vocab_size=vocab_size)
    try:
        module = importlib.import_module(kd_cfg.client)
    except ImportError as e:
        raise ImportError(f"KD is enabled but the client module {kd_cfg.client!r} is not importable ({e}); set "
                          f"stage.kd.client to 'stub' for a dry run") from e
    if hasattr(module, "make_client"):
        return module.make_client(kd_cfg)
    addresses = []
    for a in kd_cfg.addresses:
        host, _, port = str(a).rpartition(":")
        if not host or not port:
            raise ValueError(f"stage.kd.addresses entries must be host:port, not {a!r}")
        addresses.append((host, int(port)))
    if not addresses:
        raise ValueError("KD is enabled but stage.kd.addresses names no teacher server")
    if hasattr(module, "TeacherPool"):
        return module.TeacherPool(addresses)
    if hasattr(module, "TeacherClient") and len(addresses) == 1:
        return module.TeacherClient(addresses[0])
    raise AttributeError(f"{kd_cfg.client} has no make_client, TeacherPool or (for one address) TeacherClient")


def request(client, ids, fraction=1.0, step=0, rows=None):
    """Ask `client` for the targets of ids [B, T] (int64 numpy): a handle with .result(). With fraction < 1
    (KDConfig.row_fraction: the teachers cannot keep up with every row) only ceil(fraction * B) consecutive rows are
    sent, starting where the previous step's stopped so every row position takes its turn (the KD component's
    kd_rows); the other rows come back with valid False and train on the next-token loss alone. `rows` (distinct row
    indices) names the rows to send instead (AutoRows)."""
    B = len(ids)
    if rows is None:
        rows = np.arange(B) if fraction >= 1.0 else (step * (n := min(B, math.ceil(fraction * B))) + np.arange(n)) % B
    if not len(rows):
        return _Done(_no_targets(B, ids.shape[1], 1))
    sub = ids if len(rows) == B else ids[rows]
    if hasattr(client, "request"):
        out = client.request(sub)
        handle = out if hasattr(out, "result") else _Done(out)
    else:
        handle = _Submitted(client, client.submit(sub))
    return handle if len(rows) == B else _Rows(handle, rows, B)


def _no_targets(B, T, k):
    """A result with no scored position."""
    return (np.zeros((B, T, k), np.int64), np.full((B, T, k), -np.inf, np.float32), np.zeros((B, T), np.float32),
            np.zeros((B, T), bool))


class AutoRows:
    """KDConfig.row_fraction "auto": how many of this rank's rows each step sends to the teachers.

    A step's request goes out while the step before it trains, so a step waits when the teachers need longer than a step
    for its rows. This is feedback on that wait and nothing else: every WINDOW steps, if the mean wait (each step's clipped
    at CLIP s, so that one stall does not outweigh twenty steps) is above `wait_target`, the row count shrinks by 15%; if it
    is under half the target, it grows by a quarter of a row. `rows` is a float (None until the first observation: an eighth
    of the batch); steps alternate between its floor and ceiling. A teacher joining, leaving or slowing down, a new batch
    size, depth or card count all show up in the wait. At least one row a step, at most max_fraction of the batch. Each rank
    decides for itself: the loss is weighted per token, so ranks may score different numbers of rows."""
    WINDOW, CLIP, DOWN, UP = 10, 1.0, 0.85, 0.25

    def __init__(self, wait_target, max_fraction, rows=None):
        self.wait_target, self.max_fraction, self.rows = wait_target, max_fraction, rows
        self.waits = []

    def count(self, B):
        """The (fractional) rows a step of B rows asks about."""
        rows = B / 8 if self.rows is None else self.rows
        return min(max(rows, 1.0), max(self.max_fraction * B, 1.0), B)

    def pick(self, step, B):
        """The row indices of `step`: consecutive, starting where the previous step's ended, so every row takes its turn."""
        rows = self.count(B)
        first = math.floor(step * rows)
        return (first + np.arange(math.floor((step + 1) * rows) - first)) % B

    def observe(self, wait, B):
        """`wait`: seconds a step of B rows waited for the teachers' answer."""
        self.waits.append(min(wait, self.CLIP))
        if len(self.waits) < self.WINDOW:
            return
        mean, self.waits = sum(self.waits) / len(self.waits), []
        rows = self.count(B)
        self.rows = rows * self.DOWN if mean > self.wait_target else rows + self.UP if mean < self.wait_target / 2 else rows
        self.rows = self.count(B)


class _Rows:
    """The targets of some rows of a batch as the whole batch's: the other rows have no scored position."""

    def __init__(self, handle, rows, batch_size):
        self.handle, self.rows, self.B = handle, rows, batch_size

    def result(self):
        ids, logp, rest, valid = unpack(self.handle.result())
        full = _no_targets(self.B, ids.shape[1], ids.shape[2])
        for dst, src in zip(full, (ids, logp, rest, valid)):
            dst[self.rows] = src
        return full


class _Done:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


def teacher_ce(client, windows, batch=4):
    """The teacher's mean next-token loss (nats) on eval windows [N, L] (numpy int64) for the stop rule: the client's own
    teacher_ce(windows) if it has one, else the mean of `target_logp` (the log-probability of the actual next token,
    which the KD component's teachers return) over the positions that are valid, asked through the pool like a
    training batch. NaN when the client returns no target_logp."""
    if hasattr(client, "teacher_ce"):
        try:
            return float(client.teacher_ce(windows))
        except AttributeError:      # a CachedTeacher whose live fallback has no teacher_ce (a TeacherPool): ask through it below
            pass
    total, count = 0.0, 0
    for r in range(0, len(windows), batch):
        out = request(client, windows[r:r + batch]).result()
        if not isinstance(out, dict) or "target_logp" not in out:
            return float("nan")
        t = np.asarray(out["target_logp"])[np.asarray(out["valid"], bool)].astype(np.float64)
        if not t.size and not count:          # the first request scored nothing: no teacher is up, do not ask 100 more times
            return float("nan")               # (the other ranks wait in a collective meanwhile: the NCCL timeout)
        total, count = total - float(t.sum()), count + t.size
    return total / count if count else float("nan")


def unpack(result):
    """A client's result (tuple or dict) -> (topk_ids, topk_logp, logp_rest, valid) as numpy arrays."""
    if isinstance(result, dict):
        result = (result.get("ids", result.get("topk_ids")), result["logp"], result["logp_rest"], result["valid"])
    ids, logp, rest, valid = (np.asarray(x) for x in result)
    return ids, logp, rest, valid.astype(bool)


def kd_loss(head, hidden, table, topk_ids, topk_logp, logp_rest, valid):
    """Mean KD cross-entropy (module docstring) over the valid positions, and the teacher's mean entropy there (so
    KD - entropy is the KL). hidden [N, d], topk_ids / topk_logp [N, k], logp_rest / valid [N], already aligned (row
    n = the hidden state that predicts the token the teacher scored). Uses head.kd_loss when the head has one (the KD
    component's, same arguments and quantity); else computes the student's log-probabilities from the full
    vocabulary in chunks of KD_CHUNK positions, each recomputed in backward."""
    entropy = teacher_entropy(topk_logp, logp_rest, valid)
    if hasattr(head, "kd_loss"):
        return head.kd_loss(hidden, table, topk_ids, topk_logp, logp_rest, valid), entropy
    keep = valid.nonzero().squeeze(1)
    if keep.numel() == 0:
        return hidden.sum() * 0.0, entropy
    h, ids, lp, rest = hidden[keep], topk_ids[keep].long(), topk_logp[keep].float(), logp_rest[keep].float()
    total = h.new_zeros((), dtype=torch.float32)
    fn = lambda a, b, c, d: _kd_sum(head, table, a, b, c, d)
    for s in range(0, h.shape[0], KD_CHUNK):
        args = (h[s:s + KD_CHUNK], ids[s:s + KD_CHUNK], lp[s:s + KD_CHUNK], rest[s:s + KD_CHUNK])
        total = total + (checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() and h.requires_grad
                         else fn(*args))
    return total / keep.numel(), entropy


def _kd_sum(head, table, h, ids, lp, rest):
    """Summed KD cross-entropy of a chunk of valid positions, from the full-vocabulary student log-probabilities."""
    lq = head.log_probs(h, table).float().gather(-1, ids)
    finite = torch.isfinite(lp)
    p = torch.where(finite, lp.exp(), torch.zeros_like(lp))
    top = torch.logsumexp(torch.where(finite, lq, torch.full_like(lq, float("-inf"))), -1).clamp(max=-1e-6)
    log_q_rest = torch.log(-torch.expm1(top))
    p_rest = torch.where(torch.isfinite(rest), rest.exp(), torch.zeros_like(rest))
    return (-(p * torch.where(finite, lq, torch.zeros_like(lq))).sum(-1) - p_rest * log_q_rest).sum()


@torch.no_grad()
def teacher_entropy(topk_logp, logp_rest, valid):
    """Mean entropy of the teacher's (k + 1)-way distribution over the valid positions."""
    lp, rest = topk_logp.float(), logp_rest.float()
    plogp = lambda x: torch.where(torch.isfinite(x), x.exp() * x, torch.zeros_like(x))
    ent = -(plogp(lp).sum(-1) + plogp(rest))
    return torch.where(valid, ent, torch.zeros_like(ent)).sum() / valid.sum().clamp_min(1)


def targets_for(result, rows, labels, device):
    """The KD tensors of micro-batch rows `rows` (a slice), aligned with the student's predictions: position t of a
    row predicts token t + 1, so the last position (whose next token is outside the window) is dropped, and a position
    counts only if the teacher scored it and token t + 1 gets loss (labels [n, T], -100 = ignored).
    Returns flat (topk_ids [N, k], topk_logp [N, k], logp_rest [N], valid [N]) on `device`, N = n * (T - 1)."""
    ids, logp, rest, valid = (x[rows] for x in result)
    k = ids.shape[-1]
    to = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dt, non_blocking=True)
    ok = to(valid[:, :-1], torch.bool) & (labels[:, 1:] >= 0)
    return (to(ids[:, :-1], torch.long).reshape(-1, k), to(logp[:, :-1], torch.float32).reshape(-1, k),
            to(rest[:, :-1], torch.float32).reshape(-1), ok.reshape(-1))
