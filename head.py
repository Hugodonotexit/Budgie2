"""The output head: an adaptive softmax tied to the input tables."""

import functools

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .kernels import IGNORE, linear_cross_entropy, use
from .configuration_budgie2 import Budgie2Config
from .embeddings import AdaptiveInput

LOSS_CHUNK = 2048  # tokens whose vocabulary logits exist at the same time when computing the loss
KD_CHUNK = 512     # rows of the distillation loss's first-cluster part at a time: [rows, 12,291] fp32 logits plus the soft-cap's saved tensors
KD_TAIL_LOGITS = 11_000_000   # logits of a tail cluster's part at a time (rows x cluster width): 128 rows of the 87,127-row last
                   # cluster, 390 of the 28,672-row second, 900 of the 12,288-row first. A row with a top-k token in the last cluster
                   # needs [rows, 87,127] logits in fp32 plus the soft-cap's saved tensors, ~2 MiB per row. The two parts are separate
                   # chunk loops (a row's tail logits are built only for the rows that have a top-k token in that cluster), each
                   # recomputed in backward, so the peak is bounded by one chunk of either, whatever the batch holds. Before
                   # (2026-12-07) one loop of 512 rows did both: +0.2 GiB for a typical batch and +0.95 GiB for one whose top-k
                   # tokens all fall in the last cluster (GPU, fp16, 2,047 rows through kd_loss + backward), 24 chunks of ~470
                   # launches and a host sync per cluster per chunk (330 ms for 12k rows); and the first backward after the
                   # 4 -> 7 growth with KD on ran out of memory at 13.1 GiB allocated in that loss's recompute (real stage-1
                   # run, 2026-12-07, 4 rows of 2,048 per micro-batch, chunks of 2,048 rows). A real teacher's top-8 tokens are
                   # rare ones often (92 / 81 / 36% of the rows have one in cluster 1 / 2 / 3), so the tail chunks are numerous and
                   # their size, not the first cluster's, sets the launches: sized by columns, not rows (tools/bench_head.py kd).


class AdaptiveSoftmaxHead(nn.Module):
    """Adaptive softmax over frequency ranks, using the weights of an AdaptiveInput table.

    The first cluster's tokens are scored against that cluster's embedding rows, together with one
    extra "cluster" logit per tail cluster (this module's only parameters, `cluster_vectors`). A
    tail cluster's tokens are then scored inside the cluster, after projecting the hidden state
    down through the same Linear that projects that cluster's embeddings up. P(token) is
    P(cluster) * P(token | cluster). Logits are soft-capped at config.logit_softcap. With no
    adaptive_cutoffs there is one cluster and this is an ordinary tied full softmax.

    The table is passed to each call, not stored, so its weights are not registered twice."""

    def __init__(self, config: Budgie2Config):
        super().__init__()
        self.cuts, self.softcap = config.adaptive_cuts, config.logit_softcap
        # sequence_nll goes through Liger's kernel only for rows at least this long (None / 0: never). It costs 7-12 ms per
        # row whatever the row's length (four kernel calls and their bookkeeping), so it only pays where rows are long:
        # on a V100, 16 x 512 tokens ran 6x SLOWER than the chunked path, 2 x 4096 about 5% faster, both at ~7x less
        # memory (bench_dpo_loss.py, 2026-11-15). train_dpo.py sets it from config.DPO_FUSED_LOSS_MIN_TOKENS.
        self.fused_sequence_min_tokens = None
        n_tail = len(config.adaptive_cutoffs)
        self.cluster_vectors = nn.Parameter(torch.zeros(n_tail, config.hidden_size)) if n_tail else None

    def _cap(self, x):
        x = x.float()
        return self.softcap * torch.tanh(x / self.softcap) if self.softcap else x

    def _logits(self, h, table: AdaptiveInput):
        """h [N, d] -> (first-cluster + cluster-choice logits [N, c0 + n_tail], [logits inside each tail cluster])."""
        head = h @ table.tok[0].weight.t()
        if self.cluster_vectors is not None:
            head = torch.cat([head, h @ self.cluster_vectors.t()], -1)
        tails = [(h @ table.proj[i - 1].weight) @ table.tok[i].weight.t() for i in range(1, len(table.tok))]
        return head, tails

    def _token_nll(self, h, rank, table):
        """Per-token negative log-likelihood [N] (0 where ignored) and the valid mask, for hidden
        states h and target ranks (-1 = ignore)."""
        valid, tgt = rank >= 0, rank.clamp_min(0)
        if use("loss", h):
            return self._token_nll_fused(h, valid, tgt, table), valid
        return self._token_nll_plain(h, rank, table), valid

    def _token_nll_plain(self, h, rank, table):
        """_token_nll without the fused kernel: per-token NLL [N] (0 where ignored), differentiable."""
        cuts = self.cuts
        valid, tgt = rank >= 0, rank.clamp_min(0)
        head, tails = self._logits(h, table)
        head = self._cap(head)
        if tails:
            cluster = torch.bucketize(tgt, self._bounds(tgt.device), right=True)
            head_idx = torch.where(cluster == 0, tgt, cuts[1] + cluster - 1)
        else:
            cluster, head_idx = torch.zeros_like(tgt), tgt
        nll = torch.logsumexp(head, -1) - head.gather(1, head_idx[:, None])[:, 0]
        for i, logits in enumerate(tails, start=1):
            logits = self._cap(logits)
            local = (tgt - cuts[i]).clamp(0, cuts[i + 1] - cuts[i] - 1)
            inside = torch.logsumexp(logits, -1) - logits.gather(1, local[:, None])[:, 0]
            nll = nll + torch.where(cluster == i, inside, torch.zeros_like(inside))
        return torch.where(valid, nll, torch.zeros_like(nll))

    def _clusters(self, tgt):
        """(cluster of every target rank, its row in the first-cluster logits)."""
        cuts = self.cuts
        if len(cuts) > 2:
            cluster = torch.bucketize(tgt, self._bounds(tgt.device), right=True)
            return cluster, torch.where(cluster == 0, tgt, cuts[1] + cluster - 1)
        return torch.zeros_like(tgt), tgt

    def _bounds(self, device):
        """cuts[1:-1] as a tensor on `device`, built once (a fresh torch.tensor(..., device=cuda) per call is a
        host-to-device copy that waits for the GPU)."""
        cache = self.__dict__.setdefault("_bounds_cache", {})
        if device not in cache:
            cache[device] = torch.tensor(self.cuts[1:-1], device=device)
        return cache[device]

    def _fused_parts(self, h, valid, tgt, table):
        """What Liger's fused linear cross entropy is run on, one part per cluster: (rows, hidden, weight, target) with
        rows None for every row. The first cluster (its embedding rows plus the cluster-choice vectors) sees every token;
        a tail cluster sees only the tokens that fall in it, through the projection that takes the hidden state down to
        that cluster's width. Ignored tokens carry the ignore index, so they count 0."""
        cuts, ignore = self.cuts, IGNORE
        cluster, head_idx = self._clusters(tgt)
        weight = table.tok[0].weight
        if self.cluster_vectors is not None:
            weight = torch.cat([weight, self.cluster_vectors.to(weight.dtype)], 0)
        yield None, h, weight, torch.where(valid, head_idx, ignore)
        n = len(table.tok)
        if n < 2:
            return
        # rows of every tail cluster from one stable sort, with a single GPU-host sync for all the counts (was one
        # nonzero per cluster); stable sort keeps each cluster's rows in ascending order, as nonzero gave them
        key = torch.where(valid, cluster, torch.full_like(cluster, n))
        order = torch.sort(key, stable=True).indices
        counts = torch.bincount(key, minlength=n + 1).tolist()
        start = counts[0]
        for i in range(1, n):
            if counts[i]:
                rows = order[start:start + counts[i]]
                local = (tgt.index_select(0, rows) - cuts[i]).clamp(0, cuts[i + 1] - cuts[i] - 1)
                yield rows, h.index_select(0, rows) @ table.proj[i - 1].weight, table.tok[i].weight, local
            start += counts[i]

    def _token_nll_fused(self, h, valid, tgt, table):
        """_token_nll by the same fused kernel, per token (no gradient): no [tokens, vocabulary] logits at all."""
        nll = torch.zeros(h.shape[0], dtype=torch.float32, device=h.device)
        for rows, x, w, t in self._fused_parts(h, valid, tgt, table):
            each = linear_cross_entropy(x, w, t, self.softcap, "none")
            nll = nll + each if rows is None else nll.index_add(0, rows, each)
        return nll

    def _nll(self, h, rank, table):
        """Summed negative log-likelihood and token count."""
        nll, valid = self._token_nll(h, rank, table)
        return nll.sum(), valid.sum()

    @torch.no_grad()
    def token_nll(self, hidden, labels, table: AdaptiveInput):
        """For evaluation: the negative log-likelihood of every next-token target and its frequency
        rank, both [N]; rank -1 marks an ignored target. Lets a caller split the loss by how
        frequent the token is (e.g. to see what an adaptive softmax costs the rare tokens)."""
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        tgt = labels[:, 1:].reshape(-1).to(h.device)
        rank = torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))
        nll = torch.cat([self._token_nll(h[s:s + LOSS_CHUNK], rank[s:s + LOSS_CHUNK], table)[0] for s in range(0, h.shape[0], LOSS_CHUNK)])
        return nll, rank

    def next_token_ranks(self, labels, table: AdaptiveInput):
        """The frequency rank of every next-token target, flat [B * (T - 1)] (-1 where the label is ignored): row b * (T - 1) + t
        is the target of position t of sequence b."""
        tgt = labels[:, 1:].reshape(-1).to(table.rank_of.device)
        return torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))

    def nll_sum(self, h, rank, table: AdaptiveInput):
        """Summed negative log-likelihood and number of counted rows of hidden states h [N, d] against target ranks
        [N] (-1 ignored), with gradients; the numerator and denominator of `loss`. Token chunks are recomputed in
        backward instead of keeping their vocabulary logits (or, with the fused kernel, never have any)."""
        if use("loss", h):
            valid = rank >= 0
            total = sum(linear_cross_entropy(x, w, t, self.softcap, "sum") for _, x, w, t in self._fused_parts(h, valid, rank.clamp_min(0), table))
            return total, valid.sum()
        total, count = h.new_zeros((), dtype=torch.float32), rank.new_zeros(())
        for start in range(0, h.shape[0], LOSS_CHUNK):
            args = (h[start:start + LOSS_CHUNK], rank[start:start + LOSS_CHUNK])
            if torch.is_grad_enabled() and h.requires_grad:
                nll, n = checkpoint(lambda a, b: self._nll(a, b, table), *args, use_reentrant=False)
            else:
                nll, n = self._nll(*args, table)
            total, count = total + nll, count + n
        return total, count

    def loss(self, hidden, labels, table: AdaptiveInput):
        """Mean next-token negative log-likelihood; labels < 0 (-100) are ignored. Token chunks are
        recomputed in backward instead of keeping their vocabulary logits."""
        total, count = self.nll_sum(hidden[:, :-1].reshape(-1, hidden.shape[-1]), self.next_token_ranks(labels, table), table)
        return total / count.clamp_min(1)

    def _row_nll_fused(self, h, rank, table):
        """Summed negative log-likelihood of ONE sequence (h [T, d], rank [T]) by Liger's fused linear cross entropy: a
        scalar, the numerator of nll_sum. Liger works out the gradient inside its forward pass when its input needs
        one, and backward only scales it by the incoming gradient: one call per sequence is what lets each sequence be
        weighted differently (DPO: d loss / d log-likelihood is different for every sequence)."""
        valid = rank >= 0
        return sum(linear_cross_entropy(x, w, t, self.softcap, "sum")
                   for _, x, w, t in self._fused_parts(h, valid, rank.clamp_min(0), table))

    def sequence_nll(self, hidden, labels, table: AdaptiveInput):
        """Summed next-token negative log-likelihood of each row, [batch] (labels < 0 ignored), with gradients: the
        per-sequence log-likelihoods preference training (DPO) compares.

        With the fused loss kernel ("loss", kernels.py) and rows of at least `fused_sequence_min_tokens` each row goes
        through _row_nll_fused, no [tokens, vocabulary] logits ever exist, and with gradients the row is wrapped in a
        REENTRANT checkpoint: its forward runs without grad (Liger then computes only the loss), and backward runs it again
        with grad, where Liger's kernel produces the gradients and scales them by that row's own weight. One row's gradient
        buffers are alive at a time, not all of them. Otherwise: the chunked path, each chunk recomputed in backward."""
        rows = hidden.shape[0]
        if self.fused_sequence_min_tokens and hidden.shape[1] >= self.fused_sequence_min_tokens and use("loss", hidden):
            h3, tgt = hidden[:, :-1], labels[:, 1:].to(hidden.device)
            rank = torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))
            grad = torch.is_grad_enabled() and hidden.requires_grad
            row = lambda a, b: self._row_nll_fused(a, b, table)
            return torch.stack([checkpoint(row, h3[i], rank[i], use_reentrant=True) if grad else row(h3[i], rank[i])
                                for i in range(rows)]).float()
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        tgt = labels[:, 1:].reshape(-1).to(h.device)
        rank = torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))
        parts = []
        for start in range(0, h.shape[0], LOSS_CHUNK):
            args = (h[start:start + LOSS_CHUNK], rank[start:start + LOSS_CHUNK])
            if torch.is_grad_enabled() and h.requires_grad:
                parts.append(checkpoint(lambda a, b: self._token_nll_plain(a, b, table), *args, use_reentrant=False))
            else:
                parts.append(self._token_nll_plain(*args, table))
        return torch.cat(parts).view(rows, -1).sum(1)

    def log_probs(self, hidden, table: AdaptiveInput):
        """[..., d] -> [..., vocab] log-probabilities, indexed by token id."""
        shape = hidden.shape[:-1]
        head, tails = self._logits(hidden.reshape(-1, hidden.shape[-1]), table)
        lp_head = torch.log_softmax(self._cap(head), -1)
        parts = [lp_head[:, : self.cuts[1]]]
        for i, logits in enumerate(tails, start=1):
            parts.append(torch.log_softmax(self._cap(logits), -1) + lp_head[:, self.cuts[1] + i - 1 : self.cuts[1] + i])
        return torch.cat(parts, -1).index_select(-1, table.rank_of).reshape(*shape, -1)

    # ---- distillation (kd/): a teacher's next-token distribution as top-k tokens plus one "rest" bucket ----

    def _cap_wide(self, x):
        """_cap in fp32, or float64 for a float64 model (the KD tests compare against a float64 reference)."""
        x = x.to(torch.promote_types(x.dtype, torch.float32))
        return self.softcap * torch.tanh(x / self.softcap) if self.softcap else x

    def _kd_head_part(self, h, rank, table):
        """The first-cluster part of the student's log-probabilities of the tokens of frequency ranks `rank` [n, k] for
        hidden states h [n, d]: log P(token) for a token of the first cluster, log P(its cluster) for a tail token."""
        head = h @ table.tok[0].weight.t()
        if self.cluster_vectors is not None:
            head = torch.cat([head, h @ self.cluster_vectors.t()], -1)
        head = self._cap_wide(head)
        _, head_idx = self._clusters(rank)
        return head.gather(1, head_idx) - torch.logsumexp(head, -1, keepdim=True)

    def _kd_tail_part(self, h, rank, i, table):
        """Tail cluster i's part of the log-probabilities [m, k]: log P(token | cluster) where the token is in the
        cluster, 0 elsewhere, for the rows (hidden states h [m, d], ranks [m, k]) that have a token in it."""
        cuts = self.cuts
        logits = self._cap_wide((h @ table.proj[i - 1].weight) @ table.tok[i].weight.t())
        local = (rank - cuts[i]).clamp(0, cuts[i + 1] - cuts[i] - 1)
        inside = logits.gather(1, local) - torch.logsumexp(logits, -1, keepdim=True)
        return torch.where((rank >= cuts[i]) & (rank < cuts[i + 1]), inside, torch.zeros_like(inside))

    def _rank_log_probs(self, h, rank, rows_ok, table):
        """Student log-probabilities [n, k] of the tokens of frequency ranks `rank` [n, k], from hidden states h [n, d],
        with gradients: the token's cluster log-probability plus, in a tail cluster, its log-probability inside the
        cluster, soft-capped as in the NLL. The first cluster's part runs over chunks of KD_CHUNK rows; a tail cluster's
        logits are built only for the rows (rows_ok [n] True) that have one of their k tokens in it (most rows' top-k
        tokens all sit in the first, frequent cluster), KD_TAIL_LOGITS / the cluster's width of them at a time. Every
        chunk is recomputed in backward instead of kept."""
        grad = torch.is_grad_enabled() and h.requires_grad
        run = (lambda fn, *a: checkpoint(fn, *a, use_reentrant=False)) if grad else (lambda fn, *a: fn(*a))
        lp = torch.cat([run(self._kd_head_part, h[s:s + KD_CHUNK], rank[s:s + KD_CHUNK], table)
                        for s in range(0, h.shape[0], KD_CHUNK)])
        cluster, _ = self._clusters(rank)
        for i in range(1, len(table.tok)):
            rows = torch.nonzero(((cluster == i) & rows_ok[:, None]).any(1)).squeeze(1)       # one host sync per cluster
            step = max(1, KD_TAIL_LOGITS // (self.cuts[i + 1] - self.cuts[i]))
            for s in range(0, rows.numel(), step):
                r = rows[s:s + step]
                lp = lp.index_add(0, r, run(functools.partial(self._kd_tail_part, i=i, table=table), h.index_select(0, r), rank.index_select(0, r)))
        return lp

    def _kd_sum(self, lp, logp, logp_rest, valid):
        """Summed distillation cross-entropy of rows from the student's log-probabilities lp [n, k] of the teacher's k
        tokens (see kd_loss), and the number of valid rows."""
        logp, logp_rest = logp.to(lp.dtype), logp_rest.to(lp.dtype)
        # Invalid rows may hold anything; give them zero teacher mass so nothing non-finite reaches the gradient.
        p = torch.where(valid[:, None], logp.exp(), torch.zeros_like(logp))
        p_rest = torch.where(valid, logp_rest.exp(), torch.zeros_like(logp_rest))
        # The student's mass on the k tokens; tokens the teacher gives probability 0 (-inf, only when k exceeds its
        # support) are left out of the set, so a token repeated at -inf is not counted twice.
        keep = torch.isfinite(logp) | ~valid[:, None]
        top = torch.logsumexp(torch.where(keep, lp, torch.full_like(lp, float("-inf"))), 1).clamp(max=-1e-6)
        rest = torch.where(top > -0.6931471805599453, torch.log(-torch.expm1(top)), torch.log1p(-torch.exp(top)))  # log(1 - e^top)
        ce = -(p * lp).sum(1) - p_rest * rest
        return torch.where(valid, ce, torch.zeros_like(ce)).sum(), valid.sum()

    def kd_loss(self, h, table: AdaptiveInput, topk_ids, topk_logp, logp_rest, valid):
        """Distillation loss: the mean over valid rows of the forward cross-entropy H(teacher, student) on the teacher's
        k most likely tokens plus one bucket for everything else,

            -sum_k p_t(k) log p_s(k) - p_t(rest) log(1 - sum_k p_s(k)),

        which is KL(teacher || student) between the two (k + 1)-way distributions plus the teacher's entropy (a
        constant; teacher_entropy gives it, for logging the KL). With k = the vocabulary it is the full cross-entropy.

        h [N, d] hidden states; topk_ids [N, k] Budgie token ids (distinct within a row), topk_logp [N, k] and
        logp_rest [N] the teacher's log-probabilities of them and of the rest (-inf: no rest), valid [N] bool. fp32
        math, in chunks (KD_CHUNK, KD_TAIL_LOGITS) recomputed in backward."""
        rank = table.rank_of[topk_ids.to(h.device).long().clamp(0, table.rank_of.numel() - 1)]
        rank, logp, logp_rest, valid = (x.to(h.device) for x in (rank, topk_logp, logp_rest, valid.bool()))
        total, count = self._kd_sum(self._rank_log_probs(h, rank, valid, table), logp, logp_rest, valid)
        return total / count.clamp_min(1)

    @staticmethod
    @torch.no_grad()
    def teacher_entropy(topk_logp, logp_rest, valid):
        """Mean entropy over valid rows of the teacher's (k + 1)-way distribution: kd_loss minus this is the KL."""
        wide = torch.promote_types(topk_logp.dtype, torch.float32)
        logp, rest = topk_logp.to(wide), logp_rest.to(wide)
        plogp = lambda x: torch.where(torch.isfinite(x), x.exp() * x, torch.zeros_like(x))
        ent = -(plogp(logp).sum(-1) + plogp(rest))
        valid = valid.bool()
        return torch.where(valid, ent, torch.zeros_like(ent)).sum() / valid.sum().clamp_min(1)
