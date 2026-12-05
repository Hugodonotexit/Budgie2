"""Input embeddings: an adaptive (frequency-clustered) token table, plus the Engram tables (engram.py)."""

import torch
from torch import nn

from .cache import Budgie2Cache
from .configuration_budgie2 import Budgie2Config
from .engram import EngramMemory
from .kernels import embedding, use


def look_up(table, ids):
    """table(ids): an nn.Embedding (or the trainer's int8 stand-in for one), through Liger's embedding kernel when that is on."""
    return embedding(ids, table.weight) if use("embedding", table.weight) else table(ids)


class AdaptiveInput(nn.Module):
    """Token embeddings by frequency rank, in clusters of shrinking width (Baevski & Auli).

    Token ids are first mapped to a rank (`rank_of`, identity until set_vocab_order). The ranks are
    cut into clusters at config.adaptive_cutoffs; cluster i has embedding width
    hidden_size // adaptive_div**i and, for i > 0, a Linear up to hidden_size. Frequent tokens get
    wide embeddings, rare ones narrow. The output head reuses these same tables and projections
    (AdaptiveSoftmaxHead), so this module owns the weights of both ends of the model."""

    def __init__(self, config: Budgie2Config):
        super().__init__()
        self.cuts = config.adaptive_cuts
        self.register_buffer("rank_of", torch.arange(config.vocab_size))
        widths = [config.hidden_size // config.adaptive_div**i for i in range(len(self.cuts) - 1)]
        self.tok = nn.ModuleList([nn.Embedding(self.cuts[i + 1] - self.cuts[i], w) for i, w in enumerate(widths)])
        self.proj = nn.ModuleList([nn.Linear(w, config.hidden_size, bias=False) for w in widths[1:]])

    @torch.no_grad()
    def set_vocab_order(self, order):
        """order[r] = the token id of frequency rank r (most frequent first), a permutation of the vocabulary."""
        order = torch.as_tensor(order, dtype=torch.long, device=self.rank_of.device)
        if order.numel() != self.rank_of.numel() or not torch.equal(order.sort().values, torch.arange(order.numel(), device=order.device)):
            raise ValueError("order must be a permutation of range(vocab_size)")
        self.rank_of[order] = torch.arange(order.numel(), device=order.device)

    def lookup(self, rank):
        """Embeddings of tokens given by frequency rank. Every cluster is looked up for every token
        (their widths make that cheap) and the right one selected, so shapes never depend on the data."""
        out = None
        for i, table in enumerate(self.tok):
            lo, hi = self.cuts[i], self.cuts[i + 1]
            e = look_up(table, (rank - lo).clamp(0, hi - lo - 1))
            if i > 0:
                e = torch.where(((rank >= lo) & (rank < hi))[..., None], self.proj[i - 1](e), out)
            out = e
        return out

    def forward(self, ids):
        return self.lookup(self.rank_of[ids])


class Budgie2Embedding(nn.Module):
    """The model's input: AdaptiveInput (cast to fp32 for an fp32 residual stream) and, with config.engram_orders,
    the Engram tables (engram.EngramMemory), whose memory vectors the model's EngramInjection layers read."""

    def __init__(self, config: Budgie2Config):
        super().__init__()
        self.fp32_residual = config.fp32_residual
        self.adaptive = AdaptiveInput(config)
        self.engram = EngramMemory(config) if config.has_engram else None

    def set_vocab_order(self, order):
        self.adaptive.set_vocab_order(order)

    def forward(self, ids):
        x = self.adaptive(ids)
        return x.float() if self.fp32_residual else x

    def memory(self, ids, cache: Budgie2Cache | None = None, sample_pos=None):
        """Engram memory vectors [B, T, memory_dim] of ids, or None without Engram."""
        return None if self.engram is None else self.engram(ids, cache, sample_pos)
