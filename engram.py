"""Engram-style n-gram memory (after DeepSeek's Engram, 2026): hashed lookups read into the residual stream through a
context-dependent gate, at several depths.

EngramMemory: for each order n of config.engram_orders, the n-gram ending at every token (the token and the n - 1
before it) is hashed by `engram_heads` independent hash functions, head k into slice k of that order's table
(`engram_buckets` rows of `engram_dim`). The rows found, all orders and heads concatenated, are the token's memory
vector m_t [orders * heads * engram_dim], computed once per forward. History before the start of the text (or of the
token's document, with document masking) is the pad id, exactly as left padding.

EngramInjection, one per layer of config.engram_layers, in front of that layer (0: on top of the embedding):
    k = W_k m_t,  v = W_v m_t,  alpha = sigmoid(rmsnorm(h_t) . rmsnorm(k) / sqrt(d)),  h_t += alpha * v
so the stream itself decides, token by token, whether the n-gram's memory is relevant here. The tables are shared by
all injection points; each point has its own W_k, W_v and norms.

With config.engram_offload the tables are fp32 master weights in host memory: moving or casting the model leaves them
there, and only the rows a batch reads go to the GPU (engram_offload.HostEngramStore prefetches them and trains them
with a sparse Adam on the CPU; without a store, rows are gathered on demand, gradient-free, for evaluation and
decoding). Either way the memory vectors are exactly those of the plain lookup.
"""

import math
import weakref

import torch
import torch.nn.functional as F
from torch import nn

from . import fused_elementwise
from .configuration_budgie2 import NGRAM_HASH_BASES, Budgie2Config
from .kernels import embedding, use
from .norms import RMSNorm


def look_up(table, ids):
    """table(ids): an nn.Embedding, through Liger's embedding kernel when that is on."""
    return embedding(ids, table.weight) if use("embedding", table.weight) else table(ids)


def _mix(h):
    """Avalanche a 31-bit hash (the murmur3 finalizer, cut to 31 bits): every output bit depends on every input bit.
    Without it the low bits of a polynomial hash keep lattice structure, and taking them mod the slice size collides
    badly for n-grams that differ in one token only."""
    mask = 0x7FFFFFFF
    h = h ^ (h >> 15)
    h = (h * 0x2C1B3C6D) & mask
    h = h ^ (h >> 12)
    h = (h * 0x297A2D39) & mask
    return h ^ (h >> 15)


class EngramMemory(nn.Module):
    def __init__(self, config: Budgie2Config):
        super().__init__()
        self.orders, self.heads, self.pad_id = config.engram_orders, config.engram_heads, config.pad_token_id
        self.rows_per_head = config.engram_buckets // self.heads
        self.tables = nn.ModuleList([nn.Embedding(config.engram_buckets, config.engram_dim) for _ in self.orders])
        self.out_dim = len(self.orders) * self.heads * config.engram_dim
        self.buckets = config.engram_buckets
        self.offload = config.engram_offload
        self._store = None   # weak reference to the HostEngramStore training the tables, set by its attach

    def _apply(self, fn, recurse=True):
        """Offloaded tables in host memory are the fp32 master weights: .to(device), .half() and the like leave them
        (and so never put the whole tables on the GPU, even for a moment). Tables not yet in host memory (meta,
        or loaded straight onto a GPU) are moved as usual; HostEngramStore brings them back to the host."""
        if self.offload and self.tables[0].weight.device.type == "cpu":
            return self
        return super()._apply(fn, recurse)

    def raw_hashes(self, ctx, n, keep, T, sample_pos=None):
        """The hash of the n-gram ending at each of the T positions, per head: [B, T, heads] in [0, 2^31). ctx: the
        previous `keep` ids followed by the T current ones. Each head is a polynomial hash mod 2^31 - 1 with its own
        multiplier, then mixed (every product stays below 2^61). sample_pos [B, T]: history from before a token's
        document start is the pad id."""
        back = [ctx[:, keep - j: keep - j + T] for j in range(n)]       # current token, then one further back each time
        if sample_pos is not None:
            back = [b if j == 0 else torch.where(sample_pos > j, b, self.pad_id) for j, b in enumerate(back)]
        out = []
        for base in NGRAM_HASH_BASES[: self.heads]:
            h = torch.full_like(ctx[:, keep:], 7919 * n)
            for b in back:
                h = (h * base + b + 1) % 2147483647
            out.append(_mix(h))
        return torch.stack(out, -1)

    def bucket_ids(self, ctx, n, keep, T, sample_pos=None):
        """Row indices [B, T, heads]: head k's hash mod the slice size, offset into slice k."""
        offsets = torch.arange(self.heads, device=ctx.device) * self.rows_per_head
        return self.raw_hashes(ctx, n, keep, T, sample_pos) % self.rows_per_head + offsets

    def all_bucket_ids(self, ctx, keep, T, sample_pos=None):
        """bucket_ids of every order: a list of [B, T, heads]. On CUDA one fused kernel makes all of them
        (fused_elementwise.engram_bucket_ids, bit-identical integer arithmetic) instead of ~150 tiny launches."""
        if fused_elementwise.hash_usable(ctx, sample_pos, self.orders, self.heads):
            return list(fused_elementwise.engram_bucket_ids(ctx, self.orders, keep, T, self.heads, self.rows_per_head,
                                                            NGRAM_HASH_BASES, self.pad_id, sample_pos))
        return [self.bucket_ids(ctx, n, keep, T, sample_pos) for n in self.orders]

    def row_ids(self, ctx, keep, T, sample_pos=None):
        """The rows every position reads, as one id space over all tables (row r of order j's table = j * buckets
        + r): [B, T, orders * heads], in the order forward concatenates them."""
        return torch.cat([ids + j * self.buckets for j, ids in enumerate(self.all_bucket_ids(ctx, keep, T, sample_pos))], -1)

    def bucket_ids_for(self, ids, sample_pos=None):
        """row_ids of a training batch, ids [B, T] (no cache: history before the text is the pad id), computed on
        ids' device. The rows depend on the token ids alone, so a trainer can find them on the CPU, ahead of the
        step (HostEngramStore.prefetch)."""
        keep = max(self.orders) - 1
        ctx = torch.cat([ids.new_full((ids.shape[0], keep), self.pad_id), ids], 1)
        return self.row_ids(ctx, keep, ids.shape[1], sample_pos)

    @torch.no_grad()
    def gather_host_rows(self, rows, out=None):
        """The table rows `rows` (sorted global row ids, CPU) from the host tables: [len(rows), engram_dim] fp32,
        written into `out` (any float dtype) when given."""
        out = torch.empty(len(rows), self.tables[0].embedding_dim) if out is None else out
        cuts = torch.searchsorted(rows, torch.arange(1, len(self.tables)) * self.buckets).tolist()
        for j, (lo, hi) in enumerate(zip([0, *cuts], [*cuts, len(rows)])):
            if hi == lo:
                continue
            w, idx = self.tables[j].weight, rows[lo:hi] - j * self.buckets
            if out.dtype == w.dtype:
                torch.index_select(w, 0, idx, out=out[lo:hi])
            else:
                out[lo:hi] = w.index_select(0, idx)
        return out

    def forward(self, ids, cache=None, sample_pos=None):
        """ids [B, T] -> memory [B, T, out_dim] (the tables' dtype). With a cache the previous ids come from it and it
        is updated, so decoding a token at a time matches a full forward."""
        keep, (B, T) = max(self.orders) - 1, ids.shape
        hist = cache.last_ids if cache is not None and cache.last_ids is not None else ids.new_full((B, keep), self.pad_id)
        ctx = torch.cat([hist, ids], 1)
        store = self._store() if self._store is not None else None
        if self.offload and (store is not None or self.tables[0].weight.device != ids.device):
            if store is not None and cache is None and self.training and torch.is_grad_enabled():
                out = store.memory(ids, sample_pos)                 # prefetched rows, gradients to the store
            else:
                if store is None and cache is None and self.training and torch.is_grad_enabled():
                    # Gathering without gradients here would leave the tables silently untrained (and make DDP wait
                    # for gradients that never come).
                    raise RuntimeError("a training forward of a model with engram_offload needs a HostEngramStore "
                                       "(created and not closed): it trains the host tables")
                if store is not None:
                    store.synchronize()                             # no update half-written into the tables
                out = self._gather_now(self.row_ids(ctx, keep, T, sample_pos)).reshape(B, T, -1)
        else:
            rows = [look_up(table, ids).reshape(B, T, -1)
                    for ids, table in zip(self.all_bucket_ids(ctx, keep, T, sample_pos), self.tables)]
            out = torch.cat(rows, -1)
        if cache is not None:
            cache.last_ids = ctx[:, -keep:].clone()
        return out

    @torch.no_grad()
    def _gather_now(self, row_ids):
        """Offloaded lookup without a prefetch (evaluation, decoding): the distinct rows are fetched from the host
        tables and indexed on row_ids' device. Gradient-free, fp32."""
        uniq, inverse = torch.unique(row_ids, return_inverse=True)
        rows = self.gather_host_rows(uniq.cpu())
        return F.embedding(inverse, rows.to(row_ids.device))

    def attach(self, store):
        """Called by HostEngramStore: the store trains the tables from now on. Puts them in host memory, fp32, out of
        reach of autograd and of the model's dense optimizer (requires_grad off)."""
        if not self.offload:
            raise ValueError("HostEngramStore needs a model built with config.engram_offload=True")
        for table in self.tables:
            table.weight.data = table.weight.data.to("cpu", torch.float32).contiguous()
            table.weight.requires_grad_(False)
        self._store = weakref.ref(store)


class EngramInjection(nn.Module):
    """h += sigmoid(rmsnorm(h) . rmsnorm(W_k m) / sqrt(d)) * W_v m  (see the module docstring)."""

    def __init__(self, config: Budgie2Config, memory_dim: int):
        super().__init__()
        d = config.hidden_size
        self.norm_h = RMSNorm(d, config.rms_norm_eps)
        self.norm_k = RMSNorm(d, config.rms_norm_eps)
        self.k_proj = nn.Linear(memory_dim, d, bias=False)
        self.v_proj = nn.Linear(memory_dim, d, bias=False)
        self.inv_sqrt_d = 1.0 / math.sqrt(d)

    def forward(self, h, memory):
        """h [B, T, d] (the residual stream), memory [B, T, memory_dim]. Returns the term to add, in fp32."""
        mem = memory.to(self.k_proj.weight.dtype)
        k = self.k_proj(mem)
        hi = torch.promote_types(h.dtype, torch.float32)
        alpha = torch.sigmoid((self.norm_h(h).to(hi) * self.norm_k(k).to(hi)).sum(-1, keepdim=True) * self.inv_sqrt_d)
        self.last_gate = alpha.detach()
        return alpha * self.v_proj(mem).to(hi)
