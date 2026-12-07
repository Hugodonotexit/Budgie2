"""The windowed attention layers: SWA and MQA (config.mixer_types entries with mixer "attention")."""

import torch
from torch import nn

from transformers.cache_utils import Cache

from .cache import KV_CONV, Q_CONV
from .configuration_budgie2 import Budgie2Config
from . import fused_elementwise
from .convolution import CausalConv
from .documents import per_document
from .norms import QKNorm
from .patterns import AttentionPattern
from .rotary import RotaryEmbedding
from .sdpa import repeat_kv


class Attention(nn.Module):
    """One attention layer: grouped-query (kv_heads of the kind), QK-norm, learned sinks, and the kind's pattern
    (windowed and dilated, see AttentionPattern). Rotary positions on the last `rope_dims` dims of each head.

    Q reads its own depthwise causal conv of the normed input and K/V read a second one. A reader layer
    (config.kv_share) has no K, V, K/V conv or k_norm: it attends over its owner's K/V."""

    def __init__(self, config: Budgie2Config, layer_idx: int):
        super().__init__()
        spec = config.layer_spec(layer_idx)
        self.layer_idx = layer_idx
        self.owner = config.kv_owner(layer_idx) is None
        self.pattern = AttentionPattern(spec["window"], spec["dilation"])
        self.rope_key = (spec["rope_dims"], spec["extend"]) if spec["rope_dims"] else None
        self.heads, self.head_dim, self.kv_heads = config.num_attention_heads, spec["head_dim"], spec["kv_heads"]
        self.n_rep = self.heads // self.kv_heads
        self.scale = self.head_dim**-0.5
        d = config.hidden_size
        self.q_conv = CausalConv(d, spec["conv"], layer_idx, Q_CONV)
        self.q_proj = nn.Linear(d, self.heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, d, bias=False)
        self.q_norm = QKNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None
        self.sinks = nn.Parameter(torch.zeros(self.heads)) if config.attention_sinks else None
        if self.owner:
            self.kv_conv = CausalConv(d, spec["conv"], layer_idx, KV_CONV)
            self.k_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
            self.k_norm = QKNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None

    def _rotate(self, x, rope):
        return RotaryEmbedding.apply_partial(x, *rope[self.rope_key]) if self.rope_key else x

    def _queries(self, x, rope, cache, token_mask, sample_pos=None):
        B, T, _ = x.shape
        q = self.q_proj(self.q_conv(x, cache, token_mask, sample_pos)).view(B, T, self.heads, self.head_dim)
        if self._fused_norm_rope(q, self.q_norm, rope):
            return fused_elementwise.qk_norm_rope(q, self.q_norm.weight, *rope[self.rope_key], self.q_norm.eps)
        if self.q_norm is not None:
            q = self.q_norm(q)
        return self._rotate(q.transpose(1, 2), rope)

    def _fused_norm_rope(self, x, norm, rope):
        """Whether QK-norm, partial RoPE and the [B, T, H, D] -> [B, H, T, D] transpose run as one fused kernel
        (fused_elementwise.py) for x: a layer with QK-norm and rotary dims, on CUDA."""
        return (norm is not None and self.rope_key is not None
                and fused_elementwise.qkrope_usable(x, norm.weight, self.rope_key[0]))

    def _own_kv(self, x, rope, cache, token_mask, past, sample_pos=None):
        """Owner layers: this layer's K and V for the new tokens, merged with the cache when there is one, and the
        absolute position of every key returned."""
        B, T, _ = x.shape
        xkv = self.kv_conv(x, cache, token_mask, sample_pos)
        k = self.k_proj(xkv).view(B, T, self.kv_heads, self.head_dim)
        v = self.v_proj(xkv).view(B, T, self.kv_heads, self.head_dim)
        if self._fused_norm_rope(k, self.k_norm, rope):
            k = fused_elementwise.qk_norm_rope(k, self.k_norm.weight, *rope[self.rope_key], self.k_norm.eps)
        else:
            if self.k_norm is not None:
                k = self.k_norm(k)
            k = self._rotate(k.transpose(1, 2), rope)
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)  # keeps only what a later token can still see
        return k, v, torch.arange(past + T - k.shape[2], past + T, device=x.device)

    @torch.compiler.disable
    def _attend_documents(self, q, k, v, sample_pos):
        """Each document of sample_pos on its own (documents.per_document); kept out of torch.compile."""
        def attend(q, k, v):
            return self.pattern.attend(q, repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep), self.sinks, self.scale)
        return per_document(attend, sample_pos, q, k, v)

    def forward(self, x, rope, cache: Cache | None, shared_kv, token_mask, attention_mask, past, sample_pos=None):
        """Returns (output, kv): kv is (k, v, key_positions) for an owner layer, None for a reader. rope: the model's
        rotary tables {(rope_dims, extend): (cos, sin)}; `past` the number of tokens already cached;
        attention_mask the 2D padding mask or None; sample_pos [B, T] document masking (documents.py)."""
        B, T, _ = x.shape
        if sample_pos is not None and (cache is not None or attention_mask is not None):
            raise ValueError("document masking (sample_pos) is for forwards without a cache or padding")
        q = self._queries(x, rope, cache, token_mask, sample_pos)
        if self.owner:
            kv = self._own_kv(x, rope, cache, token_mask, past, sample_pos)
            k, v, k_pos = kv
        else:
            kv = None
            k, v, k_pos = shared_kv
        if sample_pos is not None:
            out = self._attend_documents(q, k, v, sample_pos)
        else:
            # Expanded here rather than by SDPA's enable_gqa: torch rejects that on the memory-efficient kernel (the
            # only fast one on V100) and silently falls back to the O(T^2) math kernel.
            k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
            if past == 0 and attention_mask is None:  # tokens 0..T-1, nothing padded
                out = self.pattern.attend(q, k, v, self.sinks, self.scale)
            else:
                q_pos = torch.arange(past, past + T, device=x.device)
                key_ok = attention_mask[:, k_pos].bool() if attention_mask is not None else None
                out = self.pattern.attend_masked(q, k, v, q_pos, k_pos, key_ok, self.sinks, self.scale)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, self.heads * self.head_dim)), kv
