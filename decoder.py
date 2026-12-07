"""One layer: a token mixer (KDA, windowed attention or compressed attention) and the deep FFN."""

from transformers.modeling_layers import GradientCheckpointingLayer

from .attention import Attention
from .compressed import CompressedAttention
from .configuration_budgie2 import Budgie2Config
from .feedforward import FeedForward
from .kda import KDAMixer
from .norms import RMSNorm


class DecoderLayer(GradientCheckpointingLayer):
    """x += mixer(norm(x)), then x += ffn(norm(x)). Returns (x, kv): what an owner layer's readers need
    (config.kv_share), else None."""

    def __init__(self, config: Budgie2Config, layer_idx: int):
        super().__init__()
        self.kind = config.mixer(layer_idx)
        self.mixer_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.kind == "kda":
            self.mixer = KDAMixer(config, layer_idx)
        elif self.kind == "attention":
            self.mixer = Attention(config, layer_idx)
        else:
            self.mixer = CompressedAttention(config, layer_idx)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = FeedForward(config, layer_idx)

    def forward(self, x, rope, cache, shared, token_mask, attention_mask, past, sample_pos=None, doc_pos=None):
        """rope: the model's rotary tables {(rope_dims, extend): (cos, sin)}; shared: the owner's kv for a reader;
        doc_pos: KDA's positions within documents; sample_pos: document masking (documents.py)."""
        h = self.mixer_norm(x)
        if self.kind == "kda":
            a, kv = self.mixer(h, cache, doc_pos, token_mask, sample_pos), None
        else:
            a, kv = self.mixer(h, rope, cache, shared, token_mask, attention_mask, past, sample_pos)
        x, h = self.ffn_norm.add_forward(x, a)       # x += a and the FFN's norm of it, one pass when fused
        return x + self.ffn(h, cache, token_mask, sample_pos), kv
