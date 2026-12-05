"""The decoding cache: per layer, what its mixer needs to continue a sequence.

    KDA        the state S [B, H, dk, dv] (kda_state; fp32, or fp16 + per-row scale, config.kda_state_dtype)
    SWA / MQA  K/V of the last keep_past tokens (AttentionPattern.keep_past); a reader keeps none
    CSA / HCA  every compressed entry so far (CSA also its index keys), the last window - 1 tokens, and the
               per-token features of the block in progress (plus the last complete block, for CSA's overlap)
    every layer  the states of its causal convs (before the mixer's Q / K/V or KDA input, before the FFN)

plus the last token ids for the Engram hashes and each sequence's position within its current document (KDA's
state restarts at a document start)."""

from transformers.cache_utils import Cache, LinearAttentionAndSlidingWindowAttentionLayer, LinearAttentionLayer

# Slots of the causal convs in a layer's cache: before Q (KDA: its input conv), before the FFN, before K/V.
Q_CONV, FFN_CONV, KV_CONV = 0, 1, 2
N_CONV_STATES = 3


class Budgie2Cache(Cache):
    def __init__(self, config):
        from .patterns import AttentionPattern
        layers = []
        for i in range(config.num_hidden_layers):
            spec = config.layer_spec(i)
            if spec["mixer"] == "attention" and config.kv_owner(i) is None:
                pattern = AttentionPattern(spec["window"], spec["dilation"])
                if pattern.is_global:
                    from transformers.cache_utils import LinearAttentionAndFullAttentionLayer
                    layers.append(LinearAttentionAndFullAttentionLayer(number_of_states=N_CONV_STATES))
                else:  # keeps sliding_window - 1 past tokens
                    layers.append(LinearAttentionAndSlidingWindowAttentionLayer(
                        sliding_window=pattern.keep_past + 1, number_of_states=N_CONV_STATES))
            else:
                layers.append(LinearAttentionLayer(number_of_states=N_CONV_STATES))
        super().__init__(layers=layers)
        self.seen = 0                # tokens this cache holds (every layer has seen the same tokens)
        self.last_ids = None
        self.last_doc_pos = None
        self.kda_state = {}          # layer -> (S, scale or None), kda.store_state
        self.compressed = {}         # layer -> dict (compressed.CompressedAttention._view)

    def get_seq_length(self, layer_idx=0):
        return self.seen

    def _map(self, fn):
        """fn applied to every batch-major tensor of the KDA, compressed and id state."""
        self.kda_state = {i: (fn(S), None if sc is None else fn(sc)) for i, (S, sc) in self.kda_state.items()}
        for st in self.compressed.values():
            for key in ("E", "IK", "tok", "tail"):
                if st.get(key) is not None:
                    st[key] = fn(st[key])
        if self.last_ids is not None:
            self.last_ids = fn(self.last_ids)
        if self.last_doc_pos is not None:
            self.last_doc_pos = fn(self.last_doc_pos)

    def crop(self, max_length):
        if max_length < 0:
            max_length = self.seen + max_length
        if max_length >= self.seen:
            return
        raise NotImplementedError("a Budgie 2 cache cannot be cropped: KDA states and compressed entries cannot be rolled back")

    def batch_repeat_interleave(self, repeats):
        self._map(lambda t: t.repeat_interleave(repeats, dim=0))
        return super().batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices):
        self._map(lambda t: t[indices])
        return super().batch_select_indices(indices)

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        self._map(lambda t: t.index_select(0, beam_idx.to(t.device)))

    def reset(self):
        super().reset()
        self.seen, self.last_ids, self.last_doc_pos = 0, None, None
        self.kda_state, self.compressed = {}, {}
