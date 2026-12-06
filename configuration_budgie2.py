"""Configuration for Budgie 2: a hybrid of Kimi Delta Attention (KDA) layers and four kinds of attention.

A block is ten layers, `KDA, SWD, KDA, HCA, KDA, SWA, KDA, CSA, KDA, MQA` by default, each followed by Budgie's deep
FFN; the model is `num_blocks` (10) such blocks. Every layer kind is an entry of `mixer_types`:

    KDA  Kimi Delta Attention (kda.py): a linear-attention layer with a fixed-size state per head, decayed per key
         channel and written with the delta rule. No positions (the decay supplies recency), no KV cache.
    SWA  sliding-window attention (attention.py): window 1,024, undilated (every one of the last 1,024 tokens), full RoPE,
         grouped-query (24 query heads of 64, 12 KV heads).
    SWD  dilated sliding-window attention (attention.py): window 256 at dilation 4 (the same 1k reach as SWA at a
         quarter of the keys), full RoPE, 24 query heads of 64, 6 KV heads. The cheap, coarse local layer; SWA is
         the exact one.
    CSA  compressed sparse attention (compressed.py, after DeepSeek-V4): every 4 tokens are pooled (over an
         overlapping 8-token span) into one 128-dim entry that is both key and value; a lightning indexer picks
         the top 512 entries for each query, which attends over them, the last 128 tokens and a sink.
    HCA  heavily compressed attention (compressed.py): 128 tokens pooled into one entry (no overlap), every entry
         attended densely, plus the last 128 tokens and a sink.
    MQA  multi-query attention (attention.py): window 131,072 at dilation 4 (reach 512k, the whole context), 4 KV
         heads of 64 (grouped-query: 6 query heads per KV head).

The long-range kinds (CSA, HCA, MQA) put rotary positions on part of each head only (`rope_dims`, the last dims of
the head) and are the ones config.rope_extension (YaRN) stretches; SWA and SWD use full RoPE and are never stretched.
"""

from transformers import PretrainedConfig

MIXERS = ("kda", "attention", "csa", "hca")

# One entry per layer kind. Keys by mixer:
#   attention: window (tokens each query sees, itself included), dilation (window taken at that stride, so the reach
#              is window * dilation), kv_heads, head_dim, rope_dims (rotary dims of each head, the last ones; 0 =
#              none), extend (config.rope_extension applies), conv (kernel of the causal convs before Q and K/V).
#   csa / hca: head_dim (query heads and the shared K=V entry), compress (tokens per entry), overlap (each entry pools
#              its own `compress` tokens and the `compress` before them), window (recent tokens seen exactly),
#              rope_dims, extend, conv; csa also top_k (entries each query selects), index_heads, index_dim.
#   kda:       nothing; KDA's settings are the kda_* fields of the config (one KDA shape for the whole model).
DEFAULT_MIXER_TYPES = {
    "KDA": {"mixer": "kda"},
    "SWA": {"mixer": "attention", "window": 1024, "dilation": 1, "kv_heads": 12, "head_dim": 64, "rope_dims": 64,
            "extend": False, "conv": 4},
    "SWD": {"mixer": "attention", "window": 256, "dilation": 4, "kv_heads": 6, "head_dim": 64, "rope_dims": 64,
            "extend": False, "conv": 4},
    "CSA": {"mixer": "csa", "head_dim": 128, "compress": 4, "overlap": True, "top_k": 512, "window": 128,
            "index_heads": 8, "index_dim": 64, "rope_dims": 32, "extend": True, "conv": 4},
    "HCA": {"mixer": "hca", "head_dim": 128, "compress": 128, "overlap": False, "window": 128, "rope_dims": 32,
            "extend": True, "conv": 4},
    "MQA": {"mixer": "attention", "window": 131072, "dilation": 4, "kv_heads": 4, "head_dim": 64, "rope_dims": 32,
            "extend": True, "conv": 4},
}
DEFAULT_PATTERN = ("KDA", "SWD", "KDA", "HCA", "KDA", "SWA", "KDA", "CSA", "KDA", "MQA")
# Kinds whose K/V (or compressed entries + indexer keys) the 2nd, 4th, ... block reads from the block before it.
SHARED_KINDS = ("MQA", "CSA")
# One multiplier per n-gram hash head. The heads must differ in their multiplier, not just a seed:
# a seed only shifts every hash by a constant, so n-grams that collide under one head would collide
# under all of them.
NGRAM_HASH_BASES = (1000003, 1000033, 1000037, 1000039, 1000081, 1000099, 1000117, 1000121)
# The vision tower's compressed + selected global attention (sparse.py) self-check in kernels.py reads this.
DEFAULT_SPARSE_GLOBAL = {"every": 2, "compress": 64, "select": 16, "group": 16, "local": 128}
KDA_STATE_DTYPES = ("float32", "float16")

# The tokenizer (tools/build_tokenizer.py: Qwen3.5's, trimmed to English + byte level): 140,333 Qwen tokens, Qwen's 26
# added tokens, 16 Budgie-only ones. <|endoftext|> starts every document (bos = eos: the next document's start ends
# the one before, as in Qwen's pretraining data; KDA's state resets there); <|pad|> pads and is Engram's "no history".
VOCAB_SIZE = 140375
DOC_START_ID = 140333                          # <|endoftext|>
PAD_ID = 140359                                # <|pad|>

# Image input (vision.py), off unless `vision_config` is set: Budgie's own vision transformer (`tower`, trained from
# scratch with the language model; Budgie layers: RMSNorm, QK-norm, the deep FFN, plus 2-D rotary positions so any
# resolution and aspect ratio works; windowed attention in most layers, compressed + selected global attention in every
# global_every-th layer; 2-D depthwise convs on Q, K/V and the FFN, and a conv stem), a pixel shuffle that merges each `pixel_shuffle` x `pixel_shuffle` patch square
# into one token, and an MLP projector into the residual stream. One token = 32 x 32 px (patch 16 x shuffle 2), as in
# Qwen3-VL / Qwen3.5. The processor resizes each image, keeping its aspect ratio, to between `min_image_tokens` and
# `max_image_tokens` tokens (a 1920 x 1080 screenshot fits at full resolution, 60 x 34 = 2040, and a 3840 x 2160
# one too, 120 x 68 = 8160). The ids are the
# tokenizer's <|image_pad|> / <|vision_start|> / <|vision_end|> (Qwen3.5's) and <|image_row|> (Budgie's own);
# <|image_row|> ends every row of image tokens, so the model sees the grid's width.
DEFAULT_VISION_CONFIG = {
    "tower": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 8, "head_dim": 128,
              "intermediate_size": [1024, 1024, 1024], "patch_size": 16, "num_channels": 3, "rope_theta": 10000.0,
              "rms_norm_eps": 1e-5,
              # attention: windowed (window x window patches) in most layers; every global_every-th layer global,
              # full up to dense_max_patches patches, compressed (compress x compress blocks) + selected (top
              # `select` blocks) + local window above that (vision.py)
              "window": 16, "global_every": 4, "compress": 4, "select": 16, "dense_max_patches": 1536,
              # convs: `conv` x `conv` depthwise 2-D convs on Q, K/V and the FFN input of every layer (0 = none), and a
              # conv stem (stage widths before hidden_size, one per halving of patch_size; None = a Linear patch embedding)
              "conv": 3, "stem": [64, 128, 256],
              # positions for images bigger than trained (vision.rotary_angles; the global layers only): None, or
              # {"type": "yarn", "factor": s, "original_max_position_embeddings": patches along one axis,
              #  "beta_fast", "beta_slow", optional "attention_factor"} as the text model's rope_extension
              "rope_extension": None},
    "pixel_shuffle": 2,
    "min_image_tokens": 64,
    "max_image_tokens": 8192,                  # was 4,096 until 2026-11-13 (VISION_8192_PLAN.md)
    "image_token_id": 140345,                  # <|image_pad|>
    "image_start_id": 140342,                  # <|vision_start|>
    "image_end_id": 140343,                    # <|vision_end|>
    "image_row_id": 140360,                    # <|image_row|>
}
IMAGE_ID_KEYS = ("image_token_id", "image_start_id", "image_end_id", "image_row_id")
VISION_KEYS = tuple(DEFAULT_VISION_CONFIG)


def check_vision_config(v, vocab_size, reserved_ids):
    """A vision_config dict, validated: the keys of DEFAULT_VISION_CONFIG (and of its tower), a token budget 1 <= min <= max, and four
    distinct image ids inside the vocabulary that are not pad / bos / eos."""
    v = dict(v)
    if set(v) != set(VISION_KEYS):
        raise ValueError(f"vision_config needs exactly the keys {sorted(VISION_KEYS)}, got {sorted(v)}")
    t = v["tower"] = dict(v["tower"])
    t.setdefault("rope_extension", None)                # configs from before 2026-11-13 have no rope_extension
    if set(t) != set(DEFAULT_VISION_CONFIG["tower"]):
        raise ValueError(f"vision_config tower needs exactly the keys {sorted(DEFAULT_VISION_CONFIG['tower'])}, got {sorted(t)}")
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "head_dim", "patch_size", "num_channels",
                "window", "global_every", "compress", "select", "dense_max_patches", "conv"):
        t[key] = int(t[key])
        if t[key] < (0 if key in ("dense_max_patches", "conv") else 1):
            raise ValueError(f"vision_config tower needs {key} >= 1, got {t[key]}")
    t["intermediate_size"] = [int(w) for w in (t["intermediate_size"] if isinstance(t["intermediate_size"], (list, tuple))
                                               else [t["intermediate_size"]])]
    if not t["intermediate_size"] or min(t["intermediate_size"]) < 2:
        raise ValueError(f"vision_config tower intermediate_size must be non-empty with every width >= 2, got {t['intermediate_size']}")
    if t["conv"] and t["conv"] % 2 == 0:
        raise ValueError(f"vision_config tower conv must be 0 (off) or an odd kernel size, got {t['conv']}")
    if t["stem"] is not None:
        t["stem"] = [int(c) for c in t["stem"]]
        patch, stages = t["patch_size"], t["patch_size"].bit_length() - 1
        if patch < 2 or patch & (patch - 1) or len(t["stem"]) != stages - 1 or min(t["stem"], default=1) < 1:
            raise ValueError(f"vision_config tower stem needs a power-of-2 patch_size and one width per halving but the "
                             f"last ({stages - 1} for patch_size {patch}), got {t['stem']}")
    if t["window"] % t["compress"]:
        raise ValueError(f"vision_config tower window {t['window']} must be a multiple of compress {t['compress']}")
    if t["head_dim"] % 4:
        raise ValueError(f"vision_config tower head_dim must be a multiple of 4 (2-D rotary: two halves, each split in two), got {t['head_dim']}")
    t["rope_theta"], t["rms_norm_eps"] = float(t["rope_theta"]), float(t["rms_norm_eps"])
    if t["rope_extension"] is not None:
        ext = t["rope_extension"] = dict(t["rope_extension"])
        if ext.get("type") not in ("linear", "yarn") or float(ext.get("factor", 0)) < 1:
            raise ValueError(f"vision_config tower rope_extension needs type 'linear' or 'yarn' and factor >= 1, got {ext}")
        if ext["type"] == "yarn" and not ext.get("original_max_position_embeddings"):
            raise ValueError("vision_config tower rope_extension type 'yarn' needs original_max_position_embeddings "
                             "(patches along one axis)")
        if "attention_factor" in ext and not float(ext["attention_factor"]) > 0:
            raise ValueError(f"vision_config tower rope_extension attention_factor must be > 0, got {ext['attention_factor']}")
    for key in ("pixel_shuffle", "min_image_tokens", "max_image_tokens"):
        v[key] = int(v[key])
    if v["pixel_shuffle"] < 1 or not 1 <= v["min_image_tokens"] <= v["max_image_tokens"]:
        raise ValueError(f"vision_config needs pixel_shuffle >= 1 and 1 <= min_image_tokens <= max_image_tokens, got {v}")
    ids = [int(v[k]) for k in IMAGE_ID_KEYS]
    if len(set(ids)) != len(ids) or not all(0 <= i < vocab_size for i in ids) or set(ids) & set(reserved_ids):
        raise ValueError(f"vision_config image ids must be {len(ids)} distinct ids in the vocabulary, none of pad/bos/eos "
                         f"{reserved_ids}, got {ids}")
    v.update(zip(IMAGE_ID_KEYS, ids))
    return v


def check_mixer_type(kind, spec, num_attention_heads):
    """One mixer_types entry, validated and with its numbers made ints; raises ValueError."""
    spec = dict(spec)
    mixer = spec.get("mixer")
    if mixer not in MIXERS:
        raise ValueError(f"mixer type {kind}: mixer must be one of {MIXERS}, got {mixer!r}")
    need = {"kda": (), "attention": ("window", "dilation", "kv_heads", "head_dim", "rope_dims", "extend", "conv"),
            "csa": ("head_dim", "compress", "overlap", "top_k", "window", "index_heads", "index_dim", "rope_dims", "extend", "conv"),
            "hca": ("head_dim", "compress", "overlap", "window", "rope_dims", "extend", "conv")}[mixer]
    if set(spec) != {"mixer", *need}:
        raise ValueError(f"mixer type {kind} ({mixer}) needs exactly the keys {sorted(need)}, got {sorted(set(spec) - {'mixer'})}")
    for key in need:
        if key in ("overlap", "extend"):
            spec[key] = bool(spec[key])
        elif not (key == "window" and spec[key] is None and mixer == "attention"):
            spec[key] = int(spec[key])
    if mixer == "kda":
        return spec
    if spec["head_dim"] < 2 or spec["conv"] < 2:
        raise ValueError(f"mixer type {kind}: need head_dim >= 2 and conv >= 2, got {spec}")
    if spec["rope_dims"] % 2 or not 0 <= spec["rope_dims"] <= spec["head_dim"]:
        raise ValueError(f"mixer type {kind}: rope_dims must be even and between 0 and head_dim, got {spec['rope_dims']}")
    if mixer == "attention":
        if spec["window"] is not None and spec["window"] < 2:
            raise ValueError(f"mixer type {kind}: window must be >= 2 or None, got {spec['window']}")
        if spec["dilation"] < 1 or spec["kv_heads"] < 1 or num_attention_heads % spec["kv_heads"]:
            raise ValueError(f"mixer type {kind}: need dilation >= 1 and kv_heads dividing {num_attention_heads}, got {spec}")
    else:
        if spec["compress"] < 2 or spec["window"] < 1:
            raise ValueError(f"mixer type {kind}: need compress >= 2 and window >= 1, got {spec}")
        if mixer == "csa" and (spec["top_k"] < 1 or spec["index_heads"] < 1 or spec["index_dim"] < 1):
            raise ValueError(f"mixer type {kind}: need top_k, index_heads and index_dim >= 1, got {spec}")
    return spec


class Budgie2Config(PretrainedConfig):
    """Decoder-only hybrid: `block_pattern` (one kind of `mixer_types` per layer) repeated `num_blocks` times.
    num_hidden_layers (len(block_pattern) * num_blocks) is derived and cannot be set.

    Every layer is  x += mixer(norm(x))  then  x += ffn(norm(x)); the mixer is the layer kind's (see the module
    docstring and DEFAULT_MIXER_TYPES). All attention kinds have `num_attention_heads` query heads, QK-norm and a
    learned sink logit per head (`attention_sinks`), and a depthwise causal conv before Q and another before K/V.

    FFN: a depthwise causal conv, then a stack of linear layers, deeper than the usual two:
    d -> w1 -> ... -> wn -> d with `intermediate_size` = [w1 .. wn]. After hidden layer k the activation is SiLU,
    except the middle one (k = n // 2), a dSiLU shifted to be 0 at 0. An int w means [w] * ffn_hidden_layers; a list
    of such lists (one per block, or one per layer) gives layers different shapes. [1600] * 3 at d = 1280 is the
    same 1.25x expansion as Budgie 1, ~2.8x of a plain two-matrix FFN in parameters.

    KDA (kda.py): `kda_heads` heads of `kda_head_dim`, run `kda_chunk` tokens at a time. Each head has a fixed base
    half-life; the bases of all KDA layers together form one log-uniform grid over `kda_half_life_range`, staggered
    by layer. Per token and key channel the decay is that base times softplus(a(u) + dt_bias + a_up(a_down(u))) /
    ln 2, a_down of rank `kda_gate_rank`; per token and head a write strength beta = sigmoid(b(u)). Outputs are
    RMS-normed per head (learned gain), gated per head (`kda_head_gate`) and scaled by a learned per-channel
    LayerScale started at `kda_output_init`. The state resets at every document start (`bos_token_id`).
    `kda_state_dtype` is how a decoding cache stores the state: "float16" (default) with one fp32 scale per
    (head, key row), or "float32"; the arithmetic is fp32 either way. fp16 storage was measured at 7.5e-4 relative
    RMS output error after 64k decoded tokens (tests/test_kda.py), and halves the fixed part of the cache.
    `kda_half_life_layers` (None = this model's KDA layer count) is the number of KDA layers the half-life grid is laid
    out for: a model grown by appending blocks (train/growth.py) sets it to the full model's count, so its existing
    layers keep their half-lives when blocks are added.

    CSA / HCA (compressed.py): see DEFAULT_MIXER_TYPES. The CSA indexer is trained by a KL loss towards the
    attention's own (detached) weights over the entries it selected, on a detached input, so it trains nothing
    else; Budgie2ForCausalLM adds it times `indexer_loss_weight`. `csa_dense` makes every CSA layer attend to all
    entries (an indexer warm-up phase, as DeepSeek-V3.2's dense warm-up; the KL then covers all entries).

    `kv_share` maps a reader layer to the earlier owner layer of the same kind whose K/V (CSA: compressed entries and
    indexer keys) it reuses; the reader keeps its own queries, indexer queries and FFN. The default: blocks 2, 4, ...
    read the SHARED_KINDS layers (MQA, CSA) of the block before. Pass {} to turn sharing off.

    Input: a frequency-sorted adaptive embedding (clusters split at `adaptive_cutoffs` in frequency rank, each
    `adaptive_div` times narrower, projected up to hidden_size). Engram memory (engram.py): the suffix n-grams of
    orders `engram_orders` ending at each token are hashed by `engram_heads` hash functions into tables of
    `engram_buckets` rows of `engram_dim` (one table per order, a slice per head); the rows found, concatenated,
    are one memory vector per token, read through a context-gated projection into the residual stream in front of
    each layer of `engram_layers` (0 = on top of the embedding). `engram_offload` keeps the Engram tables in host
    memory as fp32 master weights, the GPU only ever holding the rows a batch reads (engram_offload.py). Output: an adaptive softmax tied to the adaptive
    tables, logits soft-capped at `logit_softcap`.

    `rope_extension` (None = off): {"type": "linear" | "yarn", "factor": s, "original_max_position_embeddings": L,
    ...} stretches the rotary positions of the kinds with `extend` (rotary.py).

    `vision_config` (None = text only) adds image input (vision.py), keys as in DEFAULT_VISION_CONFIG; see
    processing_budgie2.py for the token layout.
    """

    model_type = "budgie2"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        hidden_size=1280,
        block_pattern=DEFAULT_PATTERN,
        num_blocks=10,
        intermediate_size=(1600, 1600, 1600),
        ffn_hidden_layers=3,
        num_attention_heads=24,
        mixer_types=None,
        kv_share=None,
        qk_norm=True,
        attention_sinks=True,
        ffn_conv_kernel=4,
        kda_heads=24,
        kda_head_dim=128,
        kda_conv_kernel=4,
        kda_chunk=128,
        kda_half_life_range=(16, 1048576),
        kda_gate_rank=64,
        kda_head_gate=True,
        kda_output_init=1.0,
        kda_state_dtype="float16",
        kda_half_life_layers=None,
        indexer_loss_weight=1.0,
        csa_dense=False,
        engram_orders=(2, 3, 4),
        engram_heads=8,
        engram_buckets=491520,
        engram_dim=64,
        engram_layers=(0, 20, 60),
        engram_offload=False,
        adaptive_cutoffs=(12288, 24576, 53248),
        adaptive_div=2,
        logit_softcap=50.0,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        rope_extension=None,
        vision_config=None,
        max_position_embeddings=524288,
        initializer_range=0.025,
        fp32_residual=True,
        use_cache=True,
        pad_token_id=PAD_ID,
        bos_token_id=DOC_START_ID,
        eos_token_id=DOC_START_ID,
        tie_word_embeddings=True,
        **kwargs,
    ):
        kwargs.pop("num_hidden_layers", None)  # derived
        self.block_pattern = list(block_pattern)
        self.num_blocks = int(num_blocks)
        self.num_attention_heads = int(num_attention_heads)
        given = mixer_types if mixer_types is not None else DEFAULT_MIXER_TYPES
        self.mixer_types = {k: check_mixer_type(k, v, self.num_attention_heads) for k, v in given.items()}
        unknown = sorted(set(self.block_pattern) - set(self.mixer_types))
        if unknown or not self.block_pattern or self.num_blocks < 1:
            raise ValueError(f"block_pattern {self.block_pattern} must be non-empty and use only kinds of mixer_types "
                             f"{sorted(self.mixer_types)} (unknown: {unknown}), num_blocks >= 1")
        self.num_hidden_layers = len(self.block_pattern) * self.num_blocks

        if isinstance(intermediate_size, (list, tuple)):
            intermediate_size = [list(map(int, w)) if isinstance(w, (list, tuple)) else int(w) for w in intermediate_size]
            per_layer_shapes = intermediate_size and isinstance(intermediate_size[0], list)
            if per_layer_shapes and len(intermediate_size) not in (self.num_blocks, self.num_hidden_layers):
                raise ValueError(
                    f"intermediate_size has {len(intermediate_size)} FFN shapes; expected {self.num_blocks} (per block) "
                    f"or {self.num_hidden_layers} (per layer)")
        widths = [w for shape in (intermediate_size if isinstance(intermediate_size, list) else [intermediate_size])
                  for w in (shape if isinstance(shape, list) else [shape])]
        if not widths or min(widths) < 2 or (isinstance(intermediate_size, list) and not intermediate_size):
            raise ValueError(f"intermediate_size must be non-empty with every width >= 2, got {intermediate_size}")
        self.intermediate_size = intermediate_size
        self.ffn_hidden_layers = int(ffn_hidden_layers)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.qk_norm = qk_norm
        self.attention_sinks = attention_sinks
        self.ffn_conv_kernel = ffn_conv_kernel

        self.kda_heads, self.kda_head_dim = int(kda_heads), int(kda_head_dim)
        self.kda_conv_kernel, self.kda_chunk, self.kda_gate_rank = int(kda_conv_kernel), int(kda_chunk), int(kda_gate_rank)
        self.kda_half_life_range = [float(kda_half_life_range[0]), float(kda_half_life_range[1])]
        self.kda_head_gate, self.kda_output_init = bool(kda_head_gate), float(kda_output_init)
        lo, hi = self.kda_half_life_range
        if (self.kda_heads < 1 or self.kda_head_dim < 1 or self.kda_conv_kernel < 2 or self.kda_chunk < 1
                or self.kda_gate_rank < 1 or not 0 < lo <= hi):
            raise ValueError("need kda_heads, kda_head_dim, kda_chunk, kda_gate_rank >= 1, kda_conv_kernel >= 2 and "
                             "0 < kda_half_life_range[0] <= [1]")
        if kda_state_dtype not in KDA_STATE_DTYPES:
            raise ValueError(f"kda_state_dtype must be one of {KDA_STATE_DTYPES}, got {kda_state_dtype!r}")
        self.kda_state_dtype = kda_state_dtype
        self.kda_half_life_layers = None if kda_half_life_layers is None else int(kda_half_life_layers)
        self.indexer_loss_weight, self.csa_dense = float(indexer_loss_weight), bool(csa_dense)

        self.engram_orders = [int(n) for n in engram_orders]
        self.engram_heads, self.engram_buckets, self.engram_dim = int(engram_heads), int(engram_buckets), int(engram_dim)
        self.engram_layers = [int(i) for i in engram_layers]
        self.engram_offload = bool(engram_offload)
        if self.engram_orders:
            if self.engram_orders != sorted(set(self.engram_orders)) or self.engram_orders[0] < 2:
                raise ValueError(f"engram_orders must be increasing and >= 2, got {self.engram_orders}")
            if not 1 <= self.engram_heads <= len(NGRAM_HASH_BASES) or self.engram_dim < 1:
                raise ValueError(f"engram_heads must be 1..{len(NGRAM_HASH_BASES)} and engram_dim >= 1")
            if self.engram_buckets < self.engram_heads or self.engram_buckets % self.engram_heads:
                raise ValueError(f"engram_buckets {self.engram_buckets} must divide evenly into {self.engram_heads} head slices")
            if (not self.engram_layers or self.engram_layers != sorted(set(self.engram_layers))
                    or not 0 <= self.engram_layers[0] <= self.engram_layers[-1] < self.num_hidden_layers):
                raise ValueError(f"engram_layers must be increasing layer indices in [0, {self.num_hidden_layers}), got {self.engram_layers}")

        self.adaptive_cutoffs = [int(c) for c in adaptive_cutoffs]
        self.adaptive_div = adaptive_div
        self.logit_softcap = logit_softcap
        cuts = self.adaptive_cutoffs
        if cuts != sorted(set(cuts)) or (cuts and (cuts[0] < 1 or cuts[-1] >= vocab_size)):
            raise ValueError(f"adaptive_cutoffs must be increasing and inside (0, vocab_size), got {cuts}")
        for i in range(len(cuts) + 1):
            if hidden_size // adaptive_div**i < 1:
                raise ValueError(f"adaptive cluster {i} would have width {hidden_size // adaptive_div**i}; it must be >= 1")
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        if rope_extension is not None:
            rope_extension = dict(rope_extension)
            if rope_extension.get("type") not in ("linear", "yarn") or float(rope_extension.get("factor", 0)) < 1:
                raise ValueError(f"rope_extension needs type 'linear' or 'yarn' and factor >= 1, got {rope_extension}")
            if rope_extension["type"] == "yarn" and not rope_extension.get("original_max_position_embeddings"):
                raise ValueError("rope_extension type 'yarn' needs original_max_position_embeddings")
        self.rope_extension = rope_extension
        self.vision_config = None if vision_config is None else check_vision_config(vision_config, vocab_size, (pad_token_id, bos_token_id, eos_token_id))
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.fp32_residual = fp32_residual
        self.use_cache = use_cache

        if kv_share is None:
            kv_share = self._default_kv_share()
        self.kv_share = {int(r): int(o) for r, o in kv_share.items()}  # JSON turns the keys into strings
        kinds = self.layer_kinds
        for reader, owner in self.kv_share.items():
            if (not (0 <= owner < reader < self.num_hidden_layers) or kinds[owner] != kinds[reader] or owner in self.kv_share
                    or self.mixer_types[kinds[owner]]["mixer"] not in ("attention", "csa")):
                raise ValueError(f"kv_share {reader} <- {owner}: the owner must be an earlier attention or CSA layer of the "
                                 f"same kind that is not itself a reader")

        # Written out explicitly: save_pretrained only adds the entry for the class being
        # saved, so saving a Budgie2ForCausalLM would otherwise leave AutoModel unresolvable.
        kwargs.setdefault("auto_map", {
            "AutoConfig": "configuration_budgie2.Budgie2Config",
            "AutoModel": "modeling_budgie2.Budgie2Model",
            "AutoModelForCausalLM": "modeling_budgie2.Budgie2ForCausalLM",
        })
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.num_hidden_layers = len(self.block_pattern) * self.num_blocks

    def to_dict(self):
        d = super().to_dict()
        for key in ("rope_extension", "vision_config", "kda_half_life_layers"):
            if d.get(key) is None:
                d.pop(key, None)
        return d

    @property
    def has_vision(self):
        return getattr(self, "vision_config", None) is not None

    @property
    def image_pixels_per_token(self):
        """Side in pixels of the square one image token covers (patch_size * pixel_shuffle, 32); None without vision."""
        if not self.has_vision:
            return None
        return self.vision_config["tower"]["patch_size"] * self.vision_config["pixel_shuffle"]

    @property
    def has_engram(self):
        return bool(self.engram_orders)

    @property
    def layer_pattern(self):
        return list(self.block_pattern)

    @property
    def layer_kinds(self):
        return self.block_pattern * self.num_blocks

    def layer_spec(self, i):
        return self.mixer_types[self.layer_kinds[i]]

    def mixer(self, i):
        """"kda", "attention", "csa" or "hca": what layer i's token mixer is."""
        return self.layer_spec(i)["mixer"]

    def kda_layers(self):
        """The indices of the KDA layers, in order."""
        return [i for i in range(self.num_hidden_layers) if self.mixer(i) == "kda"]

    def kv_owner(self, i):
        """The layer whose K/V layer i reads, or None if layer i computes its own."""
        return self.kv_share.get(i)

    def _default_kv_share(self):
        """Odd-numbered blocks (2nd, 4th, ...) read the SHARED_KINDS layers of the block before them."""
        size, share = len(self.block_pattern), {}
        for block in range(1, self.num_blocks, 2):
            for pos, kind in enumerate(self.block_pattern):
                if kind in SHARED_KINDS and kind in self.mixer_types:
                    share[block * size + pos] = (block - 1) * size + pos
        return share

    def rope_tables(self):
        """The rotary tables the layers use: sorted (rope_dims, extend) pairs."""
        out = set()
        for kind in set(self.block_pattern):
            spec = self.mixer_types[kind]
            if spec["mixer"] != "kda" and spec["rope_dims"]:
                out.add((spec["rope_dims"], spec["extend"]))
        return sorted(out)

    @property
    def ffn_shapes(self):
        """The hidden widths of every layer's FFN: a list (one per layer) of lists."""
        w = self.intermediate_size
        if not isinstance(w, list):
            return [[w] * self.ffn_hidden_layers] * self.num_hidden_layers
        if not isinstance(w[0], list):
            return [list(w)] * self.num_hidden_layers
        if len(w) == self.num_hidden_layers:
            return [list(s) for s in w]
        return [list(s) for s in w for _ in self.block_pattern]  # one per block

    @property
    def adaptive_cuts(self):
        """Boundaries of the frequency-rank clusters: [0, *cutoffs, vocab_size]."""
        return [0, *self.adaptive_cutoffs, self.vocab_size]
