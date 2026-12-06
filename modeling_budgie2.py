"""Budgie 2: the Hugging Face model classes. The layers they are built from each live in their own module:

    norms.py         RMSNorm, QKNorm
    activations.py   centered dSiLU
    rotary.py        RotaryEmbedding (full and partial RoPE, YaRN)
    convolution.py   CausalConv (causal-conv1d kernel or PyTorch)
    sdpa.py          attention with a learned sink
    patterns.py      AttentionPattern: windowed / dilated
    kda.py           KDAMixer (Kimi Delta Attention; recurrences in retention.py, kda_manual.py)
    attention.py     Attention (SWA, MQA)
    compressed.py    CompressedAttention (CSA, HCA)
    feedforward.py   FeedForward
    decoder.py       DecoderLayer
    cache.py         Budgie2Cache
    embeddings.py    AdaptiveInput, Budgie2Embedding
    engram.py        EngramMemory, EngramInjection
    head.py          AdaptiveSoftmaxHead
    vision.py        Budgie2Vision (image input, when config.vision_config is set)

Loads through the Auto classes -- registered below for `import budgie2`, and exported with the
checkpoint through `auto_map` for `trust_remote_code=True`:

    AutoConfig.from_pretrained(path)
    AutoModel.from_pretrained(path)              # Budgie2Model, hidden states only
    AutoModelForCausalLM.from_pretrained(path)   # Budgie2ForCausalLM
"""

import torch
from torch import nn

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from .attention import Attention
from .cache import Budgie2Cache
from .compressed import CompressedAttention
from .configuration_budgie2 import DEFAULT_VISION_CONFIG, IMAGE_ID_KEYS, Budgie2Config, check_vision_config
from .convolution import CausalConv
from .decoder import DecoderLayer
from .documents import has_boundaries, positions as document_sample_positions, segments as document_segments
from .embeddings import Budgie2Embedding
from .engram import EngramInjection
from .head import AdaptiveSoftmaxHead
from .kda import KDAMixer
from .norms import QKNorm, RMSNorm
from .retention import document_positions
from .rotary import RotaryEmbedding
from .vision import Budgie2Vision, DepthwiseConv2d, VisionAttention, load_tower_weights


def _fresh(t):
    """Not loaded from a checkpoint (transformers flags those), so _init_weights may set it."""
    return t is not None and not getattr(t, "_is_hf_initialized", False)


class Budgie2PreTrainedModel(PreTrainedModel):
    config_class = Budgie2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True

    def _init_weights(self, module):
        super()._init_weights(module)  # Linear / Embedding / RMSNorm
        with torch.no_grad():
            if isinstance(module, QKNorm) and _fresh(module.weight):
                module.weight.fill_(1.0)  # transformers only recognises norm classes named ...RMSNorm
            elif isinstance(module, CausalConv) and _fresh(module.weight):
                module.reset_parameters()
            elif isinstance(module, (Attention, CompressedAttention)):
                if _fresh(module.sinks):
                    module.sinks.zero_()
                if getattr(module, "pool_bias", None) is not None and _fresh(module.pool_bias):
                    module.pool_bias.zero_()                # pooling starts from the score projections alone
                if getattr(module, "idx_pool_bias", None) is not None and _fresh(module.idx_pool_bias):
                    module.idx_pool_bias.zero_()
            elif isinstance(module, KDAMixer):
                for t in (module.a_proj.weight, module.dt_bias, module.a_up.weight, module.a_up.bias, module.b_proj.bias):
                    if _fresh(t):
                        t.zero_()                           # every channel starts at its head's half-life, beta ~0.5
                if _fresh(module.gain):
                    module.gain.fill_(1.0)
                if _fresh(module.g):
                    module.g.fill_(self.config.kda_output_init)
            elif isinstance(module, DepthwiseConv2d) and _fresh(module.weight):
                module.reset_parameters()                   # 2-D vision convs start as the identity
            elif isinstance(module, VisionAttention):
                if module.pool_score is not None and _fresh(module.pool_score):
                    module.pool_score.zero_()
            elif isinstance(module, AdaptiveSoftmaxHead) and module.cluster_vectors is not None and _fresh(module.cluster_vectors):
                module.cluster_vectors.normal_(0.0, self.config.initializer_range)


class Budgie2Model(Budgie2PreTrainedModel):
    def __init__(self, config: Budgie2Config):
        super().__init__(config)
        self.embed = Budgie2Embedding(config)
        ext = getattr(config, "rope_extension", None)
        # Rotary tables by (rope_dims, extend); no parameters, so a plain dict
        self.rotary = {key: RotaryEmbedding(key[0], config.rope_theta, ext if key[1] else None) for key in config.rope_tables()}
        self.layers = nn.ModuleList([DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        # Engram injection points (config.engram_layers), in front of their layer
        self.engram = None
        if config.has_engram:
            self.engram = nn.ModuleList([EngramInjection(config, self.embed.engram.out_dim) for _ in config.engram_layers])
            self._engram_at = {layer: j for j, layer in enumerate(config.engram_layers)}
        # Image input (config.vision_config); no module at all for a text-only model.
        self.vision = Budgie2Vision(config) if config.has_vision else None
        # The layers whose K/V some later layer reads (config.kv_share): only these are kept while the stack runs.
        self._kv_last_reader = {}
        for j in range(config.num_hidden_layers):
            owner = config.kv_owner(j)
            if owner is not None:
                self._kv_last_reader[owner] = j
                if isinstance(self.layers[j].mixer, CompressedAttention):
                    self.layers[j].mixer.set_owner(self.layers[owner].mixer)
        self.has_kda = any(layer.kind == "kda" for layer in self.layers)
        self.indexer_loss = None      # mean KL of the CSA indexers after a training forward (with grad; only the indexers')
        self.gradient_checkpointing = False
        self.post_init()

    def put_images(self, x, input_ids, pixel_values, pixel_attention_mask, spatial_shapes):
        """x with the <|image_pad|> positions of input_ids replaced, in order (batch row by row, each image row-major), by
        the projected features of the images (Budgie2Processor's pixel_values / pixel_attention_mask / spatial_shapes).
        Ids with no <|image_pad|> in them (a decode step after the prompt) leave x as it is, so generate() may pass the
        images on every step."""
        if self.vision is None:
            raise ValueError("pixel_values given, but this model has no vision_config (see Budgie2ForCausalLM.add_vision)")
        if input_ids is None or pixel_attention_mask is None or spatial_shapes is None:
            raise ValueError("pixel_values needs input_ids (to find the <|image_pad|> positions), pixel_attention_mask and spatial_shapes")
        is_image = input_ids == self.config.vision_config["image_token_id"]
        n_slots = int(is_image.sum())
        if n_slots == 0:
            return x
        s = self.config.vision_config["pixel_shuffle"]
        need = int((spatial_shapes[:, 0] // s * (spatial_shapes[:, 1] // s)).sum())
        if n_slots != need:
            raise ValueError(f"input_ids have {n_slots} <|image_pad|> tokens, but the {len(spatial_shapes)} images need {need} "
                             f"(processing_budgie2.expand_images writes them)")
        feats = self.vision(pixel_values, pixel_attention_mask, spatial_shapes).to(x.dtype)
        return x.masked_scatter(is_image[..., None], feats)

    def get_input_embeddings(self):
        return self.embed.adaptive.tok[0]

    def set_input_embeddings(self, value):
        self.embed.adaptive.tok[0] = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        inputs_embeds=None,
        use_cache=None,
        pixel_values=None,
        pixel_attention_mask=None,
        spatial_shapes=None,
        document_starts=None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        """document_starts [B, T] bool: document masking (documents.py), True at the first token of each packed
        document; every document is then computed as if it were alone. Forwards without a cache or padding."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        cfg = self.config
        if not has_boundaries(document_starts):
            document_starts = None
        elif use_cache:
            raise ValueError("document_starts is for forwards without a cache (use_cache=False)")
        else:
            use_cache = False
        use_cache = cfg.use_cache if use_cache is None else use_cache
        if use_cache and not isinstance(past_key_values, Budgie2Cache):
            if past_key_values is not None and past_key_values.get_seq_length() > 0:
                raise ValueError("past_key_values must be a Budgie2Cache (the model's own cache), or empty")
            past_key_values = Budgie2Cache(cfg)  # replaces the generic cache generate() may have made
        cache = past_key_values if use_cache else None

        sample_pos = None
        if document_starts is not None:
            if attention_mask is not None and not bool(attention_mask.all()):
                raise ValueError("document_starts with padding (attention_mask) is not supported: give padding no loss instead")
            ref = input_ids if input_ids is not None else inputs_embeds
            if tuple(document_starts.shape) != tuple(ref.shape[:2]):
                raise ValueError(f"document_starts {tuple(document_starts.shape)} does not match the input {tuple(ref.shape[:2])}")
            sample_pos = document_sample_positions(document_starts.to(ref.device))
            document_segments(sample_pos)          # the documents' boundaries, read back once for every layer
        if inputs_embeds is None:
            x = self.embed(input_ids)
            memory = self.embed.memory(input_ids, cache, sample_pos)
        else:
            x, memory = inputs_embeds, None
        if pixel_values is not None:
            x = self.put_images(x, input_ids, pixel_values, pixel_attention_mask, spatial_shapes)
        B, T = x.shape[:2]
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = sample_pos - 1 if sample_pos is not None else (torch.arange(T, device=x.device) + past)[None]
        if attention_mask is not None and (attention_mask.dim() != 2 or bool(attention_mask.all())):
            attention_mask = None  # nothing is padded
        token_mask = attention_mask[:, -T:] if attention_mask is not None else None
        rope = {key: rot(position_ids) for key, rot in self.rotary.items()}

        doc_pos = None
        if self.has_kda:
            # Position within the current document, counted from the last bos (or the start of the sequence); with
            # `inputs_embeds` there are no ids, so the whole sequence is one document.
            is_bos = (input_ids == cfg.bos_token_id) if input_ids is not None else torch.zeros(B, T, dtype=torch.bool, device=x.device)
            if document_starts is not None:
                is_bos = is_bos | document_starts.to(is_bos.device).bool()
            doc_pos = document_positions(is_bos, cache.last_doc_pos if cache is not None else None, token_mask)

        for layer in self.layers:
            if isinstance(layer.mixer, CompressedAttention):
                layer.mixer.aux = None
        shared = {}  # what the owner layers hand to the layers that read them
        for i, layer in enumerate(self.layers):
            if memory is not None and i in self._engram_at:
                x = x + self.engram[self._engram_at[i]](x, memory).to(x.dtype)
            owner = cfg.kv_owner(i)
            x, kv = layer(x, rope, cache, shared[owner] if owner is not None else None, token_mask, attention_mask, past,
                          sample_pos, doc_pos)
            if owner is None and i in self._kv_last_reader:   # not every owner is read; its K/V must not outlive the layer then
                shared[i] = kv
            elif owner is not None and self._kv_last_reader[owner] == i:
                del shared[owner]                      # nothing reads it after this layer
        kl, n, aux_seen = 0.0, 0, False
        for layer in self.layers:
            aux = getattr(layer.mixer, "aux", None)
            if aux is not None:
                kl, n, aux_seen = kl + aux[0], n + aux[1], True
                layer.mixer.aux = None
        # n is a tensor (the count of queries that had a selection): dividing by max(n, 1) needs no read-back to the host
        self.indexer_loss = kl / torch.as_tensor(n).clamp_min(1) if aux_seen else None
        if cache is not None:
            cache.seen += T
            if doc_pos is not None:
                cache.last_doc_pos = doc_pos[:, -1].clone()
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x), past_key_values=cache)


class Budgie2ForCausalLM(Budgie2PreTrainedModel, GenerationMixin):
    """Budgie2Model plus the adaptive-softmax head, tied to the input tables. With labels the loss is returned (in
    training plus config.indexer_loss_weight times the CSA indexer loss; `lm_loss` keeps the LM part) and `logits` is None; without, `logits` are log-probabilities over the whole vocabulary
    in token-id order."""

    _tied_weights_keys = {}

    def __init__(self, config: Budgie2Config):
        super().__init__(config)
        self.model = Budgie2Model(config)
        self.head = AdaptiveSoftmaxHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return None  # the head reuses the input tables

    def add_vision(self, vision_config=None, tower_weights=None):
        """Give a text model image input: set config.vision_config (default DEFAULT_VISION_CONFIG) and build the vision
        tower and projector on the model's device and dtype, initialised as the rest of Budgie is (Linear weights
        N(0, initializer_range), zero biases, unit norms). tower_weights (a tower weights file, e.g. Budgie 1's MAE
        tower from tools/convert_mae_tower.py; vision.load_tower_weights) replaces the tower's initialisation; the
        projector is always new. Every text weight is left as it is. Returns the new Budgie2Vision."""
        cfg = self.config
        if self.model.vision is not None:
            raise ValueError("this model already has a vision tower")
        before = cfg.vision_config
        cfg.vision_config = check_vision_config(vision_config or DEFAULT_VISION_CONFIG, cfg.vocab_size,
                                                (cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id))
        try:
            ref = next(self.parameters())
            vision = Budgie2Vision(cfg)
            vision.apply(self._init_weights)
            if tower_weights is not None:
                load_tower_weights(vision.tower, tower_weights)
        except BaseException:
            cfg.vision_config = before      # a refused weights file must not leave a config that promises a tower
            raise
        self.model.vision = vision.to(ref.device, ref.dtype)
        return self.model.vision

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep: int | torch.Tensor = 0,
        pixel_values=None,
        pixel_attention_mask=None,
        spatial_shapes=None,
        document_starts=None,
        loss_reduction: str = "mean",
        kd_targets=None,
        kd_alpha: float = 0.0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """loss_reduction (with labels): "mean" = mean next-token NLL over the unignored tokens (training);
        "sequence" = each row's summed NLL, shape [batch], with gradients (preference training, train_dpo.py).

        kd_targets (with labels, "mean" only): a teacher's soft targets as kd/teacher.py returns them, a dict of
        "ids" [B, T, k], "logp" [B, T, k], "logp_rest" [B, T], "valid" [B, T], where position t is the teacher's
        distribution of token t + 1. With kd_alpha > 0 the loss is, per position, (1 - kd_alpha) * NLL + kd_alpha * KD
        (head.kd_loss) where valid is True and the label is not ignored, and the plain NLL elsewhere (rows no teacher
        scored keep their next-token gradient), averaged over the labelled positions; self.lm_loss keeps the NLL, self.kd_loss the
        KD cross-entropy, self.kd_kl the KL to the teacher's top-k + rest distribution and, when kd_targets has
        "target_logp", self.kd_teacher_nll the teacher's own next-token loss on those positions, for logging.
        kd_alpha = 0 (the default) is the plain loss."""
        if loss_reduction not in ("mean", "sequence"):
            raise ValueError(f"loss_reduction must be 'mean' or 'sequence', not {loss_reduction!r}")
        distill = kd_targets is not None and kd_alpha > 0
        if distill and (labels is None or loss_reduction != "mean"):
            raise ValueError("kd_targets need labels and loss_reduction='mean'")
        if labels is not None and self.config.has_vision:
            v = self.config.vision_config               # the image span is input, never something to predict
            ids = torch.tensor([v[k] for k in IMAGE_ID_KEYS], device=labels.device)
            labels = labels.masked_fill(torch.isin(labels, ids), -100)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
            document_starts=document_starts,
            **kwargs,
        )
        hidden, table = out.last_hidden_state, self.model.embed.adaptive
        if labels is not None:
            self.kd_loss = self.kd_kl = self.kd_teacher_nll = None
            if distill:
                loss = self._distill_loss(hidden, labels, table, kd_targets, float(kd_alpha))
            else:
                loss = (self.head.sequence_nll(hidden, labels, table) if loss_reduction == "sequence"
                        else self.head.loss(hidden, labels, table))
                self.lm_loss = loss.detach()
            aux = self.model.indexer_loss
            if aux is not None and loss_reduction == "mean" and self.config.indexer_loss_weight:
                # The indexer loss trains the CSA indexers only (their inputs and targets are detached), so adding it
                # changes no other gradient; self.lm_loss is the language-model loss alone, for logging.
                loss = loss + self.config.indexer_loss_weight * aux
            return CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=out.past_key_values)
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return CausalLMOutputWithPast(logits=self.head.log_probs(hidden[:, keep, :], table), past_key_values=out.past_key_values)

    def _distill_loss(self, hidden, labels, table, kd, alpha):
        """The distillation loss (see forward), per position: a position with teacher targets gets
        (1 - alpha) * NLL + alpha * KD, one without (no teacher scored its row, a Budgie-only token, an image span) its
        plain NLL, so rows the teachers could not keep up with are never dropped from the loss, not even at alpha = 1.
        All of it is averaged over the positions with a label. The NLL over all positions is always computed, since it
        is what gets logged and compared with the teacher; at alpha >= 1 with every position covered, without
        gradients."""
        d, dev = hidden.shape[-1], hidden.device
        ids, logp, rest = (kd[key][:, :-1].to(dev) for key in ("ids", "logp", "logp_rest"))
        labelled = labels[:, 1:].to(dev) >= 0
        valid = kd["valid"][:, :-1].to(dev).bool() & labelled
        n_kd, n_label = torch.stack([valid.sum(), labelled.sum()]).tolist()      # one host sync per step
        covered = n_kd == n_label
        with torch.set_grad_enabled(torch.is_grad_enabled() and (alpha < 1 or not covered)):
            nll = self.head.loss(hidden, labels, table)
        k = ids.shape[-1]
        kd_ce = self.head.kd_loss(hidden[:, :-1].reshape(-1, d), table, ids.reshape(-1, k), logp.reshape(-1, k),
                                  rest.reshape(-1), valid.reshape(-1))
        self.lm_loss, self.kd_loss = nll.detach(), kd_ce.detach()
        self.kd_kl = self.kd_loss - self.head.teacher_entropy(logp, rest, valid)
        if "target_logp" in kd:                 # the teacher's own next-token loss on the distilled positions
            t = kd["target_logp"][:, :-1].to(dev).float()
            ok = valid & torch.isfinite(t)
            self.kd_teacher_nll = -(t.masked_fill(~ok, 0.0).sum() / ok.sum().clamp_min(1))
        if covered:
            return (1 - alpha) * nll + alpha * kd_ce if alpha < 1 else kd_ce
        # Partly covered: N * nll_all - alpha * K * nll_kd + alpha * K * kd, over N, with nll_kd the mean NLL of the K
        # positions that have targets (labels of the others ignored).
        kd_labels = labels.clone().to(dev)
        kd_labels[:, 1:] = kd_labels[:, 1:].masked_fill(~valid, -100)
        nll_kd = self.head.loss(hidden, kd_labels, table)
        return nll + alpha * (n_kd / max(n_label, 1)) * (kd_ce - nll_kd)


AutoConfig.register(Budgie2Config.model_type, Budgie2Config, exist_ok=True)
AutoModel.register(Budgie2Config, Budgie2Model, exist_ok=True)
AutoModelForCausalLM.register(Budgie2Config, Budgie2ForCausalLM, exist_ok=True)

# Written into config.json as `auto_map` and the source files copied next to the weights on
# save_pretrained, so a checkpoint directory loads with trust_remote_code=True on a machine
# that has never seen this package.
Budgie2Config.register_for_auto_class()
Budgie2Model.register_for_auto_class("AutoModel")
Budgie2ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
