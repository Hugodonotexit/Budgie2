"""The distillation teacher: a Qwen3.5 language model whose next-token distributions are mapped onto Budgie's
vocabulary (vocab_map.py) and cut to their top k tokens plus one "rest" bucket.

    teacher = Teacher("Qwen/Qwen3.5-4B", device="cuda:0")
    out = teacher(student_ids)           # [B, T] Budgie ids -> dict of torch tensors on the teacher's device
    out["ids"]        [B, T, k] int32    Budgie ids of the k most likely next tokens, most likely first
    out["logp"]       [B, T, k] fp16     their log-probabilities (mapped distribution, exact: see vocab_map.py)
    out["logp_rest"]  [B, T]    fp16     log of the probability of every other token (-inf when there is none)
    out["valid"]      [B, T]    bool     whether position t's prediction (of token t + 1) may be used
    out["target_logp"] [B, T]   fp32     the log-probability the teacher gives the actual token t + 1 (NaN where not
                                         valid): its next-token loss on the same positions, for logging and the stop
                                         rule (docs/distillation.md)

Position t holds the teacher's distribution of token t + 1, the same alignment as labels[:, 1:] against
hidden[:, :-1] in the student's loss; the last position has no target in the batch and is never valid.

The teacher reads exactly the student's packed rows, mapped to Qwen ids: documents separated by <|endoftext|>,
which is Qwen's own pretraining format, so it sees across a document start where Budgie's KDA state resets
(docs/distillation.md). It is text only: Qwen3_5ForCausalLM loads the language model of the
Qwen3_5ForConditionalGeneration checkpoint and skips the vision tower and the MTP head.
"""

import numpy as np
import torch

from ..configuration_budgie2 import DEFAULT_VISION_CONFIG, DOC_START_ID, IMAGE_ID_KEYS
from ..vocab_map import load_maps

DEFAULT_TEACHER = "Qwen/Qwen3.5-4B"
IMAGE_START_ID = DEFAULT_VISION_CONFIG["image_start_id"]
IMAGE_IDS = tuple(DEFAULT_VISION_CONFIG[k] for k in IMAGE_ID_KEYS)


def kd_valid(student_ids, kd_mask, doc_start_id=DOC_START_ID, image_start_id=IMAGE_START_ID, image_ids=IMAGE_IDS):
    """[B, T] bool: True where the teacher's prediction at position t (of token t + 1) is usable. Both token t and
    token t + 1 must be

    * a token the teacher can read (kd_mask from VocabMaps.teacher_input_ids: not padding or another Budgie-only
      token, which the teacher sees as <|endoftext|>),
    * not an image token, and not after an image start in the same document: the teacher gets no pixels, so what
      follows an image (its caption, a question about it) is beyond it.

    The last position, whose target is outside the batch, is never valid."""
    ids = torch.as_tensor(student_ids)
    B, T = ids.shape
    pos = torch.arange(T, device=ids.device).expand(B, T)
    last_doc = torch.where(ids == doc_start_id, pos, -1).cummax(1).values
    last_image = torch.where(ids == image_start_id, pos, -1).cummax(1).values
    after_image = (last_image >= 0) & (last_image >= last_doc)
    image = torch.isin(ids, torch.tensor(image_ids, device=ids.device))
    ok = kd_mask.to(ids.device) & ~after_image & ~image
    valid = torch.zeros_like(ok)
    valid[:, :-1] = ok[:, :-1] & ok[:, 1:]
    return valid


class MappedHead:
    """Qwen's LM head split by what the map does with each of its rows, so the top-k of the mapped distribution
    costs one [n, ~140k] fp16 top-k and no [n, 248k] fp32 tensor (3x faster than vocab_map.topk_student on the
    full logits, same result up to the order of ties).

    * plain rows: Budgie tokens that receive no other token's mass; their logit is final.
    * receiver rows (308): Budgie tokens that also take the mass of the dropped Qwen tokens spelled starting with
      them; merged with an exact logsumexp over the group.
    * dropped rows (107,711): only their mass is used. The LM head's padded rows (past the tokenizer) are left out,
      so the normalizer is the logsumexp over real tokens, as in vocab_map.

    To make the three groups contiguous slices without copying the head (1 GB for a 2B teacher in fp16, which a 6 GB
    GPU cannot spare), the rows of the model's LM head and input embedding (the same tensor when tied) are permuted IN
    PLACE into the order [plain | receivers | dropped | padded]; the model then reads Qwen id q as row input_map[q]
    (Teacher maps its inputs through it), and its own lm_head logits come out in that order too."""

    def __init__(self, model, maps):
        emb, head = model.get_input_embeddings(), model.lm_head
        rows = head.weight.shape[0]
        if emb.weight.shape[0] != rows:
            raise ValueError(f"embedding has {emb.weight.shape[0]} rows, the LM head {rows}")
        is_receiver = torch.zeros(rows, dtype=torch.bool)
        is_receiver[maps.receivers_q] = True
        plain_q = torch.nonzero(maps.shared_q[:rows] & ~is_receiver).squeeze(1)
        dropped_q = maps.dropped_q[maps.dropped_q < rows]
        used = torch.zeros(rows, dtype=torch.bool)
        for q in (plain_q, maps.receivers_q, dropped_q):
            used[q] = True
        perm = torch.cat([plain_q, maps.receivers_q, dropped_q, torch.nonzero(~used).squeeze(1)])
        dev = head.weight.device
        with torch.no_grad():
            for w in {id(emb.weight): emb.weight, id(head.weight): head.weight}.values():
                w.data = w.data[perm.to(w.data.device)]
        self.input_map = torch.empty_like(perm)
        self.input_map[perm] = torch.arange(rows)
        self.input_map = self.input_map.to(emb.weight.device)
        a, b = len(plain_q), len(plain_q) + len(maps.receivers_q)
        w = head.weight
        self.w_plain, self.w_receiver, self.w_dropped = w[:a], w[a:b], w[b:b + len(dropped_q)]
        self.plain_ids = maps.qwen_to_student[plain_q].to(dev, torch.int32)
        self.receiver_ids = maps.qwen_to_student[maps.receivers_q].to(dev, torch.int32)
        self.slot = maps.dropped_slot[maps.dropped_q < rows].to(dev)
        # For target_logp: each Budgie token's own (permuted) row, and its slot among the receivers (-1: none).
        s2q = maps.student_to_qwen
        self.target_row = torch.where(s2q >= 0, self.input_map.cpu()[s2q.clamp_min(0)], -1).to(dev)
        self.receiver_slot = torch.full_like(s2q, -1)
        self.receiver_slot[maps.qwen_to_student[maps.receivers_q]] = torch.arange(len(maps.receivers_q))
        self.receiver_slot = self.receiver_slot.to(dev)

    def topk(self, h, k, targets=None):
        """Hidden states h [n, d] -> (Budgie ids [n, k] int32, their log-probabilities [n, k], the log of the rest
        [n]), fp32, most likely first; with Budgie ids targets [n], also their log-probabilities [n] (-inf for a
        Budgie-only token)."""
        plain = h @ self.w_plain.t()
        dropped = (h @ self.w_dropped.t()).float()
        receiver = (h @ self.w_receiver.t()).float()
        top = dropped.amax(1, keepdim=True)
        mass = torch.zeros_like(receiver).index_add_(1, self.slot, torch.exp(dropped - top))
        receiver = torch.logaddexp(receiver, torch.log(mass) + top)
        # logsumexp over the plain rows through the fused log_softmax kernel (one read of the fp16 logits; a plain
        # logsumexp on fp32 costs 4x more): lse = x - log_softmax(x) at any column.
        lse_plain = plain[:, :1].float() - torch.log_softmax(plain, 1, dtype=torch.float32)[:, :1]
        z = torch.logaddexp(lse_plain[:, 0], torch.logsumexp(receiver, 1))
        value, index = plain.topk(k, dim=1)
        cand = torch.cat([value.float(), receiver], 1)
        cand_ids = torch.cat([self.plain_ids[index], self.receiver_ids.expand(len(h), -1)], 1)
        logp, pick = cand.topk(k, dim=1)
        logp = logp - z[:, None]
        rest = torch.log(-torch.expm1(torch.logsumexp(logp, 1).clamp(max=0)))
        if targets is None:
            return cand_ids.gather(1, pick), logp, rest
        row, slot = self.target_row[targets], self.receiver_slot[targets]
        # A plain token's logit is final (its row in `plain`); a receiver's is the merged one.
        own = plain.gather(1, row.clamp(0, plain.shape[1] - 1)[:, None])[:, 0].float()
        own = torch.where(slot >= 0, receiver.gather(1, slot.clamp_min(0)[:, None])[:, 0], own)
        target = torch.where(row >= 0, own - z, torch.full_like(own, float("-inf")))
        return cand_ids.gather(1, pick), logp, rest, target


class Teacher:
    """A Qwen3.5 teacher on one GPU, evaluated without gradients.

    model_id: a Hub id or local path of any Qwen3.5 checkpoint (all share the 248,320-row LM head the maps cover).
    dtype: float16 by default (V100s have no bf16). quantize="8bit": the transformer's linear layers in bitsandbytes
    LLM.int8 (the tied embedding / LM head stays in dtype), for a GPU too small for the fp16 weights. k: top-k size.
    tokens_per_forward: rows are run through the transformer in groups of about this many tokens; head_chunk:
    positions whose head logits (and the fp32 temporaries of the mapping) exist at once. Neither changes the result."""

    def __init__(self, model_id=DEFAULT_TEACHER, device="cuda", dtype=torch.float16, k=64, tokens_per_forward=16384,
                 head_chunk=1024, maps=None, quantize=None):
        from transformers import AutoConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        config = AutoConfig.from_pretrained(model_id)
        config = getattr(config, "text_config", config)      # the language model of the multimodal checkpoint
        extra = {}
        if quantize == "8bit":
            from transformers import BitsAndBytesConfig
            extra["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quantize is not None:
            raise ValueError(f"quantize must be None or '8bit', not {quantize!r}")
        self.model = Qwen3_5ForCausalLM.from_pretrained(model_id, config=config, dtype=dtype, device_map=device,
                                                        **extra).eval()
        self.model.requires_grad_(False)
        self.model_id, self.device, self.k = model_id, torch.device(device), int(k)
        self.name = model_name(model_id) + (f"-{quantize}" if quantize else "")
        self.tokens_per_forward, self.head_chunk = int(tokens_per_forward), int(head_chunk)
        self.maps = maps or load_maps()
        if self.model.lm_head.out_features > self.maps.qwen_rows:
            raise ValueError(f"{model_id} has {self.model.lm_head.out_features} LM-head rows; the maps cover {self.maps.qwen_rows}")
        if not self.model.lm_head.weight.is_floating_point():
            raise ValueError(f"the LM head of {model_id} was quantized; MappedHead needs it in floating point")
        self.head = MappedHead(self.model, self.maps)

    @torch.no_grad()
    def __call__(self, student_ids):
        """Budgie ids [B, T] (numpy or torch, any integer type) -> the dict described in the module docstring."""
        ids = torch.as_tensor(np.asarray(student_ids) if not torch.is_tensor(student_ids) else student_ids)
        ids = ids.to(self.device, torch.long)
        if ids.dim() != 2:
            raise ValueError(f"student ids must be [B, T], got {tuple(ids.shape)}")
        qwen, mask = self.maps.teacher_input_ids(ids)
        qwen = self.head.input_map[qwen]                     # the embedding's rows were permuted (MappedHead)
        B, T = ids.shape
        k = self.k
        out = {"ids": torch.empty(B * T, k, dtype=torch.int32, device=self.device),
               "logp": torch.empty(B * T, k, dtype=torch.float16, device=self.device),
               "logp_rest": torch.empty(B * T, dtype=torch.float16, device=self.device),
               "target_logp": torch.empty(B * T, dtype=torch.float32, device=self.device)}
        targets = torch.roll(ids, -1, 1).reshape(-1)          # token t + 1 (the last position's is junk: not valid)
        rows = max(1, self.tokens_per_forward // T)
        for r in range(0, B, rows):
            hidden = self.model.model(input_ids=qwen[r:r + rows], use_cache=False).last_hidden_state
            hidden = hidden.reshape(-1, hidden.shape[-1])
            for s in range(0, hidden.shape[0], self.head_chunk):
                at = slice(r * T + s, r * T + s + min(self.head_chunk, hidden.shape[0] - s))
                top, logp, rest, target = self.head.topk(hidden[s:s + self.head_chunk], k, targets[at])
                out["ids"][at], out["logp"][at], out["logp_rest"][at], out["target_logp"][at] = top, logp, rest, target
        return finish(out, ids, mask)

    def numpy(self, student_ids):
        """__call__ with the outputs as numpy arrays on the host (what the server sends)."""
        return {name: x.cpu().numpy() for name, x in self(student_ids).items()}


def finish(out, ids, mask):
    """The flat [B * T, ...] outputs of a teacher -> [B, T, ...], with "valid" added and target_logp NaN where not
    valid."""
    B, T = ids.shape
    out = {name: x.view(B, T, *x.shape[1:]) for name, x in out.items()}
    out["valid"] = kd_valid(ids, mask).to(out["ids"].device)
    out["target_logp"] = out["target_logp"].masked_fill(~out["valid"], float("nan"))
    return out


def model_name(model_id):
    """A short name for logs: "Qwen3.5-4B" for a Hub id, a plain path or a Hugging Face cache snapshot path
    (.../models--Qwen--Qwen3.5-4B/snapshots/<hash>)."""
    s = str(model_id).rstrip("/")
    if "models--" in s:
        return s.split("models--")[-1].split("/")[0].split("--")[-1]
    return s.split("/")[-1]


def to_torch(targets, device=None):
    """A teacher result (numpy arrays, e.g. from TeacherClient) -> torch tensors on `device`, as
    Budgie2ForCausalLM.forward(kd_targets=...) takes them."""
    return {name: torch.as_tensor(x).to(device) for name, x in targets.items()}
