"""Id maps between Budgie 2's tokenizer and Qwen3.5's, for distilling a Qwen3.5 teacher into Budgie 2.

Budgie 2's tokenizer is Qwen3.5's, trimmed to English + byte level (tools/build_tokenizer.py): every Budgie token
except the 16 Budgie-only ones (<|pad|>, <|image_row|>, the spares) is a Qwen token, and a Qwen token that was dropped
is spelled by Budgie as a sequence of kept tokens. The teacher's next-token distribution over Qwen's vocabulary is
mapped onto Budgie's by giving each dropped token's probability to the first token Budgie would write for its bytes
(marginalization: the probability that the next token starts that way). Kept tokens keep their own probability. The
result is renormalized over the tokens that exist in both (Qwen's LM head has padded rows past its tokenizer, and
those are dropped), so it is an exact distribution over Budgie's next token; Budgie-only tokens get probability 0.

    maps = load_maps()                                     # tokenizer/student_to_qwen.npy, qwen_to_student.npy
    qwen_ids, kd_mask = maps.teacher_input_ids(input_ids)  # what to feed the teacher, and where its predictions count
    logp = maps.map_teacher_logprobs(teacher_logits)       # [N, Vq] -> [N, V] log-probabilities over Budgie's vocabulary
    ids, logp, logp_rest = maps.topk_student(teacher_logits, 64)   # the same, top-k only, without a [N, V] tensor

Both mapping functions accept log-probabilities or raw logits (the output is renormalized either way), with any
number of teacher columns up to the LM head's width (248,320 for Qwen3.5; 248,070 tokenizer ids).
They work in fp32 and build a few [N, Vq]-sized temporaries: call them on chunks of positions.
"""

import pathlib

import numpy as np
import torch

from .configuration_budgie2 import DOC_START_ID

TOKENIZER_DIR = pathlib.Path(__file__).resolve().parent / "tokenizer"


class VocabMaps:
    """The two id maps (see tools/build_tokenizer.py) and the precomputed index sets the mapping functions use.

    student_to_qwen [V]: the Qwen id of each Budgie token, -1 for Budgie-only tokens.
    qwen_to_student [Vq]: the Budgie token a Qwen token's probability goes to: itself for kept and added tokens, the
        first token of Budgie's spelling for dropped ones, -1 for the LM head's padded rows."""

    def __init__(self, student_to_qwen, qwen_to_student):
        self.student_to_qwen = torch.as_tensor(np.asarray(student_to_qwen), dtype=torch.long)
        self.qwen_to_student = torch.as_tensor(np.asarray(qwen_to_student), dtype=torch.long)
        s2q, q2s = self.student_to_qwen, self.qwen_to_student
        self.vocab_size, self.qwen_rows = len(s2q), len(q2s)
        self.budgie_only = s2q < 0
        # A Qwen token is "shared" if it is a Budgie token (maps to a student id that maps back to it), "dropped" if
        # its mass moves to another token, padded if it maps to nothing.
        target_q = torch.where(q2s >= 0, s2q[q2s.clamp_min(0)], torch.full_like(q2s, -1))
        self.shared_q = target_q == torch.arange(len(q2s))
        dropped = (q2s >= 0) & ~self.shared_q
        self.dropped_q = torch.nonzero(dropped).squeeze(1)
        # The few Qwen tokens that receive dropped mass (308 for Qwen3.5), and each dropped token's slot among them.
        self.receivers_q, self.dropped_slot = torch.unique(target_q[dropped], return_inverse=True)
        self.doc_start_q = int(s2q[DOC_START_ID])
        self._on = {}

    def _maps_on(self, device):
        """The index tensors on `device` (copied once per device)."""
        if device not in self._on:
            self._on[device] = {k: getattr(self, k).to(device) for k in
                                ("student_to_qwen", "qwen_to_student", "budgie_only", "shared_q", "dropped_q",
                                 "receivers_q", "dropped_slot")}
        return self._on[device]

    def teacher_input_ids(self, student_ids):
        """Budgie ids (any shape) -> (Qwen ids, kd_mask). A Budgie-only token (padding, image rows, spares) has no Qwen
        counterpart; it becomes Qwen's <|endoftext|> and kd_mask is False there, meaning the teacher's prediction at
        that position (and the target, when the token is a label) is not to be used for distillation."""
        m = self._maps_on(student_ids.device)
        only = m["budgie_only"][student_ids]
        qwen = m["student_to_qwen"][student_ids].masked_fill(only, self.doc_start_q)
        return qwen, ~only

    def _merged(self, logits):
        """Teacher logits or log-probabilities [N, C] (C <= qwen_rows) -> fp32 log-probabilities [N, C] in Qwen's id
        space, where each dropped token's mass has been added to its receiver and the dropped and padded columns are
        -inf, renormalized: column q holds the log-probability of Budgie token qwen_to_student[q]."""
        m = self._maps_on(logits.device)
        C = logits.shape[-1]
        if C > self.qwen_rows:
            raise ValueError(f"teacher has {C} columns, more than the {self.qwen_rows} the map covers")
        lp = logits.float()
        x = lp.masked_fill(~m["shared_q"][:C], float("-inf"))
        cols = m["dropped_q"] < C
        dropped = lp[:, m["dropped_q"][cols]]
        if dropped.shape[1]:
            top = dropped.amax(1, keepdim=True)
            top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
            mass = torch.zeros(len(lp), len(m["receivers_q"]), device=lp.device).index_add_(
                1, m["dropped_slot"][cols], torch.exp(dropped - top))
            recv = m["receivers_q"]
            x[:, recv] = torch.logaddexp(x[:, recv], torch.log(mass) + top)
        return x - torch.logsumexp(x, 1, keepdim=True)

    def map_teacher_logprobs(self, logits):
        """Teacher logits or log-probabilities [N, C] -> log-probabilities [N, V] over Budgie's vocabulary (fp32; sums
        to 1 per row; -inf for Budgie-only tokens)."""
        m = self._maps_on(logits.device)
        x = self._merged(logits)
        s2q = m["student_to_qwen"]
        missing = (s2q < 0) | (s2q >= x.shape[1])
        return x[:, s2q.clamp(0, x.shape[1] - 1)].masked_fill(missing, float("-inf"))

    def topk_student(self, logits, k, targets=None):
        """The k most likely Budgie tokens of the mapped teacher distribution, without building a [N, V] tensor:
        (ids [N, k] Budgie ids, logp [N, k] their log-probabilities, descending, logp_rest [N] the log of the mass
        outside them; -inf when the k tokens hold all of it). Equal to map_teacher_logprobs(...).topk(k) up to the
        order of ties. With Budgie ids targets [N], also their log-probabilities [N] (-inf for Budgie-only tokens)."""
        m = self._maps_on(logits.device)
        merged = self._merged(logits)
        logp, idx = merged.topk(k, dim=1)
        rest = torch.log(-torch.expm1(torch.logsumexp(logp, 1).clamp(max=0)))
        if targets is None:
            return m["qwen_to_student"][idx], logp, rest
        q = m["student_to_qwen"][targets]
        ok = (q >= 0) & (q < merged.shape[1])
        target = merged.gather(1, q.clamp(0, merged.shape[1] - 1)[:, None])[:, 0]
        return m["qwen_to_student"][idx], logp, rest, target.masked_fill(~ok, float("-inf"))


def load_maps(tokenizer_dir=TOKENIZER_DIR):
    """VocabMaps from tokenizer_dir/student_to_qwen.npy and qwen_to_student.npy (written by tools/build_tokenizer.py)."""
    d = pathlib.Path(tokenizer_dir)
    return VocabMaps(np.load(d / "student_to_qwen.npy"), np.load(d / "qwen_to_student.npy"))
