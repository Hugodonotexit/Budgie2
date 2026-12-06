"""Build tokenizer/ from Qwen3.5's tokenizer, trimmed to English + byte level, and the id maps for distillation.

    python tools/build_tokenizer.py                       # reads the Qwen3.5-0.8B snapshot in the HF cache
    python tools/build_tokenizer.py --qwen-dir DIR        # any Qwen3.5 snapshot (tokenizer.json, chat_template.jinja, config.json)

Budgie 2 uses Qwen3.5's byte-level BPE so that a Qwen3.5 teacher's next-token distributions can be distilled into it
(soft labels over the same tokens). Qwen's 248k vocabulary is mostly non-Latin scripts the training data never
contains, so it is trimmed. A normal (non-added) Qwen token is kept if it is

  * one of the 256 single-byte tokens (every text still encodes, through bytes), or
  * valid UTF-8 whose characters are all below U+0250 (ASCII, Latin-1, Latin Extended-A/B) or in U+2000..U+206F
    (typographic punctuation: dashes, quotes, ellipsis, ...),

and the set is then closed under merge ancestry: both parts of the merge that makes a kept token are kept too, so
every kept token stays reachable by BPE (this adds 6 partial-UTF-8 tokens, e.g. b" \\xc3", b"\\xe2\\x80"). Every merge
that makes a dropped token is deleted. Qwen's NFC normalizer, its pre-tokenizer regex and the ByteLevel decoder are
kept, so on text made of kept tokens the trimmed tokenizer splits exactly as Qwen does.

Id layout (dense):
  0 .. N-1          the kept tokens, in ascending Qwen id order
  N .. N+25         Qwen's 26 added tokens, in Qwen order (<|endoftext|>, <|im_start|>, ..., <think>, </think>)
  N+26 ..           Budgie-only tokens: <|pad|> (padding; Engram's "no history" id), <|image_row|> (ends each row of
                    image tokens) and 14 spares <|reserved_0|> .. <|reserved_13|>

`tok(text)` is `<|endoftext|> text` (the document-start token, Qwen's pretraining convention: the next document's
<|endoftext|> ends this one). The chat template is Qwen3.5's own with <|endoftext|> written first.

Written to tokenizer/: tokenizer.json, tokenizer_config.json, special_tokens_map.json, chat_template.jinja, and the
distillation maps (int32 .npy, read by vocab_map.py):
  student_to_qwen.npy  [V]   the Qwen id of each Budgie token, -1 for Budgie-only tokens
  qwen_to_student.npy  [Vq]  for each row of Qwen's LM head (Vq = its config vocab_size, wider than the tokenizer):
                             a kept or added token's Budgie id; for a dropped token the first token Budgie's BPE makes
                             of that token's bytes (so a dropped token's probability goes to the token the student
                             would emit first for the same text); -1 for the padded rows past the tokenizer
The script is deterministic: rerunning it on the same snapshot rewrites identical files.
"""

import argparse
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
QWEN_DIR = pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"

DOC_START = "<|endoftext|>"
PAD, IMAGE_ROW = "<|pad|>", "<|image_row|>"
BUDGIE_TOKENS = [PAD, IMAGE_ROW] + [f"<|reserved_{k}|>" for k in range(14)]
MODEL_MAX_LENGTH = 524288          # Budgie2Config.max_position_embeddings

# Written first in the chat template: every conversation is one document, and KDA's state resets at its start.
TEMPLATE_PREFIX = ("{#- Budgie 2: Qwen3.5's chat template with the document-start token <|endoftext|> written first "
                   "(tools/build_tokenizer.py). #}\n{{- '<|endoftext|>' }}\n")
TEMPLATE_ANCHOR = "{%- if not messages %}\n    {{- raise_exception('No messages provided.') }}\n{%- endif %}\n"


def bytes_to_unicode():
    """GPT-2's byte-level alphabet: byte -> the printable character byte-level BPE vocabularies spell it with."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


UNICODE_TO_BYTE = {u: b for b, u in bytes_to_unicode().items()}


def token_bytes(token):
    """The raw bytes of a byte-level vocabulary entry."""
    return bytes(UNICODE_TO_BYTE[c] for c in token)


def latin_char(c):
    o = ord(c)
    return o < 0x250 or 0x2000 <= o <= 0x206F


def keep_token(token):
    """A single byte, or valid UTF-8 made only of Latin / typographic-punctuation characters."""
    raw = token_bytes(token)
    if len(raw) == 1:
        return True
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return all(latin_char(c) for c in text)


def split_merge(m):
    return tuple(m.split(" ")) if isinstance(m, str) else tuple(m)


def kept_tokens(vocab, merges):
    """The kept normal tokens: keep_token, closed under merge ancestry. Returns (kept set, number added by closure)."""
    made_by = {}
    for m in merges:
        a, b = split_merge(m)
        if a + b in made_by:
            raise ValueError(f"{a + b!r} is made by more than one merge; the closure below assumes one")
        made_by[a + b] = (a, b)
    keep = {t for t in vocab if keep_token(t)}
    base = len(keep)
    stack = list(keep)
    while stack:
        for part in made_by.get(stack.pop(), ()):
            if part not in keep:
                keep.add(part)
                stack.append(part)
    return keep, len(keep) - base


def build(qwen_dir, out_dir):
    src = json.loads((qwen_dir / "tokenizer.json").read_text())
    model = src["model"]
    vocab, merges = model["vocab"], model["merges"]
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("expected Qwen's normal vocabulary to be ids 0..n-1")
    qwen_added = sorted(src["added_tokens"], key=lambda a: a["id"])
    if [a["id"] for a in qwen_added] != list(range(len(vocab), len(vocab) + len(qwen_added))):
        raise ValueError("expected Qwen's added tokens right after its normal vocabulary")

    keep, closure = kept_tokens(vocab, merges)
    kept = sorted(keep, key=vocab.__getitem__)
    new_vocab = {t: i for i, t in enumerate(kept)}
    new_merges = [m for m in merges if all(p in keep for p in (*split_merge(m), "".join(split_merge(m))))]
    n = len(kept)

    added = []
    for k, a in enumerate(qwen_added):
        added.append({**a, "id": n + k})
    for k, content in enumerate(BUDGIE_TOKENS):
        added.append({"id": n + len(qwen_added) + k, "content": content, "single_word": False, "lstrip": False,
                      "rstrip": False, "normalized": False, "special": True})
    ids = {a["content"]: a["id"] for a in added}
    vocab_size = n + len(added)

    out = dict(src)
    out["truncation"], out["padding"] = None, None
    out["added_tokens"] = added
    out["model"] = {**model, "vocab": new_vocab, "merges": new_merges}
    out["post_processor"] = {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": DOC_START, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"SpecialToken": {"id": DOC_START, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                 {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {DOC_START: {"id": DOC_START, "ids": [ids[DOC_START]], "tokens": [DOC_START]}},
    }
    tok = Tokenizer.from_str(json.dumps(out))
    if tok.get_vocab_size(with_added_tokens=True) != vocab_size:
        raise RuntimeError("the written tokenizer does not have the expected vocabulary size")

    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_dir / "tokenizer.json"), pretty=True)

    # Special tokens for transformers: flagged `special` in tokenizer.json (skipped by skip_special_tokens); <think>,
    # </think>, the tool tags and the FIM / repo tokens are not, as in Qwen, so decoded text keeps them.
    extra = [a["content"] for a in added if a["special"] and a["content"] not in (DOC_START, PAD)]
    config = {
        "backend": "tokenizers",
        "tokenizer_class": "TokenizersBackend",
        "bos_token": DOC_START,
        "eos_token": DOC_START,
        "pad_token": PAD,
        "unk_token": None,
        "extra_special_tokens": extra,
        "add_prefix_space": False,
        "clean_up_tokenization_spaces": False,
        "split_special_tokens": False,
        "model_max_length": MODEL_MAX_LENGTH,
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "special_tokens_map.json").write_text(json.dumps(
        {"bos_token": DOC_START, "eos_token": DOC_START, "pad_token": PAD, "additional_special_tokens": extra},
        indent=2, ensure_ascii=False) + "\n")

    template = (qwen_dir / "chat_template.jinja").read_text()
    if template.count(TEMPLATE_ANCHOR) != 1:
        raise ValueError("Qwen's chat template changed: cannot find where to write <|endoftext|>")
    template = template.replace(TEMPLATE_ANCHOR, TEMPLATE_ANCHOR + TEMPLATE_PREFIX)
    (out_dir / "chat_template.jinja").write_text(template)

    # Distillation maps.
    qwen_config = json.loads((qwen_dir / "config.json").read_text())
    head_rows = int(qwen_config.get("text_config", qwen_config)["vocab_size"])
    qwen_vocab = len(vocab) + len(qwen_added)
    if head_rows < qwen_vocab:
        raise ValueError(f"Qwen's config vocab_size {head_rows} is smaller than its tokenizer ({qwen_vocab})")
    student_to_qwen = np.full(vocab_size, -1, dtype=np.int32)
    student_to_qwen[:n] = [vocab[t] for t in kept]
    student_to_qwen[n:n + len(qwen_added)] = [a["id"] for a in qwen_added]
    qwen_to_student = np.full(head_rows, -1, dtype=np.int32)
    qwen_to_student[student_to_qwen[student_to_qwen >= 0]] = np.flatnonzero(student_to_qwen >= 0)
    bpe = tok.model
    for t, q in vocab.items():
        if t not in keep:
            qwen_to_student[q] = bpe.tokenize(t)[0].id        # the BPE model alone: no normalizer, no specials
    np.save(out_dir / "student_to_qwen.npy", student_to_qwen)
    np.save(out_dir / "qwen_to_student.npy", qwen_to_student)

    print(f"kept {n:,} of {len(vocab):,} normal Qwen tokens ({closure} added as merge ancestors); "
          f"{len(new_merges):,} of {len(merges):,} merges")
    print(f"vocabulary {vocab_size:,} = {n:,} + {len(qwen_added)} Qwen added + {len(BUDGIE_TOKENS)} Budgie-only; "
          f"Qwen head rows {head_rows:,} ({head_rows - qwen_vocab} padded)")
    for name in (DOC_START, "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                 "<think>", "</think>", PAD, IMAGE_ROW):
        print(f"  {ids[name]:>7}  {name}")
    print(f"dropped Qwen tokens map onto {len(np.unique(qwen_to_student[[q for t, q in vocab.items() if t not in keep]])):,} "
          f"distinct Budgie tokens; wrote {out_dir}")
    return tok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qwen-dir", type=pathlib.Path, default=QWEN_DIR)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "tokenizer")
    args = ap.parse_args()
    build(args.qwen_dir, args.out)


if __name__ == "__main__":
    main()
