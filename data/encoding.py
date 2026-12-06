"""Budgie 2's side of the conversion: the trimmed Qwen tokenizer with a fixed policy for special-token text, and the
encoder that turns a document's pieces into ids plus a loss mask.

Special-token text. Budgie 1's documents are re-encoded from their text, and a document's text can spell a special
token ("<|endoftext|>" in a page about tokenizers, "<|im_start|>" in a chat log). Only the six tokens that Budgie 1
itself matched in raw text, spelled the same in both vocabularies (MATCHED_IN_TEXT: <think>, </think>, <tool_call>,
</tool_call>, <tool_response>, </tool_response>), become their special id; every other special spelling stays plain
text (bytes). So a document's text never produces <|endoftext|> (a document start), <|im_start|>, image or FIM ids:
those are written only where the conversion puts them on purpose (chat structure, document starts).

Pieces. A converted document is a list of pieces:
    ("id", token id, mask)        one token written as it is (document start, chat turn markers)
    ("text", str, mask)           text to encode; mask is 0 / 1 for the whole piece or a uint8 array, one per character
    ("image",)                    where an image segment goes (sample formats); written as IMAGE_ID
Adjacent text pieces are merged before encoding, so a document encodes exactly as its whole text would (the
pre-tokenizer splits at special tokens anyway, so writing those as ids changes nothing).

Loss mask rule (one per character -> one per token): a new token takes loss iff ANY character it covers took loss.
Every byte Budgie 1 trained on is still predicted (an answer never loses its first or last bytes to a token that
straddles the prompt / answer boundary); the price is that such a straddling token also predicts a few untrained
bytes. Character offsets are those of the text before NFC normalization (the tokenizer's offsets), so a normalized
character keeps the mask of the characters it came from. In chat data turn boundaries fall between tokens (a newline
or a special token), so the rule only decides anything inside plain text with a mask (image task lines, odd samples).
"""

import functools
import json
import os
import pathlib

import numpy as np

TOKENIZER_DIR = pathlib.Path(__file__).resolve().parents[1] / "tokenizer"
MATCHED_IN_TEXT = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
IMAGE_ID = 0xFFFFFFFF          # placeholder id for an image segment in a converted sample (never stored in a .bin)


class Encoder:
    """The Budgie 2 tokenizer for re-encoding text: added tokens other than MATCHED_IN_TEXT are encoded as text."""

    def __init__(self, tokenizer_dir=TOKENIZER_DIR):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from tokenizers import Tokenizer
        spec = json.loads((pathlib.Path(tokenizer_dir) / "tokenizer.json").read_text())
        for a in spec["added_tokens"]:
            a["special"] = a["content"] not in MATCHED_IN_TEXT   # encode_special_tokens keeps special ones as text
        self.tok = Tokenizer.from_str(json.dumps(spec))
        self.tok.encode_special_tokens = True
        self.id = {a["content"]: a["id"] for a in spec["added_tokens"]}
        self.vocab_size = self.tok.get_vocab_size(with_added_tokens=True)
        self.doc_start = self.id["<|endoftext|>"]

    def encode(self, texts):
        """[str] -> [tokenizers.Encoding] (ids and character offsets), no specials added."""
        return self.tok.encode_batch(list(texts), add_special_tokens=False)


def merge(pieces):
    """Adjacent text pieces joined into one (their masks joined per character where they differ)."""
    out = []
    for p in pieces:
        if p[0] == "text" and not p[1]:
            continue
        if p[0] == "text" and out and out[-1][0] == "text":
            _, s0, m0 = out[-1]
            _, s1, m1 = p
            if np.isscalar(m0) and np.isscalar(m1) and m0 == m1:
                out[-1] = ("text", s0 + s1, m0)
            else:
                a = np.full(len(s0), m0, np.uint8) if np.isscalar(m0) else m0
                b = np.full(len(s1), m1, np.uint8) if np.isscalar(m1) else m1
                out[-1] = ("text", s0 + s1, np.concatenate([a, b]))
        else:
            out.append(p)
    return out


def token_mask(char_mask, offsets):
    """uint8 per token: 1 iff any character in the token's [start, end) took loss (the ANY rule, see the docstring)."""
    if not len(offsets):
        return np.zeros(0, np.uint8)
    cm = np.asarray(char_mask, np.int64)
    cs = np.concatenate([[0], np.cumsum(cm)])
    s, e = offsets[:, 0], offsets[:, 1]
    hit = (cs[e] - cs[s]) > 0
    empty = e <= s                                       # zero-width tokens (none expected) take the next character's
    if empty.any():
        hit[empty] = cm[np.minimum(s[empty], len(cm) - 1)] > 0
    return hit.astype(np.uint8)


def encode_documents(encoder, docs, with_mask):
    """[[piece]] -> [(ids uint32, mask uint8 or None)], one per document; text is encoded in one batch."""
    docs = [merge(d) for d in docs]
    texts = [p[1] for d in docs for p in d if p[0] == "text"]
    encs = iter(encoder.encode(texts))
    out = []
    for d in docs:
        ids, mask = [], []
        for p in d:
            if p[0] == "id":
                ids.append(np.asarray([p[1]], np.uint32))
                mask.append(np.asarray([p[2]], np.uint8))
            elif p[0] == "image":
                ids.append(np.asarray([IMAGE_ID], np.uint32))
                mask.append(np.zeros(1, np.uint8))
            else:
                e = next(encs)
                t = np.asarray(e.ids, np.uint32)
                ids.append(t)
                if with_mask:
                    if np.isscalar(p[2]):
                        mask.append(np.full(len(t), p[2], np.uint8))
                    else:
                        mask.append(token_mask(p[2], np.asarray(e.offsets, np.int64).reshape(-1, 2)))
        ids = np.concatenate(ids) if ids else np.zeros(0, np.uint32)
        out.append((ids, (np.concatenate(mask) if mask else np.zeros(0, np.uint8)) if with_mask else None))
    return out


@functools.lru_cache(maxsize=4)
def token_bytes(tokenizer_dir=TOKENIZER_DIR):
    """tuple[bytes]: the bytes of every Budgie 2 token id (added tokens: their spelling). Budgie 2's tokenizer is
    byte-level like Budgie 1's, so a document's text is exactly the concatenation of its tokens' bytes (verify.py).
    Cached (it parses tokenizer.json)."""
    from .budgie1 import _bytes_to_unicode
    j = json.loads((pathlib.Path(tokenizer_dir) / "tokenizer.json").read_text())
    inv = {c: b for b, c in _bytes_to_unicode().items()}
    table = [b""] * (max(max(j["model"]["vocab"].values()), max(a["id"] for a in j["added_tokens"])) + 1)
    for tok, i in j["model"]["vocab"].items():
        table[i] = bytes(inv[c] for c in tok)
    for a in j["added_tokens"]:
        table[a["id"]] = a["content"].encode()
    return tuple(table)
