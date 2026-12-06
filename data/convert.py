"""One Budgie 1 document (token ids + optional loss mask) -> one Budgie 2 document, decided per document.

A Budgie 1 document is `<bos> body <eos>`. Its <bos> becomes <|endoftext|>, the document start (the caller writes it,
see retokenize.py for its mask); its <eos> is dropped, since the next document's <|endoftext|> ends it (its mask is
returned as `end_loss`, so the caller can keep "the end of this document is trained"). The body's bytes are decoded
(Budgie 1 is byte-level, so this is exact) and re-encoded with Budgie 2's tokenizer, which NFC-normalizes them.

Three ways to convert a body:
    plain          the whole body as text: every added token Budgie 1 had in it (a literal "<|user|>" in a code file,
                   <think> in a book) is its spelling in the text, which encoding.Encoder re-encodes (only the six
                   same-spelled think / tool tokens become special ids again). Used for every unmasked document, and
                   for masked documents that are not chats (image task lines, ...). A per-token mask goes through
                   the characters (encoding.token_mask's ANY rule).
    chat           a masked document with Budgie 1 chat turns, parsed (chat.parse_budgie1, only if render_budgie1
                   gives the text back exactly) and re-rendered in Qwen3.5's template (chat.render_qwen). Requires
                   Budgie 1's mask to be whole assistant turns (each turn all trained or all not, nothing outside
                   them); the trained turns stay trained.
    chat_mapped    the fallback for a masked chat that does not parse, does not render in Qwen's template, or has
                   an odd mask: Budgie 1's turn tokens are replaced one by one (<|system|> -> <|im_start|>system,
                   <|user|> -> <|im_start|>user, <|assistant|> -> <|im_start|>assistant, <|end|> -> <|im_end|>), the
                   text between them is kept as it is (JSON tool calls stay JSON), the mask goes through the
                   characters, and each turn token's mask goes to the tokens that replace it.
Image segments of samples are budgie1.IMAGE_MARK tokens in the input and ("image",) pieces in the output.
"""

import codecs

import numpy as np

from . import budgie1 as B1
from .chat import parse_budgie1, render_budgie1, render_qwen, renderable_qwen
from .encoding import Encoder, encode_documents

_TURN_TEXT = {B1.SYSTEM: "system", B1.USER: "user", B1.ASSISTANT: "assistant"}
_errors = []


def _record(e):
    _errors.append((e.start, e.end))
    return "\ufffd", e.end


codecs.register_error("budgie2_record", _record)


def decode_replace(data):
    """(text, byte offset where each character starts) of bytes with invalid UTF-8: text is exactly
    data.decode("utf-8", errors="replace"), each invalid piece one U+FFFD starting where the piece starts."""
    _errors.clear()
    text = data.decode("utf-8", "budgie2_record")
    start = (np.frombuffer(data, np.uint8) & 0xC0) != 0x80
    for a, b in _errors:
        start[a:b] = False
        start[a] = True
    starts = np.flatnonzero(start)
    if len(starts) != len(text):
        raise AssertionError(f"decode_replace: {len(starts)} character starts for {len(text)} characters")
    return text, starts


class Converter:
    """Holds both vocabularies; convert() does a batch of documents (one encode_batch call for all their text)."""

    def __init__(self, encoder=None, budgie1_tokenizer=B1.TOKENIZER_DIR):
        self.enc = encoder or Encoder()
        self.table = B1.byte_table(budgie1_tokenizer)
        self.blen = np.asarray([len(b) for b in self.table], np.int64)
        self.doc_start = self.enc.doc_start
        self.im_start, self.im_end = self.enc.id["<|im_start|>"], self.enc.id["<|im_end|>"]

    # ---------------------------------------------------------------------------------------------- text of tokens
    def text_of(self, ids, mask):
        """(str, per-character mask or None, lossy) of Budgie 1 tokens. Bytes that are not valid UTF-8 (a window cut
        inside a character) cannot be in a Python str: each invalid piece becomes one U+FFFD, as
        bytes.decode(errors="replace") has it (lossy = True); everything else is exact."""
        ids = np.asarray(ids)
        data = b"".join(map(self.table.__getitem__, ids.tolist()))
        try:
            text, starts, lossy = data.decode("utf-8"), None, False
        except UnicodeDecodeError:
            (text, starts), lossy = decode_replace(data), True
        if mask is None:
            return text, None, lossy
        if not len(data):
            return text, np.zeros(0, np.uint8), False
        if starts is None:
            starts = np.flatnonzero((np.frombuffer(data, np.uint8) & 0xC0) != 0x80)
        byte_mask = np.repeat(np.asarray(mask, np.uint8), self.blen[ids])
        return text, np.maximum.reduceat(byte_mask, starts).astype(np.uint8), lossy

    def _runs(self, body, mask, structural):
        """Pieces of `body`: runs of ordinary tokens as text, the `structural` tokens as ("tok", id, mask) markers."""
        out, lossy, at = [], False, 0
        cut = np.flatnonzero(np.isin(body, list(structural))) if structural else np.zeros(0, np.int64)
        for k in list(cut) + [len(body)]:
            if k > at:
                text, cm, bad = self.text_of(body[at:k], None if mask is None else mask[at:k])
                lossy |= bad
                out.append(("text", text, 0 if cm is None else cm))
            if k < len(body):
                out.append(("tok", int(body[k]), 0 if mask is None else int(mask[k])))
            at = k + 1
        return out, lossy

    # ---------------------------------------------------------------------------------------------- one document
    def pieces(self, ids, mask, chat):
        """(pieces of the body, info) for one document; info: has_bos, end_loss, kind, lossy, trained_turns."""
        ids = np.asarray(ids, np.int64)
        has_bos = bool(len(ids)) and ids[0] == B1.BOS
        has_eos = len(ids) > int(has_bos) and ids[-1] == B1.EOS
        end_loss = int(mask[-1]) if (has_eos and mask is not None) else 0
        body = ids[int(has_bos):len(ids) - int(has_eos)]
        bmask = None if mask is None else np.asarray(mask[int(has_bos):len(ids) - int(has_eos)], np.uint8)
        info = {"has_bos": has_bos, "end_loss": end_loss, "kind": "plain", "lossy": False, "trained_turns": 0}
        images = bool((body == B1.IMAGE_MARK).any())
        if chat and np.isin(body, B1.ROLE_IDS).any():
            got = self._chat(body, bmask, images, info)
            if got is not None:
                return got, info
            info["kind"] = "chat_mapped"
            runs, info["lossy"] = self._runs(body, bmask, {B1.SYSTEM, B1.USER, B1.ASSISTANT, B1.END, B1.IMAGE_MARK})
            out = []
            for p in runs:
                if p[0] == "text":
                    out.append(p)
                elif p[1] == B1.IMAGE_MARK:
                    out.append(("image",))
                elif p[1] == B1.END:
                    out.append(("id", self.im_end, p[2]))
                else:
                    out += [("id", self.im_start, p[2]), ("text", _TURN_TEXT[p[1]], p[2])]
            return out, info
        runs, info["lossy"] = self._runs(body, bmask, {B1.IMAGE_MARK} if images else set())
        return [p if p[0] == "text" else ("image",) for p in runs], info

    def _chat(self, body, bmask, images, info):
        """chat.render_qwen pieces of a parsed Budgie 1 chat, or None (then chat_mapped)."""
        text, cm, lossy = self.text_of(body, bmask)
        if lossy or (B1.IMAGE_CHAR in text) != images or text.count(B1.IMAGE_CHAR) != int((body == B1.IMAGE_MARK).sum()):
            return None
        parsed = parse_budgie1(text)
        if parsed is None or render_budgie1(*parsed) != text or not renderable_qwen(*parsed):
            return None
        messages, tools = parsed
        trained, inside = set(), 0
        if cm is not None:
            for i, m in enumerate(messages):
                if m["role"] != "assistant":
                    continue
                a, b = m["span"]
                seg = cm[a:b]
                if seg.any():
                    if not seg.all():
                        return None                          # part of a turn trained: keep it exactly (chat_mapped)
                    trained.add(i)
                    inside += b - a
            if int(cm.sum()) != inside:
                return None                                  # loss outside assistant turns: chat_mapped keeps it
        info["kind"], info["trained_turns"] = "chat", len(trained)
        return render_qwen(messages, tools, trained, self.enc.id)

    def convert(self, docs, chat):
        """[(ids, mask or None)] -> [(new ids uint32, new mask uint8 or None, info)]. The ids start with the document
        start iff the old document had its <bos>; that token's mask is 0 here (the caller decides it)."""
        built = []
        for ids, mask in docs:
            body, info = self.pieces(ids, mask, chat)
            head = [("id", self.doc_start, 0)] if info["has_bos"] else []
            built.append((head + body, info))
        with_mask = any(m is not None for _, m in docs)
        encoded = encode_documents(self.enc, [p for p, _ in built], with_mask)
        return [(ids, mask, info) for (ids, mask), (_, info) in zip(encoded, built)]

    def new_offset(self, ids, k):
        """For a plain document (old ids from its <bos>): the new token index where old token k's bytes start (the
        first new token that starts at or after them). Maps a shard's held-out boundary into the new shard."""
        ids = np.asarray(ids, np.int64)
        has_bos = bool(len(ids)) and ids[0] == B1.BOS
        if k <= int(has_bos):
            return 0
        has_eos = ids[-1] == B1.EOS and len(ids) > int(has_bos)
        body = ids[int(has_bos):len(ids) - int(has_eos)]
        k = min(k - int(has_bos), len(body))
        text, _, _ = self.text_of(body, None)
        prefix, _, _ = self.text_of(body[:k], None)
        if not text.startswith(prefix):
            return 0
        enc = self.enc.encode([text])[0]
        starts = np.asarray([s for s, _ in enc.offsets], np.int64)
        return int(has_bos) + int(np.searchsorted(starts, len(prefix), side="left"))
