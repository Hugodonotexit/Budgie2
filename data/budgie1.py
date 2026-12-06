"""Budgie 1's tokenized data, as the conversion reads it (never writes it).

Budgie 1's tokenizer (/home/hugo/hsa-transformers/tokenizer) is a byte-level BPE with no normalizer: every token is a
fixed byte string, so a document's bytes are the concatenation of its tokens' bytes and decode(encode(x)) == x. Its 32
added tokens (ids 0-31) are matched in raw text when it encodes, so a literal "<|user|>" in a web page is id 4 too; in
the bytes below each of them is its own spelling.

A shard <cat>_<nnnn>.bin is a flat uint16 token stream in which every document is `<bos> text <eos>`; a document runs
from one <bos> to the next (train.document_index), and SFT-style shards have a uint8 loss mask per token
(<file>.mask, 1 = the token is a loss target). Image and preference samples use image_samples.py's sample format
(retokenize.convert_sample_shard).
"""

import functools
import json
import pathlib

import numpy as np

TOKENIZER_DIR = pathlib.Path("/home/hugo/hsa-transformers/tokenizer")
DOLMA = pathlib.Path("/home/hugo/dolma_data")
HOLDOUT_TAIL_FRACTION = 0.01      # config.HOLDOUT_TAIL_FRACTION: the last 1% of every shard is never trained on

# Budgie 1's added tokens (its tokenizer.json; names checked by byte_table)
PAD, BOS, EOS = 0, 1, 2
SYSTEM, USER, ASSISTANT, END = 3, 4, 5, 6
FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE = 7, 8, 9
THINK, END_THINK, TOOL_CALL, END_TOOL_CALL, TOOL_RESPONSE, END_TOOL_RESPONSE = 10, 11, 12, 13, 14, 15
FILE_SEP, REPO_NAME = 16, 17
IMAGE, IMAGE_START, IMAGE_END, IMAGE_ROW = 18, 19, 20, 21
NUM_ADDED = 32
NAMES = {PAD: "<pad>", BOS: "<bos>", EOS: "<eos>", SYSTEM: "<|system|>", USER: "<|user|>", ASSISTANT: "<|assistant|>",
         END: "<|end|>", FIM_PREFIX: "<fim_prefix>", FIM_SUFFIX: "<fim_suffix>", FIM_MIDDLE: "<fim_middle>",
         THINK: "<think>", END_THINK: "</think>", TOOL_CALL: "<tool_call>", END_TOOL_CALL: "</tool_call>",
         TOOL_RESPONSE: "<tool_response>", END_TOOL_RESPONSE: "</tool_response>", FILE_SEP: "<file_sep>",
         REPO_NAME: "<repo_name>", IMAGE: "<|image|>", IMAGE_START: "<|image_start|>", IMAGE_END: "<|image_end|>",
         IMAGE_ROW: "<|image_row|>"}
ROLE_IDS = (SYSTEM, USER, ASSISTANT)

# Not a Budgie 1 id (its vocabulary has 42,000): stands for an image segment of a sample when a sample is laid out as
# one token stream (retokenize.convert_sample_shard). Its "bytes" are IMAGE_CHAR, a Unicode noncharacter.
IMAGE_MARK = 65535
IMAGE_CHAR = "￿"


def _bytes_to_unicode():
    """GPT-2's byte -> printable character table, which ByteLevel BPE vocabularies are written in."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


@functools.lru_cache(maxsize=4)
def byte_table(tokenizer_dir=TOKENIZER_DIR):
    """tuple[bytes]: the bytes of every Budgie 1 token id (added tokens: their spelling), plus IMAGE_MARK at index
    IMAGE_MARK. Checks the added tokens' ids against NAMES. Cached (it parses tokenizer.json)."""
    j = json.loads((pathlib.Path(tokenizer_dir) / "tokenizer.json").read_text())
    if j.get("normalizer") is not None or j["pre_tokenizer"]["type"] != "ByteLevel":
        raise ValueError(f"{tokenizer_dir}: not Budgie 1's byte-level tokenizer without a normalizer")
    inv = {c: b for b, c in _bytes_to_unicode().items()}
    vocab = j["model"]["vocab"]
    table = [b""] * (IMAGE_MARK + 1)
    for tok, i in vocab.items():
        table[i] = bytes(inv[c] for c in tok)
    for a in j["added_tokens"]:
        table[a["id"]] = a["content"].encode()
    for i, name in NAMES.items():
        if table[i] != name.encode():
            raise ValueError(f"Budgie 1 token {i} is {table[i]!r}, expected {name!r}")
    table[IMAGE_MARK] = IMAGE_CHAR.encode()
    return tuple(table)


def document_bounds(arr):
    """[n, 2] int64 (start, end) of every document of a token array: a document runs from one <bos> to the next, and a
    first piece before any <bos> (a shard that does not start with one) is a document too, as train.document_index
    has it."""
    starts = []
    block = 64 * 1024 * 1024
    for a in range(0, len(arr), block):
        starts.append(np.flatnonzero(np.asarray(arr[a:a + block]) == BOS).astype(np.int64) + a)
    starts = np.concatenate(starts) if starts else np.zeros(0, np.int64)
    if len(arr) and (len(starts) == 0 or starts[0] != 0):
        starts = np.concatenate([[0], starts]).astype(np.int64)
    return np.stack([starts, np.append(starts[1:], len(arr))], 1).astype(np.int64)


def train_end(num_tokens, holdout=HOLDOUT_TAIL_FRACTION):
    """The first held-out token of a Budgie 1 shard (train.py: int(num_tokens * (1 - HOLDOUT_TAIL_FRACTION)))."""
    return int(num_tokens * (1.0 - holdout))
