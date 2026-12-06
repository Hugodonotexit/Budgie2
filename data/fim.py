"""Fill-in-the-middle on Budgie 2 token windows, applied when a window is read (reader.py), with Qwen's sentinels.

Budgie 1 did the same at draw time (hsa-transformers/fim.py) with its own <fim_prefix> / <fim_suffix> / <fim_middle>;
Budgie 2 uses Qwen's <|fim_prefix|> / <|fim_suffix|> / <|fim_middle|>, so a Qwen teacher reads FIM rows in the format
it was trained on (Qwen2.5-Coder's PSM). A stage-table category "fim:<source>" reads ordinary windows of <source> and
passes each through fim_window(): every document in the window (a document starts at <|endoftext|>; the window's
first piece may be the tail of one) of at least `min_tokens` tokens is cut at two random token positions into
prefix / middle / suffix and rearranged (Bavarian et al. 2022, arXiv 2207.14255, token-level split):

    PSM   <|fim_prefix|> prefix <|fim_suffix|> suffix <|fim_middle|> middle
    SPM   <|fim_prefix|> <|fim_suffix|> suffix <|fim_middle|> prefix middle      (StarCoder's SPM variant)

Each rearranged document is 3 tokens longer, so the window is cut back to its length at the end. The loss is on every
token. The next document's <|endoftext|> ends the middle, as in Qwen's FIM pretraining format.
"""

import numpy as np

# tokenizer/ (docs/tokenizer.md): <|endoftext|> = document start, Qwen's FIM sentinels
DOC_START, FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX = 140333, 140349, 140350, 140351


def fim_document(doc, rng, spm_rate=0.5):
    """One document (1-D int array, without its document start) -> the rearranged document (3 tokens longer)."""
    a, b = sorted(rng.integers(0, len(doc) + 1, size=2))
    pre, mid, suf = doc[:a], doc[a:b], doc[b:]
    tok = lambda t: np.array([t], dtype=doc.dtype)
    if rng.random() < spm_rate:
        parts = [tok(FIM_PREFIX), tok(FIM_SUFFIX), suf, tok(FIM_MIDDLE), pre, mid]
    else:
        parts = [tok(FIM_PREFIX), pre, tok(FIM_SUFFIX), suf, tok(FIM_MIDDLE), mid]
    return np.concatenate(parts)


def fim_window(row, rng, spm_rate=0.5, min_tokens=16):
    """A window of token ids -> the same length with every document of at least `min_tokens` tokens rearranged."""
    starts = np.flatnonzero(row == DOC_START)
    bounds = [0, *starts.tolist(), len(row)] if (len(starts) == 0 or starts[0] != 0) else [*starts.tolist(), len(row)]
    out = []
    for lo, hi in zip(bounds, bounds[1:]):
        piece = row[lo:hi]
        has_start = len(piece) > 0 and piece[0] == DOC_START
        body = piece[1:] if has_start else piece
        if len(body) >= min_tokens:
            body = fim_document(body, rng, spm_rate)
        out.append(np.concatenate([piece[:1], body]) if has_start else body)
    return np.concatenate(out)[:len(row)].astype(row.dtype)
