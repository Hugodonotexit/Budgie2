"""Check converted files against Budgie 1's originals (docs/data.md). Reads both trees, writes nothing.

    python data/verify.py                                   # every converted file, 20 sampled documents each
    python data/verify.py --out /tmp/x --categories babylm --docs 200

Per file (whole file):
    - the document count equals Budgie 1's, every document start of the new docs.npy is an <|endoftext|> and there is
      no other <|endoftext|> in the file (text spelling one stays text), docs.npy tiles the file, ids < vocab size,
      the mask file (if any) is as long as the tokens;
    - sample shards: same sample count, image segments unchanged and in the same places, endloss = Budgie 1's <eos> masks.
Per sampled document (both sides decoded through their tokenizers' byte tables, so nothing of the converter is reused):
    - plain:   the new text is NFC(Budgie 1's text) (invalid UTF-8 as U+FFFD), and with a mask the ANY rule holds both
               ways: every character Budgie 1 trained on is in a trained token, every trained token covers one;
    - chat:    the new text is NFC of tokenizer/chat_template.jinja (Qwen3.5's template, rendered by jinja2) applied to
               the messages parsed from Budgie 1's text, or for a chat that could not be re-rendered, Budgie 1's text
               with its turn tokens replaced (<|user|> -> <|im_start|>user, <|end|> -> <|im_end|>, ...); trained turns
               are runs of trained tokens ending in <|im_end|> (re-rendered chats: one run per trained turn, each right
               after "<|im_start|>assistant\\n"); a mapped chat's mask follows the ANY rule over its characters (each turn
               token's mask on the text that replaces it);
    - the document start's mask is the mask Budgie 1 had on the previous document's <eos> (stream files).
"""

import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import unicodedata

if __package__ in (None, ""):          # run as a script: the repository root is the package budgie2 (without its model)
    import types
    _root = pathlib.Path(__file__).resolve().parents[1]
    if "budgie2" not in sys.modules:
        sys.modules["budgie2"] = types.ModuleType("budgie2")
        sys.modules["budgie2"].__path__ = [str(_root)]
    __package__ = "budgie2.data"

import numpy as np

from . import budgie1 as B1
from .chat import IMAGE_CHAR, parse_budgie1, render_budgie1, renderable_qwen
from .encoding import IMAGE_ID, TOKENIZER_DIR, token_bytes
from .retokenize import OUT, plan

IMAGE_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"
_ctx = {}


def _setup(tokenizer_dir=TOKENIZER_DIR):
    if not _ctx:
        import jinja2
        new = token_bytes(tokenizer_dir)
        spec = json.loads((pathlib.Path(tokenizer_dir) / "tokenizer.json").read_text())
        ids = {a["content"]: a["id"] for a in spec["added_tokens"]}
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)

        def raise_exception(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = raise_exception
        _ctx.update(old=B1.byte_table(), new=new, ids=ids, vocab=len(new),
                    template=env.from_string((pathlib.Path(tokenizer_dir) / "chat_template.jinja").read_text()))
    return _ctx


def nfc(s):
    return unicodedata.normalize("NFC", s)


def text_and_chars(table, ids, mask=None, image=None):
    """(text, char mask or None, char index of each token's first and last byte) of ids through a byte table; ids equal
    to `image` decode as IMAGE_CHAR. Invalid UTF-8 decodes as U+FFFD (bytes.decode(errors="replace"))."""
    from .convert import decode_replace
    parts = [IMAGE_CHAR.encode() if (image is not None and i == image) else table[i] for i in ids.tolist()]
    data = b"".join(parts)
    lens = np.asarray([len(p) for p in parts], np.int64)
    try:
        text = data.decode("utf-8")
        starts = np.flatnonzero((np.frombuffer(data, np.uint8) & 0xC0) != 0x80)
    except UnicodeDecodeError:
        text, starts = decode_replace(data)
    is_start = np.zeros(len(data) + 1, bool)
    is_start[starts] = True
    char_of = np.cumsum(is_start[:len(data)]) - 1
    b0 = np.concatenate([[0], np.cumsum(lens)[:-1]]) if len(lens) else np.zeros(0, np.int64)
    span = np.stack([char_of[np.minimum(b0, len(data) - 1)], char_of[np.maximum(b0 + lens - 1, 0)]], 1) if len(data) else np.zeros((len(ids), 2), np.int64)
    cm = None
    if mask is not None and len(data):
        cm = np.maximum.reduceat(np.repeat(np.asarray(mask, np.uint8), lens), starts).astype(np.uint8)
    elif mask is not None:
        cm = np.zeros(0, np.uint8)
    return text, cm, span


def jinja_messages(messages):
    """parse_budgie1's messages -> the template's input (images as {"type": "image"} parts)."""
    out = []
    for m in messages:
        content = m["content"]
        if IMAGE_CHAR in content:
            parts = []
            for k, piece in enumerate(content.split(IMAGE_CHAR)):
                if k:
                    parts.append({"type": "image"})
                if piece:
                    parts.append({"type": "text", "text": piece})
            content = parts
        j = {"role": m["role"], "content": content}
        if m["role"] == "assistant":
            if isinstance(m.get("reasoning"), str):
                j["reasoning_content"] = m["reasoning"]
            if m.get("tool_calls"):
                j["tool_calls"] = m["tool_calls"]
        out.append(j)
    return out


_MAPPED = {B1.SYSTEM: "<|im_start|>system", B1.USER: "<|im_start|>user", B1.ASSISTANT: "<|im_start|>assistant",
           B1.END: "<|im_end|>"}


def mapped_table(table):
    """Budgie 1's byte table with its turn tokens spelled as convert.py's chat_mapped writes them."""
    table = list(table)
    for i, s in _MAPPED.items():
        table[i] = s.encode()
    return table


def whole_turns(messages, char_mask):
    """Whether a Budgie 1 chat's character mask is whole assistant turns (each all trained or not, nothing outside),
    which is when convert.py re-renders it; otherwise it maps the turn tokens (chat_mapped)."""
    inside = 0
    for m in messages:
        if m["role"] == "assistant":
            seg = char_mask[m["span"][0]:m["span"][1]]
            if seg.any() and not seg.all():
                return False
            inside += int(seg.sum())
    return inside == int(char_mask.sum())


def any_rule_problems(o_cm, n_mask, n_span):
    """The ANY rule both ways over identical texts: every character trained before is in a trained token, and every
    trained token covers a character trained before."""
    bad = []
    cs = np.concatenate([[0], np.cumsum(o_cm, dtype=np.int64)])
    covers = (cs[n_span[:, 1] + 1] - cs[n_span[:, 0]]) > 0
    trained_chars = np.zeros(len(o_cm) + 1, np.int64)
    for (a, b), t in zip(n_span, n_mask):
        if t:
            trained_chars[a] += 1
            trained_chars[b + 1] -= 1
    if (o_cm.astype(bool) & (np.cumsum(trained_chars)[:-1] == 0)).any():
        bad.append("mask: a character Budgie 1 trained on is in an untrained token")
    if (n_mask.astype(bool) & ~covers).any():
        bad.append("mask: a trained token covers no character Budgie 1 trained on")
    return bad


def runs_of(mask):
    """[(start, end)] of the maximal runs of 1s."""
    m = np.concatenate([[0], np.asarray(mask, np.int8), [0]])
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def check_document(old_ids, old_mask, new_ids, new_mask, chat):
    """Problems (list of str) of one converted document. old_* from its <bos> through its <eos>, image segments as
    B1.IMAGE_MARK; new_* from its <|endoftext|>, images as IMAGE_ID."""
    c = _setup()
    bad = []
    has_bos = len(old_ids) > 0 and old_ids[0] == B1.BOS
    has_eos = len(old_ids) > int(has_bos) and old_ids[-1] == B1.EOS
    if has_bos != (len(new_ids) > 0 and new_ids[0] == c["ids"]["<|endoftext|>"]):
        bad.append("document start does not match <bos>")
    ob = slice(int(has_bos), len(old_ids) - int(has_eos))
    nb = slice(int(has_bos), len(new_ids))
    o_ids, n_ids = np.asarray(old_ids[ob], np.int64), np.asarray(new_ids[nb], np.int64)
    o_mask = None if old_mask is None else np.asarray(old_mask[ob], np.uint8)
    n_mask = None if new_mask is None else np.asarray(new_mask[nb], np.uint8)
    o_text, o_cm, _ = text_and_chars(c["old"], o_ids, o_mask, B1.IMAGE_MARK)
    n_text, n_cm, n_span = text_and_chars(c["new"], n_ids, n_mask, IMAGE_ID)
    if chat and np.isin(o_ids, B1.ROLE_IDS).any():
        parsed = parse_budgie1(o_text)
        expected = None
        if parsed is not None and render_budgie1(*parsed) == o_text and renderable_qwen(*parsed) and (
                o_cm is None or whole_turns(parsed[0], o_cm)):
            try:
                expected = c["template"].render(messages=jinja_messages(parsed[0]), tools=parsed[1] or None,
                                                add_generation_prompt=False)
            except ValueError:
                expected = None
        if expected is not None:
            assert expected.startswith("<|endoftext|>")
            expected = nfc(expected[len("<|endoftext|>"):].replace(IMAGE_SPAN, IMAGE_CHAR))
        if expected is not None and n_text == expected:
            if n_mask is not None and o_mask is not None:
                o_runs, n_runs = runs_of(o_mask), runs_of(n_mask)
                if len(o_runs) != len(n_runs):
                    bad.append(f"chat: {len(o_runs)} trained runs in Budgie 1, {len(n_runs)} now")
                end, opener = c["ids"]["<|im_end|>"], "<|im_start|>assistant\n"
                for a, b in n_runs:
                    pre = text_and_chars(c["new"], n_ids[max(0, a - 3):a])[0]
                    if n_ids[b - 1] != end or not pre.endswith(opener):
                        bad.append(f"chat: trained run {a}-{b} is not one assistant turn")
                        break
            return bad
        m_text, m_cm, _ = text_and_chars(mapped_table(c["old"]), o_ids, o_mask, B1.IMAGE_MARK)
        if n_text != nfc(m_text):
            bad.append("chat: text is neither the Qwen rendering nor the mapped Budgie 1 text")
        elif o_mask is not None and n_mask is not None and n_text == m_text:
            bad += any_rule_problems(m_cm, n_mask, n_span)
        return bad
    if n_text != nfc(o_text):
        bad.append(f"text differs: {len(o_text)} vs {len(n_text)} characters")
        return bad
    if o_mask is not None and n_mask is not None and o_text == n_text:
        bad += any_rule_problems(o_cm, n_mask, n_span)
    return bad


# ---------------------------------------------------------------------------------------------------- per file
def verify_stream(job, docs_per_file, seed, scan):
    c = _setup()
    dst = job["dst"]
    st = json.loads(pathlib.Path(dst + ".done.json").read_text())
    old = np.memmap(job["src"], dtype=np.uint16, mode="r")
    new = np.memmap(dst, dtype=np.uint32, mode="r")
    old_mask = np.memmap(job["mask"], dtype=np.uint8, mode="r") if job.get("mask") else None
    new_mask = np.memmap(st["mask"], dtype=np.uint8, mode="r") if st.get("mask") else None
    bad = []
    nd = np.load(dst + ".docs.npy")
    od = B1.document_bounds(old) if scan else None
    if len(new) != st["num_tokens"]:
        bad.append(f"{len(new)} tokens on disk, {st['num_tokens']} in done.json")
    if len(nd) and (nd[0, 0] != 0 or nd[-1, 1] != len(new) or (nd[1:, 0] != nd[:-1, 1]).any()):
        bad.append("docs.npy does not tile the file")
    if (old_mask is None) != (new_mask is None) or (new_mask is not None and len(new_mask) != len(new)):
        bad.append("mask file missing or of the wrong length")
    if scan:
        if len(od) != len(nd):
            bad.append(f"{len(od)} documents in Budgie 1, {len(nd)} now")
        starts = np.flatnonzero(np.asarray(new) == c["ids"]["<|endoftext|>"])
        want = nd[:, 0][np.asarray(old)[od[:, 0]] == B1.BOS] if len(od) == len(nd) else None
        if want is not None and not np.array_equal(starts, want):
            bad.append(f"<|endoftext|> at {len(starts)} places, {len(want)} document starts")
        if len(new) and int(np.asarray(new).max()) >= c["vocab"]:
            bad.append("an id past the vocabulary")
    if bad or not len(nd):
        return job, bad, 0
    if od is None:
        od = B1.document_bounds(old)
    rng = np.random.default_rng([seed, len(nd)])
    picks = rng.choice(len(nd), size=min(docs_per_file, len(nd)), replace=False)
    for k in sorted(picks.tolist()):
        (a, b), (x, y) = od[k], nd[k]
        om = None if old_mask is None else np.asarray(old_mask[a:b])
        nm = None if new_mask is None else np.asarray(new_mask[x:y])
        probs = check_document(np.asarray(old[a:b]), om, np.asarray(new[x:y]), nm, chat=old_mask is not None)
        if nm is not None and old[a] == B1.BOS:
            prev = int(old_mask[a - 1]) if a > 0 and old[a - 1] == B1.EOS else 0
            if int(nm[0]) != prev:
                probs.append("document start's mask is not the previous <eos>'s")
        bad += [f"doc {k}: {p}" for p in probs]
    return job, bad, len(picks)


def _sample(tokens, mask, segs, samples, i, image):
    first, n = (int(v) for v in samples[i])
    ids, m, imgs = [], [], []
    for kind, a, b in segs[first:first + n]:
        if kind == 0:
            ids.append(np.asarray(tokens[a:a + b], np.int64))
            m.append(np.asarray(mask[a:a + b], np.uint8))
        else:
            ids.append(np.asarray([image], np.int64))
            m.append(np.zeros(1, np.uint8))
            imgs.append((int(a), int(b)))
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)
    return cat(ids, np.int64), cat(m, np.uint8), imgs


def verify_samples(job, docs_per_file, seed, scan):
    src, dst = job["src"], job["dst"]

    def load(base, dtype):
        size = pathlib.Path(base + ".tokens").stat().st_size
        tok = np.memmap(base + ".tokens", dtype=dtype, mode="r") if size else np.zeros(0, dtype)
        msk = np.memmap(base + ".mask", dtype=np.uint8, mode="r") if size else np.zeros(0, np.uint8)
        return tok, msk, np.load(base + ".segs.npy"), np.load(base + ".samples.npy")
    ot, om, osg, osm = load(src, np.uint16)
    nt, nm, nsg, nsm = load(dst, np.uint32)
    endloss = np.load(dst + ".endloss.npy")
    bad = []
    if len(osm) != len(nsm) or len(endloss) != len(nsm):
        return job, [f"{len(osm)} samples in Budgie 1, {len(nsm)} now ({len(endloss)} endloss)"], 0
    if not np.array_equal(osg[osg[:, 0] == 1], nsg[nsg[:, 0] == 1]):
        bad.append("image segments differ")
    if len(nt) != len(nm):
        bad.append("mask and tokens differ in length")
    rng = np.random.default_rng([seed, len(nsm)])
    picks = sorted(rng.choice(len(nsm), size=min(docs_per_file, len(nsm)), replace=False).tolist()) if len(nsm) else []
    for i in picks:
        o_ids, o_m, o_img = _sample(ot, om, osg, osm, i, B1.IMAGE_MARK)
        n_ids, n_m, n_img = _sample(nt, nm, nsg, nsm, i, IMAGE_ID)
        probs = [] if o_img == n_img else ["images differ"]
        if len(o_ids) and o_ids[-1] == B1.EOS and int(endloss[i]) != int(o_m[-1]):
            probs.append("endloss is not Budgie 1's <eos> mask")
        probs += check_document(o_ids, o_m, n_ids, n_m, chat=True)
        bad += [f"sample {i}: {p}" for p in probs]
    return job, bad, len(picks)


def verify_job(args):
    job, docs, seed, scan = args
    try:
        return (verify_stream if job["kind"] == "stream" else verify_samples)(job, docs, seed, scan)
    except Exception as e:                      # report, keep checking the other files
        return job, [f"error: {type(e).__name__}: {e}"], 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--trees", default="text,eval_long,images,pref")
    ap.add_argument("--categories", default=None)
    ap.add_argument("--docs", type=int, default=20, help="documents sampled per file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-scan", action="store_true", help="skip the whole-file scans (document counts, start tokens)")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args(argv)
    cats = set(args.categories.split(",")) if args.categories else None
    jobs = [j for j in plan(pathlib.Path(args.out), set(args.trees.split(",")), cats)
            if pathlib.Path(j["dst"] + ".done.json").exists()]
    if not jobs:
        raise SystemExit(f"no converted files under {args.out}")
    work = [(j, args.docs, args.seed, not args.no_scan) for j in jobs]
    if args.workers > 1:
        pool = mp.get_context("fork").Pool(args.workers)
        results = pool.imap_unordered(verify_job, work)
    else:
        results = map(verify_job, work)
    per_cat, failed = {}, 0
    for job, bad, n in results:
        key = f"{job['tree']}/{job['category']}"
        s = per_cat.setdefault(key, {"files": 0, "documents": 0, "problems": 0, "examples": []})
        s["files"] += 1
        s["documents"] += n
        s["problems"] += len(bad)
        s["examples"] += [f"{pathlib.Path(job['dst']).name}: {b}" for b in bad[:3]][:5 - len(s["examples"])]
        failed += bool(bad)
    for key, s in sorted(per_cat.items()):
        print(f"{key:40s} {s['files']:5d} files {s['documents']:7d} documents  "
              + ("OK" if not s["problems"] else f"{s['problems']} PROBLEMS"))
        for e in s["examples"]:
            print(f"    {e}")
    print(f"{len(jobs)} files checked, {failed} with problems")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
