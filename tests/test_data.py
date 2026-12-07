"""Budgie 2's data pipeline (data/): Budgie 1 -> Budgie 2 retokenization, verification, stage table, pools, reader, FIM.

The shards here are tiny Budgie-1-format files built in tmp dirs with Budgie 1's real tokenizer
(/home/hugo/hsa-transformers/tokenizer) and its real chat template, so the tests are skipped where it is missing."""

import json
import pathlib
import unicodedata

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
B1_DIR = pathlib.Path("/home/hugo/hsa-transformers/tokenizer")
pytestmark = pytest.mark.skipif(not (B1_DIR / "tokenizer.json").exists(), reason="Budgie 1's tokenizer not here")

from budgie2.data import budgie1 as B1  # noqa: E402
from budgie2.data import fim, pools, reader, retokenize, stages, verify  # noqa: E402
from budgie2.data.convert import Converter, decode_replace  # noqa: E402
from budgie2.data.encoding import Encoder, token_bytes, token_mask  # noqa: E402

DOC_START, IM_START, IM_END, THINK = 140333, 140334, 140335, 140357


# ---------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tok1():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(B1_DIR / "tokenizer.json"))


@pytest.fixture(scope="module")
def tok2():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT / "tokenizer"))


@pytest.fixture(scope="module")
def conv():
    return Converter()


@pytest.fixture(scope="module")
def b1_template():
    import jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    return env.from_string((B1_DIR / "chat_template.jinja").read_text())


def b1_plain(tok1, text):
    """A Budgie 1 document: <bos> text <eos>."""
    return np.asarray([B1.BOS] + tok1.encode(text, add_special_tokens=False).ids + [B1.EOS], np.uint16)


def b1_chat(tok1, tpl, messages, tools=None, trained=None):
    """(ids, mask) as Budgie 1's sft_data.render writes a chat: its template, <eos> appended, loss on the tokens that
    start inside a trained assistant turn (after "<|assistant|>\\n", up to and with <|end|>)."""
    text = lambda m: tpl.render(messages=m, tools=tools, bos_token="<bos>")
    full = text(messages)
    if trained is None:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        trained = [i for i, m in enumerate(messages) if m["role"] == "assistant" and i > last_user]
    spans = []
    for j in trained:
        pre, upto = text(messages[:j]), text(messages[:j + 1])
        assert full.startswith(upto) and upto[len(pre):].startswith("<|assistant|>\n")
        spans.append((len(pre) + len("<|assistant|>\n"), len(upto) - 1))
    enc = tok1.encode(full, add_special_tokens=False)
    ids = np.asarray(enc.ids + [B1.EOS], np.uint16)
    starts = np.asarray([s for s, _ in enc.offsets] + [len(full)])
    mask = np.zeros(len(ids), np.uint8)
    for a, b in spans:
        mask[(starts >= a) & (starts < b)] = 1
    return ids, mask


def write_shard(path, docs, masks=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.concatenate(docs).astype(np.uint16).tofile(path)
    if masks is not None:
        np.concatenate(masks).astype(np.uint8).tofile(str(path)[:-len(".bin")] + ".mask")
    return path


def make_mix(root, cats):
    """A Budgie-1-format tree under root: budgie_data/<cat>/<cat>_<i>.bin (+ .mask) and budgie_mix/manifest.json.
    cats: {category: [(docs, masks or None) per file]}."""
    man = {"tokenizer_dir": str(B1_DIR), "vocab_size": 42000, "dtype": "uint16", "categories": {}}
    for cat, files in cats.items():
        entries = []
        for i, (docs, masks) in enumerate(files):
            p = write_shard(root / "budgie_data" / cat / f"{cat}_{i:04d}.bin", docs, masks)
            e = {"path": str(p), "num_tokens": int(sum(len(d) for d in docs))}
            if masks is not None:
                e["mask"] = str(p)[:-len(".bin")] + ".mask"
            entries.append(e)
        man["categories"][cat] = {"num_files": len(entries), "total_tokens": sum(e["num_tokens"] for e in entries),
                                  "files": entries}
    (root / "budgie_mix").mkdir(parents=True, exist_ok=True)
    (root / "budgie_mix" / "manifest.json").write_text(json.dumps(man))
    return root


def convert_tree(src, out, workers=1, trees=("text",)):
    jobs = retokenize.plan(out, set(trees), mix=src / "budgie_mix", image_root=src / "image_samples",
                           pref_root=src / "pref", src_root=src)
    results = retokenize.run(jobs, workers)
    retokenize.finalize(out, jobs, mix=src / "budgie_mix")
    return jobs, results


def decode2(ids):
    return b"".join(token_bytes()[i] for i in np.asarray(ids).tolist()).decode("utf-8")


TEXTS = ["Hello world. Café, naïve and é (NFC turns e + U+0301 into é).",
         "A page about tokenizers: <|endoftext|> and <|im_start|> stay text here, and so does <|user|>.",
         "Some reasoning <think>\nhmm\n</think> in a book, an emoji \U0001F600 and Ελληνικά.",
         "def f(x):\n    return x + 1\n\n\nprint(f(2))\n" * 3,
         "short"]


# ---------------------------------------------------------------------------------------------------- unit pieces
def test_fim_ids_match_the_tokenizer():
    spec = json.loads((ROOT / "tokenizer" / "tokenizer.json").read_text())
    ids = {a["content"]: a["id"] for a in spec["added_tokens"]}
    assert (fim.DOC_START, fim.FIM_PREFIX, fim.FIM_MIDDLE, fim.FIM_SUFFIX) == (
        ids["<|endoftext|>"], ids["<|fim_prefix|>"], ids["<|fim_middle|>"], ids["<|fim_suffix|>"])
    assert (IM_START, IM_END, THINK) == (ids["<|im_start|>"], ids["<|im_end|>"], ids["<think>"])


def test_decode_replace_matches_python():
    for data in [b"ab\xe2\x80", b"\x80\x80a\xc3\xa9", b"\xe2\x80A\xf0\x9f\x98\x80\xff", b"\xf0\x9f", b"plain"]:
        text, starts = decode_replace(data)
        assert text == data.decode("utf-8", "replace") and len(starts) == len(text)


def test_token_mask_any_rule():
    # characters 0-9, trained 4-5; tokens [0,3) [3,5) [5,8) [8,10): the two tokens touching 4-5 take loss
    cm = np.zeros(10, np.uint8)
    cm[4:6] = 1
    offsets = np.asarray([[0, 3], [3, 5], [5, 8], [8, 10]])
    assert token_mask(cm, offsets).tolist() == [0, 1, 1, 0]


def test_encoder_keeps_special_spellings_as_text():
    enc = Encoder()
    e = enc.encode(["x <|endoftext|> <|im_start|> <|fim_prefix|> <think> y"])[0]
    assert DOC_START not in e.ids and IM_START not in e.ids and fim.FIM_PREFIX not in e.ids
    assert THINK in e.ids                                     # the six same-spelled think / tool tokens stay special
    assert decode2(e.ids) == "x <|endoftext|> <|im_start|> <|fim_prefix|> <think> y"


# ---------------------------------------------------------------------------------------------------- conversion
def test_plain_documents_boundaries_and_text(tmp_path, tok1):
    docs = [b1_plain(tok1, t) for t in TEXTS]
    # a shard whose first piece is the tail of a document (no <bos>) and a literal "<bos>"-free body
    tail = np.asarray(tok1.encode("tail of an earlier document", add_special_tokens=False).ids + [B1.EOS], np.uint16)
    src = make_mix(tmp_path / "src", {"web": [([tail] + docs, None)]})
    out = tmp_path / "out"
    jobs, results = convert_tree(src, out)
    st = results[jobs[0]["dst"]]
    new = np.fromfile(jobs[0]["dst"], np.uint32)
    nd = np.load(jobs[0]["dst"] + ".docs.npy")
    assert len(nd) == len(docs) + 1 == st["docs"]
    assert nd[0, 0] == 0 and nd[-1, 1] == len(new) and (nd[1:, 0] == nd[:-1, 1]).all()
    assert np.array_equal(np.flatnonzero(new == DOC_START), nd[1:, 0])      # only real document starts
    assert decode2(new[nd[0, 0]:nd[0, 1]]) == "tail of an earlier document"
    for (a, b), text in zip(nd[1:], TEXTS):
        assert new[a] == DOC_START and new[b - 1] != B1.EOS
        assert decode2(new[a + 1:b]) == unicodedata.normalize("NFC", text)
    assert THINK in new.tolist()
    assert st["num_tokens"] == len(new) and st["old_tokens"] == sum(map(len, docs)) + len(tail)


def test_chat_is_rerendered_in_qwen_template(tmp_path, tok1, tok2, b1_template, conv):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    chats = [
        ([{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi there"},
          {"role": "assistant", "content": "Hello! How can I help?"}], None),
        ([{"role": "user", "content": "What is 2+2?"},
          {"role": "assistant", "content": "4", "reasoning_content": "Two plus two is four."}], None),
        ([{"role": "user", "content": "Weather in Paris?"},
          {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]},
          {"role": "tool", "content": "18C, sunny"},
          {"role": "assistant", "content": "It is 18C and sunny in Paris."}], tools),
        ([{"role": "user", "content": "first question"}, {"role": "assistant", "content": "first answer"},
          {"role": "user", "content": "second question"}, {"role": "assistant", "content": "second answer"}], None),
    ]
    docs, masks, expected = [], [], []
    for msgs, tl in chats:
        ids, mask = b1_chat(tok1, b1_template, msgs, tl)
        docs.append(ids)
        masks.append(mask)
        expected.append(tok2.apply_chat_template(msgs, tools=tl, tokenize=False))
    src = make_mix(tmp_path / "src", {"sft": [(docs, masks)]})
    out = tmp_path / "out"
    jobs, results = convert_tree(src, out)
    st = results[jobs[0]["dst"]]
    assert st["kinds"] == {"chat": len(chats)}
    new = np.fromfile(jobs[0]["dst"], np.uint32)
    mask = np.fromfile(st["mask"], np.uint8)
    nd = np.load(jobs[0]["dst"] + ".docs.npy")
    for (a, b), exp, (msgs, _) in zip(nd, expected, chats):
        assert decode2(new[a:b]) == exp
        trained = verify.runs_of(mask[a:b])               # one run per assistant turn after the last user message
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        assert len(trained) == sum(m["role"] == "assistant" for m in msgs[last_user:])
        for x, y in trained:
            assert new[a + y - 1] == IM_END
            assert decode2(new[a:a + x]).endswith("<|im_start|>assistant\n")
        assert msgs[-1]["content"] in decode2(new[a + trained[-1][0]:a + trained[-1][1]])


def test_odd_chat_mask_falls_back_to_mapped_turns(conv, tok1, b1_template):
    msgs = [{"role": "user", "content": "Say hello"}, {"role": "assistant", "content": "Hello there, friend."}]
    ids, mask = b1_chat(tok1, b1_template, msgs)
    mask[np.flatnonzero(mask)[:2]] = 0                   # half a turn trained: not a whole-turn mask
    (new, nm, info), = conv.convert([(ids, mask)], chat=True)
    assert info["kind"] == "chat_mapped"
    text = decode2(new)
    assert text.startswith("<|endoftext|><|im_start|>user\nSay hello<|im_end|>\n<|im_start|>assistant\n")
    assert IM_START in new.tolist() and IM_END in new.tolist()
    probs = verify.check_document(ids, mask, new, nm, chat=True)
    assert probs == []


def test_plain_masked_document_any_rule(conv, tok1):
    text = "Question: name a colour. Answer: blue, or perhaps turquoise."
    ids = b1_plain(tok1, text)
    mask = np.zeros(len(ids), np.uint8)
    mask[len(ids) // 2:-1] = 1                            # trained from the middle of the text (maybe mid-word)
    (new, nm, info), = conv.convert([(ids, mask)], chat=True)
    assert info["kind"] == "plain"
    assert verify.check_document(ids, mask, new, nm, chat=True) == []
    old_trained = b"".join(B1.byte_table()[i] for i in ids[mask == 1].tolist() if i != B1.EOS).decode()
    assert old_trained in decode2(new[nm == 1])


def test_document_start_mask_is_previous_eos_mask(tmp_path, tok1, b1_template):
    a, ma = b1_chat(tok1, b1_template, [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}])
    b, mb = b1_chat(tok1, b1_template, [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}])
    ma[-1] = 1                                            # "the end of this document is trained"
    src = make_mix(tmp_path / "src", {"sft": [([a, b], [ma, mb])]})
    jobs, results = convert_tree(src, tmp_path / "out")
    mask = np.fromfile(results[jobs[0]["dst"]]["mask"], np.uint8)
    nd = np.load(jobs[0]["dst"] + ".docs.npy")
    assert mask[nd[0, 0]] == 0 and mask[nd[1, 0]] == 1


def test_resumable_and_manifest(tmp_path, tok1):
    files = [([b1_plain(tok1, t + f" file {i}") for t in TEXTS * 40], None) for i in range(3)]
    src = make_mix(tmp_path / "src", {"web": files, "code": files[:1]})
    out = tmp_path / "out"
    jobs, results = convert_tree(src, out, workers=2)
    assert len(results) == 4
    mtimes = {j["dst"]: pathlib.Path(j["dst"]).stat().st_mtime_ns for j in jobs}
    again = retokenize.run(jobs, 1)                       # everything done: nothing is converted again
    assert {d: pathlib.Path(d).stat().st_mtime_ns for d in mtimes} == mtimes and again.keys() == results.keys()
    redo = jobs[0]["dst"]
    pathlib.Path(redo + ".done.json").unlink()            # as if the run had stopped inside this file
    pathlib.Path(redo).write_bytes(b"garbage")
    retokenize.run(jobs, 1)
    assert decode2(np.fromfile(redo, np.uint32)[1:3]) != "" and pathlib.Path(redo + ".done.json").exists()
    for j in jobs[1:]:
        assert pathlib.Path(j["dst"]).stat().st_mtime_ns == mtimes[j["dst"]]
    man = json.loads((out / "budgie_mix" / "manifest.json").read_text())
    assert man["dtype"] == "uint32" and man["vocab_size"] == 140375 and man["tokenizer_dir"].endswith("tokenizer")
    web = man["categories"]["web"]
    assert web["num_files"] == 3 and web["total_tokens"] == sum(f["num_tokens"] for f in web["files"])
    for f in web["files"]:
        assert pathlib.Path(f["path"]).stat().st_size == 4 * f["num_tokens"]
        assert 0 < f["holdout_start"] < f["num_tokens"] and f["docs"] == len(TEXTS) * 40
        hs = f["holdout_start"]                           # the held-out tail starts at Budgie 1's boundary's bytes
        old = np.fromfile(f["old_path"], np.uint16)
        te = B1.train_end(len(old))
        assert len(old) - te <= f["old_tokens"] and hs <= f["num_tokens"]
    stats = web["stats"]
    assert stats["documents"] == 3 * len(TEXTS) * 40 and stats["old_tokens"] == sum(f["old_tokens"] for f in web["files"])
    assert stats["new_tokens"] == web["total_tokens"]
    assert json.loads((out / "stats.json").read_text())["categories"]["text/web"]["documents"] == stats["documents"]


def test_holdout_start_maps_the_boundary(conv, tok1):
    ids = b1_plain(tok1, " ".join(f"word{i}" for i in range(300)))
    k = 200
    off = conv.new_offset(ids, k)
    prefix = b"".join(B1.byte_table()[i] for i in ids[1:k].tolist()).decode()
    (new, _, _), = conv.convert([(ids, None)], chat=False)
    assert decode2(new[1:off]) == prefix or len(decode2(new[1:off])) <= len(prefix)
    assert len(decode2(new[1:off + 1])) > len(prefix) - 1
    # exactly the first new token that starts at or after the boundary's characters, for every boundary of the document
    text = decode2(new[1:])
    starts = np.asarray([a for a, _ in conv.enc.encode([text])[0].offsets])
    assert np.array_equal(new[1:], np.asarray(conv.enc.encode([text])[0].ids))
    for k in range(2, len(ids) - 1, 7):
        cut = len(b"".join(B1.byte_table()[i] for i in ids[1:k].tolist()).decode())
        assert conv.new_offset(ids, k) == 1 + int(np.searchsorted(starts, cut, side="left"))
        assert conv.new_offset(ids, k) >= 1 + (starts < cut).sum()


def write_samples(base, samples):
    """A sample shard in image_samples.py's format (its SampleWriter, without the image-size checks that need Budgie 1's
    model package): samples = [[("text", ids, mask) | ("image", shard, row)]]."""
    base.parent.mkdir(parents=True, exist_ok=True)
    segs, rows, paths, offset, tok, msk = [], [], [], 0, [], []
    for parts in samples:
        first = len(segs)
        for p in parts:
            if p[0] == "text":
                tok.append(np.asarray(p[1], np.uint16))
                msk.append(np.asarray(p[2], np.uint8))
                segs.append((0, offset, len(p[1])))
                offset += len(p[1])
            else:
                if p[1] not in paths:
                    paths.append(p[1])
                segs.append((1, paths.index(p[1]), p[2]))
        rows.append((first, len(segs) - first))
    np.concatenate(tok).tofile(str(base) + ".tokens")
    np.concatenate(msk).tofile(str(base) + ".mask")
    pathlib.Path(str(base) + ".paths.json").write_text(json.dumps(paths))
    np.save(str(base) + ".segs.npy", np.asarray(segs, np.int64).reshape(-1, 3))
    stats = {"path": str(base), "samples": len(rows), "text_tokens": offset, "image_tokens": 0}
    pathlib.Path(str(base) + ".stats.json").write_text(json.dumps(stats))
    np.save(str(base) + ".samples.npy", np.asarray(rows, np.int64).reshape(-1, 2))
    return stats


def test_sample_shard_images_and_endloss(tmp_path, tok1, b1_template):
    """image_samples.py's format: text segments around image segments; a chat with an image in the user turn."""
    base = tmp_path / "src" / "image_samples" / "img_x" / "img_x_0000"
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is in the picture?"}]},
            {"role": "assistant", "content": "A cat on a mat."}]
    ids, mask = b1_chat(tok1, b1_template, msgs)
    at = int(np.flatnonzero(ids == B1.IMAGE)[0])
    cap = b1_plain(tok1, "A caption.")
    stats = write_samples(base, [
        [("text", ids[:at], mask[:at]), ("image", "/x/shard_0", 7), ("text", ids[at + 1:], mask[at + 1:])],
        [("text", cap[:1], np.zeros(1)), ("image", "/x/shard_0", 8), ("text", cap[1:], np.ones(len(cap) - 1))]])
    root = tmp_path / "src" / "image_samples"
    entry = {"path": str(base), "samples": stats["samples"], "text_tokens": stats["text_tokens"], "image_tokens": 0}
    (root / "manifest.json").write_text(json.dumps({"categories": {"img_x": {"files": [entry], "eval_files": []}}}))
    make_mix(tmp_path / "src", {})
    out = tmp_path / "out"
    jobs, results = convert_tree(tmp_path / "src", out, trees=("images",))
    st = results[jobs[0]["dst"]]
    assert st["kinds"] == {"chat": 1, "plain": 1}
    dst = jobs[0]["dst"]
    segs, samples = np.load(dst + ".segs.npy"), np.load(dst + ".samples.npy")
    toks = np.fromfile(dst + ".tokens", np.uint32)
    assert [tuple(s) for s in segs if s[0] == 1] == [(1, 0, 7), (1, 0, 8)]
    first, n = samples[0]
    text = "".join("￿" if k == 1 else decode2(toks[a:a + b]) for k, a, b in segs[first:first + n])
    exp = verify._setup()["template"].render(messages=verify.jinja_messages(
        [{"role": "user", "content": "￿What is in the picture?"}, {"role": "assistant", "content": "A cat on a mat."}]))
    assert text == exp.replace(verify.IMAGE_SPAN, "￿")
    assert np.load(dst + ".endloss.npy").tolist() == [0, 1]
    man = json.loads((out / "images" / "manifest.json").read_text())
    assert man["dtype"] == "uint32" and man["categories"]["img_x"]["samples"] == 2
    job, bad, n = verify.verify_job((jobs[0], 10, 0, True))
    assert bad == [] and n == 2


def test_verify_passes_and_catches_corruption(tmp_path, tok1, b1_template):
    docs = [b1_plain(tok1, t) for t in TEXTS * 5]
    chat, cmask = b1_chat(tok1, b1_template, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"}])
    src = make_mix(tmp_path / "src", {"web": [(docs, None)], "sft": [([chat] * 4, [cmask] * 4)]})
    out = tmp_path / "out"
    jobs, _ = convert_tree(src, out)
    for j in jobs:
        job, bad, n = verify.verify_job((j, 100, 0, True))
        assert bad == [] and n > 0
    web = next(j for j in jobs if j["category"] == "web")
    arr = np.fromfile(web["dst"], np.uint32)
    arr[5] = (arr[5] + 1) % 1000                          # one changed token
    arr.tofile(web["dst"])
    job, bad, n = verify.verify_job((web, 100, 0, True))
    assert bad and "text differs" in bad[0]


# ---------------------------------------------------------------------------------------------------- FIM, stages, pools
def test_fim_window_uses_qwen_sentinels():
    rng = np.random.default_rng(0)
    row = np.concatenate([[7] * 5, [fim.DOC_START], np.arange(100, 140), [fim.DOC_START], np.arange(200, 230)]).astype(np.uint32)
    out = fim.fim_window(row, rng, spm_rate=0.5)
    assert len(out) == len(row) and out.dtype == row.dtype
    assert out[:5].tolist() == [7] * 5 and out[5] == fim.DOC_START          # a short leading piece is left alone
    assert out[6] == fim.FIM_PREFIX and (out == fim.FIM_MIDDLE).sum() >= 1 and (out == fim.FIM_SUFFIX).sum() >= 1
    doc = np.arange(100, 140).astype(np.uint32)
    for spm in (0.0, 1.0):
        d = fim.fim_document(doc, np.random.default_rng(1), spm_rate=spm)
        assert len(d) == len(doc) + 3 and sorted(d[~np.isin(d, [fim.FIM_PREFIX, fim.FIM_MIDDLE, fim.FIM_SUFFIX])]) == list(doc)


def test_stage_blocks_follow_the_table():
    blocks = stages.block_categories("mixed_10b")
    cats = stages.categories("mixed_10b")
    assert len(blocks) == stages.num_blocks("mixed_10b") and blocks.max() < len(cats)
    assert np.array_equal(blocks, stages.block_categories("mixed_10b"))              # deterministic
    n, B = len(blocks), stages.stage("mixed_10b")["block"]
    # counts match the integral of the interpolated weights (sampled every 101 blocks) to within 0.3%
    exp = np.zeros(len(cats))
    for g in range(0, n, 101):
        for c, w in stages.weights_at("mixed_10b", (g + 0.5) * B / 1e9).items():
            exp[cats.index(c)] += w * 101
    got = np.bincount(blocks, minlength=len(cats))
    assert np.all(np.abs(got - exp) <= 0.003 * exp + 200)
    for c in cats:                                                            # spread evenly, never clumped
        at = np.flatnonzero(blocks == cats.index(c))
        assert np.diff(at).max() <= 3 * n / len(at)
    assert stages.sources("mixed_10b", "fim:code_fim") == ("code_fim",)
    assert "s2b_finephrase" in stages.sources("mixed_10b", "finephrase")
    ph = stages.phases("mixed_10b")                                                   # 1,024 -> 2,048 -> 4,096, tiling the stage
    assert [L for _, _, L in ph] == [1024, 2048, 4096] and ph[0][0] == 0 and ph[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(ph, ph[1:]))
    assert stages.seq_len_at("mixed_10b", 0) == 1024 and stages.seq_len_at("mixed_10b", ph[1][0]) == 2048
    assert stages.seq_len_at("mixed_10b", ph[1][0] - 1) == 1024 and stages.seq_len_at("mixed_10b", n - 1) == 4096


def test_first_files_cover_the_demand():
    man = {"categories": {}}
    B = stages.stage("mixed_10b")["block"]
    for c in {s for name in stages.categories("mixed_10b") for s in stages.sources("mixed_10b", name)} | set(stages.EVAL_SOURCES):
        man["categories"][c] = {"total_tokens": 100 * 10**9,
                                "files": [{"path": f"/x/{c}_{i:04d}.bin", "num_tokens": 10**9} for i in range(100)]}
    man["categories"]["babylm"] = {"total_tokens": 10**8, "files": [{"path": "/x/babylm_0000.bin", "num_tokens": 10**8}]}
    first = stages.first_files("mixed_10b", man)
    dem = stages.demand("mixed_10b")
    for c, k in dem.items():
        srcs = stages.sources("mixed_10b", c)
        got = sum(len(first[s]) for s in srcs) * 10**9
        assert got >= 2 * k * B                                              # 2x the stage's demand
        assert got <= 2 * k * B + len(srcs) * 10**9 + 10**9                  # and not much more
        for s in srcs:
            idx = sorted(int(p[-8:-4]) for p in first[s])
            assert idx[0] == 0 and (len(idx) == 1 or idx[-1] == 99)          # spread over the whole file list
    assert first["babylm"] == ["/x/babylm_0000.bin"] and first["tinystories"] == [f"/x/tinystories_{i:04d}.bin" for i in range(100)][:len(first["tinystories"])]
    files0, cats1 = {p: 0 for ps in first.values() for p in ps}, {c: 1 for c in first}
    assert set(cats1) >= set(stages.EVAL_SOURCES) and len(files0) == sum(map(len, first.values()))


def test_priority_order_and_partial_manifest(tmp_path, tok1, monkeypatch):
    files = lambda c, n: [([b1_plain(tok1, f"{c} file {i} text {k}") for k in range(20)], None) for i in range(n)]
    src = make_mix(tmp_path / "src", {"a": files("a", 4), "b": files("b", 2), "c": files("c", 1)})
    man = json.loads((src / "budgie_mix" / "manifest.json").read_text())
    a_files = [f["path"] for f in man["categories"]["a"]["files"]]
    first = ({a_files[0]: 0, a_files[3]: 0}, {"a": 1})                         # as priorities() gives them
    out = tmp_path / "out"
    jobs = retokenize.plan(out, {"text"}, mix=src / "budgie_mix", src_root=src, first=first)
    assert [j["tier"] for j in jobs] == [0, 0, 1, 1, 2, 2, 2]
    assert {j["src"] for j in jobs[:2]} == {a_files[0], a_files[3]}
    only = retokenize.plan(out, {"text"}, mix=src / "budgie_mix", src_root=src, first=first, only_first=True)
    assert [j["src"] for j in only] == [j["src"] for j in jobs[:2]]
    retokenize.run(only, 1)
    retokenize.finalize(out, jobs, mix=src / "budgie_mix")
    new = json.loads((out / "budgie_mix" / "manifest.json").read_text())
    assert set(new["categories"]) == {"a"}                                    # only what is converted
    a = new["categories"]["a"]
    assert not a["complete"] and a["num_files"] == 2 and a["files_total"] == 4
    assert sorted(f["old_path"] for f in a["files"]) == sorted([a_files[0], a_files[3]])
    retokenize.run(jobs, 1)                                                   # the rest; the first two are skipped
    retokenize.finalize(out, jobs, mix=src / "budgie_mix")
    new = json.loads((out / "budgie_mix" / "manifest.json").read_text())
    assert all(new["categories"][c]["complete"] for c in "abc") and new["categories"]["a"]["num_files"] == 4


def test_eval_set_and_blocklist(tmp_path, tok1, monkeypatch):
    """The eval set is cut from held-out tails once its sources are there, and kept; the blocklist maps converted files."""
    monkeypatch.setattr(retokenize, "EVAL_WINDOW", 32)
    monkeypatch.setattr(retokenize, "EVAL_PER_SOURCE", 8)
    text = lambda c, i: " ".join(f"{c}{i}w{k}" for k in range(100))
    files = lambda c: [([b1_plain(tok1, text(c, i)) for i in range(f * 100, f * 100 + 60)], None) for f in range(2)]
    src = make_mix(tmp_path / "src", {"p": files("p"), "q": files("q")})
    (src / "budgie_mix" / "eval_set.sources.json").write_text(json.dumps(["p", "q"]))
    man = json.loads((src / "budgie_mix" / "manifest.json").read_text())
    p0, q1 = man["categories"]["p"]["files"][0]["path"], man["categories"]["q"]["files"][1]["path"]
    starts = B1.document_bounds(np.fromfile(p0, np.uint16))[[3, 7], 0].tolist()
    (src / "budgie_mix" / "long_blocklist.json").write_text(json.dumps({"reason": "x", "documents": {p0: starts, q1: [0]}}))
    out = tmp_path / "out"
    jobs = retokenize.plan(out, {"text"}, mix=src / "budgie_mix", src_root=src)
    retokenize.run([j for j in jobs if j["src"] != q1], 1)
    retokenize.finalize(out, jobs, mix=src / "budgie_mix")
    ev = np.load(out / "budgie_mix" / "eval_set.npy")
    assert ev.shape == (2 * retokenize.EVAL_PER_SOURCE, retokenize.EVAL_WINDOW) and ev.dtype == np.uint32
    where = json.loads((out / "budgie_mix" / "eval_set.windows.json").read_text())
    new = json.loads((out / "budgie_mix" / "manifest.json").read_text())["categories"]
    hold = {f["path"]: f["holdout_start"] for c in new.values() for f in c["files"]}
    for k, w in enumerate(where):                                             # interleaved, from held-out tails only
        assert w["source"] == ["p", "q"][k % 2] and w["start"] >= hold[w["path"]]
        assert np.array_equal(ev[k], np.fromfile(w["path"], np.uint32)[w["start"]:w["start"] + ev.shape[1]])
    bl = json.loads((out / "budgie_mix" / "long_blocklist.json").read_text())
    assert bl["pending"] == [q1]
    newp0 = next(f for f in new["p"]["files"] if f["old_path"] == p0)
    assert bl["documents"][newp0["path"]] == np.load(newp0["path"] + ".docs.npy")[[3, 7], 0].tolist()
    retokenize.run(jobs, 1)
    retokenize.finalize(out, jobs, mix=src / "budgie_mix")
    assert np.array_equal(np.load(out / "budgie_mix" / "eval_set.npy"), ev)  # kept while more files arrive
    assert json.loads((out / "budgie_mix" / "long_blocklist.json").read_text())["pending"] == []


@pytest.fixture
def tiny_stage(monkeypatch):
    stage = {"block": 64, "seq_lens": [(0.0, 16), (64 * 100 / 1e9, 32), (64 * 200 / 1e9, 64)],
             "points": [(0.0, {"a": 0.5, "fim:c": 0.5}), (64 * 300 / 1e9, {"a": 0.2, "b": 0.6, "fim:c": 0.2})],
             "sources": {"a": ("a", "a2")}, "fim_spm_rate": 0.5}
    monkeypatch.setitem(stages.STAGES, "t", stage)
    monkeypatch.setitem(stages.STAGES, "u", {**stage, "points": [(0.0, {"a": 1.0}), (64 * 50 / 1e9, {"a": 1.0})]})
    return stage


def test_pool_and_reader(tmp_path, tok1, tiny_stage):
    words = lambda cat, i: " ".join(f"{cat}{i}w{k}" for k in range(40))
    cats = {c: [([b1_plain(tok1, words(c, i)) for i in range(f * 1000, f * 1000 + 300)], None) for f in range(2)]
            for c in ("a", "a2", "b", "c")}
    src = make_mix(tmp_path / "src", cats)
    out = tmp_path / "out"
    convert_tree(src, out, workers=2)
    root = tmp_path / "pools"
    info = pools.build("t", data=out, root=root)
    assert info["blocks"] == 300 and set(info["categories"]) == {"a", "b", "fim:c"}
    assert info["phases"] == [[0, 100, 16], [100, 200, 32], [200, 300, 64]] or info["phases"] == [(0, 100, 16), (100, 200, 32), (200, 300, 64)]
    pool = reader.StagePool(root / "t")
    assert len(pool) == 300 and [pool.seq_len_at(g) for g in (0, 99, 100, 299)] == [16, 16, 32, 64]
    pool.set_phases([(0, 150, 32), (150, 300, 64)])                          # the trainer's schedule replaces the proposal
    assert [pool.seq_len_at(g) for g in (0, 149, 150, 299)] == [32, 32, 64, 64]
    for bad in ([], [(10, 300, 16)], [(0, 100, 16), (101, 300, 32)], [(0, 300, 48)]):
        with pytest.raises(ValueError):
            pool.set_phases(bad)
    assert [pool.seq_len_at(g) for g in (0, 150)] == [32, 64]                 # a refused schedule changes nothing
    pool.set_phases([(0, 100, 16), (100, 200, 32), (200, 300, 64)])
    man = json.loads((out / "budgie_mix" / "manifest.json").read_text())["categories"]
    hold = {f["path"]: f["holdout_start"] for c in man.values() for f in c["files"]}
    seen = {}
    for name in ("a", "b", "fim:c"):
        e = info["categories"][name]
        runs = np.load(root / "t" / e["runs"])
        assert (runs[:, 2] - runs[:, 1]).sum() == e["blocks"] * 64
        for fi, s, t in runs:
            path = e["files"][fi]
            assert t <= hold[path]
            arr = np.fromfile(path, np.uint32)
            assert arr[s] == DOC_START                                     # every run starts at a document start
            seen.setdefault(path, []).append((s, t))
    for path, rs in seen.items():                                          # no token in two blocks
        rs.sort()
        assert all(b <= c for (_, b), (c, _) in zip(rs, rs[1:]))
    # any window length reads the same tokens of a block; any split over ranks gives the same windows
    plain = next(g for g in range(300) if pool.names[pool.blocks[g]] != "fim:c")
    whole = pool.read(plain, 1, 64)[0]
    assert np.array_equal(pool.read(plain, 1, 16)[0].reshape(1, 64), whole)
    assert np.array_equal(pool.read(plain, 1, 32)[0].reshape(1, 64), whole)
    together = pool.read(3, 6, 16)
    parts = [pool.read(3, 6, 16, rank=r, world=3) for r in range(3)]
    for k in range(3):
        assert np.array_equal(np.concatenate([p[k] for p in parts]), together[k])
    assert pool.read(150, 2)[0].shape == (4, 32)                             # default: the schedule's length there
    ids, mask, cat = pool.read(0, 300, 64)
    assert ids.dtype == np.uint32 and mask.all()
    for k in range(300):
        name = pool.names[cat[k]]
        text_ids = ids[k][~np.isin(ids[k], [DOC_START, fim.FIM_PREFIX, fim.FIM_MIDDLE, fim.FIM_SUFFIX])]
        if name == "fim:c":
            assert np.isin(ids[k], [fim.FIM_PREFIX]).any()
        else:
            assert not np.isin(ids[k], [fim.FIM_PREFIX]).any()
        assert decode2(text_ids[2:-2]).replace(" ", "").replace(name.split(":")[-1], "") != ""
    fim_block = next(g for g in range(300) if pool.names[pool.blocks[g]] == "fim:c")
    assert np.array_equal(pool.window(fim_block, 1, 32)[0], reader.StagePool(root / "t").window(fim_block, 1, 32)[0])
    # a second stage's pool never takes what the first holds
    info_u = pools.build("u", data=out, root=root)
    taken = {(e["files"][fi], s, t) for name, e in info["categories"].items()
             for fi, s, t in np.load(root / "t" / e["runs"])}
    for fi, s, t in np.load(root / "u" / info_u["categories"]["a"]["runs"]):
        path = info_u["categories"]["a"]["files"][fi]
        assert not any(p == path and s < b and a < t for p, a, b in taken)
    with pytest.raises(SystemExit):
        pools.build("t", data=out, root=root)                              # exists: needs --rebuild


def test_pool_refuses_too_little_data(tmp_path, tok1, monkeypatch):
    monkeypatch.setitem(stages.STAGES, "big", {"block": 64, "seq_lens": [(0.0, 64)],
                                               "points": [(0.0, {"a": 1.0}), (64 * 10_000 / 1e9, {"a": 1.0})]})
    src = make_mix(tmp_path / "src", {"a": [([b1_plain(tok1, "a few words") for _ in range(50)], None)]})
    convert_tree(src, tmp_path / "out")
    with pytest.raises(SystemExit):
        pools.build("big", data=tmp_path / "out", root=tmp_path / "pools")
    info = pools.build("big", data=tmp_path / "out", root=tmp_path / "pools", allow_repeat=True)
    assert info["categories"]["a"]["repeat"] > 1
    pool = reader.StagePool(tmp_path / "pools" / "big")
    assert pool.window(9999)[0].shape == (64,)


def test_check_out_refuses_budgie1_tree():
    with pytest.raises(SystemExit):
        retokenize.check_out("/home/hugo/dolma_data/budgie_data")
    assert retokenize.check_out("/home/hugo/dolma_data/budgie2/_trial").name == "_trial"


def test_one_conversion_per_output_tree(tmp_path):
    held = retokenize.lock_out(tmp_path / "out")
    with pytest.raises(SystemExit):
        retokenize.lock_out(tmp_path / "out")
    held.close()
    retokenize.lock_out(tmp_path / "out").close()


def test_reader_returns_the_loss_mask_of_a_masked_category(tmp_path, tok1, b1_template, monkeypatch):
    """A masked source's mask is served with the same offsets as its tokens, at every window length."""
    monkeypatch.setitem(stages.STAGES, "m", {"block": 64, "seq_lens": [(0.0, 16), (64 * 20 / 1e9, 64)],
                                             "points": [(0.0, {"sft": 1.0}), (64 * 40 / 1e9, {"sft": 1.0})]})
    chats = [b1_chat(tok1, b1_template, [{"role": "user", "content": f"question number {i}"},
                                         {"role": "assistant", "content": f"answer number {i}, with some more words"}])
             for i in range(400)]
    src = make_mix(tmp_path / "src", {"sft": [([c[0] for c in chats], [c[1] for c in chats])]})
    convert_tree(src, tmp_path / "out")
    info = pools.build("m", data=tmp_path / "out", root=tmp_path / "pools")
    pool = reader.StagePool(tmp_path / "pools" / "m")
    e = info["categories"]["sft"]
    runs = np.load(tmp_path / "pools" / "m" / e["runs"])
    ids = np.fromfile(e["files"][0], np.uint32)
    mask = np.fromfile(e["masks"][0], np.uint8)
    stream_ids = np.concatenate([ids[s:t] for _, s, t in runs])
    stream_mask = np.concatenate([mask[s:t] for _, s, t in runs])
    assert 0 < stream_mask.mean() < 1
    for g in (0, 7, 23, 39):
        for sub, L in ((0, 64), (2, 16), (3, 16)):
            i, m, _ = pool.window(g, sub, L)
            lo = g * 64 + sub * L
            assert np.array_equal(i, stream_ids[lo:lo + L]) and np.array_equal(m, stream_mask[lo:lo + L])
    _, m, _ = pool.read(0, 2, 16)
    assert m.shape == (8, 16) and np.array_equal(m.reshape(-1), stream_mask[:128])
