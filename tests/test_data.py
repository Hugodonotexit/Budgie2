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
    retokenize.finalize(out, jobs, results, mix=src / "budgie_mix")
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


def test_stage_rows_follow_the_table():
    rows = stages.row_categories("1")
    cats = stages.categories("1")
    assert len(rows) == stages.num_rows("1") and rows.max() < len(cats)
    assert np.array_equal(rows, stages.row_categories("1"))                  # deterministic
    n, L = len(rows), stages.stage("1")["seq_len"]
    # counts match the integral of the interpolated weights (sampled every 101 rows) to within 0.3%
    exp = np.zeros(len(cats))
    for g in range(0, n, 101):
        for c, w in stages.weights_at("1", (g + 0.5) * L / 1e9).items():
            exp[cats.index(c)] += w * 101
    got = np.bincount(rows, minlength=len(cats))
    assert np.all(np.abs(got - exp) <= 0.003 * exp + 200)
    first = rows[:1000]                                                      # the stage opens on stories only
    assert set(cats[i] for i in np.unique(first)) == {"tinystories", "simplestories"}
    assert stages.sources("1", "fim:code_fim") == ("code_fim",)
    assert "s2b_finephrase" in stages.sources("1", "finephrase")


@pytest.fixture
def tiny_stage(monkeypatch):
    stage = {"seq_len": 64, "points": [(0.0, {"a": 0.5, "fim:c": 0.5}), (64 * 300 / 1e9, {"a": 0.2, "b": 0.6, "fim:c": 0.2})],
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
    assert info["windows"] == 300 and set(info["categories"]) == {"a", "b", "fim:c"}
    pool = reader.StagePool(root / "t")
    assert len(pool) == 300
    man = json.loads((out / "budgie_mix" / "manifest.json").read_text())["categories"]
    hold = {f["path"]: f["holdout_start"] for c in man.values() for f in c["files"]}
    seen = {}
    for name in ("a", "b", "fim:c"):
        e = info["categories"][name]
        runs = np.load(root / "t" / e["runs"])
        assert (runs[:, 2] - runs[:, 1]).sum() == e["windows"] * 64
        for fi, s, t in runs:
            path = e["files"][fi]["path"]
            assert t <= hold[path]
            arr = np.fromfile(path, np.uint32)
            assert arr[s] == DOC_START                                     # every run starts at a document start
            seen.setdefault(path, []).append((s, t))
    for path, rs in seen.items():                                          # no token in two windows
        rs.sort()
        assert all(b <= c for (_, b), (c, _) in zip(rs, rs[1:]))
    # batches: the same windows whatever the split over ranks
    whole = pool.batch(3, 12)[0]
    parts = np.concatenate([pool.batch(3, 12, rank=r, world=3)[0] for r in range(3)])
    assert np.array_equal(whole, parts)
    ids, mask, cat = pool.batch(0, 300)
    assert ids.dtype == np.uint32 and mask.all()
    for k in range(300):
        name = pool.names[cat[k]]
        text_ids = ids[k][~np.isin(ids[k], [DOC_START, fim.FIM_PREFIX, fim.FIM_MIDDLE, fim.FIM_SUFFIX])]
        if name == "fim:c":
            assert np.isin(ids[k], [fim.FIM_PREFIX]).any()
        else:
            assert not np.isin(ids[k], [fim.FIM_PREFIX]).any()
        assert decode2(text_ids[2:-2]).replace(" ", "").replace(name.split(":")[-1], "") != ""
    assert np.array_equal(pool.window(17)[0], reader.StagePool(root / "t").window(17)[0])   # FIM is reproducible
    # a second stage's pool never takes what the first holds
    info_u = pools.build("u", data=out, root=root)
    taken = {(e["files"][fi]["path"], s, t) for name, e in info["categories"].items()
             for fi, s, t in np.load(root / "t" / e["runs"])}
    for fi, s, t in np.load(root / "u" / info_u["categories"]["a"]["runs"]):
        path = info_u["categories"]["a"]["files"][fi]["path"]
        assert not any(p == path and s < b and a < t for p, a, b in taken)
    with pytest.raises(SystemExit):
        pools.build("t", data=out, root=root)                              # exists: needs --rebuild


def test_pool_refuses_too_little_data(tmp_path, tok1, monkeypatch):
    monkeypatch.setitem(stages.STAGES, "big", {"seq_len": 64, "points": [(0.0, {"a": 1.0}), (64 * 10_000 / 1e9, {"a": 1.0})]})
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
