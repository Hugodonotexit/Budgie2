"""The trimmed Qwen3.5 tokenizer (tools/build_tokenizer.py) and the distillation maps (vocab_map.py).

Tests that compare against Qwen's own tokenizer need the Qwen3.5-0.8B snapshot in the Hugging Face cache and are
skipped without it."""

import importlib.util
import json
import pathlib
import unicodedata

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from budgie2 import Budgie2Config
from budgie2.vocab_map import load_maps

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOK_DIR = ROOT / "tokenizer"

spec = importlib.util.spec_from_file_location("build_tokenizer", ROOT / "tools" / "build_tokenizer.py")
build_tokenizer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_tokenizer)
QWEN_DIR = build_tokenizer.QWEN_DIR
needs_qwen = pytest.mark.skipif(not (QWEN_DIR / "tokenizer.json").exists(), reason="Qwen3.5 snapshot not in the HF cache")

TEXTS = [
    "The quick brown fox jumps over the lazy dog. It's 3:45 p.m., isn't it?",
    "def f(x):\n\treturn {'a': [1, 2, 3], \"b\": x ** 2}  # comment\r\n\n\n    pass\n",
    "café naïve résumé Ångström façade — “curly quotes” ‘single’ … 1½ ±0.5 °C",
    "Привет, мир! Ελληνικά. 日本語のテキスト 中文 한국어 العربية עברית हिन्दी",
    "emoji 🙂🚀 and math ∑ ∫ √2 ≤ ∞ → ⇒ and a zero-width​space",
    "    leading spaces, trailing spaces    \n\n\t\ttabs\x00\x01 control bytes \x7f",
    "<|endoftext|> written in text, <think>reasoning</think> and <tool_call>call</tool_call>",
    "Café decomposed e + combining acute",                  # NFC-normalized to "Café"
]


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.from_file(str(TOK_DIR / "tokenizer.json"))


@pytest.fixture(scope="module")
def spec_json():
    return json.loads((TOK_DIR / "tokenizer.json").read_text())


@pytest.fixture(scope="module")
def maps():
    return load_maps(TOK_DIR)


@pytest.fixture(scope="module")
def qwen():
    return Tokenizer.from_file(str(QWEN_DIR / "tokenizer.json"))


def test_vocabulary_layout(tok, spec_json, maps):
    cfg = Budgie2Config()
    n = len(spec_json["model"]["vocab"])
    added = spec_json["added_tokens"]
    assert n == 140_333 and len(added) == 26 + 16 and tok.get_vocab_size() == cfg.vocab_size == 140_375
    assert sorted(spec_json["model"]["vocab"].values()) == list(range(n))
    assert [a["id"] for a in added] == list(range(n, cfg.vocab_size))
    assert added[0]["content"] == "<|endoftext|>" and added[0]["id"] == cfg.bos_token_id == cfg.eos_token_id
    assert [a["content"] for a in added[26:28]] == ["<|pad|>", "<|image_row|>"] and added[26]["id"] == cfg.pad_token_id
    assert [a["content"] for a in added[28:]] == [f"<|reserved_{k}|>" for k in range(14)]
    assert (maps.student_to_qwen[:n].diff() > 0).all()                    # kept tokens in ascending Qwen id order


def test_round_trip(tok):
    """NFC-normalized text decodes back exactly, whatever the script: characters outside the kept set go through
    byte tokens."""
    for text in TEXTS:
        ids = tok.encode(text, add_special_tokens=False).ids
        assert tok.decode(ids, skip_special_tokens=False) == unicodedata.normalize("NFC", text), text
    ids = tok.encode("Привет", add_special_tokens=False).ids
    assert len(ids) > 1 and all(i < 140_333 for i in ids)                 # Cyrillic: no Cyrillic tokens, bytes


def test_merges_are_closed(spec_json):
    vocab = spec_json["model"]["vocab"]
    for m in spec_json["model"]["merges"]:
        a, b = m.split(" ") if isinstance(m, str) else m
        assert a in vocab and b in vocab and a + b in vocab, m


def test_document_start_is_added_once_at_the_front(tok):
    doc = Budgie2Config().bos_token_id
    assert tok.encode("hi").ids == [doc, *tok.encode("hi", add_special_tokens=False).ids]
    assert tok.encode("").ids == [doc]
    plain = [tok.encode(t, add_special_tokens=False).ids for t in ("one", " two")]
    assert tok.encode("one", " two").ids == [doc, *plain[0], *plain[1]]


def test_build_is_deterministic_and_files_are_current(tmp_path):
    """Rebuilding from the Qwen snapshot rewrites every committed tokenizer file byte for byte."""
    if not (QWEN_DIR / "tokenizer.json").exists():
        pytest.skip("Qwen3.5 snapshot not in the HF cache")
    build_tokenizer.build(QWEN_DIR, tmp_path)
    for f in sorted(tmp_path.iterdir()):
        assert f.read_bytes() == (TOK_DIR / f.name).read_bytes(), f"tokenizer/{f.name} is stale: rerun tools/build_tokenizer.py"


@needs_qwen
def test_every_token_maps_back_to_its_qwen_id(tok, spec_json, qwen, maps):
    qv = qwen.get_vocab(with_added_tokens=True)
    s2q = maps.student_to_qwen.numpy()
    for t, i in tok.get_vocab(with_added_tokens=True).items():
        assert s2q[i] == qv.get(t, -1), t                                 # Budgie-only tokens: -1
    assert (s2q < 0).sum() == 16
    cfg = json.loads((QWEN_DIR / "config.json").read_text())
    assert len(maps.qwen_to_student) == cfg["text_config"]["vocab_size"] == 248_320 > qwen.get_vocab_size()


@needs_qwen
def test_qwen_to_student(tok, qwen, maps):
    """Kept and added tokens map to themselves; a dropped token maps to a token whose bytes start its own (the first
    token of Budgie's spelling of it), which is what the full tokenizer emits first for it in almost every case."""
    q2s, s2q = maps.qwen_to_student.numpy(), maps.student_to_qwen.numpy()
    kept = s2q >= 0
    assert (q2s[s2q[kept]] == np.flatnonzero(kept)).all()
    assert (q2s[qwen.get_vocab_size():] == -1).all()                      # the LM head's padded rows
    student_tokens = {i: t for t, i in tok.get_vocab().items()}
    qwen_tokens = {i: t for t, i in qwen.get_vocab().items()}
    raw = build_tokenizer.token_bytes
    dropped = [q for q in range(len(qwen_tokens)) if q2s[q] >= 0 and s2q[q2s[q]] != q]
    assert len(dropped) == 248_044 - 140_333
    for q in dropped:
        assert raw(qwen_tokens[q]).startswith(raw(student_tokens[q2s[q]])), qwen_tokens[q]
    rng = np.random.default_rng(0)
    same = total = 0
    for q in rng.choice(dropped, 2000, replace=False):
        b = raw(qwen_tokens[q])
        try:
            text = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if unicodedata.normalize("NFC", text) != text:
            continue
        total += 1
        same += tok.encode(text, add_special_tokens=False).ids[0] == q2s[q]
    assert total > 1000 and same / total > 0.99, (same, total)


@needs_qwen
def test_student_tokenizes_like_qwen_on_kept_text(tok, qwen, maps):
    """On real English text and code (this repository's docs and sources) every line whose Qwen tokens are all kept
    is split exactly as Qwen splits it; the share of differing positions over all lines is reported. Lines that
    spell a Budgie-only token (`<|pad|>`, ...) are left out: Budgie reads it as one token, Qwen as text."""
    s2q = maps.student_to_qwen.numpy()
    kept_q = set(s2q[s2q >= 0].tolist())
    files = sorted(ROOT.glob("*.py")) + sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
    budgie_only = [t for t, i in tok.get_vocab(with_added_tokens=True).items() if s2q[i] < 0]
    lines = [line for f in files for line in f.read_text().splitlines(keepends=True)
             if line.strip() and not any(t in line for t in budgie_only)]
    differ = positions = kept_lines = 0
    for line in lines:
        q = qwen.encode(line, add_special_tokens=False).ids
        s = s2q[tok.encode(line, add_special_tokens=False).ids].tolist()
        positions += len(q)
        if set(q) <= kept_q:
            kept_lines += 1
            assert s == q, line
        else:
            differ += sum(a != b for a, b in zip(s, q)) + abs(len(s) - len(q))
    print(f"\n{kept_lines}/{len(lines)} lines all-kept; {100 * differ / positions:.3f}% of {positions} Qwen positions differ")
    assert kept_lines > 0.9 * len(lines) and differ / positions < 0.02


def random_teacher(n, cols, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, cols, generator=g, dtype=torch.float64) * 3


def brute_force(logits, q2s, vocab_size):
    """Probabilities moved one Qwen id at a time, in float64."""
    p = torch.softmax(logits, -1).numpy()
    q2s = q2s[:p.shape[1]]
    out = np.zeros((vocab_size, len(p)))
    np.add.at(out, q2s[q2s >= 0], p[:, q2s >= 0].T)
    out = out.T
    with np.errstate(divide="ignore"):                               # Budgie-only tokens: log 0 = -inf
        return np.log(out / out.sum(1, keepdims=True))


@pytest.mark.parametrize("cols", [248_320, 248_070])                # the LM head's width, or the tokenizer's
def test_map_teacher_logprobs_is_exact(maps, cols):
    logits = random_teacher(3, cols)
    got = maps.map_teacher_logprobs(logits)
    assert got.shape == (3, maps.vocab_size) and got.dtype == torch.float32
    assert torch.allclose(got.exp().sum(1), torch.ones(3, dtype=torch.float32), atol=1e-5)
    assert torch.isinf(got[:, maps.budgie_only]).all() and torch.isfinite(got[:, ~maps.budgie_only]).all()
    ref = brute_force(logits, maps.qwen_to_student.numpy(), maps.vocab_size)
    finite = np.isfinite(ref)
    assert (finite == torch.isfinite(got).numpy()).all()
    assert np.abs(got.numpy()[finite] - ref[finite]).max() < 1e-4
    # log-probabilities or logits give the same result
    assert torch.allclose(maps.map_teacher_logprobs(torch.log_softmax(logits, -1)), got, atol=1e-5)


def test_dropped_mass_goes_to_the_first_token_of_the_spelling(maps):
    """A teacher sure of one dropped token puts all of Budgie's mass on that token's receiver."""
    q2s = maps.qwen_to_student
    q = int(maps.dropped_q[1234])
    logits = torch.full((1, len(q2s)), -30.0)
    logits[0, q] = 30.0
    got = maps.map_teacher_logprobs(logits)
    assert int(got.argmax()) == int(q2s[q]) and float(got.max()) > -1e-6


def test_topk_student_agrees_with_the_dense_path(maps):
    logits = random_teacher(4, 248_320, seed=1).float()
    logits[:, maps.receivers_q[:20]] += 6                            # make receivers (which gain dropped mass) compete
    dense = maps.map_teacher_logprobs(logits)
    ids, logp, rest = maps.topk_student(logits, 50)
    assert ids.shape == logp.shape == (4, 50) and rest.shape == (4,)
    top = dense.topk(50, dim=1)
    assert torch.allclose(logp, top.values, atol=1e-5)
    assert torch.allclose(dense.gather(1, ids), logp, atol=1e-5)    # the ids carry those probabilities
    assert torch.allclose(torch.logaddexp(torch.logsumexp(logp, 1), rest), torch.zeros(4), atol=1e-5)


def test_teacher_input_ids(maps):
    cfg = Budgie2Config()
    ids = torch.tensor([[cfg.bos_token_id, 40, 1000, cfg.pad_token_id, cfg.vocab_size - 1]])
    qwen, ok = maps.teacher_input_ids(ids)
    assert ok.tolist() == [[True, True, True, False, False]]
    assert qwen[0, :3].tolist() == maps.student_to_qwen[ids[0, :3]].tolist()
    assert qwen[0, 0] == 248_044 and (qwen[0, 3:] == 248_044).all()     # Qwen's <|endoftext|> stands in


def test_vocab_order_is_a_permutation_of_the_vocabulary():
    """tokenizer/vocab_order.npy (tools/vocab_order.py) is what AdaptiveInput.set_vocab_order takes."""
    order = np.load(TOK_DIR / "vocab_order.npy")
    cfg = Budgie2Config()
    assert np.array_equal(np.sort(order), np.arange(cfg.vocab_size))
    summary = json.loads((TOK_DIR / "vocab_counts.json").read_text())
    assert summary["vocab_size"] == cfg.vocab_size
    assert order[0] != cfg.pad_token_id and cfg.bos_token_id in order[:cfg.adaptive_cutoffs[0]]   # documents start often
