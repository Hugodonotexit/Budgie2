"""The files that make this directory a loadable Hugging Face model repo: config.json, generation_config.json, tokenizer/."""

import json
import pathlib

import pytest
from transformers import AutoTokenizer, GenerationConfig

from budgie2 import DEFAULT_VISION_CONFIG, Budgie2Config

ROOT = pathlib.Path(__file__).resolve().parents[1]
QWEN_DIR = pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
THINK = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
QWEN_ADDED = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
              "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
              "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
              "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
              "<think>", "</think>"]
BUDGIE_ONLY = ["<|pad|>", "<|image_row|>"] + [f"<|reserved_{k}|>" for k in range(14)]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "w",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
CONVERSATIONS = [
    [{"role": "user", "content": "hi"}],
    [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
     {"role": "user", "content": "again"}],
    [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "reasoning_content": "old"},
     {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2", "reasoning_content": "new"}],
    [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>\nthoughts\n</think>\n\nanswer"}],
    [{"role": "user", "content": "Weather?"},
     {"role": "assistant", "content": "", "tool_calls": [
         {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
         {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]},
     {"role": "tool", "content": "18C"}, {"role": "tool", "content": "20C"}],
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]}],
]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(ROOT / "tokenizer")


def test_config_json_loads_and_points_at_files_in_this_repo():
    cfg = Budgie2Config.from_pretrained(ROOT)
    assert cfg.model_type == "budgie2" and cfg.num_hidden_layers == len(cfg.layer_pattern) * cfg.num_blocks
    for target in json.loads((ROOT / "config.json").read_text())["auto_map"].values():
        assert (ROOT / (target.split(".")[0] + ".py")).exists(), target


def test_config_json_is_the_default_config():
    """config.json is Budgie2Config() written out (regenerate it with Budgie2Config().to_json_file after changing a
    default); the layer structure itself is checked in test_model.test_default_config."""
    on_disk = json.loads((ROOT / "config.json").read_text())
    fresh = Budgie2Config().to_dict()
    for key in ("block_pattern", "mixer_types", "kv_share", "hidden_size", "num_blocks", "intermediate_size",
                "engram_layers", "kda_state_dtype", "vocab_size", "adaptive_cutoffs", "pad_token_id", "bos_token_id",
                "eos_token_id"):
        assert json.loads(json.dumps(fresh[key])) == on_disk[key], f"config.json is stale ({key}): regenerate it"


def test_generation_config_stops_on_end_of_turn_and_document_start(tok):
    gen = GenerationConfig.from_pretrained(ROOT)
    assert gen.eos_token_id == tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    assert (gen.bos_token_id, gen.pad_token_id) == (tok.bos_token_id, tok.pad_token_id)


def test_tokenizer_matches_the_config(tok):
    cfg = Budgie2Config.from_pretrained(ROOT)
    assert len(tok) == cfg.vocab_size
    assert (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id) == (cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id)
    assert tok.bos_token == tok.eos_token == "<|endoftext|>" and tok.pad_token == "<|pad|>"
    v = DEFAULT_VISION_CONFIG
    assert tok.convert_tokens_to_ids(["<|image_pad|>", "<|vision_start|>", "<|vision_end|>", "<|image_row|>"]) == \
        [v["image_token_id"], v["image_start_id"], v["image_end_id"], v["image_row_id"]]


def test_added_tokens_are_single_ids_after_the_vocabulary(tok):
    """Qwen's 26 added tokens in Qwen order, then Budgie's 16, at the end of the id range."""
    names = QWEN_ADDED + BUDGIE_ONLY
    ids = tok.convert_tokens_to_ids(names)
    assert ids == list(range(len(tok) - len(names), len(tok)))
    for name, i in zip(names, ids):
        assert tok.encode(name, add_special_tokens=False) == [i], name


def test_think_and_tool_tokens_survive_decoding(tok):
    text = "".join(THINK + ["<|fim_prefix|>", "<|file_sep|>"])
    encoded = tok.encode(text, add_special_tokens=False)
    assert len(encoded) == len(THINK) + 2
    assert tok.decode(encoded, skip_special_tokens=True) == text  # generation parsing needs them kept
    assert tok.decode(tok.encode("<|im_start|>x<|im_end|>", add_special_tokens=False), skip_special_tokens=True) == "x"


def test_plain_tokenization_is_document_start_then_text(tok):
    doc = tok.bos_token_id
    for text in ("hi", "a longer sentence, with punctuation.", ""):
        ids = tok(text)["input_ids"]
        assert ids == [doc, *tok(text, add_special_tokens=False)["input_ids"]] and doc not in ids[1:]
    pair = tok("a", "b")["input_ids"]
    assert pair[0] == doc and doc not in pair[1:]
    assert all(b[0] == doc and doc not in b[1:] for b in tok(["x", "yz"])["input_ids"])
    assert tok("hi<|endoftext|>there")["input_ids"].count(doc) == 2   # written in the text it is still one token


def test_model_max_length_matches_the_config(tok):
    assert tok.model_max_length == Budgie2Config.from_pretrained(ROOT).max_position_embeddings == 524288
    assert len(tok("word " * 3000)["input_ids"]) > 1024


def test_chat_template_is_qwens_with_a_leading_document_start(tok):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
            {"role": "user", "content": "again"}]
    got = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert got == ("<|endoftext|><|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
                   "yo<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    think = tok.apply_chat_template(msgs[1:2], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert think == "<|endoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"


@pytest.mark.skipif(not (QWEN_DIR / "tokenizer.json").exists(), reason="Qwen3.5 snapshot not in the HF cache")
def test_chat_template_renders_exactly_what_qwens_does(tok):
    """For conversations with system prompts, reasoning, tools, tool calls and responses, and images: <|endoftext|>
    followed by Qwen3.5's own rendering, so SFT text is what a Qwen teacher saw."""
    qwen = AutoTokenizer.from_pretrained(QWEN_DIR)
    for conv in CONVERSATIONS:
        for kw in (dict(), dict(add_generation_prompt=True), dict(add_generation_prompt=True, enable_thinking=True),
                   dict(tools=TOOLS)):
            if conv[-1]["role"] == "assistant" and kw.get("add_generation_prompt"):
                continue
            ours = tok.apply_chat_template(conv, tokenize=False, **kw)
            assert ours == "<|endoftext|>" + qwen.apply_chat_template(conv, tokenize=False, **kw), (conv, kw)


def test_chat_template_tokenized_has_one_document_start(tok):
    for conv in CONVERSATIONS:
        for kw in (dict(), dict(tools=TOOLS)):
            text = tok.apply_chat_template(conv, tokenize=False, **kw)
            enc = tok.apply_chat_template(conv, tokenize=True, **kw)
            got = enc["input_ids"] if hasattr(enc, "keys") else enc
            assert got == tok.encode(text, add_special_tokens=False)     # tokenized without specials: no post-processor
            assert got[0] == tok.bos_token_id and got.count(tok.bos_token_id) == 1


def test_tool_calls_use_qwens_xml_format(tok):
    out = tok.apply_chat_template(CONVERSATIONS[4], tools=TOOLS, tokenize=False, add_generation_prompt=True)
    assert out.startswith("<|endoftext|><|im_start|>system\n# Tools") and '"name": "get_weather"' in out
    assert "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>" in out
    assert out.endswith("<|im_start|>user\n<tool_response>\n18C\n</tool_response>\n<tool_response>\n20C\n</tool_response>"
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_size_report_of_the_default_config():
    """tools/count_params.py on Budgie2Config(): 2.23B parameters (2.20B before the 140k-token Qwen3.5 vocabulary; the
    adaptive embedding + head went from 36M to 68.5M), 5,620 cache bytes per token at long range (MQA with 4 KV heads
    since 2026-12-06; 1,780 with one), 2.7-2.9 GiB of cache for one 512k-token sequence."""
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("count_params", ROOT / "tools" / "count_params.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    cfg = Budgie2Config()
    with torch.device("meta"):
        model = cp.Budgie2ForCausalLM(cfg)
    total = sum(p.numel() for p in model.parameters())
    assert 2.225e9 < total < 2.24e9, total
    assert round(cp.long_range_bytes(cfg)) == 5620      # MQA keeps (131,072 - 1) * 4 tokens: 4 short of 512k
    grow, fixed = cp.cache_bytes(cfg, 1 << 19)
    assert 2.7 < (grow + fixed) / 2**30 < 2.9


def test_structure_diagram_is_fresh(tmp_path):
    """docs/structure.svg is what docs/make_structure_diagram.py draws from config.json (re-run it after a change)."""
    import subprocess
    import sys
    before = (ROOT / "docs" / "structure.svg").read_text()
    subprocess.run([sys.executable, str(ROOT / "docs" / "make_structure_diagram.py")], check=True, capture_output=True)
    after = (ROOT / "docs" / "structure.svg").read_text()
    assert after == before, "docs/structure.svg was stale (it has now been redrawn: commit it)"
