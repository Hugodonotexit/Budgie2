# Tokenizer and chat format

`tokenizer/` is **Qwen3.5's byte-level BPE tokenizer, trimmed to English**: 140,375 tokens. It was chosen
(2026-12-06) so that a Qwen3.5 teacher can be distilled into Budgie 2 during early pretraining with soft labels over
the same tokens, and so that SFT text is exactly what a Qwen teacher saw. `tools/build_tokenizer.py` builds every file
in `tokenizer/` from the Qwen3.5-0.8B snapshot; it is deterministic, and `tests/test_tokenizer.py` checks that the
committed files are what it writes.

## What was kept

Qwen's 248,044 normal tokens are mostly non-Latin scripts the training data never contains. A token is kept if it is

* one of the 256 single-byte tokens, so every text still encodes (anything else goes through bytes), or
* valid UTF-8 whose characters are all below U+0250 (ASCII, Latin-1, Latin Extended-A/B) or in U+2000..U+206F
  (typographic punctuation: dashes, curly quotes, ellipsis, zero-width spaces),

and the set is closed under merge ancestry: both parts of the merge that makes a kept token are kept too (this adds 6
partial-UTF-8 tokens: `b" \xc3"`, `b" \xc2"`, `b" \xc4"`, `b" \xc5"`, `b"\xe2\x80"`, `b" \xe2\x80"`). That gives
**140,333 normal tokens** (of 248,044) and 140,042 of Qwen's 247,587 merges; every merge that makes a dropped token is
deleted. Qwen's NFC normalizer, pre-tokenizer regex and ByteLevel decoder are unchanged.

So on text made only of kept tokens the trimmed tokenizer splits exactly as Qwen does, and any text round-trips
(after NFC normalization; non-Latin scripts become byte tokens, decoded back exactly). Measured on documents of Budgie
1's corpus (fineweb_edu, finephrase, code_l3, wiki): every document whose Qwen tokens are all kept (78-95% of them) is
tokenized identically, and 0.04-0.11% of all Qwen token positions differ.

## Ids and special tokens

| ids | tokens |
|---|---|
| 0 - 140,332 | the kept Qwen tokens, in ascending Qwen id order |
| 140,333 - 140,358 | Qwen's 26 added tokens, in Qwen order |
| 140,359 - 140,374 | Budgie-only: `<|pad|>`, `<|image_row|>`, `<|reserved_0|>` ... `<|reserved_13|>` |

| id | token | role |
|---|---|---|
| 140333 | `<\|endoftext\|>` | **document start** = `bos_token_id` = `eos_token_id`; written by `tok(text)` and the chat template; KDA's state resets here |
| 140334 | `<\|im_start\|>` | opens a chat turn (`<\|im_start\|>role\n`) |
| 140335 | `<\|im_end\|>` | ends a chat turn; `generation_config.json` stops on it (and on `<\|endoftext\|>`) |
| 140336 - 140341 | `<\|object_ref_start\|>` `<\|object_ref_end\|>` `<\|box_start\|>` `<\|box_end\|>` `<\|quad_start\|>` `<\|quad_end\|>` | Qwen's grounding tokens, unused |
| 140342 | `<\|vision_start\|>` | `image_start_id`: opens an image span |
| 140343 | `<\|vision_end\|>` | `image_end_id`: closes an image span |
| 140344 | `<\|vision_pad\|>` | unused |
| 140345 | `<\|image_pad\|>` | `image_token_id`: one per image token, replaced by the projected image features |
| 140346 | `<\|video_pad\|>` | unused (no video input) |
| 140347, 140348 | `<tool_call>` `</tool_call>` | a tool call (not flagged special: decoded text keeps them) |
| 140349 - 140352 | `<\|fim_prefix\|>` `<\|fim_middle\|>` `<\|fim_suffix\|>` `<\|fim_pad\|>` | fill-in-the-middle (not special) |
| 140353, 140354 | `<\|repo_name\|>` `<\|file_sep\|>` | repository name and file separator in repository-level code (not special) |
| 140355, 140356 | `<tool_response>` `</tool_response>` | a tool result (not special) |
| 140357, 140358 | `<think>` `</think>` | the reasoning block (not special) |
| 140359 | `<\|pad\|>` | `pad_token_id`; also Engram's "no history" id before a document's first tokens |
| 140360 | `<\|image_row\|>` | `image_row_id`: ends each row of `<\|image_pad\|>` tokens |
| 140361 - 140374 | `<\|reserved_0\|>` ... `<\|reserved_13\|>` | spares |

Tokens flagged special are dropped by `decode(..., skip_special_tokens=True)`; the think, tool, FIM and repository
tokens are not flagged (as in Qwen), so decoded text keeps them and reasoning and tool calls can be parsed from it.

## Documents

* **`tok(text)` returns `<|endoftext|> text`** and nothing after it (for a pair, `tok(a, b)` is
  `<|endoftext|> a b`). So a prompt can be continued as it is, and benchmark harnesses that tokenize with special
  tokens on (lm-evaluation-harness with `add_bos_token=True`) give every context its document start.
* **A training document is `<|endoftext|> text`**, and the next document's `<|endoftext|>` ends it: Qwen's own
  pretraining convention, so predicting `<|endoftext|>` after a document is predicting its end. There is no separate
  end token. `<|endoftext|>` written inside a text is still that one token.
* The model treats every `<|endoftext|>` as a document start (`bos_token_id`): KDA's state restarts there.
* `model_max_length` is 524288, the configuration's `max_position_embeddings`.

## Chat template

`chat_template.jinja` is **Qwen3.5's own template with `<|endoftext|>` written first** (one conversation = one
document). Everything else renders exactly as Qwen3.5 renders it, which `tests/test_repo.py` checks against Qwen's
tokenizer for system prompts, reasoning, tools, tool calls and responses, and images:

```
<|endoftext|><|im_start|>system
You are helpful.<|im_end|>
<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
<think>

</think>

Hi!<|im_end|>
```

`apply_chat_template` tokenizes without adding specials, so the post-processor does not add a second
`<|endoftext|>`.

### Thinking

As in Qwen3.5: the generation prompt is `<|im_start|>assistant\n<think>\n\n</think>\n\n` (an empty, closed reasoning
block) unless `enable_thinking=True`, which ends it with `<think>\n` so the model writes its reasoning, closes it with
`</think>` and answers. Assistant turns after the last user message are rendered as
`<think>\n{reasoning}\n</think>\n\n{answer}` (from `reasoning_content`, or a `<think>...</think>` block inside
`content`); earlier turns lose their reasoning.

### Tools

With `tools=[...]` (JSON-schema function definitions) the system message starts with a `# Tools` section listing
them inside `<tools></tools>` and Qwen3.5's call format. Calls are XML inside `<tool_call>`:

```
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

Results come back as `tool` messages; consecutive ones share one user turn
(`<|im_start|>user\n<tool_response>\n18C\n</tool_response>\n<tool_response>\n20C\n</tool_response><|im_end|>`).

### Images

An `{"type": "image"}` content part renders as Qwen's `<|vision_start|><|image_pad|><|vision_end|>`
(`processing_budgie2.IMAGE_PLACEHOLDER`). `Budgie2Processor` expands the single `<|image_pad|>` to the image's grid:
`<|vision_start|>`, then each row of `<|image_pad|>` tokens followed by `<|image_row|>`, then `<|vision_end|>` (start
and end appear once).

## Distillation maps

The build also writes two int32 maps, which `vocab_map.py` loads (`load_maps()`):

* `student_to_qwen.npy` [140,375]: the Qwen id of each Budgie token; -1 for the 16 Budgie-only tokens.
* `qwen_to_student.npy` [248,320]: one entry per row of Qwen3.5's LM head, which is wider than its tokenizer
  (248,320 rows, 248,070 tokens). A kept or added token maps to itself; a **dropped** token maps to the first token
  Budgie's BPE makes of that token's bytes; the 250 padded rows map to -1.

`VocabMaps.map_teacher_logprobs(teacher_logits)` turns a teacher distribution over Qwen's ids into one over Budgie's:
each dropped token's probability is added to its receiver (the probability that the next token starts with those
bytes), the padded rows are dropped and the result renormalized, so it is an exact next-token distribution over
Budgie's vocabulary (Budgie-only tokens get -inf). The 107,711 dropped tokens all land on 308 receivers, which makes
`topk_student(teacher_logits, k)` cheap: it returns the top-k Budgie ids, their log-probabilities and the log of the
remaining mass without building a [N, 140,375] tensor. `teacher_input_ids(input_ids)` maps Budgie ids to the Qwen ids
the teacher reads, with a mask that is False at Budgie-only tokens (padding, image rows), where the teacher's
prediction must not be used.

## Frequency order

The adaptive embedding and softmax rank tokens by frequency (`AdaptiveInput.rank_of`). `tools/vocab_order.py`
samples ~200M tokens of Budgie 1's corpus (every category of `budgie_mix`, in proportion to its size), decodes them
with Budgie 1's tokenizer, re-encodes them with this one and writes `vocab_order.npy` (token ids, most frequent
first) and `vocab_counts.json` (the counts summary). A new model gets the order with
`model.model.embed.set_vocab_order(np.load("tokenizer/vocab_order.npy"))`, which the trainer does when it starts from
scratch; it is then saved in every checkpoint's `rank_of` buffer.

On the sample (203.96M Budgie 1 tokens, all 65 categories, seed 0) the default clusters (`adaptive_cutoffs`
12,288 / 24,576 / 53,248, chosen for a 90 : 5 : 4 : 1 split) hold **90.01% / 5.15% / 3.87% / 0.96%** of tokens (the first
default, 20,480 / 49,152 / 98,304, held 93.93% / 4.84% / 1.21% / 0.02%); the top 16k ranks hold 92.3%, the top
24k 95.2%, the top 64k 99.6%. 22,917 tokens never appeared (they sort last, by id).

Compression against Budgie 1's 42k tokenizer, stored tokens per document (Budgie 1: `<bos> text <eos>`; Budgie 2:
`<|endoftext|> text`): **0.987x overall** (201.4M vs 204.0M), e.g. finephrase 0.980, fineweb_edu 0.986, web_hq 0.967,
books 0.981, wiki 1.027, finemath 1.037, pes2o 1.025, code_l2 0.880, code_l3 0.971, code_fim 0.953, sft 0.999 (all
categories in `vocab_counts.json`). Qwen's tokenizer is better on code and web text, Budgie 1's (trained on this
data) slightly better on encyclopedic and math text.

## Rebuilding

```bash
python tools/build_tokenizer.py      # tokenizer.json, configs, chat template, student_to_qwen.npy, qwen_to_student.npy
python tools/vocab_order.py          # vocab_order.npy, vocab_counts.json (reads ~200M tokens of /home/hugo/dolma_data)
```

The ids of the specials are fixed in `configuration_budgie2.py` (`VOCAB_SIZE`, `DOC_START_ID`, `PAD_ID`,
`DEFAULT_VISION_CONFIG`); rebuild `config.json` with `Budgie2Config().to_json_file("config.json")` if they change.
