"""Budgie 1 chats parsed back into messages, and rendered in Budgie 2's (Qwen3.5's) chat template.

Budgie 1's SFT data was rendered by its own template (/home/hugo/hsa-transformers/tokenizer/chat_template.jinja):

    <|system|>\\n{system}<|end|>\\n            with tools: "# Tools ..." JSON-call instructions and <tools> JSON lines
    <|user|>\\n{user}<|end|>\\n
    <|assistant|>\\n[<think>\\n{reasoning}\\n</think>\\n\\n]{content}[\\n<tool_call>\\n{"name": ..., "arguments": ...}\\n</tool_call>]<|end|>\\n
    <|user|>[\\n<tool_response>\\n{tool result}\\n</tool_response>]+<|end|>\\n

(the think block on the assistant turns after the last user message only). parse_budgie1 reads a document's text
(added tokens spelled out) back into messages, and render_budgie1 writes them again: a parse is used only if that
reproduces the text exactly, so nothing is silently misread. render_qwen then writes the messages as
tokenizer/chat_template.jinja (Qwen3.5's template) does, as pieces with a loss flag (encoding.py): the trained
assistant turns take loss from after "<|im_start|>assistant\\n" up to and with their <|im_end|>, as Budgie 1's took it
from after "<|assistant|>\\n" up to and with <|end|>. tests/test_data.py checks render_qwen against the jinja template.

Images (sample formats) are encoding/budgie1 IMAGE_CHAR inside content strings; render_qwen turns each into an
("image",) piece where Qwen's template writes <|vision_start|><|image_pad|><|vision_end|>.
"""

import json

from .budgie1 import IMAGE_CHAR

B1_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
                 "function signatures within <tools></tools> XML tags:\n<tools>")
B1_TOOLS_TAIL = ('\n</tools>\n\nFor each function call, return a json object with function name and arguments within '
                 '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": '
                 '<args-json-object>}\n</tool_call>')
QWEN_TOOLS_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
QWEN_TOOLS_TAIL = (
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required "
    "parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language "
    "BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal "
    "with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
_HEADERS = {"<|system|>": "system", "<|user|>": "user", "<|assistant|>": "assistant"}
_CALL_OPEN = '<tool_call>\n{"name": "'


def tojson(x):
    """The chat templates' `tojson` filter (transformers: json.dumps with ensure_ascii=False)."""
    return json.dumps(x, ensure_ascii=False)


def parse_budgie1(text):
    """A Budgie 1 chat document's text (no <bos> / <eos>) -> (messages, tools), or None if it is not one.

    messages: [{"role", "content", "reasoning" (str for a turn written with a think block, else None), "tool_calls"
    ([{"name", "arguments"}]), "span" (assistant turns: the [start, end) characters Budgie 1 took loss on, from after
    "<|assistant|>\\n" through "<|end|>")}]; tools: [dict] or None."""
    messages, tools, pos = [], None, 0
    while pos < len(text):
        header = next((h for h in _HEADERS if text.startswith(h, pos)), None)
        if header is None:
            return None
        end = text.find("<|end|>", pos + len(header))
        if end < 0:
            return None
        body = text[pos + len(header):end]
        nxt = end + len("<|end|>")
        if nxt < len(text):
            if text[nxt] != "\n":
                return None
            nxt += 1
        role = _HEADERS[header]
        if role == "system":
            if not body.startswith("\n"):
                return None
            inner = body[1:]
            at = inner.find(B1_TOOLS_HEAD)
            if not messages and tools is None and at >= 0 and inner.endswith(B1_TOOLS_TAIL):
                if at:                                       # a system prompt before the tools
                    if not inner[:at].endswith("\n\n"):
                        return None
                    messages.append({"role": "system", "content": inner[:at - 2]})
                lines = inner[at + len(B1_TOOLS_HEAD):len(inner) - len(B1_TOOLS_TAIL)]
                if lines and not lines.startswith("\n"):
                    return None
                try:
                    tools = [json.loads(line) for line in lines[1:].split("\n")] if lines else []
                except ValueError:
                    return None
            else:
                messages.append({"role": "system", "content": inner})
        elif role == "user" and body.startswith("\n<tool_response>\n"):
            rest = body
            while rest:
                if not rest.startswith("\n<tool_response>\n"):
                    return None
                rest = rest[len("\n<tool_response>\n"):]
                close = rest.find("\n</tool_response>")
                while close >= 0 and not (close + 17 == len(rest) or rest.startswith("\n<tool_response>\n", close + 17)):
                    close = rest.find("\n</tool_response>", close + 1)
                if close < 0:
                    return None
                messages.append({"role": "tool", "content": rest[:close]})
                rest = rest[close + 17:]
        elif role == "user":
            if not body.startswith("\n"):
                return None
            messages.append({"role": "user", "content": body[1:]})
        else:
            if not body.startswith("\n"):
                return None
            inner, reasoning = body[1:], None
            if inner.startswith("<think>\n"):
                close = inner.find("\n</think>\n\n")
                if close < 0:
                    return None
                reasoning, inner = inner[len("<think>\n"):close], inner[close + len("\n</think>\n\n"):]
            calls = []
            while inner.endswith("}\n</tool_call>"):
                at = inner.rfind(_CALL_OPEN)
                if at < 0:
                    break
                try:
                    call = json.loads(inner[at + len("<tool_call>\n"):-len("\n</tool_call>")])
                except ValueError:
                    break
                if not isinstance(call, dict) or list(call) != ["name", "arguments"] or not isinstance(call["name"], str):
                    break
                calls.insert(0, call)
                inner = inner[:at]
                if inner.endswith("\n"):
                    inner = inner[:-1]
            messages.append({"role": "assistant", "content": inner, "reasoning": reasoning, "tool_calls": calls,
                             "span": (pos + len(header) + 1, end + len("<|end|>"))})
        pos = nxt
    return (messages, tools) if messages else None


def render_budgie1(messages, tools):
    """The text Budgie 1's chat template gives for parse_budgie1's output (without <bos>), to check a parse."""
    out = []
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    if tools is not None:
        out.append("<|system|>\n")
        if messages and messages[0]["role"] == "system":
            out.append(messages[0]["content"] + "\n\n")
        out.append(B1_TOOLS_HEAD + "".join("\n" + tojson(t) for t in tools) + B1_TOOLS_TAIL + "<|end|>\n")
    for i, m in enumerate(messages):
        role, content = m["role"], m["content"]
        if role == "system":
            if not (i == 0 and tools is not None):
                out.append("<|system|>\n" + content + "<|end|>\n")
        elif role == "user":
            out.append("<|user|>\n" + content + "<|end|>\n")
        elif role == "assistant":
            reasoning = m.get("reasoning") or ""
            if not reasoning and "</think>" in content:
                reasoning = content.split("</think>")[0].split("<think>")[-1].strip("\n")
                content = content.split("</think>")[-1].lstrip("\n")
            out.append("<|assistant|>\n")
            if i > last_user:
                out.append("<think>\n" + reasoning.strip("\n") + "\n</think>\n\n")
            out.append(content.lstrip("\n"))
            for k, call in enumerate(m.get("tool_calls") or []):
                if content or k:
                    out.append("\n")
                args = call["arguments"]
                out.append('<tool_call>\n{"name": "' + call["name"] + '", "arguments": '
                           + (args if isinstance(args, str) else tojson(args)) + "}\n</tool_call>")
            out.append("<|end|>\n")
        else:
            if i == 0 or messages[i - 1]["role"] != "tool":
                out.append("<|user|>")
            out.append("\n<tool_response>\n" + content + "\n</tool_response>")
            if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                out.append("<|end|>\n")
    return "".join(out)


def _param(value):
    """A tool-call argument as Qwen3.5's template writes it: JSON for objects and lists, str() of anything else."""
    if isinstance(value, (dict, list)):
        return tojson(value)
    return str(value)


def renderable_qwen(messages, tools):
    """Whether render_qwen can write these messages as Qwen's template would (it raises on the rest)."""
    if any(m["role"] == "system" for m in messages[1:]):
        return False
    if any(IMAGE_CHAR in m["content"] for m in messages if m["role"] == "system"):
        return False
    for m in messages:
        for call in m.get("tool_calls") or []:
            if not isinstance(call.get("arguments"), dict):
                return False
    lone = [m for m in messages if m["role"] == "user"
            and not (m["content"].strip().startswith("<tool_response>") and m["content"].strip().endswith("</tool_response>"))]
    return bool(lone)


def render_qwen(messages, tools, trained, ids):
    """Messages as Qwen3.5's chat template writes them (tokenizer/chat_template.jinja, without the leading
    <|endoftext|>), as encoding pieces. trained: indices of the assistant messages that take loss. ids: the encoder's
    {token: id}. Call renderable_qwen first."""
    start, end = ids["<|im_start|>"], ids["<|im_end|>"]
    out = []

    def text(s, m=0):
        parts = s.split(IMAGE_CHAR)
        for k, part in enumerate(parts):
            if k:
                out.append(("image",))
            if part:
                out.append(("text", part, m))

    sys_content = messages[0]["content"].strip() if messages and messages[0]["role"] == "system" else None
    if tools:
        out.append(("id", start, 0))
        text("system\n" + QWEN_TOOLS_HEAD + "".join("\n" + tojson(t) for t in tools) + QWEN_TOOLS_TAIL
             + ("\n\n" + sys_content if sys_content else ""))
        out += [("id", end, 0), ("text", "\n", 0)]
    elif sys_content is not None:
        out.append(("id", start, 0))
        text("system\n" + sys_content)
        out += [("id", end, 0), ("text", "\n", 0)]
    last_query = len(messages) - 1
    for i in range(len(messages) - 1, -1, -1):
        c = messages[i]["content"].strip()
        if messages[i]["role"] == "user" and not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
            last_query = i
            break
    for i, m in enumerate(messages):
        role, content = m["role"], m["content"].strip()
        if role == "user":
            out.append(("id", start, 0))
            text("user\n" + content)
            out += [("id", end, 0), ("text", "\n", 0)]
        elif role == "assistant":
            t = 1 if i in trained else 0
            reasoning = m.get("reasoning")
            if not isinstance(reasoning, str):
                reasoning = ""
                if "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
            reasoning = reasoning.strip()
            out.append(("id", start, 0))
            text("assistant\n")
            if i > last_query:
                text("<think>\n" + reasoning + "\n</think>\n\n" + content, t)
            else:
                text(content, t)
            for k, call in enumerate(m.get("tool_calls") or []):
                lead = ("\n\n" if content.strip() else "") if k == 0 else "\n"
                text(lead + "<tool_call>\n<function=" + call["name"] + ">\n"
                     + "".join("<parameter=" + name + ">\n" + _param(v) + "\n</parameter>\n"
                               for name, v in call["arguments"].items())
                     + "</function>\n</tool_call>", t)
            out += [("id", end, t), ("text", "\n", 0)]
        elif role == "tool":
            if i > 0 and messages[i - 1]["role"] != "tool":
                out.append(("id", start, 0))
                text("user")
            text("\n<tool_response>\n" + content + "\n</tool_response>")
            if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                out += [("id", end, 0), ("text", "\n", 0)]
    return out
