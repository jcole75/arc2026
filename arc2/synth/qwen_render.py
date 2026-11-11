"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: Render a multi-turn Qwen3.8 conversation (system, user, assistant turns with tool calls, tool
    replies) to the raw prompt text the model's own chat_template.jinja would produce, so the solver can
    call the plain /v1/completions endpoint and keep full control of thinking: cap it, and close it by
    hand when the cap is hit (the w4-vote notebook's budget forcing). Also parses the model's tool call
    back out of the generated text. test_synth.py checks the renderer against the real template file.
    Defaults follow the template: tools and reasoning effort go in the system turn; earlier thinking is
    dropped from history when keep_thinking is False (the template's preserve_thinking=false).
SRP/DRY check: Pass - prompt text and parsing only; no network, no execution.
"""
from __future__ import annotations

import json
import re

EFFORT_TEXT = {
    "xhigh": ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
              "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
              "clarity in the final answer."),
    "medium": "",
    "low": ("Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
            "conclusion without unnecessary elaboration."),
}

TOOL_FORMAT_TEXT = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in "
    "natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer "
    "the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>")


def _tojson(obj) -> str:
    # transformers overrides Jinja's tojson (which sorts keys and escapes HTML): plain json.dumps with
    # ensure_ascii off. vLLM renders chat templates through transformers, so this is what Qwen saw.
    return json.dumps(obj, ensure_ascii=False)


def render(system: str, messages: list[dict], tools: list | None = None, effort: str = "xhigh",
           keep_thinking: bool = False, generation: bool = True) -> str:
    """messages: [{"role": "user"|"assistant"|"tool", "content": str, "reasoning": str (assistant),
    "tool_calls": [{"name": str, "arguments": {..}}] (assistant)}]. Returns the raw prompt."""
    effort_text = EFFORT_TEXT[effort if effort != "high" else "xhigh"]
    out = []
    if tools:
        s = "<|im_start|>system\n" + (effort_text + "\n\n" if effort_text else "")
        s += "# Tools\n\nYou have access to the following functions:\n\n<tools>"
        for t in tools:
            s += "\n" + _tojson(t)
        s += "\n</tools>" + TOOL_FORMAT_TEXT
        if system.strip():
            s += "\n\n" + system.strip()
        out.append(s + "<|im_end|>\n")
    elif system.strip():
        out.append("<|im_start|>system\n" + (effort_text + "\n\n" if effort_text else "") + system.strip()
                   + "<|im_end|>\n")
    elif effort_text:
        out.append("<|im_start|>system\n" + effort_text + "<|im_end|>\n")
    # The last "real" user query: tool replies (rendered as user turns) do not count.
    last_query = len(messages) - 1
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m["role"] == "user":
            c = m["content"].strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_query = i
                break
    for i, m in enumerate(messages):
        role, content = m["role"], (m.get("content") or "").strip()
        if role == "user":
            out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            reasoning = (m.get("reasoning") or "").strip()
            if keep_thinking or i > last_query:
                s = f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}"
            else:
                s = f"<|im_start|>assistant\n{content}"
            for j, tc in enumerate(m.get("tool_calls") or []):
                if j == 0:
                    s += ("\n\n" if content else "") + f"<tool_call>\n<function={tc['name']}>\n"
                else:
                    s += f"\n<tool_call>\n<function={tc['name']}>\n"
                for k, v in tc["arguments"].items():
                    v = v if isinstance(v, str) else _tojson(v)
                    s += f"<parameter={k}>\n{v}\n</parameter>\n"
                s += "</function>\n</tool_call>"
            out.append(s + "<|im_end|>\n")
        elif role == "tool":
            prev = messages[i - 1]["role"] if i > 0 else None
            nxt = messages[i + 1]["role"] if i + 1 < len(messages) else None
            s = "<|im_start|>user" if prev != "tool" else ""
            s += f"\n<tool_response>\n{content}\n</tool_response>"
            if nxt != "tool":
                s += "<|im_end|>\n"
            out.append(s)
        else:
            raise ValueError(f"unexpected role {role}")
    if generation:
        out.append("<|im_start|>assistant\n<think>\n")
    return "".join(out)


_TOOL_RE = re.compile(r"<tool_call>\s*<function=([\w\-\.]+)>\s*(.*?)</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([\w\-\.]+)>\n?(.*?)\n?</parameter>", re.S)
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def split_thinking(text: str) -> tuple[str, str, bool]:
    """Generated text after the '<think>\\n' prefix -> (reasoning, visible answer, closed?)."""
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        r, a = text.split("</think>", 1)
        return r.strip(), a.strip(), True
    return text.strip(), "", False


def parse_code(answer: str) -> tuple[str | None, list]:
    """Return (code, tool_calls) from the visible answer. The code parameter may carry markdown fences
    (NVIDIA's tool schema asks for them); a bare ```python block or a def transform also counts."""
    calls = []
    for name, body in _TOOL_RE.findall(answer or ""):
        args = {k: v for k, v in _PARAM_RE.findall(body)}
        calls.append({"name": name, "arguments": args})
    code = None
    for c in calls:
        if "code" in c["arguments"]:
            code = c["arguments"]["code"]
    if code is None and "<tool_call>" in (answer or "") and "<parameter=code>" in answer:
        # An unterminated call (cut off by the token cap): take what is there.
        code = answer.split("<parameter=code>", 1)[1].split("</parameter>", 1)[0]
    if code is None:
        blocks = _FENCE_RE.findall(answer or "")
        if blocks:
            code = blocks[-1]
    if code is not None:
        fenced = _FENCE_RE.findall(code)
        if fenced:
            code = fenced[-1]
        code = code.strip("\n")
    if code is None and answer and "def transform" in answer:
        code = answer[answer.index("def transform"):]
    if code is not None and "def transform" not in code:
        code = None
    return code, calls
