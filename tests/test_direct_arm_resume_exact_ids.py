"""Resumes continue from the exact generated token ids (vLLM return_token_ids) and record the prefix-cache hit
(usage.prompt_tokens_details.cached_tokens) — the 10-27 0dy fix: re-tokenised text differs at BPE merge seams, and one
mismatched block drops every cached block after it. Uses the finish-mode mock from test_direct_arm_finish."""
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_direct_arm_finish import PROMPT_TOKENS, run, which  # noqa: E402

BASE = ["--adaptive-cap", "65536", "--tail-pass", "--tail-resume", "--tail-priority", "finish", "--tail-max-tries", "1",
        "--tail-force-tokens", "0"]
GEN_IDS = list(range(1000, 1000 + 10000))  # the capped first pass of task a: 10,000 generated tokens


def sse_ids(steps, tokens_per_step, grid, finish="stop"):
    """A streamed chat answer whose chunks carry token_ids (choice level, as vLLM sends them)."""
    lines, per = [], tokens_per_step
    for k in range(1, steps + 1):
        lines.append({"choices": [{"delta": {"reasoning": "think "}, "finish_reason": None,
                                   "token_ids": GEN_IDS[(k - 1) * per:k * per]}],
                      "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": k * per}})
    lines.append({"choices": [{"delta": {"content": json.dumps(grid) if grid else "no grid"}, "finish_reason": finish,
                               "token_ids": []}],
                  "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": steps * per}})
    return io.BytesIO(b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in lines) + b"data: [DONE]\n\n")


def chat(body, n):
    assert body.get("return_token_ids") is True, "first-pass requests ask vLLM for the generated ids"
    return sse_ids(10, 1000, None, "length") if which(body) == "a" else sse_ids(2, 1000, [[7]])


def make_completions(calls):
    def completions(body):
        calls.append(body)
        return {"choices": [{"text": " more\n</think>\n\n[[9]]<|im_end|>", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 3000,
                          "prompt_tokens_details": {"cached_tokens": len(body["prompt"]) - 16}}}
    return completions


def test_resume_uses_the_exact_generated_ids_and_records_the_cache_hit(tmp_path, monkeypatch):
    calls = []
    seen, sub, recs = run(tmp_path, monkeypatch, BASE, chat, make_completions(calls), tasks=("a", "b"))
    assert len(calls) == 1
    assert calls[0]["prompt"][PROMPT_TOKENS:] == GEN_IDS, "the resume prompt is chat prompt ids + the exact generated ids"
    resumed = [r for r in recs if r.get("tail") and r.get("resumed") and r["task"] == "a"]
    assert len(resumed) == 1 and resumed[0]["resume_exact_ids"] is True
    assert resumed[0]["cached_tokens"] == PROMPT_TOKENS + len(GEN_IDS) - 16
    assert resumed[0]["resume_prompt_tokens"] == PROMPT_TOKENS + len(GEN_IDS)
    assert sub["a"][0]["attempt_1"] == [[9]]


def test_opt_out_falls_back_to_retokenised_text(tmp_path, monkeypatch):
    calls = []

    def chat_plain(body, n):
        assert "return_token_ids" not in body
        return sse_ids(10, 1000, None, "length") if which(body) == "a" else sse_ids(2, 1000, [[7]])

    seen, sub, recs = run(tmp_path, monkeypatch, BASE + ["--no-resume-exact-ids"], chat_plain, make_completions(calls),
                          tasks=("a", "b"))
    assert len(calls) == 1 and calls[0]["prompt"][PROMPT_TOKENS:] != GEN_IDS, "text path: ids come from /tokenize"
    resumed = [r for r in recs if r.get("tail") and r.get("resumed") and r["task"] == "a"]
    assert resumed and not resumed[0].get("resume_exact_ids")
