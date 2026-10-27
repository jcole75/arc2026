"""--nogrid-resume (research dive 10-27 08:50): an output whose reply closed its thinking without a grid continues its own
reasoning with "Wait," on its first tail try instead of a fresh rerun. Uses the finish-mode mock from test_direct_arm_finish."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_direct_arm_finish import PROMPT_TOKENS, run, sse, which  # noqa: E402

BASE = ["--adaptive-cap", "65536", "--tail-pass", "--tail-resume", "--tail-priority", "finish", "--tail-max-tries", "1",
        "--tail-force-tokens", "0", "--no-resume-exact-ids"]


def chat(body, n):  # task a: thinks, closes thinking, answers with no grid; task b answers
    return sse(10, 1000, None, "stop") if which(body) == "a" and n == 1 else sse(2, 5000, [[7]])


def make_completions(calls):
    def completions(body):
        calls.append(body)
        return {"choices": [{"text": " the rule is a shift.\n</think>\n\n[[9]]<|im_end|>", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 3000}}
    return completions


def test_nogrid_stop_resumes_its_reasoning_with_wait(tmp_path, monkeypatch):
    calls = []
    seen, sub, recs = run(tmp_path, monkeypatch, BASE + ["--nogrid-resume"], chat, make_completions(calls),
                          tasks=("a", "b"))
    assert len(calls) == 1, "the no-grid output is continued through /v1/completions"
    resumed = [r for r in recs if r.get("tail") and r.get("resumed") and r["task"] == "a"]
    assert len(resumed) == 1 and resumed[0]["nogrid_resume"] is True
    assert len(calls[0]["prompt"]) > PROMPT_TOKENS, "chat prompt + the reasoning text with Wait, appended"
    assert sub["a"][0]["attempt_1"] == [[9]]


def test_without_the_flag_a_nogrid_stop_gets_a_fresh_rerun(tmp_path, monkeypatch):
    calls = []
    seen, sub, recs = run(tmp_path, monkeypatch, BASE, chat, make_completions(calls), tasks=("a", "b"))
    assert calls == [], "no resume: the tail reruns the output from scratch"
    assert not any(r.get("nogrid_resume") for r in recs)
