"""--resume-branches N (round 3 arm B): a capped output whose resume caps again gets another resume from the ORIGINAL
cap point with a new seed, instead of a fresh from-scratch rerun. Uses the finish-mode mock from test_direct_arm_finish."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_direct_arm_finish import run, sse, which  # noqa: E402

BASE = ["--adaptive-cap", "65536", "--tail-pass", "--tail-resume", "--tail-priority", "finish", "--tail-max-tries", "2",
        "--tail-force-tokens", "0"]


def chat(body, n):
    return sse(10, 10000, None, "length") if which(body) == "a" and n == 1 else sse(2, 5000, [[7]])


def make_completions(calls):
    def completions(body):
        calls.append(body)
        if len(calls) == 1:  # resume 1 caps again, still thinking
            return {"choices": [{"text": " still thinking", "finish_reason": "length"}],
                    "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": body["max_tokens"]}}
        return {"choices": [{"text": " more\n</think>\n\n[[9]]<|im_end|>", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 3000}}
    return completions


def test_second_branch_from_the_original_cap_point(tmp_path, monkeypatch):
    calls = []
    seen, sub, recs = run(tmp_path, monkeypatch, BASE + ["--resume-branches", "2"], chat, make_completions(calls),
                          tasks=("a", "b"))
    resumed = [r for r in recs if r.get("tail") and r.get("resumed") and r["task"] == "a"]
    assert [r["resume_branch"] for r in resumed] == [1, 2]
    assert len(calls) == 2 and calls[0]["seed"] != calls[1]["seed"], "the branch uses a new seed"
    assert len(calls[0]["prompt"]) == len(calls[1]["prompt"]), "the branch starts from the original cap point"
    assert sub["a"][0]["attempt_1"] == [[9]]


def test_without_the_flag_the_second_try_is_a_fresh_rerun(tmp_path, monkeypatch):
    calls = []
    seen, sub, recs = run(tmp_path, monkeypatch, BASE, chat, make_completions(calls), tasks=("a", "b"))
    assert len(calls) == 1, "only one resume; the second try is a fresh chat request"
    tail_a = [r for r in recs if r.get("tail") and r["task"] == "a"]
    assert [bool(r.get("resumed")) for r in tail_a] == [True, False]
