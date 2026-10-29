"""--budget-rescue (farm client, 10-29): a streamed request whose thinking reached its thinking_token_budget and came back
without a grid (the farm server has no --reasoning-config, so the budget closes thinking with a bare </think> and
Flash-Next stops at once) answers again from its own reasoning + FORCE_ANSWER, in place, before the tail. Uses the fake
vLLM of test_r64_client_fixes (char = token; streams honour thinking_token_budget)."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_r64_client_fixes import GRID, M, Clock, Server, flags, run_client, task  # noqa: E402

CTX = 20000  # room 20000 - prompt - 64; the budget holds back --adaptive-answer-tokens 4096 of it


def budget_cut_chat(first_only=True):
    """A thinks past its budget and then stops with no answer; everything else answers."""
    def chat(t, kind, n, body):
        if t == "A" and (n == 1 or not first_only) and kind == "first":
            return {"reasoning": 10 ** 6, "content": "", "finish": "stop"}
        return {"reasoning": 100, "content": GRID}
    return chat


def run(tmp_path, monkeypatch, chat, completion, *switches):
    clock = Clock()
    srv = Server(clock, chat, completion, ctx=CTX)
    tasks = {"A": task(7), "B": task(8, extra_pairs=1)}
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, tasks, [["A", 0], ["B", 0]],
                                       flags(*switches, context_tokens=CTX), clock)
    return srv, recs, sub


def test_budget_cut_reply_answers_from_its_reasoning(tmp_path, monkeypatch):
    def completion(t, text, body):
        assert text.endswith(M.FORCE_ANSWER) and "<A> " in text, "prompt + its own reasoning + the stop sentence"
        return "[[6, 6]]<|im_end|>", "stop"

    srv, recs, sub = run(tmp_path, monkeypatch, budget_cut_chat(), completion, "--budget-rescue")
    first = next(r for r in recs if r["task"] == "A" and not r.get("tail") and r.get("adaptive"))
    a = first["adaptive"]
    assert a["completion_tokens"] >= a["thinking_budget"] == a["room"] - 4096
    br = first["budget_rescue"]
    assert br["initial_finish"] == "stop" and br["parsed"] and br["max_tokens"] >= M.ANSWER_FLOOR
    assert first["parsed"] and first["finish"] == "stop"
    assert first["usage"]["completion_tokens"] == a["completion_tokens"] + len("[[6, 6]]<|im_end|>")
    assert sub["A"][0]["attempt_1"] == [[6, 6]]
    assert not any(r.get("resumed") for r in recs if r["task"] == "A"), "answered in place: nothing left to resume"
    import gzip
    import json
    saved = json.load(gzip.open(tmp_path / "out" / "traces_rescued" / "A_0_a1.json.gz", "rt"))
    assert saved["grid"] == [[6, 6]] and saved["content"] == "[[6, 6]]" and saved["initial_finish"] == "stop"


def test_without_the_flag_the_budget_cut_reply_stays_unanswered(tmp_path, monkeypatch):
    srv, recs, sub = run(tmp_path, monkeypatch, budget_cut_chat(),
                         lambda t, text, body: pytest.fail("no completion without --budget-rescue"),
                         "--tail-max-tries", "0")
    first = next(r for r in recs if r["task"] == "A" and not r.get("tail"))
    assert "budget_rescue" not in first and not first["parsed"]
    assert sub["A"][0]["attempt_1"] in (None, [[0]])


def test_model_chosen_stop_under_the_budget_is_left_alone(tmp_path, monkeypatch):
    def chat(t, kind, n, body):
        return {"reasoning": 300, "content": "no grid here"} if t == "A" else {"reasoning": 100, "content": GRID}

    srv, recs, sub = run(tmp_path, monkeypatch, chat,
                         lambda t, text, body: pytest.fail("a stop under the budget is the model's own"),
                         "--budget-rescue", "--tail-max-tries", "0")
    first = next(r for r in recs if r["task"] == "A" and not r.get("tail"))
    assert "budget_rescue" not in first


def test_failed_rescue_keeps_the_reply_and_counts_its_tokens(tmp_path, monkeypatch):
    def completion(t, text, body):
        return "still no grid<|im_end|>", "stop"

    srv, recs, sub = run(tmp_path, monkeypatch, budget_cut_chat(), completion, "--budget-rescue",
                         "--tail-max-tries", "0")
    first = next(r for r in recs if r["task"] == "A" and not r.get("tail"))
    assert first["budget_rescue"]["parsed"] is False and not first["parsed"]
    assert first["usage"]["completion_tokens"] == first["adaptive"]["completion_tokens"] + len("still no grid<|im_end|>")


def test_tail_rerun_cut_at_its_budget_is_rescued_too(tmp_path, monkeypatch):
    calls = []

    def completion(t, text, body):
        calls.append(text)
        return ("no grid<|im_end|>", "stop") if len(calls) == 1 else ("[[5, 5]]<|im_end|>", "stop")

    srv, recs, sub = run(tmp_path, monkeypatch, budget_cut_chat(first_only=False), completion, "--budget-rescue",
                         "--tail-max-tries", "1")
    tail = [r for r in recs if r.get("tail") and r["task"] == "A"]
    assert tail and tail[0]["budget_rescue"]["parsed"], "the tail's fresh rerun hit its budget and was rescued"
    assert sub["A"][0]["attempt_1"] == [[5, 5]]


def test_farm_arms_pair_t06_with_the_rescue():
    import json
    farm = Path(__file__).resolve().parents[1] / "flashnext_vllm/jobs/fnx_acc/farm"
    arms = {v["name"]: v for v in json.loads((farm / "h_variants_budget_rescue.json").read_text())}
    t06 = next(v for v in json.loads((farm / "h_variants_farm_c2.json").read_text()) if v["name"] == "T06")
    assert arms == {"T06": t06, "R06": dict(t06, name="R06", args=t06["args"] + ["--budget-rescue"])}
    assert "--adaptive-cap" in t06["args"], "the rescue needs the streamed, budgeted first pass"


def test_needs_adaptive_cap(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, budget_cut_chat(), None, "--budget-rescue", "--adaptive-cap", "0")
