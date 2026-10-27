"""Tail pass: leftover clock goes to capped outputs first, then empty second slots (CPU-only mock server)."""
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client


def reply(grid, finish="stop"):
    content = json.dumps(grid) if grid is not None else "still thinking"
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content, "reasoning_content": "r"},
          "finish_reason": finish}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode())


def run(tmp_path, monkeypatch, extra, answer, concurrency=2):
    """concurrency=1 where a test asserts the ORDER of tail picks: a lane whose main job finishes takes tail work at
    once (leftover clock is never idle), choosing only among outputs already in main_done, so with two lanes the
    first pick happens before the other task's first answer exists and the order depends on thread timing."""
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({"a": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]},
                              "b": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[4]]}]}}))
    argv = ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "65536", "--concurrency", str(concurrency), "--seed-base", "7", *extra]
    seen = []
    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        seen.append(body)
        return answer(body, len(seen))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    recs = [json.loads(l) for l in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return seen, sub, recs


def test_without_tail_pass_capped_output_stays_empty(tmp_path, monkeypatch):
    def answer(body, n):
        return reply(None, "length") if "[[3]]" in body["messages"][0]["content"].split("--Test Input--")[-1] else reply([[9]])
    seen, sub, _ = run(tmp_path, monkeypatch, [], answer)
    assert len(seen) == 2
    assert sub["a"][0]["attempt_1"] == [[0]] and sub["b"][0]["attempt_1"] == [[9]]


def test_tail_pass_retries_capped_then_fills_second_slots(tmp_path, monkeypatch):
    calls = {"a": 0}
    def answer(body, n):
        if "[[3]]" in body["messages"][0]["content"].split("--Test Input--")[-1]:
            calls["a"] += 1
            return reply(None, "length") if calls["a"] == 1 else reply([[5]] if calls["a"] == 2 else [[6]])
        return reply([[9]] if body["seed"] == 7 else [[8]])
    seen, sub, recs = run(tmp_path, monkeypatch, ["--tail-pass", "--tail-max-tries", "2"], answer)
    tail = [r for r in recs if r.get("tail")]
    assert sub["a"][0]["attempt_1"] == [[5]], "capped output got an answer from the tail"
    assert sub["b"][0]["attempt_2"] == [[8]], "empty second slot filled with a different grid"
    assert sub["a"][0]["attempt_2"] == [[6]]
    assert all(r["seed"] != 7 for r in tail), "tail requests use fresh seeds"
    assert len(tail) <= 4


def test_tail_pass_respects_hard_deadline(tmp_path, monkeypatch):
    def answer(body, n):
        return reply(None, "length")
    seen, sub, recs = run(tmp_path, monkeypatch, ["--tail-pass", "--hard-deadline-seconds", "1",
                                                  "--tail-tokens-per-second", "20"], answer)
    assert not [r for r in recs if r.get("tail")], "no tail launch that cannot get tail-min-tokens before the deadline"


def test_tiered_reruns_long_answer_and_votes(tmp_path, monkeypatch):
    def reply_tok(grid, tokens):
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(grid), "reasoning_content": "r"},
              "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": tokens}}).encode())
    def answer(body, n):
        a = "[[3]]" in body["messages"][0]["content"].split("--Test Input--")[-1]
        if body["seed"] == 7:          # first answers: a long (likely wrong) on task a, mid-length on task b
            return reply_tok([[1]], 70000) if a else reply_tok([[9]], 30000)
        return reply_tok([[5]], 20000)  # every tail rerun answers [[5]]
    seen, sub, recs = run(tmp_path, monkeypatch, ["--tail-pass", "--tail-priority", "tiered", "--tail-max-tries", "2"],
                          answer, concurrency=1)
    tail = [r for r in recs if r.get("tail")]
    assert tail[0]["task"] == "a", "the long first answer is re-run before the empty second slot of task b"
    assert sub["a"][0]["attempt_1"] == [[5]], "two reruns agreeing beat the single long first answer"
    assert sub["a"][0]["attempt_2"] == [[1]]
    assert sub["b"][0]["attempt_1"] == [[9]] and sub["b"][0]["attempt_2"] == [[5]]


def test_tail_resume_continues_capped_reasoning(tmp_path, monkeypatch):
    def answer(body, n):
        if "tokens" in body:                               # /detokenize
            return io.BytesIO(json.dumps({"prompt": "<|im_start|>assistant\n<think>\n"}).encode())
        if "messages" in body and "max_tokens" not in body:  # /tokenize of the chat prompt
            return io.BytesIO(json.dumps({"tokens": list(range(100))}).encode())
        if "prompt" in body and "max_tokens" not in body:    # /tokenize of the reasoning
            return io.BytesIO(json.dumps({"tokens": list(range(50))}).encode())
        if "prompt" in body:                                 # /v1/completions: the resume finishes and answers
            assert len(body["prompt"]) == 150 and body["max_tokens"] <= 100000 - 5
            return io.BytesIO(json.dumps({"choices": [{"text": "more\n</think>\n[[5]]", "finish_reason": "stop"}],
                                          "usage": {"prompt_tokens": 150, "completion_tokens": 7}}).encode())
        a = "[[3]]" in body["messages"][0]["content"].split("--Test Input--")[-1]
        return reply(None, "length") if a else reply([[9]])
    seen, sub, recs = run(tmp_path, monkeypatch, ["--tail-pass", "--tail-resume", "--tail-max-tries", "1",
                                                  "--context-tokens", "131072"], answer)
    tail = [r for r in recs if r.get("tail") and r["task"] == "a"]
    assert tail and tail[0]["resumed"] and tail[0]["first_pass_tokens"] == 5
    assert sub["a"][0]["attempt_1"] == [[5]], "the resumed reasoning's answer fills the capped output"
    assert not any("prompt" in b and "max_tokens" in b for b in seen[:2]), "main pass never uses completions"


def test_short_priority_reruns_shortest_answer_first(tmp_path, monkeypatch):
    def reply_tok(grid, tokens):
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(grid), "reasoning_content": "r"},
              "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": tokens}}).encode())
    def answer(body, n):
        a = "[[3]]" in body["messages"][0]["content"].split("--Test Input--")[-1]
        if body["seed"] == 7:          # task a answered after 50k tokens, task b after 5k
            return reply_tok([[1]], 50000) if a else reply_tok([[9]], 5000)
        return reply_tok([[5]], 1000)
    seen, sub, recs = run(tmp_path, monkeypatch, ["--tail-pass", "--tail-priority", "short", "--tail-max-tries", "1"],
                          answer, concurrency=1)
    tail = [r for r in recs if r.get("tail")]
    assert [b["seed"] for b in seen[:2]] == [7, 7] and len(seen) == 4, "both first answers precede the tail picks"
    assert [r["task"] for r in tail] == ["b", "a"], "the shortest first answer is re-run first"
    assert sub["b"][0]["attempt_1"] == [[9]] and sub["b"][0]["attempt_2"] == [[5]], "a tie keeps the first answer in slot 1"


def test_tail_branch_reruns_answer_from_trimmed_reasoning(tmp_path, monkeypatch):
    def answer(body, n):
        if "tokens" in body:
            return io.BytesIO(json.dumps({"prompt": "<|im_start|>assistant\n<think>\n"}).encode())
        if "messages" in body and "max_tokens" not in body:
            return io.BytesIO(json.dumps({"tokens": list(range(100))}).encode())
        if "prompt" in body and "max_tokens" not in body:
            return io.BytesIO(json.dumps({"tokens": list(range(20000))}).encode())
        if "prompt" in body:
            assert len(body["prompt"]) == 100 + 20000 - 8192, "reasoning minus the dropped tail"
            return io.BytesIO(json.dumps({"choices": [{"text": "again\n</think>\n[[7]]", "finish_reason": "stop"}],
                                          "usage": {"prompt_tokens": 11908, "completion_tokens": 900}}).encode())
        return reply([[9]] if "[[3]]" in body["messages"][0]["content"].split("--Test Input--")[-1] else [[4]])
    seen, sub, recs = run(tmp_path, monkeypatch, ["--tail-pass", "--tail-priority", "short", "--tail-branch", "8192",
                                                  "--tail-max-tries", "1", "--context-tokens", "131072"], answer)
    tail = [r for r in recs if r.get("tail")]
    assert tail and all(r.get("branched") and r["dropped_tokens"] == 8192 for r in tail)
    assert sub["a"][0]["attempt_1"] == [[9]] and sub["a"][0]["attempt_2"] == [[7]], "branch answer fills slot 2"
