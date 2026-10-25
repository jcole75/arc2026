"""A first-pass request whose prompt leaves less than max_tokens of context is retried with max_tokens clamped to the room
(vLLM 400 "... contains N input tokens ..."), instead of leaving the output unanswered (CPU-only mock server)."""
import io
import json
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client


def reply(grid):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(grid), "reasoning_content": "r"},
                                               "finish_reason": "stop"}], "usage": {"prompt_tokens": 20000, "completion_tokens": 5}}).encode())


def refuse(n_in, at_least=False):
    msg = json.dumps({"error": {"message": f"This model's maximum context length is 98304 tokens. However, your request "
                                           f"contains {'at least ' if at_least else ''}{n_in} input tokens ..."}})
    return urllib.error.HTTPError("http://mock/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(msg.encode()))


def run(tmp_path, monkeypatch, answer):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({"a": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}}))
    argv = ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "81920", "--context-tokens", "98304", "--concurrency", "1", "--seed-base", "7",
            "--base-url", "http://mock"]
    seen = []
    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        seen.append(body)
        return answer(body, len(seen))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    rec = json.loads((tmp_path / "out/records.jsonl").read_text().splitlines()[0])
    return seen, sub, rec


def test_exact_count_clamps_once(tmp_path, monkeypatch):
    def answer(body, n):
        if body["max_tokens"] > 98304 - 20000 - 64:
            raise refuse(20000)
        return reply([[9]])
    seen, sub, rec = run(tmp_path, monkeypatch, answer)
    assert [b["max_tokens"] for b in seen] == [81920, 98304 - 20000 - 64 - 64]
    assert sub["a"][0]["attempt_1"] == [[9]] and rec["finish"] == "stop" and rec["max_tokens"] == seen[-1]["max_tokens"]


def test_lower_bound_halves_the_room_until_it_fits(tmp_path, monkeypatch):
    def answer(body, n):
        if body["max_tokens"] > 98304 - 30000 - 64:
            raise refuse(16000, at_least=True)
        return reply([[4]])
    seen, sub, rec = run(tmp_path, monkeypatch, answer)
    assert seen[-1]["max_tokens"] <= 98304 - 30000 - 64 and sub["a"][0]["attempt_1"] == [[4]]
    assert len(seen) <= 4


def test_other_400s_still_fail_the_output(tmp_path, monkeypatch):
    def answer(body, n):
        raise urllib.error.HTTPError("http://mock/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(b'{"error":"bad seed"}'))
    seen, sub, rec = run(tmp_path, monkeypatch, answer)
    assert len(seen) == 1 and "error" in rec and sub["a"][0]["attempt_1"] == [[0]]
