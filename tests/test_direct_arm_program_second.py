"""--program-second: the tail pass's fresh rerun asks for transform(grid) in a new conversation; a program that fails the
training pairs gets one feedback turn; a verified output takes slot 2 (CPU-only mock server, finish order)."""
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client

TASK = {"a": {"train": [{"input": [[1, 2]], "output": [[2, 1]]}, {"input": [[3, 4]], "output": [[4, 3]]}],
              "test": [{"input": [[5, 6]]}]}}
FLIP = "```python\ndef transform(grid):\n    return [row[::-1] for row in grid]\n```\n[[6, 5]]"
IDENT = "```python\ndef transform(grid):\n    return grid\n```\n[[5, 6]]"


def reply(content):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content, "reasoning_content": "r"},
                                               "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 50}}).encode())


def run(tmp_path, monkeypatch, tail_replies):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps(TASK))
    seen = []
    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        seen.append(body)
        if len(body["messages"]) == 1 and "transform(grid)" not in body["messages"][0]["content"]:
            return reply("[[0, 0]]")  # the main pass: a wrong grid, no program
        return reply(tail_replies.pop(0))
    monkeypatch.setattr(sys, "argv", ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m",
                                      "--effort", "xhigh", "--max-tokens", "1000", "--concurrency", "1", "--seed-base", "7",
                                      "--base-url", "http://mock", "--context-tokens", "98304", "--tail-pass",
                                      "--tail-priority", "finish", "--tail-max-tries", "1", "--program-second",
                                      "--tail-min-tokens", "256"])
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())["a"][0]
    recs = [json.loads(l) for l in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return seen, sub, recs


def test_verified_program_fills_slot_2(tmp_path, monkeypatch):
    seen, sub, recs = run(tmp_path, monkeypatch, [FLIP])
    tail = [r for r in recs if r.get("tail")]
    assert tail and tail[0]["program_second"] and tail[0]["program"]["verified"]
    assert sub["attempt_1"] == [[0, 0]] and sub["attempt_2"] == [[6, 5]]
    assert "transform(grid)" in seen[1]["messages"][0]["content"] and len(seen[1]["messages"]) == 1, "fresh conversation"


def test_failing_program_gets_one_feedback_turn(tmp_path, monkeypatch):
    seen, sub, recs = run(tmp_path, monkeypatch, [IDENT, FLIP])
    fb = [b for b in seen if len(b["messages"]) == 3]
    assert len(fb) == 1 and "passed 0 of 2" in fb[0]["messages"][2]["content"]
    assert "expected" in fb[0]["messages"][2]["content"]
    tail = [r for r in recs if r.get("tail")][0]
    assert len(tail["program"]["rounds"]) == 2 and tail["program"]["verified"]
    assert sub["attempt_2"] == [[6, 5]]
