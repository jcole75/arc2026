"""--tail-notx: a fresh second-slot tail rerun is shown the slot-1 answer and asked not to repeat it; the first pass
is untouched (CPU-only mock server)."""
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client

TASK = {"a": {"train": [{"input": [[1, 2]], "output": [[2, 1]]}], "test": [{"input": [[5, 6]]}]}}


def run(tmp_path, monkeypatch, extra):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps(TASK))
    calls = []

    def urlopen(request, **kwargs):
        calls.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "[[6, 5]]", "reasoning_content": "r"},
                                                   "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode())
    monkeypatch.setattr(sys, "argv", ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m",
                                      "--effort", "xhigh", "--max-tokens", "1000", "--concurrency", "1", "--seed-base", "7",
                                      "--base-url", "http://mock", "--context-tokens", "98304", "--tail-pass",
                                      "--tail-priority", "finish", "--tail-max-tries", "2", "--tail-min-tokens", "256",
                                      *extra])
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    recs = [json.loads(l) for l in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return calls, recs


def prompt(call):
    return call["messages"][0]["content"]


def test_notx_rerun_sees_slot1_answer(tmp_path, monkeypatch):
    calls, recs = run(tmp_path, monkeypatch, ["--tail-notx"])
    assert "not accepted" not in prompt(calls[0])
    tails = [i for i, r in enumerate(recs) if r.get("tail")]
    assert tails and all(recs[i].get("tail_notx") for i in tails)
    assert any("not accepted" in prompt(c) and "[[6, 5]]" in prompt(c) for c in calls[1:])


def test_without_flag_prompt_unchanged(tmp_path, monkeypatch):
    calls, recs = run(tmp_path, monkeypatch, [])
    assert not any("not accepted" in prompt(c) for c in calls)
    assert not any(r.get("tail_notx") for r in recs)
