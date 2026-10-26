"""--confirm-skip: with --tail-priority finish, an answered output gets no further tail tries once a rerun agrees with
slot 1 (CPU-only mock server)."""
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
                                      "--tail-priority", "finish", "--tail-max-tries", "3", "--tail-min-tokens", "256",
                                      *extra])
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    recs = [json.loads(l) for l in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return [r for r in recs if r.get("tail")]


def test_agreeing_rerun_stops_further_tries(tmp_path, monkeypatch):
    assert len(run(tmp_path, monkeypatch, ["--confirm-skip"])) == 1


def test_without_flag_reruns_continue(tmp_path, monkeypatch):
    assert len(run(tmp_path, monkeypatch, [])) > 1
