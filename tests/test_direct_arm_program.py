"""--program: the reply's transform(grid) is run on the training pairs; a verified program's test output becomes
attempt_1 and the model's grid attempt_2 (CPU-only mock server)."""
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client

TASK = {"a": {"train": [{"input": [[1, 2]], "output": [[2, 1]]}, {"input": [[3, 4]], "output": [[4, 3]]}],
              "test": [{"input": [[5, 6]]}]}}
FLIP = "```python\ndef transform(grid):\n    return [row[::-1] for row in grid]\n```\n"
IDENT = "```python\ndef transform(grid):\n    return grid\n```\n"
LOOP = "```python\ndef transform(grid):\n    while True:\n        pass\n```\n"


def run(tmp_path, monkeypatch, content, extra=()):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps(TASK))
    def urlopen(request, **kwargs):
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content, "reasoning_content": "r"},
                                                   "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode())
    monkeypatch.setattr(sys, "argv", ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m",
                                      "--effort", "xhigh", "--max-tokens", "1000", "--concurrency", "1", "--seed-base", "7",
                                      "--base-url", "http://mock", "--program", *extra])
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())["a"][0]
    rec = json.loads((tmp_path / "out/records.jsonl").read_text().splitlines()[0])
    return sub, rec


def test_verified_program_takes_slot_1(tmp_path, monkeypatch):
    sub, rec = run(tmp_path, monkeypatch, FLIP + "Answer:\n[[0, 0]]")
    assert rec["program"]["verified"] and rec["program"]["train_pass"] == 2
    assert sub["attempt_1"] == [[6, 5]] and sub["attempt_2"] == [[0, 0]], "program first, model grid second"


def test_failing_program_goes_to_slot_2(tmp_path, monkeypatch):
    sub, rec = run(tmp_path, monkeypatch, IDENT + "Answer:\n[[6, 5]]")
    assert rec["program"]["train_pass"] == 0 and not rec["program"].get("verified")
    assert sub["attempt_1"] == [[6, 5]] and sub["attempt_2"] == [[5, 6]], "model grid first, unverified output second"


def test_hanging_program_times_out(tmp_path, monkeypatch):
    sub, rec = run(tmp_path, monkeypatch, LOOP + "Answer:\n[[6, 5]]", extra=["--program-timeout", "1"])
    assert "error" in rec["program"] and sub["attempt_1"] == [[6, 5]]


def test_program_runs_in_the_augmented_frame(tmp_path, monkeypatch):
    # rot180 view: the shown task is rotated, the program must match the rotated pairs; the answer is rotated back
    sub, rec = run(tmp_path, monkeypatch, FLIP + "Answer:\n[[0, 0]]", extra=["--augment", "rot180"])
    assert rec["program"]["verified"], "row reversal also maps the rotated training pairs"
    assert sub["attempt_1"] == [[6, 5]]
