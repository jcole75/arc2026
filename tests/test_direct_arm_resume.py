"""CPU-only interruption/restart integration for the real direct client."""
import io
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client


def arguments(tmp_path):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({"multi": {"train": [{"input": [[1]], "output": [[2]]}],
                                       "test": [{"input": [[3]]}, {"input": [[4]]}]}}))
    return ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"),
            "--model", "flashnext-unit", "--effort", "xhigh", "--max-tokens", "102400",
            "--context-tokens", "139264", "--concurrency", "1", "--chain-tests",
            "--second-guess", "--save-traces", "--resume", "--seed-base", "20261013"]


def reply(grid):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(grid),
          "reasoning_content": "training-only rule"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 100, "completion_tokens": 50}}).encode())


def test_restart_preserves_first_and_resumes_second_guess_and_chain(tmp_path, monkeypatch):
    argv = arguments(tmp_path)
    requests = []
    def crash_on_second(request, **kwargs):
        body = json.loads(request.data)
        requests.append(body)
        if len(requests) == 2:
            raise KeyboardInterrupt("simulated killed connection")
        return reply([[5]])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", crash_on_second)
    with pytest.raises(KeyboardInterrupt):
        client.main()
    saved = json.loads((tmp_path / "out/resume-state.json").read_text())
    assert saved["submission"]["multi"][0]["attempt_1"] == [[5]]
    assert saved["completed"]["multi:0"]["second_done"] is False
    assert saved["completed"]["multi:0"]["messages"][-1]["reasoning_content"] == "training-only rule"
    responses = iter(([[6]], [[7]], [[8]]))
    resumed = []
    def finish(request, **kwargs):
        resumed.append(json.loads(request.data))
        return reply(next(responses))
    monkeypatch.setattr(client.urllib.request, "urlopen", finish)
    client.main()
    assert len(resumed) == 3
    assert resumed[0]["messages"][-1]["content"] == client.SECOND_GUESS
    assert "new test input" in resumed[1]["messages"][-1]["content"]
    assert resumed[1]["messages"][1]["content"] == "[[5]]"
    assert all("temperature" not in b and "top_p" not in b and "top_k" not in b for b in requests + resumed)
    assert all(b["chat_template_kwargs"] == {"reasoning_effort": "xhigh"} for b in requests + resumed)
    assert json.loads((tmp_path / "out/submission.json").read_text())["multi"] == [
        {"attempt_1": [[5]], "attempt_2": [[6]]}, {"attempt_1": [[7]], "attempt_2": [[8]]}]
    monkeypatch.setattr(client.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("completed output was repeated"))
    client.main()
    records = [json.loads(s) for s in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    assert len(records) == 4


def test_resume_rejects_changed_semantics_and_repairs_interrupted_append(tmp_path, monkeypatch):
    argv = arguments(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", lambda *a, **kw: reply([[5]]))
    client.main()
    journal = tmp_path / "out/records.jsonl"
    complete = journal.read_text()
    journal.write_text(complete + '{"interrupted":')
    client.main()
    assert journal.read_text() == complete
    monkeypatch.setattr(sys, "argv", ["xhigh" if a == "unused" else a for a in argv] + ["--temperature", "0.1"])
    with pytest.raises(SystemExit, match="2"):
        client.main()
    journal.write_text('{"bad":\n' + complete)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="2"):
        client.main()
