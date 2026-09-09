import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import watch_recovered_coder_candidates_20260909 as watcher


def test_explicit_terminal_performs_final_capture_then_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(watcher, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(watcher, "OUTPUT", tmp_path / "output")
    status = watcher.ARCHIVE / "coder9" / "STATUS.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({"state": "terminal", "clocks": {"container_start_invoked_unix": 1}}))
    calls = []
    def capture(stage, execution_id):
        calls.append((stage, execution_id))
        return {"execution_valid": True, "infrastructure_failures": 0,
                "prediction_receipt": {"snapshot_id": "final", "available_queries": 2}}
    monkeypatch.setattr(watcher, "run_once", capture)
    monkeypatch.setattr(watcher.time, "sleep", lambda _: pytest.fail("terminal must exit"))
    watcher.watch("coder9", "fixture")
    assert calls == [("coder9", "fixture")]
    saved = json.loads((watcher.OUTPUT / "coder9/WATCH_STATUS.json").read_text())
    assert saved["state"] == "complete"
    assert saved["snapshot_id"] == "final"


def test_missing_status_waits_without_execution_or_terminal_claim(tmp_path, monkeypatch):
    monkeypatch.setattr(watcher, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(watcher, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(watcher, "run_once", lambda *_: pytest.fail("stage not started"))
    def stop_after_wait(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(watcher.time, "sleep", stop_after_wait)
    with pytest.raises(KeyboardInterrupt):
        watcher.watch("coder9", "fixture")
    saved = json.loads((watcher.OUTPUT / "coder9/WATCH_STATUS.json").read_text())
    assert saved["state"] == "waiting_for_stage"
