from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts import run_opencode_plans_sequentially as supervisor


def _runs(tmp_path: Path) -> list[dict[str, object]]:
    return [
        {
            "plan": str(tmp_path / "plan-a.json"),
            "plan_sha256": "a" * 64,
            "output_root": str(tmp_path / "out-a"),
            "status": "pending",
        },
        {
            "plan": str(tmp_path / "plan-b.json"),
            "plan_sha256": "b" * 64,
            "output_root": str(tmp_path / "out-b"),
            "status": "pending",
        },
    ]


def test_new_state_starts_every_arm_pending(tmp_path: Path) -> None:
    state = supervisor._load_or_create_state(tmp_path / "state.json", _runs(tmp_path))
    assert state["restart_count"] == 0
    assert [run["status"] for run in state["runs"]] == ["pending", "pending"]


def test_resume_keeps_completed_arm_and_unfinished_arm(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    runs = _runs(tmp_path)
    runs[0].update({"status": "complete", "returncode": 0})
    runs[1].update({"status": "running", "attempt": 1})
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "started_unix": 1.0,
                "supervisor_pid": 123,
                "restart_count": 0,
                "runs": runs,
                "finished_unix": 2.0,
            }
        )
    )

    state = supervisor._load_or_create_state(path, _runs(tmp_path))

    assert state["restart_count"] == 1
    assert state["started_unix"] == 1.0
    assert "finished_unix" not in state
    assert state["runs"][0]["status"] == "complete"
    assert state["runs"][1]["status"] == "running"


def test_resume_fails_closed_if_frozen_plan_identity_changes(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    runs = _runs(tmp_path)
    path.write_text(json.dumps({"format_version": 1, "runs": runs}))
    changed = _runs(tmp_path)
    changed[0]["plan_sha256"] = "c" * 64

    with pytest.raises(RuntimeError, match="identity changed"):
        supervisor._load_or_create_state(path, changed)
