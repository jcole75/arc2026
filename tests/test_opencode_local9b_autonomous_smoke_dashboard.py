from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "encoding_dashboard_local9b_autonomous_smoke",
    Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py",
)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


RUN_ID = "opencode_local9b_autonomous_smoke_20260908_fixed"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path, *, include_second_record: bool = False) -> tuple[Path, Path]:
    control = tmp_path / "control"
    archive = tmp_path / "fixed-archive"
    task_ids = ["task-a", "task-b"]
    plan = {
        "run_id": RUN_ID,
        "task_ids": task_ids,
        "source": "ARC-AGI-2 public training",
        "challenge_sha256": "challenge-hash",
        "replaces_invalid_smoke": str(tmp_path / "invalid-archive"),
    }
    _write(archive / "PLAN.json", plan)
    plan_hash = hashlib.sha256((archive / "PLAN.json").read_bytes()).hexdigest()
    _write(
        control / "FIXED_DISPATCH_RECEIPT.json",
        {
            "status": "dispatched",
            "archive": str(archive),
            "plan_sha256": plan_hash,
            "training_only": True,
            "public_score_claim": False,
            "server": {"state": "MainPID=999991\nActiveState=active"},
            "controller": {"state": "MainPID=999992\nActiveState=active"},
        },
    )
    _write(archive / "SERVER_PLAN.json", {"model_quantization": "Q4_K_M"})
    _write(archive / "STARTED.json", {"unix": 100.0, "controller_pid": 999992})
    _write(archive / "SERVER_READY.json", {"unix": 101.0, "health": {"status": "ok"}})
    record = {
        "task_id": "task-a",
        "test_index": 0,
        "source_written": True,
        "training_verified": True,
        "training_ok_final": True,
        "seconds": 12.5,
        "audit": {"protocol_clean": True},
        "stages": [
            {"name": "solver", "model_result": {"usage": {
                "input_tokens": 10,
                "output_tokens": 4,
                "total_tokens": 14,
            }}}
        ],
    }
    records = [record]
    if include_second_record:
        records.append({
            "task_id": "task-b",
            "test_index": 0,
            "source_written": True,
            "training_verified": True,
            "training_ok_final": True,
            "seconds": 5.0,
            "audit": {"protocol_clean": True},
        })
    _write(archive / "pilot/records.json", {"metadata": {"concurrency": 2}, "records": records})
    # These output rows are intentionally not used as completion evidence.
    _write(archive / "pilot/submission.json", {task_id: [{"attempt_1": [], "attempt_2": []}] for task_id in task_ids})
    return control, archive


def test_fixed_smoke_is_visible_and_keeps_preallocated_task_pending(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID", RUN_ID)
    monkeypatch.setattr(module, "_autonomous_pid_state", lambda pid, expected=None: {
        "status": "running", "pid": pid, "evidence": "fixture"
    })

    snapshot = module.local9b_autonomous_smoke_snapshot()

    assert snapshot["visible"] is True
    assert snapshot["fixed_receipt_valid"] is True
    assert snapshot["scope"] == "PUBLIC TRAINING"
    assert snapshot["classification"] == "integration-only artifact delivery smoke"
    assert snapshot["score_available"] is False
    assert snapshot["official_top1_points"] is None
    assert snapshot["expected_tasks"] == 2
    assert snapshot["completed_tasks"] == 1
    assert snapshot["training_verified_tasks"] == 1
    assert snapshot["solver_delivered_tasks"] == 1
    assert snapshot["protocol_clean_tasks"] == 1
    assert snapshot["status"] == "running"
    assert snapshot["tasks"][0]["training_status"] == "passed"
    assert snapshot["tasks"][0]["tokens"]["values"]["total_tokens"] == 14
    assert snapshot["tasks"][1]["status"] == "pending"
    assert snapshot["tasks"][1]["record_observed"] is False
    assert snapshot["usage"]["incomplete"] is True
    assert snapshot["source"]["query_inputs_in_solver_prompt"] is True
    assert snapshot["source"]["query_labels_used"] is False
    assert snapshot["source"]["invalid_initial_attempt"] == str(tmp_path / "opencode_local9b_autonomous_smoke_20260908")


def test_fixed_receipt_is_strict_and_old_dispatch_cannot_activate(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path)
    (control / "FIXED_DISPATCH_RECEIPT.json").unlink()
    _write(control / "DISPATCH_RECEIPT.json", {"status": "dispatched", "archive": str(archive)})
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID", RUN_ID)

    snapshot = module.local9b_autonomous_smoke_snapshot()

    assert snapshot["visible"] is False
    assert snapshot["fixed_receipt_valid"] is not True
    assert snapshot["status"] == "unavailable"


def test_all_records_get_per_task_metrics_without_arc_score(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, include_second_record=True)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID", RUN_ID)
    monkeypatch.setattr(module, "_autonomous_pid_state", lambda pid, expected=None: {
        "status": "stopped", "pid": pid, "evidence": "fixture"
    })
    _write(archive / "TERMINAL.json", {"status": "completed", "elapsed_seconds": 18.0})

    snapshot = module.local9b_autonomous_smoke_snapshot()

    assert snapshot["status"] == "complete"
    assert snapshot["completed_tasks"] == 2
    assert snapshot["time"]["completed_item_seconds_total"] == 17.5
    assert snapshot["time"]["wall_seconds"] == 18.0
    assert snapshot["usage"]["values"]["total_tokens"] == 14
    assert snapshot["usage"]["incomplete"] is True
    assert snapshot["score_available"] is False


def test_usage_is_exact_only_when_every_expected_task_has_measured_usage(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, include_second_record=True)
    records_path = archive / "pilot/records.json"
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    payload["records"][1]["stages"] = [{"name": "solver", "model_result": {"usage": {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
    }}}]
    records_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID", RUN_ID)
    monkeypatch.setattr(module, "_autonomous_pid_state", lambda pid, expected=None: {
        "status": "stopped", "pid": pid, "evidence": "fixture"
    })
    _write(archive / "TERMINAL.json", {"status": "completed", "elapsed_seconds": 18.0})

    snapshot = module.local9b_autonomous_smoke_snapshot()

    assert snapshot["completed_tasks"] == 2
    assert snapshot["usage"]["incomplete"] is False
    assert snapshot["usage"]["values"]["total_tokens"] == 19


def test_terminal_unix_marker_projects_startup_inclusive_wall_time_and_rejects_negative(
    monkeypatch, tmp_path
):
    control, archive = _fixture(tmp_path, include_second_record=True)
    _write(archive / "TERMINAL.json", {"unix": 130.0, "exit_code": 0, "status": "complete"})
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID", RUN_ID)
    monkeypatch.setattr(module, "_autonomous_pid_state", lambda pid, expected=None: {
        "status": "stopped", "pid": pid, "evidence": "fixture"
    })

    snapshot = module.local9b_autonomous_smoke_snapshot()

    assert snapshot["status"] == "complete"
    assert snapshot["time"]["wall_seconds"] == 30.0
    assert snapshot["time"]["wall_seconds_basis"] == (
        "terminal unix minus STARTED unix (startup-inclusive)"
    )

    _write(archive / "TERMINAL.json", {"unix": 90.0, "exit_code": 0, "status": "complete"})
    invalid_clock = module.local9b_autonomous_smoke_snapshot()
    assert invalid_clock["time"]["wall_seconds"] is None
    assert invalid_clock["time"]["wall_seconds_basis"] is None


def test_autonomous_smoke_card_and_route_are_present():
    root = Path(__file__).parents[1]
    html = (root / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    server = (root / "scripts/serve_opencode_encoding_dashboard.py").read_text(encoding="utf-8")
    assert 'id="local9b-autonomous-smoke-section" hidden' in html
    assert 'id="local9b-autonomous-smoke-nav"' in html
    assert "/api/local9b-autonomous-smoke" in html
    assert "/api/local9b-autonomous-smoke" in server
    assert "integration smoke" in html.lower()
