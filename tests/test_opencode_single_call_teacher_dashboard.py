"""Receipt-gated dashboard coverage for the prepared single-call teacher run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "single_call_teacher_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUN_ID = "opencode_single_call_teacher_coders_random15_20260909_importfix2"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path):
    control = tmp_path / "control"
    bundle = control / "bundle"
    tasks = {
        "task-a": {"train": [], "test": [{"input": [[0]]}]},
        "task-b": {"train": [], "test": [{"input": [[1]]}]},
    }
    _write(bundle / "challenges.json", tasks)
    challenge_sha = hashlib.sha256((bundle / "challenges.json").read_bytes()).hexdigest()
    plan = {
        "run_id": RUN_ID,
        "public_eval": True,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "teacher_mode": "single_call",
        "stage_order": ["teacher27", "coder27", "coder9"],
        "task_ids": list(tasks),
        "task_count": 2,
        "query_count": 2,
        "panel": "random15",
        "challenge_sha256": challenge_sha,
        "remote_output": "/lambda/nfs/east-3/arc2026-drm/runs/" + RUN_ID,
        "capture_proxy_stream_mode": "read1",
    }
    _write(bundle / "PLAN.json", plan)
    archive = tmp_path / "archive"
    return control, archive, plan


def _patch(monkeypatch, control: Path, archive: Path, tmp_path: Path):
    monkeypatch.setattr(MODULE, "SINGLE_CALL_TEACHER_CODERS_CONTROL", control)
    monkeypatch.setattr(MODULE, "SINGLE_CALL_TEACHER_CODERS_PREPARATION", tmp_path / "unused-preparation")
    monkeypatch.setattr(MODULE, "SINGLE_CALL_TEACHER_CODERS_ARCHIVE", archive)


def _receipt(control: Path, plan: dict):
    plan_path = control / "bundle/PLAN.json"
    challenge_path = control / "bundle/challenges.json"
    _write(control / "DISPATCH_RECEIPT.json", {
        "run_id": RUN_ID,
        "controller_pid": 1234,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "challenge_sha256": hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
        "remote_output": plan["remote_output"],
    })


def test_single_call_preparation_is_visible_but_inert(monkeypatch, tmp_path):
    control, archive, _plan = _fixture(tmp_path)
    _patch(monkeypatch, control, archive, tmp_path)

    snapshot = MODULE.single_call_teacher_coders_public_snapshot()

    assert snapshot["status"] == "prepared"
    assert snapshot["prepared"] is True
    assert snapshot["dispatch_receipt_present"] is False
    assert snapshot["official_top2_points"] is None
    assert snapshot["source"]["teacher_mode"] == "single_call"
    assert snapshot["stages"][0]["label"] == "27B single-call pseudocode teacher"


def test_single_call_receipt_promotes_only_to_queued(monkeypatch, tmp_path):
    control, archive, plan = _fixture(tmp_path)
    _patch(monkeypatch, control, archive, tmp_path)
    _receipt(control, plan)

    snapshot = MODULE.single_call_teacher_coders_public_snapshot()

    assert snapshot["status"] == "queued"
    assert snapshot["state"]["active"] is True
    assert snapshot["dispatch_receipt_valid"] is True
    assert snapshot["official_top1_points"] is None
    assert all(stage["status"] == "queued" for stage in snapshot["stages"])


def test_single_call_running_live_status_requires_exact_binding(monkeypatch, tmp_path):
    control, archive, plan = _fixture(tmp_path)
    _patch(monkeypatch, control, archive, tmp_path)
    _receipt(control, plan)
    _write(control / "LIVE_STATUS.json", {
        "schema_version": "opencode-rlm-pseudocode-public-checkpoint-observer-v1",
        "run_id": RUN_ID,
        "status": "running",
        "source": {"challenge_sha256": plan["challenge_sha256"]},
        "current_stage": "teacher27",
    })

    snapshot = MODULE.single_call_teacher_coders_public_snapshot()

    assert snapshot["status"] == "running"
    assert snapshot["current_stage"] == "teacher27"
    assert snapshot["source"]["challenge_sha256"] == plan["challenge_sha256"]
    assert snapshot["final_score_allowed"] is False


def test_single_call_preserves_observer_terminal_score_gate(monkeypatch, tmp_path):
    control, archive, plan = _fixture(tmp_path)
    _patch(monkeypatch, control, archive, tmp_path)
    _receipt(control, plan)
    _write(control / "LIVE_STATUS.json", {
        "schema_version": "opencode-rlm-pseudocode-public-checkpoint-observer-v1",
        "run_id": RUN_ID,
        "status": "complete",
        "final_score_allowed": True,
        "official_top1_points": 5.0,
        "official_top2_points": 7.0,
        "source": {"challenge_sha256": plan["challenge_sha256"]},
    })

    snapshot = MODULE.single_call_teacher_coders_public_snapshot()

    assert snapshot["status"] == "complete"
    assert snapshot["final_score_allowed"] is True
    assert snapshot["official_top2_points"] == 7.0


def test_single_call_endpoint_returns_prepared_snapshot(monkeypatch, tmp_path):
    control, archive, _plan = _fixture(tmp_path)
    _patch(monkeypatch, control, archive, tmp_path)
    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/gh200-rlm-single-call-teacher-coders-public",
            timeout=5,
        ) as response:
            payload = json.loads(response.read())
        assert payload["run_id"] == RUN_ID
        assert payload["status"] == "prepared"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_dashboard_html_declares_single_call_route():
    html = (ROOT / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    assert "/api/gh200-rlm-single-call-teacher-coders-public" in html
    assert "Single-call 27B pseudocode teacher" in html
