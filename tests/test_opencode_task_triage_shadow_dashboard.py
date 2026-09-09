"""Receipt-gated dashboard coverage for development15 shadow screening."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "triage_shadow_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUN_ID = "opencode_task_triage_development15_20260909_shadow_screen_v3"
UNIT = "arc-triage-shadow-screen-queue-20260909-v3.service"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _fixture(tmp_path: Path, *, dispatched: bool = True) -> tuple[Path, dict]:
    root = tmp_path / "shadow"
    configs = [
        {"seed": 20260909, "task_count": 15, "query_count": 20},
        {"seed": 20260910, "task_count": 15, "query_count": 20},
    ]
    plan = {
        "schema": "arc2-shadow-screen-queue-v1",
        "run_id": RUN_ID,
        "official_score_claimed": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "screen_config_count": 2,
        "screen_configs": configs,
        "task_count": 15,
        "query_count": 20,
        "panel_sha256": "panel",
        "concurrency": 15,
        "model": "qwen38-nvfp4",
        "predecessor": {
            "path": "/lambda/runs/opencode_single_call_teacher_coders_random15_20260909_importfix2",
            "success_marker": "COMPLETED",
            "terminal_marker": "TERMINAL",
        },
    }
    _write(root / "PLAN.json", plan)
    _write(root / "QUEUE_STATUS.json", {
        "schema": "arc2-shadow-screen-queue-v1",
        "run_id": RUN_ID,
        "state": "waiting_for_predecessor",
        "observed_unix": 100.0,
    })
    if dispatched:
        _write(root / "DISPATCH_RECEIPT.json", {
            "run_id": RUN_ID,
            "unit": UNIT,
            "pid": os.getpid(),
            "plan_sha256": hashlib.sha256((root / "PLAN.json").read_bytes()).hexdigest(),
        })
    return root, plan


def test_shadow_screen_is_prepared_without_dispatch_and_scoreless(monkeypatch, tmp_path):
    root, _ = _fixture(tmp_path, dispatched=False)
    monkeypatch.setattr(MODULE, "TRIAGE_SHADOW_SCREEN_ROOT", root)

    payload = MODULE.triage_shadow_screen_snapshot()

    assert payload["status"] == "prepared"
    assert payload["lifecycle"] == "prepared"
    assert payload["prepared"] is True
    assert payload["dispatch_receipt_valid"] is False
    assert payload["official_top1_points"] is None
    assert payload["official_top2_points"] is None
    assert payload["label"] == "development15 shadow screening, 2 seeds, no solver scores"
    assert payload["training_only"] is False
    assert payload["dataset_split"] == "public_evaluation_reassigned_development"
    assert payload["public_evaluation_derived"] is True
    assert payload["expected_queries"] == 20
    assert payload["unseen_claim"] is False


def test_shadow_screen_queue_does_not_promote_from_live_pid(monkeypatch, tmp_path):
    root, plan = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TRIAGE_SHADOW_SCREEN_ROOT", root)
    monkeypatch.setattr(MODULE, "_triage_shadow_process_evidence", lambda receipt: {
        "status": "running", "pid": 1234, "evidence": "proc_command_bound", "stale": False,
    })

    payload = MODULE.triage_shadow_screen_snapshot()

    assert payload["status"] == "queued"
    assert payload["lifecycle"] == "queued"
    assert payload["queue_state"] == "waiting_for_predecessor"
    assert payload["process_evidence"]["status"] == "running"
    assert payload["official_top1_points"] is None
    assert payload["completed_tasks"] is None
    assert payload["dataset_split"] == "public_evaluation_reassigned_development"
    assert payload["expected_queries"] == 20
    assert payload["unseen_claim"] is False
    assert payload["predecessor"]["path"].endswith("single_call_teacher_coders_random15_20260909_importfix2")
    assert payload["source"]["plan_sha256"] == hashlib.sha256((root / "PLAN.json").read_bytes()).hexdigest()


def test_shadow_screen_started_and_terminal_states_are_distinct(monkeypatch, tmp_path):
    root, _ = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TRIAGE_SHADOW_SCREEN_ROOT", root)
    monkeypatch.setattr(MODULE, "_triage_shadow_process_evidence", lambda receipt: {
        "status": "running", "pid": 1234, "evidence": "proc_command_bound", "stale": False,
    })
    (root / "STARTED").write_text("\n")
    running = MODULE.triage_shadow_screen_snapshot()
    assert running["status"] == "running"
    assert running["lifecycle"] == "running"
    assert running["state"]["active"] is True

    (root / "STARTED").unlink()
    (root / "COMPLETED").write_text("\n")
    terminal = MODULE.triage_shadow_screen_snapshot()
    assert terminal["status"] == "complete"
    assert terminal["lifecycle"] == "terminal"
    assert terminal["state"]["final"] is True
    assert terminal["official_top2_points"] is None


def test_shadow_screen_route_and_current_work_ui_are_registered():
    source = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    html = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "/api/triage-shadow-screen-current" in source
    assert "/api/triage-shadow-screen-current" in html
    assert "Development15 shadow screening · 2 seeds" in html
    assert "no solver scores" in html


def test_shadow_screen_http_route_returns_receipt_bound_queue(monkeypatch, tmp_path):
    root, _ = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TRIAGE_SHADOW_SCREEN_ROOT", root)
    monkeypatch.setattr(MODULE, "_triage_shadow_process_evidence", lambda receipt: {
        "status": "running", "pid": 1234, "evidence": "proc_command_bound", "stale": False,
    })
    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/triage-shadow-screen-current",
            timeout=2,
        ) as response:
            payload = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert payload["status"] == "queued"
    assert payload["lifecycle"] == "queued"
    assert payload["score_available"] is False
    assert payload["official_top2_points"] is None
