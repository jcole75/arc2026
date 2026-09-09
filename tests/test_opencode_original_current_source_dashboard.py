"""Receipt-gated dashboard coverage for the fresh original control."""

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
    "original_current_source_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUN_ID = "opencode_original_current_source_random15_20260909"
UNIT = "arc-original-after-shadow-20260909.service"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _fixture(tmp_path: Path, *, queued: bool = True) -> tuple[Path, Path, dict]:
    preparation = tmp_path / "prepared"
    archive = tmp_path / "archive"
    plan = {
        "run_id": RUN_ID,
        "public_eval_comparison": True,
        "public_eval_single_arm": True,
        "query_solutions_deployed": False,
        "query_outputs_on_remote": False,
        "score_claimed": False,
        "arms": [{"name": "original", "policy": "original", "vision": False}],
        "model": "Qwen3.8-27B NVFP4",
        "model_id": "qwen38-nvfp4",
        "panel": "random15",
        "seed": 20260910,
        "task_count": 15,
        "query_count": 23,
        "concurrency": 15,
        "original_stage_timeout_seconds": 1200,
        "run_deadline": None,
        "challenge_sha256": "challenge",
        "source_manifest_sha256": "source",
        "predecessor": "/lambda/runs/opencode_single_call_teacher_coders_random15_20260909_importfix2",
        "local_dispatch_gate": "/media/jcole75/8T/arc2026-runs/opencode_task_triage_shadow_queue_20260909_v3",
    }
    _write(preparation / "bundle/PLAN.json", plan)
    _write(preparation / "GATE_STATUS.json", {"state": "waiting", "gpu_started_by_gate": False})
    if queued:
        _write(preparation / "LOCAL_QUEUE_RECEIPT.json", {
            "unit": UNIT,
            "pid": os.getpid(),
            "plan_sha256": hashlib.sha256((preparation / "bundle/PLAN.json").read_bytes()).hexdigest(),
            "state": "queued_local_gate",
            "remote_model_started": False,
        })
    return preparation, archive, plan


def _patch(monkeypatch, preparation: Path, archive: Path) -> None:
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_PREPARATION", preparation)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_CONTROL", preparation)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_ARCHIVE", archive)


def test_original_current_source_is_prepared_without_local_queue_receipt(monkeypatch, tmp_path):
    preparation, archive, _ = _fixture(tmp_path, queued=False)
    _patch(monkeypatch, preparation, archive)

    payload = MODULE.original_current_source_snapshot()

    assert payload["status"] == "prepared"
    assert payload["lifecycle"] == "prepared"
    assert payload["queue_receipt_valid"] is False
    assert payload["official_top1_points"] is None
    assert payload["official_top2_points"] is None
    assert payload["historical_match_claim"] is False


def test_original_current_source_queue_is_scoreless_and_gate_bound(monkeypatch, tmp_path):
    preparation, archive, plan = _fixture(tmp_path)
    _patch(monkeypatch, preparation, archive)

    payload = MODULE.original_current_source_snapshot()

    assert payload["status"] == "queued"
    assert payload["lifecycle"] == "queued"
    assert payload["queue_state"] == "queued_local_gate"
    assert payload["gate_state"] == "waiting"
    assert payload["remote_model_started"] is False
    assert payload["source"]["policy"] == "original"
    assert payload["source"]["stage_timeout_seconds"] == 1200
    assert payload["source"]["run_deadline"] is None
    assert payload["completed_tasks"] is None
    assert payload["official_top2_points"] is None
    assert payload["predecessor"].endswith("single_call_teacher_coders_random15_20260909_importfix2")
    assert payload["plan_sha256"] == hashlib.sha256((preparation / "bundle/PLAN.json").read_bytes()).hexdigest()


def test_original_current_source_running_and_terminal_markers_are_authoritative(monkeypatch, tmp_path):
    preparation, archive, _ = _fixture(tmp_path)
    _patch(monkeypatch, preparation, archive)
    archive.mkdir(parents=True, exist_ok=True)
    (archive / "STARTED").write_text("\n")
    running = MODULE.original_current_source_snapshot()
    assert running["status"] == "running"
    assert running["lifecycle"] == "running"

    (archive / "STARTED").unlink()
    (archive / "COMPLETED").write_text("\n")
    terminal = MODULE.original_current_source_snapshot()
    assert terminal["status"] == "complete"
    assert terminal["lifecycle"] == "terminal"
    assert terminal["state"]["final"] is True
    assert terminal["official_top1_points"] is None


def test_original_current_source_http_route_and_ui_are_registered():
    source = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    html = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "/api/opencode-original-current-source-random15" in source
    assert "/api/opencode-original-current-source-random15" in html
    assert "Fresh original policy · current matched source" in html
    assert "usual 1200-second stage limits" in html


def test_original_current_source_http_route_returns_queued_state(monkeypatch, tmp_path):
    preparation, archive, _ = _fixture(tmp_path)
    _patch(monkeypatch, preparation, archive)
    monkeypatch.setattr(MODULE, "_receipt_process_evidence", lambda receipt, expected: {
        "status": "running", "pid": 1234, "evidence": "proc_command_bound", "stale": False,
    })
    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/opencode-original-current-source-random15",
            timeout=2,
        ) as response:
            payload = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert payload["status"] == "queued"
    assert payload["score_available"] is False
    assert payload["official_top2_points"] is None
