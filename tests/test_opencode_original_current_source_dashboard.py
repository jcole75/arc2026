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
        "task_ids": [f"task-{index:02d}" for index in range(15)],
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


def test_original_current_source_projects_bound_live_score_without_changing_lifecycle(
    monkeypatch, tmp_path
):
    preparation, archive, plan = _fixture(tmp_path)
    _patch(monkeypatch, preparation, archive)
    _write(
        preparation / "bundle/challenges.json",
        {
            task_id: {"train": [], "test": [{}] * (2 if index < 2 else 1)}
            for index, task_id in enumerate(plan["task_ids"])
        },
    )
    score = {
        "schema": "opencode-eval15-live-host-score-v1",
        "run_id": RUN_ID,
        "remote_run_root": "/lambda/runs/" + RUN_ID,
        "panel_ids": plan["task_ids"],
        "public_eval_single_arm": True,
        "query_outputs_and_labels_absent_from_remote": True,
        "status": "running",
        "all_arms_frozen": False,
        "score_is_diagnostic_until_frozen": True,
        "arms": {
            "original": {
                "arm": "original",
                "status": "running",
                "panel_task_count": 15,
                "complete_tasks": 2,
                "available_query_rows": 3,
                "official_top1_points": 1.0,
                "official_top2_points": 1.5,
                "official_top1_rate": 1.0 / 15.0,
                "official_top2_rate": 1.5 / 15.0,
                "checkpoint_startup_inclusive_seconds": 12.5,
                "checkpoint_sequence": 4,
                "tokens": {
                    "available": True,
                    "exact": False,
                    "incomplete": True,
                    "prompt": 100,
                    "completion": 40,
                    "total": 140,
                },
                "task_rows": [
                    {"task_id": plan["task_ids"][0], "ready": True,
                     "top1_points": 0.5, "top2_points": 1.0},
                    {"task_id": plan["task_ids"][1], "ready": True,
                     "top1_points": 0.5, "top2_points": 0.5},
                    {"task_id": plan["task_ids"][2], "ready": False,
                     "top1_points": 0.0, "top2_points": 0.0},
                ],
            },
        },
    }
    _write(preparation / "live_score/LIVE_SCORE.json", score)

    payload = MODULE.original_current_source_snapshot()

    # The score checkpoint is visible, but there is no STARTED marker, so the
    # queue remains queued.  In particular, score complete_tasks is not a
    # lifecycle signal.
    assert payload["status"] == "queued"
    assert payload["lifecycle"] == "queued"
    assert payload["score_available"] is True
    assert payload["score_binding_valid"] is True
    assert payload["score_status"] == "interim"
    assert payload["official_top1_points"] == 1.0
    assert payload["official_top2_points"] == 1.5
    assert payload["completed_tasks"] == 2
    assert payload["completed_queries"] == 3
    assert payload["tokens"]["total"] == 140
    assert payload["tokens_per_completed_task"] == 70
    assert payload["wall_seconds_startup_inclusive"] == 12.5
    assert payload["score_receipt_path"].endswith("live_score/LIVE_SCORE.json")
    assert len(payload["arms"]) == 1
    assert payload["arms"][0]["status"] == "queued"
    assert len(payload["rows"]) == 15
    assert payload["rows"][0]["status"] == "complete"
    assert payload["rows"][0]["query_count"] == 2
    assert payload["rows"][1]["query_count"] == 2
    assert payload["rows"][2]["query_count"] == 1
    assert payload["rows"][0]["top2_points"] == 1.0
    assert payload["rows"][2]["status"] == "queued"
    assert payload["rows"][2]["top2_points"] is None

    # Even a frozen score cannot replace the explicit lifecycle markers.
    score["status"] = "complete"
    score["all_arms_frozen"] = True
    score["score_is_diagnostic_until_frozen"] = False
    score["arms"]["original"]["complete_tasks"] = 15
    _write(preparation / "live_score/LIVE_SCORE.json", score)
    frozen_score = MODULE.original_current_source_snapshot()
    assert frozen_score["status"] == "queued"
    assert frozen_score["lifecycle"] == "queued"
    assert frozen_score["arms"][0]["status"] == "queued"
    assert frozen_score["score_status"] == "final"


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
    assert "/api/opencode-original-active" in html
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
