from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "encoding_dashboard_local9b_helper",
    Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py",
)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    control = tmp_path / "control"
    archive = tmp_path / "archive"
    _write(
        archive / "PLAN.json",
        {
            "status": "prepared",
            "run_id": "helper-test",
            "task_ids": ["task-a"],
            "expected_total_calls": 2,
            "concurrency": 3,
            "waves": [
                {"name": "wall90", "helper_wall_seconds": 90.0},
                {"name": "uncapped", "helper_wall_seconds": None},
            ],
        },
    )
    _write(archive / "SERVER_PLAN.json", {"model": "Qwen3.5-9B Q4_K_M", "gpu": "local RTX3090"})
    _write(archive / "SERVER_READY.json", {"ready_unix": 10, "server_pid": 999999})
    task_root = archive / "waves" / "wall90" / "tasks" / "task-a"
    _write(
        task_root / "rlm_calls.jsonl",
        {"event": "finished", "error": "HTTPError: 429", "seconds": 1.25, "usage": {}},
    )
    return control, archive


def test_helper_delivery_snapshot_is_artifact_lifecycle_not_prepared_plan(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_RUN_ID", "helper-test")

    snapshot = module.local9b_helper_delivery_snapshot()

    assert snapshot["visible"] is True
    assert snapshot["status"] == "incomplete"
    assert snapshot["scope"] == "PUBLIC TRAINING"
    assert snapshot["classification"] == "helper delivery test"
    assert snapshot["score_available"] is False
    assert snapshot["official_top2_points"] is None
    assert snapshot["source"]["query_inputs_used"] is False
    assert snapshot["waves"][0]["status"] == "complete_with_failures"
    assert snapshot["rows"][0]["status"] == "failed_unreceipted"
    assert snapshot["rows"][0]["content_delivery"] == "error"


def test_helper_delivery_card_and_route_are_present():
    html = (Path(__file__).parents[1] / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    server = (Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py").read_text(encoding="utf-8")
    assert 'id="local9b-helper-delivery-section" hidden' in html
    assert 'id="local9b-helper-nav"' in html
    assert "/api/local9b-helper-delivery" in html
    assert "/api/local9b-helper-delivery" in server
    assert "no public-evaluation accuracy" in html.lower()


def test_helper_delivery_prefers_verified_corrected_attempt_and_sums_usage(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path)
    corrected = archive / "corrected"
    _write(
        archive / "CORRECTED_ATTEMPT_POINTER.json",
        {
            "corrected_root": str(corrected),
            "status": "completed",
            "result_sha256": "fixture-result",
        },
    )
    _write(
        corrected / "PLAN.json",
        {
            "run_id": "helper-test",
            "task_ids": ["task-a"],
            "expected_total_calls": 2,
            "concurrency": 3,
            "waves": [
                {"name": "wall90", "helper_wall_seconds": 90.0},
                {"name": "uncapped", "helper_wall_seconds": None},
            ],
        },
    )
    _write(
        corrected / "RESULT.json",
        {"run_id": "helper-test", "status": "completed"},
    )
    corrected_task = corrected / "waves" / "wall90" / "tasks" / "task-a"
    _write(
        corrected_task / "TASK_RECEIPT.json",
        {
            "elapsed_seconds": 2.0,
            "finished_event": {
                "complete_answer_delivered": True,
                "response_complete": True,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
            },
        },
    )
    monkeypatch.setattr(module, "LOCAL9B_HELPER_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_RUN_ID", "helper-test")

    snapshot = module.local9b_helper_delivery_snapshot()

    assert snapshot["status"] == "completed"
    assert snapshot["source"]["corrected_attempt"] is True
    assert snapshot["source"]["archive_root"] == str(corrected)
    assert snapshot["finished_calls"] == 1
    assert snapshot["usage"]["available"] is True
    assert snapshot["usage"]["values"]["total_tokens"] == 12


def test_response_complete_without_final_content_is_not_delivery(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path)
    task_root = archive / "waves" / "wall90" / "tasks" / "task-a"
    _write(
        task_root / "TASK_RECEIPT.json",
        {
            "elapsed_seconds": 2.0,
            "finished_event": {
                "complete_answer_delivered": False,
                "response_complete": True,
                "content_characters": 0,
                "finish_reason": "length",
            },
        },
    )
    monkeypatch.setattr(module, "LOCAL9B_HELPER_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_RUN_ID", "helper-test")

    snapshot = module.local9b_helper_delivery_snapshot()

    row = snapshot["rows"][0]
    assert row["status"] == "finished_incomplete"
    assert row["content_delivery"] == "incomplete"


def test_token_budget_snapshot_reuses_helper_projection_with_distinct_caps(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path)
    _write(
        archive / "PLAN.json",
        {
            "run_id": "token-test",
            "task_ids": ["task-a"],
            "expected_total_calls": 2,
            "concurrency": 3,
            "token_caps": {"wall90": 8192, "uncapped": 32768},
            "waves": [
                {"name": "wall90", "helper_wall_seconds": None},
                {"name": "uncapped", "helper_wall_seconds": None},
            ],
        },
    )
    monkeypatch.setattr(module, "LOCAL9B_HELPER_TOKEN_ARCHIVE", archive)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_TOKEN_CONTROL", control)
    monkeypatch.setattr(module, "LOCAL9B_HELPER_TOKEN_RUN_ID", "token-test")

    snapshot = module.local9b_helper_token_budget_snapshot()

    assert snapshot["run"] == "local9b_helper_token_budget"
    assert snapshot["classification"] == "helper token-budget diagnostic"
    assert snapshot["score_available"] is False
    assert [wave["token_cap"] for wave in snapshot["waves"]] == [8192, 32768]
    assert snapshot["token_budget"]["distinct_caps"] == [8192, 32768]


def test_token_budget_card_and_route_are_present():
    html = (Path(__file__).parents[1] / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    server = (Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py").read_text(encoding="utf-8")
    assert 'id="local9b-helper-token-budget-section" hidden' in html
    assert 'id="local9b-helper-token-budget-nav"' in html
    assert "/api/local9b-helper-token-budget" in html
    assert "/api/local9b-helper-token-budget" in server
    assert "token-budget diagnostic" in html


def test_repl_process_binding_accepts_python_repl_and_rejects_other_workspace(tmp_path):
    task_root = tmp_path / "waves" / "cap8192" / "tasks" / "task-a"
    task_root.mkdir(parents=True)
    command = f"/usr/bin/python3 {task_root / 'arc_training_repl.py'} --server"

    running = module._helper_repl_state(123, task_root, command=command)
    mismatch = module._helper_repl_state(
        123,
        task_root,
        command=f"/usr/bin/python3 {tmp_path / 'other' / 'arc_training_repl.py'} --server",
    )

    assert running == {"status": "running", "pid": 123, "evidence": "repl_command_bound"}
    assert mismatch["status"] == "mismatch"
    assert mismatch["evidence"] == "repl_workspace_mismatch"
