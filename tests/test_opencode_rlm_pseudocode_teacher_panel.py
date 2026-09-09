import argparse
import json
from pathlib import Path
import threading
import time

import pytest
from scripts import run_opencode_rlm_pseudocode_teacher_panel as panel_runner
from scripts.opencode_rlm_pseudocode_handoff import HandoffError, load_handoff, sha256_bytes


PANEL = {
    "task-b": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]},
    "task-a": {"train": [{"input": [[1]], "output": [[0]]}], "test": [{"input": [[3]]}]},
    "task-c": {"train": [{"input": [[2]], "output": [[3]]}], "test": [{"input": [[4]]}]},
}


def _args(output: Path, *, concurrency=15):
    return argparse.Namespace(
        output=output,
        base_url="http://127.0.0.1:8000/v1",
        model_id="teacher-27b",
        model_family="Qwen3.8-27B",
        seed=20260909,
        concurrency=concurrency,
        context_size=65536,
        output_limit=32768,
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        stage_timeout=None,
    )


def _fake_runner(monkeypatch, *, failed=None, dirty=None):
    active = 0
    maximum = 0
    lock = threading.Lock()
    captured = []
    failed = set(failed or ())
    dirty = set(dirty or ())

    def run_teacher_task(task_id, task, args, *, protocol):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
            captured.append((task_id, args.context_size, args.output_limit, args.stage_timeout, protocol))
        try:
            time.sleep(0.01)
            task_root = Path(args.output) / task_id
            workspace = task_root / "workspace"
            workspace.mkdir(parents=True)
            if task_id in failed:
                return {
                    "schema": "opencode-rlm-pseudocode-teacher-task-v1",
                    "task_id": task_id,
                    "started_unix": time.time() - 0.01,
                    "finished_unix": time.time(),
                    "seconds": 0.01,
                    "status": "failed",
                    "error": "synthetic teacher failure",
                    "teacher_artifact": None,
                    "partial_teacher_artifact": None,
                    "stage": None,
                    "protocol_audit": None,
                    "workspace": str(workspace),
                    "workspace_preflight": None,
                    "runtime_hashes": None,
                    "host_fixture": None,
                    "protected_fixture_mutations": None,
                    "query_inputs_visible_to_teacher": True,
                    "query_inputs_in_workspace": False,
                    "query_execution_by_adapter": False,
                    "query_labels_deployed": False,
                    "query_outputs_available": False,
                    "source_code_in_handoff": False,
                }
            text = f"For task {task_id}, reverse each row while preserving dimensions and colors.\n"
            pseudo = workspace / "pseudocode.txt"
            pseudo.write_text(text, encoding="utf-8")
            (workspace / "rlm_config.json").write_text("{}\n", encoding="utf-8")
            if task_id == "task-a":
                (workspace / "rlm_calls.jsonl").write_text('{"event":"finished"}\n', encoding="utf-8")
            prompt_hash = sha256_bytes(f"prompt-{task_id}".encode())
            (task_root / "settings.json").write_text(
                json.dumps({"prompt_sha256": prompt_hash}) + "\n", encoding="utf-8"
            )
            result = {
                "schema": "opencode-rlm-pseudocode-teacher-task-v1",
                "task_id": task_id,
                "started_unix": time.time() - 0.01,
                "finished_unix": time.time(),
                "seconds": 0.01,
                "status": "complete",
                "error": None,
                "teacher_artifact": {
                    "path": str(pseudo),
                    "sha256": sha256_bytes(text.encode()),
                    "bytes": len(text.encode()),
                    "handoff_source": "pseudocode.txt_only",
                    "query_labels_deployed": False,
                    "query_outputs_available": False,
                    "validated": True,
                },
                "partial_teacher_artifact": None,
                "stage": {
                    "name": "pseudocode_teacher",
                    "seconds": 0.01,
                    "model_result": {
                        "returncode": 0,
                        "timed_out": False,
                        "error": None,
                        "stop_reason": None,
                        "stopped_after_artifact": False,
                        "stopped_after_step_cap": False,
                        "stopped_after_unmodified_step_cap": False,
                        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                        "usage_accounting": {
                            "scope": "completed_steps_only",
                            "interrupted_generation_tokens_included": False,
                        },
                    },
                },
                "protocol_audit": {"protocol_clean": task_id not in dirty},
                "workspace": str(workspace),
                "workspace_preflight": {"passed": True},
                "runtime_hashes": {"rlm_config_sha256": sha256_bytes(b"{}\n")},
                "host_fixture": {},
                "protected_fixture_mutations": [],
                "query_inputs_visible_to_teacher": True,
                "query_inputs_in_workspace": False,
                "query_execution_by_adapter": False,
                "query_labels_deployed": False,
                "query_outputs_available": False,
                "source_code_in_handoff": False,
            }
            return result
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(panel_runner.teacher, "run_teacher_task", run_teacher_task)
    return captured, lambda: maximum


def test_panel_runs_concurrently_persists_records_and_freezes_common_handoff(tmp_path, monkeypatch):
    captured, maximum = _fake_runner(monkeypatch)
    panel_bytes = (json.dumps(PANEL, sort_keys=True, separators=(",", ":")) + "\n").encode()
    panel_path = tmp_path / "challenges.json"
    panel_path.write_bytes(panel_bytes)

    result = panel_runner.run_teacher_panel(panel_path, _args(tmp_path / "run", concurrency=2), protocol=object())

    assert result["status"] == "complete"
    assert result["requested_concurrency"] == 2
    assert result["effective_concurrency"] == 2
    assert maximum() <= 2
    assert len(captured) == 3
    assert all(row[1:4] == (65536, 32768, None) for row in captured)
    handoff = load_handoff(tmp_path / "run" / "handoff.json", panel_bytes)
    assert handoff["coverage"] == 3
    assert handoff["query_outputs_available"] is False
    assert sorted((tmp_path / "run" / "records").glob("*.json"))
    records = json.loads((tmp_path / "run" / "records.json").read_text())
    assert sorted(records["tasks"]) == sorted(PANEL)
    assert all(record["status"] == "complete" for record in records["tasks"].values())
    assert isinstance(records["teacher_tasks_finished_unix"], float)
    assert "panel_finished_unix" not in records
    panel_result = json.loads((tmp_path / "run" / "panel_result.json").read_text())
    assert (
        panel_result["teacher_tasks_finished_unix"]
        <= panel_result["handoff_frozen_unix"]
        <= panel_result["panel_finished_unix"]
    )
    assert panel_result["runtime_gates"]["starts_model_server"] is False
    for record in records["tasks"].values():
        token_record = record["token_record"]
        assert token_record["helper_usage_included"] is False
        assert token_record["root_completed_steps"] == {
            "prompt_tokens": 10,
            "completion_tokens": 20,
        }
        assert token_record["root_usage_accounting"] == {
            "scope": "completed_steps_only",
            "interrupted_generation_tokens_included": False,
        }
    assert json.loads((tmp_path / "run" / "panel_state.json").read_text())["status"] == "complete"


def test_panel_retains_failed_task_and_never_publishes_partial_handoff(tmp_path, monkeypatch):
    _fake_runner(monkeypatch, failed={"task-b"})
    panel_bytes = json.dumps(PANEL, sort_keys=True).encode()
    result = panel_runner.run_teacher_panel(panel_bytes, _args(tmp_path / "run"), protocol=object())

    assert result["status"] == "failed"
    assert result["handoff"] is None
    assert not (tmp_path / "run" / "handoff.json").exists()
    records = json.loads((tmp_path / "run" / "records.json").read_text())
    assert records["tasks"]["task-b"]["status"] == "failed"
    assert (tmp_path / "run" / "records" / "task-b.json").is_file()
    assert "teacher panel cannot be promoted" in result["error"]


def test_dirty_protocol_result_blocks_handoff_even_with_valid_text(tmp_path, monkeypatch):
    _fake_runner(monkeypatch, dirty={"task-c"})
    result = panel_runner.run_teacher_panel(json.dumps(PANEL).encode(), _args(tmp_path / "run"), protocol=object())

    assert result["status"] == "failed"
    assert result["handoff"] is None
    assert not (tmp_path / "run" / "handoff.json").exists()
    assert "protocol audit not clean" in result["error"]


def test_panel_rejects_query_labels_before_creating_output(tmp_path, monkeypatch):
    captured, _ = _fake_runner(monkeypatch)
    labeled = json.loads(json.dumps(PANEL))
    labeled["task-a"]["test"][0]["output"] = [[9]]

    with pytest.raises(HandoffError, match="query label"):
        panel_runner.run_teacher_panel(json.dumps(labeled).encode(), _args(tmp_path / "run"), protocol=object())
    assert not (tmp_path / "run").exists()
    assert captured == []


def test_panel_rejects_reuse_of_nonempty_output(tmp_path, monkeypatch):
    _fake_runner(monkeypatch)
    output = tmp_path / "run"
    output.mkdir()
    (output / "old").write_text("preserve\n")
    with pytest.raises(HandoffError, match="already contains"):
        panel_runner.run_teacher_panel(json.dumps(PANEL).encode(), _args(output), protocol=object())
