from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import scripts.opencode_tail_task_checkpoints as checkpoint_module
from scripts.opencode_tail_task_checkpoints import (
    SCHEMA,
    TailCheckpointError,
    aggregate_tail_task_checkpoints,
    aggregate_task_checkpoint,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _job(tmp_path: Path, arm: str, task_id: str, *, job_id: str | None = None) -> Path:
    root = tmp_path / "jobs" / arm / task_id
    root.mkdir(parents=True)
    manifest = {
        "schema": "opencode-shared-server-supervisor-v1",
        "job_id": job_id or f"run:{arm}:{task_id}",
        "experiment_id": "tail-run",
        "arm": arm,
        "task_id": task_id,
        "model_identity": "qwen38-nvfp4",
        "server_fingerprint": "f" * 64,
        "argv": ["python", "solver.py"],
        "proxy_argv": [],
        "output_root": str(root.resolve()),
        "proxy_ready_file": None,
        "capture_drain_file": str((root / "capture_drain.json").resolve()),
    }
    (root / "JOB_REGISTERED.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _write_pair(root: Path, submission: dict, rows: list[dict], sequence: int = 1) -> None:
    pilot = root / "pilot"
    pilot.mkdir(exist_ok=True)
    canonical_sha = hashlib.sha256(_canonical(submission)).hexdigest()
    records = {
        "format_version": 1,
        "metadata": {
            "checkpoint_sequence": sequence,
            "last_checkpoint_submission_sha256": canonical_sha,
            "last_checkpoint_record_count": len(rows),
        },
        "records": rows,
    }
    (pilot / "submission.json").write_text(json.dumps(submission), encoding="utf-8")
    (pilot / "records.json").write_text(json.dumps(records), encoding="utf-8")


def _row(task_id: str, index: int) -> dict:
    return {
        "task_id": task_id,
        "test_index": index,
        "attempt_1": None,
        "attempt_2": None,
        "status": "ok",
    }


def test_projects_only_registered_task_and_discards_full_panel_placeholders(tmp_path):
    root = _job(tmp_path, "text_reference", "task-a")
    submission = {
        "task-a": [
            {"attempt_1": [[1]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task-b": [{"attempt_1": [[9]], "attempt_2": [[8]]}],
    }
    _write_pair(root, submission, [_row("task-a", 0), _row("task-a", 1), _row("task-b", 0)])

    result = aggregate_task_checkpoint(root)

    assert result["status"] == "complete"
    assert result["identity"]["task_id"] == "task-a"
    payload = json.loads(Path(result["checkpoint_path"]).read_text(encoding="utf-8"))
    assert payload["schema"] == SCHEMA
    assert payload["identity"]["job_id"] == "run:text_reference:task-a"
    assert payload["predictions"] == [
        {"attempt_1": [[1]], "attempt_2": None},
        {"attempt_1": None, "attempt_2": None},
    ]
    assert "task-b" not in json.dumps(payload, sort_keys=True)
    assert payload["available_queries"] == 1

    repeated = aggregate_task_checkpoint(root)
    assert repeated["checkpoint_id"] == result["checkpoint_id"]
    assert len(list((root / "pilot/task_checkpoints").glob("*.json"))) == 2


def test_aggregates_multiple_arms_to_separate_identity_bound_outputs(tmp_path):
    first = _job(tmp_path, "text_reference", "task-a")
    second = _job(tmp_path, "vision_backfill", "task-b")
    _write_pair(first, {"task-a": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}, [_row("task-a", 0)])
    _write_pair(
        second,
        {
            "task-a": [{"attempt_1": [[7]], "attempt_2": [[8]]}],
            "task-b": [{"attempt_1": [[3]], "attempt_2": [[0]]}],
        },
        [_row("task-b", 0)],
    )

    results = aggregate_tail_task_checkpoints(tmp_path / "jobs", output_root=tmp_path / "aggregated")

    assert len(results) == 2
    assert {item["identity"]["arm"] for item in results} == {"text_reference", "vision_backfill"}
    assert {item["identity"]["task_id"] for item in results} == {"task-a", "task-b"}
    for item in results:
        payload = json.loads(Path(item["checkpoint_path"]).read_text(encoding="utf-8"))
        assert payload["identity"] == item["identity"]
        assert Path(item["checkpoint_path"]).parent.parent.parent == tmp_path / "aggregated"


def test_torn_or_mismatched_source_preserves_last_immutable_checkpoint(tmp_path):
    root = _job(tmp_path, "text_reference", "task-a")
    first_submission = {"task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    _write_pair(root, first_submission, [_row("task-a", 0)], sequence=1)
    first = aggregate_task_checkpoint(root)
    checkpoint_dir = root / "pilot/task_checkpoints"
    first_files = sorted(checkpoint_dir.glob("*.json"))

    # A writer-visible partial JSON must not replace the accepted immutable
    # task checkpoint.
    (root / "pilot/submission.json").write_text('{"task-a":', encoding="utf-8")
    not_ready = aggregate_task_checkpoint(root)
    assert not_ready["status"] == "not_ready"
    assert not_ready["reason"] == "pilot_pair_missing_torn_or_invalid"
    assert not_ready["last_checkpoint_path"] == str(first["checkpoint_path"])
    assert sorted(checkpoint_dir.glob("*.json")) == first_files

    second_submission = {"task-a": [{"attempt_1": [[2]], "attempt_2": [[0]]}]}
    _write_pair(root, second_submission, [_row("task-a", 0)], sequence=2)
    second = aggregate_task_checkpoint(root)
    assert second["checkpoint_id"] != first["checkpoint_id"]
    assert len(list(checkpoint_dir.glob("*.json"))) == 4
    assert Path(first["checkpoint_path"]).is_file()
    assert Path(second["checkpoint_path"]).is_file()


def test_stale_checkpoint_binding_is_rejected_without_publication(tmp_path):
    root = _job(tmp_path, "text_reference", "task-a")
    submission = {"task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    _write_pair(root, submission, [_row("task-a", 0)])
    records_path = root / "pilot/records.json"
    records = json.loads(records_path.read_text(encoding="utf-8"))
    records["metadata"]["last_checkpoint_submission_sha256"] = "0" * 64
    records_path.write_text(json.dumps(records), encoding="utf-8")

    result = aggregate_task_checkpoint(root)

    assert result["status"] == "not_ready"
    assert result["reason"] == "checkpoint_submission_binding_mismatch"
    assert not (root / "pilot/task_checkpoints").exists()


def test_registered_identity_mismatch_is_rejected_before_reading_other_tasks(tmp_path):
    root = _job(tmp_path, "text_reference", "task-a")
    manifest_path = root / "JOB_REGISTERED.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["task_id"] = "task-b"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _write_pair(
        root,
        {"task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}], "task-b": [{"attempt_1": [[9]], "attempt_2": [[8]]}]},
        [_row("task-a", 0), _row("task-b", 0)],
    )

    with pytest.raises(TailCheckpointError, match="identity"):
        aggregate_task_checkpoint(root)


def test_assigned_task_with_only_other_task_predictions_never_publishes_them(tmp_path):
    root = _job(tmp_path, "text_reference", "task-a")
    _write_pair(
        root,
        {
            "task-a": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
            "task-b": [{"attempt_1": [[4]], "attempt_2": [[5]]}],
        },
        [_row("task-b", 0)],
    )

    result = aggregate_task_checkpoint(root)

    assert result["status"] == "not_ready"
    assert result["reason"] == "assigned_task_has_no_nonplaceholder_prediction"
    assert not (root / "pilot/task_checkpoints").exists()


def test_full_native_record_metadata_preserves_legitimate_black_one_by_one_grid(tmp_path):
    """[[0]] is valid when the native record marks it as a candidate."""

    root = _job(tmp_path, "text_reference", "task-a")
    black = [[0]]
    submission = {"task-a": [{"attempt_1": black, "attempt_2": black}]}
    row = {
        "task_id": "task-a",
        "task_group_id": "task-a",
        "test_index": 0,
        "attempt_1": black,
        "attempt_2": None,
        "attempt_1_source": "final_code",
        "attempt_2_source": None,
        "pred": black,
        "pred_shape": [1, 1],
        "code_candidate_final": black,
        "precommit_answer": None,
        "committed_candidate": True,
        "submission_candidate_available": True,
    }
    _write_pair(root, submission, [row])

    result = aggregate_task_checkpoint(root)

    assert result["status"] == "complete"
    payload = json.loads(Path(result["checkpoint_path"]).read_text(encoding="utf-8"))
    assert payload["predictions"] == [{"attempt_1": black, "attempt_2": None}]
    assert payload["available_queries"] == 1


def test_foreign_last_checkpoint_is_not_attached_from_custom_output_root(tmp_path):
    first = _job(tmp_path, "text_reference", "task-a")
    second = _job(tmp_path, "vision_backfill", "task-b")
    shared = tmp_path / "shared-checkpoints"
    _write_pair(
        first,
        {"task-a": [{"attempt_1": [[4]], "attempt_2": [[0]]}]},
        [_row("task-a", 0)],
    )
    first_result = aggregate_task_checkpoint(first, output_root=shared)
    assert first_result["status"] == "complete"

    _write_pair(
        second,
        {"task-b": [{"attempt_1": [[0]], "attempt_2": [[0]]}]},
        [_row("task-b", 0)],
    )
    second_result = aggregate_task_checkpoint(second, output_root=shared)

    assert second_result["status"] == "not_ready"
    assert second_result["reason"] == "assigned_task_has_no_nonplaceholder_prediction"
    assert second_result["last_checkpoint_path"] is None


def test_pair_must_remain_byte_stable_between_projection_and_publication(tmp_path, monkeypatch):
    root = _job(tmp_path, "text_reference", "task-a")
    initial = {"task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    _write_pair(root, initial, [_row("task-a", 0)], sequence=1)
    original_project = checkpoint_module._project_task

    def project_then_update(identity, submission, records, submission_raw, records_raw):
        result = original_project(identity, submission, records, submission_raw, records_raw)
        updated = {"task-a": [{"attempt_1": [[2]], "attempt_2": [[0]]}]}
        _write_pair(root, updated, [_row("task-a", 0)], sequence=2)
        return result

    monkeypatch.setattr(checkpoint_module, "_project_task", project_then_update)
    result = checkpoint_module.aggregate_task_checkpoint(root)

    assert result["status"] == "not_ready"
    assert result["reason"] == "pilot_pair_changed_during_projection"
    assert not (root / "pilot/task_checkpoints").exists()
