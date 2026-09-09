from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import pytest

from scripts import opencode_early_submission as publisher
from scripts import score_native_pair_early_capture_20260909 as scorer


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _panel() -> dict[str, dict]:
    return {
        f"{index:08x}": {
            "train": [{"input": [[0]], "output": [[0]]}],
            "test": [{"input": [[index % 10]]}],
        }
        for index in range(15)
    }


def _arm(tmp_path: Path, arm: str, run_id: str, *, panel_path: Path | None = None):
    panel = _panel() if panel_path is None else json.loads(panel_path.read_text())
    if panel_path is None:
        panel_path = tmp_path / "panel.json"
        _write(panel_path, panel)
    panel_sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    plan_path = tmp_path / "plans" / f"{arm}.json"
    _write(plan_path, {
        "run_id": run_id, "task_count": 15, "query_count": 15,
        "challenge_sha256": panel_sha, "query_solution_file_read": False,
    })
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    root = tmp_path / arm
    output_root = root / "capture"
    config_path = root / "CONFIG.json"
    _write(config_path, {
        "archive_root": str(tmp_path / "archive" / arm),
        "challenge_sha256": panel_sha,
        "challenges_path": str(panel_path),
        "execution_id": "v1",
        "output_root": str(output_root),
        "plan_path": str(plan_path),
        "plan_sha256": plan_sha,
        "poll_seconds": 45,
        "remote_records_path": "/remote/records.json",
        "remote_scratch_root": "/remote/scratch",
        "run_id": run_id,
        "ssh_host": "ubuntu@example",
        "ssh_key": str(tmp_path / "id_rsa"),
        "stage": "text",
        "start_marker": str(tmp_path / "STARTED"),
        "teacher_seconds": 0,
        "terminal_marker": str(tmp_path / "TERMINAL"),
    })
    (tmp_path / "id_rsa").write_text("test key\n", encoding="utf-8")
    config = scorer.load_arm_config(config_path, approved_storage_root=tmp_path)
    execution = output_root / "executions" / "v1"
    _write(execution / "EXECUTION.json", {
        "schema_version": scorer.EXECUTION_SCHEMA,
        "run_id": config.run_id, "stage": config.stage,
        "execution_id": config.execution_id,
        "config_sha256": config.config_sha256,
        "archive_root": str(config.archive_root),
        "output_root": str(config.output_root),
        "plan_path": str(config.plan_path),
        "plan_sha256": config.plan_sha256,
        "challenges_path": str(config.challenges_path),
        "challenge_sha256": config.challenge_sha256,
        "output_root": str(config.output_root), "task_count": 15,
        "query_labels_read": False, "remote_writes": False,
        "model_feedback_sent": False,
    })
    return config, panel_path, execution


def _empty_snapshot(config, panel_path: Path, execution: Path) -> Path:
    """Create a real immutable publisher checkpoint with no predictions."""
    prediction_root = execution / "predictions"
    receipt = publisher.publish_submission(
        worker_root=execution / "empty-worker",
        output_root=prediction_root,
        challenges_path=panel_path,
        run_id=config.run_id,
        run_started_unix=time.time() - 10,
    )
    return Path(receipt["submission_path"]).parent


def _solutions(tmp_path: Path, panel_path: Path) -> Path:
    panel = json.loads(panel_path.read_text())
    path = tmp_path / "solutions.json"
    _write(path, {task_id: [[[0]]] for task_id in panel})
    return path


def test_native_arm_uses_immutable_score_checkpoint_and_full_denominator(tmp_path):
    config, panel_path, execution = _arm(tmp_path, "control", "native-control")
    _empty_snapshot(config, panel_path, execution)
    result = scorer.score_arm(
        config, solutions_path=_solutions(tmp_path, panel_path), generated_unix=123.0,
    )

    assert result["status"] == "ok"
    assert result["denominator_tasks"] == 15
    assert result["generated_unix"] == 123.0
    assert len(result["curve"]) == 1
    assert result["curve"][0]["top1_points"] == 0.0
    assert result["curve"][0]["top2_points"] == 0.0
    assert result["curve"][0]["official_equivalent_top2"] == 0.0
    assert result["generation_query_labels_read"] is False
    assert result["host_solutions_read"] is True
    assert result["query_labels_read"] is True
    curve_path = execution / "HOST_SCORE_CURVE.json"
    assert json.loads(curve_path.read_text())["run_id"] == "native-control"
    assert (execution / "host_scores").is_dir()
    assert not (execution / "predictions" / "HOST_SCORE_CURVE.json").exists()
    assert not list(execution.rglob("*.tmp"))


def test_invalid_checkpoint_is_unavailable_not_a_zero_and_good_row_survives(tmp_path):
    config, panel_path, execution = _arm(tmp_path, "treatment", "native-treatment")
    good = _empty_snapshot(config, panel_path, execution)
    bad = execution / "predictions" / "snapshots" / "bad-checkpoint"
    bad.mkdir(parents=True)
    _write(bad / "COMPLETE.json", {"snapshot_id": "bad-checkpoint", "status": "complete"})

    result = scorer.score_arm(
        config, solutions_path=_solutions(tmp_path, panel_path), generated_unix=456.0,
    )

    assert result["status"] == "partial"
    assert [row["snapshot_id"] for row in result["curve"]] == [good.name]
    assert result["errors"] == [{
        "status": "unavailable", "snapshot_id": "bad-checkpoint",
        "error_type": "NativeScoreError", "error": "snapshot manifest is missing",
    }]
    assert all("top1_points" not in error and "top2_points" not in error
               for error in result["errors"])


def test_snapshot_binding_mismatch_is_rejected_before_scorer(tmp_path):
    config, panel_path, execution = _arm(tmp_path, "control", "native-control")
    checkpoint = execution / "predictions" / "snapshots" / "wrong-run"
    checkpoint.mkdir(parents=True)
    _write(checkpoint / "COMPLETE.json", {"snapshot_id": "wrong-run", "status": "complete"})
    panel = json.loads(panel_path.read_text())
    _write(checkpoint / "manifest.json", {
        "run_id": "different-run", "challenge_sha256": config.challenge_sha256,
        "expected_tasks": 15, "expected_queries": 15,
        "selection_uses_query_labels": False,
        "selection": {task_id: {} for task_id in panel},
    })
    calls = []

    def forbidden_score(**_kwargs):
        calls.append(True)
        raise AssertionError("score_checkpoint must not run on an unbound snapshot")

    result = scorer.score_arm(
        config, solutions_path=_solutions(tmp_path, panel_path),
        score_fn=forbidden_score, generated_unix=789.0,
    )

    assert calls == []
    assert result["status"] == "unavailable"
    assert result["curve"] == []
    assert result["errors"][0]["snapshot_id"] == "wrong-run"
    assert "run_id" in result["errors"][0]["error"]


def test_pair_validates_shared_panel_and_publishes_both_curves(tmp_path):
    panel_path = tmp_path / "shared-panel.json"
    _write(panel_path, _panel())
    control, _, control_execution = _arm(
        tmp_path, "control", "native-control", panel_path=panel_path,
    )
    treatment, _, treatment_execution = _arm(
        tmp_path, "treatment", "native-treatment", panel_path=panel_path,
    )
    # Both execution bindings are present; no prediction snapshots means the
    # result is explicitly unavailable rather than a fabricated zero.
    assert control_execution.is_dir() and treatment_execution.is_dir()
    result = scorer.score_native_pair(
        control.config_path, treatment.config_path,
        solutions_path=_solutions(tmp_path, panel_path),
        approved_storage_root=tmp_path, generated_unix=1000.0,
    )
    assert set(result) == {"control", "treatment"}
    assert result["control"]["status"] == "unavailable"
    assert result["treatment"]["status"] == "unavailable"
    assert result["control"]["errors"][0]["error"] == "no complete prediction checkpoints"
    assert result["treatment"]["errors"][0]["error"] == "no complete prediction checkpoints"


def test_pair_rejects_different_panel_hashes_before_writing(tmp_path):
    panel_a = tmp_path / "panel-a.json"
    panel_b = tmp_path / "panel-b.json"
    _write(panel_a, _panel())
    altered = _panel()
    altered["00000000"]["test"] = [{"input": [[9]]}]
    _write(panel_b, altered)
    control, _, _ = _arm(tmp_path, "control", "native-control", panel_path=panel_a)
    treatment, _, _ = _arm(tmp_path, "treatment", "native-treatment", panel_path=panel_b)
    with pytest.raises(scorer.NativeScoreError, match="different challenge hashes"):
        scorer.score_native_pair(
            control.config_path, treatment.config_path,
            solutions_path=_solutions(tmp_path, panel_a), approved_storage_root=tmp_path,
        )
    assert not list(tmp_path.glob("**/HOST_SCORE_CURVE.json"))
