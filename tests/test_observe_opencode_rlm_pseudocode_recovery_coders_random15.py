import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import observe_opencode_rlm_pseudocode_recovery_coders_random15 as observer


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _candidate(archive: Path, *, stage: str = "coder27", include_unexpected: bool = False):
    output = archive / stage / "output"
    output.mkdir(parents=True, exist_ok=True)
    submission = {
        "a": [{"attempt_1": [[1]], "attempt_2": [[2]]}],
        "b": [{"attempt_1": [[0]], "attempt_2": [[2]]}],
    }
    rows = [
        {"task_id": "a", "test_index": 0, "status": "complete", "usage": {"prompt_tokens": 11, "completion_tokens": 3}},
        {"task_id": "b", "test_index": 0, "status": "complete", "usage": {"prompt_tokens": 13, "completion_tokens": 5}},
    ]
    if include_unexpected:
        submission["excluded"] = [{"attempt_1": [[1]], "attempt_2": [[1]]}]
        rows.append({"task_id": "excluded", "test_index": 0, "status": "complete"})
    canonical = json.dumps(submission, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    records = {"metadata": {
        "checkpoint_sequence": 1,
        "last_checkpoint_submission_sha256": hashlib.sha256(canonical).hexdigest(),
        "last_checkpoint_record_count": len(rows),
    }, "records": rows}
    _write_json(output / "submission.json", submission)
    _write_json(output / "records.json", records)
    _write_json(archive / stage / "STATUS.json", {"state": "complete", "outcome": "complete"})
    _write_json(archive / stage / "CLOCK.json", {
        "container_create_invoked_unix": 110,
        "generation_started_unix": 120,
        "generation_finished_unix": 180,
        "completed_unix": 180,
    })


def test_recovery_scores_original_denominator_and_charges_teacher(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "STARTED").write_text("100\n")
    _candidate(archive)
    original = {
        key: {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
        for key in ("a", "b", "excluded")
    }
    solutions = {"a": [[[1]]], "b": [[[2]]], "excluded": [[[1]]]}
    recovery = {
        "excluded_task_ids": ["excluded"],
        "teacher_startup_inclusive_seconds": 3964.9109160900116,
    }
    receipt = observer._score_recovery_stage(
        "coder27", archive / "coder27", archive=archive,
        original_task_ids=["a", "b", "excluded"], cohort_task_ids=["a", "b"],
        original_challenges=original, solutions=solutions, run_started_unix=100,
        observed_unix=200, recovery=recovery,
    )
    assert receipt is not None
    assert receipt["full_denominator_top1_points"] == 1.0
    assert receipt["full_denominator_top2_points"] == 2.0
    # The excluded task is a zero on the three-task denominator, so this is a
    # conditional recovery-final diagnostic rather than a 2/2 official run.
    _curve, merged, sidecar = observer._checkpoint_receipt(archive, "coder27")
    assert merged["recovery_final"] is True
    assert merged["official_equivalent_top2_points"] == 2.0
    assert merged["original_task_denominator"] == 3
    assert merged["excluded_task_ids"] == ["excluded"]
    assert sidecar["arm_charged_elapsed_seconds"] == 4034.9109160900116


def test_terminal_recovery_arm_is_complete_before_root_terminal(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "STARTED").write_text("100\n")
    _candidate(archive)
    original = {
        key: {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
        for key in ("a", "b", "excluded")
    }
    solutions = {"a": [[[1]]], "b": [[[2]]], "excluded": [[[1]]]}
    recovery = {
        "excluded_task_ids": ["excluded"],
        "teacher_startup_inclusive_seconds": 30,
    }
    observer._score_recovery_stage(
        "coder27", archive / "coder27", archive=archive,
        original_task_ids=["a", "b", "excluded"], cohort_task_ids=["a", "b"],
        original_challenges=original, solutions=solutions, run_started_unix=100,
        observed_unix=200, recovery=recovery,
    )
    _write_json(archive / "coder27" / "STATUS.json", {
        "state": "terminal", "outcome": "complete", "observed_unix": 200,
    })
    stage = observer._stage_projection(
        "coder27", archive / "coder27", archive=archive,
        original_task_ids=["a", "b", "excluded"], cohort_task_ids=["a", "b"],
        original_challenges=original, terminal=False, run_started_unix=100,
        run_end_unix=None, observed_unix=200, recovery=recovery,
    )
    assert stage["recovery_final"] is True
    assert stage["status"] == "complete"
    assert stage["completed_tasks"] == 2
    assert stage["score_status"] == "final_recovery_cohort"


def test_recovery_observer_rsync_allowlist_contains_coders_only(tmp_path, monkeypatch):
    key = tmp_path / "id"
    key.write_text("key\n")
    calls = []
    monkeypatch.setattr(observer.subprocess, "run", lambda command, **kwargs: (calls.append(command), SimpleNamespace(returncode=0))[1])
    observer._rsync_recovery_named(
        remote_host="ubuntu@example", remote_port=22, ssh_key=key,
        remote_root="/lambda/run", archive_root=tmp_path / "archive",
    )
    command = calls[0]
    assert "coder27/output/records.json.pending" in command
    assert "coder9/output/records.json.pending" in command
    assert not any("teacher27" in item for item in command)


def test_recovery_rejects_unexpected_excluded_prediction_before_scoring(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "STARTED").write_text("100\n")
    _candidate(archive, include_unexpected=True)
    original = {
        key: {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
        for key in ("a", "b", "excluded")
    }
    with pytest.raises(ValueError, match="non-cohort task IDs"):
        observer._score_recovery_stage(
            "coder27", archive / "coder27", archive=archive,
            original_task_ids=["a", "b", "excluded"], cohort_task_ids=["a", "b"],
            original_challenges=original,
            solutions={"a": [[[1]]], "b": [[[2]]], "excluded": [[[1]]]},
            run_started_unix=100, observed_unix=200,
            recovery={"excluded_task_ids": ["excluded"], "teacher_startup_inclusive_seconds": 30},
        )
    assert not (archive / "host_observer").exists()


def test_remote_binding_rejects_a_stale_plan_digest(tmp_path):
    plan = tmp_path / "PLAN.json"
    plan.write_text("frozen-plan\n")
    archive = tmp_path / "archive"
    archive.mkdir()
    _write_json(archive / "DISPATCH_RECEIPT.json", {
        "schema": "opencode-recovery-coder-dispatch-v1",
        "run_id": observer.RUN_ID,
        "plan_sha256": "0" * 64,
        "remote_output": "/remote/recovery",
        "query_labels_deployed": False,
    })
    _write_json(archive / "REMOTE_QUEUE_VALIDATION.json", {
        "schema": "opencode-rlm-pseudocode-crossmodel-queue-v1",
        "run_id": observer.RUN_ID,
        "plan_sha256": "0" * 64,
        "query_labels_deployed": False,
        "official_score_claimed": False,
        "recovery_cohort": {
            "original_task_denominator": 15,
            "coder_cohort_tasks": 14,
            "excluded_task_ids": ["excluded"],
            "handoff_sha256": "a" * 64,
            "teacher_startup_inclusive_seconds": 30,
        },
    })
    recovery = {
        "original_task_denominator": 15,
        "coder_cohort_tasks": 14,
        "excluded_task_ids": ["excluded"],
        "handoff_sha256": "a" * 64,
        "teacher_startup_inclusive_seconds": 30,
    }
    with pytest.raises(ValueError, match="plan SHA-256 mismatch"):
        observer._validate_remote_binding(
            archive=archive, plan_path=plan, remote_run_root="/remote/recovery",
            run_id=observer.RUN_ID, recovery=recovery,
        )


def test_frozen_staged_bundle_validates_original_denominator():
    bundle = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/bundle")
    if not (bundle / "PLAN.json").is_file():
        return
    plan, cohort, original, cohort_ids, original_ids, recovery = observer.validate_recovery_binding(bundle / "PLAN.json")
    assert plan["run_id"] == observer.RUN_ID
    assert len(cohort_ids) == 14
    assert len(original_ids) == 15
    assert recovery["excluded_task_ids"] == ["dd6b8c4b"]
    assert recovery["teacher_startup_inclusive_seconds"] > 3900
