import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as observer


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _fixture(tmp_path: Path, *, final=False):
    control = tmp_path / "control"
    bundle = control / "bundle"
    bundle.mkdir(parents=True)
    task_ids = ["task-a", "task-b"]
    challenges = {
        "task-a": {"train": [], "test": [{"input": [[0]]}]},
        "task-b": {"train": [], "test": [{"input": [[1]]}]},
    }
    challenge_path = bundle / "challenges.json"
    _write_json(challenge_path, challenges)
    plan = {
        "run_id": observer.RUN_ID,
        "public_eval": True,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "task_ids": task_ids,
        "task_count": 2,
        "query_count": 2,
        "challenge_sha256": hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
        "panel": "random15",
        "output": "/workspace/crossmodel-public",
        "remote_output": "/workspace/crossmodel-public",
        "panel_selection": {"known_training_collection_overlap_ids": ["task-a"]},
    }
    plan_path = bundle / "PLAN.json"
    _write_json(plan_path, plan)
    solutions = {"task-a": [[[1]]], "task-b": [[[3]]]}
    solutions_path = tmp_path / "evaluation_solutions.json"
    _write_json(solutions_path, solutions)
    archive = tmp_path / "archive"
    archive.mkdir(parents=True)
    (archive / "STARTED").write_text("100\n")
    for stage in observer.STAGES:
        (archive / stage).mkdir(parents=True)
        _write_json(archive / stage / "STATUS.json", {"state": "completed" if final else "running"})
        _write_json(archive / stage / "CLOCK.json", {
            "generation_started_unix": 110 if stage == "coder27" else 160 if stage == "coder9" else 100,
            "generation_finished_unix": 150 if stage == "coder27" else 220 if stage == "coder9" else 105,
            "completed_unix": 150 if stage == "coder27" else 220 if stage == "coder9" else 105,
        })
    return control, archive, plan_path, challenge_path, solutions_path, task_ids


def _candidate(archive: Path, stage: str, *, duplicate=False, task_b_only=False):
    output = archive / stage / "output"
    output.mkdir(parents=True, exist_ok=True)
    submission = {
        "task-a": [{"attempt_1": [[1]], "attempt_2": [[2]]}],
        "task-b": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
    }
    rows = [
        {"task_id": "task-a", "test_index": 0, "status": "complete", "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        {"task_id": "task-b", "test_index": 0, "status": "complete", "usage": {"prompt_tokens": 20, "completion_tokens": 3}},
    ]
    if task_b_only:
        rows = rows[1:]
    if duplicate:
        rows.insert(1, dict(rows[0]))
    canonical = json.dumps(submission, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    records = {
        "metadata": {
            "checkpoint_sequence": 1,
            "last_checkpoint_submission_sha256": hashlib.sha256(canonical).hexdigest(),
            "last_checkpoint_record_count": len(rows),
            "last_completed_task_checkpoint": rows[-1].get("task_id") if rows else None,
        },
        "records": rows,
    }
    _write_json(output / "submission.json", submission)
    _write_json(output / "records.json", records)
    return submission, records


def test_public_binding_rejects_superseded_run_and_accepts_corrected_plan(tmp_path):
    _control, _archive, plan, challenges, solutions, _ids = _fixture(tmp_path)
    loaded, _panel, ids, binding = observer.validate_public_binding(plan, challenges)
    assert loaded["run_id"] == observer.RUN_ID
    assert ids == ["task-a", "task-b"]
    assert binding["query_count"] == 2
    bad = json.loads(plan.read_text())
    bad["run_id"] = "opencode_rlm_pseudocode_crossmodel_random15_20260908"
    _write_json(plan, bad)
    with pytest.raises(ValueError, match="run_id mismatch"):
        observer.validate_public_binding(plan, challenges)


def test_incremental_scores_tasks_with_full_panel_denominator_and_no_teacher_score(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path)
    _candidate(archive, "coder27")
    # Publish a coder checkpoint while the root pipeline is still running.
    receipt = observer._score_stage(
        "coder27", archive / "coder27", archive=archive, task_ids=ids,
        challenges=json.loads(challenges.read_text()),
        solutions=json.loads(solutions.read_text()), run_started_unix=100, observed_unix=170,
    )
    assert receipt is not None
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=230,
    )
    assert snapshot["status"] == "running"
    assert snapshot["final_score_allowed"] is False
    coder = next(stage for stage in snapshot["stages"] if stage["name"] == "coder27")
    assert coder["official_equivalent_top1_points"] == 2.0
    assert coder["official_equivalent_top2_points"] == 2.0
    assert coder["official_top2_points"] is None
    assert coder["rows"][0]["status"] == "complete"
    teacher = next(stage for stage in snapshot["stages"] if stage["name"] == "teacher27")
    assert teacher["official_equivalent_top2_points"] is None
    assert snapshot["timing"]["pipeline_elapsed_seconds"] == 130
    assert coder["clock"]["stage_wall_seconds"] == 40


def test_statusless_nested_usage_counts_observed_task_without_faking_completion(tmp_path):
    archive = tmp_path / "archive"
    stage_root = archive / "coder9"
    (stage_root / "output").mkdir(parents=True)
    _write_json(stage_root / "STATUS.json", {"state": "running"})
    _write_json(stage_root / "output" / "records.json", {
        "records": [{
            "task_id": "task-a",
            "seconds": 12,
            # This is the shape emitted by the recovery coder records: usage
            # is nested in the model-result stage and there is no top-level
            # status field.
            "stages": [{"model_result": {"usage": {
                "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
            }}}],
        }],
    })
    challenges = {
        "task-a": {"train": [], "test": [{"input": [[0]]}]},
        "task-b": {"train": [], "test": [{"input": [[1]]}]},
    }
    stage = observer._stage_projection(
        "coder9", stage_root, archive=archive, task_ids=["task-a", "task-b"],
        challenges=challenges, terminal=False, run_started_unix=100,
        run_end_unix=None, observed_unix=200, final_allowed=False,
    )
    assert stage["observed_records_tasks"] == 1
    assert stage["tokens"] == {
        "prompt": 10, "completion": 2, "total": 12,
        "available": True, "incomplete": False,
    }
    assert stage["tokens_per_observed_task"] == 12
    # Counting an observation must not manufacture a completed process or
    # completed task when the producer did not provide terminal status.
    assert stage["finished_processes"] == 0
    assert stage["completed_tasks"] == 0
    assert {row["task_id"]: row["status"] for row in stage["rows"]} == {
        "task-a": "running", "task-b": "queued",
    }


def test_failed_teacher_process_is_finished_but_not_a_valid_handoff(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path)
    _write_json(archive / "teacher27" / "output" / "records.json", {
        "tasks": {
            "task-a": {
                "task_id": "task-a", "status": "complete", "seconds": 12,
                "result": {"status": "complete", "teacher_artifact": {
                    "validated": True, "path": "/workspace/task-a/pseudocode.txt",
                    "sha256": "a" * 64,
                }},
            },
            "task-b": {
                "task_id": "task-b", "status": "failed", "seconds": 9,
                "result": {"status": "failed", "error": "HandoffError"},
            },
        },
    })
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=230,
    )
    teacher = next(stage for stage in snapshot["stages"] if stage["name"] == "teacher27")
    rows = {row["task_id"]: row for row in teacher["rows"]}
    assert teacher["completed_tasks"] == 1
    assert teacher["finished_processes"] == 2
    assert teacher["failed_processes"] == 1
    assert teacher["teacher_artifacts_valid"] == 1
    assert teacher["teacher_artifacts_checked"] == 1
    assert rows["task-b"]["status"] == "failed"
    assert rows["task-b"]["teacher_artifact_valid"] is None
    assert rows["task-b"]["error"] == "HandoffError"


def test_rejected_teacher_process_is_finished_but_not_a_valid_handoff(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path)
    _write_json(archive / "teacher27" / "output" / "records.json", {
        "tasks": {
            "task-a": {
                "task_id": "task-a", "status": "rejected", "seconds": 12,
                "result": {"status": "rejected", "error": "non-natural finish"},
            },
            "task-b": {
                "task_id": "task-b", "status": "complete", "seconds": 9,
                "result": {"status": "complete", "teacher_artifact": {
                    "validated": True, "path": "/workspace/task-b/pseudocode.txt",
                    "sha256": "b" * 64,
                }},
            },
        },
    })
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=230,
    )
    teacher = next(stage for stage in snapshot["stages"] if stage["name"] == "teacher27")
    rows = {row["task_id"]: row for row in teacher["rows"]}
    assert teacher["completed_tasks"] == 1
    assert teacher["finished_processes"] == 2
    assert teacher["failed_processes"] == 1
    assert rows["task-a"]["status"] == "failed"
    assert rows["task-a"]["teacher_artifact_valid"] is None
    assert rows["task-a"]["error"] == "non-natural finish"


def test_pending_journal_retains_previous_immutable_checkpoint(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path)
    _candidate(archive, "coder27")
    challenge_value = json.loads(challenges.read_text())
    solution_value = json.loads(solutions.read_text())
    first = observer._score_stage(
        "coder27", archive / "coder27", archive=archive, task_ids=ids,
        challenges=challenge_value, solutions=solution_value, run_started_unix=100, observed_unix=170,
    )
    assert first is not None
    checkpoint_root = observer._checkpoint_root(archive, "coder27")
    before = sorted(checkpoint_root.glob("*.receipt.json"))
    (archive / "coder27" / "output" / "records.json.pending").write_text("in flight\n")
    second = observer._score_stage(
        "coder27", archive / "coder27", archive=archive, task_ids=ids,
        challenges=challenge_value, solutions=solution_value, run_started_unix=100, observed_unix=180,
    )
    assert second is None
    assert sorted(checkpoint_root.glob("*.receipt.json")) == before
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=180,
    )
    coder = next(stage for stage in snapshot["stages"] if stage["name"] == "coder27")
    assert coder["official_equivalent_top2_points"] == 2.0


def test_mismatched_record_submission_hash_is_not_scored(tmp_path):
    _control, archive, _plan, challenges, solutions, ids = _fixture(tmp_path)
    _candidate(archive, "coder9")
    records_path = archive / "coder9" / "output" / "records.json"
    records = json.loads(records_path.read_text())
    records["metadata"]["last_checkpoint_submission_sha256"] = "wrong"
    _write_json(records_path, records)
    result = observer._score_stage(
        "coder9", archive / "coder9", archive=archive, task_ids=ids,
        challenges=json.loads(challenges.read_text()),
        solutions=json.loads(solutions.read_text()), run_started_unix=100, observed_unix=170,
    )
    assert result is None
    assert not observer._checkpoint_root(archive, "coder9").exists()


def test_duplicate_query_rows_do_not_make_task_scoreable(tmp_path):
    _control, archive, _plan, challenges, solutions, ids = _fixture(tmp_path)
    _candidate(archive, "coder27", duplicate=True)
    receipt = observer._score_stage(
        "coder27", archive / "coder27", archive=archive, task_ids=ids,
        challenges=json.loads(challenges.read_text()),
        solutions=json.loads(solutions.read_text()), run_started_unix=100, observed_unix=170,
    )
    assert receipt is not None
    assert receipt["completed_tasks"] == 1
    assert receipt["full_denominator_top2_points"] == 1.0
    assert receipt["task_scores"][0]["status"] == "pending"
    assert receipt["task_scores"][1]["status"] == "complete"



def test_finished_coder_arm_can_be_final_while_pipeline_continues(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path)
    _candidate(archive, "coder27")
    _write_json(archive / "coder27" / "STATUS.json", {"state": "complete", "outcome": "complete"})
    receipt = observer._score_stage(
        "coder27", archive / "coder27", archive=archive, task_ids=ids,
        challenges=json.loads(challenges.read_text()), solutions=json.loads(solutions.read_text()),
        run_started_unix=100, observed_unix=170,
    )
    assert receipt is not None and receipt["final"] is True
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=180,
    )
    assert snapshot["status"] == "running"
    assert snapshot["final_score_allowed"] is False
    coder27 = next(stage for stage in snapshot["stages"] if stage["name"] == "coder27")
    assert coder27["score_status"] == "final"
    assert coder27["official_top2_points"] == 2.0
    assert snapshot["official_top2_points"] is None


def test_terminal_coder_arm_can_be_final_before_root_terminal(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path)
    _candidate(archive, "coder27")
    _write_json(archive / "coder27" / "STATUS.json", {"state": "terminal", "outcome": "complete"})
    receipt = observer._score_stage(
        "coder27", archive / "coder27", archive=archive, task_ids=ids,
        challenges=json.loads(challenges.read_text()), solutions=json.loads(solutions.read_text()),
        run_started_unix=100, observed_unix=170,
    )
    assert receipt is not None and receipt["final"] is True
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=180,
    )
    coder27 = next(stage for stage in snapshot["stages"] if stage["name"] == "coder27")
    assert coder27["score_status"] == "final"
    assert coder27["official_top2_points"] == 2.0
    assert snapshot["final_score_allowed"] is False


def test_root_complete_without_final_immutable_arm_receipts_is_not_final(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path, final=True)
    _candidate(archive, "coder27")
    _candidate(archive, "coder9")
    (archive / "COMPLETED").write_text("220\n")
    (archive / "TERMINAL").write_text("220\n")
    _write_json(archive / "RESULT.json", {"status": "complete"})
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=230,
    )
    assert snapshot["status"] == "terminal_incomplete"
    assert snapshot["final_score_allowed"] is False


def test_terminal_marker_freezes_pipeline_elapsed_time(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path)
    _candidate(archive, "coder27")
    (archive / "TERMINAL").write_text("260\n")
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=1000,
    )
    assert snapshot["timing"]["pipeline_elapsed_seconds"] == 160
    assert snapshot["timing"]["pipeline_elapsed_frozen"] is True
    coder = next(stage for stage in snapshot["stages"] if stage["name"] == "coder27")
    assert coder["clock"]["pipeline_elapsed_seconds"] == 160


def test_live_clock_reads_frozen_queue_nested_status_schema(tmp_path):
    stage = tmp_path / 'coder9'
    _write_json(stage / 'STATUS.json', {
        'state': 'running', 'clocks': {
            'container_create_invoked_unix': 300,
            'generation_started_unix': 350,
        },
    })
    live = observer._clock_times(stage, 400, 100)
    assert live['stage_wall_seconds'] == 50
    assert live['startup_inclusive_stage_wall_seconds'] == 100
    _write_json(stage / 'CLOCK.json', {
        'container_create_invoked_unix': 300,
        'generation_started_unix': 350, 'generation_finished_unix': 390,
    })
    final = observer._clock_times(stage, 999, 100, 410)
    assert final['stage_wall_seconds'] == 40
    assert final['startup_inclusive_stage_wall_seconds'] == 90
    assert final['pipeline_elapsed_seconds'] == 310


def test_pending_marker_reconciliation_removes_only_confirmed_remote_absence(tmp_path, monkeypatch):
    key = tmp_path / "id"
    key.write_text("key")
    archive = tmp_path / "archive"
    stale = archive / "coder27" / "output" / "records.json.pending"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale")
    monkeypatch.setattr(observer.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
    observer._reconcile_pending_markers(
        remote_host="ubuntu@example", remote_port=22, ssh_key=key,
        remote_root="/workspace/run", archive_root=archive,
    )
    assert not stale.exists()

    stale.write_text("keep on transport failure")
    monkeypatch.setattr(observer.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=255))
    observer._reconcile_pending_markers(
        remote_host="ubuntu@example", remote_port=22, ssh_key=key,
        remote_root="/workspace/run", archive_root=archive,
    )
    assert stale.exists()


def test_final_score_requires_root_and_both_coder_terminal_receipts(tmp_path):
    _control, archive, plan, challenges, solutions, ids = _fixture(tmp_path, final=True)
    _candidate(archive, "coder27")
    _candidate(archive, "coder9")
    (archive / "COMPLETED").write_text("220\n")
    (archive / "TERMINAL").write_text("220\n")
    _write_json(archive / "RESULT.json", {"status": "complete"})
    challenge_value = json.loads(challenges.read_text())
    solution_value = json.loads(solutions.read_text())
    for stage in observer.CODER_STAGES:
        receipt = observer._score_stage(
            stage, archive / stage, archive=archive, task_ids=ids,
            challenges=challenge_value, solutions=solution_value,
            run_started_unix=100, observed_unix=230,
        )
        assert receipt is not None
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions, observed_unix=230,
    )
    assert snapshot["status"] == "complete"
    assert snapshot["final_score_allowed"] is True
    assert snapshot["official_top2_points"] == 2.0
    assert snapshot["coder_scores"]["coder9"]["official_top2_points"] == 2.0


def test_sync_allowlist_includes_pending_journal(monkeypatch, tmp_path):
    _control, _archive, _plan, _challenges, _solutions, ids = _fixture(tmp_path)
    key = tmp_path / "key"
    key.write_text("key\n")
    calls = []
    monkeypatch.setattr(observer.subprocess, "run", lambda command, **kwargs: calls.append(command))
    observer._rsync_public_named(
        remote_host="ubuntu@example", remote_port=22, ssh_key=key,
        remote_root="/workspace/public", archive_root=tmp_path / "copy", task_ids=ids,
    )
    command = calls[0]
    assert "coder27/output/records.json.pending" in command
    assert "coder9/output/records.json.pending" in command
    assert "teacher27/output/task-a/workspace/pseudocode.txt" in command
    assert "teacher27/http_capture/" in command
    assert "teacher27/http_capture/*/" in command
    assert "teacher27/http_capture/*/request.json" in command
    assert "teacher27/http_capture/*/usage.json" in command
    assert "coder27/http_capture/*/response.body" in command
    assert "teacher27/output/http_capture/*/request.body" in command
    assert "teacher27/output/http_capture/*/usage.json" in command
    assert "coder27/output/http_capture/*/response.body" in command


def test_single_call_teacher_usage_and_output_isolation(monkeypatch, tmp_path):
    control, archive, plan, challenges, solutions, _ = _fixture(tmp_path)
    old_control = tmp_path / "old-control"
    monkeypatch.setattr(observer, "CONTROL", old_control)
    monkeypatch.setattr(observer, "_rsync_public_named", lambda **kwargs: None)
    usage, incomplete = observer._usage({"response": {"usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18}}})
    assert usage == {"prompt": 7, "completion": 11, "total": 18}
    assert not incomplete
    p = json.loads(plan.read_text())
    p["teacher_mode"] = "single_call"
    _write_json(plan, p)
    observer.sync_once(remote_host="fixture", remote_port=22, ssh_key=tmp_path / "key",
                       remote_run_root="/workspace/crossmodel-public", archive_root=archive,
                       plan_path=plan, challenges_path=challenges, solutions_path=solutions,
                       control_root=control, observed_unix=230)
    assert not old_control.exists()
    snapshot = json.loads((control / "LIVE_STATUS.json").read_text())
    assert snapshot["stages"][0]["label"] == "27B single-call pseudocode teacher"
