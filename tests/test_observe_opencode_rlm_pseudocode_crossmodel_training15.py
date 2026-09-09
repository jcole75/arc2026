import json
from pathlib import Path
import shutil

from scripts import observe_opencode_rlm_pseudocode_crossmodel_training15 as observer


FIXTURE = Path("eval_out/opencode_rlm_pseudocode_crossmodel_training15_20260908/local_bundle_native")


def _fixture_run(tmp_path: Path):
    archive = tmp_path / "archive"
    (archive / "teacher27").mkdir(parents=True)
    shutil.copytree(
        FIXTURE / "teacher/panel", archive / "teacher27/output",
        ignore=shutil.ignore_patterns(".training-repl.sock", ".sandbox"),
    )
    (archive / "coder27").mkdir(parents=True)
    shutil.copytree(FIXTURE / "coders/coder27", archive / "coder27/output")
    (archive / "coder9").mkdir(parents=True)
    shutil.copytree(FIXTURE / "coders/coder9", archive / "coder9/output")
    challenges = json.loads((FIXTURE / "teacher/challenges.json").read_text())
    challenge_path = tmp_path / "challenges.json"
    challenge_path.write_text(json.dumps(challenges, indent=2) + "\n")
    solutions = {task_id: [[[4, 3]]] for task_id in challenges}
    solution_path = tmp_path / "solutions.json"
    solution_path.write_text(json.dumps(solutions, indent=2) + "\n")
    plan = {
        "schema": "opencode-rlm-pseudocode-crossmodel-queue-v1",
        "run_id": observer.RUN_ID,
        "panel": {
            "task_ids": list(challenges),
            "sha256": observer._sha256(challenge_path),
        },
        "output": "/workspace/opencode_rlm_pseudocode_crossmodel_training15_20260908",
    }
    plan_path = tmp_path / "PLAN.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    (archive / "STARTED").write_text("100\n")
    (archive / "COMPLETED").write_text("105\n")
    for stage in observer.STAGES:
        (archive / stage / "STATUS.json").write_text(json.dumps({"state": "completed"}) + "\n")
        (archive / stage / "CLOCK.json").write_text(json.dumps({"completed_unix": 105}) + "\n")
    return archive, plan_path, challenge_path, solution_path, challenges


def test_project_snapshot_reads_queue_stage_names_and_nested_output(tmp_path):
    archive, plan, challenges, solutions, panel = _fixture_run(tmp_path)
    snapshot = observer.project_snapshot(
        plan_path=plan, archive_root=archive, challenges_path=challenges,
        solutions_path=solutions,
    )
    assert snapshot["status"] == "complete"
    assert snapshot["expected_tasks"] == 2
    assert snapshot["official_top1_points"] is None
    assert [stage["name"] for stage in snapshot["stages"]] == list(observer.STAGES)
    coder = next(stage for stage in snapshot["stages"] if stage["name"] == "coder27")
    assert coder["completed_tasks"] == 2
    assert coder["training_top1_points"] is None
    assert coder["tokens"]["total"] > 0
    assert all(row["status"] == "complete" for row in coder["rows"])


def test_challenge_binding_rejects_unbound_plan(tmp_path):
    archive, plan, challenges, solutions, _panel = _fixture_run(tmp_path)
    payload = json.loads(plan.read_text())
    payload["panel"].pop("sha256")
    plan.write_text(json.dumps(payload))
    try:
        observer.project_snapshot(
            plan_path=plan, archive_root=archive, challenges_path=challenges,
            solutions_path=solutions,
        )
    except ValueError as exc:
        assert "no frozen challenge hash" in str(exc)
    else:
        raise AssertionError("unbound plan must not be host-scored")


def test_terminal_stage_with_missing_records_stays_unfinished(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "STATUS.json").write_text(json.dumps({"state": "completed"}))
    assert observer._status(
        stage, {"task-a": {"status": "complete"}}, terminal=True, expected=2
    ) == "unfinished"


def test_terminal_marker_without_stage_success_receipt_stays_unfinished(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "STATUS.json").write_text(json.dumps({"state": "terminal"}))
    assert observer._status(
        stage, {"task-a": {"status": "complete"}}, terminal=True, expected=1
    ) == "unfinished"


def test_root_only_usage_with_unknown_helper_calls_is_incomplete():
    usage, incomplete = observer._usage({
        "token_record": {
            "root_model_usage": {"prompt_tokens": 10, "completion_tokens": 4},
            "helper_usage_included": False,
        },
    })
    assert usage["total"] == 14
    assert incomplete is True


def test_sync_requires_explicit_regular_ssh_key(tmp_path, monkeypatch):
    archive, plan, challenges, solutions, _panel = _fixture_run(tmp_path)
    monkeypatch.setattr(observer, "CONTROL", tmp_path / "control")
    fake_key = tmp_path / "id"
    fake_key.write_text("key")
    called = []
    monkeypatch.setattr(observer.subprocess, "run", lambda *args, **kwargs: called.append(args[0]))
    health = observer.sync_once(
        remote_host="ubuntu@example",
        remote_port=22,
        ssh_key=fake_key,
        remote_run_root="/workspace/run",
        archive_root=archive,
        plan_path=plan,
        challenges_path=challenges,
        solutions_path=solutions,
    )
    assert health["status"] == "ok"
    assert called and called[0][0] == "rsync"
    # The command itself must still be an explicit SSH/rsync invocation.
    assert "--exclude" in called[0]
    assert "coder27/output/ARM_RECEIPT.json" in called[0]
