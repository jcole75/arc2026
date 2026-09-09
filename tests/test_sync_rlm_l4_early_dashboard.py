from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time
import shutil

import pytest


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "sync_rlm_l4_early_dashboard",
    ROOT / "scripts/sync_rlm_l4_early_dashboard.py",
)
sync = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(sync)


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(json.dumps(value))


def _make_frozen_local_run(tmp_path: Path, *, run_id: str | None = None):
    from scripts import opencode_early_answer_worker as worker
    from scripts import opencode_early_submission as publisher

    challenges = {
        "abcdef12": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[4]]}],
        },
    }
    challenges_path = tmp_path / "bundle/challenges.json"
    _write(challenges_path, challenges)
    challenge_sha = hashlib.sha256(challenges_path.read_bytes()).hexdigest()
    run_id = run_id or sync.RUN_ID
    plan_path = tmp_path / "PLAN.json"
    _write(plan_path, {
        "run_id": run_id,
        "challenge_sha256": challenge_sha,
        "task_count": 1,
        "query_count": 1,
    })
    archive = tmp_path / "archive"
    worker_root = archive / "early_worker"
    checkpoint_root = archive / "early_checkpoints"
    source = b"def transform(grid):\n    return [[cell + 1 for cell in row] for row in grid]\n"
    config = worker.WorkerConfig()
    result = worker.run_worker({
        "schema_version": worker.REQUEST_SCHEMA_VERSION,
        "run_id": run_id,
        "task_id": "abcdef12",
        "snapshot_ordinal": 0,
        "source_state": "nonstub_executable",
        "source_bytes": source,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "training_metrics": {"exact_pairs": 1, "pair_count": 1,
                              "cell_correct": 1, "cell_count": 1},
        "training_verifier_sha256": None,
        "challenge_manifest_sha256": challenge_sha,
        "query_specs": [{"test_index": 0, "input": [[4]]}],
        "source_observed_unix": time.time(),
        "task_terminal_at_source_observation": False,
        "lifecycle_evidence": "in_process_evaluator_event",
        "execution_policy_sha256": config.sha256(),
    }, worker_root, config)
    assert result["status"] in {"published", "published_partial"}
    publisher.publish_submission(
        worker_root=worker_root,
        output_root=checkpoint_root,
        challenges_path=challenges_path,
        run_id=run_id,
        run_started_unix=time.time() - 5,
    )
    _write(archive / "pilot/records.json", {"records": [
        {"task_id": "abcdef12", "status": "complete"},
    ]})
    _write(archive / "CONTROLLER_STATUS.json", {
        "status": "running", "observed_unix": time.time(),
        "pids": {"generation": 123}, "exit_codes": {"generation": None},
    })
    solutions_path = tmp_path / "solutions.json"
    _write(solutions_path, {"abcdef12": [[[5]]]})
    return archive, plan_path, challenges_path, solutions_path


def test_rsync_allowlist_includes_records_without_uploading_labels(tmp_path):
    command = sync.build_rsync_command(
        archive_root=tmp_path / "archive",
        remote_run_root="/workspace/" + sync.RUN_ID,
    )
    text = " ".join(command)
    assert "--include /pilot/" in text
    assert "--include /pilot/records.json" in text
    assert "--delete" not in command
    assert "solutions" not in text
    assert command[-2].startswith("root@ssh1.vast.ai:")
    assert command[-1].endswith("/archive/")


def test_sync_pulls_scores_and_keeps_controller_status_fresh(tmp_path):
    archive, plan, challenges, solutions = _make_frozen_local_run(tmp_path)
    score_root = archive / "host_scores"

    def runner(command):
        return subprocess.CompletedProcess(command, 0, "", "")

    health = sync.sync_once(
        remote_host="root@test", remote_port=18892,
        remote_run_root="/workspace/" + sync.RUN_ID,
        archive_root=archive, plan_path=plan, challenges_path=challenges,
        solutions_path=solutions, score_root=score_root, runner=runner,
    )

    assert health["status"] == "running"
    assert health["checkpoint_count"] == 1
    assert health["score_count"] == 1
    assert health["controller_status"]["stale"] is False
    assert health["solutions_local_only"] is True
    assert health["solutions_uploaded"] is False
    assert health["remote_write_performed"] is False
    assert len(list(score_root.glob("*.json"))) == 1
    score_receipt = health["score_receipts"][0]
    score_path = Path(score_receipt["receipt_path"])
    assert score_path.is_file()
    assert json.loads(score_path.read_text())["binding"]["checkpoint_id"] == score_receipt["checkpoint_id"]
    persisted = json.loads((archive / "SYNC_HEALTH.json").read_text())
    assert persisted["run_id"] == sync.RUN_ID


def test_sync_can_project_a_second_registered_run_without_using_old_run_id(tmp_path):
    custom_run = "opencode_original_random15_l4_uncapped_codeonly_20260908"
    archive, plan, challenges, solutions = _make_frozen_local_run(
        tmp_path, run_id=custom_run,
    )

    def runner(command):
        return subprocess.CompletedProcess(command, 0, "", "")

    health = sync.sync_once(
        run_id=custom_run,
        remote_host="root@test", remote_port=40124,
        remote_run_root=f"/workspace/{custom_run}",
        archive_root=archive, plan_path=plan, challenges_path=challenges,
        solutions_path=solutions, score_root=archive / "host_scores",
        runner=runner,
    )

    assert health["run_id"] == custom_run
    assert health["checkpoint_count"] == 1
    assert json.loads((archive / "SYNC_HEALTH.json").read_text())["run_id"] == custom_run


def test_validate_accepts_panel_denominators_used_by_4x_l4_plan(tmp_path):
    custom_run = "opencode_original_random15_l4_uncapped_codeonly_20260908_retry3"
    archive, plan_path, challenges, _solutions = _make_frozen_local_run(
        tmp_path, run_id=custom_run,
    )
    plan = json.loads(plan_path.read_text())
    plan["panel"] = {
        "challenge_sha256": plan.pop("challenge_sha256"),
        "tasks": plan.pop("task_count"),
        "queries": plan.pop("query_count"),
    }
    plan_path.write_text(json.dumps(plan))

    validation = sync.validate_local_run(
        archive, plan_path=plan_path, challenges_path=challenges,
        expected_run_id=custom_run,
    )

    assert validation["run_id"] == custom_run
    assert validation["expected_tasks"] == 1
    assert validation["expected_queries"] == 1


def test_stale_controller_running_status_is_unknown(tmp_path):
    archive = tmp_path / "archive"
    _write(archive / "CONTROLLER_STATUS.json", {
        "status": "running", "observed_unix": 100.0,
        "pids": {"generation": 123}, "exit_codes": {"generation": None},
    })
    details = sync._controller_status_details(archive, now=191.0)
    assert details["status"] == "unknown_stale"
    assert details["stale"] is True
    assert sync._controller_status(archive, now=191.0) == "unknown_stale"


def test_real_rsync_excludes_nested_ephemeral_worker_directories(tmp_path):
    if shutil.which("rsync") is None:
        pytest.skip("rsync unavailable")
    source, destination = tmp_path / "source", tmp_path / "archive"
    for relative in (
        "early_worker/.worker_tmp/task/driver.py",
        "early_worker/worker/.worker_tmp/task/driver.py",
        "early_worker/worker/candidates/task/receipt.json",
        "pilot/scratch/task/solver.py",
        "pilot/records.json",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    command = sync.build_rsync_command(archive_root=destination)
    command[-2] = str(source) + "/"
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert (destination / "early_worker/worker/candidates/task/receipt.json").is_file()
    assert (destination / "pilot/records.json").is_file()
    assert not list(destination.rglob(".worker_tmp"))
    assert not (destination / "pilot/scratch").exists()
