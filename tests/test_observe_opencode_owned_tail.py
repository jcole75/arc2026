import hashlib
import json
from pathlib import Path

from scripts import observe_opencode_owned_tail as observer
from scripts import serve_opencode_encoding_dashboard as dashboard


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, (dict, list)):
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    else:
        path.write_text(str(value), encoding="utf-8")


def _fixture(tmp_path: Path):
    control = tmp_path / "control"
    bundle = tmp_path / "bundle"
    archive = tmp_path / "archive"
    remote = "/remote/owned-tail"
    task_ids = ["task-a", "task-b"]
    challenges = {
        "task-a": {"test": [{"input": [[1]]}, {"input": [[2]]}]},
        "task-b": {"test": [{"input": [[3]]}]},
    }
    plan = {
        "schema": observer.QUEUE_SCHEMA,
        "run_id": observer.RUN_ID,
        "output_root": remote,
    }
    tail = {
        "schema": "opencode-tail-backfill-plan-v1",
        "run_id": observer.RUN_ID,
        "model_id": "qwen38-nvfp4",
        "server_fingerprint": "f" * 64,
        "panel": {
            "task_ids": task_ids,
            "task_count": 2,
            "challenge_sha256": None,
        },
        "primary": {"arm": "rlm", "run_id": observer.RUN_ID + "-text", "compaction_policy": "default"},
        "backfill": {
            "arm": "text",
            "run_id": observer.RUN_ID + "-summary",
            "compaction_policy": "qwen27_nonthinking_matched",
        },
    }
    # The production bundle hash is over exact bytes.  Keep the test helper
    # equally strict so accidental path/hash loosening is caught.
    _write(bundle / "PLAN.json", plan)
    _write(bundle / "challenges.json", challenges)
    tail["panel"]["challenge_sha256"] = hashlib.sha256((bundle / "challenges.json").read_bytes()).hexdigest()
    _write(bundle / "TAIL_PLAN.json", tail)
    entries = []
    for path in sorted(bundle.iterdir()):
        entries.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    manifest = "\n".join(entries) + "\n"
    (bundle / "SHA256SUMS").write_text(manifest, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest.encode()).hexdigest()
    _write(
        control / "FROZEN_BUNDLE_VALIDATION.json",
        {
            "status": "prepared_not_dispatched",
            "bundle": str(bundle),
            "manifest_sha256": manifest_sha,
        },
    )
    plan_sha = hashlib.sha256((bundle / "PLAN.json").read_bytes()).hexdigest()
    _write(
        control / "DISPATCH_RECEIPT.json",
        {
            "run_id": observer.RUN_ID,
            "pid": 123,
            "plan_sha256": plan_sha,
            "manifest_sha256": manifest_sha,
            "remote_output": remote,
            "queued_unix": 100.0,
            "local_archive_root": str(archive),
        },
    )
    return control, bundle, archive, remote, challenges, tail, manifest_sha


def _job_files(archive: Path, arm: str, task: str, *, active=False):
    root = archive / "jobs" / arm / task
    identity = {
        "job_id": f"{observer.RUN_ID + ('-text' if arm == 'rlm' else '-summary')}:{arm}:{task}",
        "experiment_id": observer.RUN_ID + ("-text" if arm == "rlm" else "-summary"),
        "arm": arm,
        "task_id": task,
        "model_identity": "qwen38-nvfp4",
        "server_fingerprint": "f" * 64,
    }
    _write(root / "JOB_REGISTERED.json", {"schema": observer.SUPERVISOR_SCHEMA, **identity})
    if active:
        _write(
            root / "JOB_DISPATCH.json",
            {**identity, "queued_unix": 101.0, "admitted_unix": 105.0, "solver_started_unix": 106.0},
        )
    else:
        _write(
            root / "JOB_DISPATCH.json",
            {**identity, "queued_unix": 101.0, "admitted_unix": 105.0, "solver_started_unix": 106.0},
        )
        _write(
            root / "JOB_TERMINAL.json",
            {
                "schema": observer.SUPERVISOR_SCHEMA,
                "job_id": identity["job_id"],
                "status": "completed",
                "finished_unix": 120.0,
                "active_seconds": 15.0,
                "capture_drain_wait_seconds": 0.2,
            },
        )
    return root, identity


def _checkpoint(archive: Path, identity: dict, predictions, *, sequence=1):
    directory = archive / "task_checkpoints" / identity["arm"] / identity["task_id"]
    payload = {
        "schema": observer.CHECKPOINT_SCHEMA,
        "identity": identity,
        "task_status": "complete",
        "query_count": len(predictions),
        "record_indices": list(range(len(predictions))),
        "record_count": len(predictions),
        "available_queries": len(predictions),
        "predictions": predictions,
        "source": {"checkpoint_sequence": sequence},
    }
    raw = observer._canonical(payload)
    checkpoint_id = hashlib.sha256(raw).hexdigest()
    path = directory / f"{checkpoint_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    receipt = {
        "schema": observer.CHECKPOINT_COMPLETE_SCHEMA,
        "status": "complete",
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
        "identity": identity,
        "observed_unix": 121.0,
    }
    _write(directory / f"{checkpoint_id}.COMPLETE.json", receipt)


def test_prepared_bundle_is_hidden_and_does_not_create_a_running_row(tmp_path):
    control, bundle, archive, remote, _challenges, _tail, _manifest = _fixture(tmp_path)
    (control / "DISPATCH_RECEIPT.json").unlink()
    result = observer.snapshot(control=control, bundle=bundle, archive=archive, remote_root=remote)
    assert result["status"] == "prepared"
    assert result["visible"] is False
    assert result["dispatch_receipt_valid"] is False
    assert result["arms"] == []
    assert result["rows"] == []


def test_receipt_must_bind_manifest_and_remote_identity(tmp_path):
    control, bundle, archive, remote, _challenges, _tail, _manifest = _fixture(tmp_path)
    receipt = json.loads((control / "DISPATCH_RECEIPT.json").read_text())
    receipt["remote_output"] = "/wrong/output"
    (control / "DISPATCH_RECEIPT.json").write_text(json.dumps(receipt))
    result = observer.snapshot(control=control, bundle=bundle, archive=archive, remote_root=remote)
    assert result["status"] == "prepared"
    assert result["activation_reason"] == "dispatch_remote_root_mismatch"
    assert result["visible"] is False


def test_incremental_host_score_and_separate_queue_active_startup_clocks(tmp_path):
    control, bundle, archive, remote, challenges, _tail, _manifest = _fixture(tmp_path)
    _write(
        archive / "QUEUE_STATUS.json",
        {"schema": observer.QUEUE_SCHEMA, "run_id": observer.RUN_ID, "state": "running", "observed_unix": 130.0},
    )
    _write(archive / "STARTED.json", {"run_id": observer.RUN_ID, "started_unix": 110.0})
    _write(archive / "supervisor/server/SERVER_STARTED.json", {"started_unix": 112.0})
    _write(archive / "supervisor/server/SERVER_READY.json", {"ready_unix": 117.0})
    _job_files(archive, "rlm", "task-a")
    _job_files(archive, "rlm", "task-b", active=True)
    _job_files(archive, "text", "task-a", active=True)
    _job_files(archive, "text", "task-b", active=True)
    _write(archive / "jobs/rlm/task-a/http_capture/000001_post_x/result.json",
           {"method": "POST", "path": "/v1/chat/completions", "complete": True,
            "usage": {"prompt_tokens": 100, "completion_tokens": 25}})
    identity = {
        "job_id": observer.RUN_ID + "-text:rlm:task-a",
        "experiment_id": observer.RUN_ID + "-text",
        "arm": "rlm",
        "task_id": "task-a",
        "model_identity": "qwen38-nvfp4",
        "server_fingerprint": "f" * 64,
    }
    _checkpoint(archive, identity, [{"attempt_1": [[4]], "attempt_2": [[4]]}, {"attempt_1": [[5]], "attempt_2": [[5]]}])
    solutions = {"task-a": [[[4]], [[5]]], "task-b": [[[9]]]}
    solution_path = tmp_path / "solutions.json"
    _write(solution_path, solutions)
    result = observer.snapshot(
        control=control, bundle=bundle, archive=archive, remote_root=remote, solutions_path=solution_path, now=130.0
    )
    assert result["visible"] is True
    assert result["status"] == "running"
    assert result["primary_arm"] == "rlm"
    assert result["completed_tasks"] == 1
    assert result["official_top1_points"] == 1.0
    assert result["official_top2_points"] == 1.0
    assert result["tokens"]["total"] == 125
    assert result["tokens"]["items_with_usage"] == 1
    assert result["tokens"]["incomplete"] is True
    assert result["score_status"] == "interim"
    assert result["clock"]["queue_wait_seconds"] == 10.0
    assert result["clock"]["startup_seconds"] == 5.0
    assert result["clock"]["startup_inclusive_elapsed_seconds"] == 20.0
    rlm = next(arm for arm in result["arms"] if arm["name"] == "rlm")
    assert rlm["task_active_seconds_sum"] == 15.0
    assert (
        next(row for row in result["rows"] if row["task_id"] == "task-a" and row["arm"] == "rlm")["status"]
        == "complete"
    )
    # The backfill arm's points are kept separately; they are never added to
    # the 15-task denominator of the primary arm.
    assert result["official_top2_points"] <= len(challenges)


def test_dashboard_registration_keeps_prepared_tail_inert(tmp_path, monkeypatch):
    control, bundle, archive, remote, _challenges, _tail, _manifest = _fixture(tmp_path)
    (control / "DISPATCH_RECEIPT.json").unlink()
    monkeypatch.setattr(dashboard, "OWNED_TAIL_CONTROL", control)
    monkeypatch.setattr(dashboard, "OWNED_TAIL_BUNDLE", bundle)
    monkeypatch.setattr(dashboard, "OWNED_TAIL_ARCHIVE", archive)
    monkeypatch.setattr(dashboard, "OWNED_TAIL_REMOTE_ROOT", remote)
    result = dashboard.owned_tail_snapshot()
    assert result["run_id"] == observer.RUN_ID
    assert result["visible"] is False
    assert result["status"] == "prepared"


def test_dashboard_template_registers_receipt_gated_owned_tail_card():
    html = (Path(__file__).parents[1] / "dashboard/opencode-encodings.html").read_text()
    assert '<section id="owned-tail-section" hidden>' in html
    assert '<a hidden id="owned-tail-nav"' in html
    assert "/api/gh200-owned-tail" in html
    assert "Shared throughput experiment" in html
