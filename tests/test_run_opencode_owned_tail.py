"""CPU-only lifecycle and frozen-bundle tests for the owned tail entrypoint."""

from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest
from scripts import run_opencode_owned_tail as tail


class _CompletedSupervisor:
    jobs = ()

    def run(self):
        return {"status": "completed", "synthetic": True}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _refresh_manifest(bundle: Path) -> str:
    lines = []
    for path in sorted(
        path
        for path in bundle.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    ):
        relative = path.relative_to(bundle).as_posix()
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}")
    manifest = bundle / "SHA256SUMS"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def _bundle(tmp_path: Path) -> tuple[Path, str, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    bundle = tmp_path / "frozen-bundle"
    bundle.mkdir()
    output = tmp_path / "tail-output"
    predecessor = tmp_path / "predecessor"
    predecessor.mkdir()
    (predecessor / "TERMINAL").write_text("done\n", encoding="utf-8")
    tail_plan = {
        "run_id": "tail-test",
        "model_id": "synthetic-model",
        "panel": {"task_ids": ["task-a"]},
    }
    generation_plans = {"primary": {"name": "primary"}, "backfill": {"name": "backfill"}}
    server_spec = {"model_id": "synthetic-model"}
    queue_plan = {
        "schema": tail.SCHEMA,
        "run_id": "tail-test",
        "output_root": str(output),
        "predecessor": {
            "path": str(predecessor),
            "terminal_marker": "TERMINAL",
            "success_marker": "TERMINAL",
            "failure_policy": "continue_independent_after_terminal",
        },
    }
    for name, value in (
        ("TAIL_PLAN.json", tail_plan),
        ("GENERATION_PLANS.json", generation_plans),
        ("SERVER_SPEC.json", server_spec),
        ("PLAN.json", queue_plan),
    ):
        _write_json(bundle / name, value)
    return bundle, _refresh_manifest(bundle), output, predecessor


def _builder(calls: list[dict[str, object]]):
    def build(**kwargs):
        calls.append(kwargs)
        return _CompletedSupervisor()

    return build


def test_validate_is_read_only_and_reports_validated(tmp_path):
    bundle, manifest_sha, output, _ = _bundle(tmp_path)
    calls: list[dict[str, object]] = []
    result = tail.validate_bundle(
        bundle,
        manifest_sha,
        entrypoint_path=None,
        build_supervisor=_builder(calls),
    )
    assert result["status"] == "validated"
    assert result["output"] == str(output)
    assert not output.exists()
    assert len(calls) == 1


def test_manifest_drift_and_bundle_path_binding_fail_closed(tmp_path):
    bundle, manifest_sha, _, _ = _bundle(tmp_path)
    (bundle / "TAIL_PLAN.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(tail.TailQueueError, match="hash mismatch"):
        tail.validate_bundle(bundle, manifest_sha, entrypoint_path=None, build_supervisor=_builder([]))

    bundle, manifest_sha, _, _ = _bundle(tmp_path / "second")
    plan = json.loads((bundle / "PLAN.json").read_text(encoding="utf-8"))
    plan["tail_plan_path"] = "elsewhere/TAIL_PLAN.json"
    _write_json(bundle / "PLAN.json", plan)
    with pytest.raises(tail.TailQueueError, match="not bound"):
        # Rebuild the manifest because the test is exercising the explicit
        # PLAN binding, rather than the manifest drift guard.
        manifest = bundle / "SHA256SUMS"
        _refresh_manifest(bundle)
        tail.validate_bundle(
            bundle,
            hashlib.sha256(manifest.read_bytes()).hexdigest(),
            entrypoint_path=None,
            build_supervisor=_builder([]),
        )


def test_completed_lifecycle_uses_fake_gpu_query_and_supervisor(tmp_path):
    bundle, manifest_sha, output, _ = _bundle(tmp_path)
    calls: list[dict[str, object]] = []
    observed = []
    result = tail.run_tail(
        bundle,
        manifest_sha,
        entrypoint_path=None,
        build_supervisor=_builder(calls),
        gpu_query=lambda: observed.append("gpu") or "",
        sleep=lambda _seconds: None,
        poll_seconds=0,
    )
    assert result["status"] == "completed"
    assert observed == ["gpu"]
    assert len(calls) == 3  # validation, revalidation, then the running supervisor
    assert (output / "STARTED").is_file()
    assert (output / "COMPLETED").is_file()
    assert (output / "TERMINAL").is_file()
    assert not (output / "FAILED").exists()


def _write_registered_job(root: Path) -> None:
    manifest = {
        "schema": "opencode-shared-server-supervisor-v1",
        "job_id": "run:primary:task-a",
        "experiment_id": "tail-test",
        "arm": "primary",
        "task_id": "task-a",
        "model_identity": "synthetic-model",
        "server_fingerprint": "f" * 64,
        "output_root": str(root.resolve()),
        "proxy_ready_file": None,
        "capture_drain_file": str((root / "capture_drain.json").resolve()),
    }
    _write_json(root / "JOB_REGISTERED.json", manifest)


def _write_registered_pair(root: Path) -> None:
    submission = {"task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    canonical = json.dumps(submission, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    records = {
        "metadata": {
            "checkpoint_sequence": 1,
            "last_checkpoint_submission_sha256": hashlib.sha256(canonical).hexdigest(),
            "last_checkpoint_record_count": 1,
        },
        "records": [{"task_id": "task-a", "test_index": 0, "attempt_1": None, "attempt_2": None}],
    }
    pilot = root / "pilot"
    pilot.mkdir(parents=True, exist_ok=True)
    _write_json(pilot / "submission.json", submission)
    _write_json(pilot / "records.json", records)


def test_checkpoint_collector_publishes_before_supervisor_returns(tmp_path):
    """The real aggregator observes a delayed pilot pair during a live run."""

    bundle, manifest_sha, output, _ = _bundle(tmp_path)
    calls: list[dict[str, object]] = []
    holder: dict[str, object] = {}

    class DelayedSupervisor:
        jobs = ()

        def run(self):
            job_root = output / "jobs" / "primary" / "task-a"
            job_root.mkdir(parents=True)
            _write_registered_job(job_root)
            submission = {"task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
            (job_root / "pilot").mkdir()
            _write_json(job_root / "pilot" / "submission.json", submission)
            # The collector must treat this normal startup state as not ready,
            # then publish only after the matching records arrive.
            time.sleep(0.04)
            _write_registered_pair(job_root)
            deadline = time.monotonic() + 2.0
            checkpoint_dir = job_root / "pilot" / "task_checkpoints"
            while time.monotonic() < deadline:
                if list(checkpoint_dir.glob("*.COMPLETE.json")):
                    holder["checkpoint_seen_before_return"] = True
                    break
                time.sleep(0.01)
            return {"status": "completed", "synthetic": True}

    def build(**kwargs):
        calls.append(kwargs)
        if len(calls) == 3:
            supervisor = DelayedSupervisor()
            holder["supervisor"] = supervisor
            return supervisor
        return _CompletedSupervisor()

    result = tail.run_tail(
        bundle,
        manifest_sha,
        entrypoint_path=None,
        build_supervisor=build,
        gpu_query=lambda: "",
        sleep=lambda _seconds: None,
        poll_seconds=0.01,
    )

    assert result["status"] == "completed"
    assert holder.get("checkpoint_seen_before_return") is True
    checkpoint_dir = output / "jobs" / "primary" / "task-a" / "pilot" / "task_checkpoints"
    assert list(checkpoint_dir.glob("*.COMPLETE.json"))
    status = json.loads((output / tail.CHECKPOINT_COLLECTOR_STATUS).read_text(encoding="utf-8"))
    assert status["state"] == "final"
    assert status["final"] is True
    assert status["complete_jobs"] == 1
    assert status["last_good_scan"]["complete_jobs"] == 1


def test_checkpoint_collector_finalizes_and_joins_when_supervisor_fails(tmp_path):
    bundle, manifest_sha, output, _ = _bundle(tmp_path)
    calls = []

    class FailingSupervisor:
        jobs = ()

        def run(self):
            time.sleep(0.03)
            raise RuntimeError("synthetic supervisor failure")

    def build(**kwargs):
        calls.append(kwargs)
        return FailingSupervisor() if len(calls) == 3 else _CompletedSupervisor()

    with pytest.raises(RuntimeError, match="synthetic supervisor failure"):
        tail.run_tail(
            bundle,
            manifest_sha,
            entrypoint_path=None,
            build_supervisor=build,
            gpu_query=lambda: "",
            sleep=lambda _seconds: None,
            poll_seconds=0.01,
        )

    status = json.loads((output / tail.CHECKPOINT_COLLECTOR_STATUS).read_text(encoding="utf-8"))
    assert status["final"] is True
    assert status["state"] == "final_incomplete"
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("owned-tail-checkpoints-")]


def test_checkpoint_collector_surfaces_integrity_error_without_raising(tmp_path):
    def broken_aggregate(_jobs_root):
        raise ValueError("identity binding mismatch")

    collector = tail.TailCheckpointCollector(
        tmp_path / "output",
        "tail-test",
        aggregate=broken_aggregate,
        interval_seconds=0.01,
    )
    (tmp_path / "output" / "jobs").mkdir(parents=True)
    summary = collector.scan()
    status = json.loads(
        (tmp_path / "output" / tail.CHECKPOINT_COLLECTOR_STATUS).read_text(encoding="utf-8")
    )
    assert summary["registered_jobs"] == 0
    assert status["state"] == "error"
    assert status["error_count"] == 1
    assert "identity binding mismatch" in status["last_error"]


def test_checkpoint_collector_distinguishes_partial_projection_from_complete_task(tmp_path):
    output = tmp_path / "output"
    (output / "jobs").mkdir(parents=True)
    collector = tail.TailCheckpointCollector(
        output,
        "tail-test",
        aggregate=lambda _jobs: [
            {
                "status": "complete",
                "payload": {"task_status": "partial"},
            }
        ],
    )

    summary = collector.scan(final=True)
    status = json.loads((output / tail.CHECKPOINT_COLLECTOR_STATUS).read_text(encoding="utf-8"))

    assert summary["published_jobs"] == 1
    assert summary["complete_jobs"] == 0
    assert summary["partial_jobs"] == 1
    assert status["state"] == "final_incomplete"


def test_checkpoint_collector_isolates_bad_job_and_publishes_healthy_peer(tmp_path):
    output = tmp_path / "output"
    healthy = output / "jobs" / "primary" / "task-a"
    healthy.mkdir(parents=True)
    _write_registered_job(healthy)
    _write_registered_pair(healthy)
    bad = output / "jobs" / "broken" / "task-b"
    bad.mkdir(parents=True)
    _write_json(bad / "JOB_REGISTERED.json", {"schema": "corrupt"})

    collector = tail.TailCheckpointCollector(output, "tail-test")
    summary = collector.scan(final=True)
    status = json.loads((output / tail.CHECKPOINT_COLLECTOR_STATUS).read_text(encoding="utf-8"))

    assert summary["registered_jobs"] == 2
    assert summary["published_jobs"] == 1
    assert summary["complete_jobs"] == 1
    assert summary["error_jobs"] == 1
    assert status["state"] == "final_incomplete"
    assert status["job_errors"][0]["identity"] == {"arm": "broken", "task_id": "task-b"}
    assert list((healthy / "pilot" / "task_checkpoints").glob("*.COMPLETE.json"))


def test_restart_refusal_does_not_publish_failure_or_overwrite_markers(tmp_path):
    bundle, manifest_sha, output, _ = _bundle(tmp_path)
    output.mkdir()
    (output / "STARTED").write_text("old-start\n", encoding="utf-8")
    with pytest.raises(tail.TailQueueError, match="refusing to restart"):
        tail.run_tail(
            bundle,
            manifest_sha,
            entrypoint_path=None,
            build_supervisor=_builder([]),
            gpu_query=lambda: "",
            sleep=lambda _seconds: None,
        )
    assert (output / "STARTED").read_text(encoding="utf-8") == "old-start\n"
    assert not (output / "FAILED").exists()
    assert not (output / "TERMINAL").exists()


def test_partial_json_marker_also_refuses_restart(tmp_path):
    bundle, manifest_sha, output, _ = _bundle(tmp_path)
    output.mkdir()
    old = '{"old": true}\n'
    (output / "STARTED.json").write_text(old, encoding="utf-8")
    with pytest.raises(tail.TailQueueError, match="refusing to restart"):
        tail.run_tail(
            bundle,
            manifest_sha,
            entrypoint_path=None,
            build_supervisor=_builder([]),
            gpu_query=lambda: "",
            sleep=lambda _seconds: None,
        )
    assert (output / "STARTED.json").read_text(encoding="utf-8") == old
    assert not (output / "FAILED").exists()
    assert not (output / "TERMINAL").exists()


def test_lock_contention_does_not_write_peer_receipts(tmp_path):
    bundle, manifest_sha, output, _ = _bundle(tmp_path)
    output.mkdir()
    lock = (output / "RUN.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(tail.TailQueueError, match="run lock"):
            tail.run_tail(
                bundle,
                manifest_sha,
                entrypoint_path=None,
                build_supervisor=_builder([]),
                gpu_query=lambda: "",
                sleep=lambda _seconds: None,
            )
        assert not (output / "QUEUE_STATUS.json").exists()
        assert not (output / "FAILED").exists()
        assert not (output / "TERMINAL").exists()
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def test_repeated_signal_is_latched_until_cleanup_finishes():
    previous, state = tail._install_signal_handlers()
    handler = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(tail.TailQueueInterrupted):
            handler(signal.SIGTERM, None)
        handler(signal.SIGTERM, None)
        assert state["interrupted"] is True
    finally:
        tail._restore_signal_handlers(previous)


def test_builder_failure_gets_owned_failure_terminal(tmp_path):
    bundle, manifest_sha, output, _ = _bundle(tmp_path)

    calls = {"count": 0}

    def fail_after_validation(**_kwargs):
        calls["count"] += 1
        if calls["count"] == 3:
            raise RuntimeError("synthetic supervisor construction failure")
        return _CompletedSupervisor()

    with pytest.raises(RuntimeError, match="synthetic supervisor"):
        tail.run_tail(
            bundle,
            manifest_sha,
            entrypoint_path=None,
            build_supervisor=fail_after_validation,
            gpu_query=lambda: "",
            sleep=lambda _seconds: None,
        )
    receipt = json.loads((output / "TERMINAL.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert "synthetic supervisor" in receipt["error"]


def test_standalone_validate_uses_bundle_local_scripts_package(tmp_path):
    bundle, _manifest_sha, _output, _ = _bundle(tmp_path)
    scripts = bundle / "scripts"
    scripts.mkdir()
    entrypoint = scripts / "run_opencode_owned_tail.py"
    shutil.copy2(Path(tail.__file__), entrypoint)
    (scripts / "opencode_owned_tail_runtime.py").write_text(
        "from types import SimpleNamespace\n"
        "def build_owned_tail_supervisor(**_kwargs):\n"
        "    return SimpleNamespace(jobs=())\n",
        encoding="utf-8",
    )
    manifest_sha = _refresh_manifest(bundle)
    completed = subprocess.run(
        [
            sys.executable,
            str(entrypoint),
            "--bundle",
            str(bundle),
            "--expected-manifest-sha256",
            manifest_sha,
            "--mode",
            "validate",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "validated"
    assert not (tmp_path / "tail-output").exists()
