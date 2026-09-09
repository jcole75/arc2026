from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import acknowledge_arc_early_snapshot_remote_clock as ack
from scripts import watch_arc_early_snapshot_remote_clock as watch


def _bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _write(path: Path, value: object) -> bytes:
    data = _bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_config(tmp_path: Path) -> tuple[watch.WatchConfig, Path, Path, Path]:
    plan = tmp_path / "plan.json"
    challenges = tmp_path / "challenges.json"
    _write(plan, {"run_id": "run-1", "task_count": 1})
    _write(challenges, {"abcdef12": {"train": [], "test": [{"input": [[1]]}]}})
    capture_root = tmp_path / "capture"
    sidecar_root = tmp_path / "sidecar"
    key = tmp_path / "id_ed25519"
    key.write_text("key placeholder\n", encoding="utf-8")
    capture_config = tmp_path / "capture-config.json"
    capture_payload = {
        "schema_version": "opencode-registered-arc-capture-config-v1",
        "archive_root": str(tmp_path / "archive"),
        "challenge_sha256": _sha(challenges),
        "challenges_path": str(challenges),
        "execution_id": "v1",
        "output_root": str(capture_root),
        "plan_path": str(plan),
        "plan_sha256": _sha(plan),
        "run_id": "run-1",
        "ssh_host": "ubuntu@192.0.2.1",
        "ssh_key": str(key),
        "stage": "text",
        "teacher_seconds": 0,
    }
    _write(capture_config, capture_payload)
    dependency_hashes = {
        name: _sha(Path(watch.__file__).resolve().parent / name)
        for name in watch.FROZEN_CAPTURE_DEPENDENCIES
    }
    sidecar = tmp_path / "watcher-config.json"
    sidecar_payload = {
        "schema_version": watch.SCHEMA,
        "run_id": "run-1",
        "capture_config_path": str(capture_config),
        "capture_config_sha256": _sha(capture_config),
        "expected_execution_id": "v1",
        "expected_plan_path": str(plan),
        "expected_plan_sha256": _sha(plan),
        "challenges_path": str(challenges),
        "challenge_sha256": _sha(challenges),
        "capture_output_root": str(capture_root),
        "output_root": str(sidecar_root),
        "ssh_host": "ubuntu@192.0.2.1",
        "ssh_key": str(key),
        "dependency_hashes": dependency_hashes,
        "poll_seconds": 15,
    }
    _write(sidecar, sidecar_payload)
    return watch.load_config(sidecar), capture_config, plan, challenges


def _write_execution(config: watch.WatchConfig) -> Path:
    execution = config.execution_root
    implementation = {
        name: config.dependency_hashes[name]
        for name in watch.FROZEN_CAPTURE_DEPENDENCIES[:-1]
    }
    binding = {
        "schema_version": watch.CAPTURE_EXECUTION_SCHEMA,
        "run_id": config.run_id,
        "stage": "text",
        "execution_id": config.execution_id,
        "config_path": str(config.capture_config_path),
        "config_sha256": config.capture_config_sha256,
        "plan_path": str(config.plan_path),
        "plan_sha256": config.plan_sha256,
        "challenges_path": str(config.challenges_path),
        "challenge_sha256": config.challenge_sha256,
        "output_root": str(config.capture_output_root),
        "implementation_sha256": implementation,
        "task_count": 15,
        "query_labels_read": False,
        "remote_writes": False,
        "model_feedback_sent": False,
    }
    _write(execution / "EXECUTION.json", binding)
    return execution


def _write_status(config: watch.WatchConfig, *, state="running", final_scan=False) -> None:
    _write(config.capture_output_root / "STATUS.json", {
        "schema_version": watch.CAPTURE_STATUS_SCHEMA,
        "run_id": config.run_id,
        "stage": "text",
        "execution_id": config.execution_id,
        "state": state,
        "generated_unix": 100.0,
        "started_unix": 90.0,
        "terminal_unix": 100.0 if final_scan else None,
        "scan_count": 1,
        "final_scan": final_scan,
        "query_labels_read": False,
        "remote_writes": False,
        "scoring_performed": False,
    })


def _write_snapshot(config: watch.WatchConfig, snapshot_id="snapshot-1") -> Path:
    directory = config.snapshot_root / snapshot_id
    submission = {"abcdef12": [{"attempt_1": [[2]], "attempt_2": []}]}
    submission_path = directory / "submission.json"
    submission_bytes = _write(submission_path, submission)
    manifest = {
        "schema_version": "opencode-early-submission-v1",
        "run_id": config.run_id,
        "selection_uses_query_labels": False,
        "expected_tasks": 1,
        "expected_queries": 1,
        "submission_sha256": hashlib.sha256(submission_bytes).hexdigest(),
    }
    manifest_path = directory / "manifest.json"
    manifest_bytes = _write(manifest_path, manifest)
    receipt = {
        "schema_version": "opencode-early-submission-receipt-v1",
        "snapshot_id": snapshot_id,
        "run_id": config.run_id,
        "submission_path": str(submission_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "scoring_performed": False,
    }
    receipt_path = directory / "receipt.json"
    receipt_bytes = _write(receipt_path, receipt)
    complete = {
        "schema_version": "opencode-early-submission-complete-v1",
        "status": "complete",
        "snapshot_id": snapshot_id,
        "submission_sha256": hashlib.sha256(submission_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
    }
    complete_path = directory / "COMPLETE.json"
    _write(complete_path, complete)
    return complete_path


def _real_ack(*, complete_path, output_path, host, key):
    return ack.acknowledge_snapshot(
        complete_path=complete_path, output_path=output_path,
        host=host, key=key,
        clock_reader=lambda *_: {
            "ssh_host": host,
            "host_sent_unix": 100.0,
            "host_received_unix": 100.25,
            "host_monotonic_sent": 10.0,
            "host_monotonic_received": 10.25,
            "round_trip_seconds": 0.25,
            "monotonic_elapsed_seconds": 0.25,
            "remote_ack_unix": 200.0,
            "remote_time_read_completed": True,
            "remote_writes": False,
        },
    )


def test_once_waits_for_exact_execution_binding(tmp_path):
    config, *_ = _make_config(tmp_path)
    result = watch.run(config, once=True, now_fn=lambda: 10.0)
    assert result["status"] == "queued"
    assert result["complete_markers_seen"] == 0
    assert result["query_labels_read"] is False
    assert json.loads(config.status_path.read_text())["status"] == "queued"


def test_once_acks_complete_snapshot_and_records_final_scan_observation(tmp_path):
    config, *_ = _make_config(tmp_path)
    _write_execution(config)
    _write_status(config, state="complete", final_scan=True)
    _write_snapshot(config)
    result = watch.run(config, once=True, acknowledge_fn=_real_ack, now_fn=lambda: 20.0)
    ack_path = config.ack_root / "snapshot-1.json"
    assert result["status"] == "running"
    assert result["complete_markers_seen"] == 1
    assert result["acknowledged_snapshot_ids"] == ["snapshot-1"]
    assert result["pending_snapshot_ids"] == []
    assert result["collector_final_scan_verified"] is True
    assert ack_path.is_file()
    assert result["scoring_performed"] is False


def test_completed_file_alone_does_not_imply_final_drain(tmp_path):
    config, *_ = _make_config(tmp_path)
    _write_execution(config)
    config.capture_output_root.joinpath("COMPLETED").parent.mkdir(parents=True, exist_ok=True)
    config.capture_output_root.joinpath("COMPLETED").write_text("done\n", encoding="utf-8")
    result = watch.run(config, once=True, now_fn=lambda: 20.0)
    assert result["status"] == "running"
    assert result["collector_status"]["available"] is False
    assert result["collector_final_scan_verified"] is False


def test_incomplete_snapshot_marker_is_ignored(tmp_path):
    config, *_ = _make_config(tmp_path)
    _write_execution(config)
    _write_status(config)
    incomplete = config.snapshot_root / "unfinished"
    incomplete.mkdir(parents=True)
    (incomplete / "manifest.json").write_text("{}", encoding="utf-8")
    result = watch.run(config, once=True, now_fn=lambda: 20.0)
    assert result["status"] == "running"
    assert result["complete_markers_seen"] == 0
    assert result["acknowledged_snapshot_ids"] == []


def test_existing_ack_is_preserved_without_second_remote_read(tmp_path):
    config, *_ = _make_config(tmp_path)
    _write_execution(config)
    _write_status(config)
    _write_snapshot(config)
    watch.run(config, once=True, acknowledge_fn=_real_ack, now_fn=lambda: 20.0)

    def should_not_run(**_):
        raise AssertionError("existing acknowledgement was replaced")

    result = watch.run(config, once=True, acknowledge_fn=should_not_run, now_fn=lambda: 21.0)
    assert result["status"] == "running"
    assert result["acknowledged_snapshot_ids"] == ["snapshot-1"]


def test_prior_error_is_retryable_but_invalid_receipt_is_never_overwritten(tmp_path):
    config, *_ = _make_config(tmp_path)
    _write_execution(config)
    _write_status(config)
    _write_snapshot(config)
    calls = 0

    def fails_once(**_):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary SSH failure")
        return _real_ack(**_)

    first = watch.run(config, once=True, acknowledge_fn=fails_once, now_fn=lambda: 20.0)
    assert first["status"] == "error"
    second = watch.run(config, once=True, acknowledge_fn=fails_once, now_fn=lambda: 21.0)
    assert second["status"] == "running"
    assert (config.ack_root / "snapshot-1.json").is_file()

    (config.ack_root / "snapshot-1.json").write_text("bad\n", encoding="utf-8")

    def should_not_run(**_):
        raise AssertionError("invalid acknowledgement was replaced")

    third = watch.run(config, once=True, acknowledge_fn=should_not_run,
                      now_fn=lambda: 22.0)
    assert third["status"] == "error"
    assert (config.ack_root / "snapshot-1.json").read_text(encoding="utf-8") == "bad\n"


def test_dependency_drift_is_reported_before_snapshot_ack(tmp_path, monkeypatch):
    config, *_ = _make_config(tmp_path)
    monkeypatch.setattr(watch, "_validate_dependency_hashes", lambda *_: {
        **config.dependency_hashes,
        "opencode_early_submission.py": "0" * 64,
    })
    result = watch.run(config, once=True, now_fn=lambda: 20.0)
    assert result["status"] == "error"
    assert "dependency" in result["errors"][0]["error"]


def test_capture_execution_mismatch_is_error_and_no_ack(tmp_path):
    config, *_ = _make_config(tmp_path)
    _write_execution(config)
    path = config.execution_root / "EXECUTION.json"
    binding = json.loads(path.read_text())
    binding["config_sha256"] = "0" * 64
    _write(path, binding)
    _write_snapshot(config)
    result = watch.run(config, once=True, now_fn=lambda: 20.0)
    assert result["status"] == "error"
    assert not config.ack_root.exists()


def test_load_config_rejects_capture_config_hash_drift(tmp_path):
    config, capture_config, *_ = _make_config(tmp_path)
    capture_config.write_text(capture_config.read_text() + "\n", encoding="utf-8")
    with pytest.raises(watch.WatchError, match="capture config hash mismatch"):
        watch.load_config(config.config_path)
