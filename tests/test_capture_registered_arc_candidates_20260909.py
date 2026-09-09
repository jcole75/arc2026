from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import sys
import time

import pytest


sys.path.insert(0, str(Path(__file__).parents[1]))

from scripts import capture_registered_arc_candidates_20260909 as capture


def _panel() -> dict[str, dict[str, list[dict[str, list[list[int]]]]]]:
    return {
        f"{index:08x}": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        }
        for index in range(15)
    }


def _fixture(tmp_path: Path) -> tuple[Path, capture.CaptureConfig, dict[str, Path]]:
    storage = tmp_path / "approved"
    storage.mkdir()
    panel_path = storage / "challenges.json"
    panel_path.write_text(json.dumps(_panel(), sort_keys=True) + "\n", encoding="utf-8")
    panel_sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    plan_path = storage / "PLAN.json"
    plan_path.write_text(
        json.dumps({
            "run_id": "native-pair-test",
            "task_count": 15,
            "challenge_sha256": panel_sha,
            "query_solution_file_read": False,
        }, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    ssh_key = storage / "id_ed25519"
    ssh_key.write_text("fixture key\n", encoding="utf-8")
    archive_root = storage / "archive_evidence"
    archive_root.mkdir()
    output_root = storage / "capture_output"
    start_marker = storage / "markers" / "text" / "STARTED"
    terminal_marker = storage / "markers" / "text" / "TERMINAL"
    payload = {
        "schema_version": capture.CONFIG_SCHEMA,
        "run_id": "native-pair-test",
        "stage": "text",
        "plan_path": str(plan_path),
        "plan_sha256": plan_sha,
        "challenges_path": str(panel_path),
        "challenge_sha256": panel_sha,
        "archive_root": str(archive_root),
        "remote_scratch_root": "/remote/runs/native-pair-test/text/pilot/scratch",
        "remote_records_path": "/remote/runs/native-pair-test/text/pilot/records.json",
        "start_marker": str(start_marker),
        "terminal_marker": str(terminal_marker),
        "output_root": str(output_root),
        "ssh_host": "ubuntu@example.test",
        "ssh_key": str(ssh_key),
        "execution_id": "v1",
        "poll_seconds": 0.01,
        "teacher_seconds": 0,
    }
    config_path = tmp_path / "CONFIG.json"
    config_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    config = capture.load_config(config_path, approved_storage_root=storage)
    return config_path, config, {
        "storage": storage,
        "start": start_marker,
        "terminal": terminal_marker,
        "output": output_root,
    }


def test_load_config_binds_fixed_panel_and_zero_teacher_charge(tmp_path):
    _, config, paths = _fixture(tmp_path)

    assert config.stage == "text"
    assert config.teacher_seconds == 0
    assert config.archive_root.name == "archive_evidence"
    assert config.output_root == paths["output"]


def test_load_config_rejects_teacher_charge_and_panel_drift(tmp_path):
    config_path, _, paths = _fixture(tmp_path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["teacher_seconds"] = 1
    config_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="zero teacher"):
        capture.load_config(config_path, approved_storage_root=paths["storage"])

    payload["teacher_seconds"] = 0
    payload["plan_sha256"] = "0" * 64
    config_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="plan hash"):
        capture.load_config(config_path, approved_storage_root=paths["storage"])


def test_run_once_waits_for_explicit_started_marker(tmp_path):
    _, config, paths = _fixture(tmp_path)
    calls = []

    def scan(*args):
        calls.append(args)
        return {"ok": True, "candidates": []}

    result = capture.run(config, once=True, scan_fn=scan)

    assert result["state"] == "waiting_for_started"
    assert calls == []
    status = json.loads((paths["output"] / "STATUS.json").read_text(encoding="utf-8"))
    assert status["state"] == "waiting_for_started"
    assert not (paths["output"] / "executions" / "v1" / "LATEST.json").exists()


def test_terminal_marker_gets_one_final_uniform_fifteen_task_scan(tmp_path):
    _, config, paths = _fixture(tmp_path)
    now = time.time()
    paths["start"].parent.mkdir(parents=True)
    paths["start"].write_text(f"{now - 5}\n", encoding="utf-8")
    paths["terminal"].write_text(f"{now - 1}\n", encoding="utf-8")
    calls = []

    def scan(_config, task_ids, known_hashes, expected_counts):
        calls.append((task_ids, known_hashes, expected_counts))
        return {"ok": True, "candidates": []}

    result = capture.run(config, scan_fn=scan)

    assert result["tasks_scanned"] == 15
    assert len(calls) == 1
    task_ids, known_hashes, expected_counts = calls[0]
    assert task_ids == sorted(_panel())
    assert set(known_hashes) == set(task_ids)
    assert all(value == 1 for value in expected_counts.values())
    assert result["teacher_seconds_charged_separately"] == 0
    status = json.loads((paths["output"] / "STATUS.json").read_text(encoding="utf-8"))
    assert status["state"] == "complete"
    assert status["final_scan"] is True
    assert status["terminal_unix"] == pytest.approx(now - 1, abs=1)


def test_terminal_appearing_during_scan_triggers_second_scan(tmp_path):
    _, config, paths = _fixture(tmp_path)
    now = time.time()
    paths["start"].parent.mkdir(parents=True)
    paths["start"].write_text(f"{now - 5}\n", encoding="utf-8")
    calls = []

    def scan(*args):
        calls.append(args)
        if len(calls) == 1:
            paths["terminal"].write_text(f"{time.time()}\n", encoding="utf-8")
        return {"ok": True, "candidates": []}

    result = capture.run(config, scan_fn=scan)

    assert len(calls) == 2
    assert result["tasks_scanned"] == 15
    status = json.loads((paths["output"] / "STATUS.json").read_text(encoding="utf-8"))
    assert status["scan_count"] == 2
    assert status["final_scan"] is True


def test_nonterminal_once_run_does_not_infer_completion_from_empty_scan(tmp_path):
    _, config, paths = _fixture(tmp_path)
    now = time.time()
    paths["start"].parent.mkdir(parents=True)
    paths["start"].write_text(f"{now - 5}\n", encoding="utf-8")

    result = capture.run(
        config, once=True,
        scan_fn=lambda *_args: {"ok": True, "candidates": []},
    )

    assert result["tasks_scanned"] == 15
    status = json.loads((paths["output"] / "STATUS.json").read_text(encoding="utf-8"))
    assert status["state"] == "running"
    assert status["final_scan"] is False
    assert status["terminal_unix"] is None


def test_capture_queues_source_and_replays_only_label_safe_provenance(tmp_path, monkeypatch):
    _, config, paths = _fixture(tmp_path)
    now = time.time()
    paths["start"].parent.mkdir(parents=True)
    paths["start"].write_text(f"{now - 5}\n", encoding="utf-8")
    source = b"def transform(grid):\n    return grid\n"
    source_sha = hashlib.sha256(source).hexdigest()
    worker_calls = []
    publish_calls = []

    def scan(*_args):
        return {
            "ok": True,
            "candidates": [{
                "task_id": "00000000",
                "source_sha256": source_sha,
                "source_b64": base64.b64encode(source).decode("ascii"),
                "remote_records_metadata": {"status": "running", "terminal": False},
                "remote_observed_unix": now - 1,
            }],
        }

    def worker(request_path, worker_root, worker_config):
        worker_calls.append((Path(request_path), Path(worker_root), worker_config))
        return {
            "status": "published",
            "candidate_published": True,
            "candidate_id": "candidate-fixture",
            "failure_kind": None,
            "error": None,
        }

    def publish(**kwargs):
        publish_calls.append(kwargs)
        return {"snapshot_id": f"fixture-{len(publish_calls)}", "available_queries": 0}

    monkeypatch.setattr(capture, "run_queued_request", worker)
    monkeypatch.setattr(capture, "publish_submission", publish)
    result = capture.run(config, once=True, scan_fn=scan)

    assert result["new_source_count"] == 1
    assert len(worker_calls) == 1
    assert len(publish_calls) == 2  # per-candidate checkpoint and final state
    request_path = worker_calls[0][0]
    request = json.loads(request_path.read_text(encoding="utf-8"))
    event = request["original_stage_event"]
    assert event["source_sha256"] == source_sha
    assert event["remote_task_activity"] == "running"
    assert event["remote_task_terminal_at_observation"] is False
    assert "records" not in event
    assert request["run_id"] == config.run_id
    assert request["task_id"] == "00000000"
