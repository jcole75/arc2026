from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import threading
import time
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import opencode_early_answer_consumer as consumer
from scripts.opencode_early_snapshot_queue import create_task_sink


def _task() -> dict:
    return {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    }


def _source(value: int = 1) -> bytes:
    return (
        "def transform(grid):\n"
        f"    return [[{value} for _ in row] for row in grid]\n"
    ).encode()


def _event(source: bytes, ordinal: int = 0) -> dict:
    return {
        "snapshot_index": ordinal,
        "stage": "solver",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_bytes": len(source),
        "observed_unix": 100.0 + ordinal,
        "lifecycle_evidence": "in_process_stage_callback",
        "stage_returned_at_observation": False,
        "test_inputs_executed_in_callback": False,
    }


def _challenge_file(tmp_path: Path, task_id: str = "aaaaaaaa") -> Path:
    path = tmp_path / "bundle" / "challenges.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({task_id: _task()}, sort_keys=True), encoding="utf-8")
    return path


def _queue(tmp_path: Path, task_id: str = "aaaaaaaa", source: bytes | None = None):
    queue = tmp_path / "queue"
    scratch = tmp_path / "solver-workspace"
    source = source or _source()
    sink = create_task_sink(
        queue_root=queue,
        scratch_root=scratch,
        task_id=task_id,
        task=_task(),
        challenge_path="/lambda/bundle/challenges.json",
        challenge_sha256="1" * 64,
        provenance_path="/lambda/bundle/PLAN.json",
        provenance_sha256="2" * 64,
        provenance={"stage": "solver"},
        run_id="run-1",
    )
    result = sink(source, _event(source))
    return queue, scratch, result


def _fake_published(request_path, output_root, config):
    return {
        "status": "published",
        "test_inputs_executed_by_host": True,
        "candidate_published": True,
        "submission_candidate_path": str(Path(output_root) / "candidate.json"),
        "model_feedback_sent": False,
        "scoring_performed": False,
    }


def test_consumer_uses_bounded_concurrency_and_is_idempotent(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    scratch = tmp_path / "solver-workspace"
    for index in range(4):
        task_id = f"{index + 1:08x}"
        sink = create_task_sink(
            queue_root=queue,
            scratch_root=scratch,
            task_id=task_id,
            task=_task(),
            challenge_path="/lambda/challenges.json",
            challenge_sha256="1" * 64,
            provenance_path="/lambda/PLAN.json",
            provenance_sha256="2" * 64,
            provenance={"stage": "solver"},
            run_id="run-1",
        )
        source = _source(index + 1)
        sink(source, _event(source, index))

    active = 0
    maximum = 0
    lock = threading.Lock()

    def bounded_worker(request_path, output_root, config):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return _fake_published(request_path, output_root, config)

    monkeypatch.setattr(consumer, "run_queued_request", bounded_worker)
    output = tmp_path / "consumer-output"
    summary = consumer.consume_once(
        queue_root=queue,
        output_root=output,
        solver_workspaces=[scratch],
        consumer_config=consumer.ConsumerConfig(max_workers=2, max_attempts=1),
    )
    assert summary["counts"] == {"completed": 4}
    assert maximum == 2
    again = consumer.consume_once(
        queue_root=queue,
        output_root=output,
        solver_workspaces=[scratch],
        consumer_config=consumer.ConsumerConfig(max_workers=2, max_attempts=1),
    )
    assert again["processed"] == 0
    assert len(list((output / "completed").glob("*.json"))) == 4


def test_retries_unexpected_exception_but_not_permanent_worker_rejection(tmp_path, monkeypatch):
    queue, scratch, _ = _queue(tmp_path)
    calls = defaultdict(int)

    def flaky(request_path, output_root, config):
        calls["flaky"] += 1
        if calls["flaky"] == 1:
            raise OSError("temporary worker transport")
        return _fake_published(request_path, output_root, config)

    monkeypatch.setattr(consumer, "run_queued_request", flaky)
    output = tmp_path / "flaky-output"
    result = consumer.consume_once(
        queue_root=queue,
        output_root=output,
        solver_workspaces=[scratch],
        consumer_config=consumer.ConsumerConfig(max_attempts=2),
    )
    assert result["counts"] == {"completed": 1}
    assert calls["flaky"] == 2

    queue2, scratch2, _ = _queue(tmp_path / "permanent")
    rejected_calls = {"count": 0}

    def rejected(request_path, output_root, config):
        rejected_calls["count"] += 1
        return {"status": "rejected", "test_inputs_executed_by_host": True,
                "candidate_published": False, "model_feedback_sent": False}

    monkeypatch.setattr(consumer, "run_queued_request", rejected)
    output2 = tmp_path / "permanent-output"
    first = consumer.consume_once(
        queue_root=queue2,
        output_root=output2,
        solver_workspaces=[scratch2],
        consumer_config=consumer.ConsumerConfig(max_attempts=4),
    )
    second = consumer.consume_once(
        queue_root=queue2,
        output_root=output2,
        solver_workspaces=[scratch2],
        consumer_config=consumer.ConsumerConfig(max_attempts=4),
    )
    assert first["counts"] == {"permanent_worker_failure": 1}
    assert second["processed"] == 0
    assert second["durable_health"]["healthy"] is False
    assert rejected_calls["count"] == 1


def test_invalid_complete_marker_is_accounted_once(tmp_path, monkeypatch):
    queue, scratch, result = _queue(tmp_path)
    marker = queue / result["marker_path"]
    value = json.loads(marker.read_text())
    value["status"] = "queued"
    marker.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))
    called = {"count": 0}

    def should_not_run(*args):
        called["count"] += 1
        raise AssertionError("invalid marker reached worker")

    monkeypatch.setattr(consumer, "run_queued_request", should_not_run)
    output = tmp_path / "output"
    first = consumer.consume_once(queue_root=queue, output_root=output, solver_workspaces=[scratch])
    second = consumer.consume_once(queue_root=queue, output_root=output, solver_workspaces=[scratch])
    assert first["invalid_queue_items"] == 1
    assert second["invalid_queue_items"] == 0
    assert second["durable_health"]["invalid_queue_records"] == 1
    assert second["durable_health"]["healthy"] is False
    assert called["count"] == 0
    assert len(list((output / "invalid").glob("*.json"))) == 1


@pytest.mark.parametrize("failure_kind,expected_exit", [
    ("candidate_rejection", 0),
    ("infrastructure_error", 1),
    ("integrity_error", 1),
    (None, 1),
    ("unknown_future_kind", 1),
])
def test_cli_rejection_health_survives_restart(tmp_path, monkeypatch, failure_kind, expected_exit):
    queue, scratch, _ = _queue(tmp_path)
    calls = []

    def reject(*args):
        calls.append(1)
        return {"status": "rejected", "failure_kind": failure_kind,
                "candidate_published": False, "test_inputs_executed_by_host": False}

    monkeypatch.setattr(consumer, "run_queued_request", reject)
    argv = ["--queue-root", str(queue), "--output-root", str(tmp_path / "output"),
            "--solver-workspace", str(scratch), "--once"]
    assert consumer.main(argv) == expected_exit
    assert consumer.main(argv) == expected_exit
    assert len(calls) == 1


def test_cli_invalid_queue_remains_failure_after_restart(tmp_path):
    queue, scratch, result = _queue(tmp_path)
    marker = queue / result["marker_path"]
    marker.write_text("{}")
    argv = ["--queue-root", str(queue), "--output-root", str(tmp_path / "output"),
            "--solver-workspace", str(scratch), "--once"]
    assert consumer.main(argv) == 1
    assert consumer.main(argv) == 1


def test_watch_waits_for_terminal_marker_then_drains_final_marker(tmp_path, monkeypatch):
    queue, scratch, _ = _queue(tmp_path, task_id="aaaaaaaa")
    second_source = _source(7)
    terminal = tmp_path / "terminal.marker"
    terminal.write_text("terminal\n")
    published_second = {"done": False}
    original_sleep = consumer.time.sleep

    def sleep_and_publish(seconds):
        if not published_second["done"]:
            sink = create_task_sink(
                queue_root=queue,
                scratch_root=scratch,
                task_id="bbbbbbbb",
                task=_task(),
                challenge_path="/lambda/challenges.json",
                challenge_sha256="1" * 64,
                provenance_path="/lambda/PLAN.json",
                provenance_sha256="2" * 64,
                provenance={"stage": "solver"},
                run_id="run-1",
            )
            sink(second_source, _event(second_source, 0))
            published_second["done"] = True
        original_sleep(0)

    monkeypatch.setattr(consumer.time, "sleep", sleep_and_publish)
    monkeypatch.setattr(consumer, "run_queued_request", _fake_published)
    summary = consumer.consume_watch(
        queue_root=queue,
        output_root=tmp_path / "output",
        terminal_marker=terminal,
        solver_workspaces=[scratch],
        consumer_config=consumer.ConsumerConfig(
            max_workers=1, max_attempts=1, poll_seconds=0, drain_idle_polls=2
        ),
    )
    assert summary["status"] == "drained"
    assert summary["terminal_marker_observed"] is True
    assert summary["counts"] == {"completed": 2}


def test_roots_cannot_overlap_solver_workspace(tmp_path):
    queue, scratch, _ = _queue(tmp_path)
    with pytest.raises(consumer.ConsumerError, match="outside solver workspace"):
        consumer.consume_once(
            queue_root=queue,
            output_root=scratch / "output",
            solver_workspaces=[scratch],
        )
    nested_workspace = tmp_path / "consumer-tree" / "solver"
    with pytest.raises(consumer.ConsumerError, match="outside solver workspace"):
        consumer.consume_once(
            queue_root=queue,
            output_root=tmp_path / "consumer-tree",
            solver_workspaces=[nested_workspace],
        )
    with pytest.raises(consumer.ConsumerError, match="solver_workspace is required"):
        consumer.consume_once(queue_root=queue, output_root=tmp_path / "unbound-output")


def test_checkpoint_is_published_initially_and_after_each_finished_request(tmp_path, monkeypatch):
    queue, scratch, _ = _queue(tmp_path)
    calls = []

    def fake_publish(checkpoint, *, output_root):
        calls.append((checkpoint.run_id, output_root))
        return {"snapshot_id": str(len(calls))}

    monkeypatch.setattr(consumer, "run_queued_request", _fake_published)
    monkeypatch.setattr(consumer, "_publish_checkpoint", fake_publish)
    challenge_path = _challenge_file(tmp_path)
    checkpoint = consumer.CheckpointConfig(
        checkpoint_root=tmp_path / "checkpoints",
        challenges_path=challenge_path,
        run_id="run-1",
        run_started_unix=time.time() - 1,
    )
    summary = consumer.consume_once(
        queue_root=queue,
        output_root=tmp_path / "output",
        solver_workspaces=[scratch],
        consumer_config=consumer.ConsumerConfig(max_workers=1),
        checkpoint=checkpoint,
    )
    assert len(calls) == 2  # empty initial state + one finished request
    assert summary["checkpoint_receipt"] == {"snapshot_id": "2"}


def test_cli_requires_all_checkpoint_arguments_together(tmp_path):
    with pytest.raises(SystemExit):
        consumer.main([
            "--queue-root", str(tmp_path / "queue"),
            "--output-root", str(tmp_path / "output"),
            "--checkpoint-root", str(tmp_path / "checkpoint"),
        ])


def test_real_producer_consumer_sandbox_and_checkpoint_smoke(tmp_path):
    challenge_path = _challenge_file(tmp_path)
    challenge_bytes = challenge_path.read_bytes()
    task_id = "aaaaaaaa"
    queue = tmp_path / "queue"
    scratch = tmp_path / "solver-workspace"
    source = _source(1)
    sink = create_task_sink(
        queue_root=queue,
        scratch_root=scratch,
        task_id=task_id,
        task=_task(),
        challenge_path=str(challenge_path),
        challenge_sha256=hashlib.sha256(challenge_bytes).hexdigest(),
        provenance_path=str(tmp_path / "PLAN.json"),
        provenance_sha256="2" * 64,
        provenance={"stage": "solver"},
        run_id="run-1",
    )
    sink(source, _event(source))
    output = tmp_path / "output"
    summary = consumer.consume_once(
        queue_root=queue,
        output_root=output,
        solver_workspaces=[scratch],
        consumer_config=consumer.ConsumerConfig(max_workers=1, max_attempts=1),
        checkpoint=consumer.CheckpointConfig(
            checkpoint_root=tmp_path / "checkpoints",
            challenges_path=challenge_path,
            run_id="run-1",
            run_started_unix=time.time() - 1,
        ),
    )
    assert summary["counts"] == {"completed": 1}
    assert summary["scoring_performed"] is False
    assert summary["model_feedback_sent"] is False
    assert list((output / "worker" / "candidates" / task_id).glob("*.COMPLETE.json"))
    assert list((tmp_path / "checkpoints" / "snapshots").glob("*/COMPLETE.json"))
