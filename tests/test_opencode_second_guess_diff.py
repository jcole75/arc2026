from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import threading
import time

import pytest

from scripts import eval_opencode_precommit_reconcile_arc2 as protocol
from scripts.opencode_second_guess_diff import DiffRejected, apply_solver_diff


PRIMARY = "def transform(grid):\n    return [list(row) for row in grid]\n"
DIFF = (
    "--- a/solver.py\n+++ b/solver.py\n@@ -1,2 +1,2 @@\n"
    " def transform(grid):\n"
    "-    return [list(row) for row in grid]\n"
    "+    return [list(reversed(row)) for row in grid]\n"
)


def args() -> argparse.Namespace:
    return argparse.Namespace(
        second_guess_solver_diff=True,
        second_guess_diff_max_chars=6000,
        second_guess_diff_timeout=120.0,
        bwrap_bin="/usr/bin/bwrap",
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        proot_bin="/usr/bin/proot",
        proot_lib_dir=None,
        sandbox_python_bin=None,
        sandbox_python_prefix=None,
        stop_at_unix=time.time() + 60,
        second_guess_primary_publish_timeout=5.0,
        context_size=65536,
        output_limit=32768,
        model_id="test-model",
    )


def start_primary_publisher(tmp_path: Path, worker_args: argparse.Namespace):
    queue = tmp_path / "primary-commits"
    queue.mkdir()
    worker_args._primary_commit_queue = queue
    stop = threading.Event()

    def publish() -> None:
        while not stop.is_set():
            for request in queue.glob("*/*.request.json"):
                raw = request.read_bytes()
                request_sha = hashlib.sha256(raw).hexdigest()
                payload = json.loads(raw)
                published = request.with_name(f"{request_sha}.published.json")
                published.write_text(json.dumps({
                    "request_sha256": request_sha,
                    "task_id": payload["task_id"],
                    "submission_sha256": "a" * 64,
                    "published_unix": time.time(),
                }))
            time.sleep(0.01)

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    return stop, thread


def test_strict_diff_rejects_semantic_noop_and_wrong_file() -> None:
    semantic_noop = DIFF.replace("list(reversed(row))", "list(row)")
    with pytest.raises(DiffRejected, match="formatting change"):
        apply_solver_diff(PRIMARY, semantic_noop)
    with pytest.raises(DiffRejected, match="target"):
        apply_solver_diff(PRIMARY, DIFF.replace("solver.py", "answer.py"))
    with pytest.raises(DiffRejected, match="headers"):
        apply_solver_diff(PRIMARY, f"```diff\n{DIFF}```")


def test_same_session_diff_restores_primary_and_accepts_training_verified_alternative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "task"
    scratch.mkdir()
    (scratch / "solver.py").write_text(PRIMARY)

    def fake_stage(scratch_dir: Path, **kwargs):
        assert kwargs["session_id"] == "session-1"
        assert kwargs["max_agent_steps_override"] == 1
        (scratch_dir / "solver.py").write_text("def transform(grid): return [[9]]\n")
        events = scratch_dir / "second-guess.events.jsonl"
        events.write_text('{"type":"step_start"}\n{"type":"step_finish"}\n')
        return {"content": DIFF, "seconds": 1.25, "session_id": "session-1", "tool_trace": [],
                "model_result": {"event_logs": [str(events)], "usage": {"steps": 1}}}

    def fake_execute(scratch_dir: Path, **_kwargs):
        source = (scratch_dir / "solver.py").read_text()
        assert "reversed(row)" in source
        return {"training_ok": True, "candidates": [[[2, 1], [4, 3]]], "error": None}

    monkeypatch.setattr(protocol, "run_stage", fake_stage)
    monkeypatch.setattr(protocol, "execute_task_solver", fake_execute)
    phase_calls = []
    monkeypatch.setattr(protocol, "set_workspace_phase", lambda *_args, **kwargs: phase_calls.append(kwargs))
    worker_args = args()
    stop, publisher = start_primary_publisher(tmp_path, worker_args)
    stages = []
    try:
        candidates, receipt = protocol.run_second_guess_solver_diff(
        task_id="task-1",
        task={"test": [{"input": [[1, 2], [3, 4]]}]},
        query_specs=[{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        scratch_dir=scratch,
        primary_source=PRIMARY,
        primary_candidates=[[[1, 2], [3, 4]]],
        primary_execution_receipt={"training_ok": True, "candidates": [[[1, 2], [3, 4]]]},
        primary_training_verified=True,
        solver_session_id="session-1",
        args=worker_args,
        stages=stages,
        host_fixture={},
        host_test_inputs=[[[1, 2], [3, 4]]],
        )
    finally:
        stop.set()
        publisher.join(timeout=1)
    assert candidates == [[[2, 1], [4, 3]]]
    assert receipt["accepted"] is True
    assert phase_calls and phase_calls[-1]["bash_allowed"] is False
    assert phase_calls[-1]["edit_allowed"] is False
    assert phase_calls[-1]["read_allowed"] is False
    assert receipt["distinct_from_primary_outputs"] is True
    assert (scratch / "solver.py").read_text() == PRIMARY
    assert stages[0]["content"] == DIFF


def test_diff_tool_call_is_rejected_and_primary_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "task"
    scratch.mkdir()
    (scratch / "solver.py").write_text(PRIMARY)

    def fake_stage(scratch_dir: Path, **_kwargs):
        (scratch_dir / "solver.py").write_text("def transform(grid): return [[9]]\n")
        events = scratch_dir / "second-guess.events.jsonl"
        events.write_text('{"type":"step_start"}\n{"type":"step_finish"}\n')
        return {"content": DIFF, "seconds": 1.0, "session_id": "session-1",
                "tool_trace": [{"tool": "write"}],
                "model_result": {"event_logs": [str(events)], "usage": {"steps": 1}}}

    monkeypatch.setattr(protocol, "run_stage", fake_stage)
    monkeypatch.setattr(protocol, "set_workspace_phase", lambda *_args, **_kwargs: None)
    worker_args = args()
    stop, publisher = start_primary_publisher(tmp_path, worker_args)
    try:
        candidates, receipt = protocol.run_second_guess_solver_diff(
        task_id="task-1",
        task={"test": [{"input": [[1]]}]}, scratch_dir=scratch,
        query_specs=[{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        primary_source=PRIMARY, primary_candidates=[[[1]]],
        primary_execution_receipt={"training_ok": True, "candidates": [[[1]]]},
        primary_training_verified=True, solver_session_id="session-1",
        args=worker_args, stages=[], host_fixture={}, host_test_inputs=[[[1]]],
        )
    finally:
        stop.set()
        publisher.join(timeout=1)
    assert candidates is None
    assert receipt["skip_reason"] == "model_used_tools"
    assert (scratch / "solver.py").read_text() == PRIMARY


def test_optional_stage_never_starts_without_durable_primary_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "task"
    scratch.mkdir()
    (scratch / "solver.py").write_text(PRIMARY)
    worker_args = args()
    worker_args._primary_commit_queue = tmp_path / "primary-commits"
    worker_args._primary_commit_queue.mkdir()
    worker_args.second_guess_primary_publish_timeout = 0.03

    def forbidden_stage(*_args, **_kwargs):
        raise AssertionError("optional inference began before primary publication")

    monkeypatch.setattr(protocol, "run_stage", forbidden_stage)
    candidates, receipt = protocol.run_second_guess_solver_diff(
        task_id="task-1",
        task={"test": [{"input": [[1]]}]},
        query_specs=[{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        scratch_dir=scratch,
        primary_source=PRIMARY,
        primary_candidates=[[[1]]],
        primary_execution_receipt={"training_ok": True, "candidates": [[[1]]]},
        primary_training_verified=True,
        solver_session_id="session-1",
        args=worker_args,
        stages=[],
        host_fixture={},
        host_test_inputs=[[[1]]],
    )
    assert candidates is None
    assert receipt["skip_reason"] == "primary_commit_not_published_before_optional_stage"
    assert list(worker_args._primary_commit_queue.glob("*/*.request.json"))
