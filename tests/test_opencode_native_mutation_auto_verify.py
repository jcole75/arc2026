from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator


def test_native_mutation_feedback_is_bounded_and_training_only() -> None:
    report = {
        "source_sha256": "a" * 64,
        "compile_ok": True,
        "exact_pairs": 2,
        "total_pairs": 3,
        "minimum_pair_accuracy": 0.5,
        "mean_pair_accuracy": 0.8,
        "delta_exact_pairs": 1,
        "status": "IMPROVED",
        "first_differences": [[index, 0, 1, 2] for index in range(12)],
    }

    feedback = evaluator._native_mutation_feedback(report)

    assert feedback.startswith("HOST_TRAIN_VERIFY\n")
    assert "exact_pairs=2/3" in feedback
    assert "delta_exact_pairs=+1" in feedback
    assert "no test input was executed" in feedback
    assert "[7,0,1,2]" in feedback
    assert "[8,0,1,2]" not in feedback


def test_native_mutation_full_pass_stops_and_escrows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    scratch = tmp_path / "workspace"
    scratch.mkdir()
    (scratch / "README.md").write_text("training-only fixture\n")
    (scratch / "arc_data.json").write_text(json.dumps({"train": [{"input": [[1]], "output": [[1]]}]}))
    (scratch / "tests.py").write_text("print('TRAINING_ONLY_VERIFICATION=true')\n")
    (scratch / "opencode.json").write_text("{}\n")
    (scratch / "solver.py").write_text("def transform(grid):\n    raise NotImplementedError\n")
    host_fixture = evaluator.create_host_fixture(scratch)
    calls = 0

    def fake_run_opencode_agent(fake_scratch: Path, **kwargs):
        nonlocal calls
        calls += 1
        assert fake_scratch == scratch
        source = b"def transform(grid):\n    return [row[:] for row in grid]\n"
        (scratch / "solver.py").write_bytes(source)
        assert kwargs["stop_validator"](source) is True
        sandbox = scratch / ".sandbox"
        sandbox.mkdir(exist_ok=True)
        event_log = sandbox / "fake.events.jsonl"
        stderr_log = sandbox / "fake.stderr.log"
        event_log.write_text("{}\n")
        stderr_log.write_text("")
        return (
            {
                "stop_reason": "validated_watch",
                "event_log": str(event_log),
                "stderr_log": str(stderr_log),
                "usage": {"steps": 0},
            },
            "",
            [],
        )

    monkeypatch.setattr(evaluator.harness, "run_opencode_agent", fake_run_opencode_agent)
    monkeypatch.setattr(evaluator, "session_id_from_event_log", lambda _path: "session-1")
    args = SimpleNamespace(
        stage_timeout=30.0,
        atomic_commit_tool=False,
        native_mutation_auto_verify=True,
        raw_tool_recovery_rounds=0,
        max_agent_steps=14,
        max_unmodified_solver_steps=0,
        base_url="http://127.0.0.1:8000",
        model_id="test-model",
        opencode_bin="/nonexistent",
        opencode_sandbox=False,
        sandbox_network_mode="isolated",
        bwrap_bin="/usr/bin/bwrap",
        opencode_variant="xhigh",
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
    )

    result = evaluator.run_stage(
        scratch,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=args,
        host_fixture=host_fixture,
    )

    model_result = result["model_result"]
    assert calls == 1
    assert model_result["segments"] == 1
    assert model_result["native_mutation_auto_verify"] is True
    assert len(model_result["native_mutation_journal"]) == 1
    assert model_result["native_mutation_journal"][0]["status"] == "FULL_PASS"
    assert model_result["native_mutation_journal"][0]["verified_solver_escrowed"] is True
    assert model_result["verified_solver_escrow"]["training_only_verified"] is True


def test_native_mutation_failure_resumes_same_session_with_feedback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    scratch = tmp_path / "workspace"
    scratch.mkdir()
    (scratch / "README.md").write_text("training-only fixture\n")
    (scratch / "arc_data.json").write_text(json.dumps({"train": [{"input": [[1]], "output": [[1]]}]}))
    (scratch / "tests.py").write_text("print('TRAINING_ONLY_VERIFICATION=true')\n")
    (scratch / "opencode.json").write_text("{}\n")
    (scratch / "solver.py").write_text("def transform(grid):\n    raise NotImplementedError\n")
    host_fixture = evaluator.create_host_fixture(scratch)
    calls: list[dict] = []

    def fake_run_opencode_agent(fake_scratch: Path, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            source = b"def transform(grid):\n    return [[0]]\n"
        else:
            assert kwargs["session_id"] == "session-1"
            assert kwargs["prompt"].startswith("HOST_TRAIN_VERIFY\n")
            assert "exact_pairs=0/1" in kwargs["prompt"]
            source = b"def transform(grid):\n    return [row[:] for row in grid]\n"
        (fake_scratch / "solver.py").write_bytes(source)
        assert kwargs["stop_validator"](source) is True
        sandbox = fake_scratch / ".sandbox"
        sandbox.mkdir(exist_ok=True)
        event_log = sandbox / f"fake-{len(calls)}.events.jsonl"
        stderr_log = sandbox / f"fake-{len(calls)}.stderr.log"
        event_log.write_text("{}\n")
        stderr_log.write_text("")
        return (
            {
                "stop_reason": "validated_watch",
                "event_log": str(event_log),
                "stderr_log": str(stderr_log),
                "usage": {"steps": 0},
            },
            "",
            [],
        )

    monkeypatch.setattr(evaluator.harness, "run_opencode_agent", fake_run_opencode_agent)
    monkeypatch.setattr(evaluator, "session_id_from_event_log", lambda _path: "session-1")
    args = SimpleNamespace(
        stage_timeout=30.0,
        atomic_commit_tool=False,
        native_mutation_auto_verify=True,
        raw_tool_recovery_rounds=0,
        max_agent_steps=14,
        max_unmodified_solver_steps=0,
        base_url="http://127.0.0.1:8000",
        model_id="test-model",
        opencode_bin="/nonexistent",
        opencode_sandbox=False,
        sandbox_network_mode="isolated",
        bwrap_bin="/usr/bin/bwrap",
        opencode_variant="xhigh",
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
    )

    result = evaluator.run_stage(
        scratch,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=args,
        host_fixture=host_fixture,
    )

    model_result = result["model_result"]
    assert len(calls) == 2
    assert model_result["segments"] == 2
    assert [row["status"] for row in model_result["native_mutation_journal"]] == [
        "IMPROVED",
        "FULL_PASS",
    ]
    assert model_result["usage"]["steps"] == 0
    assert model_result["verified_solver_escrow"]["training_only_verified"] is True
    assert model_result["event_logs"][1].endswith("solver.native-mutation-resume-1.events.jsonl")


def test_native_mutation_auto_verify_is_disabled_by_default(
    tmp_path: Path,
    monkeypatch,
) -> None:
    scratch = tmp_path / "workspace"
    scratch.mkdir()
    (scratch / "solver.py").write_text("def transform(grid):\n    raise NotImplementedError\n")
    captured: dict = {}

    def fake_run_opencode_agent(fake_scratch: Path, **kwargs):
        captured.update(kwargs)
        sandbox = fake_scratch / ".sandbox"
        sandbox.mkdir(exist_ok=True)
        event_log = sandbox / "fake.events.jsonl"
        stderr_log = sandbox / "fake.stderr.log"
        event_log.write_text("{}\n")
        stderr_log.write_text("")
        return (
            {
                "event_log": str(event_log),
                "stderr_log": str(stderr_log),
                "usage": {"steps": 1},
            },
            "",
            [],
        )

    monkeypatch.setattr(evaluator.harness, "run_opencode_agent", fake_run_opencode_agent)
    args = SimpleNamespace(
        stage_timeout=30.0,
        atomic_commit_tool=False,
        raw_tool_recovery_rounds=0,
        max_agent_steps=14,
        max_unmodified_solver_steps=0,
        base_url="http://127.0.0.1:8000",
        model_id="test-model",
        opencode_bin="/nonexistent",
        opencode_sandbox=False,
        sandbox_network_mode="isolated",
        bwrap_bin="/usr/bin/bwrap",
        opencode_variant="xhigh",
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
    )

    result = evaluator.run_stage(
        scratch,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=args,
        host_fixture=None,
    )

    assert captured["stop_validator"] is None
    assert result["model_result"]["native_mutation_auto_verify"] is False
    assert result["model_result"]["native_mutation_journal"] == []
