import json
from pathlib import Path

from scripts.analyze_opencode_source_delivery_timing import analyze_event_file, build_ledger


def _event(timestamp_ms, *, event_type, part_type, **part):
    return {
        "type": event_type,
        "timestamp": timestamp_ms,
        "part": {"type": part_type, **part},
    }


def _tool(timestamp_ms, tool, state, *, event_type="tool_use"):
    return _event(timestamp_ms, event_type=event_type, part_type="tool", tool=tool, state=state)


def _write_stream(path: Path, events):
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")


def test_ledger_classifies_writes_markers_and_training_calls_without_payloads(tmp_path):
    stream = tmp_path / "events.jsonl"
    repeated = "x" * 100
    events = [
        _event(1_700_000_000_000, event_type="step_start", part_type="step-start"),
        _tool(
            1_700_000_001_000,
            "write",
            {"status": "completed", "time": {"end": 1_700_000_001_500},
             "input": {"filePath": "/workspace/solver.py", "content": "hidden"}},
        ),
        _tool(
            1_700_000_002_000,
            "write",
            {"status": "error", "input": {"filePath": "/workspace/failed.py", "content": "hidden"}},
        ),
        _tool(
            1_700_000_003_000,
            "bash",
            {
                "status": "completed",
                "input": {"command": "python3 verify_training.py"},
                "output": "TRAINING_ONLY_VERIFICATION=true; hidden",
            },
        ),
        _tool(
            1_700_000_004_000,
            "bash",
            {"status": "completed", "input": {"command": "python3 arc_training_repl.py"}},
        ),
        _tool(
            1_700_000_004_500,
            "read",
            {"status": "completed", "input": {"filePath": "/workspace/results.txt"},
             "output": "TRAINING_ONLY_VERIFICATION=true; marker only"},
        ),
        _event(
            1_700_000_005_000,
            event_type="text",
            part_type="text",
            text=repeated,
            synthetic=True,
            metadata={"compaction_continue": True},
        ),
        _event(1_700_000_006_000, event_type="text", part_type="text", text=repeated),
        _event(1_700_000_007_000, event_type="step_finish", part_type="step-finish"),
    ]
    _write_stream(stream, events)

    ledger = analyze_event_file(stream, task_id="task")
    summary = ledger["summary"]
    assert summary["solver_write_count"] == 1
    assert summary["solver_write_completed_count"] == 1
    assert summary["other_python_write_count"] == 1
    assert summary["other_python_write_failed_count"] == 1
    assert summary["training_verifier_call_count"] == 1
    assert summary["training_marker_count"] == 2
    assert summary["persistent_repl_call_count"] == 1
    assert summary["compaction_continue_marker_count"] == 1
    assert summary["continuation_marker_candidate_count"] == 2
    assert summary["first_solver_write_ms"] == 1_700_000_001_500
    assert summary["first_compaction_continue_marker_ms"] == 1_700_000_005_000
    kinds = [row["kind"] for row in ledger["events"]]
    assert "compaction_continue_marker" in kinds
    assert "training_verifier_marker" in kinds
    assert all("payload" not in row or set(row) <= {"payload_bytes", "payload_sha256"} for row in ledger["events"])
    for row in ledger["events"]:
        assert not {"command", "output", "text", "content", "input"}.intersection(row)


def test_build_ledger_keeps_missing_sources_explicit(tmp_path):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"run_id": "r", "scope": {"training_only": True}}), encoding="utf-8")
    ledger = build_ledger(audit, [("missing", tmp_path / "no-events.jsonl")])
    assert ledger["summary"]["missing_task_count"] == 1
    assert ledger["tasks"][0]["source_status"] == "missing"
    assert ledger["scope"]["event_payloads_emitted"] is False


def test_shell_paths_are_candidates_only_and_do_not_prove_solver_delivery(tmp_path):
    stream = tmp_path / "shell-events.jsonl"
    events = [
        _tool(
            1_700_000_010_000,
            "bash",
            {
                "status": "completed",
                "input": {"command": "python3 arc_training_repl.py -c 'print(a > b)'"},
            },
        ),
        _tool(
            1_700_000_011_000,
            "bash",
            {
                "status": "completed",
                "input": {"command": "python3 -c \"open('solver.py').read()\""},
            },
        ),
        _tool(
            1_700_000_012_000,
            "bash",
            {"status": "completed", "input": {"command": "cp source.py dest.py"}},
        ),
    ]
    _write_stream(stream, events)

    ledger = analyze_event_file(stream, task_id="shell")
    summary = ledger["summary"]
    assert summary["solver_write_count"] == 0
    assert summary["other_python_write_count"] == 0
    assert summary["first_solver_write_ms"] is None
    assert summary["possible_shell_candidate_event_count"] == 3
    assert summary["possible_shell_path_candidate_count"] == 4
    assert summary["possible_shell_solver_path_candidate_count"] == 1
    rows = [row for row in ledger["events"] if row["kind"] == "possible_shell_write_or_source_reference"]
    assert rows[1]["candidate_target_basenames"] == ["solver.py"]
    assert set(rows[2]["candidate_target_basenames"]) == {"source.py", "dest.py"}
    assert all(row["confidence"] == "candidate_only" for row in rows)
