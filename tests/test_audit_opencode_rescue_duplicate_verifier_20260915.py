import json
from pathlib import Path

from scripts.audit_opencode_rescue_duplicate_verifier_20260915 import (
    audit,
    classify_event_message,
    classify_first_command,
)


def test_command_classification_does_not_hide_mutations_or_mixed_work():
    def classify(command):
        return classify_first_command({"name": "bash", "arguments": {"command": command}})
    assert classify("python3 tests.py") == "test_only_command"
    assert classify("python3 tests.py 2>&1 | head -100") == "test_with_output_filter"
    assert classify("sed -i 's/a/b/' solver.py; python3 tests.py") == "mixed_or_unknown_test_command"
    assert classify("python3 tests.py && cat solver.py") == "mixed_or_unknown_test_command"
    assert classify("echo 'python3 tests.py'") == "mixed_or_unknown_test_command"


def test_audit_deduplicates_query_records_and_finds_first_test_rerun(tmp_path: Path) -> None:
    run_id = "run"
    path = tmp_path / "eval_out" / run_id / "text" / "pilot"
    path.mkdir(parents=True)
    rescue = {
        "name": "no_write_rescue",
        "model_result": {
            "first_candidate_stop": {"source_sha256": "abc"},
            "training_snapshot_journal": [{"passed": False, "solver_sha256": "abc"}],
        },
    }
    repair = {
        "name": "first_candidate_thinking_repair",
        "seconds": 3,
        "tool_trace": [
            {
                "name": "bash",
                "arguments": {"command": "python3 tests.py"},
                "output": "mismatch",
            },
            {"name": "edit", "arguments": {"filePath": "/workspace/solver.py"}},
        ],
        "model_result": {
            "usage": {"steps": 2, "input_tokens": 10, "output_tokens": 4}
        },
    }
    record = {
        "task_id": "task",
        "task_group_id": "group",
        "stages": [rescue, repair],
    }
    (path / "records.json").write_text(json.dumps({"records": [record, record]}))

    result = audit(tmp_path, (run_id,))

    assert result["unique_repair_task_groups"] == 1
    assert result["first_action_reran_tests"] == 1
    assert result["repairs_with_persisted_host_diagnostic"] == 0
    assert result["repairs_with_source_matched_host_training_check"] == 1
    assert result["rerun_diagnostic_chars_sum"] == 8
    assert result["action_after_rerun_categories"] == {"edit": 1}
    assert result["task_rows"][0]["candidate_source_sha256"] == "abc"


def test_event_message_classifies_dedicated_test_request(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    events = [
        {"type": "step_start", "part": {"messageID": "m1"}},
        {
            "type": "tool_use",
            "part": {
                "messageID": "m1",
                "callID": "call-1",
                "tool": "bash",
                "state": {"input": {"command": "python3 tests.py"}},
            },
        },
        {
            "type": "step_finish",
            "part": {
                "messageID": "m1",
                "tokens": {"input": 1200, "output": 22, "total": 1222},
            },
        },
    ]
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n")
    result = classify_event_message(path, "call-1")
    assert result["first_response_test_only"] is True
    assert result["first_response_tool_count"] == 1
    assert result["first_response_input_tokens"] == 1200


def test_event_message_rejects_mixed_tool_response(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    events = [
        {
            "type": "tool_use",
            "part": {
                "messageID": "m1",
                "callID": "write-1",
                "tool": "write",
                "state": {"input": {"filePath": "/workspace/solver.py"}},
            },
        },
        {
            "type": "tool_use",
            "part": {
                "messageID": "m1",
                "callID": "test-1",
                "tool": "bash",
                "state": {"input": {"command": "python3 tests.py"}},
            },
        },
    ]
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n")
    result = classify_event_message(path, "test-1")
    assert result["first_response_test_only"] is False
    assert result["first_response_source_mutation_before_test"] is True
