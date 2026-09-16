import copy
import json

import pytest

from scripts.opencode_teacher_analysis_notes import (
    AnalysisNotesError,
    canonical_json,
    entry_status_counts,
    prompt_addendum,
    sha256_bytes,
    validate_payload,
)


PANEL = {
    "task-a": {
        "train": [{"input": [[1]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    },
    "task-b": {
        "train": [{"input": [[0, 1]], "output": [[1, 0]]}],
        "test": [{"input": [[2, 3]]}],
    },
}
PANEL_BYTES = json.dumps(PANEL, sort_keys=True, separators=(",", ":")).encode()


def _entry(task_id, status, text, finish_reason):
    return {
        "task_id": task_id,
        "task_sha256": sha256_bytes(canonical_json(PANEL[task_id])),
        "status": status,
        "text_kind": {
            "natural_final": "validated_final_pseudocode",
            "unfinished_reasoning": "unfinished_teacher_reasoning",
        }[status],
        "text": text,
        "text_sha256": sha256_bytes(text.encode()),
        "source_status": "complete",
        "finish_reason": finish_reason,
        "source_result_sha256": "a" * 64,
        "source_response_sha256": "b" * 64,
        "source_response_relpath": f"{task_id}/response.raw.json",
        "source_error": None,
    }


def _payload():
    return {
        "schema": "opencode-teacher-analysis-to-9b-v1",
        "version": 1,
        "panel_sha256": sha256_bytes(PANEL_BYTES),
        "task_digest": sha256_bytes(canonical_json(PANEL)),
        "coverage": 2,
        "original_task_denominator": 2,
        "original_query_count": 2,
        "teacher": {
            "model_family": "teacher",
            "model_id": "teacher-27b",
            "endpoint": "http://127.0.0.1:8007",
            "seed": 20260910,
            "prompt_sha256": "c" * 64,
            "rlm_config_sha256": "d" * 64,
            "teacher_records_sha256": "e" * 64,
            "teacher_result_sha256": "f" * 64,
            "teacher_clock_sha256": "0" * 64,
            "startup_inclusive_seconds": 771.322264,
            "numeric_usage_totals": {"total_tokens": 12},
            "charge_scope": "full teacher run",
        },
        "entries": [
            _entry("task-a", "natural_final", "Copy the grid unchanged.", "stop"),
            _entry("task-b", "unfinished_reasoning", "Maybe reverse each row; verify this.", "length"),
        ],
        "query_inputs_visible_to_teacher": True,
        "query_inputs_as_separate_fields": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "prior_prediction_artifacts_attached": False,
        "analysis_text_may_contain_unverified_guesses": True,
    }


def test_status_aware_payload_keeps_natural_and_unfinished_distinct():
    payload = validate_payload(_payload(), PANEL_BYTES)
    assert entry_status_counts(payload) == {
        "natural_final": 1,
        "unfinished_reasoning": 1,
        "unavailable": 0,
    }
    assert "not pseudocode" in prompt_addendum(payload["entries"][1])
    assert "VALIDATED TEACHER FINAL PSEUDOCODE" in prompt_addendum(payload["entries"][0])


def test_unfinished_notes_are_not_admitted_as_final_pseudocode():
    payload = copy.deepcopy(_payload())
    payload["entries"][1]["status"] = "natural_final"
    payload["entries"][1]["text_kind"] = "validated_final_pseudocode"
    with pytest.raises(AnalysisNotesError, match="pseudocode|natural final"):
        validate_payload(payload, PANEL_BYTES)


def test_extra_label_or_prediction_fields_fail_closed():
    payload = _payload()
    payload["query_outputs_available"] = True
    with pytest.raises(AnalysisNotesError, match="unsafe"):
        validate_payload(payload, PANEL_BYTES)
