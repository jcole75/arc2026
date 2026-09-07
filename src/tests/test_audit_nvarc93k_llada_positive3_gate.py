from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_module() -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    path = scripts / "audit_nvarc93k_llada_positive3_gate.py"
    spec = importlib.util.spec_from_file_location("audit_nvarc93k_llada_positive3_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_score_uses_task_macro_and_top2() -> None:
    submission = {
        "a": [
            {"attempt_1": [[1]], "attempt_2": [[9]]},
            {"attempt_1": [[0]], "attempt_2": [[2]]},
        ],
        "b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    result = MODULE.score(submission, {"a": [[[1]], [[2]]], "b": [[[3]]]}, ["a", "b"])
    assert result["official_top2_points"] == 1.0
    assert result["official_task_macro_top2"] == 0.5
    assert result["query_hits_top2"] == 2


def test_changed_slots_flags_any_ineligible_replacement() -> None:
    before = {"a": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    after = {"a": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}
    eligible = {"a": [{"attempt_1": False, "attempt_2": True}]}
    changes, forbidden = MODULE.changed_slots(before, after, eligible)
    assert len(changes) == 2
    assert forbidden == [{"task_id": "a", "query_index": 0, "attempt": "attempt_1"}]


def test_fixed_second_can_select_exact_llada_attempt() -> None:
    primary = {
        "a": [{"attempt_1": [[1]], "attempt_2": [[2]]}],
    }
    llada = {
        "a": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
    }
    assert MODULE.merge_fixed_second(
        primary, llada, ["a"], llada_attempt="attempt_1"
    ) == {"a": [{"attempt_1": [[1]], "attempt_2": [[3]]}]}
    assert MODULE.merge_fixed_second(
        primary, llada, ["a"], llada_attempt="attempt_2"
    ) == {"a": [{"attempt_1": [[1]], "attempt_2": [[4]]}]}


def test_validate_nvarc_run_rejects_empty_false_win() -> None:
    challenges = {"a": {"test": [{"input": [[0]]}]}}
    failures = MODULE.validate_nvarc_run(
        {
            "run_valid": False,
            "runtime_errors": [],
            "expected_result_keys": ["a_0"],
            "decoded_result_keys": [],
            "result_keys": [],
        },
        challenges,
        ["a"],
    )
    assert "summary.run_valid is not true" in failures
    assert "decoded result-key coverage mismatch" in failures
    assert "selected result-key coverage mismatch" in failures


def test_validate_nvarc_run_accepts_exact_coverage() -> None:
    challenges = {"a": {"test": [{"input": [[0]]}, {"input": [[1]]}]}}
    summary = {
        "run_valid": True,
        "runtime_errors": [],
        "expected_result_keys": ["a_0", "a_1"],
        "decoded_result_keys": ["a_0", "a_1"],
        "result_keys": ["a_0", "a_1"],
    }
    assert MODULE.validate_nvarc_run(summary, challenges, ["a"]) == []


def test_validate_accepts_only_exact_notebook_defaults_for_missing_keys() -> None:
    challenges = {"a": {"test": [{"input": [[1]]}, {"input": [[2]]}]}}
    summary = {
        "run_valid": False,
        "runtime_errors": [],
        "expected_result_keys": ["a_0", "a_1"],
        "decoded_result_keys": ["a_0"],
        "result_keys": ["a_0"],
    }
    submission = {
        "a": [
            {"attempt_1": [[3]], "attempt_2": [[4]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    assert MODULE.validate_nvarc_run(
        summary,
        challenges,
        ["a"],
        submission=submission,
        allow_canonical_default_missing=True,
    ) == []
    submission["a"][1]["attempt_2"] = [[9]]
    failures = MODULE.validate_nvarc_run(
        summary,
        challenges,
        ["a"],
        submission=submission,
        allow_canonical_default_missing=True,
    )
    assert "summary.run_valid is not true" in failures


def test_validate_accepts_sealed_timeboxed_schema_without_result_keys() -> None:
    challenges = {"a": {"test": [{"input": [[1]]}, {"input": [[2]]}]}}
    summary = {
        "status": "complete_timeboxed_submission",
        "run_valid": True,
        "complete_decode_coverage": False,
        "query_count": 2,
        "runtime_errors": [],
        "expected_result_keys": ["a_0", "a_1"],
        "decoded_result_keys": ["a_0"],
        "result_keys": None,
        "unresolved_result_keys": ["a_1"],
    }
    submission = {
        "a": [
            {"attempt_1": [[3]], "attempt_2": [[4]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    assert MODULE.validate_nvarc_run(
        summary,
        challenges,
        ["a"],
        submission=submission,
        allow_canonical_default_missing=True,
    ) == []


def test_validate_rejects_unbound_missing_result_keys() -> None:
    challenges = {"a": {"test": [{"input": [[1]]}, {"input": [[2]]}]}}
    summary = {
        "status": "complete_timeboxed_submission",
        "run_valid": True,
        "complete_decode_coverage": False,
        "query_count": 2,
        "runtime_errors": [],
        "expected_result_keys": ["a_0", "a_1"],
        "decoded_result_keys": ["a_0"],
        "result_keys": None,
        # The missing complement does not bind the undecoded query.
        "unresolved_result_keys": [],
    }
    submission = {
        "a": [
            {"attempt_1": [[3]], "attempt_2": [[4]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    failures = MODULE.validate_nvarc_run(
        summary,
        challenges,
        ["a"],
        submission=submission,
        allow_canonical_default_missing=True,
    )
    assert "decoded result-key coverage mismatch" in failures
