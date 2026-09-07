from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, relative: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_module(
    "run_architects_lladamix_step0_adaptive_airv_residual",
    "scripts/run_architects_lladamix_step0_adaptive_airv_residual.py",
)
auditor = load_module(
    "audit_architects_lladamix_step0_adaptive_airv_residual",
    "scripts/audit_architects_lladamix_step0_adaptive_airv_residual.py",
)


def metrics(decoded: int, unique: int, votes: list[int]) -> dict:
    return {
        "queries": [
            {
                "decoded_requests": decoded,
                "unique_candidates": unique,
                "votes": votes,
            }
        ]
    }


def test_low_stage_lock_requires_complete_top2_support() -> None:
    assert runner.top2_locked(metrics(4, 2, [3, 1]), 4)
    assert runner.top2_locked(metrics(4, 1, [4]), 4)
    assert not runner.top2_locked(metrics(4, 3, [2, 1]), 4)
    assert not runner.top2_locked(metrics(3, 2, [2, 1]), 4)


def test_prediction_validation_is_fail_closed() -> None:
    valid = [{"attempt_1": [[1]], "attempt_2": [[2]]}]
    assert runner.validate_prediction(valid, metrics(4, 2, [3, 1]), 4)
    assert not runner.validate_prediction(valid, metrics(3, 2, [2, 1]), 4)
    assert not runner.validate_prediction([{"attempt_1": [[1]]}], metrics(4, 1, [4]), 4)


def test_official_task_macro_uses_fractional_multitest_credit() -> None:
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    submission = {
        "a": [
            {"attempt_1": [[1]], "attempt_2": [[9]]},
            {"attempt_1": [[9]], "attempt_2": [[9]]},
        ],
        "b": [{"attempt_1": [[0]], "attempt_2": [[3]]}],
    }
    result = auditor.score(submission, solutions)
    assert result["official_top1_points"] == 0.5
    assert result["official_top2_points"] == 1.5
    assert result["query_hits_top2"] == 2
    assert result["exact_top2_task_ids"] == ["b"]


def test_query_hit_keys_include_top2() -> None:
    solutions = {"a": [[[1]], [[2]]]}
    submission = {
        "a": [
            {"attempt_1": [[0]], "attempt_2": [[1]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    assert auditor.query_hits(submission, solutions) == {"a_0"}
