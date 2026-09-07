from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_mdlarc_long_private_eval import (  # noqa: E402
    EXPECTED_TRAIN_CONFIG,
    TASK_RNG_SCOPE,
    cell_accuracy,
    score_submission,
    valid_grid,
    verify_task_rng_receipts,
    verify_training_config,
)


def test_grid_validation_and_shape_mismatch() -> None:
    assert valid_grid([[0, 1], [2, 3]])
    assert not valid_grid([[0], [1, 2]])
    assert not valid_grid([[10]])
    assert cell_accuracy([[1]], [[1, 2]]) == 0.0


def test_score_submission_uses_best_of_two_and_fractional_task_credit() -> None:
    solutions = {
        "a": [[[1]], [[2]]],
        "b": [[[3, 4]]],
    }
    submission = {
        "a": [
            {"attempt_1": [[0]], "attempt_2": [[1]]},
            {"attempt_1": [[8]], "attempt_2": [[9]]},
        ],
        "b": [{"attempt_1": [[3, 0]], "attempt_2": [[3, 4]]}],
    }

    score = score_submission(submission, solutions)

    assert score["score"] == pytest.approx(1.5)
    assert score["percentage"] == pytest.approx(75.0)
    assert score["query_hits"] == 2
    assert score["total_queries"] == 3
    assert score["fully_solved_tasks"] == ["b"]
    assert score["macro_best_attempt_cell_accuracy"] == pytest.approx(2.0 / 3.0)


def test_score_submission_rejects_noncanonical_attempts() -> None:
    with pytest.raises(ValueError, match="exactly two attempts"):
        score_submission({"a": [{"attempt_1": [[1]]}]}, {"a": [[[1]]]})


def test_training_config_is_exact_and_rejects_drift() -> None:
    verify_training_config(dict(EXPECTED_TRAIN_CONFIG))

    changed = dict(EXPECTED_TRAIN_CONFIG)
    changed["batch_size"] = 191
    with pytest.raises(ValueError, match="training config drift: batch_size"):
        verify_training_config(changed)


def test_task_rng_receipts_are_scoped_to_sorted_task_order() -> None:
    result = {"task_rng_scope": TASK_RNG_SCOPE, "task_rng_base_seed": 42}
    receipts = [
        {"task_id": "b", "task_seed": 43},
        {"task_id": "a", "task_seed": 42},
    ]
    verify_task_rng_receipts(result, receipts, {"a", "b"})

    receipts[0]["task_seed"] = 44
    with pytest.raises(ValueError, match="task RNG seed mismatch"):
        verify_task_rng_receipts(result, receipts, {"a", "b"})
