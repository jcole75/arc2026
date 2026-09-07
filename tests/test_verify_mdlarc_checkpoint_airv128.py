from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_mdlarc_checkpoint_airv128 import (  # noqa: E402
    TASK_RNG_SCOPE,
    canonical_digest,
    compare_replayed_tasks,
    verify_task_rng,
)


def test_replay_comparison_distinguishes_output_drift_from_score_stability() -> None:
    solutions = {"a": [[[1, 1]]], "b": [[[2, 2]]]}
    reference = {
        "a": [{"attempt_1": [[1, 1]], "attempt_2": [[0, 0]]}],
        "b": [{"attempt_1": [[2, 0]], "attempt_2": [[0, 2]]}],
    }
    replay = {
        "a": [{"attempt_2": [[0, 0]], "attempt_1": [[1, 1]]}],
        "b": [{"attempt_1": [[0, 2]], "attempt_2": [[2, 0]]}],
    }

    report = compare_replayed_tasks(reference, replay, solutions, ["a", "b"])

    assert report["canonical_output_identical_task_ids"] == ["a"]
    assert report["canonical_output_drifted_task_ids"] == ["b"]
    assert report["exact_and_query_hit_stable"] is True
    assert report["within_one_percentage_point_macro"] is True
    assert report["macro_best_attempt_cell_accuracy_delta"] == pytest.approx(0.0)
    assert report["tasks"][0]["reference_output_sha256"] == canonical_digest(reference["a"])


def test_replay_comparison_rejects_missing_full_run_task() -> None:
    output = {"a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    with pytest.raises(ValueError, match="missing reference tasks"):
        compare_replayed_tasks(output, {}, {"a": [[[1]]]}, ["a"])


def test_task_rng_receipts_follow_sorted_panel_indices() -> None:
    result = {
        "task_rng_scope": TASK_RNG_SCOPE,
        "task_rng_base_seed": 42,
        "task_receipts": [
            {"task_id": "b", "task_seed": 43},
            {"task_id": "a", "task_seed": 42},
        ],
    }
    verify_task_rng(result, ["a", "b"])


def test_task_rng_receipts_reject_position_dependent_seed_drift() -> None:
    result = {
        "task_rng_scope": TASK_RNG_SCOPE,
        "task_rng_base_seed": 42,
        "task_receipts": [
            {"task_id": "a", "task_seed": 43},
            {"task_id": "b", "task_seed": 42},
        ],
    }
    with pytest.raises(ValueError, match="task RNG seed mismatch"):
        verify_task_rng(result, ["a", "b"])
