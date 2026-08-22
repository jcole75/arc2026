import copy

import pytest

from scripts.analyze_support_calibrated_airv import analyze


def _artifacts():
    query = {
        "contains_query_labels": False,
        "contains_support_outcomes": False,
        "records": [
            {
                "task_name": "task",
                "input_hash": "query",
                "view_name": "view-good",
                "puzzle_identifier": 1,
                "prediction_hash": "correct",
                "generator_score": 0.8,
            },
            {
                "task_name": "task",
                "input_hash": "query",
                "view_name": "view-bad-a",
                "puzzle_identifier": 2,
                "prediction_hash": "wrong",
                "generator_score": 0.7,
            },
            {
                "task_name": "task",
                "input_hash": "query",
                "view_name": "view-bad-b",
                "puzzle_identifier": 3,
                "prediction_hash": "wrong",
                "generator_score": 0.6,
            },
        ],
    }
    support = {
        "contains_query_labels": False,
        "contains_support_outcomes": True,
        "records": [
            {
                "task_name": "task",
                "input_hash": f"support-{index}",
                "view_name": view,
                "puzzle_identifier": index,
                "prediction_hash": f"support-pred-{index}",
                "generator_score": 0.5,
                "support_outcome": {
                    "exact": exact,
                    "shape_correct": exact,
                    "cell_accuracy": 1.0 if exact else 0.9,
                    "valid_cells": 4,
                },
            }
            for index, (view, exact) in enumerate(
                [
                    ("view-good", True),
                    ("view-bad-a", False),
                    ("view-bad-b", False),
                ],
                start=1,
            )
        ],
    }
    candidates = {
        "queries": [
            {
                "task_name": "task",
                "query_index": 0,
                "input_hash": "query",
                "candidate_count": 2,
                "correct_rank": 2,
                "ranked_candidates": [
                    {
                        "rank": 1,
                        "prediction_hash": "wrong",
                        "vote_count": 2,
                        "mean_score": 0.65,
                        "is_correct": False,
                    },
                    {
                        "rank": 2,
                        "prediction_hash": "correct",
                        "vote_count": 1,
                        "mean_score": 0.8,
                        "is_correct": True,
                    },
                ],
            }
        ]
    }
    return query, support, candidates


def test_support_calibration_can_promote_a_reliable_minority_view() -> None:
    result = analyze(*_artifacts())

    assert result["query_labels_used_for_ranking"] is False
    assert result["deployment_status"] == "screen_only_not_true_leave_one_out"
    assert result["policies"]["votes"]["pass@1"] == 0.0
    assert result["policies"]["cell_shape"]["pass@1"] == 1.0
    assert result["policies"]["exact"]["pass@1"] == 1.0
    assert result["compute_accounting"] == {
        "query_model_calls": 3,
        "support_probe_model_calls": 3,
        "total_model_calls": 6,
        "ordinary_airv_equivalent_multiplier": 2.0,
    }


def test_support_calibration_rejects_query_outcomes() -> None:
    query, support, candidates = _artifacts()
    query["contains_support_outcomes"] = True
    with pytest.raises(ValueError, match="query view artifact"):
        analyze(query, support, candidates)


def test_support_calibration_requires_untruncated_candidates() -> None:
    query, support, candidates = _artifacts()
    truncated = copy.deepcopy(candidates)
    truncated["queries"][0]["ranked_candidates"].pop()
    with pytest.raises(ValueError, match="truncated"):
        analyze(query, support, truncated)
