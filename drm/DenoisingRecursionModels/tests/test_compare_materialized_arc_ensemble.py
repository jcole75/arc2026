from __future__ import annotations

import pytest
from scripts.compare_materialized_arc_ensemble import compare_materialized_ensemble


def _baseline() -> dict:
    return {
        "queries": [
            {
                "task_name": "arc2::a",
                "task_group": "arc2",
                "query_index": 0,
                "correct_rank": None,
            },
            {
                "task_name": "arc2::a",
                "task_group": "arc2",
                "query_index": 1,
                "correct_rank": 1,
            },
            {
                "task_name": "arc15::b",
                "task_group": "arc15",
                "query_index": 0,
                "correct_rank": None,
            },
        ]
    }


def _ensemble() -> dict:
    return {
        "queries": [
            {
                "task_name": "arc2::a",
                "task_group": "arc2",
                "query_index": 0,
                "posthoc_correct_rank": 2,
            },
            {
                "task_name": "arc2::a",
                "task_group": "arc2",
                "query_index": 1,
                "posthoc_correct_rank": 1,
            },
            {
                "task_name": "arc15::b",
                "task_group": "arc15",
                "query_index": 0,
                "posthoc_correct_rank": 1,
            },
        ]
    }


def test_comparison_clusters_queries_within_tasks_and_is_reproducible() -> None:
    first = compare_materialized_ensemble(
        _ensemble(), _baseline(), pass_k=2, samples=1000, seed=11
    )
    second = compare_materialized_ensemble(
        _ensemble(), _baseline(), pass_k=2, samples=1000, seed=11
    )

    assert first == second
    assert first["results"]["combined"]["task_count"] == 2
    # Task a gains one of two queries; task b gains its sole query.
    assert first["results"]["combined"]["observed_task_macro_delta"] == 0.75
    assert first["results"]["arc2"]["observed_task_macro_delta"] == 0.5
    assert first["results"]["arc15"]["observed_task_macro_delta"] == 1.0


def test_comparison_rejects_query_mismatch() -> None:
    ensemble = _ensemble()
    ensemble["queries"].pop()
    with pytest.raises(ValueError, match="different queries"):
        compare_materialized_ensemble(
            ensemble, _baseline(), pass_k=2, samples=10, seed=1
        )
