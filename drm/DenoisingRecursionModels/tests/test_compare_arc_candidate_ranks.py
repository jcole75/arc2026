from __future__ import annotations

import json

from scripts.compare_arc_candidate_ranks import compare_candidate_diagnostics


def _query(task: str, index: int, rank: int | None, *, count: int = 4):
    candidates = []
    if rank is not None:
        candidates.append(
            {
                "rank": rank,
                "prediction_hash": f"correct-{task}-{index}",
                "vote_count": 2,
                "mean_score": 0.5,
                "is_correct": True,
            }
        )
    return {
        "task_name": task,
        "task_group": "arc2",
        "query_index": index,
        "candidate_count": count,
        "correct_rank": rank,
        "ranked_candidates": candidates,
    }


def test_candidate_comparison_uses_task_weighted_arc_scoring() -> None:
    control = {
        "pass_Ks": [1, 2, 4],
        "queries": [
            _query("task-a", 0, 3),
            _query("task-a", 1, None),
            _query("task-b", 0, 1),
        ],
    }
    treatment = {
        "pass_Ks": [1, 2, 4],
        "queries": [
            _query("task-a", 0, 2),
            _query("task-a", 1, None),
            _query("task-b", 0, 1),
        ],
    }

    result = compare_candidate_diagnostics(control, treatment)

    pass2 = result["pass_transitions"]["2"]
    assert len(pass2["gains"]) == 1
    assert pass2["losses"] == []
    # One of two queries in one of two tasks: 1/2 * 1/2 = 0.25.
    assert pass2["task_weighted_scores"]["all"]["delta"] == 0.25
    assert pass2["task_weighted_scores"]["arc2"]["delta"] == 0.25
    assert result["arm_statistics"]["control"]["oracle_covered_queries"] == 2
    assert result["arm_statistics"]["treatment"]["oracle_covered_queries"] == 2


def test_candidate_comparison_detects_query_set_mismatch() -> None:
    control = {"pass_Ks": [1], "queries": [_query("task-a", 0, 1)]}
    treatment = {"pass_Ks": [1], "queries": [_query("task-b", 0, 1)]}

    try:
        compare_candidate_diagnostics(control, treatment)
    except ValueError as error:
        assert "different queries" in str(error)
    else:
        raise AssertionError("expected query-set mismatch")


def test_nonfinite_candidate_scores_are_json_safe() -> None:
    control_query = _query("task-a", 0, 2)
    control_query["ranked_candidates"][0]["mean_score"] = float("-inf")
    treatment_query = _query("task-a", 0, 1)
    treatment_query["ranked_candidates"][0]["mean_score"] = 0.75

    result = compare_candidate_diagnostics(
        {"pass_Ks": [1, 2], "queries": [control_query]},
        {"pass_Ks": [1, 2], "queries": [treatment_query]},
    )

    assert result["arm_statistics"]["control"]["mean_correct_score_covered_only"] is None
    assert result["arm_statistics"]["control"]["finite_correct_score_count"] == 0
    changed = result["correct_candidate_changes"][0]
    assert changed["control_correct_candidate"]["mean_score"] is None
    json.dumps(result, allow_nan=False)


def test_paired_inference_clusters_multiquery_tasks_and_is_reproducible() -> None:
    control = {
        "pass_Ks": [1],
        "queries": [
            _query("task-a", 0, None),
            _query("task-a", 1, 1),
            _query("task-b", 0, None),
            _query("task-c", 0, 1),
        ],
    }
    treatment = {
        "pass_Ks": [1],
        "queries": [
            _query("task-a", 0, 1),
            _query("task-a", 1, 1),
            _query("task-b", 0, 1),
            _query("task-c", 0, 1),
        ],
    }

    first = compare_candidate_diagnostics(
        control, treatment, paired_samples=2000, seed=17
    )
    second = compare_candidate_diagnostics(
        control, treatment, paired_samples=2000, seed=17
    )

    assert first["paired_task_inference"] == second["paired_task_inference"]
    inference = first["paired_task_inference"]["by_pass_k"]["1"]["all"]
    assert inference["task_count"] == 3
    assert inference["task_group_counts"] == {"arc2": 3}
    # Per-task deltas are 0.5, 1.0, and 0.0, not three independent query gains.
    assert inference["observed_task_macro_delta"] == 0.5
    assert inference["bootstrap_95pct_ci"][0] >= 0
    assert 0 <= inference["sign_flip_two_sided_p"] <= 1


def test_paired_inference_rejects_task_group_mismatch() -> None:
    control = {"pass_Ks": [1], "queries": [_query("task-a", 0, None)]}
    changed = _query("task-a", 0, 1)
    changed["task_group"] = "arc15"
    treatment = {"pass_Ks": [1], "queries": [changed]}

    try:
        compare_candidate_diagnostics(
            control, treatment, paired_samples=10, seed=1
        )
    except ValueError as error:
        assert "task group differs" in str(error)
    else:
        raise AssertionError("expected task-group mismatch")
