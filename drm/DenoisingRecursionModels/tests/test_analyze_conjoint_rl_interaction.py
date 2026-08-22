from __future__ import annotations

import copy

import pytest
from scripts.analyze_conjoint_rl_interaction import analyze_interaction


def _diagnostics(correct_tasks: set[int], *, tasks: int = 4) -> dict:
    queries = []
    for group in ("arc15_hard100", "arc2_full120"):
        for task in range(tasks):
            correct = task in correct_tasks
            candidate = {
                "rank": 1,
                "prediction_hash": f"hash_{group}_{task}",
                "vote_count": 24 if correct else 32,
                "mean_score": 0.75 if correct else 0.5,
                "is_correct": correct,
            }
            queries.append(
                {
                    "task_group": group,
                    "task_name": f"{group}::task_{task}",
                    "query_index": 0,
                    "candidate_count": 1,
                    "correct_rank": 1 if correct else None,
                    "ranked_candidates": [candidate],
                }
            )
    return {
        "format_version": 1,
        "pass_Ks": [1, 2, 5, 10, 32],
        "submission_K": 2,
        "queries": queries,
    }


def _factorial() -> dict[str, dict]:
    return {
        "control_no_rl": _diagnostics(set()),
        "control_rl": _diagnostics({0}),
        "conjoint_no_rl": _diagnostics(set()),
        "conjoint_rl": _diagnostics({0, 1}),
    }


def _set_correct_rank(
    diagnostics: dict, *, group: str, task: int, rank: int, votes: int
) -> None:
    query = next(
        row
        for row in diagnostics["queries"]
        if row["task_name"] == f"{group}::task_{task}"
    )
    candidates = []
    for candidate_rank in range(1, 7):
        correct = candidate_rank == rank
        candidates.append(
            {
                "rank": candidate_rank,
                "prediction_hash": (
                    f"correct_{group}_{task}"
                    if correct
                    else f"wrong_{group}_{task}_{candidate_rank}"
                ),
                "vote_count": votes if correct else 1,
                "mean_score": 0.6 if correct else 0.5,
                "is_correct": correct,
            }
        )
    query["candidate_count"] = len(candidates)
    query["correct_rank"] = rank
    query["ranked_candidates"] = candidates


def test_reports_positive_paired_interaction() -> None:
    result = analyze_interaction(
        _factorial(), expected_coverage=None, bootstrap_resamples=1_000
    )

    metric = result["results"]["arc2_full120"]["pass@2"]
    assert metric["factorial_cells"] == pytest.approx(
        {
            "control_no_rl": 0.0,
            "control_rl": 0.25,
            "conjoint_no_rl": 0.0,
            "conjoint_rl": 0.5,
        }
    )
    assert metric["control_rl_minus_no_rl"]["mean_delta"] == pytest.approx(0.25)
    assert metric["conjoint_rl_minus_no_rl"]["mean_delta"] == pytest.approx(0.5)
    assert metric["interaction_of_deltas"]["mean_delta"] == pytest.approx(0.25)
    assert metric["interaction_of_deltas"]["wins"] == 1
    assert metric["interaction_of_deltas"]["ties"] == 3
    rank = result["rank_diagnostics"]["arc2_full120"]
    assert rank["control_rl_minus_no_rl"]["new_oracle_coverage"] == 1
    assert rank["conjoint_rl_minus_no_rl"]["new_oracle_coverage"] == 2
    assert rank["control_rl_minus_no_rl"]["newly_discovered_in_top2"] == 1
    combined = result["results"]["combined"]["pass@2"]
    assert combined["factorial_cells"] == pytest.approx(
        metric["factorial_cells"]
    )
    assert result["coverage"]["combined"] == {"tasks": 8, "queries": 8}
    assert result["rank_diagnostics"]["combined"][
        "conjoint_rl_minus_no_rl"
    ]["new_oracle_coverage"] == 4


def test_rejects_different_query_identities() -> None:
    diagnostics = _factorial()
    diagnostics["conjoint_rl"]["queries"].pop()

    with pytest.raises(ValueError, match="different query identities"):
        analyze_interaction(diagnostics, expected_coverage=None)


def test_rejects_mismatched_airv_views() -> None:
    diagnostics = _factorial()
    diagnostics["control_rl"]["pass_Ks"][-1] = 64

    with pytest.raises(ValueError, match="different AIRV views"):
        analyze_interaction(diagnostics, expected_coverage=None)


def test_rejects_invalid_correct_rank() -> None:
    diagnostics = copy.deepcopy(_factorial())
    diagnostics["control_rl"]["queries"][0]["correct_rank"] = 2

    with pytest.raises(ValueError, match="invalid correct rank"):
        analyze_interaction(diagnostics, expected_coverage=None)


def test_query_row_order_does_not_change_results() -> None:
    diagnostics = _factorial()
    diagnostics["control_rl"]["queries"].reverse()

    result = analyze_interaction(
        diagnostics, expected_coverage=None, bootstrap_resamples=100
    )

    metric = result["results"]["arc2_full120"]["pass@2"]
    assert metric["control_rl_minus_no_rl"]["mean_delta"] == pytest.approx(0.25)


def test_decomposes_existing_candidate_rank_and_vote_promotion() -> None:
    diagnostics = _factorial()
    _set_correct_rank(
        diagnostics["control_no_rl"],
        group="arc2_full120",
        task=0,
        rank=6,
        votes=2,
    )
    _set_correct_rank(
        diagnostics["control_rl"],
        group="arc2_full120",
        task=0,
        rank=2,
        votes=5,
    )

    result = analyze_interaction(
        diagnostics, expected_coverage=None, bootstrap_resamples=100
    )

    movement = result["rank_diagnostics"]["arc2_full120"][
        "control_rl_minus_no_rl"
    ]
    assert movement["promoted_existing_into_top2"] == 1
    assert movement["new_oracle_coverage"] == 0
    assert movement["mean_correct_rank_delta_common"] == pytest.approx(-4)
    assert movement["mean_correct_vote_delta_common"] == pytest.approx(3)
    assert movement["rank_bucket_transitions"]["6-10->2"] == 1
