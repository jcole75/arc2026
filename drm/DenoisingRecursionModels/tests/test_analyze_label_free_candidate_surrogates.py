from copy import deepcopy

from scripts.analyze_label_free_candidate_surrogates import (
    POLICIES,
    analyze_inputs,
    rank_candidates,
)


def _diagnostics():
    return {
        "pass_Ks": [1, 2, 4],
        "queries": [
            {
                "task_name": "group::task_a",
                "task_group": "group",
                "query_index": 0,
                "ranked_candidates": [
                    {
                        "prediction_hash": "a",
                        "vote_count": 2,
                        "mean_score": 0.6,
                        "is_correct": True,
                    },
                    {
                        "prediction_hash": "b",
                        "vote_count": 3,
                        "mean_score": 0.4,
                        "is_correct": False,
                    },
                    {
                        "prediction_hash": "c",
                        "vote_count": 1,
                        "mean_score": 0.9,
                        "is_correct": False,
                    },
                ],
            },
            {
                "task_name": "group::task_b",
                "task_group": "group",
                "query_index": 0,
                "ranked_candidates": [
                    {
                        "prediction_hash": "d",
                        "vote_count": 1,
                        "mean_score": 0.5,
                        "is_correct": False,
                    }
                ],
            },
        ],
    }


def test_rankings_do_not_consult_correctness_labels() -> None:
    candidates = _diagnostics()["queries"][0]["ranked_candidates"]
    relabeled = deepcopy(candidates)
    for candidate in relabeled:
        candidate["is_correct"] = not candidate["is_correct"]
    for policy in POLICIES:
        assert [c["prediction_hash"] for c in rank_candidates(candidates, policy)] == [
            c["prediction_hash"] for c in rank_candidates(relabeled, policy)
        ]


def test_exact_ties_are_deterministic() -> None:
    candidates = [
        {"prediction_hash": "a", "vote_count": 1, "mean_score": 0.5},
        {"prediction_hash": "b", "vote_count": 1, "mean_score": 0.5},
    ]
    assert [
        candidate["prediction_hash"]
        for candidate in rank_candidates(candidates, "current_votes")
    ] == ["b", "a"]


def test_halt_confidence_mass_sums_cluster_view_scores() -> None:
    candidates = [
        {"prediction_hash": "many", "vote_count": 3, "mean_score": 0.4},
        {"prediction_hash": "few", "vote_count": 2, "mean_score": 0.7},
        {"prediction_hash": "one", "vote_count": 1, "mean_score": 0.9},
    ]
    assert [
        candidate["prediction_hash"]
        for candidate in rank_candidates(candidates, "halt_confidence_mass")
    ] == ["few", "many", "one"]


def test_metrics_include_missing_correct_candidate_as_failure() -> None:
    result = analyze_inputs({"fixture": _diagnostics()})
    votes = result["inputs"]["fixture"]["policies"]["current_votes"]
    mean_score = result["inputs"]["fixture"]["policies"]["mean_score"]
    assert votes["query_count"] == 2
    assert votes["oracle_covered_queries"] == 1
    assert votes["oracle_coverage"] == 0.5
    assert votes["pass_at_k"]["1"] == 0.0
    assert votes["pass_at_k"]["2"] == 0.5
    assert votes["mrr"] == 0.25
    assert votes["mean_within_query_pairwise_auc_covered_only"] == 0.5
    assert mean_score["pass_at_k"]["2"] == 0.5
    assert result["methodology"]["ground_truth_usage"] == "post-hoc metrics only"
    assert result["comparisons_vs_current_votes"]["mean_score"]["pass_at_2"] == {
        "wins": 0,
        "ties": 1,
        "losses": 0,
        "mean_delta": 0.0,
    }
