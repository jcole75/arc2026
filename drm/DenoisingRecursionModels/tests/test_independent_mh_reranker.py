import copy

import pytest

from scripts.rerank_arc_candidates_independent_mh import rerank_diagnostics, rerank_query


def _query() -> dict:
    return {
        "task_name": "arc::task",
        "task_group": "arc",
        "query_index": 0,
        "correct_rank": 2,
        "ranked_candidates": [
            {"rank": 1, "prediction_hash": "a", "vote_count": 80, "mean_score": 0.1, "is_correct": False},
            {"rank": 2, "prediction_hash": "b", "vote_count": 15, "mean_score": 0.5, "is_correct": True},
            {"rank": 3, "prediction_hash": "c", "vote_count": 5, "mean_score": 0.9, "is_correct": False},
        ],
    }


def test_independent_mh_is_deterministic_and_high_beta_promotes_energy() -> None:
    kwargs = dict(score_field="mean_score", beta=8.0, chains=16, burn_in=32,
                  samples_per_chain=256, seed=7, top_k=2)
    first = rerank_query(_query(), **kwargs)
    second = rerank_query(_query(), **kwargs)
    assert first == second
    assert first["selected"][0]["prediction_hash"] == "c"
    assert first["exact_tilted_top_k"][0]["prediction_hash"] == "c"
    assert 0 < first["acceptance_rate"] < 1


def test_correctness_fields_cannot_affect_ranking() -> None:
    query = _query()
    flipped = copy.deepcopy(query)
    flipped["correct_rank"] = 1
    for candidate in flipped["ranked_candidates"]:
        candidate["is_correct"] = not candidate["is_correct"]
    kwargs = dict(score_field="mean_score", beta=2.0, chains=8, burn_in=8,
                  samples_per_chain=64, seed=11, top_k=3)
    assert rerank_query(query, **kwargs) == rerank_query(flipped, **kwargs)


@pytest.mark.parametrize("field", ["is_correct", "correct_rank", "oracle_score", "target_match"])
def test_label_derived_score_fields_are_rejected(field: str) -> None:
    with pytest.raises(ValueError, match="not label-blind"):
        rerank_query(_query(), score_field=field, beta=1, chains=1, burn_in=0,
                     samples_per_chain=1, seed=1, top_k=1)


def test_beta_zero_targets_empirical_proposal_distribution() -> None:
    result = rerank_query(_query(), score_field="mean_score", beta=0, chains=32,
                          burn_in=8, samples_per_chain=1024, seed=13, top_k=3)
    assert result["acceptance_rate"] == 1
    selected = {row["prediction_hash"]: row for row in result["selected"]}
    assert selected["a"]["exact_tilted_probability"] == pytest.approx(0.8)
    assert selected["b"]["exact_tilted_probability"] == pytest.approx(0.15)
    assert selected["c"]["exact_tilted_probability"] == pytest.approx(0.05)
    assert result["total_variation_to_exact_tilted_target"] < 0.02


def test_diagnostics_output_declares_label_blind_contract() -> None:
    result = rerank_diagnostics({"queries": [_query()]}, score_field="mean_score",
                                beta=1, chains=2, burn_in=2, samples_per_chain=8,
                                seed=3, top_k=2)
    assert result["label_blind"] is True
    assert result["query_count"] == 1
    assert "is_correct" not in str(result)
