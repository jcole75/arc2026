from scripts.summarize_checkpoint_candidate_pool import (
    expand_first_final_intermediate_payload,
    split_final_intermediate_payload,
    summarize,
)


def _payload(query_candidates):
    return {
        "queries": [
            {
                "task_name": "suite::task",
                "query_index": 0,
                "ranked_candidates": [
                    {
                        "rank": rank,
                        "prediction_hash": candidate_hash,
                        "vote_count": votes,
                        "mean_score": score,
                        "is_correct": is_correct,
                    }
                    for rank, (candidate_hash, votes, score, is_correct) in enumerate(
                        query_candidates, start=1
                    )
                ],
            }
        ]
    }


def test_checkpoint_pool_primary_prefers_reproduced_candidate() -> None:
    summary = summarize(
        [
            _payload([("shared", 1, 0.1, True), ("only_a", 3, 0.9, False)]),
            _payload([("only_b", 2, 0.8, False), ("shared", 1, 0.0, True)]),
        ],
        ["a.json", "b.json"],
    )

    primary = summary["methods"]["coverage_then_mean_z"]
    assert primary["queries"][0]["correct_rank"] == 1
    assert primary["metrics"]["pass@1"] == 1.0


def test_checkpoint_pool_reports_union_oracle() -> None:
    summary = summarize(
        [
            _payload([("a", 1, 0.9, False)]),
            _payload([("correct", 1, 0.8, True)]),
        ],
        ["a.json", "b.json"],
    )

    assert summary["oracle_best_snapshot_metrics"]["pass@1"] == 1.0
    assert summary["checkpoint_count"] == 2


def test_best_rank_fusion_interleaves_checkpoint_candidates() -> None:
    summary = summarize(
        [
            _payload([("a1", 1, 0.9, False), ("a2", 1, 0.8, False)]),
            _payload([("b1", 1, 0.9, False), ("correct", 1, 0.8, True)]),
        ],
        ["a.json", "b.json"],
    )

    exploratory = summary["methods"]["best_rank_then_coverage"]
    assert exploratory["queries"][0]["correct_rank"] in {3, 4}
    assert exploratory["metrics"]["pass@4"] == 1.0


def test_split_final_intermediate_recovers_final_ranking() -> None:
    payload = _payload(
        [
            ("intermediate", 3, 0.95, False),
            ("final_b", 2, 0.8, False),
            ("final_a", 1, 0.7, True),
        ]
    )
    candidates = payload["queries"][0]["ranked_candidates"]
    candidates[0].update(final_vote_count=0, final_mean_score=float("-inf"))
    candidates[1].update(final_vote_count=1, final_mean_score=0.2)
    candidates[2].update(final_vote_count=2, final_mean_score=0.9)

    final_payload, combined_payload = split_final_intermediate_payload(payload)

    assert combined_payload is payload
    final = final_payload["queries"][0]["ranked_candidates"]
    assert [candidate["prediction_hash"] for candidate in final] == [
        "final_a",
        "final_b",
    ]
    assert final[0]["rank"] == 1


def test_expand_tagged_payload_retains_later_branch_pools() -> None:
    tagged = _payload([("final", 1, 0.7, True)])
    tagged["queries"][0]["ranked_candidates"][0].update(
        final_vote_count=1, final_mean_score=0.7
    )
    branch = _payload([("branch", 1, 0.8, False)])

    payloads, diagnostics = expand_first_final_intermediate_payload(
        [tagged, branch], ["tagged.json", "rl.json"]
    )

    assert len(payloads) == 3
    assert payloads[2] is branch
    assert diagnostics == [
        "tagged.json#final-only",
        "tagged.json#final-plus-intermediate",
        "rl.json",
    ]
