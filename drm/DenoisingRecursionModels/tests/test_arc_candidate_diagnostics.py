from evaluators.arc import ARC


def test_candidate_diagnostic_records_correct_rank_and_truncates() -> None:
    diagnostic = ARC._candidate_diagnostic(
        name="cohort::task",
        task_group="cohort",
        query_index=0,
        ranked_candidates=[
            ("hash-11", [4, 0.8]),
            ("hash-22", [3, 0.9]),
            ("hash-33", [1, 0.7]),
        ],
        label_hash="hash-22",
        limit=2,
    )

    assert diagnostic["correct_rank"] == 2
    assert diagnostic["candidate_count"] == 3
    assert len(diagnostic["ranked_candidates"]) == 2
    assert diagnostic["ranked_candidates"][1] == {
        "rank": 2,
        "prediction_hash": "hash-22",
        "vote_count": 3,
        "mean_score": 0.9,
        "is_correct": True,
    }


def test_candidate_diagnostic_preserves_missing_correct_candidate() -> None:
    diagnostic = ARC._candidate_diagnostic(
        name="task",
        task_group=None,
        query_index=1,
        ranked_candidates=[(11, [2, 0.4])],
        label_hash=99,
        limit=32,
    )

    assert diagnostic["correct_rank"] is None
    assert diagnostic["ranked_candidates"][0]["is_correct"] is False
