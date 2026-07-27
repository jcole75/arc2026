from evaluators.arc import ARC


def test_candidate_ranking_can_prioritize_mean_score() -> None:
    candidates = [
        ("popular", [3, 0.4]),
        ("confident", [1, 0.9]),
        ("middle", [2, 0.7]),
    ]
    assert [
        item[0]
        for item in ARC._rank_prediction_candidates(candidates, "votes")
    ] == ["popular", "middle", "confident"]
    assert [
        item[0]
        for item in ARC._rank_prediction_candidates(candidates, "mean_score")
    ] == ["confident", "middle", "popular"]


def test_candidate_ranking_can_prioritize_structure_critic() -> None:
    candidates = [
        ("popular", [3, 0.9, -4.0, 3]),
        ("structured", [1, 0.5, -1.0, 1]),
        ("middle", [2, 0.7, -2.0, 2]),
    ]
    assert [
        item[0]
        for item in ARC._rank_prediction_candidates(candidates, "structure_critic")
    ] == ["structured", "middle", "popular"]


def test_structure_critic_ensemble_standardizes_members_per_query() -> None:
    candidates = [
        ("a", [1, 0.9, 100.0, 1, 0.0, 1]),
        ("b", [1, 0.8, 50.0, 1, 10.0, 1]),
        ("c", [1, 0.7, 0.0, 1, 9.0, 1]),
    ]

    ARC._finalize_structure_ensemble_stats(candidates)
    ranked = ARC._rank_prediction_candidates(
        candidates,
        "structure_critic_ensemble",
    )

    assert ranked[0][0] == "b"
    assert candidates[0][1][4:] == [100.0, 0.0]
    assert candidates[1][1][4:] == [50.0, 10.0]


def test_structure_critic_ensemble_keeps_missing_scores_at_bottom() -> None:
    candidates = [
        ("finite", [1, 0.5, 2.0, 1, 4.0, 1]),
        ("missing", [1, 0.9, 0.0, 0, 0.0, 0]),
    ]

    ARC._finalize_structure_ensemble_stats(candidates)

    assert candidates[0][1][2] > candidates[1][1][2]


def test_candidate_ranking_can_promote_a_diverse_second_choice() -> None:
    candidates = [
        ("first", [1, 0.90]),
        ("similar", [1, 0.80]),
        ("diverse", [1, 0.70]),
    ]
    grids = {
        "first": [[1, 1], [1, 1]],
        "similar": [[1, 1], [1, 0]],
        "diverse": [[0, 0], [0, 0]],
    }
    ranked = ARC._promote_diverse_second(candidates, grids, 0.25)
    assert [item[0] for item in ranked] == ["first", "diverse", "similar"]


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
