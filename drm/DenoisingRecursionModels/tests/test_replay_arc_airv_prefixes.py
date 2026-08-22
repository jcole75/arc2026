import pytest

from scripts.replay_arc_airv_prefixes import replay_airv_prefixes


def _candidate_query(task, input_hash, group, correct_hash):
    candidates = [
        {
            "rank": 1,
            "prediction_hash": "wrong",
            "vote_count": 2,
            "mean_score": 0.5,
            "is_correct": False,
        }
    ]
    if correct_hash is not None:
        candidates.append(
            {
                "rank": 2,
                "prediction_hash": correct_hash,
                "vote_count": 1,
                "mean_score": 0.9,
                "is_correct": True,
            }
        )
    return {
        "task_name": task,
        "task_group": group,
        "query_index": 0,
        "input_hash": input_hash,
        "candidate_count": len(candidates),
        "ranked_candidates": candidates,
    }


def _record(task, input_hash, identifier, prediction, score=0.5):
    return {
        "task_name": task,
        "input_hash": input_hash,
        "puzzle_identifier": identifier,
        "view_name": f"{task}|||t0|||0123456789",
        "prediction_hash": prediction,
        "generator_score": score,
    }


def test_replays_identifier_prefixes_and_task_macro_multiquery():
    candidates = {
        "candidate_ranking": "votes",
        "queries": [
            _candidate_query("g::multi", "a", "g", "right-a"),
            _candidate_query("g::multi", "b", "g", "right-b"),
            _candidate_query("g::single", "c", "g", "right-c"),
        ],
    }
    views = {
        "contains_query_labels": False,
        "ranking_applied": False,
        # Intentionally shuffled: prefix order must use puzzle identifiers.
        "records": [
            _record("g::multi", "a", 3, "right-a", 0.9),
            _record("g::multi", "a", 1, "wrong", 0.4),
            _record("g::multi", "a", 2, "wrong", 0.5),
            _record("g::multi", "b", 3, "right-b", 0.9),
            _record("g::multi", "b", 1, "right-b", 0.6),
            _record("g::multi", "b", 2, "wrong", 0.5),
            _record("g::single", "c", 3, "right-c", 0.9),
            _record("g::single", "c", 1, "wrong", 0.4),
            _record("g::single", "c", 2, "wrong", 0.5),
        ],
    }
    candidates["queries"][0]["ranked_candidates"][0]["mean_score"] = 0.45
    candidates["queries"][1]["ranked_candidates"] = [
        {
            "rank": 1,
            "prediction_hash": "right-b",
            "vote_count": 2,
            "mean_score": 0.75,
            "is_correct": True,
        },
        {
            "rank": 2,
            "prediction_hash": "wrong",
            "vote_count": 1,
            "mean_score": 0.5,
            "is_correct": False,
        },
    ]
    candidates["queries"][2]["ranked_candidates"][0]["mean_score"] = 0.45

    result = replay_airv_prefixes(views, candidates, [0, 1, 2])

    # AIRV-0 is identity-only. Multi-query contributes 1/2 and single 0.
    assert result["rows"][0]["pass"]["pass@1"] == pytest.approx(0.25)
    # AIRV-1 gives wrong two votes on a/c, while b is a 1-1 tie won by score.
    assert result["rows"][1]["pass"]["pass@1"] == pytest.approx(0.25)
    # AIRV-2 gives a/c a 2-1 wrong majority and b a 2-1 correct majority.
    assert result["rows"][2]["pass"]["pass@1"] == pytest.approx(0.25)
    assert result["rows"][2]["pass"]["pass@2"] == pytest.approx(1.0)
    # Canonical table depths remain available even when they exceed the
    # retained prefix; this matches the evaluator's all-candidate semantics.
    assert result["rows"][2]["pass"]["pass@32"] == pytest.approx(1.0)
    assert result["fixed_pass_cutoffs"] == [1, 2, 5, 10, 32]
    assert result["rows"][2]["groups"]["g"]["task_count"] == 2
    assert result["full_replay_validated"] is True


def test_rejects_non_vote_ranking_and_coverage_mismatch():
    views = {
        "contains_query_labels": False,
        "ranking_applied": False,
        "records": [_record("g::task", "x", 1, "wrong")],
    }
    candidates = {
        "candidate_ranking": "mean_score",
        "queries": [_candidate_query("g::task", "x", "g", None)],
    }
    with pytest.raises(ValueError, match="vote ranking"):
        replay_airv_prefixes(views, candidates, [1])

    candidates["candidate_ranking"] = "votes"
    candidates["queries"][0]["input_hash"] = "missing"
    with pytest.raises(ValueError, match="coverage mismatch"):
        replay_airv_prefixes(views, candidates, [1])


def test_rejects_labelled_or_ranked_raw_records():
    candidates = {
        "candidate_ranking": "votes",
        "queries": [_candidate_query("g::task", "x", "g", None)],
    }
    views = {
        "contains_query_labels": True,
        "ranking_applied": False,
        "records": [_record("g::task", "x", 1, "wrong")],
    }
    with pytest.raises(ValueError, match="label-free"):
        replay_airv_prefixes(views, candidates, [1])

    views["contains_query_labels"] = False
    views["ranking_applied"] = True
    with pytest.raises(ValueError, match="unranked"):
        replay_airv_prefixes(views, candidates, [1])


def test_full_replay_fails_if_saved_ranking_does_not_match_raw_views():
    candidates = {
        "candidate_ranking": "votes",
        "queries": [_candidate_query("g::task", "x", "g", "right")],
    }
    # Correct the synthetic diagnostic's aggregate counts to match two raw
    # views, then deliberately reverse its tied-score order.
    candidates["queries"][0]["candidate_count"] = 2
    candidates["queries"][0]["ranked_candidates"] = [
        {
            "rank": 1,
            "prediction_hash": "right",
            "vote_count": 1,
            "mean_score": 0.5,
            "is_correct": True,
        },
        {
            "rank": 2,
            "prediction_hash": "wrong",
            "vote_count": 1,
            "mean_score": 0.5,
            "is_correct": False,
        },
    ]
    views = {
        "contains_query_labels": False,
        "ranking_applied": False,
        "records": [
            _record("g::task", "x", 1, "wrong"),
            _record("g::task", "x", 2, "right"),
        ],
    }
    with pytest.raises(ValueError, match="ranking mismatch"):
        replay_airv_prefixes(views, candidates, [1])
