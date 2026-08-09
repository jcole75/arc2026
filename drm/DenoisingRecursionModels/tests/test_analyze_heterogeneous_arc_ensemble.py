from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_heterogeneous_arc_ensemble.py"
)
SPEC = importlib.util.spec_from_file_location("heterogeneous_arc_ensemble", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _query(task: str, index: int, rows: list[tuple[str, int, float, bool]]):
    return {
        "task_name": task,
        "task_group": "arc2_holdout30",
        "query_index": index,
        "ranked_candidates": [
            {
                "prediction_hash": prediction_hash,
                "vote_count": votes,
                "mean_score": score,
                "is_correct": correct,
            }
            for prediction_hash, votes, score, correct in rows
        ],
    }


def _source(family: str, name: str, queries):
    return MODULE.Source(
        family=family,
        name=name,
        path=f"/{name}.json",
        queries={(q["task_name"], q["query_index"]): q for q in queries},
    )


def test_normalized_and_family_balanced_vote_resist_large_correlated_budget():
    # Two correlated A-family sources give 60/40 splits for the wrong answer.
    # One B-family source has only 30 views but unanimity for the right answer.
    sources = [
        _source("a", "a1", [_query("task", 0, [("wrong", 60, 1.0, False), ("right", 40, 0.0, True)])]),
        _source("a", "a2", [_query("task", 0, [("wrong", 60, 1.0, False), ("right", 40, 0.0, True)])]),
        _source("b", "b1", [_query("task", 0, [("right", 30, 1.0, True)])]),
    ]
    result = MODULE.analyze(sources, (1, 2))

    assert result["ensemble_metrics"]["raw_vote"]["pass"]["pass@1"]["query_hits"] == 0
    assert result["ensemble_metrics"]["family_balanced_vote"]["pass"]["pass@1"]["query_hits"] == 1


def test_reports_fractional_and_strict_multiquery_metrics_separately():
    source = _source(
        "a",
        "a1",
        [
            _query("multi", 0, [("right0", 2, 1.0, True)]),
            _query("multi", 1, [("wrong1", 2, 1.0, False), ("right1", 1, 0.0, True)]),
            _query("single", 0, [("right2", 2, 1.0, True)]),
        ],
    )
    result = MODULE.analyze([source], (1, 2))
    pass1 = result["single_source_metrics"]["a1"]["pass"]["pass@1"]

    assert pass1["query_hits"] == 2
    assert pass1["evaluator_task_macro"] == pytest.approx(0.75)
    assert pass1["strict_tasks"] == 1
    assert pass1["strict_task_rate"] == pytest.approx(0.5)


def test_any_source_oracle_and_overlap_are_per_k():
    left = _source(
        "left",
        "left",
        [
            _query("t0", 0, [("a", 2, 1.0, True)]),
            _query("t1", 0, [("b", 2, 1.0, False), ("c", 1, 0.0, True)]),
        ],
    )
    right = _source(
        "right",
        "right",
        [
            _query("t0", 0, [("a", 2, 1.0, True)]),
            _query("t1", 0, [("c", 2, 1.0, True), ("b", 1, 0.0, False)]),
        ],
    )
    result = MODULE.analyze([left, right], (1, 2))

    assert result["oracle"]["any_source_top_k"]["pass@1"]["query_hits"] == 2
    pair = result["overlap"]["pass@1"]["pairwise_query_hits"]["left|right"]
    assert pair == {"intersection": 1, "union": 2, "jaccard": 0.5}
    pool_pair = result["candidate_overlap_label_free"]["left|right"]
    assert pool_pair["same_top1"] == pytest.approx(0.5)
    assert pool_pair["jaccard"] == pytest.approx(1.0)


def test_inconsistent_correctness_for_same_hash_fails_closed():
    left = _source("a", "left", [_query("t", 0, [("same", 1, 1.0, True)])])
    right = _source("b", "right", [_query("t", 0, [("same", 1, 1.0, False)])])

    with pytest.raises(ValueError, match="inconsistent label"):
        MODULE.analyze([left, right], (1,))


def test_loader_can_replay_submission_top_two_only(tmp_path):
    path = tmp_path / "diagnostics.json"
    path.write_text(
        json.dumps(
            {
                "queries": [
                    _query(
                        "t",
                        0,
                        [
                            ("first", 3, 1.0, False),
                            ("second", 2, 0.5, False),
                            ("third", 1, 0.0, True),
                        ],
                    )
                ]
            }
        )
    )

    source = MODULE.load_sources(
        [f"family/source={path}"], "arc2_holdout30", source_top_k=2
    )[0]
    assert len(source.queries[("t", 0)]["ranked_candidates"]) == 2


def test_loader_rejects_negative_votes(tmp_path):
    path = tmp_path / "diagnostics.json"
    path.write_text(
        json.dumps(
            {
                "queries": [
                    _query("t", 0, [("bad", -1, 0.0, False)])
                ]
            }
        )
    )

    with pytest.raises(ValueError, match="negative vote"):
        MODULE.load_sources([f"source={path}"], "arc2_holdout30")


def test_label_changes_do_not_change_ranked_hashes():
    rows = [("a", 3, 0.9, False), ("b", 2, 0.8, True)]
    source = _source("f", "s", [_query("t", 0, rows)])
    original = MODULE.analyze([source], (1, 2))
    flipped = _source(
        "f",
        "s",
        [_query("t", 0, [(h, v, q, not correct) for h, v, q, correct in rows])],
    )
    changed = MODULE.analyze([flipped], (1, 2))

    for method in original["queries"][0]["methods"]:
        assert (
            original["queries"][0]["methods"][method]["top_hashes"]
            == changed["queries"][0]["methods"][method]["top_hashes"]
        )
