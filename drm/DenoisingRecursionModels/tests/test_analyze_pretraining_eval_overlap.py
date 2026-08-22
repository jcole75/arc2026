from __future__ import annotations

from scripts.analyze_pretraining_eval_overlap import (
    analyze_overlap,
    count_identifier_overlap,
)


def _query(task_id: str, query_index: int, rank: int | None):
    return {
        "task_name": f"arc2::{task_id}",
        "task_group": "arc2",
        "query_index": query_index,
        "correct_rank": rank,
    }


def test_overlap_requires_an_exact_delimited_identifier_token() -> None:
    result = count_identifier_overlap(
        [
            "nvarc_v2:nvarc_full-deadbeef_01234567-001",
            "nvarc_v2:re_arc_eval-deadbeef-001-00",
            "nvarc_v2:nvarc_full-0deadbeef0_01234567-002",
        ],
        ["deadbeef", "cafebabe"],
    )

    assert result["deadbeef"]["family_count"] == 2
    assert result["deadbeef"]["component_counts"] == {
        "nvarc_full": 1,
        "re_arc_eval": 1,
    }
    assert result["cafebabe"]["family_count"] == 0


def test_identifier_absent_slice_uses_task_macro_scoring() -> None:
    test_puzzles = {
        "arc2::seen0001": {},
        "arc2::clean001": {},
        "arc2::clean002": {},
        "other::ignored": {},
    }
    diagnostics = {
        "pass_Ks": [1, 2, 4],
        "queries": [
            _query("seen0001", 0, 1),
            _query("clean001", 0, 2),
            _query("clean001", 1, None),
            _query("clean002", 0, 1),
        ],
    }

    result = analyze_overlap(
        identifiers=["pool:nvarc_full-seen0001_parent-001"],
        test_puzzles=test_puzzles,
        task_group="arc2",
        candidate_diagnostics={"source": diagnostics},
    )

    assert result["evaluation_task_count"] == 3
    assert result["identifier_present_task_count"] == 1
    assert result["identifier_absent_task_ids"] == ["clean001", "clean002"]
    metrics = result["identifier_absent_candidate_metrics"]["source"]
    assert metrics["task_count"] == 2
    assert metrics["query_count"] == 3
    assert metrics["oracle_covered_queries"] == 2
    # pass@1: task clean001=0/2, task clean002=1/1, then macro average.
    assert metrics["pass_metrics_task_macro"]["1"] == 0.5
    # pass@2: task clean001=1/2, task clean002=1/1, then macro average.
    assert metrics["pass_metrics_task_macro"]["2"] == 0.75
    assert "not semantic" in result["claim_boundary"]
