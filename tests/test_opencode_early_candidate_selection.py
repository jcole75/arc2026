from __future__ import annotations

import hashlib
import json
import sys

import pytest


sys.path.insert(0, "scripts")

from opencode_early_candidate_selection import (  # noqa: E402
    CandidateSchemaError,
    parse_candidate,
    rank_candidates,
    select_top2_distinct,
)


def source(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def candidate(
    name: str,
    *,
    exact_pairs: int = 1,
    pair_count: int = 2,
    cell_correct: int = 3,
    cell_count: int = 4,
    ordinal: int = 0,
    grids: dict[int, object] | None = None,
    task_id: str = "task-a",
) -> dict:
    if grids is None:
        grids = {0: [[1]], 1: [[2]]}
    return {
        "candidate_id": f"candidate-{name}",
        "task_id": task_id,
        "source_sha256": source(name),
        "source_state": "nonstub_executable",
        "snapshot_ordinal": ordinal,
        "observed_unix": float(ordinal + 1),
        "training_metrics": {
            "exact_pairs": exact_pairs,
            "pair_count": pair_count,
            "cell_correct": cell_correct,
            "cell_count": cell_count,
        },
        "predictions": [
            {"test_index": index, "grid": grid}
            for index, grid in sorted(grids.items())
        ],
    }


def test_partial_training_candidate_is_accepted_without_a_pass_gate():
    parsed = parse_candidate(
        candidate("partial", exact_pairs=0, pair_count=3, cell_correct=1, cell_count=9)
    )

    assert parsed.training_metrics.pair_rate == 0
    assert parsed.source_state == "nonstub_executable"
    assert parsed.prediction_map()[0] == ((1,),)


@pytest.mark.parametrize("field", ["query_correct", "gold", "solution", "query_score"])
def test_query_labels_and_correctness_are_structurally_rejected(field):
    value = candidate("unsafe")
    value[field] = True

    with pytest.raises(CandidateSchemaError, match="unknown fields"):
        parse_candidate(value)


def test_nested_prediction_cannot_carry_correctness_or_a_second_source():
    value = candidate("unsafe-nested")
    value["predictions"][0]["query_correct"] = True

    with pytest.raises(CandidateSchemaError, match="unknown fields"):
        parse_candidate(value)


def test_nonstub_source_state_and_training_metrics_are_required():
    value = candidate("stub")
    value["source_state"] = "stub"
    with pytest.raises(CandidateSchemaError, match="nonstub_executable"):
        parse_candidate(value)

    value = candidate("missing-metric")
    del value["training_metrics"]["cell_correct"]
    with pytest.raises(CandidateSchemaError, match="missing fields"):
        parse_candidate(value)


def test_training_fit_ranks_before_time_or_ordinal():
    worse_early = candidate("worse-early", exact_pairs=1, cell_correct=8, cell_count=10, ordinal=0)
    better_late = candidate("better-late", exact_pairs=2, cell_correct=2, cell_count=10, ordinal=99)

    ranked = rank_candidates([worse_early, better_late])

    assert [item.candidate_id for item in ranked] == ["candidate-better-late", "candidate-worse-early"]


def test_ties_use_snapshot_ordinal_then_source_hash_deterministically():
    first = candidate("z", ordinal=2, exact_pairs=1, cell_correct=2)
    second = candidate("a", ordinal=1, exact_pairs=1, cell_correct=2)
    third = candidate("a2", ordinal=1, exact_pairs=1, cell_correct=2)

    ranked = rank_candidates([first, second, third])

    expected = sorted(
        [second, third],
        key=lambda item: (item["source_sha256"], item["candidate_id"]),
    )
    assert [item.candidate_id for item in ranked[:2]] == [
        item["candidate_id"] for item in expected
    ]
    assert ranked[2].candidate_id == "candidate-z"


def test_top_two_are_distinct_prediction_sets_and_duplicate_pixels_dedupe():
    first = candidate("first", ordinal=0, exact_pairs=1, cell_correct=4)
    duplicate = candidate("duplicate", ordinal=1, exact_pairs=1, cell_correct=4)
    second = candidate("second", ordinal=2, exact_pairs=0, cell_correct=3,
                       grids={0: [[3]], 1: [[4]]})

    result = select_top2_distinct([second, duplicate, first], [0, 1])

    assert result.selection_pool == "complete"
    assert [item.candidate_id for item in result.selected] == [
        "candidate-first",
        "candidate-second",
    ]
    assert len(result.label_safe_manifest()["selected_prediction_fingerprints"]) == 2
    assert "score" not in result.label_safe_manifest()


def test_complete_candidate_is_preferred_over_higher_fit_partial_candidate():
    partial = candidate("partial", exact_pairs=2, cell_correct=4, grids={0: [[1]]})
    complete = candidate("complete", exact_pairs=1, cell_correct=2, ordinal=1)

    result = select_top2_distinct([partial, complete], [0, 1])

    assert result.selection_pool == "complete_with_partial_fallback"
    assert [item.candidate_id for item in result.selected] == ["candidate-complete", "candidate-partial"]
    assert result.complete_candidate_ids == ("candidate-complete",)


def test_partial_fallback_preserves_answers_when_no_candidate_is_complete():
    first = candidate("first", ordinal=0, exact_pairs=1, grids={0: [[1]]})
    second = candidate("second", ordinal=1, exact_pairs=0, grids={1: [[2]]})

    result = select_top2_distinct([second, first], [0, 1])

    assert result.selection_pool == "partial_fallback"
    assert {item.candidate_id for item in result.selected} == {
        "candidate-first",
        "candidate-second",
    }


def test_selection_is_task_scoped_and_never_merges_source_slots():
    value = candidate("other-task", task_id="task-b")

    with pytest.raises(CandidateSchemaError, match="multiple tasks"):
        select_top2_distinct([candidate("a"), value], [0, 1])


def test_explicit_nonconsecutive_indices_are_preserved_without_shape_inference():
    value = candidate("indices", grids={2: [[1]], 7: [[2]]})
    result = select_top2_distinct([value], [2, 7])

    assert result.selected[0].prediction_map() == {2: ((1,),), 7: ((2,),)}
    assert result.selected[0].complete_for([2, 7])


def test_expected_indices_reject_booleans_and_duplicate_slots():
    with pytest.raises(CandidateSchemaError, match="integers"):
        select_top2_distinct([candidate("bool-index")], [True, 1])
    with pytest.raises(CandidateSchemaError, match="unique"):
        select_top2_distinct([candidate("duplicate-index")], [0, 0])


def test_final_candidate_has_no_special_oracle_priority_and_can_win_by_training_fit():
    early = candidate("early", exact_pairs=1, ordinal=0)
    final = candidate("final", exact_pairs=2, ordinal=100,
                      grids={0: [[8]], 1: [[9]]})

    result = select_top2_distinct([early, final], [0, 1])

    assert result.selected[0].candidate_id == "candidate-final"
    assert all("final" not in key for key in result.label_safe_manifest())


def test_manifest_is_json_serializable_and_contains_no_query_score_fields():
    result = select_top2_distinct([candidate("one")], [0, 1])
    manifest = result.label_safe_manifest()

    json.dumps(manifest, sort_keys=True)
    serialized = json.dumps(manifest, sort_keys=True).lower()
    assert manifest["selection_uses_query_labels"] is False
    assert manifest["selection_uses_query_correctness"] is False
    assert "query_score" not in serialized
    assert "gold" not in serialized
    assert "solution" not in serialized


def test_out_of_panel_query_index_is_rejected_instead_of_silently_ignored():
    with pytest.raises(CandidateSchemaError, match='unexpected test_index'):
        select_top2_distinct([candidate('wrong-index', grids={2: [[1]]})], [0, 1])


def test_all_null_source_does_not_consume_an_answer_slot():
    result = select_top2_distinct([candidate('failed', grids={0: None, 1: None})], [0, 1])
    assert not result.selected
    assert result.selection_pool == 'no_available_predictions'


def test_single_complete_set_keeps_distinct_partial_second_answer():
    complete = candidate('complete', grids={0: [[2]], 1: [[3]]})
    duplicate = candidate('duplicate', grids={0: [[2]], 1: [[3]]}, ordinal=1)
    partial = candidate('partial', grids={0: [[7]], 1: None}, ordinal=2)
    result = select_top2_distinct([complete, duplicate, partial], [0, 1])
    assert [c.candidate_id for c in result.selected] == ['candidate-complete', 'candidate-partial']
    assert result.selected[1].prediction_map()[0] == ((7,),)
