from __future__ import annotations

import json
import copy
from pathlib import Path

from dataset.build_arc_dataset import grid_hash
import numpy as np
import pytest
from scripts.analyze_heterogeneous_arc_ensemble import analyze, load_sources
from scripts.materialize_arc_topk_ensemble import materialize_equal_source_topk


def _write_source(
    root: Path,
    name: str,
    rows: list[tuple[np.ndarray, int, float]],
) -> str:
    directory = root / name
    directory.mkdir()
    candidates = [
        {
            "rank": index,
            "prediction_hash": grid_hash(grid),
            "vote_count": votes,
            "mean_score": score,
            # Deliberately arbitrary: the materializer must not inspect labels.
            "is_correct": index == 2,
        }
        for index, (grid, votes, score) in enumerate(rows, start=1)
    ]
    diagnostics = {
        "pass_Ks": [1, 2],
        "queries": [
            {
                "task_name": "arc2_full120::task-a",
                "task_group": "arc2_full120",
                "query_index": 0,
                "candidate_count": len(candidates),
                "correct_rank": 2,
                "ranked_candidates": candidates,
            }
        ],
    }
    diagnostic_path = directory / "candidate_diagnostics.json"
    diagnostic_path.write_text(json.dumps(diagnostics))
    submission = {
        "arc2_full120::task-a": [
            {
                f"attempt_{index}": grid.tolist()
                for index, (grid, _votes, _score) in enumerate(rows[:2], start=1)
            }
        ]
    }
    (directory / "submission.json").write_text(json.dumps(submission))
    return f"drm/{name}={diagnostic_path}"


def test_materialized_top2_matches_hash_analyzer_equal_source_vote(tmp_path: Path) -> None:
    a = np.array([[1]], dtype=np.uint8)
    b = np.array([[2]], dtype=np.uint8)
    c = np.array([[3]], dtype=np.uint8)
    inputs = [
        _write_source(tmp_path, "left", [(a, 6, 0.6), (b, 4, 0.4)]),
        _write_source(tmp_path, "right", [(c, 8, 0.8), (b, 2, 0.2)]),
    ]
    sources = load_sources(inputs, source_top_k=2)

    submission, report = materialize_equal_source_topk(sources)
    analysis = analyze(sources, pass_ks=(1, 2))
    expected_hashes = analysis["queries"][0]["methods"]["equal_source_vote"][
        "top_hashes"
    ][:2]
    attempts = submission["arc2_full120::task-a"][0]
    actual_hashes = [
        grid_hash(np.asarray(attempts[f"attempt_{index}"], dtype=np.uint8))
        for index in (1, 2)
    ]

    assert actual_hashes == expected_hashes
    assert report["label_policy"] == (
        "ranking is label-blind; correctness opens only after every ranking is fixed"
    )
    assert report["task_count"] == 1
    assert report["query_count"] == 1
    assert report["posthoc_metrics"]["combined"]["pass"]["pass@2"][
        "evaluator_task_macro"
    ] == 1.0


def test_materializer_rejects_submission_hash_mismatch(tmp_path: Path) -> None:
    a = np.array([[1]], dtype=np.uint8)
    b = np.array([[2]], dtype=np.uint8)
    item = _write_source(tmp_path, "only", [(a, 2, 0.5), (b, 1, 0.4)])
    submission_path = tmp_path / "only" / "submission.json"
    submission = json.loads(submission_path.read_text())
    submission["arc2_full120::task-a"][0]["attempt_1"] = [[9]]
    submission_path.write_text(json.dumps(submission))

    with pytest.raises(ValueError, match="submission/candidate hash mismatch"):
        materialize_equal_source_topk(load_sources([item], source_top_k=2))


def test_materializer_preserves_and_reports_canonical_empty_grid(tmp_path: Path) -> None:
    empty = np.empty((0, 0), dtype=np.uint8)
    valid = np.array([[4]], dtype=np.uint8)
    item = _write_source(tmp_path, "only", [(empty, 3, 0.8), (valid, 1, 0.2)])

    submission, report = materialize_equal_source_topk(
        load_sources([item], source_top_k=2), exclude_empty=False
    )

    row = submission["arc2_full120::task-a"][0]
    assert row["attempt_1"] == []
    assert report["empty_source_grid_count"] == 1
    assert report["excluded_empty_grid_count"] == 0
    assert report["empty_selected_grid_count"] == 1
    assert report["artifact_validity"].startswith(
        "contains empty historical predictions"
    )


def test_materializer_filters_empty_grid_by_default(tmp_path: Path) -> None:
    empty = np.empty((0, 0), dtype=np.uint8)
    valid = np.array([[4]], dtype=np.uint8)
    item = _write_source(tmp_path, "only", [(empty, 3, 0.8), (valid, 1, 0.2)])

    submission, report = materialize_equal_source_topk(
        load_sources([item], source_top_k=2)
    )

    row = submission["arc2_full120::task-a"][0]
    assert row["attempt_1"] == [[4]]
    assert row["attempt_2"] == [[4]]
    assert report["method"] == "equal_source_vote_nonempty"
    assert report["excluded_empty_grid_count"] == 1
    assert report["empty_selected_grid_count"] == 0
    assert report["artifact_validity"].startswith(
        "all selected grids are nonempty ARC grids"
    )


def test_all_rankings_are_fixed_before_any_correctness_is_opened(
    tmp_path: Path,
) -> None:
    first = np.array([[1]], dtype=np.uint8)
    second = np.array([[2]], dtype=np.uint8)
    item = _write_source(tmp_path, "only", [(first, 2, 0.5), (second, 1, 0.4)])
    sources = load_sources([item], source_top_k=2)
    source = sources[0]
    first_key = ("arc2_full120::task-a", 0)
    second_key = ("arc2_full120::task-b", 0)
    source.queries[second_key] = copy.deepcopy(source.queries[first_key])
    source.queries[second_key]["task_name"] = second_key[0]
    submission_path = tmp_path / "only" / "submission.json"
    submission = json.loads(submission_path.read_text())
    submission[second_key[0]] = copy.deepcopy(submission[first_key[0]])
    submission_path.write_text(json.dumps(submission))

    state = {"second_query_ranked": False}

    class FailOnEarlyCorrectness(dict):
        def __init__(self, value: dict, *, second_query: bool) -> None:
            super().__init__(value)
            self.second_query = second_query

        def get(self, key, default=None):
            if key == "vote_count" and self.second_query:
                state["second_query_ranked"] = True
            if key == "is_correct" and not state["second_query_ranked"]:
                raise AssertionError("correctness opened before ranking completed")
            return super().get(key, default)

    for key in (first_key, second_key):
        candidates = source.queries[key]["ranked_candidates"]
        source.queries[key]["ranked_candidates"] = [
            FailOnEarlyCorrectness(candidate, second_query=key == second_key)
            for candidate in candidates
        ]
    _submission, report = materialize_equal_source_topk(sources)
    assert state["second_query_ranked"] is True
    assert report["posthoc_metrics"]["combined"]["pass"]["pass@2"][
        "evaluator_task_macro"
    ] == 1.0
