from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.build_adaptive_support_scores import build
from scripts.select_adaptive_drm_compute import run


def _write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _support(a_score: float, b_score: float) -> dict:
    def row(score: float) -> dict:
        return {
            "pass_at_2": score,
            "pass_at_1": score,
            "cell_accuracy": score,
            "shape_accuracy": score,
        }

    return {
        "format_version": 1,
        "contains_query_labels": False,
        "selection_split": "support_cross_validation",
        "task_scores": {"group::a": row(a_score), "group::b": row(b_score)},
    }


def _query_diagnostics(ranks: dict[tuple[str, int], int | None]) -> dict:
    return {
        "format_version": 2,
        "pass_Ks": [1, 2],
        "submission_K": 2,
        "queries": [
            {
                "task_name": task_name,
                "task_group": "group",
                "query_index": query_index,
                "candidate_count": 2,
                "correct_rank": rank,
                "ranked_candidates": [],
            }
            for (task_name, query_index), rank in sorted(ranks.items())
        ],
    }


def _manifest(tmp_path: Path, *, second_calls: int = 128) -> Path:
    assert second_calls % 32 == 0
    second_views = second_calls // 32
    _write(tmp_path / "shallow_support.json", _support(1.0, 0.0))
    _write(tmp_path / "deep_support.json", _support(0.0, 1.0))
    _write(
        tmp_path / "shallow_query.json",
        _query_diagnostics(
            {("group::a", 0): 1, ("group::a", 1): None, ("group::b", 0): 1}
        ),
    )
    _write(
        tmp_path / "deep_query.json",
        _query_diagnostics(
            {("group::a", 0): None, ("group::a", 1): None, ("group::b", 0): 2}
        ),
    )
    return _write(
        tmp_path / "manifest.json",
        {
            "format_version": 1,
            "contains_query_labels_for_selection": False,
            "actions": [
                {
                    "name": "depth4_views32",
                    "model_calls_per_query": 128,
                    "denoising_steps": 4,
                    "candidate_views": 32,
                    "offline_augmentations": 31,
                    "support_scores": "shallow_support.json",
                    "query_diagnostics": "shallow_query.json",
                },
                {
                    "name": "depth32_views4",
                    "model_calls_per_query": second_calls,
                    "denoising_steps": 32,
                    "candidate_views": second_views,
                    "offline_augmentations": second_views - 1,
                    "support_scores": "deep_support.json",
                    "query_diagnostics": "deep_query.json",
                },
            ],
        },
    )


def test_support_only_choices_are_frozen_before_query_scoring(tmp_path: Path) -> None:
    payload = run(_manifest(tmp_path))

    assert payload["status"] == "pass"
    assert payload["selection"]["uses_query_labels"] is False
    assert payload["selection"]["equal_model_calls"] is True
    assert payload["selection"]["choices"] == {
        "group::a": "depth4_views32",
        "group::b": "depth32_views4",
    }
    assert payload["selection"]["action_counts"] == {
        "depth32_views4": 1,
        "depth4_views32": 1,
    }
    # ARC scoring is task-macro: task a solves one of two queries and task b
    # solves its one query only by pass@2.
    assert payload["metrics"]["ARC/group/pass@1"] == pytest.approx(0.25)
    assert payload["metrics"]["ARC/group/pass@2"] == pytest.approx(0.75)
    assert payload["query_count"] == 3
    assert payload["task_count"] == 2


def test_selector_rejects_unequal_compute(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="equal model calls"):
        run(_manifest(tmp_path, second_calls=64))


def test_selector_rejects_airv_identity_off_by_one(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["actions"][0]["offline_augmentations"] = 32
    _write(manifest_path, manifest)

    with pytest.raises(ValueError, match="identity candidate view"):
        run(manifest_path)


def test_selector_rejects_support_input_that_admits_query_labels(
    tmp_path: Path,
) -> None:
    manifest_path = _manifest(tmp_path)
    support_path = tmp_path / "shallow_support.json"
    support = json.loads(support_path.read_text(encoding="utf-8"))
    support["contains_query_labels"] = True
    _write(support_path, support)

    with pytest.raises(ValueError, match="contains_query_labels=false"):
        run(manifest_path)


def test_support_score_builder_uses_only_support_outputs(tmp_path: Path) -> None:
    diagnostics_path = _write(
        tmp_path / "candidate_diagnostics.json",
        _query_diagnostics({("group::a", 0): 1, ("group::a", 1): None}),
    )
    submission_path = _write(
        tmp_path / "submission.json",
        {
            "group::a": [
                {"attempt_1": [[1]], "attempt_2": [[0]]},
                {"attempt_1": [[0]], "attempt_2": [[0]]},
            ]
        },
    )
    support_puzzles_path = _write(
        tmp_path / "support_puzzles.json",
        {
            "group::a": {
                "test": [
                    {"input": [[0]], "output": [[1]]},
                    {"input": [[0]], "output": [[1]]},
                ]
            }
        },
    )

    payload = build(
        candidate_diagnostics_path=diagnostics_path,
        submission_path=submission_path,
        support_puzzles_path=support_puzzles_path,
        selection_split="support_cross_validation",
    )

    assert payload["contains_query_labels"] is False
    assert payload["contains_support_labels"] is True
    assert payload["task_count"] == 1
    assert payload["support_output_count"] == 2
    assert payload["task_scores"]["group::a"] == {
        "pass_at_1": 0.5,
        "pass_at_2": 0.5,
        "cell_accuracy": 0.5,
        "shape_accuracy": 1.0,
    }
    assert len(payload["provenance"]["submission_sha256"]) == 64
