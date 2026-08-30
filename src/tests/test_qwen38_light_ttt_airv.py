from __future__ import annotations

from dataclasses import asdict

from src.modules.arc_tools import GEOM_TRANSFORMS
from src.modules.qwen38_light_ttt_airv import (
    DEFAULT_VIEWS,
    build_inference_rows,
    build_leave_one_out_ttt_rows,
    inverse_grid,
    rank_whole_task_candidates,
)


def _challenges():
    return {
        "a": {
            "train": [
                {"input": [[1, 0], [0, 0]], "output": [[0, 1], [0, 0]]},
                {"input": [[0, 0], [1, 0]], "output": [[0, 0], [0, 1]]},
            ],
            "test": [{"input": [[1, 1], [0, 0]]}],
        },
        "b": {
            "train": [
                {"input": [[2]], "output": [[3]]},
                {"input": [[4]], "output": [[5]]},
            ],
            "test": [{"input": [[6]]}, {"input": [[7]]}],
        },
    }


def test_leave_one_out_rows_use_only_training_outputs():
    rows = build_leave_one_out_ttt_rows(_challenges(), ["a"], views=("identity", "rot90"))

    assert len(rows) == 4
    assert {(row.heldout_train_index, row.view) for row in rows} == {
        (0, "identity"),
        (0, "rot90"),
        (1, "identity"),
        (1, "rot90"),
    }
    assert all("target" not in row.prompt.lower() for row in rows)
    assert {tuple(map(tuple, row.target)) for row in rows} == {
        ((0, 1), (0, 0)),
        ((0, 0), (0, 1)),
        ((0, 0), (1, 0)),
    }


def test_inference_rows_have_no_target_or_test_output():
    rows = build_inference_rows(_challenges(), ["b"], views=DEFAULT_VIEWS)

    assert len(rows) == 8
    assert all("target" not in asdict(row) for row in rows)
    assert {(row.test_index, row.view) for row in rows} == {
        (index, view) for index in (0, 1) for view in DEFAULT_VIEWS
    }


def test_all_declared_views_round_trip_rectangular_grids():
    grid = [[1, 2, 3], [4, 5, 6]]
    for view in DEFAULT_VIEWS:
        forward, _inverse = GEOM_TRANSFORMS[view]
        assert inverse_grid(forward(grid), view) == grid


def test_whole_task_voting_inverts_views_and_requires_three_votes():
    challenges = _challenges()
    canonical = [[0, 1], [0, 1]]
    records = []
    for view in ("identity", "rot90", "rot180"):
        forward, _inverse = GEOM_TRANSFORMS[view]
        records.append(
            {"task_id": "a", "test_index": 0, "view": view, "prediction": forward(canonical)}
        )
    records.append(
        {"task_id": "a", "test_index": 0, "view": "rot270", "prediction": [[9]]}
    )

    result = rank_whole_task_candidates(records, challenges, ["a"])["a"]

    assert result["accepted"] is True
    assert result["attempt_1"] == [canonical]
    assert result["ranked_candidates"][0]["votes"] == 3
    assert result["ranked_candidates"][0]["views"] == ["identity", "rot90", "rot180"]


def test_whole_task_voting_rejects_incomplete_and_all_copy_bundles():
    challenges = _challenges()
    records = []
    for view in DEFAULT_VIEWS:
        forward, _inverse = GEOM_TRANSFORMS[view]
        records.append(
            {"task_id": "b", "test_index": 0, "view": view, "prediction": forward([[6]])}
        )
        if view != "rot270":
            records.append(
                {"task_id": "b", "test_index": 1, "view": view, "prediction": forward([[7]])}
            )

    result = rank_whole_task_candidates(records, challenges, ["b"])["b"]

    assert result["accepted"] is False
    assert result["ranked_candidates"] == []


def test_duplicate_view_query_invalidates_that_view():
    challenges = _challenges()
    output = [[8]]
    records = [
        {"task_id": "a", "test_index": 0, "view": "identity", "prediction": output},
        {"task_id": "a", "test_index": 0, "view": "identity", "prediction": output},
        {"task_id": "a", "test_index": 0, "view": "rot90", "prediction": output},
        {"task_id": "a", "test_index": 0, "view": "rot180", "prediction": output},
    ]

    result = rank_whole_task_candidates(records, challenges, ["a"])["a"]

    assert result["accepted"] is False
    assert result["complete_views"] == 2
