from __future__ import annotations

from copy import deepcopy

from dataset.build_arc1_easy_eval_suite import (
    query_blind_task_stats,
    select_query_blind_easy_tasks,
)


def _task(size: int, *, rotate: bool = False) -> dict:
    grid = [[row * size + column for column in range(size)] for row in range(size)]
    output = [list(row) for row in zip(*grid[::-1])] if rotate else deepcopy(grid)
    return {
        "train": [{"input": grid, "output": output}],
        "test": [{"input": grid}],
    }


def test_query_blind_stats_do_not_accept_or_read_solutions() -> None:
    stats = query_blind_task_stats("small", _task(2))
    assert stats["task_id"] == "small"
    assert stats["all_demonstrations_exact_d4"] is True
    assert stats["max_grid_side"] == 2
    assert "solution" not in stats


def test_selector_prefers_small_exact_d4_tasks() -> None:
    challenges = {
        "same_shape": {
            "train": [{"input": [[0, 0], [0, 0]], "output": [[1, 1], [1, 1]]}],
            "test": [{"input": [[0, 0], [0, 0]]}],
        },
        "large_d4": _task(3, rotate=True),
        "small_d4": _task(2, rotate=True),
    }
    selected = select_query_blind_easy_tasks(
        challenges,
        count=2,
        max_grid_side=10,
        single_query_only=True,
    )
    assert [item["task_id"] for item in selected] == ["small_d4", "large_d4"]


def test_smallest_selector_prioritizes_grid_size_over_rule_class() -> None:
    challenges = {
        "large_d4": _task(3, rotate=True),
        "small_non_d4": {
            "train": [
                {
                    "input": [[0, 0], [0, 0]],
                    "output": [[0], [0]],
                }
            ],
            "test": [{"input": [[0, 0], [0, 0]]}],
        },
    }
    selected = select_query_blind_easy_tasks(
        challenges,
        count=2,
        max_grid_side=10,
        single_query_only=True,
        selection_mode="smallest",
    )

    assert [item["task_id"] for item in selected] == [
        "small_non_d4",
        "large_d4",
    ]


def test_selector_rejects_multi_query_when_requested() -> None:
    single = _task(2)
    multiple = _task(1)
    multiple["test"].append({"input": [[0]]})
    selected = select_query_blind_easy_tasks(
        {"single": single, "multiple": multiple},
        count=1,
        max_grid_side=10,
        single_query_only=True,
    )
    assert selected[0]["task_id"] == "single"


def test_selector_offset_returns_disjoint_next_slice() -> None:
    challenges = {
        f"task_{size}": _task(size)
        for size in range(1, 5)
    }
    first = select_query_blind_easy_tasks(
        challenges,
        count=2,
        max_grid_side=10,
        single_query_only=True,
    )
    second = select_query_blind_easy_tasks(
        challenges,
        count=2,
        max_grid_side=10,
        single_query_only=True,
        offset=2,
    )

    assert [item["task_id"] for item in first] == ["task_1", "task_2"]
    assert [item["task_id"] for item in second] == ["task_3", "task_4"]


def test_selector_excludes_prior_query_blind_task_ids() -> None:
    challenges = {
        f"task_{size}": _task(size)
        for size in range(1, 5)
    }

    selected = select_query_blind_easy_tasks(
        challenges,
        count=2,
        max_grid_side=10,
        single_query_only=True,
        excluded_task_ids={"task_1", "task_3"},
    )

    assert [item["task_id"] for item in selected] == ["task_2", "task_4"]
