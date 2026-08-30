from __future__ import annotations

from scripts.build_arc_sdg_qwen_chat import (
    VIEWS,
    build_augmented_chat_records,
    build_chat_records,
    transform_grid,
)


def _pair(task_id: str, value: int) -> dict:
    return {
        "input": [[value]],
        "output": [[(value + 1) % 10]],
        "canonical_sha256": f"hash-{task_id}-{value}",
        "source": {"task_id": task_id, "pair_index": value},
    }


def test_build_chat_records_holds_each_pair_out_once() -> None:
    pairs = [_pair("task-b", 4), _pair("task-a", 1), _pair("task-a", 2), _pair("task-a", 3)]

    records = build_chat_records(pairs, demonstrations=2)

    assert len(records) == 3
    assert [record["metadata"]["target_canonical_sha256"] for record in records] == [
        "hash-task-a-1",
        "hash-task-a-2",
        "hash-task-a-3",
    ]
    assert records[0]["prompt"].endswith("<|im_start|>assistant\n")
    assert records[0]["correct_answer"] == "2<|im_end|>"
    assert records[0]["metadata"]["demonstration_canonical_sha256"] == [
        "hash-task-a-2",
        "hash-task-a-3",
    ]


def test_build_chat_records_rejects_nonpositive_demonstrations() -> None:
    try:
        build_chat_records([_pair("task", 1), _pair("task", 2)], demonstrations=0)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_augmented_records_keep_one_transform_per_puzzle_trace() -> None:
    pairs = [_pair("task", 1), _pair("task", 2), _pair("task", 3)]

    records = build_augmented_chat_records(
        pairs,
        demonstrations=2,
        augmentations=8,
        seed=7,
    )

    assert len(records) == 24
    assert [record["metadata"]["view"] for record in records[:8]] == list(VIEWS)
    assert records[0]["metadata"]["color_map"] == {value: value for value in range(10)}
    assert records[0]["prompt"].endswith("<|im_start|>assistant\n")


def test_all_d4_views_support_rectangular_grids() -> None:
    grid = [[1, 2, 3], [4, 5, 6]]

    assert transform_grid(grid, "rot90") == [[4, 1], [5, 2], [6, 3]]
    assert transform_grid(grid, "rot270") == [[3, 6], [2, 5], [1, 4]]
    assert transform_grid(grid, "dmirror") == [[1, 4], [2, 5], [3, 6]]
    assert transform_grid(grid, "cmirror") == [[6, 3], [5, 2], [4, 1]]
