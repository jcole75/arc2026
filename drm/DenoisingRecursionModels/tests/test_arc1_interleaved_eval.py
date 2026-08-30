from __future__ import annotations

import pytest

from scripts.build_arc1_interleaved_eval import (
    interleaving_permutation,
    validate_cross_task_batch_roll,
)


def test_interleaving_turns_task_major_views_into_view_major_rows() -> None:
    names = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    permutation = interleaving_permutation(names)
    assert permutation.tolist() == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]

    interleaved = [names[index] for index in permutation]
    validate_cross_task_batch_roll(interleaved, batch_size=6)


def test_contiguous_views_fail_the_cross_task_roll_guard() -> None:
    with pytest.raises(ValueError, match="retains the same task"):
        validate_cross_task_batch_roll(
            ["a", "a", "b", "b", "c", "c"],
            batch_size=6,
        )
