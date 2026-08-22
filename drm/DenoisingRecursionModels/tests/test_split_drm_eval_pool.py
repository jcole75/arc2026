from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scripts.split_drm_eval_pool import (
    materialize,
    task_order,
    validate_materialized_contract,
)


def _write_source(root: Path) -> None:
    identifiers = ["<blank>", "task-a", "task-b", "task-c", "task-d"]
    (root / "identifiers.json").write_text(json.dumps(identifiers))
    (root / "test_puzzles.json").write_text(
        json.dumps({name: {"train": [], "test": []} for name in identifiers[1:]})
    )
    for split, examples_per_task in (("train", 2), ("test", 1)):
        target = root / split
        target.mkdir()
        count = 4 * examples_per_task
        np.save(target / "all__inputs.npy", np.arange(count * 3, dtype=np.uint8).reshape(count, 3))
        np.save(target / "all__labels.npy", np.arange(count * 3, dtype=np.uint8).reshape(count, 3))
        np.save(target / "all__puzzle_identifiers.npy", np.arange(1, 5, dtype=np.int32))
        np.save(
            target / "all__puzzle_indices.npy",
            np.arange(0, count + 1, examples_per_task, dtype=np.int32),
        )
        np.save(target / "all__group_indices.npy", np.arange(5, dtype=np.int32))
        (target / "dataset.json").write_text(
            json.dumps(
                {
                    "blank_identifier_id": 0,
                    "num_puzzle_identifiers": 5,
                    "total_groups": 4,
                    "total_puzzles": 4,
                    "mean_puzzle_examples": examples_per_task,
                }
            )
        )


def test_materialize_preserves_whole_tasks_and_remaps_identifiers(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_source(source)
    output = tmp_path / "subset"
    materialize(source, output, [1, 3], json.loads((source / "identifiers.json").read_text()))

    assert np.load(output / "train/all__inputs.npy").shape == (4, 3)
    assert np.load(output / "test/all__inputs.npy").shape == (2, 3)
    assert np.load(output / "train/all__puzzle_identifiers.npy").tolist() == [1, 2]
    assert np.load(output / "train/all__puzzle_indices.npy").tolist() == [0, 2, 4]
    assert np.load(output / "test/all__puzzle_indices.npy").tolist() == [0, 1, 2]
    assert np.load(output / "train/all__group_indices.npy").tolist() == [0, 1, 2]
    assert set(json.loads((output / "test_puzzles.json").read_text())) == {
        "task-a",
        "task-c",
    }
    assert json.loads((output / "identifiers.json").read_text()) == [
        "<blank>",
        "task-a",
        "task-c",
    ]
    metadata = json.loads((output / "train/dataset.json").read_text())
    assert metadata["total_puzzles"] == metadata["total_groups"] == 2
    assert metadata["mean_puzzle_examples"] == 2
    assert metadata["num_puzzle_identifiers"] == 3
    assert metadata["blank_identifier_id"] == 0
    validate_materialized_contract(output, expected_tasks=2)


def test_task_order_is_seeded_and_deterministic() -> None:
    assert task_order("task-a", 42) == task_order("task-a", 42)
    assert task_order("task-a", 42) != task_order("task-a", 43)
