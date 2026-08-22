from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset


def _write_source(prefix: Path) -> None:
    puzzles = {
        "task_a": {
            "train": [
                {"input": [[1, 2, 0], [3, 4, 5]], "output": [[5, 4], [2, 1]]},
                {"input": [[6], [7], [8]], "output": [[8, 7, 6]]},
            ],
            "test": [{"input": [[1, 0], [2, 3], [4, 5]], "output": [[5, 3, 1]]}],
        },
        "task_b": {
            "train": [
                {"input": [[9, 2], [4, 0], [7, 6]], "output": [[6], [4], [2]]},
                {"input": [[3, 8, 1]], "output": [[1], [8], [3]]},
            ],
            "test": [{"input": [[2, 5, 7], [1, 4, 9]], "output": [[9, 7], [4, 2]]}],
        },
    }
    solutions = {name: [task["test"][0]["output"]] for name, task in puzzles.items()}
    challenges = json.loads(json.dumps(puzzles))
    for task in challenges.values():
        task["test"][0].pop("output")
    Path(f"{prefix}_evaluation_challenges.json").write_text(json.dumps(challenges))
    Path(f"{prefix}_evaluation_solutions.json").write_text(json.dumps(solutions))


def _build(prefix: Path, output: Path, num_aug: int) -> None:
    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(prefix),
            output_dir=str(output),
            subsets=["evaluation"],
            test_set_name="evaluation",
            seed=1234,
            num_aug=num_aug,
            augmentation_rng_mode="per_puzzle_v1",
        )
    )


def _groups(root: Path):
    names = json.loads((root / "identifiers.json").read_text())
    puzzle_ids = np.load(root / "test/all__puzzle_identifiers.npy")
    puzzle_indices = np.load(root / "test/all__puzzle_indices.npy")
    group_indices = np.load(root / "test/all__group_indices.npy")
    inputs = np.load(root / "test/all__inputs.npy")
    labels = np.load(root / "test/all__labels.npy")
    result = []
    for group in range(len(group_indices) - 1):
        variants = []
        for puzzle_index in range(group_indices[group], group_indices[group + 1]):
            start, stop = puzzle_indices[puzzle_index : puzzle_index + 2]
            variants.append(
                (
                    names[puzzle_ids[puzzle_index]],
                    inputs[start:stop],
                    labels[start:stop],
                )
            )
        result.append(variants)
    return result


def test_lower_airv_budget_is_exact_per_task_prefix(tmp_path) -> None:
    prefix = tmp_path / "arc"
    _write_source(prefix)
    small, large = tmp_path / "small", tmp_path / "large"
    _build(prefix, small, 2)
    _build(prefix, large, 4)

    small_groups, large_groups = _groups(small), _groups(large)
    assert len(small_groups) == len(large_groups) == 2
    for small_group, large_group in zip(small_groups, large_groups):
        assert len(small_group) == 3 and len(large_group) == 5
        for (small_name, small_inputs, small_labels), (
            large_name,
            large_inputs,
            large_labels,
        ) in zip(small_group, large_group):
            assert small_name == large_name
            np.testing.assert_array_equal(small_inputs, large_inputs)
            np.testing.assert_array_equal(small_labels, large_labels)
