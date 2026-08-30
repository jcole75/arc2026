from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.build_arc1_router_split import (
    stratified_hash_split,
    subset_compiled_dataset,
)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_split(path: Path) -> None:
    path.mkdir()
    # Task a has two puzzles with two examples each; task b has two puzzles
    # with one example each.  Groups are complete ARC task families.
    np.save(path / "all__inputs.npy", np.arange(6, dtype=np.uint8)[:, None])
    np.save(path / "all__labels.npy", np.arange(6, dtype=np.uint8)[:, None])
    np.save(
        path / "all__puzzle_identifiers.npy",
        np.asarray([1, 2, 3, 4], dtype=np.int32),
    )
    np.save(
        path / "all__puzzle_indices.npy",
        np.asarray([0, 2, 4, 5, 6], dtype=np.int32),
    )
    np.save(
        path / "all__group_indices.npy",
        np.asarray([0, 2, 4], dtype=np.int32),
    )
    _write_json(
        path / "dataset.json",
        {
            "pad_id": 0,
            "ignore_label_id": 0,
            "blank_identifier_id": 0,
            "vocab_size": 13,
            "seq_len": 1,
            "mask_token_id": 12,
            "num_puzzle_identifiers": 5,
            "total_groups": 2,
            "mean_puzzle_examples": 1.5,
            "sets": ["all"],
        },
    )


def test_stratified_hash_split_is_disjoint_and_class_balanced() -> None:
    rows = [
        {"task_id": f"task-{index}", "rule_class": index % 2}
        for index in range(10)
    ]

    train, heldout = stratified_hash_split(rows, holdout_fraction=0.4)

    assert len(train) == 6
    assert len(heldout) == 4
    assert set(train).isdisjoint(heldout)
    assert set(train) | set(heldout) == {
        row["task_id"] for row in rows
    }
    classes = {row["task_id"]: row["rule_class"] for row in rows}
    assert [classes[task] for task in heldout].count(0) == 2
    assert [classes[task] for task in heldout].count(1) == 2


def test_stratified_hash_split_salt_is_deterministic_and_changes_cohort() -> None:
    rows = [
        {"task_id": f"task-{index}", "rule_class": index % 2}
        for index in range(20)
    ]

    first = stratified_hash_split(
        rows, holdout_fraction=0.4, hash_salt="replicate-1"
    )
    repeated = stratified_hash_split(
        rows, holdout_fraction=0.4, hash_salt="replicate-1"
    )
    unsalted = stratified_hash_split(rows, holdout_fraction=0.4)

    assert first == repeated
    assert first != unsalted
    assert len(first[0]) == 12
    assert len(first[1]) == 8


def test_subset_compiled_dataset_keeps_complete_selected_task(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_json(
        source / "identifiers.json",
        ["<blank>", "suite::a", "suite::a|||v1", "suite::b", "suite::b|||v1"],
    )
    _write_json(
        source / "test_puzzles.json",
        {"suite::a": {"train": [], "test": []}, "suite::b": {"train": [], "test": []}},
    )
    _write_json(
        source / "easy_suite_manifest.json",
        {
            "selected_task_ids": ["a", "b"],
            "selected_task_stats": [
                {"task_id": "a", "rule_class": 0, "support_pairs": 2},
                {"task_id": "b", "rule_class": 1, "support_pairs": 3},
            ],
            "task_count": 2,
            "query_outputs": 2,
            "support_pairs": 5,
        },
    )
    _write_split(source / "train")
    _write_split(source / "test")

    output = tmp_path / "subset"
    info = subset_compiled_dataset(source, output, selected_tasks=["b"])

    assert info["splits"]["train"] == {
        "examples": 2,
        "puzzles": 2,
        "groups": 1,
        "tasks": 1,
        "ordered_group_tasks": ["b"],
    }
    assert np.load(output / "train" / "all__inputs.npy")[:, 0].tolist() == [4, 5]
    assert np.load(
        output / "train" / "all__puzzle_identifiers.npy"
    ).tolist() == [3, 4]
    assert np.load(output / "train" / "all__puzzle_indices.npy").tolist() == [0, 1, 2]
    assert np.load(output / "train" / "all__group_indices.npy").tolist() == [0, 2]
    manifest = json.loads(
        (output / "easy_suite_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["selected_task_ids"] == ["b"]
    assert manifest["task_count"] == 1
    assert manifest["support_pairs"] == 3
