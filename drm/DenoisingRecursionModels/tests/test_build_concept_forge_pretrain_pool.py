from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.build_concept_forge_pretrain_pool import (
    _load_excluded_task_ids,
    build_pool,
)


def _pair(color: int) -> dict:
    return {"input": [[color]], "output": [[(color + 1) % 10]]}


def test_streaming_builder_excludes_queries_and_quarantine(tmp_path: Path) -> None:
    source = tmp_path / "train_safe"
    source.mkdir()
    manifest = {
        "training_safe": True,
        "generation_parameters": {"train_count": 4, "test_count": 1},
        "quality": {"task_count": 2, "concept_count": 3},
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    tasks = [
        {"task_id": f"task-{index}", "task": {"train": [_pair(i) for i in range(4)], "test": [_pair(8)]}}
        for index in range(2)
    ]
    metadata = [
        {"task_id": "task-0", "family": "family-a"},
        {"task_id": "task-1", "family": "family-b"},
    ]
    (source / "tasks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in tasks)
    )
    (source / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in metadata)
    )

    output = tmp_path / "pool"
    report = build_pool(source, output, seed=7)

    assert report["support_pair_count"] == 8
    assert report["query_pair_count_excluded"] == 2
    assert report["validation_holdout_task_count"] == 0
    assert report["quarantine_included"] is False
    dataset = json.loads((output / "train" / "dataset.json").read_text())
    assert dataset["total_groups"] == 2
    assert dataset["mean_puzzle_examples"] == 4
    assert np.load(output / "train" / "all__inputs.npy").shape == (8, 900)
    assert np.load(output / "train" / "all__labels.npy").shape == (8, 900)
    assert np.load(output / "train" / "all__puzzle_indices.npy").tolist() == [0, 4, 8]
    assert np.load(output / "train" / "all__group_indices.npy").tolist() == [0, 1, 2]
    assert json.loads((output / "identifiers.json").read_text()) == [
        "<blank>",
        "forge::task-0",
        "forge::task-1",
    ]


def test_streaming_builder_excludes_complete_validation_tasks(tmp_path: Path) -> None:
    source = tmp_path / "train_safe"
    source.mkdir()
    manifest = {
        "training_safe": True,
        "generation_parameters": {"train_count": 4, "test_count": 1},
        "quality": {"task_count": 3, "concept_count": 2},
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    tasks = [
        {
            "task_id": f"task-{index}",
            "task": {
                "train": [_pair(index) for _ in range(4)],
                "test": [_pair(8)],
            },
        }
        for index in range(3)
    ]
    metadata = [
        {"task_id": f"task-{index}", "family": f"family-{index}"}
        for index in range(3)
    ]
    (source / "tasks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in tasks)
    )
    (source / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in metadata)
    )
    exclusions = tmp_path / "test_puzzles.json"
    exclusions.write_text(json.dumps({"forge::task-1": {}}))

    output = tmp_path / "pool"
    report = build_pool(
        source,
        output,
        seed=11,
        exclude_task_ids=_load_excluded_task_ids(exclusions),
    )

    assert report["source_task_count"] == 3
    assert report["task_count"] == 2
    assert report["support_pair_count"] == 8
    assert report["validation_holdout_task_count"] == 1
    assert report["validation_holdout_task_ids_sha256"] is not None
    assert np.load(output / "train" / "all__inputs.npy").shape == (8, 900)
    assert json.loads((output / "identifiers.json").read_text()) == [
        "<blank>",
        "forge::task-0",
        "forge::task-2",
    ]
