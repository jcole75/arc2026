#!/usr/bin/env python3
"""Build a label-safe DRM dataset from the exact mdlARC source snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset


SOURCE_FILES = {
    "arc1_train": Path("ARC-1/arc1_train_both.json"),
    "arc1_eval_challenges": Path("ARC-1/arc1_eval_challenges.json"),
    "arc1_eval_solutions": Path("ARC-1/arc1_eval_solutions.json"),
    "arc2_filtered": Path("ARC-2/arc2_filtered.json"),
    "concept": Path("ConceptARC/concept_all.json"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def pair_counts(tasks: dict[str, Any]) -> dict[str, int]:
    train = sum(len(task.get("train", [])) for task in tasks.values())
    test = sum(len(task.get("test", [])) for task in tasks.values())
    labeled = sum(
        "output" in pair
        for task in tasks.values()
        for split in ("train", "test")
        for pair in task.get(split, [])
    )
    return {"tasks": len(tasks), "train_pairs": train, "test_pairs": test, "labeled_pairs": labeled}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {output_dir}")

    paths = {name: source_root / relative for name, relative in SOURCE_FILES.items()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    payloads = {name: json.loads(path.read_text()) for name, path in paths.items()}

    training: dict[str, Any] = {}
    source_membership: dict[str, str] = {}
    for source_name in ("arc1_train", "arc2_filtered", "concept"):
        for task_id, task in payloads[source_name].items():
            if task_id in training:
                raise ValueError(f"duplicate training task id: {task_id}")
            if not all("output" in pair for split in ("train", "test") for pair in task.get(split, [])):
                raise ValueError(f"unlabeled training pair: {source_name}/{task_id}")
            training[task_id] = {
                "train": task.get("train", []) + task.get("test", []),
                "test": [],
            }
            source_membership[task_id] = source_name

    evaluation = payloads["arc1_eval_challenges"]
    solutions = payloads["arc1_eval_solutions"]
    if set(evaluation) != set(solutions):
        raise ValueError("ARC1 evaluation challenge/solution IDs differ")
    if set(training) & set(evaluation):
        raise ValueError("training and evaluation IDs overlap")
    for task_id, task in evaluation.items():
        if any("output" in pair for pair in task.get("test", [])):
            raise ValueError(f"held-out output already present in challenge: {task_id}")
        if len(task.get("test", [])) != len(solutions[task_id]):
            raise ValueError(f"held-out output count mismatch: {task_id}")
        if not all("output" in pair for pair in task.get("train", [])):
            raise ValueError(f"unlabeled evaluation demonstration: {task_id}")
        training[task_id] = {"train": task.get("train", []), "test": []}

    source_dir = output_dir / "source"
    train_prefix = source_dir / "mdlarc_train"
    eval_prefix = source_dir / "mdlarc_eval"
    atomic_json(Path(f"{train_prefix}_training_challenges.json"), training)
    atomic_json(Path(f"{eval_prefix}_evaluation_challenges.json"), evaluation)
    atomic_json(Path(f"{eval_prefix}_evaluation_solutions.json"), solutions)

    train_dir = output_dir / "train_dataset"
    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(train_prefix),
            output_dir=str(train_dir),
            subsets=["training"],
            test_set_name="evaluation",
            seed=args.seed,
            num_aug=0,
            augmentation_rng_mode="per_puzzle_v1",
            translate_train_serialization=False,
        )
    )
    eval_dir = output_dir / "eval_dataset"
    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(eval_prefix),
            output_dir=str(eval_dir),
            subsets=["evaluation"],
            test_set_name="evaluation",
            seed=args.seed,
            num_aug=0,
            augmentation_rng_mode="per_puzzle_v1",
            translate_train_serialization=False,
        )
    )

    expected_training_pairs = sum(
        pair_counts(payloads[name])["labeled_pairs"]
        for name in ("arc1_train", "arc2_filtered", "concept")
    ) + pair_counts(evaluation)["labeled_pairs"]
    train_metadata = json.loads((train_dir / "train/dataset.json").read_text())
    eval_train_metadata = json.loads((eval_dir / "train/dataset.json").read_text())
    test_metadata = json.loads((eval_dir / "test/dataset.json").read_text())
    if int(train_metadata["total_puzzles"]) != len(training):
        raise AssertionError("converted training task count differs from source")
    if int(round(train_metadata["mean_puzzle_examples"] * train_metadata["total_puzzles"])) != expected_training_pairs:
        raise AssertionError("converted training pair count differs from labeled source")
    if int(test_metadata["total_puzzles"]) != len(evaluation):
        raise AssertionError("converted evaluation task count differs from source")
    if int(eval_train_metadata["total_puzzles"]) != len(evaluation):
        raise AssertionError("converted evaluation support count differs from source")

    manifest = {
        "format_version": 1,
        "seed": args.seed,
        "protocol": {
            "task_embedding": False,
            "evaluation_query_outputs_used_for_training": False,
            "evaluation_demonstrations_used_for_training": True,
            "materialized_augmentations": 0,
            "serialized_translation": False,
        },
        "sources": {
            name: {
                "path": str(paths[name]),
                "sha256": sha256(paths[name]),
                **(
                    pair_counts(payloads[name])
                    if name != "arc1_eval_solutions"
                    else {"tasks": len(payloads[name])}
                ),
            }
            for name in paths
        },
        "training": {
            "tasks": len(training),
            "labeled_pairs": expected_training_pairs,
            "source_task_counts": {
                name: sum(value == name for value in source_membership.values())
                for name in ("arc1_train", "arc2_filtered", "concept")
            } | {"arc1_eval_demonstrations": len(evaluation)},
        },
        "evaluation": {
            "tasks": len(evaluation),
            "queries": sum(len(task.get("test", [])) for task in evaluation.values()),
        },
        "artifacts": {
            "train_dataset_dir": str(train_dir),
            "eval_dataset_dir": str(eval_dir),
            "train_metadata_sha256": sha256(train_dir / "train/dataset.json"),
            "eval_support_metadata_sha256": sha256(eval_dir / "train/dataset.json"),
            "test_metadata_sha256": sha256(eval_dir / "test/dataset.json"),
        },
    }
    atomic_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
