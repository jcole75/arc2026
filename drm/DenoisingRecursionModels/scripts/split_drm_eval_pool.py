#!/usr/bin/env python3
"""Deterministically split a built DRM ARC evaluation pool by whole task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def task_order(identifier: str, seed: int) -> bytes:
    return hashlib.sha256(f"drm-eval-split-v1\0{seed}\0{identifier}".encode()).digest()


def subset_split(
    source: Path,
    target: Path,
    chosen_ids: list[int],
    identifier_remap: dict[int, int],
) -> None:
    target.mkdir(parents=True)
    metadata = json.loads((source / "dataset.json").read_text())
    puzzle_ids = np.load(source / "all__puzzle_identifiers.npy")
    puzzle_offsets = np.load(source / "all__puzzle_indices.npy")
    positions = {int(identifier): index for index, identifier in enumerate(puzzle_ids)}
    if len(positions) != len(puzzle_ids):
        raise ValueError(f"duplicate puzzle identifier in {source}")
    missing = sorted(set(chosen_ids).difference(positions))
    if missing:
        raise ValueError(f"missing identifiers in {source}: {missing}")

    inputs = np.load(source / "all__inputs.npy", mmap_mode="r")
    labels = np.load(source / "all__labels.npy", mmap_mode="r")
    input_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    new_offsets = [0]
    for identifier in chosen_ids:
        index = positions[identifier]
        start, end = map(int, puzzle_offsets[index : index + 2])
        input_parts.append(np.asarray(inputs[start:end]))
        label_parts.append(np.asarray(labels[start:end]))
        new_offsets.append(new_offsets[-1] + end - start)
    output_inputs = np.concatenate(input_parts)
    output_labels = np.concatenate(label_parts)
    np.save(target / "all__inputs.npy", output_inputs)
    np.save(target / "all__labels.npy", output_labels)
    np.save(
        target / "all__puzzle_identifiers.npy",
        np.asarray([identifier_remap[value] for value in chosen_ids], dtype=np.int32),
    )
    np.save(target / "all__puzzle_indices.npy", np.asarray(new_offsets, dtype=np.int32))
    np.save(target / "all__group_indices.npy", np.arange(len(chosen_ids) + 1, dtype=np.int32))
    metadata.update(
        {
            "total_groups": len(chosen_ids),
            "total_puzzles": len(chosen_ids),
            "mean_puzzle_examples": len(output_inputs) / len(chosen_ids),
            "num_puzzle_identifiers": len(identifier_remap) + 1,
            "blank_identifier_id": 0,
        }
    )
    (target / "dataset.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )


def materialize(source: Path, target: Path, chosen_ids: list[int], identifiers: list[str]) -> None:
    target.mkdir(parents=True)
    source_metadata = json.loads((source / "test/dataset.json").read_text())
    blank_identifier_id = int(source_metadata["blank_identifier_id"])
    if blank_identifier_id in chosen_ids:
        raise ValueError("chosen task identifiers include the blank identifier")
    identifier_remap = {
        old_identifier: new_identifier
        for new_identifier, old_identifier in enumerate(chosen_ids, start=1)
    }
    for split in ("train", "test"):
        subset_split(source / split, target / split, chosen_ids, identifier_remap)
    subset_identifiers = [identifiers[blank_identifier_id], *(
        identifiers[identifier] for identifier in chosen_ids
    )]
    (target / "identifiers.json").write_text(
        json.dumps(subset_identifiers, indent=2) + "\n"
    )
    puzzles = json.loads((source / "test_puzzles.json").read_text())
    chosen_names = [identifiers[identifier] for identifier in chosen_ids]
    if set(chosen_names).difference(puzzles):
        raise ValueError("test_puzzles.json does not cover the selected identifiers")
    (target / "test_puzzles.json").write_text(
        json.dumps({name: puzzles[name] for name in chosen_names}, indent=2) + "\n"
    )


def validate_materialized_contract(root: Path, expected_tasks: int) -> None:
    identifiers = json.loads((root / "identifiers.json").read_text())
    puzzles = json.loads((root / "test_puzzles.json").read_text())
    if len(identifiers) != expected_tasks + 1:
        raise ValueError(f"unexpected identifier count in {root}")
    if set(identifiers[1:]) != set(puzzles) or len(puzzles) != expected_tasks:
        raise ValueError(f"identifier/query contract mismatch in {root}")
    for split in ("train", "test"):
        split_root = root / split
        metadata = json.loads((split_root / "dataset.json").read_text())
        puzzle_ids = np.load(split_root / "all__puzzle_identifiers.npy")
        if metadata.get("blank_identifier_id") != 0:
            raise ValueError(f"unexpected blank identifier in {split_root}")
        if metadata.get("num_puzzle_identifiers") != len(identifiers):
            raise ValueError(f"metadata identifier count mismatch in {split_root}")
        if sorted(map(int, puzzle_ids)) != list(range(1, expected_tasks + 1)):
            raise ValueError(f"noncompact puzzle identifiers in {split_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--tune-count", type=int, default=32)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    identifiers = json.loads((source / "identifiers.json").read_text())
    task_ids = sorted(
        {int(value) for value in np.load(source / "test/all__puzzle_identifiers.npy")}
    )
    if not 0 < args.tune_count < len(task_ids):
        raise ValueError("tune-count must leave at least one final task")
    ordered = sorted(task_ids, key=lambda value: task_order(identifiers[value], args.seed))
    tune_ids = ordered[: args.tune_count]
    final_ids = ordered[args.tune_count :]
    staging = output.with_name(f"{output.name}.tmp-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        materialize(source, staging / "lr_tune32", tune_ids, identifiers)
        materialize(source, staging / "final_holdout32", final_ids, identifiers)
        source_files = sorted(
            path for path in source.rglob("*") if path.is_file() and "source" not in path.parts
        )
        manifest = {
            "format_version": 1,
            "protocol": "whole-task deterministic SHA256 split",
            "seed": args.seed,
            "source": str(source),
            "source_file_sha256": {
                str(path.relative_to(source)): sha256(path) for path in source_files
            },
            "lr_tune": {
                "path": str(output / "lr_tune32"),
                "count": len(tune_ids),
                "identifiers": [identifiers[value] for value in tune_ids],
            },
            "final_holdout": {
                "path": str(output / "final_holdout32"),
                "count": len(final_ids),
                "identifiers": [identifiers[value] for value in final_ids],
            },
            "task_overlap": 0,
        }
        (staging / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
