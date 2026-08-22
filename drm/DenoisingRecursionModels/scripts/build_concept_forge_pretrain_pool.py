#!/usr/bin/env python3
"""Stream the train-safe ARC Concept Forge JSONL into a DRM pretrain pool.

This builder intentionally reads only ``train_safe`` artifacts.  Each Forge
task becomes one DRM family containing its four demonstration pairs; the held
out query pair is not added to pretraining.  Arrays are written as memmaps so
the 671k-task release never has to be loaded into memory as one JSON object.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.build_arc_dataset import (  # noqa: E402
    ARCMaxGridSize,
    arc_grid_to_np,
    np_grid_to_seq_translational_augment,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument(
        "--exclude-task-ids",
        type=Path,
        help=(
            "JSON list or test_puzzles-style object whose task ids are held "
            "out completely from pretraining"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _serialization_rng(seed: int, task_id: str) -> np.random.RandomState:
    material = f"arc-serialization-v1\0{seed}\0train\0forge::{task_id}"
    task_seed = int.from_bytes(hashlib.sha256(material.encode()).digest()[:4], "big")
    return np.random.RandomState(task_seed)


def _validate_pair(pair: Any, *, task_id: str, pair_index: int) -> None:
    if not isinstance(pair, dict) or set(("input", "output")).difference(pair):
        raise ValueError(f"{task_id}: train pair {pair_index} lacks input/output")


def _write_json_list_item(handle, value: str, *, first: bool) -> None:
    if not first:
        handle.write(",")
    json.dump(value, handle, separators=(",", ":"))


def _load_excluded_task_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        values = payload.keys()
    elif isinstance(payload, list):
        values = payload
    else:
        raise TypeError("excluded-task file must contain a JSON list or object")
    excluded = {
        str(value).removeprefix("forge::")
        for value in values
    }
    if not excluded or "" in excluded:
        raise ValueError("excluded-task file contains no valid task ids")
    return excluded


def _task_id_set_sha256(task_ids: set[str]) -> str | None:
    if not task_ids:
        return None
    digest = hashlib.sha256()
    for task_id in sorted(task_ids):
        digest.update(task_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_pool(
    forge_root: Path,
    output_root: Path,
    *,
    seed: int,
    exclude_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    source = forge_root.resolve()
    manifest_path = source / "manifest.json"
    tasks_path = source / "tasks.jsonl"
    metadata_path = source / "metadata.jsonl"
    for path in (manifest_path, tasks_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("training_safe") is not True:
        raise ValueError("Concept Forge source is not marked training_safe")
    parameters = source_manifest.get("generation_parameters", {})
    task_count = int(source_manifest.get("quality", {}).get("task_count", -1))
    train_count = int(parameters.get("train_count", -1))
    test_count = int(parameters.get("test_count", -1))
    if task_count <= 0 or train_count <= 0 or test_count <= 0:
        raise ValueError("Concept Forge manifest lacks positive task/train/test counts")
    if "quarantine" in str(source).lower():
        raise ValueError("refusing to build a pretrain pool from a quarantine path")

    excluded = set(exclude_task_ids or ())
    if len(excluded) >= task_count:
        raise ValueError("excluded task set would empty the training pool")
    retained_task_count = task_count - len(excluded)
    partial = output_root.with_name(f"{output_root.name}.partial-{os.getpid()}")
    partial.mkdir(parents=True)
    train_root = partial / "train"
    train_root.mkdir()
    total_examples = retained_task_count * train_count
    seq_len = ARCMaxGridSize * ARCMaxGridSize
    inputs = np.lib.format.open_memmap(
        train_root / "all__inputs.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(total_examples, seq_len),
    )
    labels = np.lib.format.open_memmap(
        train_root / "all__labels.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(total_examples, seq_len),
    )
    puzzle_identifiers = np.lib.format.open_memmap(
        train_root / "all__puzzle_identifiers.npy",
        mode="w+",
        dtype=np.int32,
        shape=(retained_task_count,),
    )
    puzzle_indices = np.lib.format.open_memmap(
        train_root / "all__puzzle_indices.npy",
        mode="w+",
        dtype=np.int32,
        shape=(retained_task_count + 1,),
    )
    group_indices = np.lib.format.open_memmap(
        train_root / "all__group_indices.npy",
        mode="w+",
        dtype=np.int32,
        shape=(retained_task_count + 1,),
    )
    puzzle_indices[:] = (
        np.arange(retained_task_count + 1, dtype=np.int64) * train_count
    )
    group_indices[:] = np.arange(retained_task_count + 1, dtype=np.int32)
    puzzle_identifiers[:] = np.arange(
        1, retained_task_count + 1, dtype=np.int32
    )

    family_counts: dict[str, int] = {}
    identifiers_path = partial / "identifiers.json"
    with (
        tasks_path.open(encoding="utf-8") as task_handle,
        metadata_path.open(encoding="utf-8") as metadata_handle,
        identifiers_path.open("w", encoding="utf-8") as identifier_handle,
    ):
        identifier_handle.write("[")
        _write_json_list_item(identifier_handle, "<blank>", first=True)
        source_observed = 0
        observed = 0
        excluded_observed: set[str] = set()
        for task_line, metadata_line in zip(task_handle, metadata_handle, strict=True):
            if source_observed >= task_count:
                raise ValueError("Concept Forge contains more tasks than its manifest")
            task_row = json.loads(task_line)
            metadata_row = json.loads(metadata_line)
            task_id = str(task_row.get("task_id", ""))
            if not task_id or metadata_row.get("task_id") != task_id:
                raise ValueError(f"task/metadata mismatch at row {source_observed}")
            source_observed += 1
            if task_id in excluded:
                excluded_observed.add(task_id)
                continue
            task = task_row.get("task")
            if not isinstance(task, dict):
                raise ValueError(f"{task_id}: missing task object")
            train_pairs = task.get("train")
            test_pairs = task.get("test")
            if not isinstance(train_pairs, list) or len(train_pairs) != train_count:
                raise ValueError(f"{task_id}: unexpected train-pair count")
            if not isinstance(test_pairs, list) or len(test_pairs) != test_count:
                raise ValueError(f"{task_id}: unexpected test-pair count")

            rng = _serialization_rng(seed, task_id)
            no_translation = int(rng.randint(0, train_count))
            offset = observed * train_count
            for pair_index, pair in enumerate(train_pairs):
                _validate_pair(pair, task_id=task_id, pair_index=pair_index)
                inp = arc_grid_to_np(pair["input"])
                out = arc_grid_to_np(pair["output"])
                encoded_input, encoded_label = np_grid_to_seq_translational_augment(
                    inp,
                    out,
                    do_translation=pair_index != no_translation,
                    rng=rng,
                )
                inputs[offset + pair_index] = encoded_input
                labels[offset + pair_index] = encoded_label

            family = str(metadata_row.get("family", ""))
            if not family:
                raise ValueError(f"{task_id}: missing family metadata")
            family_counts[family] = family_counts.get(family, 0) + 1
            _write_json_list_item(
                identifier_handle, f"forge::{task_id}", first=False
            )
            observed += 1
        identifier_handle.write("]\n")
    if source_observed != task_count:
        raise ValueError(
            f"Concept Forge task count mismatch: {source_observed} != {task_count}"
        )
    missing_exclusions = sorted(excluded.difference(excluded_observed))
    if missing_exclusions:
        raise ValueError(
            f"excluded task ids absent from Concept Forge: {missing_exclusions[:3]}"
        )
    if observed != retained_task_count:
        raise AssertionError(f"retained task mismatch: {observed} != {retained_task_count}")

    for array in (inputs, labels, puzzle_identifiers, puzzle_indices, group_indices):
        array.flush()
    del inputs, labels, puzzle_identifiers, puzzle_indices, group_indices

    dataset = {
        "pad_id": 0,
        "ignore_label_id": 0,
        "blank_identifier_id": 0,
        "vocab_size": 13,
        "seq_len": seq_len,
        "mask_token_id": 12,
        "num_puzzle_identifiers": retained_task_count + 1,
        "total_groups": retained_task_count,
        "mean_puzzle_examples": float(train_count),
        "total_puzzles": retained_task_count,
        "sets": ["all"],
    }
    (train_root / "dataset.json").write_text(
        json.dumps(dataset, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (partial / "test_puzzles.json").write_text("{}\n", encoding="utf-8")
    source_files = {
        name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in (
            ("manifest.json", manifest_path),
            ("tasks.jsonl", tasks_path),
            ("metadata.jsonl", metadata_path),
        )
    }
    pool_manifest = {
        "format_version": 1,
        "kind": "drm-pretrain-pool",
        "source": "arc-concept-forge/train_safe",
        "training_safe": True,
        "quarantine_included": False,
        "source_task_count": task_count,
        "task_count": retained_task_count,
        "support_pair_count": total_examples,
        "query_pair_count_excluded": task_count * test_count,
        "validation_holdout_task_count": len(excluded),
        "validation_holdout_task_ids_sha256": _task_id_set_sha256(excluded),
        "family_count": len(family_counts),
        "concept_count": int(source_manifest.get("quality", {}).get("concept_count", -1)),
        "seed": seed,
        "static_serialization": "per_puzzle_v1",
        "dynamic_online_augmentation_expected": True,
        "source_files": source_files,
    }
    (partial / "mixture_manifest.json").write_text(
        json.dumps(pool_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(partial, output_root)
    return pool_manifest


def main() -> int:
    args = _args()
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(output_root)
        shutil.rmtree(output_root)
    manifest = build_pool(
        args.forge_root.resolve(),
        output_root,
        seed=args.seed,
        exclude_task_ids=_load_excluded_task_ids(args.exclude_task_ids),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
