#!/usr/bin/env python3
"""Build native CodeT5 prompt/target rows from an existing DRM ARC subset.

The DRM identifier manifest is the augmentation contract: every canonical or
D4/color-augmented puzzle listed there is materialized as one legacy CodeT5
seq2seq example.  No tokenizer conversion is performed; tokenization remains
the responsibility of the original CodeT5 tokenizer at training time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drm.DenoisingRecursionModels.dataset.common import dihedral_transform
from src.modules.grid_utils import grid_to_string, makeprompt, output_prefix


def _load_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_aug_spec(identifier: str) -> tuple[str, int, np.ndarray]:
    separator = "|||"
    if separator not in identifier:
        return identifier, 0, np.arange(10, dtype=np.uint8)
    parts = identifier.split(separator)
    if len(parts) < 3 or not parts[-2].startswith("t"):
        raise ValueError(f"Invalid DRM ARC augmentation identifier: {identifier!r}")
    transform_id = int(parts[-2][1:])
    encoded_mapping = parts[-1]
    if not 0 <= transform_id < 8:
        raise ValueError(f"ARC transform id must be in [0, 7], got {transform_id}")
    if len(encoded_mapping) != 10 or not encoded_mapping.isdigit():
        raise ValueError(f"Invalid ARC color mapping: {encoded_mapping!r}")
    mapping = np.fromiter((int(value) for value in encoded_mapping), dtype=np.uint8)
    if set(mapping.tolist()) != set(range(10)):
        raise ValueError("ARC color mapping must be a permutation of 0..9")
    return separator.join(parts[:-2]), transform_id, mapping


def _transform_grid(grid: Any, transform_id: int, mapping: np.ndarray) -> list[list[int]]:
    array = np.asarray(grid, dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError(f"ARC grid must be rank two, got shape={array.shape}")
    return dihedral_transform(mapping[array], transform_id).astype(int).tolist()


def _transform_task(task: dict[str, Any], transform_id: int, mapping: np.ndarray) -> dict[str, Any]:
    transformed: dict[str, Any] = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []):
            row = {"input": _transform_grid(example["input"], transform_id, mapping)}
            if "output" in example:
                row["output"] = _transform_grid(example["output"], transform_id, mapping)
            transformed[split].append(row)
    return transformed


def _legacy_row(
    *,
    task_key: str,
    source_identifier: str,
    task: dict[str, Any],
    output: list[list[int]],
    is_canonical: bool,
) -> dict[str, Any]:
    prompt_task = {
        "train": task["train"],
        "test": [{"input": task["test"][0]["input"]}],
    }
    prompt = f"{makeprompt(prompt_task, style='legacy').rstrip()} "
    target = f" {output_prefix(output)}{grid_to_string(output)}."
    return {
        "prompt": prompt,
        "correct_answer": target,
        "task_key": task_key,
        "source_identifier": source_identifier,
        "augmentation": source_identifier.split("|||", 1)[1] if "|||" in source_identifier else "canonical",
        "is_canonical": is_canonical,
    }


def build_dataset(
    *,
    challenges_path: Path,
    solutions_path: Path,
    identifiers_path: Path,
) -> tuple[DatasetDict, dict[str, Any]]:
    challenges = _load_object(challenges_path)
    solutions = _load_object(solutions_path)
    identifiers = json.loads(identifiers_path.read_text(encoding="utf-8"))
    if not isinstance(identifiers, list):
        raise ValueError("DRM identifiers must be a JSON list")

    rows: list[dict[str, Any]] = []
    canonical_rows: list[dict[str, Any]] = []
    for identifier in identifiers:
        if identifier == "<blank>":
            continue
        source_name, transform_id, mapping = _parse_aug_spec(str(identifier))
        task_key = source_name.split("::", 1)[-1]
        if task_key not in challenges:
            raise KeyError(f"DRM identifier references unknown ARC task: {identifier}")
        task = challenges[task_key]
        task_solutions = solutions.get(task_key)
        if not isinstance(task_solutions, list) or len(task_solutions) != len(task.get("test", [])):
            raise ValueError(f"Missing or mismatched solutions for ARC task {task_key}")
        if len(task_solutions) != 1:
            raise ValueError(f"This controlled subset builder expects one query per task: {task_key}")

        task_with_output = json.loads(json.dumps(task))
        task_with_output["test"][0]["output"] = task_solutions[0]
        transformed = _transform_task(task_with_output, transform_id, mapping)
        canonical = "|||" not in str(identifier)
        row = _legacy_row(
            task_key=task_key,
            source_identifier=str(identifier),
            task=transformed,
            output=transformed["test"][0]["output"],
            is_canonical=canonical,
        )
        rows.append(row)
        if canonical:
            canonical_rows.append(row)

    if not rows:
        raise ValueError("No CodeT5 rows were materialized")
    expected_tasks = set(challenges)
    canonical_tasks = {row["task_key"] for row in canonical_rows}
    if canonical_tasks != expected_tasks:
        missing = sorted(expected_tasks - canonical_tasks)
        extra = sorted(canonical_tasks - expected_tasks)
        raise ValueError(f"Canonical identifier coverage mismatch: missing={missing} extra={extra}")

    dataset = DatasetDict(
        {
            "train": Dataset.from_list(rows),
            "test": Dataset.from_list(canonical_rows),
        }
    )
    manifest = {
        "format_version": 1,
        "status": "pass",
        "architecture_family": "native_codet5_seq2seq",
        "tokenizer_contract": "original_codet5_input_and_output",
        "prompt_format": "legacy",
        "train_rows": len(rows),
        "eval_rows": len(canonical_rows),
        "task_count": len(expected_tasks),
        "evaluation_scope": "canonical_views_of_training_subset",
        "target_tuned": True,
        "challenges": str(challenges_path.resolve()),
        "solutions": str(solutions_path.resolve()),
        "identifiers": str(identifiers_path.resolve()),
        "source_sha256": {
            "challenges": _sha256(challenges_path),
            "solutions": _sha256(solutions_path),
            "identifiers": _sha256(identifiers_path),
        },
    }
    return dataset, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--identifiers", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {args.output_dir}")
        shutil.rmtree(args.output_dir)
    dataset, manifest = build_dataset(
        challenges_path=args.challenges,
        solutions_path=args.solutions,
        identifiers_path=args.identifiers,
    )
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(args.output_dir))
    (args.output_dir / "codet5_arc_subset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
