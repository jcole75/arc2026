#!/usr/bin/env python3
"""Build a DRM support/query dataset from an ARC challenge-only JSON file.

Competition test files intentionally have no query solutions.  The shared ARC
converter fills those labels with a dummy grid for tensor-shape compatibility;
DRM inference never consumes that dummy target when producing predictions.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset


def _read_challenges(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        challenges = json.load(handle)
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("ARC challenge JSON must be a non-empty object")
    for task_id, task in challenges.items():
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ARC task identifiers must be non-empty strings")
        if not isinstance(task, dict):
            raise ValueError(f"ARC task {task_id!r} must be an object")
        train = task.get("train")
        test = task.get("test")
        if not isinstance(train, list) or not train:
            raise ValueError(f"ARC task {task_id!r} has no support pairs")
        if not isinstance(test, list) or not test:
            raise ValueError(f"ARC task {task_id!r} has no query inputs")
    return challenges


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_tasks(
    challenges: dict[str, Any], task_ids: Sequence[str] | None
) -> dict[str, Any]:
    """Return an insertion-order-preserving task subset."""
    if task_ids is None:
        return dict(challenges)
    requested = list(task_ids)
    if len(set(requested)) != len(requested):
        raise ValueError("task_ids contains duplicates")
    missing = [task_id for task_id in requested if task_id not in challenges]
    if missing:
        raise KeyError(f"Unknown ARC task identifiers: {missing[:5]}")
    return {task_id: challenges[task_id] for task_id in requested}


def build_submission_dataset(
    *,
    challenges_path: Path,
    output_dir: Path,
    task_ids: Sequence[str] | None = None,
    num_aug: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Materialize one DRM dataset without requiring hidden query labels."""
    if num_aug < 0:
        raise ValueError("num_aug must be non-negative")
    source_path = challenges_path.resolve()
    output_path = output_dir.resolve()
    challenges = _read_challenges(source_path)
    selected = select_tasks(challenges, task_ids)

    source_dir = output_path / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    prefix = source_dir / "arc_submission"
    staged_challenges = Path(f"{prefix}_test_challenges.json")
    staged_challenges.write_text(
        json.dumps(selected, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(prefix),
            output_dir=str(output_path),
            subsets=["test"],
            test_set_name="test",
            seed=seed,
            num_aug=num_aug,
        )
    )

    train_metadata = json.loads(
        (output_path / "train" / "dataset.json").read_text(encoding="utf-8")
    )
    test_metadata = json.loads(
        (output_path / "test" / "dataset.json").read_text(encoding="utf-8")
    )

    def total_examples(metadata: dict[str, Any]) -> int:
        return round(
            float(metadata["total_puzzles"])
            * float(metadata["mean_puzzle_examples"])
        )

    manifest = {
        "format_version": 1,
        "kind": "drm-arc-challenge-only",
        "source": str(source_path),
        "source_sha256": _sha256(source_path),
        "seed": seed,
        "num_aug": num_aug,
        "task_ids": list(selected),
        "task_count": len(selected),
        "support_pair_count": sum(len(task["train"]) for task in selected.values()),
        "query_count": sum(len(task["test"]) for task in selected.values()),
        # ``num_aug`` is a requested reservoir size. Symmetric tasks can
        # exhaust the converter's unique D4/color combinations early, so the
        # realized counts below are the authoritative compute totals.
        "requested_augmentations_per_parent": num_aug,
        "realized_parent_views": int(train_metadata["total_puzzles"]),
        "realized_support_view_examples": total_examples(train_metadata),
        "realized_query_view_examples": total_examples(test_metadata),
        "query_labels_available": False,
    }
    (output_path / "submission_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--task-id",
        action="append",
        dest="task_ids",
        help="Task ID to include. Repeat to build a subset; omit for all tasks.",
    )
    parser.add_argument("--num-aug", type=_nonnegative_int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = build_submission_dataset(
        challenges_path=args.challenges,
        output_dir=args.output_dir,
        task_ids=args.task_ids,
        num_aug=args.num_aug,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
