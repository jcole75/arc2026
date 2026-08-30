#!/usr/bin/env python3
"""Materialize the registered deterministic-compiler terminal cohorts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
DEFAULT_MANIFEST = (
    MODEL_ROOT
    / "results"
    / "deterministic_support_program_compiler_20260810_v2"
    / "manifest.json"
)
CHALLENGES = REPO_ROOT / "data" / "arc-agi-1_training_challenges.json"
SOLUTIONS = REPO_ROOT / "data" / "arc-agi-1_training_solutions.json"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build_one(
    *,
    split: str,
    task_items: list[dict],
    challenges: dict,
    solutions: dict,
    output_dir: Path,
    seed: int,
    num_aug: int,
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"compiler terminal cohort already exists: {output_dir}")
    task_ids = [item["task_id"] for item in task_items]
    selected_challenges = {task_id: challenges[task_id] for task_id in task_ids}
    selected_solutions = {task_id: solutions[task_id] for task_id in task_ids}
    prefix = f"compiler_{split}"
    source = output_dir / "source"
    source.mkdir(parents=True)
    (source / "selected_arc1_training_challenges.json").write_text(
        json.dumps(selected_challenges, sort_keys=True) + "\n", encoding="utf-8"
    )
    (source / "selected_arc1_training_solutions.json").write_text(
        json.dumps(selected_solutions, sort_keys=True) + "\n", encoding="utf-8"
    )
    converted_prefix = source / "compiler_terminal"
    Path(f"{converted_prefix}_evaluation_challenges.json").write_text(
        json.dumps(
            {f"{prefix}::{task_id}": task for task_id, task in selected_challenges.items()},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    Path(f"{converted_prefix}_evaluation_solutions.json").write_text(
        json.dumps(
            {f"{prefix}::{task_id}": value for task_id, value in selected_solutions.items()},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(converted_prefix),
            output_dir=str(output_dir),
            subsets=["evaluation"],
            test_set_name="evaluation",
            seed=seed,
            num_aug=num_aug,
        )
    )
    manifest = {
        "version": 1,
        "cohort": f"deterministic_compiler_terminal_{split}",
        "selection_is_query_solution_blind": True,
        "selection_features": [
            "training-demonstration input/output grids",
            "registered deterministic compiler family signature",
        ],
        "selection_excludes": ["query output grids", "model outcomes"],
        "selected_task_ids": task_ids,
        "task_families": {item["task_id"]: item["family"] for item in task_items},
        "seed": seed,
        "num_aug": num_aug,
        "cohort_prefix": prefix,
        "compiler_recovery_manifest": {
            "path": str(DEFAULT_MANIFEST.resolve()),
            "sha256": _sha256(DEFAULT_MANIFEST),
        },
        "sources": {
            "challenges": {"path": str(CHALLENGES.resolve()), "sha256": _sha256(CHALLENGES)},
            "solutions": {
                "path": str(SOLUTIONS.resolve()),
                "sha256": _sha256(SOLUTIONS),
                "used_for_selection": False,
            },
        },
    }
    (output_dir / "easy_suite_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compiler-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--train-output",
        type=Path,
        default=MODEL_ROOT / "data" / "deterministic_compiler_train28_aug4",
    )
    parser.add_argument(
        "--validation-output",
        type=Path,
        default=MODEL_ROOT / "data" / "deterministic_compiler_validation16_aug4",
    )
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--num-aug", type=int, default=4)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("compiler terminal cohort construction requires --authorized")
    if args.seed != 20260810 or args.num_aug != 4:
        raise SystemExit("cohort arguments differ from the frozen registration")
    manifest = _read(args.compiler_manifest.resolve())
    tasks = manifest["eligible_tasks"]
    train_items = [item for item in tasks if item["split"] == "train"]
    validation_items = [item for item in tasks if item["split"] == "validation"]
    if len(train_items) != 28 or len(validation_items) != 16:
        raise SystemExit("compiler manifest does not contain the registered 28/16 split")
    train_families = {item["family"] for item in train_items}
    validation_families = {item["family"] for item in validation_items}
    if len(train_families) != 6 or len(validation_families) != 3:
        raise SystemExit("compiler manifest does not contain the registered 6/3 families")
    if train_families & validation_families:
        raise SystemExit("compiler manifest has train/validation family overlap")
    challenges, solutions = _read(CHALLENGES), _read(SOLUTIONS)
    _build_one(
        split="train",
        task_items=train_items,
        challenges=challenges,
        solutions=solutions,
        output_dir=args.train_output.resolve(),
        seed=args.seed,
        num_aug=args.num_aug,
    )
    _build_one(
        split="validation",
        task_items=validation_items,
        challenges=challenges,
        solutions=solutions,
        output_dir=args.validation_output.resolve(),
        seed=args.seed,
        num_aug=args.num_aug,
    )
    print(
        json.dumps(
            {
                "train_output": str(args.train_output.resolve()),
                "train_tasks": len(train_items),
                "train_families": len(train_families),
                "validation_output": str(args.validation_output.resolve()),
                "validation_tasks": len(validation_items),
                "validation_families": len(validation_families),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
