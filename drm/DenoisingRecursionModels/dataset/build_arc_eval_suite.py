#!/usr/bin/env python3
"""Build a combined DRM support/query dataset for checkpoint evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_pair(challenges: dict[str, Any], solutions: dict[str, Any], label: str) -> None:
    if set(challenges) != set(solutions):
        missing_solutions = sorted(set(challenges) - set(solutions))
        missing_challenges = sorted(set(solutions) - set(challenges))
        raise ValueError(
            f"{label} challenge/solution IDs differ; "
            f"missing_solutions={missing_solutions[:5]} "
            f"missing_challenges={missing_challenges[:5]}"
        )
    for task_id, challenge in challenges.items():
        if len(challenge.get("test", [])) != len(solutions[task_id]):
            raise ValueError(f"{label}:{task_id} has a query/solution count mismatch")


def _prefix_tasks(payload: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}::{task_id}": value for task_id, value in payload.items()}


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arc2-challenges", type=Path, required=True)
    parser.add_argument("--arc2-solutions", type=Path, required=True)
    parser.add_argument(
        "--arc2-group-name",
        default="arc2_holdout30",
        choices=("arc2_holdout30", "arc2_full120"),
        help=(
            "Stable task-group prefix used in evaluator metrics. Use "
            "arc2_full120 for the complete official ARC-AGI-2 evaluation set."
        ),
    )
    parser.add_argument("--arc15-challenges", type=Path)
    parser.add_argument("--arc15-solutions", type=Path)
    parser.add_argument(
        "--arc15-group-name",
        default="arc15_hard100",
        choices=("arc15_hard20", "arc15_hard100"),
        help="Stable ARC-1.5 task-group prefix used in evaluator metrics.",
    )
    parser.add_argument(
        "--arc15-task-limit",
        type=_nonnegative_int,
        default=0,
        help=(
            "Deterministically retain the first N ARC-1.5 task IDs in the "
            "checksummed source order; zero retains the complete supplied source. This is a "
            "label-independent way to construct a fixed inexpensive dev set."
        ),
    )
    parser.add_argument(
        "--arc2-only",
        action="store_true",
        help="Build only the ARC-AGI-2 holdout group and omit ARC-1.5.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument(
        "--num-aug",
        type=_nonnegative_int,
        default=1000,
        help=(
            "Number of offline D4/color augmentation variants per task. "
            "The full DRM/TRM protocol uses 1000; pass 0 for the short "
            "online-support-only checkpoint evaluation."
        ),
    )
    parser.add_argument(
        "--color-permutation-mode",
        choices=("black_fixed_random", "full_palette_balanced"),
        default="black_fixed_random",
        help=(
            "Color-view schedule. full_palette_balanced permutes black and "
            "cycles all ten colors so complete ten-view blocks have exactly "
            "10%% destination-token exposure per source color."
        ),
    )
    return parser.parse_args(argv)


def main() -> int:
    args = _parse_args()
    if not args.arc2_only and (
        (args.arc15_group_name == "arc15_hard20" and args.arc15_task_limit != 20)
        or (args.arc15_group_name == "arc15_hard100" and args.arc15_task_limit != 0)
    ):
        raise ValueError(
            "ARC-1.5 metric group and deterministic task limit must agree: "
            "hard20 requires 20 and hard100 requires the complete source"
        )
    if not args.arc2_only and (
        args.arc15_challenges is None or args.arc15_solutions is None
    ):
        raise ValueError(
            "--arc15-challenges and --arc15-solutions are required unless "
            "--arc2-only is set"
        )
    source_paths = {
        "arc2_challenges": args.arc2_challenges.resolve(),
        "arc2_solutions": args.arc2_solutions.resolve(),
    }
    if not args.arc2_only:
        source_paths.update(
            {
                "arc15_challenges": args.arc15_challenges.resolve(),
                "arc15_solutions": args.arc15_solutions.resolve(),
            }
        )
    arc2_challenges = _read_json(source_paths["arc2_challenges"])
    arc2_solutions = _read_json(source_paths["arc2_solutions"])
    arc2_group_name = args.arc2_group_name
    _validate_pair(arc2_challenges, arc2_solutions, arc2_group_name)
    arc15_challenges: dict[str, Any] = {}
    arc15_solutions: dict[str, Any] = {}
    if not args.arc2_only:
        arc15_challenges = _read_json(source_paths["arc15_challenges"])
        arc15_solutions = _read_json(source_paths["arc15_solutions"])
        _validate_pair(arc15_challenges, arc15_solutions, args.arc15_group_name)
        if args.arc15_task_limit:
            selected_ids = list(arc15_challenges)[: args.arc15_task_limit]
            if len(selected_ids) != args.arc15_task_limit:
                raise ValueError(
                    "ARC-1.5 task limit exceeds the number of supplied tasks"
                )
            arc15_challenges = {
                task_id: arc15_challenges[task_id] for task_id in selected_ids
            }
            arc15_solutions = {
                task_id: arc15_solutions[task_id] for task_id in selected_ids
            }

    combined_challenges = {
        **_prefix_tasks(arc2_challenges, arc2_group_name),
        **_prefix_tasks(arc15_challenges, args.arc15_group_name),
    }
    combined_solutions = {
        **_prefix_tasks(arc2_solutions, arc2_group_name),
        **_prefix_tasks(arc15_solutions, args.arc15_group_name),
    }

    output_dir = args.output_dir.resolve()
    staging_dir = output_dir / "source"
    staging_dir.mkdir(parents=True, exist_ok=True)
    prefix = staging_dir / "arc_eval_suite"
    challenges_path = Path(f"{prefix}_evaluation_challenges.json")
    solutions_path = Path(f"{prefix}_evaluation_solutions.json")
    challenges_path.write_text(json.dumps(combined_challenges) + "\n", encoding="utf-8")
    solutions_path.write_text(json.dumps(combined_solutions) + "\n", encoding="utf-8")

    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(prefix),
            output_dir=str(output_dir),
            subsets=["evaluation"],
            test_set_name="evaluation",
            seed=args.seed,
            num_aug=args.num_aug,
            augmentation_rng_mode="per_puzzle_v1",
            color_permutation_mode=args.color_permutation_mode,
        )
    )

    task_groups = {
        arc2_group_name: {
            "tasks": len(arc2_challenges),
            "support_pairs": sum(len(task["train"]) for task in arc2_challenges.values()),
            "query_outputs": sum(len(task["test"]) for task in arc2_challenges.values()),
        },
    }
    if not args.arc2_only:
        task_groups[args.arc15_group_name] = {
            "tasks": len(arc15_challenges),
            "support_pairs": sum(len(task["train"]) for task in arc15_challenges.values()),
            "query_outputs": sum(len(task["test"]) for task in arc15_challenges.values()),
        }

    manifest = {
        "version": (
            "drm-arc2-checkpoint-eval-suite-v1"
            if args.arc2_only
            else "drm-arc-checkpoint-eval-suite-v1"
        ),
        "seed": args.seed,
        "num_aug": args.num_aug,
        "augmentation_rng_mode": "per_puzzle_v1",
        "color_permutation_mode": args.color_permutation_mode,
        "arc2_group_name": arc2_group_name,
        "arc15_group_name": None if args.arc2_only else args.arc15_group_name,
        "arc15_selection": (
            None
            if args.arc2_only
            else {
                "rule": "checksummed_source_order_prefix",
                "task_limit": args.arc15_task_limit,
                "selected_task_ids": list(arc15_challenges),
            }
        ),
        "task_groups": task_groups,
        "sources": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in source_paths.items()
        },
    }
    (output_dir / "eval_suite_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["task_groups"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
