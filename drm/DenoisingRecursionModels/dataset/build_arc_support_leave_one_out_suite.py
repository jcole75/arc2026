#!/usr/bin/env python3
"""Build label-safe leave-one-support-pair-out ARC pseudoqueries.

Each official support pair becomes a one-query pseudo-task.  Its context
contains every *other* support pair from the original task, so the held output
cannot be copied from the support encoder.  Official query labels are never
read.  The resulting suite is intended for fixed post-adaptation validation;
additional TTT on it is forbidden.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("ARC challenges must be a JSON object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_support_leave_one_out_probe(
    challenges: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, list[list[list[int]]]]]:
    """Return pseudo-tasks and solutions with the held pair absent from context."""

    probe_challenges: dict[str, Any] = {}
    probe_solutions: dict[str, list[list[list[int]]]] = {}
    for task_name, task in challenges.items():
        support = task.get("train")
        if not isinstance(support, list) or len(support) < 2:
            raise ValueError(
                f"ARC task needs at least two support pairs for leave-one-out: {task_name}"
            )
        for row_index, row in enumerate(support):
            if not isinstance(row, dict) or "input" not in row or "output" not in row:
                raise ValueError(
                    f"invalid support pair: task={task_name} row={row_index}"
                )
        for held_index, held in enumerate(support):
            pseudo_name = f"{task_name}::support_loo_{held_index}"
            if pseudo_name in probe_challenges:
                raise ValueError(f"duplicate pseudo-task name: {pseudo_name}")
            context = [
                {
                    "input": copy.deepcopy(row["input"]),
                    "output": copy.deepcopy(row["output"]),
                }
                for index, row in enumerate(support)
                if index != held_index
            ]
            probe_challenges[pseudo_name] = {
                "train": context,
                "test": [{"input": copy.deepcopy(held["input"])}],
            }
            probe_solutions[pseudo_name] = [copy.deepcopy(held["output"])]
    return probe_challenges, probe_solutions


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--num-aug", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.num_aug < 0:
        raise ValueError("num-aug must be non-negative")
    source = args.source_challenges.resolve()
    challenges = _load(source)
    probe_challenges, probe_solutions = make_support_leave_one_out_probe(challenges)

    output_dir = args.output_dir.resolve()
    staging = output_dir / "source"
    staging.mkdir(parents=True, exist_ok=True)
    prefix = staging / "arc_support_leave_one_out_probe"
    challenge_path = Path(f"{prefix}_evaluation_challenges.json")
    solution_path = Path(f"{prefix}_evaluation_solutions.json")
    challenge_path.write_text(
        json.dumps(probe_challenges) + "\n", encoding="utf-8"
    )
    solution_path.write_text(json.dumps(probe_solutions) + "\n", encoding="utf-8")

    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(prefix),
            output_dir=str(output_dir),
            subsets=["evaluation"],
            test_set_name="evaluation",
            seed=args.seed,
            num_aug=args.num_aug,
        )
    )

    group_counts: dict[str, dict[str, int]] = {}
    for original_name, task in challenges.items():
        group = original_name.split("::", 1)[0]
        row = group_counts.setdefault(
            group, {"source_tasks": 0, "pseudo_tasks": 0, "support_outputs": 0}
        )
        count = len(task["train"])
        row["source_tasks"] += 1
        row["pseudo_tasks"] += count
        row["support_outputs"] += count
    manifest = {
        "format_version": 1,
        "status": "pass",
        "purpose": "post_adaptation_leave_one_support_pair_out_validation",
        "contains_query_labels": False,
        "contains_support_labels": True,
        "held_pair_excluded_from_context": True,
        "additional_ttt_permitted": False,
        "seed": args.seed,
        "num_aug": args.num_aug,
        "source_task_count": len(challenges),
        "pseudo_task_count": len(probe_challenges),
        "support_output_count": len(probe_challenges),
        "task_groups": dict(sorted(group_counts.items())),
        "source_challenges": str(source),
        "source_challenges_sha256": _sha256(source),
    }
    manifest_path = output_dir / "support_leave_one_out_probe_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
