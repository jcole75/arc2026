#!/usr/bin/env python3
"""Build a support-reconstruction probe suite without ARC query labels.

Each official training pair remains in the train split and is also copied into
the test split as a labeled support probe.  The resulting dataset is intended
only for evaluating an already adapted checkpoint; running additional TTT on
it would make the reconstruction score trivially in-sample.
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


def make_support_probe(
    challenges: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, list[list[list[int]]]]]:
    probe_challenges = {}
    probe_solutions = {}
    for task_name, task in challenges.items():
        support = task.get("train")
        if not isinstance(support, list) or not support:
            raise ValueError(f"ARC task has no support pairs: {task_name}")
        train_rows = []
        test_rows = []
        solutions = []
        for row_index, row in enumerate(support):
            if not isinstance(row, dict) or "input" not in row or "output" not in row:
                raise ValueError(
                    f"invalid support pair: task={task_name} row={row_index}"
                )
            input_grid = copy.deepcopy(row["input"])
            output_grid = copy.deepcopy(row["output"])
            train_rows.append({"input": input_grid, "output": output_grid})
            test_rows.append({"input": copy.deepcopy(input_grid)})
            solutions.append(copy.deepcopy(output_grid))
        probe_challenges[str(task_name)] = {
            "train": train_rows,
            "test": test_rows,
        }
        probe_solutions[str(task_name)] = solutions
    return probe_challenges, probe_solutions


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--num-aug", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.num_aug < 0:
        raise ValueError("num-aug must be non-negative")
    source = args.source_challenges.resolve()
    challenges = _load(source)
    probe_challenges, probe_solutions = make_support_probe(challenges)

    output_dir = args.output_dir.resolve()
    staging = output_dir / "source"
    staging.mkdir(parents=True, exist_ok=True)
    prefix = staging / "arc_support_probe"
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
    for task_name, task in probe_challenges.items():
        group = task_name.split("::", 1)[0]
        row = group_counts.setdefault(group, {"tasks": 0, "support_outputs": 0})
        row["tasks"] += 1
        row["support_outputs"] += len(task["test"])
    manifest = {
        "format_version": 1,
        "status": "pass",
        "purpose": "post_adaptation_support_reconstruction_probe",
        "contains_query_labels": False,
        "contains_support_labels": True,
        "additional_ttt_permitted": False,
        "seed": args.seed,
        "num_aug": args.num_aug,
        "task_count": len(probe_challenges),
        "support_output_count": sum(
            len(task["test"]) for task in probe_challenges.values()
        ),
        "task_groups": dict(sorted(group_counts.items())),
        "source_challenges": str(source),
        "source_challenges_sha256": _sha256(source),
    }
    manifest_path = output_dir / "support_probe_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
