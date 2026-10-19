#!/usr/bin/env python3
"""Build a label-safe leave-one-training-pair-out ARC code-screen panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def write_json(path: Path, value: Any) -> str:
    data = json.dumps(value, indent=2, sort_keys=True).encode() + b"\n"
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-ids", help="Optional comma-separated ordered subset")
    args = parser.parse_args()

    source_bytes = args.challenges.read_bytes()
    challenges = json.loads(source_bytes)
    if not isinstance(challenges, dict) or not challenges:
        raise SystemExit("challenges must be a nonempty JSON object")
    task_ids = (
        [item for item in args.task_ids.split(",") if item]
        if args.task_ids
        else list(challenges)
    )
    if len(task_ids) != len(set(task_ids)) or any(task_id not in challenges for task_id in task_ids):
        raise SystemExit("task IDs must be unique and present in challenges")
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    masked: dict[str, Any] = {}
    heldout: dict[str, Any] = {}
    rows = []
    for task_id in task_ids:
        task = challenges[task_id]
        train = task.get("train") or []
        if len(train) < 2:
            raise SystemExit(f"{task_id}: LOO requires at least two training pairs")
        # Full digest modulo pair count is stable across platforms and does not
        # depend on any grid values, model outcomes, or query labels.
        heldout_index = int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % len(train)
        pair = train[heldout_index]
        masked[task_id] = {
            "train": [value for index, value in enumerate(train) if index != heldout_index],
            "test": [{"input": pair["input"]}],
        }
        heldout[task_id] = [pair["output"]]
        rows.append({
            "task_id": task_id,
            "training_pair_count": len(train),
            "visible_training_pair_count": len(train) - 1,
            "holdout_training_index": heldout_index,
        })

    masked_path = args.output_dir / "masked_challenges.json"
    solution_path = args.output_dir / "heldout_training_solutions.json"
    masked_sha = write_json(masked_path, masked)
    solution_sha = write_json(solution_path, heldout)
    manifest = {
        "schema": "arc2-loo-code-screen-panel-v1",
        "role": "development calibration; heldout training labels only",
        "source_challenges": str(args.challenges.resolve()),
        "source_challenges_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "selection_rule": "int(sha256(task_id), 16) modulo training_pair_count",
        "query_test_inputs_copied": False,
        "query_test_outputs_read": False,
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "rows": rows,
        "artifacts": {
            "masked_challenges.json": masked_sha,
            "heldout_training_solutions.json": solution_sha,
        },
    }
    manifest_sha = write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "task_count": len(task_ids),
        "manifest_sha256": manifest_sha,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
