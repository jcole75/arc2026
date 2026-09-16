#!/usr/bin/env python3
"""Create paired, label-free random task-order manifests for OpenCode runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


SCHEMA = "opencode-label-free-explicit-job-order-v1"


def build_manifests(challenges_path: Path, seed: int) -> tuple[dict, dict]:
    raw = challenges_path.read_bytes()
    challenges = json.loads(raw)
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("challenge source must be a nonempty object")
    task_ids = list(challenges)
    random.Random(seed).shuffle(task_ids)
    common = {
        "schema": SCHEMA,
        "challenges_sha256": hashlib.sha256(raw).hexdigest(),
        "order_seed": seed,
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    }
    return (
        {**common, "order_role": "random", "task_ids": task_ids},
        {**common, "order_role": "reverse_random", "task_ids": list(reversed(task_ids))},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--random-output", type=Path, required=True)
    parser.add_argument("--reverse-output", type=Path, required=True)
    args = parser.parse_args()
    random_manifest, reverse_manifest = build_manifests(args.challenges, args.seed)
    for path, payload in (
        (args.random_output, random_manifest),
        (args.reverse_output, reverse_manifest),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
