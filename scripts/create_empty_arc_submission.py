#!/usr/bin/env python3
"""Create a deterministic all-placeholder ARC submission for a challenge file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    challenges = json.loads(args.challenges.read_text())
    if not isinstance(challenges, dict) or not challenges:
        raise SystemExit("challenges must be a non-empty JSON object")
    submission = {
        str(task_id): [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in (task.get("test") or [])
        ]
        for task_id, task in challenges.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(submission, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
