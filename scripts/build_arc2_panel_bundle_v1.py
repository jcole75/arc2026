#!/usr/bin/env python3
"""Materialize a frozen ARC panel from a manifest without exposing labels to generation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    task_ids = manifest["task_ids"]
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    if any(task_id not in challenges or task_id not in solutions for task_id in task_ids):
        raise SystemExit("manifest task missing from source")
    output = args.manifest.parent
    challenge_path = output / "challenges.json"
    solution_path = output / "solutions.json"
    atomic_json(challenge_path, {task_id: challenges[task_id] for task_id in task_ids})
    atomic_json(solution_path, {task_id: solutions[task_id] for task_id in task_ids})
    manifest.update({
        "challenge_source_sha256": sha256(args.challenges),
        "solution_source_sha256": sha256(args.solutions),
        "challenges_sha256": sha256(challenge_path),
        "solutions_sha256": sha256(solution_path),
    })
    atomic_json(args.manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
