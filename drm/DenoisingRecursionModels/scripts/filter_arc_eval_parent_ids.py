#!/usr/bin/env python3
"""Remove explicitly exposed parent task IDs from an ARC evaluation source."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def filter_sources(
    challenges: dict[str, object],
    solutions: dict[str, object],
    excluded_ids: set[str],
) -> tuple[dict[str, object], dict[str, object]]:
    if set(challenges) != set(solutions):
        raise ValueError("challenge and solution task IDs differ")
    missing = excluded_ids - challenges.keys()
    if missing:
        raise ValueError(f"excluded task IDs are absent from source: {sorted(missing)}")
    kept = [task_id for task_id in challenges if task_id not in excluded_ids]
    return (
        {task_id: challenges[task_id] for task_id in kept},
        {task_id: solutions[task_id] for task_id in kept},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--exclude", action="append", default=[], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    challenges_path = args.challenges.resolve()
    solutions_path = args.solutions.resolve()
    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    excluded = set(args.exclude)
    filtered_challenges, filtered_solutions = filter_sources(challenges, solutions, excluded)

    output = args.output_dir.resolve()
    challenge_output = output / "arc2_parent_clean_challenges.json"
    solution_output = output / "arc2_parent_clean_solutions.json"
    _atomic_json(challenge_output, filtered_challenges)
    _atomic_json(solution_output, filtered_solutions)
    manifest = {
        "format_version": 1,
        "status": "complete",
        "filter": "explicit_pretrained_encoder_parent_task_ids_v1",
        "source_tasks": len(challenges),
        "excluded_task_ids": sorted(excluded),
        "remaining_tasks": len(filtered_challenges),
        "sources": {
            "challenges": {
                "path": str(challenges_path),
                "sha256": _sha256(challenges_path),
            },
            "solutions": {
                "path": str(solutions_path),
                "sha256": _sha256(solutions_path),
            },
        },
        "outputs": {
            "challenges": {
                "path": str(challenge_output),
                "sha256": _sha256(challenge_output),
            },
            "solutions": {
                "path": str(solution_output),
                "sha256": _sha256(solution_output),
            },
        },
    }
    _atomic_json(output / "parent_lineage_filter_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
