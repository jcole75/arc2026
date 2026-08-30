#!/usr/bin/env python3
"""Audit accepted SDG pairs against a reference split under exact and D4/color canonical hashes."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
from typing import Any


Grid = list[list[int]]


def rotate90(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid[::-1], strict=True)]


def horizontal_mirror(grid: Grid) -> Grid:
    return [list(reversed(row)) for row in grid]


def d4_views(grid: Grid) -> list[Grid]:
    rotations = [grid]
    for _ in range(3):
        rotations.append(rotate90(rotations[-1]))
    mirrored = horizontal_mirror(grid)
    mirror_rotations = [mirrored]
    for _ in range(3):
        mirror_rotations.append(rotate90(mirror_rotations[-1]))
    return rotations + mirror_rotations


def normalize_pair_colors(input_grid: Grid, output_grid: Grid) -> tuple[Grid, Grid]:
    mapping: dict[int, int] = {0: 0}
    next_color = 1
    for grid in (input_grid, output_grid):
        for row in grid:
            for color in row:
                if color not in mapping:
                    mapping[color] = next_color
                    next_color += 1
    return (
        [[mapping[color] for color in row] for row in input_grid],
        [[mapping[color] for color in row] for row in output_grid],
    )


def pair_encoding(input_grid: Grid, output_grid: Grid) -> str:
    return json.dumps([input_grid, output_grid], separators=(",", ":"))


def exact_pair_sha256(input_grid: Grid, output_grid: Grid) -> str:
    return hashlib.sha256(pair_encoding(input_grid, output_grid).encode("utf-8")).hexdigest()


def canonical_pair_sha256(input_grid: Grid, output_grid: Grid) -> str:
    candidates: list[str] = []
    for input_view, output_view in zip(d4_views(input_grid), d4_views(output_grid), strict=True):
        normalized_input, normalized_output = normalize_pair_colors(input_view, output_view)
        candidates.append(pair_encoding(normalized_input, normalized_output))
    return hashlib.sha256(min(candidates).encode("utf-8")).hexdigest()


def reference_pairs(challenges: dict[str, Any], solutions: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_id, task in challenges.items():
        for index, pair in enumerate(task.get("train") or []):
            rows.append(
                {
                    "task_id": task_id,
                    "kind": "train",
                    "index": index,
                    "input": pair["input"],
                    "output": pair["output"],
                }
            )
        for index, (pair, output) in enumerate(
            zip(task.get("test") or [], solutions.get(task_id) or [], strict=True)
        ):
            rows.append(
                {
                    "task_id": task_id,
                    "kind": "test",
                    "index": index,
                    "input": pair["input"],
                    "output": output,
                }
            )
    return rows


def program_reference_pairs(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record.get("accepted"):
            continue
        for index, pair in enumerate(record.get("pairs") or []):
            rows.append(
                {
                    "task_id": record.get("task_id"),
                    "kind": "generated",
                    "index": index,
                    "artifact": str(path),
                    "input": pair["input"],
                    "output": pair["output"],
                }
            )
    return rows


def audit_records(
    records: list[dict[str, Any]],
    paths: list[Path],
    references: list[dict[str, Any]],
) -> dict[str, Any]:
    exact_index: dict[str, list[dict[str, Any]]] = {}
    canonical_index: dict[str, list[dict[str, Any]]] = {}
    for reference in references:
        location = {key: reference[key] for key in ("task_id", "kind", "index")}
        if reference.get("artifact"):
            location["artifact"] = reference["artifact"]
        exact_index.setdefault(exact_pair_sha256(reference["input"], reference["output"]), []).append(location)
        canonical_index.setdefault(canonical_pair_sha256(reference["input"], reference["output"]), []).append(location)

    rows: list[dict[str, Any]] = []
    total_pairs = 0
    seen_exact: dict[str, list[dict[str, Any]]] = {}
    seen_canonical: dict[str, list[dict[str, Any]]] = {}
    internal_duplicate_pairs = 0
    for record, path in zip(records, paths, strict=True):
        collisions: list[dict[str, Any]] = []
        internal_duplicates: list[dict[str, Any]] = []
        pairs = record.get("pairs") or [] if record.get("accepted") else []
        total_pairs += len(pairs)
        for index, pair in enumerate(pairs):
            exact_hash = exact_pair_sha256(pair["input"], pair["output"])
            canonical_hash = canonical_pair_sha256(pair["input"], pair["output"])
            exact_matches = exact_index.get(exact_hash) or []
            canonical_matches = canonical_index.get(canonical_hash) or []
            if exact_matches or canonical_matches:
                collisions.append(
                    {
                        "generated_pair_index": index,
                        "exact_sha256": exact_hash,
                        "canonical_sha256": canonical_hash,
                        "exact_matches": exact_matches,
                        "canonical_matches": canonical_matches,
                    }
                )
            prior_exact = list(seen_exact.get(exact_hash) or [])
            prior_canonical = list(seen_canonical.get(canonical_hash) or [])
            if prior_exact or prior_canonical:
                internal_duplicate_pairs += 1
                internal_duplicates.append(
                    {
                        "generated_pair_index": index,
                        "exact_sha256": exact_hash,
                        "canonical_sha256": canonical_hash,
                        "prior_exact_matches": prior_exact,
                        "prior_canonical_matches": prior_canonical,
                    }
                )
            location = {
                "task_id": record.get("task_id"),
                "index": index,
                "artifact": str(path),
            }
            seen_exact.setdefault(exact_hash, []).append(location)
            seen_canonical.setdefault(canonical_hash, []).append(location)
        rows.append(
            {
                "task_id": record.get("task_id"),
                "accepted": bool(record.get("accepted")),
                "pairs": len(pairs),
                "collision_pairs": len(collisions),
                "collisions": collisions,
                "internal_duplicate_pairs": len(internal_duplicates),
                "internal_duplicates": internal_duplicates,
                "artifact": str(path),
            }
        )
    return {
        "records": len(records),
        "accepted_records": sum(bool(record.get("accepted")) for record in records),
        "reference_pairs": len(references),
        "generated_pairs": total_pairs,
        "collision_pairs": sum(int(row["collision_pairs"]) for row in rows),
        "internal_duplicate_pairs": internal_duplicate_pairs,
        "tasks": rows,
        "canonicalization": "joint D4 transform plus first-occurrence color relabeling with color 0 preserved",
        "evidence_boundary": (
            "No collision under this hash excludes exact/D4/color identity only, not semantic similarity."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--reference-challenges", type=Path, required=True)
    parser.add_argument("--reference-solutions", type=Path, required=True)
    parser.add_argument("--reference-label", required=True)
    parser.add_argument("--reference-program-glob", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = [Path(path) for path in sorted(glob.glob(args.input_glob))]
    if not paths:
        raise FileNotFoundError(f"no records match: {args.input_glob}")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    challenges = json.loads(args.reference_challenges.read_text(encoding="utf-8"))
    solutions = json.loads(args.reference_solutions.read_text(encoding="utf-8"))
    program_reference_paths = [
        Path(path)
        for pattern in args.reference_program_glob
        for path in sorted(glob.glob(pattern))
    ]
    references = reference_pairs(challenges, solutions) + program_reference_pairs(
        program_reference_paths
    )
    summary = audit_records(records, paths, references)
    summary.update(
        {
            "input_glob": args.input_glob,
            "reference_label": args.reference_label,
            "reference_challenges": str(args.reference_challenges),
            "reference_solutions": str(args.reference_solutions),
            "reference_program_globs": args.reference_program_glob,
            "reference_program_records": len(program_reference_paths),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in summary if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
