#!/usr/bin/env python3
"""Audit solved ARC query pairs against named pretraining families.

The audit is intentionally bounded by explicit family-name needles.  It can
prove that a solved official input/output pair occurs in one of those selected
families, either literally or up to the same joint D4/color transforms used by
DRM augmentation.  A negative result does *not* prove corpus-wide absence when
the selectors cover only part of the pretraining mixture.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
from typing import Any

from dataset.common import dihedral_transform
import numpy as np


ARC_GRID_SIZE = 30


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def _selector(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected TASK_NAME=IDENTIFIER_NEEDLE")
    task_name, needle = value.split("=", 1)
    if not task_name or not needle:
        raise argparse.ArgumentTypeError("expected TASK_NAME=IDENTIFIER_NEEDLE")
    return task_name, needle


def decode_arc_sequence(sequence: np.ndarray) -> np.ndarray:
    """Crop one translated DRM token sequence back to its color grid."""
    canvas = np.asarray(sequence, dtype=np.uint8).reshape(
        ARC_GRID_SIZE, ARC_GRID_SIZE
    )
    valid = canvas >= 2
    if not valid.any():
        raise ValueError("ARC sequence contains no valid color tokens")
    rows, columns = np.where(valid)
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(columns.min()), int(columns.max()) + 1
    cropped = canvas[r0:r1, c0:c1]
    if not np.all(cropped >= 2):
        raise ValueError("ARC sequence has a non-rectangular content region")
    return (cropped - 2).astype(np.uint8, copy=False)


def _joint_color_normalize(
    input_grid: np.ndarray, output_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Canonicalize nonblack colors by first occurrence across the pair."""
    mapping = {0: 0}
    next_color = 1
    normalized: list[np.ndarray] = []
    for grid in (input_grid, output_grid):
        # D4 operations commonly return negative-stride/non-contiguous views.
        # Allocate an explicitly C-contiguous destination so reshape(-1) is a
        # writable view rather than a temporary copy.
        source = np.asarray(grid, dtype=np.uint8).reshape(-1)
        result = np.empty(np.asarray(grid).shape, dtype=np.uint8, order="C")
        flat_result = result.reshape(-1)
        for index, value in enumerate(source):
            color = int(value)
            if color not in mapping:
                mapping[color] = next_color
                next_color += 1
            flat_result[index] = mapping[color]
        normalized.append(result)
    return normalized[0], normalized[1]


def _serialize_pair(input_grid: np.ndarray, output_grid: np.ndarray) -> bytes:
    chunks = []
    for grid in (input_grid, output_grid):
        if grid.ndim != 2 or max(grid.shape) > ARC_GRID_SIZE:
            raise ValueError("ARC grid must be two-dimensional and at most 30x30")
        chunks.append(bytes((int(grid.shape[0]), int(grid.shape[1]))))
        chunks.append(np.asarray(grid, dtype=np.uint8).tobytes())
    return b"".join(chunks)


def canonical_pair_bytes(input_grid: np.ndarray, output_grid: np.ndarray) -> bytes:
    """Canonicalize a pair under joint D4 and black-preserving color relabeling."""
    variants = []
    for transform_id in range(8):
        transformed_input = dihedral_transform(input_grid, transform_id)
        transformed_output = dihedral_transform(output_grid, transform_id)
        normalized_input, normalized_output = _joint_color_normalize(
            transformed_input, transformed_output
        )
        variants.append(_serialize_pair(normalized_input, normalized_output))
    return min(variants)


def canonical_pair_sha256(input_grid: np.ndarray, output_grid: np.ndarray) -> str:
    return hashlib.sha256(canonical_pair_bytes(input_grid, output_grid)).hexdigest()


def _joint_color_isomorphic(
    source_input: np.ndarray,
    source_output: np.ndarray,
    target_input: np.ndarray,
    target_output: np.ndarray,
) -> bool:
    """Return whether one black-preserving color bijection maps both grids."""
    source = np.concatenate((source_input.reshape(-1), source_output.reshape(-1)))
    target = np.concatenate((target_input.reshape(-1), target_output.reshape(-1)))
    forward: dict[int, int] = {}
    reverse: dict[int, int] = {}
    for source_color, target_color in zip(source.tolist(), target.tolist(), strict=False):
        source_color = int(source_color)
        target_color = int(target_color)
        if (source_color == 0) != (target_color == 0):
            return False
        if source_color in forward and forward[source_color] != target_color:
            return False
        if target_color in reverse and reverse[target_color] != source_color:
            return False
        forward[source_color] = target_color
        reverse[target_color] = source_color
    return True


def pairs_d4_color_equivalent(
    source_input: np.ndarray,
    source_output: np.ndarray,
    target_input: np.ndarray,
    target_output: np.ndarray,
) -> bool:
    """Check joint D4/color equivalence with a cheap shape rejection first."""
    for transform_id in range(8):
        transformed_input = dihedral_transform(source_input, transform_id)
        transformed_output = dihedral_transform(source_output, transform_id)
        if (
            transformed_input.shape != target_input.shape
            or transformed_output.shape != target_output.shape
        ):
            continue
        if _joint_color_isomorphic(
            transformed_input,
            transformed_output,
            target_input,
            target_output,
        ):
            return True
    return False


def solved_query_targets(
    *,
    test_puzzles: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    solved_by_arm: dict[str, list[dict[str, Any]]] = {}
    target_ranks: dict[tuple[str, int], dict[str, int]] = defaultdict(dict)
    for arm, diagnostics in candidates.items():
        rows = []
        for query in diagnostics.get("queries", []):
            correct_rank = query.get("correct_rank")
            if correct_rank is None:
                continue
            key = (str(query["task_name"]), int(query["query_index"]))
            target_ranks[key][arm] = int(correct_rank)
            rows.append(
                {
                    "task_name": key[0],
                    "query_index": key[1],
                    "correct_rank": int(correct_rank),
                }
            )
        solved_by_arm[arm] = rows

    targets = {}
    for (task_name, query_index), ranks in sorted(target_ranks.items()):
        puzzle = test_puzzles.get(task_name)
        if not isinstance(puzzle, dict):
            raise ValueError(f"test puzzles are missing solved task {task_name!r}")
        tests = puzzle.get("test", [])
        if not 0 <= query_index < len(tests):
            raise ValueError(f"invalid query index for {task_name}: {query_index}")
        query = tests[query_index]
        if "output" not in query:
            raise ValueError(f"solved query has no official output: {task_name}")
        input_grid = np.asarray(query["input"], dtype=np.uint8)
        output_grid = np.asarray(query["output"], dtype=np.uint8)
        targets[task_name, query_index] = {
            "task_name": task_name,
            "query_index": query_index,
            "correct_rank_by_arm": dict(sorted(ranks.items())),
            "input": input_grid,
            "output": output_grid,
            "literal_pair_sha256": hashlib.sha256(
                _serialize_pair(input_grid, output_grid)
            ).hexdigest(),
            "canonical_pair_sha256": canonical_pair_sha256(
                input_grid, output_grid
            ),
        }
    return targets, solved_by_arm


def _pool_arrays(pool: Path) -> dict[str, np.ndarray]:
    train = pool / "train"
    return {
        "inputs": np.load(train / "all__inputs.npy", mmap_mode="r"),
        "labels": np.load(train / "all__labels.npy", mmap_mode="r"),
        "puzzle_identifiers": np.load(
            train / "all__puzzle_identifiers.npy", mmap_mode="r"
        ),
        "puzzle_indices": np.load(
            train / "all__puzzle_indices.npy", mmap_mode="r"
        ),
    }


def scan_pool(  # noqa: PLR0912 - validation branches keep the audit fail-closed.
    *,
    pool_name: str,
    pool_path: Path,
    targets: dict[tuple[str, int], dict[str, Any]],
    selectors: dict[str, list[str]],
) -> dict[str, Any]:
    identifiers = _load_json(pool_path / "identifiers.json")
    arrays = _pool_arrays(pool_path)
    puzzle_identifiers = arrays["puzzle_identifiers"]
    puzzle_indices = arrays["puzzle_indices"]
    if len(puzzle_indices) != len(puzzle_identifiers) + 1:
        raise ValueError(f"invalid puzzle index geometry in pool {pool_name}")

    identifier_to_puzzles: dict[int, list[int]] = defaultdict(list)
    wanted_identifier_ids_by_task: dict[str, set[int]] = {}
    for task_name in sorted({key[0] for key in targets}):
        needles = selectors.get(task_name)
        if not needles:
            raise ValueError(f"no family selector supplied for {task_name}")
        wanted = {
            identifier_id
            for identifier_id, identifier in enumerate(identifiers)
            if any(needle in str(identifier) for needle in needles)
        }
        wanted_identifier_ids_by_task[task_name] = wanted

    wanted_all = set().union(*wanted_identifier_ids_by_task.values())
    for puzzle_index, identifier_id in enumerate(puzzle_identifiers):
        identifier_id = int(identifier_id)
        if identifier_id in wanted_all:
            identifier_to_puzzles[identifier_id].append(puzzle_index)

    task_reports = {}
    cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, bytes, str]] = {}
    for task_name in sorted({key[0] for key in targets}):
        task_targets = {
            key: target for key, target in targets.items() if key[0] == task_name
        }
        literal_lookup = {
            _serialize_pair(target["input"], target["output"]): key
            for key, target in task_targets.items()
        }
        matches: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        scanned_examples = 0
        candidate_puzzles = 0
        identifiers_with_rows = 0
        for identifier_id in sorted(wanted_identifier_ids_by_task[task_name]):
            puzzles = identifier_to_puzzles.get(identifier_id, [])
            if puzzles:
                identifiers_with_rows += 1
            for puzzle_index in puzzles:
                candidate_puzzles += 1
                start = int(puzzle_indices[puzzle_index])
                stop = int(puzzle_indices[puzzle_index + 1])
                for row_index in range(start, stop):
                    scanned_examples += 1
                    cache_key = (puzzle_index, row_index)
                    if cache_key not in cache:
                        input_grid = decode_arc_sequence(arrays["inputs"][row_index])
                        output_grid = decode_arc_sequence(arrays["labels"][row_index])
                        literal = _serialize_pair(input_grid, output_grid)
                        cache[cache_key] = (
                            input_grid,
                            output_grid,
                            literal,
                            hashlib.sha256(literal).hexdigest(),
                        )
                    input_grid, output_grid, literal, literal_sha = cache[cache_key]
                    for key, target in task_targets.items():
                        if not pairs_d4_color_equivalent(
                            input_grid,
                            output_grid,
                            target["input"],
                            target["output"],
                        ):
                            continue
                        matches[key].append(
                            {
                                "identifier": str(identifiers[identifier_id]),
                                "identifier_id": identifier_id,
                                "puzzle_index": puzzle_index,
                                "example_offset": row_index - start,
                                "literal_match": literal_lookup.get(literal) == key,
                                "literal_pair_sha256": literal_sha,
                                "canonical_pair_sha256": target[
                                    "canonical_pair_sha256"
                                ],
                            }
                        )
        task_reports[task_name] = {
            "selector_needles": selectors[task_name],
            "selected_identifier_count": len(
                wanted_identifier_ids_by_task[task_name]
            ),
            "selected_identifiers_with_rows": identifiers_with_rows,
            "selected_puzzle_count": candidate_puzzles,
            "scanned_example_count": scanned_examples,
            "queries": [
                {
                    "query_index": key[1],
                    "transformation_equivalent_match_count": len(matches[key]),
                    "literal_match_count": sum(
                        bool(row["literal_match"]) for row in matches[key]
                    ),
                    "matches": matches[key][:25],
                    "matches_truncated": len(matches[key]) > 25,
                }
                for key in sorted(task_targets)
            ],
        }
    return {
        "pool": pool_name,
        "path": str(pool_path),
        "task_reports": task_reports,
    }


def analyze(
    *,
    pools: dict[str, Path],
    test_puzzles_path: Path,
    candidates: dict[str, Path],
    selector_rows: Iterable[tuple[str, str]],
) -> dict[str, Any]:
    test_puzzles = _load_json(test_puzzles_path)
    candidate_payloads = {
        name: _load_json(path) for name, path in candidates.items()
    }
    targets, solved_by_arm = solved_query_targets(
        test_puzzles=test_puzzles,
        candidates=candidate_payloads,
    )
    selectors: dict[str, list[str]] = defaultdict(list)
    for task_name, needle in selector_rows:
        selectors[task_name].append(needle)
    missing = sorted({key[0] for key in targets} - selectors.keys())
    if missing:
        raise ValueError(f"missing family selectors for solved tasks: {missing}")

    pool_reports = [
        scan_pool(
            pool_name=name,
            pool_path=path,
            targets=targets,
            selectors=selectors,
        )
        for name, path in sorted(pools.items())
    ]
    return {
        "format_version": 1,
        "status": "pass",
        "audit_level": "selected_family_pair_d4_color_equivalence",
        "test_puzzles": str(test_puzzles_path),
        "candidate_diagnostics": {
            name: str(path) for name, path in sorted(candidates.items())
        },
        "solved_queries_by_arm": solved_by_arm,
        "target_count": len(targets),
        "targets": [
            {
                key: value
                for key, value in target.items()
                if key not in {"input", "output"}
            }
            for target in targets.values()
        ],
        "pool_reports": pool_reports,
        "claim_boundary": (
            "A positive match proves selected-family pair overlap up to joint "
            "D4 and black-preserving color relabeling. A negative match applies "
            "only to the explicitly selected identifier families and is not a "
            "corpus-wide held-out proof."
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", type=_named_path, required=True)
    parser.add_argument("--test-puzzles", type=Path, required=True)
    parser.add_argument(
        "--candidate", action="append", type=_named_path, required=True
    )
    parser.add_argument(
        "--family-selector", action="append", type=_selector, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    pools = dict(args.pool)
    candidates = dict(args.candidate)
    if len(pools) != len(args.pool) or len(candidates) != len(args.candidate):
        raise ValueError("pool and candidate names must be unique")
    payload = analyze(
        pools=pools,
        test_puzzles_path=args.test_puzzles,
        candidates=candidates,
        selector_rows=args.family_selector,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
