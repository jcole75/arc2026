#!/usr/bin/env python3
"""Stream a label-safe ARC visible-pair overlap audit over NVARC-v2 shards.

Only challenge demonstrations are accepted.  The script has no solution-file
argument, rejects test outputs, and compares exact pairs plus pairs equivalent
under a shared D4 transform and first-seen color renaming.  It indexes the
small challenge panel first and streams the corpus, avoiding a multi-million
row in-memory index.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import glob
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from audit_llada_nvarc_v2_visible_family_overlap import (
    canonical_pair_hash,
    corpus_pairs,
    durable_json,
    pair_hash,
    source_family,
    validate_grid,
)


SCHEMA = "nvarc-v2-full-visible-overlap-audit-v1"
Grid = list[list[int]]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def invariant_signature(input_grid: Grid, output_grid: Grid) -> tuple[Any, ...]:
    """Necessary D4/color-invariant features used only as a safe prefilter."""
    input_height, input_width = len(input_grid), len(input_grid[0])
    output_height, output_width = len(output_grid), len(output_grid[0])
    shape = min(
        (input_height, input_width, output_height, output_width),
        (input_width, input_height, output_width, output_height),
    )
    frequencies = Counter(
        cell for grid in (input_grid, output_grid) for row in grid for cell in row
    )
    return shape, tuple(sorted(frequencies.values()))


def target_pairs(challenges: dict[str, Any], task_ids: list[str]) -> list[dict[str, Any]]:
    records = []
    for task_id in task_ids:
        if task_id not in challenges:
            raise KeyError(f"unknown task ID: {task_id}")
        task = challenges[task_id]
        for query in task.get("test") or []:
            if set(query) != {"input"}:
                raise RuntimeError(f"test-output field present for {task_id}")
        for pair_index, pair in enumerate(task.get("train") or []):
            input_grid = validate_grid(pair.get("input"))
            output_grid = validate_grid(pair.get("output"))
            records.append(
                {
                    "task_id": task_id,
                    "pair_index": pair_index,
                    "signature": invariant_signature(input_grid, output_grid),
                    "exact_hash": pair_hash(input_grid, output_grid),
                    "canonical_hash": canonical_pair_hash(input_grid, output_grid),
                }
            )
    if not records:
        raise ValueError("selected tasks contain no training demonstrations")
    return records


def scan_corpus(files: list[Path], targets: list[dict[str, Any]]) -> dict[str, Any]:
    exact_targets: dict[str, list[int]] = defaultdict(list)
    canonical_targets: dict[str, list[int]] = defaultdict(list)
    signatures = set()
    for index, record in enumerate(targets):
        signatures.add(record["signature"])
        exact_targets[record["exact_hash"]].append(index)
        canonical_targets[record["canonical_hash"]].append(index)

    matches = [
        {
            "exact_match_count": 0,
            "d4_color_canonical_match_count": 0,
            "exact_match_examples": [],
            "d4_color_canonical_match_examples": [],
        }
        for _ in targets
    ]
    rows = pairs = signature_candidates = 0
    file_records = []
    for file_index, path in enumerate(files, start=1):
        parquet = pq.ParquetFile(path)
        file_rows = file_pairs = file_candidates = 0
        for batch in parquet.iter_batches(
            batch_size=4096, columns=["puzzle_name", "messages"], use_threads=False
        ):
            for row in batch.to_pylist():
                puzzle_name = str(row["puzzle_name"])
                family = source_family(puzzle_name)
                episode_pairs = corpus_pairs(row["messages"])
                file_rows += 1
                file_pairs += len(episode_pairs)
                for input_grid, output_grid in episode_pairs:
                    if invariant_signature(input_grid, output_grid) not in signatures:
                        continue
                    file_candidates += 1
                    identity = {"puzzle_name": puzzle_name, "source_family": family}
                    exact = pair_hash(input_grid, output_grid)
                    for target_index in exact_targets.get(exact, ()):
                        hit = matches[target_index]
                        hit["exact_match_count"] += 1
                        if len(hit["exact_match_examples"]) < 20:
                            hit["exact_match_examples"].append(identity)
                    canonical = canonical_pair_hash(input_grid, output_grid)
                    for target_index in canonical_targets.get(canonical, ()):
                        hit = matches[target_index]
                        hit["d4_color_canonical_match_count"] += 1
                        if len(hit["d4_color_canonical_match_examples"]) < 20:
                            hit["d4_color_canonical_match_examples"].append(identity)
        rows += file_rows
        pairs += file_pairs
        signature_candidates += file_candidates
        file_records.append(
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "rows": file_rows,
                "demonstration_pairs": file_pairs,
                "signature_candidates": file_candidates,
                "sha256": sha256(path),
            }
        )
        print(
            f"[AUDIT] file={file_index}/{len(files)} rows={rows} pairs={pairs} "
            f"candidates={signature_candidates}",
            flush=True,
        )
    return {
        "rows": rows,
        "demonstration_pairs": pairs,
        "signature_candidates": signature_candidates,
        "files": file_records,
        "matches": matches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-glob", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    files = [Path(value) for value in sorted(glob.glob(args.data_glob))]
    if not files:
        raise FileNotFoundError(f"no files match {args.data_glob}")
    challenges_path = args.challenges.resolve()
    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    task_ids = [value for value in args.task_ids.split(",") if value]
    targets = target_pairs(challenges, task_ids)
    scan = scan_corpus(files, targets)

    pair_records = []
    exact_tasks = set()
    canonical_tasks = set()
    for target, match in zip(targets, scan.pop("matches"), strict=True):
        record = {**target, **match}
        record.pop("signature")
        pair_records.append(record)
        if match["exact_match_count"]:
            exact_tasks.add(target["task_id"])
        if match["d4_color_canonical_match_count"]:
            canonical_tasks.add(target["task_id"])
    clean = not exact_tasks and not canonical_tasks
    payload = {
        "schema": SCHEMA,
        "status": "PASS" if clean else "OVERLAP_DETECTED",
        "inputs": {
            "data_glob": args.data_glob,
            "challenges": str(challenges_path),
            "challenges_sha256": sha256(challenges_path),
            "task_ids": task_ids,
        },
        "label_safety": {
            "solution_file_argument_supported": False,
            "test_outputs_present": False,
            "only_visible_training_demonstrations_compared": True,
        },
        "corpus": scan,
        "summary": {
            "tasks": len(task_ids),
            "training_pairs": len(targets),
            "tasks_with_exact_pair_overlap": sorted(exact_tasks),
            "tasks_with_d4_color_canonical_pair_overlap": sorted(canonical_tasks),
            "family_absence_proven": False,
            "interpretation": (
                "zero visible-pair matches rules out direct demonstration reuse under the "
                "stated invariances, but cannot prove generator-family independence"
            ),
        },
        "pairs": pair_records,
    }
    durable_json(args.output.resolve(), payload)
    print(json.dumps(payload["summary"], sort_keys=True), flush=True)
    return 0 if clean else 2


if __name__ == "__main__":
    raise SystemExit(main())
