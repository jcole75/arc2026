#!/usr/bin/env python3
"""Independently replay and verify a pretraining-seen heldout-pair panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset

from train_nvarc_qwen2b_taskid_continue import (
    alternating_pairs,
    parse_puzzle_name,
    sample_batch_coordinates,
)


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-files", nargs="+", required=True)
    parser.add_argument("--dataset-cache", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def file_hash(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def pair_hash(source: str, target: str) -> str:
    return hashlib.sha256(
        json.dumps([source, target], ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def grid(text: str) -> list[list[int]]:
    lines = text.strip().splitlines()
    if not lines or any(not line for line in lines):
        raise ValueError("empty grid")
    width = len(lines[0])
    if not 1 <= len(lines) <= 30 or not 1 <= width <= 30:
        raise ValueError("grid outside ARC dimensions")
    if any(len(line) != width or any(char not in "0123456789" for char in line) for line in lines):
        raise ValueError("invalid grid")
    return [[int(char) for char in line] for line in lines]


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def main() -> int:
    options = args()
    panel = options.panel_dir.resolve()
    challenge_path = panel / "seen_task_heldout_pair_challenges.json"
    solution_path = panel / "seen_task_heldout_pair_solutions.json"
    receipt_path = panel / "panel_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    challenges = json.loads(challenge_path.read_text())
    solutions = json.loads(solution_path.read_text())
    require(receipt.get("status") == "complete", "panel receipt incomplete")
    require(receipt["challenge_sha256"] == file_hash(challenge_path), "challenge hash drift")
    require(receipt["solution_sha256"] == file_hash(solution_path), "solution hash drift")
    require((panel / "COMPLETE").is_file(), "panel completion marker absent")

    dataset = load_dataset(
        "parquet",
        data_files={"train": options.data_files},
        split="train",
        cache_dir=str(options.dataset_cache),
    )
    require(len(dataset) == int(receipt["dataset_rows"]), "dataset row count drift")
    seed = int(receipt["seed"])
    batch_size = int(receipt["batch_size"])
    pairs_per_instance = int(receipt["pairs_per_instance"])
    seen_by = int(receipt["seen_by_step"])
    audit_through = int(receipt["audit_through_step"])

    coordinates: list[tuple[int, int, list[int]]] = []
    required_rows: set[int] = set()
    for step in range(audit_through):
        rows, selectors = sample_batch_coordinates(
            seed, step, batch_size, len(dataset), pairs_per_instance
        )
        for offset in range(0, batch_size, pairs_per_instance):
            row = int(rows[offset])
            coordinates.append(
                (step + 1, row, [int(x) for x in selectors[offset : offset + pairs_per_instance]])
            )
            required_rows.add(row)
    for selection in receipt["selections"]:
        required_rows.add(int(selection["augmentation_row"]))
    ordered_rows = sorted(required_rows)
    subset = dataset.select(ordered_rows)
    rows = {row: subset[index] for index, row in enumerate(ordered_rows)}

    sampled_hashes: set[str] = set()
    selected_by_row_seen: dict[int, set[int]] = defaultdict(set)
    selected_by_row_audit: dict[int, set[int]] = defaultdict(set)
    family_steps: dict[str, list[int]] = defaultdict(list)
    for step, row, selectors in coordinates:
        record = rows[row]
        pairs = alternating_pairs(record["messages"])
        indices = [selector % len(pairs) for selector in selectors]
        family, _ = parse_puzzle_name(str(record["puzzle_name"]))
        selected_by_row_audit[row].update(indices)
        for index in indices:
            sampled_hashes.add(pair_hash(*pairs[index]))
        if step <= seen_by:
            selected_by_row_seen[row].update(indices)
            family_steps[family].append(step)

    require(len(receipt["selections"]) == int(receipt["task_count"]), "selection count drift")
    require(set(challenges) == set(solutions), "challenge/solution IDs differ")
    require(set(challenges) == {row["task_id"] for row in receipt["selections"]}, "task ID drift")
    verified = []
    for selection in receipt["selections"]:
        task_id = selection["task_id"]
        row = int(selection["augmentation_row"])
        record = rows[row]
        family, view = parse_puzzle_name(str(record["puzzle_name"]))
        pairs = alternating_pairs(record["messages"])
        heldout = int(selection["heldout_pair_index"])
        source, target = pairs[heldout]
        digest = pair_hash(source, target)
        require(family == selection["family"] and view == int(selection["augmentation_view"]), f"{task_id}: row identity drift")
        require(family_steps[family], f"{task_id}: family not sampled by seen horizon")
        require(min(family_steps[family]) == int(selection["first_seen_step"]), f"{task_id}: first exposure drift")
        require(len(family_steps[family]) == int(selection["family_exposure_count_through_seen_step"]), f"{task_id}: exposure count drift")
        require(sorted(selected_by_row_seen[row]) == selection["selected_support_pair_indices_for_row_through_seen_step"], f"{task_id}: seen-pair indices drift")
        require(sorted(selected_by_row_audit[row]) == selection["all_selected_pair_indices_for_row_through_audit"], f"{task_id}: audited-pair indices drift")
        require(digest == selection["heldout_exact_pair_sha256"], f"{task_id}: heldout hash drift")
        require(digest not in sampled_hashes, f"{task_id}: heldout exact pair was sampled")
        support_indices = sorted(selected_by_row_seen[row])
        expected_challenge = {
            "train": [
                {"input": grid(pairs[index][0]), "output": grid(pairs[index][1])}
                for index in support_indices
            ],
            "test": [{"input": grid(source)}],
        }
        require(challenges[task_id] == expected_challenge, f"{task_id}: challenge content drift")
        require(solutions[task_id] == [grid(target)], f"{task_id}: solution content drift")
        verified.append({"task_id": task_id, "family": family, "heldout_exact_pair_sha256": digest})

    result = {
        "schema": "nvarc-qwen2b-pretraining-seen-task-heldout-pair-verification-v1",
        "status": "verified",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "panel_dir": str(panel),
        "task_count": len(verified),
        "seed": seed,
        "seen_by_step": seen_by,
        "audit_through_step": audit_through,
        "sampled_pair_count_replayed": audit_through * batch_size,
        "challenge_sha256": file_hash(challenge_path),
        "solution_sha256": file_hash(solution_path),
        "panel_receipt_sha256": file_hash(receipt_path),
        "all_heldout_pairs_absent_from_sampled_stream": True,
        "tasks": verified,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = options.output.with_name(options.output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, options.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
