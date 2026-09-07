#!/usr/bin/env python3
"""Build a fixed no-TTT pretraining panel from seen tasks and unseen exact pairs.

The training sampler is replayed exactly.  Each evaluation query comes from an
augmentation row sampled before ``--seen-by-step``; its exact input/output pair
must not occur in the sampled training stream through ``--audit-through-step``.
The challenge retains the other pairs as ARC-format demonstrations, although
the checkpoint gate must run with zero optimizer steps and therefore consume
none of them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-files", nargs="+", required=True)
    parser.add_argument("--dataset-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pairs-per-instance", type=int, default=4)
    parser.add_argument("--seen-by-step", type=int, default=500)
    parser.add_argument("--audit-through-step", type=int, default=2000)
    parser.add_argument("--tasks", type=int, default=10)
    return parser.parse_args()


def digest_text(source: str, target: str) -> str:
    return hashlib.sha256(
        json.dumps([source, target], ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_grid(text: str) -> list[list[int]]:
    lines = text.strip().splitlines()
    if not lines or any(not line for line in lines):
        raise ValueError("empty grid")
    if any(any(char not in "0123456789" for char in line) for line in lines):
        raise ValueError("non-numeric grid")
    width = len(lines[0])
    if not 1 <= len(lines) <= 30 or not 1 <= width <= 30:
        raise ValueError("grid outside ARC dimensions")
    if any(len(line) != width for line in lines):
        raise ValueError("non-rectangular grid")
    return [[int(char) for char in line] for line in lines]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.seen_by_step > args.audit_through_step:
        raise ValueError("seen-by-step must not exceed audit-through-step")
    dataset = load_dataset(
        "parquet",
        data_files={"train": args.data_files},
        split="train",
        cache_dir=str(args.dataset_cache),
    )

    # One coordinate record represents one row group; pair selectors are the
    # consecutive selectors used for that group in the actual trainer.
    coordinates: list[dict[str, Any]] = []
    unique_rows: set[int] = set()
    for step in range(args.audit_through_step):
        rows, selectors = sample_batch_coordinates(
            args.seed, step, args.batch_size, len(dataset), args.pairs_per_instance
        )
        for offset in range(0, len(rows), args.pairs_per_instance):
            row = int(rows[offset])
            selected = [int(value) for value in selectors[offset : offset + args.pairs_per_instance]]
            coordinates.append({"step": step + 1, "row": row, "selectors": selected})
            unique_rows.add(row)

    ordered_rows = sorted(unique_rows)
    subset = dataset.select(ordered_rows)
    row_data = {row: subset[index] for index, row in enumerate(ordered_rows)}

    selected_hashes: set[str] = set()
    row_selected_indices: dict[int, set[int]] = defaultdict(set)
    row_selected_seen_indices: dict[int, set[int]] = defaultdict(set)
    family_exposures: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for coordinate in coordinates:
        row = coordinate["row"]
        record = row_data[row]
        pairs = alternating_pairs(record["messages"])
        indices = [selector % len(pairs) for selector in coordinate["selectors"]]
        family, view = parse_puzzle_name(str(record["puzzle_name"]))
        for index in indices:
            selected_hashes.add(digest_text(*pairs[index]))
            row_selected_indices[row].add(index)
        if coordinate["step"] <= args.seen_by_step:
            row_selected_seen_indices[row].update(indices)
            family_exposures[family].append(
                {"step": coordinate["step"], "row": row, "view": view, "pair_indices": indices}
            )

    challenges: dict[str, Any] = {}
    solutions: dict[str, Any] = {}
    selections: list[dict[str, Any]] = []
    ranked_families = sorted(
        family_exposures,
        key=lambda family: (
            -len(family_exposures[family]),
            min(item["step"] for item in family_exposures[family]),
            family,
        ),
    )
    for family in ranked_families:
        candidate = None
        for exposure in sorted(family_exposures[family], key=lambda item: (item["step"], item["row"])):
            row = exposure["row"]
            record = row_data[row]
            pairs = alternating_pairs(record["messages"])
            eligible = [
                index
                for index, pair in enumerate(pairs)
                if index not in row_selected_indices[row] and digest_text(*pair) not in selected_hashes
            ]
            if eligible:
                candidate = (row, record, pairs, exposure["view"], eligible[0])
                break
        if candidate is None:
            continue
        row, record, pairs, view, heldout_index = candidate
        heldout_source, heldout_target = pairs[heldout_index]
        support_indices = sorted(row_selected_seen_indices[row])
        task_id = f"pretrain_seen_{len(selections):02d}_{hashlib.sha256(family.encode()).hexdigest()[:10]}"
        challenges[task_id] = {
            "train": [
                {"input": parse_grid(pairs[index][0]), "output": parse_grid(pairs[index][1])}
                for index in support_indices
            ],
            "test": [{"input": parse_grid(heldout_source)}],
        }
        solutions[task_id] = [parse_grid(heldout_target)]
        selections.append(
            {
                "task_id": task_id,
                "family": family,
                "augmentation_row": row,
                "augmentation_view": view,
                "first_seen_step": min(item["step"] for item in family_exposures[family]),
                "family_exposure_count_through_seen_step": len(family_exposures[family]),
                "selected_support_pair_indices_for_row_through_seen_step": support_indices,
                "all_selected_pair_indices_for_row_through_audit": sorted(row_selected_indices[row]),
                "heldout_pair_index": heldout_index,
                "heldout_exact_pair_sha256": digest_text(heldout_source, heldout_target),
                "heldout_exact_pair_selected_through_audit": False,
            }
        )
        if len(selections) == args.tasks:
            break
    if len(selections) != args.tasks:
        raise RuntimeError(f"found only {len(selections)} eligible task families")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    challenge_path = args.output_dir / "seen_task_heldout_pair_challenges.json"
    solution_path = args.output_dir / "seen_task_heldout_pair_solutions.json"
    atomic_json(challenge_path, challenges)
    atomic_json(solution_path, solutions)
    receipt = {
        "schema": "nvarc-qwen2b-pretraining-seen-task-heldout-pair-panel-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "contract": "task family and augmentation row sampled by the pretraining stream; evaluated exact pair absent from sampled training through audit horizon",
        "inference_contract": "zero optimizer updates; evaluator prompt contains only transformed test input board",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "pairs_per_instance": args.pairs_per_instance,
        "dataset_rows": len(dataset),
        "seen_by_step": args.seen_by_step,
        "audit_through_step": args.audit_through_step,
        "sampled_pair_count_through_audit": args.audit_through_step * args.batch_size,
        "task_count": len(selections),
        "selections": selections,
        "challenge_sha256": digest_file(challenge_path),
        "solution_sha256": digest_file(solution_path),
        "solution_labels_sequestered_from_prediction": True,
    }
    atomic_json(args.output_dir / "panel_receipt.json", receipt)
    (args.output_dir / "COMPLETE").touch()
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
