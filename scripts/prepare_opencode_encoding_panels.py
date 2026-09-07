#!/usr/bin/env python3
"""Freeze fresh, disjoint input-only panels for board-encoding evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--prior-split", type=Path, required=True)
    parser.add_argument("--prior-train-jsonl", type=Path, required=True)
    parser.add_argument("--collection-ids", type=Path, required=True,
                        help="JSON list of every previously collected task, including rejected rows")
    parser.add_argument("--exclude-panel", type=Path, action="append", default=[],
                        help="Earlier panel manifest to quarantine in full")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks-per-panel", type=int, default=16)
    args = parser.parse_args()

    challenges = json.loads(args.challenges.read_text())
    prior = json.loads(args.prior_split.read_text())
    trained = {
        json.loads(line)["task_id"]
        for line in args.prior_train_jsonl.read_text().splitlines()
        if line.strip()
    }
    collected = set(json.loads(args.collection_ids.read_text()))
    quarantined = set()
    for path in args.exclude_panel:
        earlier = json.loads(path.read_text())
        quarantined.update(earlier.get("development_ids", []))
        quarantined.update(earlier.get("confirmation_ids", []))
    prohibited = set(prior["development_ids"]) | set(prior["confirmation_ids"]) | trained | collected | quarantined
    if sha256(args.challenges) != prior["source_sha256"]:
        raise SystemExit("source challenges changed since the prior split")
    eligible = [task_id for task_id in prior["training_pool_ids"] if task_id not in prohibited]
    needed = 2 * args.tasks_per_panel
    if len(eligible) < needed:
        raise SystemExit("insufficient disjoint tasks")
    development_ids = eligible[: args.tasks_per_panel]
    confirmation_ids = eligible[args.tasks_per_panel : needed]
    args.output.mkdir(parents=True, exist_ok=False)
    for role, task_ids in (("development", development_ids), ("confirmation", confirmation_ids)):
        root = args.output / role
        root.mkdir()
        subset = {task_id: challenges[task_id] for task_id in task_ids}
        if any("output" in query for task in subset.values() for query in task["test"]):
            raise SystemExit("test output found in learner bundle")
        challenges_path = root / "challenges.json"
        challenges_path.write_text(json.dumps(subset, separators=(",", ":")) + "\n")
        split = {
            "schema": "opencode-board-encoding-split-v1",
            "development_ids": task_ids if role == "development" else [],
            "confirmation_ids": task_ids if role == "confirmation" else [],
            "source_sha256": sha256(args.challenges),
            "prior_split_sha256": sha256(args.prior_split),
            "prior_training_corpus_sha256": sha256(args.prior_train_jsonl),
            "excluded_prior_development_ids": prior["development_ids"],
            "excluded_prior_confirmation_ids": prior["confirmation_ids"],
            "excluded_prior_training_ids": sorted(trained),
            "excluded_prior_collection_ids": sorted(collected),
            "quarantined_panel_ids": sorted(quarantined),
            "collection_ids_sha256": sha256(args.collection_ids),
            "query_labels_in_bundle": False,
        }
        (root / "split_manifest.json").write_text(json.dumps(split, indent=2) + "\n")
        (root / "EVALUATION_PANEL").write_text(role + "\n")
        files = ["EVALUATION_PANEL", "challenges.json", "split_manifest.json"]
        (root / "SHA256SUMS").write_text(
            "".join(f"{sha256(root / name)}  {name}\n" for name in files)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
