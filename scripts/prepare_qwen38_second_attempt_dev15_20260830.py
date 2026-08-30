#!/usr/bin/env python3
"""Prepare a label-free dev15 primary-preserving second-attempt input."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED = {
    "challenges": "5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c",
    "panel": "7adb6cdecc1b71ddf8fe97d4d6c62edc910c3743f3cacb1c1026e2e2273e5bad",
    "empty_submission": "50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e",
    "primary_records": "4eee2ff53fd536bb4a2e20eb2f9469f8f956806887e75e28955341393d779106",
}
PLACEHOLDER = [[0]]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def is_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(
            isinstance(cell, int) and not isinstance(cell, bool) and 0 <= cell <= 9
            for row in value
            for cell in row
        )
    )


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--empty-submission", type=Path, required=True)
    parser.add_argument("--primary-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    args = parser.parse_args()

    inputs = {
        "challenges": args.challenges,
        "panel": args.panel,
        "empty_submission": args.empty_submission,
        "primary_records": args.primary_records,
    }
    observed_hashes = {name: sha256(path) for name, path in inputs.items()}
    if observed_hashes != EXPECTED:
        raise SystemExit(
            "input SHA-256 mismatch:\n"
            + json.dumps({"expected": EXPECTED, "observed": observed_hashes}, indent=2)
        )

    challenges = load(args.challenges)
    panel = load(args.panel)
    submission = load(args.empty_submission)
    records_payload = load(args.primary_records)
    task_ids = [str(value) for value in panel.get("dev_task_ids") or []]
    if panel.get("protocol") != "arc2-label-free-paired-panels-v1":
        raise SystemExit("panel protocol mismatch")
    if len(task_ids) != 15 or len(set(task_ids)) != 15:
        raise SystemExit("expected exactly 15 unique dev tasks")
    query_count = sum(len(challenges[task_id]["test"]) for task_id in task_ids)
    if query_count != 25:
        raise SystemExit("expected exactly 25 dev-panel queries")
    for task_id in task_ids:
        for row in challenges[task_id]["test"]:
            if set(row) != {"input"}:
                raise SystemExit(f"test output present in challenge projection: {task_id}")
    if set(submission) != set(challenges):
        raise SystemExit("empty submission and challenges have different task manifests")

    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in records_payload.get("records") or []:
        if not isinstance(row, dict):
            raise SystemExit("primary records contain a non-object row")
        task_id = str(row.get("task_id"))
        test_index = row.get("test_index")
        if isinstance(test_index, bool) or not isinstance(test_index, int):
            raise SystemExit("primary record has an invalid test index")
        key = (task_id, test_index)
        if key in by_key:
            raise SystemExit(f"duplicate primary record: {key}")
        by_key[key] = row

    expected_keys = {
        (task_id, test_index)
        for task_id in task_ids
        for test_index in range(len(challenges[task_id]["test"]))
    }
    missing = sorted(expected_keys - set(by_key))
    if missing:
        raise SystemExit(f"primary-record manifest is missing dev rows: {missing}")

    candidates: list[dict[str, Any]] = []
    missing_primary: list[dict[str, Any]] = []
    for task_id in task_ids:
        if len(submission[task_id]) != len(challenges[task_id]["test"]):
            raise SystemExit(f"query count mismatch for {task_id}")
        for test_index, slot in enumerate(submission[task_id]):
            candidate = by_key[task_id, test_index].get("attempt_1")
            if not is_grid(candidate) or candidate == PLACEHOLDER:
                slot["attempt_1"] = PLACEHOLDER
                slot["attempt_2"] = PLACEHOLDER
                missing_primary.append({"task_id": task_id, "test_index": test_index})
                continue
            slot["attempt_1"] = candidate
            slot["attempt_2"] = PLACEHOLDER
            candidates.append(
                {
                    "task_id": task_id,
                    "test_index": test_index,
                    "rows": len(candidate),
                    "cols": len(candidate[0]),
                    "attempt_1_sha256": canonical_sha256(candidate),
                }
            )

    for task_id in sorted(set(submission) - set(task_ids)):
        for slot in submission[task_id]:
            if slot != {"attempt_1": PLACEHOLDER, "attempt_2": PLACEHOLDER}:
                raise SystemExit(f"non-panel task is unexpectedly populated: {task_id}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(submission, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    output_hash = sha256(args.output)
    manifest = {
        "format_version": 1,
        "protocol": "qwen38-dev15-frozen-primary-v1",
        "label_safe_preparation": True,
        "solution_file_read": False,
        "panel_name": "dev",
        "task_ids": task_ids,
        "task_count": 15,
        "query_count": query_count,
        "input_sha256": observed_hashes,
        "output": str(args.output),
        "output_sha256": output_hash,
        "attempt_1_candidate_count": len(candidates),
        "missing_primary_count": len(missing_primary),
        "attempt_2_placeholder_count": query_count,
        "candidates": candidates,
        "missing_primary": missing_primary,
    }
    args.manifest_output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_sha256": output_hash, "query_count": len(candidates)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
