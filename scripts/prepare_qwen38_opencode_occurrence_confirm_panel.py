#!/usr/bin/env python3
"""Verify an occurrence-routed panel and build its label-free empty baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.qwen_drm_ensemble import (  # noqa: E402
    empty_submission,
    grid_key,
    is_placeholder_grid,
    load_qwen_occurrence_counts,
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvarc-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=2)
    parser.add_argument("--empty-baseline", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.threshold < 1:
        raise ValueError("threshold must be positive")
    challenges = load(args.challenges)
    nvarc = load(args.nvarc_root / "submission.json")
    panel = load(args.panel)
    frozen_ids = [str(value) for value in panel["confirm_task_ids"]]
    counts = load_qwen_occurrence_counts(args.nvarc_root / "inference_outputs")
    derived_ids = []
    slot_rows = []
    for task_id, rows in nvarc.items():
        for query_index, row in enumerate(rows):
            attempt2 = row.get("attempt_2")
            key = grid_key(attempt2)
            occurrence = counts.get(f"{task_id}_{query_index}", {}).get(key, 0)
            eligible = (
                key is not None
                and not is_placeholder_grid(attempt2)
                and occurrence <= args.threshold
            )
            if eligible:
                derived_ids.append(task_id)
                slot_rows.append(
                    {
                        "task_id": task_id,
                        "query_index": query_index,
                        "attempt_2_occurrences": occurrence,
                    }
                )
    derived_ids = list(dict.fromkeys(derived_ids))
    if derived_ids != frozen_ids:
        raise ValueError(f"panel drift: derived={derived_ids}, frozen={frozen_ids}")
    if any(set(row) != {"input"} for task in challenges.values() for row in task["test"]):
        raise ValueError("challenge contains a test output")
    atomic_json(args.empty_baseline, empty_submission(challenges))
    atomic_json(
        args.receipt,
        {
            "format_version": 1,
            "protocol": "nvarc-occurrence2-opencode-confirm-panel-preparation-v1",
            "threshold": args.threshold,
            "task_ids": derived_ids,
            "slots": slot_rows,
            "solutions_argument_supported": False,
            "test_outputs_used": False,
            "inputs": {
                "challenges_sha256": sha256(args.challenges),
                "panel_sha256": sha256(args.panel),
                "nvarc_submission_sha256": sha256(args.nvarc_root / "submission.json"),
                "nvarc_sha256sums_sha256": sha256(args.nvarc_root / "SHA256SUMS"),
            },
            "empty_baseline_sha256": sha256(args.empty_baseline),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
