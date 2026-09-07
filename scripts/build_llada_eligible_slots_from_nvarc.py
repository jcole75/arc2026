#!/usr/bin/env python3
"""Freeze label-safe NVARC holes that LLaDA is allowed to fill."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ATTEMPTS = ("attempt_1", "attempt_2")
HARD_MISSING_REASONS = {"invalid", "placeholder", "copy_input"}
LOW_OCCURRENCE_REASON = "low_occurrence"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_eligible_slots(
    slot_report: dict[str, Any],
    challenges: dict[str, Any],
    *,
    include_low_occurrence: bool = False,
    only_attempt: str | None = None,
) -> dict[str, list[dict[str, bool]]]:
    if only_attempt not in {None, *ATTEMPTS}:
        raise ValueError(f"unknown attempt restriction: {only_attempt}")
    eligible_reasons = set(HARD_MISSING_REASONS)
    if include_low_occurrence:
        eligible_reasons.add(LOW_OCCURRENCE_REASON)
    slots = slot_report.get("slots")
    if not isinstance(slots, dict) or sorted(slots) != sorted(challenges):
        raise ValueError("slot-report task set does not match challenges")
    output: dict[str, list[dict[str, bool]]] = {}
    for task_id, task in challenges.items():
        test = task.get("test") or []
        if not test or any(set(row) != {"input"} for row in test):
            raise ValueError(f"{task_id}: challenge exposes a test label or malformed row")
        report_rows = slots[task_id]
        if not isinstance(report_rows, list) or len(report_rows) != len(test):
            raise ValueError(f"{task_id}: slot-report query-count mismatch")
        task_output = []
        for row in report_rows:
            if not isinstance(row, dict):
                raise ValueError(f"{task_id}: malformed slot-report row")
            eligible = {}
            for attempt in ATTEMPTS:
                details = row.get(attempt)
                if not isinstance(details, dict):
                    raise ValueError(f"{task_id}: missing {attempt} slot details")
                reason = str(details.get("reason") or "").strip().lower()
                keep = details.get("keep")
                if not isinstance(keep, bool) or not reason:
                    raise ValueError(f"{task_id}: malformed {attempt} slot details")
                eligible[attempt] = (
                    (only_attempt is None or attempt == only_attempt)
                    and not keep
                    and reason in eligible_reasons
                )
            task_output.append(eligible)
        output[task_id] = task_output
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot-report", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--include-low-occurrence", action="store_true")
    parser.add_argument("--only-attempt", choices=ATTEMPTS)
    args = parser.parse_args()
    if any(action.dest == "solutions" for action in parser._actions):
        raise SystemExit("eligibility builder must not accept solutions")

    challenges = load(args.challenges)
    eligible = build_eligible_slots(
        load(args.slot_report),
        challenges,
        include_low_occurrence=args.include_low_occurrence,
        only_attempt=args.only_attempt,
    )
    atomic_json(args.output, eligible)
    rows = [row for task_rows in eligible.values() for row in task_rows]
    atomic_json(
        args.receipt,
        {
            "protocol": "nvarc-hard-missing-slots-for-llada-v1",
            "slot_report_sha256": sha256(args.slot_report),
            "challenges_sha256": sha256(args.challenges),
            "eligible_slots_sha256": sha256(args.output),
            "task_count": len(challenges),
            "query_count": len(rows),
            "eligible_attempt_1_count": sum(row["attempt_1"] for row in rows),
            "eligible_attempt_2_count": sum(row["attempt_2"] for row in rows),
            "eligible_task_count": sum(any(any(row.values()) for row in task_rows) for task_rows in eligible.values()),
            "eligible_reasons": sorted(
                HARD_MISSING_REASONS
                | ({LOW_OCCURRENCE_REASON} if args.include_low_occurrence else set())
            ),
            "only_attempt": args.only_attempt,
            "low_occurrence_slots_are_eligible": args.include_low_occurrence,
            "solution_argument_supported": False,
            "test_outputs_used": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
