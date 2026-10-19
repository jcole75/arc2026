#!/usr/bin/env python3
"""Poll one Kaggle ARC submission and bound its submission-to-completion time.

This process records an initial status now, waits before active polling, then
polls at a fixed interval until Kaggle reports a terminal status. Runtime bounds
use the last observed pending status and first observed terminal status.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "arc-prize-2026-arc-agi-2"
TERMINAL = {"COMPLETE", "ERROR", "FAILED", "CANCELLED", "CANCELED"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def kaggle_rows() -> list[dict]:
    command = [sys.executable, "-m", "kaggle", "competitions", "submissions",
               COMPETITION, "--format", "json", "--page-size", "200"]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                            timeout=90, check=True)
    rows = json.loads(result.stdout)
    if not isinstance(rows, list):
        raise ValueError("Kaggle submissions response is not a list")
    return rows


def find_submission(submission_id: str) -> dict:
    matches = [row for row in kaggle_rows() if str(row.get("ref")) == submission_id]
    if len(matches) != 1:
        raise LookupError(f"expected one row for submission {submission_id}; found {len(matches)}")
    return matches[0]


def normalized_status(value: object) -> str:
    return str(value or "UNKNOWN").rsplit(".", 1)[-1].upper()


def submission_time(row: dict) -> datetime | None:
    value = row.get("date")
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True) + "\n")
        stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-id", required=True)
    parser.add_argument("--initial-delay-seconds", type=int, default=10_800)
    parser.add_argument("--interval-seconds", type=int, default=600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.initial_delay_seconds < 0 or args.interval_seconds < 60:
        parser.error("delay must be nonnegative and polling interval at least 60 seconds")
    output = args.output or ROOT / "work" / f"kaggle_submission_monitor_{args.submission_id}" / "events.jsonl"
    started = utc_now()
    try:
        row = find_submission(args.submission_id)
    except Exception as exc:
        append_event(output, {"event": "initial_lookup_error", "time_utc": utc_now().isoformat(),
                              "error": f"{type(exc).__name__}: {exc}"})
        raise
    submitted = submission_time(row)
    status = normalized_status(row.get("status"))
    last_pending = started if status == "PENDING" else None
    append_event(output, {"event": "monitor_started", "time_utc": started.isoformat(),
        "submission_id": args.submission_id, "description": row.get("description"),
        "submission_date_utc": submitted.isoformat() if submitted else None,
        "initial_status": status, "initial_delay_seconds": args.initial_delay_seconds,
        "poll_interval_seconds": args.interval_seconds})

    if status in TERMINAL:
        append_event(output, {"event": "already_terminal", "time_utc": started.isoformat(),
                              "status": status, "public_score": row.get("publicScore")})
        return 0

    next_poll = time.monotonic() + args.initial_delay_seconds
    while True:
        time.sleep(max(0.0, next_poll - time.monotonic()))
        observed = utc_now()
        try:
            row = find_submission(args.submission_id)
            status = normalized_status(row.get("status"))
            append_event(output, {"event": "poll", "time_utc": observed.isoformat(),
                "submission_id": args.submission_id, "status": status,
                "public_score": row.get("publicScore"), "private_score": row.get("privateScore")})
        except Exception as exc:
            append_event(output, {"event": "poll_error", "time_utc": observed.isoformat(),
                "submission_id": args.submission_id, "error": f"{type(exc).__name__}: {exc}"})
            next_poll += args.interval_seconds
            continue

        if status == "PENDING":
            last_pending = observed
        if status in TERMINAL:
            submitted = submission_time(row) or submitted
            if submitted is not None:
                lower = max(0.0, ((last_pending or started) - submitted).total_seconds())
                upper = max(lower, (observed - submitted).total_seconds())
                estimate = (lower + upper) / 2
            else:
                lower = upper = estimate = None
            append_event(output, {"event": "terminal_estimate", "time_utc": observed.isoformat(),
                "status": status, "submission_date_utc": submitted.isoformat() if submitted else None,
                "last_pending_observed_utc": last_pending.isoformat() if last_pending else None,
                "terminal_first_observed_utc": observed.isoformat(),
                "runtime_lower_bound_seconds": lower, "runtime_upper_bound_seconds": upper,
                "runtime_midpoint_estimate_seconds": estimate,
                "runtime_estimate_includes_queue_time": True,
                "public_score": row.get("publicScore"), "private_score": row.get("privateScore")})
            return 0
        next_poll += args.interval_seconds


if __name__ == "__main__":
    raise SystemExit(main())
