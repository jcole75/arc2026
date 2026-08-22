#!/usr/bin/env python3
"""Build an atomic audit report for a monitored Qwen GH200 campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


def _timestamp(value: str) -> float:
    return datetime.fromisoformat(value).timestamp()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value: str, cast: type[int] | type[float]) -> int | float | None:
    try:
        return cast(value)
    except (TypeError, ValueError):
        return None


def _run_evidence(path: Path) -> dict[str, Any]:
    markers = [name for name in ("QUEUED", "STARTED", "COMPLETE", "FAILED") if (path / name).exists()]
    artifacts: dict[str, Any] = {}
    for relative in (
        "PROVENANCE_START.txt",
        "PROVENANCE.txt",
        "DATA_SEPARATION_AUDIT.json",
        "adapter/base_eval.json",
        "adapter/training_checkpoint.json",
        "adapter/run.json",
        "adapter/score_report.json",
        "r16_vs_r32_paired.json",
        "run.log",
        "queue.log",
    ):
        artifact = path / relative
        if artifact.is_file():
            artifacts[relative] = {
                "bytes": artifact.stat().st_size,
                "sha256": _sha256(artifact),
            }
    return {"path": str(path), "markers": markers, "artifacts": artifacts}


def build_report(
    status_path: Path,
    events_path: Path,
    start_epoch: int,
    deadline_epoch: int,
    run_paths: list[Path],
) -> dict[str, Any]:
    with status_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"no status rows in {status_path}")

    epochs = [_timestamp(row["timestamp"]) for row in rows]
    gaps = [right - left for left, right in zip(epochs, epochs[1:])]
    pids = [row["gpu_pid"].strip() for row in rows]
    memories = [_number(row["memory_mib"], int) for row in rows]
    utilizations = [_number(row["utilization_pct"], int) for row in rows]
    powers = [_number(row["power_w"], float) for row in rows]
    active_runs = Counter(row["active_run"].strip() for row in rows if row["active_run"].strip())
    pid_transitions = sum(left != right for left, right in zip(pids, pids[1:]))
    events_text = events_path.read_text() if events_path.is_file() else ""

    return {
        "format_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(),
        "campaign": {
            "start_epoch": start_epoch,
            "deadline_epoch": deadline_epoch,
            "requested_seconds": deadline_epoch - start_epoch,
            "holdout30_role": "evaluation-only",
        },
        "telemetry": {
            "status_path": str(status_path),
            "status_sha256": _sha256(status_path),
            "events_path": str(events_path),
            "events_sha256": _sha256(events_path) if events_path.is_file() else None,
            "sample_count": len(rows),
            "first_timestamp": rows[0]["timestamp"],
            "last_timestamp": rows[-1]["timestamp"],
            "sampled_span_seconds": epochs[-1] - epochs[0],
            "maximum_sample_gap_seconds": max(gaps, default=0.0),
            "samples_with_gpu_pid": sum(bool(value) for value in pids),
            "samples_without_gpu_pid": sum(not value for value in pids),
            "samples_with_nonzero_memory": sum(value is not None and value > 0 for value in memories),
            "samples_with_nonzero_utilization": sum(
                value is not None and value > 0 for value in utilizations
            ),
            "samples_with_nonzero_power": sum(value is not None and value > 0 for value in powers),
            "pid_transitions": pid_transitions,
            "active_run_sample_counts": dict(active_runs),
            "idle_alert_count": events_text.count("ALERT gpu idle"),
            "deadline_marker_present": "monitor reached deadline" in events_text,
        },
        "runs": [_run_evidence(path) for path in run_paths],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--start-epoch", type=int, required=True)
    parser.add_argument("--deadline-epoch", type=int, required=True)
    parser.add_argument("--run", action="append", default=[], type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = build_report(args.status, args.events, args.start_epoch, args.deadline_epoch, args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
