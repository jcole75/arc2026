#!/usr/bin/env python3
"""Host-only official score curves for immutable notebook checkpoints.

This reads no running solver state and never selects candidates. Each point
scores the submission actually observed, including regressions. Downloaded
observations are usable before a terminal receipt, without claiming completion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from score_opencode_kaggle_l4_diagnostic import (
    _candidate, _validate_solutions, _validate_submission,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("invalid clock value")
    return float(value)


def build_curve(panel_path, solutions_path, observations_path, *, panel_sha256, started_unix):
    panel_raw = panel_path.read_bytes()
    if digest(panel_raw) != panel_sha256:
        raise ValueError("panel hash mismatch")
    panel = json.loads(panel_raw)
    if not isinstance(panel, dict) or not panel:
        raise ValueError("empty or invalid panel")
    counts = {}
    for task_id, task in panel.items():
        queries = task.get("test")
        if not isinstance(queries, list) or not queries or any(set(q) != {"input"} for q in queries):
            raise ValueError("panel queries must be nonempty and label-free")
        counts[task_id] = len(queries)
    solution_raw = solutions_path.read_bytes()
    targets = _validate_solutions(json.loads(solution_raw), task_ids=list(panel), query_counts=counts)
    started = finite(started_unix)
    observation_raw = observations_path.read_bytes()
    points = []
    previous_observed = started
    for line in observation_raw.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("query_labels_read") is not False:
            raise ValueError("observation does not attest label-free capture")
        observed = finite(event["observed_unix"])
        if observed < previous_observed:
            raise ValueError("observations are not chronological")
        if abs(finite(event["startup_inclusive_observed_seconds"]) - (observed-started)) > 0.01:
            raise ValueError("observation startup clock mismatch")
        name = event["submission_file"]
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("snapshot must be adjacent to observations")
        payload = json.loads((observations_path.parent / name).read_bytes())
        if digest(canonical(payload)) != event["submission_sha256"]:
            raise ValueError("snapshot hash mismatch")
        rows, _ = _validate_submission(payload, task_ids=list(panel), query_counts=counts)
        p1 = p2 = 0.0
        for task_id, expected in targets.items():
            predicted = rows.get(task_id, [])
            for index, target in enumerate(expected):
                row = predicted[index] if index < len(predicted) else {}
                first = _candidate(row.get("attempt_1"))
                second = _candidate(row.get("attempt_2"))
                p1 += (first == target) / counts[task_id]
                p2 += (first == target or second == target) / counts[task_id]
        checkpoint = event.get("checkpoint_unix")
        if checkpoint is not None:
            checkpoint = finite(checkpoint)
            if not started <= checkpoint <= observed:
                raise ValueError("checkpoint lies outside startup/observation interval")
        points.append({
            "startup_inclusive_seconds": (checkpoint if checkpoint is not None else observed) - started,
            "observed_startup_inclusive_seconds": observed-started,
            "time_basis": "hash-bound runner checkpoint" if checkpoint is not None else "poll observation; availability upper bound",
            "top1_points": p1, "top2_points": p2,
            "top1_percent": 100*p1/len(panel), "top2_percent": 100*p2/len(panel),
            "submission_sha256": event["submission_sha256"],
            "checkpoint_sequence": event.get("checkpoint_sequence"),
        })
        previous_observed = observed
    return {
        "schema": "opencode-host-observed-score-curve-v1",
        "task_count": len(panel), "query_count": sum(counts.values()),
        "started_unix": started, "points": points,
        "run_completion_claimed": False,
        "selection": "none; actual submissions scored without cumulative maximum or oracle union",
        "coverage_note": "Full-shape placeholders are not proof of task completion.",
        "source_sha256": {"panel": digest(panel_raw), "solutions": digest(solution_raw),
                          "observations": digest(observation_raw), "scorer": digest(Path(__file__).read_bytes())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--started-unix", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_curve(args.panel, args.solutions, args.observations,
                         panel_sha256=args.panel_sha256, started_unix=args.started_unix)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "points": len(result["points"])}))


if __name__ == "__main__":
    main()
