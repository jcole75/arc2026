#!/usr/bin/env python3
"""Compare matched geometric and static Holder training without eval labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any

from scripts.analyze_holder_seed_factorial import MATCHED_TRAINING_FIELDS
from scripts.compare_holder_replication_training import METRICS


def _read_rows(path: Path, *, holder_p: float, expected_steps: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) != expected_steps:
        raise ValueError(f"training row count mismatch: {path}")
    if [int(row["step"]) for row in rows] != list(range(1, expected_steps + 1)):
        raise ValueError(f"non-contiguous rollout steps: {path}")
    if [int(row["train/optimizer_updates"]) for row in rows] != [
        4 * step for step in range(1, expected_steps + 1)
    ]:
        raise ValueError(f"unexpected optimizer-update schedule: {path}")
    for row in rows:
        if float(row["rl/holder_p"]) != holder_p:
            raise ValueError(f"wrong Holder power in {path}")
        if float(row["rl/active_group_fraction"]) <= 0:
            raise ValueError(f"inactive Holder group in {path}")
        if not all(math.isfinite(float(row[metric])) for metric in METRICS):
            raise ValueError(f"non-finite training metric in {path}")
    return rows


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "last": values[-1],
    }


def compare(
    geometric_root: Path,
    static_root: Path,
    *,
    expected_seed: int = 820181,
    expected_steps: int = 50,
    window_size: int = 10,
) -> dict[str, Any]:
    if expected_steps <= 0 or window_size <= 0 or expected_steps % window_size:
        raise ValueError("expected steps must be positive and divisible by window size")
    geometric_meta = json.loads((geometric_root / "arm/rl_run.json").read_text())
    static_meta = json.loads((static_root / "arm/rl_run.json").read_text())
    for field in MATCHED_TRAINING_FIELDS:
        if geometric_meta[field] != static_meta[field]:
            raise ValueError(f"matched training field drift: {field}")
    if int(geometric_meta["seed"]) != expected_seed:
        raise ValueError("unexpected geometric training seed")
    if int(static_meta["seed"]) != expected_seed:
        raise ValueError("unexpected static training seed")
    if not (
        float(geometric_meta["holder_p_start"])
        == float(geometric_meta["holder_p_end"])
        == 0.0
    ):
        raise ValueError("geometric arm is not static p=0")
    if not (
        float(static_meta["holder_p_start"])
        == float(static_meta["holder_p_end"])
        == 2.0
    ):
        raise ValueError("static arm is not static p=2")

    geometric = _read_rows(
        geometric_root / "arm/training_metrics.jsonl",
        holder_p=0.0,
        expected_steps=expected_steps,
    )
    static = _read_rows(
        static_root / "arm/training_metrics.jsonl",
        holder_p=2.0,
        expected_steps=expected_steps,
    )
    metrics: dict[str, Any] = {}
    for metric in METRICS:
        left = [float(row[metric]) for row in geometric]
        right = [float(row[metric]) for row in static]
        windows = []
        for start in range(0, expected_steps, window_size):
            stop = start + window_size
            geometric_mean = statistics.fmean(left[start:stop])
            static_mean = statistics.fmean(right[start:stop])
            windows.append({
                "steps": [start + 1, stop],
                "geometric_mean": geometric_mean,
                "static_mean": static_mean,
                "static_minus_geometric": static_mean - geometric_mean,
            })
        metrics[metric] = {
            "geometric": _stats(left),
            "static": _stats(right),
            "static_minus_geometric_mean": statistics.fmean(right) - statistics.fmean(left),
            "windows": windows,
        }
    return {
        "schema_version": 1,
        "status": "pass",
        "protocol": "label-free matched-seed geometric-p0 versus static-p2 Holder training comparison",
        "seed": expected_seed,
        "rollout_steps": expected_steps,
        "optimizer_updates": expected_steps * 4,
        "window_size": window_size,
        "matched_training_fields": list(MATCHED_TRAINING_FIELDS),
        "geometric_root": str(geometric_root),
        "static_root": str(static_root),
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometric-run", type=Path, required=True)
    parser.add_argument("--static-run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=820181)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.geometric_run, args.static_run, expected_seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
