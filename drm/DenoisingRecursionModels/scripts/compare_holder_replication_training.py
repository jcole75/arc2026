#!/usr/bin/env python3
"""Compare training health for the two static-Holder seeds without eval labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "rl/reward",
    "rl/cell_accuracy",
    "rl/decoded_exact",
    "rl/active_group_fraction",
    "rl/exact_all_wrong_group_fraction",
    "rl/exact_mixed_group_fraction",
    "rl/group_reward_std",
    "rl/holder_cell_log_ratio_std",
    "rl/holder_weight_ess_fraction",
    "rl/holder_weight_entropy",
    "rl/token_entropy",
    "train/grad_norm",
    "train/sft_loss",
    "train/steps_per_second",
    "train/max_cuda_memory_reserved_gib",
)


def _read(path: Path, *, expected_steps: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) != expected_steps:
        raise ValueError(
            f"training row count mismatch for {path}: "
            f"expected={expected_steps} actual={len(rows)}"
        )
    if [int(row["step"]) for row in rows] != list(range(1, expected_steps + 1)):
        raise ValueError(f"non-contiguous rollout steps in {path}")
    if [int(row["train/optimizer_updates"]) for row in rows] != [
        4 * step for step in range(1, expected_steps + 1)
    ]:
        raise ValueError(f"unexpected Holder optimizer-update schedule in {path}")
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite {metric} in {path}")
    if not all(float(row["rl/active_group_fraction"]) > 0 for row in rows):
        raise ValueError(f"inactive Holder group in {path}")
    if not all(float(row["rl/holder_p"]) == 2.0 for row in rows):
        raise ValueError(f"training file is not static Holder p=+2: {path}")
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
    original_path: Path,
    replication_path: Path,
    *,
    expected_steps: int = 50,
    window_size: int = 10,
) -> dict[str, Any]:
    if expected_steps <= 0 or window_size <= 0 or expected_steps % window_size:
        raise ValueError("expected steps must be positive and divisible by window size")
    original = _read(original_path, expected_steps=expected_steps)
    replication = _read(replication_path, expected_steps=expected_steps)
    metrics: dict[str, Any] = {}
    for metric in METRICS:
        first = [float(row[metric]) for row in original]
        second = [float(row[metric]) for row in replication]
        windows = []
        for start in range(0, expected_steps, window_size):
            stop = start + window_size
            first_mean = statistics.fmean(first[start:stop])
            second_mean = statistics.fmean(second[start:stop])
            windows.append(
                {
                    "steps": [start + 1, stop],
                    "original_mean": first_mean,
                    "replication_mean": second_mean,
                    "replication_minus_original": second_mean - first_mean,
                }
            )
        metrics[metric] = {
            "original": _stats(first),
            "replication": _stats(second),
            "replication_minus_original_mean": (
                statistics.fmean(second) - statistics.fmean(first)
            ),
            "windows": windows,
        }
    return {
        "schema_version": 1,
        "status": "pass",
        "protocol": "label-free static Holder p=+2 training-seed health comparison",
        "expected_rollout_steps": expected_steps,
        "expected_optimizer_updates": expected_steps * 4,
        "window_size": window_size,
        "original": str(original_path),
        "replication": str(replication_path),
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--replication", type=Path, required=True)
    parser.add_argument("--expected-steps", type=int, default=50)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        args.original,
        args.replication,
        expected_steps=args.expected_steps,
        window_size=args.window_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
