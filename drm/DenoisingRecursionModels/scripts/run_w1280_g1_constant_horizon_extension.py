#!/usr/bin/env python3
"""Evaluate the upper g1 horizon under the winning constant/no-warmup recipe."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import run_local_w1280_nested_group_ttt_frontier as frontier


ARMS = (
    (1, 600, "constant6e5_nowarm", 6e-5, 1.0, "constant", 0.0),
    (1, 800, "constant6e5_nowarm", 6e-5, 1.0, "constant", 0.0),
    (1, 1000, "constant6e5_nowarm", 6e-5, 1.0, "constant", 0.0),
)


def execute(arm: tuple) -> dict:
    group, steps, label, lr, floor, schedule, warmup = arm
    return frontier.run_arm(
        group,
        steps,
        phase="g1_constant_horizon_extension",
        schedule_label=label,
        lr=lr,
        lr_min_ratio=floor,
        lr_schedule=schedule,
        warmup_fraction=warmup,
    )


def write_status(results: list[dict], state: str) -> None:
    frontier.write_json(
        frontier.RUN_ROOT / "g1_constant_horizon_extension.json",
        {
            "state": state,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "design": (
                "Fresh matched runs from the W1280 1.6M checkpoint; constant 6e-5, "
                "no warmup, batch 12, dynamic D4/color/translation augmentation."
            ),
            "results": results,
        },
    )


def main() -> int:
    frontier.validate_preflight()
    results: list[dict] = []
    write_status(results, "running")
    # Two concurrent cohort workers already saturate the GH200 in this protocol.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, arm) for arm in ARMS]
        for future in as_completed(futures):
            results.append(future.result())
            write_status(results, "running")
    write_status(results, "complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
