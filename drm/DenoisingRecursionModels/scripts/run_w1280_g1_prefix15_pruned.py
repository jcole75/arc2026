#!/usr/bin/env python3
"""Resume the two g1 scheduler leaders selected on the fixed prefix15."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import run_local_w1280_nested_group_ttt_frontier as frontier


G1_FINALISTS = (
    (1, 467, "constant6e5_nowarm", 6e-5, 1.0, "constant", 0.0),
    (1, 467, "cosine6e5_nowarm", 6e-5, 0.1, "cosine", 0.0),
)


def execute(arm: tuple, phase: str) -> dict:
    group, steps, label, lr, floor, schedule, warmup = arm
    return frontier.run_arm(
        group,
        steps,
        phase=phase,
        schedule_label=label,
        lr=lr,
        lr_min_ratio=floor,
        lr_schedule=schedule,
        warmup_fraction=warmup,
    )


def write_status(results: list[dict], state: str) -> None:
    frontier.write_json(
        frontier.RUN_ROOT / "prefix15_pruned_frontier.json",
        {
            "state": state,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "selection": "top two official task-macro arms on cohorts 0-14",
            "results": results,
        },
    )


def main() -> int:
    frontier.validate_preflight()
    results: list[dict] = []
    write_status(results, "resuming_g1_finalists")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, arm, "g1_prefix15_finalist") for arm in G1_FINALISTS]
        for future in as_completed(futures):
            results.append(future.result())
            write_status(results, "resuming_g1_finalists")

    transfer = [(3, 1400, *arm[2:]) for arm in G1_FINALISTS]
    write_status(results, "running_g3_transfer")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, arm, "g3_schedule_transfer") for arm in transfer]
        for future in as_completed(futures):
            results.append(future.result())
            write_status(results, "running_g3_transfer")
    write_status(results, "complete")
    (frontier.RUN_ROOT / "COMPLETE").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
