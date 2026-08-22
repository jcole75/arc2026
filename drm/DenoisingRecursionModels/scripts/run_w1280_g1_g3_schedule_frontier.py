#!/usr/bin/env python3
"""Prioritized W1280 g1/g3 TTT scheduler frontier on frozen holdout30 data."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import run_local_w1280_nested_group_ttt_frontier as frontier


ARMS = (
    # Establish the exact g1 control first, then test the user's no-warmup ideas.
    (1, 467, "cosine_warmup", 6e-5, 0.1, "cosine", 1 / 7),
    (1, 467, "constant3e5_nowarm", 3e-5, 1.0, "constant", 0.0),
    (1, 467, "linear6e5_nowarm", 6e-5, 0.1, "linear", 0.0),
    (1, 467, "constant6e5_nowarm", 6e-5, 1.0, "constant", 0.0),
    (1, 467, "cosine6e5_nowarm", 6e-5, 0.1, "cosine", 0.0),
)


def write_status(results: list[dict], state: str) -> None:
    payload = {
        "state": state,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checkpoint": str(frontier.CHECKPOINT),
        "frozen_run": str(frontier.FROZEN_RUN),
        "results": results,
    }
    frontier.write_json(frontier.RUN_ROOT / "schedule_frontier.json", payload)


def main() -> int:
    frontier.validate_preflight()
    frontier.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    write_status(results, "running_g1")
    def execute(arm: tuple) -> dict:
        group, steps, label, lr, floor, schedule, warmup = arm
        return frontier.run_arm(
            group,
            steps,
            phase="g1_schedule_frontier",
            schedule_label=label,
            lr=lr,
            lr_min_ratio=floor,
            lr_schedule=schedule,
            warmup_fraction=warmup,
        )

    # Each W1280 taskwise arm occupies only about 9 GiB on a 96 GiB GH200.
    # Run independent scheduler arms concurrently while preserving batch 12.
    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        futures = [pool.submit(execute, arm) for arm in ARMS]
        for future in as_completed(futures):
            results.append(future.result())
            write_status(results, "running_g1")

    # Transfer the two best no-warmup schedules to g3. This tests whether the
    # scheduler effect generalizes without spending GH200 time on weak arms.
    treatments = [row for row in results if row["warmup_fraction"] == 0.0]
    selected = sorted(
        treatments,
        key=lambda row: (row["official_points"], row["top2_query_hits"]),
        reverse=True,
    )[:2]
    write_status(results, "running_g3_transfer")
    transfer_arms = [
        (
            3,
            1400,
            source["label"].split("_", 3)[-1],
            source["lr"],
            source["lr_min_ratio"],
            source["lr_schedule"],
            source["warmup_fraction"],
        )
        for source in selected
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, arm) for arm in transfer_arms]
        for future in as_completed(futures):
            row = future.result()
            row["phase"] = "g3_schedule_transfer"
            results.append(row)
            write_status(results, "running_g3_transfer")

    write_status(results, "complete")
    (frontier.RUN_ROOT / "COMPLETE").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
