#!/usr/bin/env python3
"""Run exact-step g1 horizons with cosine LR and no warmup."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import time

import run_local_w1280_nested_group_ttt_frontier as frontier


HORIZONS = (600, 800, 1000)


def execute(steps: int) -> dict:
    result = frontier.run_arm(
        1,
        steps,
        phase="g1_cosine_nowarm_exact_step_horizon",
        schedule_label="cosine6e5_nowarm_autoepochs",
        lr=6e-5,
        lr_min_ratio=0.1,
        lr_schedule="cosine",
        warmup_fraction=0.0,
    )
    report = json.loads(
        (frontier.RUN_ROOT / result["label"] / "output" / "run_report.json").read_text()
    )
    mismatches = {
        label: cohort.get("estimated_optimizer_steps")
        for label, cohort in report["cohorts"].items()
        if cohort.get("effective_max_steps") != steps
        or cohort.get("estimated_optimizer_steps") != steps
    }
    if mismatches:
        raise RuntimeError(f"g1 cosine step-budget mismatch at {steps}: {mismatches}")
    return result


def write_status(results: list[dict], state: str) -> None:
    frontier.write_json(
        frontier.RUN_ROOT / "g1_cosine_nowarm_horizon.json",
        {
            "state": state,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "requested_optimizer_steps_per_task": list(HORIZONS),
            "epoch_mode": "auto",
            "results": results,
        },
    )


def main() -> int:
    frontier.validate_preflight()
    os.environ["DRM_TTT_ADAPT_EPOCHS"] = "auto"
    results: list[dict] = []
    write_status(results, "running")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, steps) for steps in HORIZONS]
        for future in as_completed(futures):
            results.append(future.result())
            write_status(results, "running")
    write_status(results, "complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
