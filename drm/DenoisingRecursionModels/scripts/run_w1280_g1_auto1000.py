#!/usr/bin/env python3
"""Run an exact 1,000-step g1 TTT arm with automatically sized epochs."""

from __future__ import annotations

import json
import os
import time

import run_local_w1280_nested_group_ttt_frontier as frontier


def main() -> int:
    frontier.validate_preflight()
    # max_steps is the experimental variable. Auto-size the loader horizon so
    # small-support tasks cannot terminate before reaching that step budget.
    os.environ["DRM_TTT_ADAPT_EPOCHS"] = "auto"
    status_path = frontier.RUN_ROOT / "g1_auto1000.json"
    frontier.write_json(
        status_path,
        {
            "state": "running",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "requested_optimizer_steps_per_task": 1000,
            "epoch_mode": "auto",
            "results": [],
        },
    )
    result = frontier.run_arm(
        1,
        1000,
        phase="g1_exact_step_horizon",
        schedule_label="constant6e5_nowarm_autoepochs",
        lr=6e-5,
        lr_min_ratio=1.0,
        lr_schedule="constant",
        warmup_fraction=0.0,
    )
    report = json.loads(
        (frontier.RUN_ROOT / result["label"] / "output" / "run_report.json").read_text()
    )
    mismatches = {
        label: cohort.get("estimated_optimizer_steps")
        for label, cohort in report["cohorts"].items()
        if cohort.get("effective_max_steps") != 1000
        or cohort.get("estimated_optimizer_steps") != 1000
    }
    if mismatches:
        raise RuntimeError(f"g1 auto1000 step-budget mismatch: {mismatches}")
    frontier.write_json(
        status_path,
        {
            "state": "complete",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "requested_optimizer_steps_per_task": 1000,
            "epoch_mode": "auto",
            "results": [result],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
