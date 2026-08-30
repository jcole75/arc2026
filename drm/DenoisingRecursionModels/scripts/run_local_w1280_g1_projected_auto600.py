#!/usr/bin/env python3
"""Run the projected g1x600 control with an exact optimizer-step budget."""

from __future__ import annotations

import json
import os

import run_local_w1280_nested_group_ttt_frontier as frontier


def main() -> int:
    frontier.validate_preflight()
    os.environ["DRM_TTT_ADAPT_EPOCHS"] = "auto"
    result = frontier.run_arm(
        1,
        600,
        phase="projected_g1_extension_exact_step",
        schedule_label="cosine_warmup_autoepochs",
        lr=6e-5,
        lr_min_ratio=0.1,
        lr_schedule="cosine",
        warmup_fraction=1 / 7,
    )
    report = json.loads(
        (frontier.RUN_ROOT / result["label"] / "output" / "run_report.json").read_text()
    )
    mismatches = {
        label: cohort.get("estimated_optimizer_steps")
        for label, cohort in report["cohorts"].items()
        if cohort.get("effective_max_steps") != 600
        or cohort.get("estimated_optimizer_steps") != 600
    }
    if mismatches:
        raise RuntimeError(f"local projected g1x600 step-budget mismatch: {mismatches}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
