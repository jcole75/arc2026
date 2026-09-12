#!/usr/bin/env python3
"""Scenario projection for an unchanged OpenCode workload on Kaggle L4x4.

This is a planning calculation, not a hardware emulator or a score predictor.
The ratios are explicitly provisional until paired request traces are collected.
"""

from __future__ import annotations

import argparse
import json


def project(gh_wall_s: float, gh_startup_s: float, l4_startup_s: float,
            gh_decode_tps: float, l4_decode_tps: float) -> dict:
    if min(gh_wall_s, gh_startup_s, l4_startup_s, gh_decode_tps, l4_decode_tps) <= 0:
        raise ValueError("all inputs must be positive")
    if gh_wall_s < gh_startup_s:
        raise ValueError("GH200 wall time cannot be shorter than startup")
    factor = gh_decode_tps / l4_decode_tps
    return {
        "startup_ratio_l4_over_gh200": l4_startup_s / gh_startup_s,
        "batch_output_rate_ratio_gh200_over_l4": factor,
        "projected_l4_wall_seconds": l4_startup_s + (gh_wall_s - gh_startup_s) * factor,
        "formula": "L4 startup + (GH200 wall - GH200 startup) * GH200/L4 matched batch output-rate ratio",
        "status": "scenario_only_matched_short_request_replay; not_validated_for_full_solver_or_score",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gh-wall-s", type=float, required=True)
    parser.add_argument("--gh-startup-s", type=float, default=289.554)
    parser.add_argument("--l4-startup-s", type=float, default=825.575)
    # Warm c16 batch rates include prefill/setup; these are not decode-only or full solver rates.
    parser.add_argument("--gh-decode-tps", type=float, default=642.723)
    parser.add_argument("--l4-decode-tps", type=float, default=134.84)
    args = parser.parse_args()
    print(json.dumps(project(args.gh_wall_s, args.gh_startup_s,
                             args.l4_startup_s, args.gh_decode_tps,
                             args.l4_decode_tps), indent=2))


if __name__ == "__main__":
    main()
