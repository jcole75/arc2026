#!/usr/bin/env python3
"""Run projected-best W1280 group/horizon points on the local RTX 3090."""

from __future__ import annotations

import time

import run_local_w1280_nested_group_ttt_frontier as frontier


ARMS = (
    (3, 1750, "projected_g3_peak"),
    (15, 3300, "quadratic_g15_peak"),
    (1, 600, "projected_g1_extension"),
)


def main() -> int:
    frontier.validate_preflight()
    frontier.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for group_size, steps, phase in ARMS:
        result = frontier.run_arm(group_size, steps, phase=phase)
        results.append(result)
        frontier.write_json(
            frontier.RUN_ROOT / "projected_group_best.json",
            {
                "state": "running",
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "results": results,
            },
        )
    frontier.write_json(
        frontier.RUN_ROOT / "projected_group_best.json",
        {
            "state": "complete",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "results": results,
        },
    )
    (frontier.RUN_ROOT / "COMPLETE").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
