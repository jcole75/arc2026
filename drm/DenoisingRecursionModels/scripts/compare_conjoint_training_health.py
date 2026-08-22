#!/usr/bin/env python3
"""Compare matched treatment/control conjoint training-health reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _compare_means(
    treatment: dict[str, Any], control: dict[str, Any]
) -> dict[str, dict[str, float]]:
    shared = sorted(set(treatment).intersection(control))
    return {
        metric: {
            "treatment": float(treatment[metric]),
            "control": float(control[metric]),
            "treatment_minus_control": float(treatment[metric])
            - float(control[metric]),
        }
        for metric in shared
        if isinstance(treatment[metric], (int, float))
        and not isinstance(treatment[metric], bool)
        and isinstance(control[metric], (int, float))
        and not isinstance(control[metric], bool)
    }


def compare_reports(
    treatment: dict[str, Any], control: dict[str, Any]
) -> dict[str, Any]:
    """Join two complete reports on exact fixed-window boundaries."""

    for key in ("start_step", "latest_step", "milestone_steps", "trailing_steps"):
        if treatment.get(key) != control.get(key):
            raise ValueError(f"treatment/control mismatch for {key}")
    treatment_milestones = treatment.get("milestones", [])
    control_milestones = control.get("milestones", [])
    if len(treatment_milestones) != len(control_milestones):
        raise ValueError("treatment/control milestone counts differ")

    milestones: list[dict[str, Any]] = []
    for treatment_row, control_row in zip(
        treatment_milestones, control_milestones, strict=True
    ):
        for key in ("start_exclusive", "target_end_step", "complete"):
            if treatment_row.get(key) != control_row.get(key):
                raise ValueError(
                    f"treatment/control milestone mismatch for {key}"
                )
        if treatment_row.get("complete") is not True:
            raise ValueError("comparison requires complete milestone windows")
        milestones.append(
            {
                "start_exclusive": treatment_row["start_exclusive"],
                "end_inclusive": treatment_row["target_end_step"],
                "treatment_logged_points": treatment_row["logged_points"],
                "control_logged_points": control_row["logged_points"],
                "metrics": _compare_means(
                    treatment_row.get("means", {}),
                    control_row.get("means", {}),
                ),
            }
        )

    return {
        "schema_version": 1,
        "treatment_arm": treatment.get("arm"),
        "control_arm": control.get("arm"),
        "start_step": treatment["start_step"],
        "latest_step": treatment["latest_step"],
        "milestone_steps": treatment["milestone_steps"],
        "milestones": milestones,
        "early_window": _compare_means(
            treatment["early_window"]["means"],
            control["early_window"]["means"],
        ),
        "late_window": _compare_means(
            treatment["late_window"]["means"],
            control["late_window"]["means"],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_reports(
        json.loads(args.treatment.read_text()),
        json.loads(args.control.read_text()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
