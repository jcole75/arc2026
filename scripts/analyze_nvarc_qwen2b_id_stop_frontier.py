#!/usr/bin/env python3
"""Select the task-ID learning horizon independently of the LoRA horizon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def key(arm: dict[str, Any]) -> tuple[float, float, float, float]:
    task_count = max(1, int(arm["task_count"]))
    prompt_updates_per_task = int(arm.get("prompt_optimizer_updates", 0)) / task_count
    return (
        float(arm["exact_task_count"]),
        float(arm["macro_best_attempt_cell_accuracy"]),
        -prompt_updates_per_task,
        float(arm["ttt_examples_per_second"]),
    )


def select(analysis: dict[str, Any]) -> dict[str, Any]:
    arms = analysis.get("arms", [])
    controls = [arm for arm in arms if not arm["prompt_enabled"]]
    id_arms = [arm for arm in arms if arm["prompt_enabled"]]
    shared = [arm for arm in id_arms if arm["mode"] == "shared"]
    factorized = [arm for arm in id_arms if arm["mode"] == "factorized"]
    status = "complete" if analysis.get("frontier_complete") and controls and shared and factorized else "insufficient"
    best_control = max(controls, key=key) if controls else None
    best_shared = max(shared, key=key) if shared else None
    best_factorized = max(factorized, key=key) if factorized else None
    best_id = max(id_arms, key=key) if id_arms else None
    return {
        "status": status,
        "selection_policy": (
            "exact tasks, macro best-attempt cell accuracy, fewer ID updates, then TTT examples/s; "
            "LoRA remains fixed at 64 updates in every arm"
        ),
        "best_no_id_control": best_control,
        "best_shared_id": best_shared,
        "best_factorized_id": best_factorized,
        "best_id": best_id,
        "id_exact_delta_vs_no_id": (
            int(best_id["exact_task_count"]) - int(best_control["exact_task_count"])
            if best_id is not None and best_control is not None
            else None
        ),
        "id_macro_cell_delta_vs_no_id": (
            float(best_id["macro_best_attempt_cell_accuracy"])
            - float(best_control["macro_best_attempt_cell_accuracy"])
            if best_id is not None and best_control is not None
            else None
        ),
    }


def main() -> int:
    args = parse_args()
    result = select(json.loads(args.analysis.read_text(encoding="utf-8")))
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
