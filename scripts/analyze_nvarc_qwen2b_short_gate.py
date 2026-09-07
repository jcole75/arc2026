#!/usr/bin/env python3
"""Select a preregistered batch-16 TTT recipe from the short development gate."""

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


def selection_key(arm: dict[str, Any]) -> tuple[float, float, float, float]:
    """Higher exact/cell/throughput and lower peak memory win, in that order."""
    return (
        float(arm["exact_task_count"]),
        float(arm["macro_best_attempt_cell_accuracy"]),
        float(arm["ttt_examples_per_second"]),
        -float(arm["max_ttt_peak_allocated_bytes"]),
    )


def select(analysis: dict[str, Any]) -> dict[str, Any]:
    complete = bool(analysis.get("frontier_complete"))
    arms = analysis.get("arms", [])
    batch1 = [arm for arm in arms if int(arm["train_batch_size"]) == 1]
    batch16 = [arm for arm in arms if int(arm["train_batch_size"]) == 16]
    selected = max(batch16, key=selection_key) if batch16 else None
    selected_no_id = max(
        (arm for arm in batch16 if not bool(arm["prompt_enabled"])),
        key=selection_key,
        default=None,
    )
    selected_factorized = max(
        (arm for arm in batch16 if bool(arm["prompt_enabled"])),
        key=selection_key,
        default=None,
    )
    selected_batch1_no_id = max(
        (arm for arm in batch1 if not bool(arm["prompt_enabled"])),
        key=selection_key,
        default=None,
    )
    selected_batch1_factorized = max(
        (arm for arm in batch1 if bool(arm["prompt_enabled"])),
        key=selection_key,
        default=None,
    )
    selected_batch1_factorized_projection = max(
        (
            arm
            for arm in batch1
            if bool(arm["prompt_enabled"])
            and arm.get("conditioning_checkpoint") is not None
        ),
        key=selection_key,
        default=None,
    )
    best_batch1 = max(batch1, key=selection_key) if batch1 else None
    exact_preserved = (
        selected is not None
        and best_batch1 is not None
        and int(selected["exact_task_count"]) >= int(best_batch1["exact_task_count"])
    )
    status = "complete" if complete and selected is not None and best_batch1 is not None else "insufficient"
    return {
        "status": status,
        "selection_policy": (
            "among fixed-64-example batch-16 arms: exact tasks, macro best-attempt cell "
            "accuracy, examples/s, then lower peak VRAM; batch-1 is reference only"
        ),
        "best_batch1_reference": best_batch1,
        "selected_batch1_no_id": selected_batch1_no_id,
        "selected_batch1_factorized": selected_batch1_factorized,
        "selected_batch1_factorized_projection": selected_batch1_factorized_projection,
        "selected_batch16": selected,
        "selected_batch16_no_id": selected_no_id,
        "selected_batch16_factorized": selected_factorized,
        "batch16_exact_preserved_on_gate": exact_preserved,
        "batch16_ttt_speedup_vs_reference": (
            float(selected["ttt_examples_per_second"])
            / float(best_batch1["ttt_examples_per_second"])
            if selected is not None and best_batch1 is not None
            else None
        ),
    }


def main() -> int:
    args = parse_args()
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    result = select(analysis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
