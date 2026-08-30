#!/usr/bin/env python3
"""Evaluate router checkpoints on fixed query-blind ARC train reconstruction."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_rma_reconstruction_utility import summarize_rows  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _cell_id(row: dict[str, Any]) -> str:
    identity = f"{row['result']}\0{row['arm']}\0{row['report']}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
    return f"split{row['split']}_{digest}"


def _training_config(report_path: Path) -> tuple[Path, int]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    config = report["adaptation"]["config"]
    data_path = config["data_paths"]
    if isinstance(data_path, list):
        if len(data_path) != 1:
            raise ValueError("calibration currently requires one training dataset")
        data_path = data_path[0]
    return Path(data_path).resolve(), int(config["seed"])


def build_command(
    row: dict[str, Any],
    output_dir: Path,
    *,
    batch_size: int,
    save_predictions: bool = False,
    save_per_example_losses: bool = False,
    condition: str = "correct",
) -> list[str]:
    report_path = Path(row["report"])
    data_path, seed = _training_config(report_path)
    checkpoint = report_path.parent / f"step_{row['optimizer_steps']}"
    normalized_data_path = data_path.as_posix()
    command = [
        sys.executable,
        str(ROOT / "evaluate_checkpoint.py"),
        "--config-path",
        str(ROOT / "configs"),
        "--config-name",
        "cfg_rma_arc1_router_screen",
        "--split",
        "train",
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--step",
        str(row["optimizer_steps"]),
        "--skip-evaluators",
        "arch=drm_support_w256_c4_rma_static_carrier_router",
        "arch.num_heads=8",
        f"global_batch_size={batch_size}",
        f"data_paths=[{normalized_data_path}]",
        f"data_paths_test=[{normalized_data_path}]",
        "augment_train=false",
        f"seed={seed}",
        "eval_seed=4242",
        "arch.refinement_memory_freeze_updates_at_eval=true",
        "arch.refinement_memory_suppress_support_prefix=true",
    ]
    if save_predictions and save_per_example_losses:
        command.append(
            "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers,per_example_lm_loss]"
        )
    elif save_predictions:
        command.append(
            "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]"
        )
    elif save_per_example_losses:
        command.append(
            "eval_save_outputs=[per_example_lm_loss,puzzle_identifiers]"
        )
    if condition == "shuffled":
        command.append("arch.refinement_memory_shuffle_code_at_eval=true")
    elif condition == "no_read":
        command.append("arch.refinement_memory_disable_read_at_eval=true")
    elif condition != "correct":
        raise ValueError(f"unknown calibration condition: {condition}")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--utility-audit",
        type=Path,
        default=Path("results/rma_arc1_reconstruction_utility_correlation.json"),
    )
    parser.add_argument(
        "--condition", choices=("correct", "shuffled", "no_read"), default="correct"
    )
    parser.add_argument(
        "--save-per-example-losses",
        action="store_true",
        help="Save paired loss and task identifiers for consistency analysis.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/rma_arc1_reconstruction_calibration_fixed"),
    )
    parser.add_argument("--optimizer-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--include", default=".*", help="Regex over result/arm")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save token predictions and examples for structural-edit analysis.",
    )
    args = parser.parse_args()

    utility = json.loads(args.utility_audit.read_text(encoding="utf-8"))
    pattern = re.compile(args.include)
    rows = [
        row
        for row in utility["rows"]
        if row["optimizer_steps"] == args.optimizer_steps
        and pattern.search(f"{row['result']}/{row['arm']}")
    ]
    rows.sort(key=lambda row: (row["split"], row["result"], row["arm"]))
    if args.limit is not None:
        rows = rows[: args.limit]

    index_path = args.output_root / "calibration_index.json"
    completed: list[dict[str, Any]] = []
    for position, row in enumerate(rows, start=1):
        cell_id = _cell_id(row)
        cell_dir = args.output_root / cell_id
        metrics_path = cell_dir / f"step_{row['optimizer_steps']}" / "metrics.json"
        log_path = cell_dir / "evaluate.log"
        if not metrics_path.exists():
            command = build_command(
                row,
                cell_dir,
                batch_size=args.batch_size,
                save_predictions=args.save_predictions,
                save_per_example_losses=args.save_per_example_losses,
                condition=args.condition,
            )
            environment = os.environ.copy()
            environment["DISABLE_COMPILE"] = "1"
            cell_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[reconstruction-calibration] {position}/{len(rows)} "
                f"{row['result']}/{row['arm']}",
                flush=True,
            )
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        else:
            print(f"[reconstruction-calibration] reuse {cell_id}", flush=True)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        calibration = metrics["metrics"]["all"]
        completed.append(
            {
                **row,
                "cell_id": cell_id,
                "calibration_lm_loss": calibration["lm_loss"],
                "calibration_exact_accuracy": calibration["exact_accuracy"],
                "calibration_accuracy": calibration["accuracy"],
                "calibration_carrier_cosine": calibration[
                    "refinement_memory_carrier_c0_cosine"
                ],
                "metrics": str(metrics_path.resolve()),
            }
        )
        _write_json(
            index_path,
            {
                "format_version": 1,
                "experiment": "rma_fixed_query_blind_reconstruction_calibration",
                "protocol": {
                    "split": "train",
                    "batch_size": args.batch_size,
                    "eval_seed": 4242,
                    "augment_train": False,
                    "freeze_updates": True,
                    "suppress_support_prefix": True,
                    "evaluators": False,
                    "save_predictions": args.save_predictions,
                    "save_per_example_losses": args.save_per_example_losses,
                    "condition": args.condition,
                },
                "planned_cells": len(rows),
                "completed_cells": len(completed),
                "rows": completed,
                "by_split": {
                    str(split): summarize_rows(
                        [
                            {
                                **item,
                                "train_final_lm_loss": item["calibration_lm_loss"],
                                "train_tail4_lm_loss": item["calibration_lm_loss"],
                                "train_final_exact_accuracy": item[
                                    "calibration_exact_accuracy"
                                ],
                            }
                            for item in completed
                            if item["split"] == split
                        ]
                    )
                    for split in (1, 2)
                },
            },
        )
    print(f"[reconstruction-calibration] index={index_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
