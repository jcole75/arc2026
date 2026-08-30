#!/usr/bin/env python3
"""Descriptive task/size analysis for the frozen spatial-recovery outcome."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.support_spatial_binder import SupportSpatialBinder
from scripts.train_support_spatial_binder import (
    MODEL_ROOT,
    SYNTHETIC_ROOT,
    _binary_metrics,
    evaluate,
    preflight,
)


def load_binder(result_root: Path, seed: int) -> SupportSpatialBinder:
    model = SupportSpatialBinder(
        SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"
    )
    payload = torch.load(
        result_root / f"seed{seed}" / "binder.pt",
        map_location="cpu",
        weights_only=False,
    )
    incompatibility = model.load_state_dict(payload["binder_state"], strict=False)
    expected_missing = {
        f"factorized_core.{name}" for name in model.factorized_core.state_dict()
    }
    if set(incompatibility.missing_keys) != expected_missing:
        raise RuntimeError(f"unexpected missing keys: {incompatibility.missing_keys}")
    if incompatibility.unexpected_keys:
        raise RuntimeError(f"unexpected keys: {incompatibility.unexpected_keys}")
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=MODEL_ROOT / "results" / "support_spatial_binder_20260810_v1",
    )
    args = parser.parse_args()
    result_root = args.result_root.resolve()
    _, _, _, validation, _ = preflight()
    reports = []
    for seed in (52, 53, 54):
        model = load_binder(result_root, seed)
        metrics, predictions = evaluate(model, validation, torch.device("cpu"))
        tasks: dict[str, dict] = {}
        for task_id in sorted(set(validation.task_ids)):
            indices = torch.tensor(
                [i for i, value in enumerate(validation.task_ids) if value == task_id]
            )
            task_metrics = _binary_metrics(
                validation.selected_labels[indices],
                predictions["selection"][indices],
                validation.component_sizes[indices],
            )
            task_metrics.update(
                {
                    "records": int(indices.numel()),
                    "source_bottleneck_accuracy": float(
                        (
                            predictions["source"][indices]
                            == validation.source_position_roles[indices]
                        ).float().mean()
                    ),
                    "target_bottleneck_accuracy": float(
                        (
                            predictions["target"][indices]
                            == validation.target_position_roles[indices]
                        ).float().mean()
                    ),
                    "mean_component_size": float(
                        validation.component_sizes[indices].float().mean()
                    ),
                }
            )
            tasks[task_id] = task_metrics
        error_sizes: dict[str, list[int]] = defaultdict(list)
        labels = validation.selected_labels
        selected = predictions["selection"]
        for label, prediction, size in zip(
            labels.tolist(), selected.tolist(), validation.component_sizes.tolist()
        ):
            name = (
                "true_positive" if label and prediction
                else "false_negative" if label
                else "false_positive" if prediction
                else "true_negative"
            )
            error_sizes[name].append(size)
        reports.append(
            {
                "seed": seed,
                "aggregate": metrics,
                "tasks": tasks,
                "component_sizes": {
                    name: {
                        "count": len(values),
                        "cells": sum(values),
                        "mean": sum(values) / max(len(values), 1),
                        "maximum": max(values, default=0),
                    }
                    for name, values in sorted(error_sizes.items())
                },
            }
        )
    payload = {"format_version": 1, "descriptive_only": True, "reports": reports}
    (result_root / "failure_analysis.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Spatial-recovery failure analysis",
        "",
        "This post-hoc analysis is descriptive and cannot alter the registered 0/3 stop.",
        "",
        "| Seed | False-negative components/cells | False-positive components/cells | Largest false negative |",
        "|---:|---:|---:|---:|",
    ]
    for report in reports:
        sizes = report["component_sizes"]
        false_negative = sizes.get("false_negative", {"count": 0, "cells": 0, "maximum": 0})
        false_positive = sizes.get("false_positive", {"count": 0, "cells": 0})
        lines.append(
            f"| {report['seed']} | {false_negative['count']}/{false_negative['cells']} | "
            f"{false_positive['count']}/{false_positive['cells']} | "
            f"{false_negative['maximum']} cells |"
        )
    lines.extend(("", "## Per-task metrics", ""))
    for report in reports:
        lines.extend((f"### Seed {report['seed']}", ""))
        lines.append("| Task | Records | Balanced | F1 | Cell IoU | Source position | Target position |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for task_id, metrics in report["tasks"].items():
            lines.append(
                f"| {task_id} | {metrics['records']} | "
                f"{metrics['selection_balanced_accuracy']:.4f} | "
                f"{metrics['selection_f1']:.4f} | "
                f"{metrics['cell_mask_iou']:.4f} | "
                f"{metrics['source_bottleneck_accuracy']:.4f} | "
                f"{metrics['target_bottleneck_accuracy']:.4f} |"
            )
        lines.append("")
    (result_root / "failure_analysis.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print((result_root / "failure_analysis.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
