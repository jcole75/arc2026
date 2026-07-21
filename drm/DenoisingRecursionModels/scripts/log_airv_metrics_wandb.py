#!/usr/bin/env python3
"""Append completed AIRV metrics to an existing W&B training run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import wandb


def _flatten_metrics(mapping: dict, prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in mapping.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(_flatten_metrics(value, name))
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            flattened[name] = float(value)
    return flattened


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--log-step", type=int, required=True)
    parser.add_argument("--metric-prefix", required=True)
    parser.add_argument("--mark-complete", action="store_true")
    args = parser.parse_args()

    payload = json.loads(args.metrics.read_text(encoding="utf-8"))
    metrics = _flatten_metrics(payload["metrics"])
    benchmark = {
        key: float(value)
        for key, value in payload.get("benchmark", {}).items()
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    run = wandb.init(
        project=args.project,
        id=args.run_id,
        name=args.run_name,
        resume="must",
        mode="online",
        settings=wandb.Settings(_disable_stats=True),
    )
    prefix = args.metric_prefix.rstrip("/")
    logged = {f"{prefix}/{key}": value for key, value in metrics.items()}
    logged.update(
        {f"{prefix}_benchmark/{key}": value for key, value in benchmark.items()}
    )
    logged[f"{prefix}/checkpoint_step"] = args.checkpoint_step
    if args.mark_complete:
        logged["run/airv_complete"] = 1
    run.log(logged, step=args.log_step)
    for key in (
        "ARC/pass@1",
        "ARC/pass@2",
        "ARC/pass@5",
        "ARC/pass@10",
        "ARC/pass@100",
        "ARC/pass@1000",
        "ARC/arc2_holdout30/pass@1",
        "ARC/arc15_hard100/pass@1",
        "all/accuracy",
    ):
        if key in metrics:
            run.summary[f"{prefix}/{key}"] = metrics[key]
    run.summary[f"{prefix}/checkpoint_step"] = args.checkpoint_step
    wandb.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
