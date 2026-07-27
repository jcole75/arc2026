#!/usr/bin/env python3
"""Publish a completed DRM metrics artifact as a small online W&B run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import wandb


def _flatten(value: Any, prefix: str = "eval") -> dict[str, float]:
    output: dict[str, float] = {}
    if isinstance(value, dict):
        for key, nested in value.items():
            output.update(_flatten(nested, f"{prefix}/{key}"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        output[prefix] = float(value)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--project", default="arc2026-drm")
    parser.add_argument("--name", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--pretrain-step", type=int, required=True)
    parser.add_argument("--branch", required=True)
    args = parser.parse_args()

    payload = json.loads(args.metrics.read_text(encoding="utf-8"))
    values = _flatten(payload)
    run = wandb.init(
        project=args.project,
        name=args.name,
        id=args.run_id,
        group=args.group,
        job_type="checkpoint-eval",
        resume="allow",
        mode="online",
        config={
            "pretrain_step": args.pretrain_step,
            "branch": args.branch,
            "metrics_path": str(args.metrics),
        },
        settings=wandb.Settings(_disable_stats=True),
    )
    run.log(values, step=args.pretrain_step)
    artifact = wandb.Artifact(
        f"{args.run_id}-metrics", type="drm-eval-metrics"
    )
    artifact.add_file(str(args.metrics))
    run.log_artifact(artifact)
    print(f"[wandb] evaluation metrics online run={run.url}", flush=True)
    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
