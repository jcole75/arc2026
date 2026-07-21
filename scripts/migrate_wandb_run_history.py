#!/usr/bin/env python3
"""Copy cumulative-step training history between W&B runs."""

from __future__ import annotations

import argparse
import math
from typing import Any

import wandb


def finite(value: Any) -> bool:
    return not isinstance(value, float) or math.isfinite(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default="mindware")
    parser.add_argument("--project", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--target-run", required=True)
    parser.add_argument("--target-name")
    parser.add_argument("--source-step-key", default="train/pretrain/global_step")
    parser.add_argument("--strip-prefix", default="train/")
    parser.add_argument("--min-step", type=int, default=0)
    args = parser.parse_args()

    api = wandb.Api(timeout=90)
    source = api.run(f"{args.entity}/{args.project}/{args.source_run}")
    target = api.run(f"{args.entity}/{args.project}/{args.target_run}")
    target_last_step = int(target.summary.get("_step") or -1)

    by_step: dict[int, dict[str, Any]] = {}
    for row in source.scan_history(page_size=10_000):
        raw_step = row.get(args.source_step_key)
        if raw_step is None:
            continue
        step = int(float(raw_step))
        if step <= max(args.min_step, target_last_step):
            continue
        payload: dict[str, Any] = {}
        for key, value in row.items():
            if key.startswith("_") or value is None or not finite(value):
                continue
            mapped = key.removeprefix(args.strip_prefix)
            payload[mapped] = value
        payload[args.source_step_key.removeprefix(args.strip_prefix)] = step
        by_step[step] = payload

    if not by_step:
        print("No new history rows to migrate.")
        return

    run = wandb.init(
        entity=args.entity,
        project=args.project,
        id=args.target_run,
        name=args.target_name or target.name,
        resume="must",
        reinit=True,
    )
    assert run is not None
    wandb.define_metric("pretrain/global_step")
    wandb.define_metric("*", step_metric="pretrain/global_step")
    for step in sorted(by_step):
        run.log(by_step[step], step=step)
    run.finish()
    print(
        f"Migrated {len(by_step)} rows from {args.source_run} to {args.target_run}; "
        f"steps {min(by_step):,}..{max(by_step):,}."
    )


if __name__ == "__main__":
    main()
