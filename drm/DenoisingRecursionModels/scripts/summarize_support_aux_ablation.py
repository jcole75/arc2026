#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def _parse_metric_spec(spec: str) -> tuple[str, Path]:
    name, separator, raw_path = spec.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("metric specs must use NAME=/path/to/metrics.json")
    return name.strip(), Path(raw_path).expanduser()


def _load_metrics(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"{path} does not contain a metrics object")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize support auxiliary AIRV screens")
    parser.add_argument(
        "--metrics",
        action="append",
        required=True,
        type=_parse_metric_spec,
        metavar="NAME=PATH",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    runs: dict[str, Any] = {}
    for name, path in args.metrics:
        payload = _load_metrics(path)
        metrics = payload["metrics"]
        exact = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(key, str) and "pass@" in key
        }
        dense = metrics.get("all") if isinstance(metrics.get("all"), dict) else {}
        runs[name] = {
            "path": str(path),
            "checkpoint": payload.get("checkpoint"),
            "exact": exact,
            "dense": dense,
            "benchmark": payload.get("benchmark", {}),
        }

    keys = sorted({key for run in runs.values() for key in run["exact"]})
    best_by_metric = {
        key: {
            "value": max(run["exact"].get(key, float("-inf")) for run in runs.values()),
            "runs": [
                name
                for name, run in runs.items()
                if run["exact"].get(key, float("-inf"))
                == max(item["exact"].get(key, float("-inf")) for item in runs.values())
            ],
        }
        for key in keys
    }
    summary = {
        "format_version": 1,
        "runs": runs,
        "best_by_metric": best_by_metric,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

