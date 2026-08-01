#!/usr/bin/env python3
"""Extract AAR/innovation training telemetry from immutable finetune reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, metavar="ARM=REPORT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arms: dict[str, dict[str, float]] = {}
    for item in args.input:
        arm, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"expected ARM=REPORT, got {item!r}")
        report = json.loads(Path(text).read_text(encoding="utf-8"))
        metrics = report["adaptation"]["last_train_metrics"]
        arms[arm] = {
            key.removeprefix("train/"): float(value)
            for key, value in metrics.items()
            if key.startswith("train/aar_") or key.startswith("train/observed_innovation_")
        }
    payload = {
        "schema_version": 1,
        "telemetry": arms,
        "required_interpretation": (
            "AAR values report perturbation RMS, assistant correction RMS, and attack fraction; "
            "observed-innovation values report reconstruction/innovation/correction RMS. "
            "Paired wrong-to-right/right-to-wrong cell transitions must be computed from the "
            "saved evaluator prediction tensors and recorded separately."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output.exists() and args.output.read_text(encoding="utf-8") != text:
        raise SystemExit(f"immutable AAR telemetry mismatch: {args.output}")
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
