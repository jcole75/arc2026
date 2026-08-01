#!/usr/bin/env python3
"""Report paired valid-cell gains/losses against a shared-edit prediction file.

Rows are accepted only when the entire inputs, labels, and puzzle-identifier
tensors are bitwise equal.  This prevents comparing different AIRV streams.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


REQUIRED = ("inputs", "labels", "puzzle_identifiers", "preds")


def load(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or any(key not in payload for key in REQUIRED):
        raise ValueError(f"invalid evaluator predictions: {path}")
    return {key: payload[key] for key in REQUIRED}


def compare(control: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]) -> dict[str, int]:
    for key in ("inputs", "labels", "puzzle_identifiers"):
        if not torch.equal(control[key], candidate[key]):
            raise ValueError(f"AIRV row alignment mismatch for {key}")
    if control["preds"].shape != candidate["preds"].shape:
        raise ValueError("AIRV prediction shape mismatch")
    labels = control["labels"]
    valid = labels.ne(-100)
    control_right = control["preds"].eq(labels) & valid
    candidate_right = candidate["preds"].eq(labels) & valid
    wrong_to_right = (~control_right) & candidate_right & valid
    right_to_wrong = control_right & (~candidate_right) & valid
    return {
        "valid_label_cells": int(valid.sum().item()),
        "control_wrong_to_candidate_right": int(wrong_to_right.sum().item()),
        "control_right_to_candidate_wrong": int(right_to_wrong.sum().item()),
        "net_correct_cell_delta": int(wrong_to_right.sum().item() - right_to_wrong.sum().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, metavar="ARM=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    control = load(args.control)
    rows = {}
    for item in args.candidate:
        arm, separator, text = item.partition("=")
        if not separator or not arm:
            raise ValueError(f"expected ARM=PATH, got {item!r}")
        rows[arm] = compare(control, load(Path(text)))
    payload = {
        "schema_version": 1,
        "control_predictions": str(args.control),
        "comparisons": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output.exists() and args.output.read_text(encoding="utf-8") != text:
        raise SystemExit(f"immutable transition report mismatch: {args.output}")
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
