#!/usr/bin/env python3
"""Compare two matched multi-turn speculative-decoding benchmark documents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


def _response_hashes(document: dict[str, Any]) -> list[list[list[str]]]:
    return [
        [
            [row["response_sha256"] for row in session["rounds"]]
            for session in repetition["sessions"]
        ]
        for repetition in document["repetitions"]
    ]


def _summary(document: dict[str, Any]) -> dict[str, Any]:
    repetitions = document["repetitions"]
    return {
        "label": document.get("label"),
        "median_wall_seconds": statistics.median(
            row["wall_seconds"] for row in repetitions
        ),
        "median_completion_tokens_per_second": statistics.median(
            row["aggregate_completion_tokens_per_second"] for row in repetitions
        ),
        "prompt_tokens": [row["prompt_tokens"] for row in repetitions],
        "completion_tokens": [row["completion_tokens"] for row in repetitions],
        "tool_calls": [row["tool_calls"] for row in repetitions],
    }


def compare(
    control: dict[str, Any], challenger: dict[str, Any], minimum_speedup: float
) -> dict[str, Any]:
    control_summary = _summary(control)
    challenger_summary = _summary(challenger)
    contract_equal = control.get("contract") == challenger.get("contract")
    responses_equal = _response_hashes(control) == _response_hashes(challenger)
    prompt_accounting_equal = (
        control_summary["prompt_tokens"] == challenger_summary["prompt_tokens"]
    )
    completion_accounting_equal = (
        control_summary["completion_tokens"]
        == challenger_summary["completion_tokens"]
    )
    throughput_speedup = (
        challenger_summary["median_completion_tokens_per_second"]
        / control_summary["median_completion_tokens_per_second"]
    )
    wall_speedup = (
        control_summary["median_wall_seconds"]
        / challenger_summary["median_wall_seconds"]
    )
    promoted = bool(
        contract_equal
        and responses_equal
        and prompt_accounting_equal
        and completion_accounting_equal
        and wall_speedup >= minimum_speedup
        and throughput_speedup >= minimum_speedup
    )
    return {
        "promoted": promoted,
        "minimum_speedup": minimum_speedup,
        "contract_equal": contract_equal,
        "responses_equal": responses_equal,
        "prompt_accounting_equal": prompt_accounting_equal,
        "completion_accounting_equal": completion_accounting_equal,
        "wall_speedup": wall_speedup,
        "throughput_speedup": throughput_speedup,
        "control": control_summary,
        "challenger": challenger_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--minimum-speedup", type=float, default=1.10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        json.loads(args.control.read_text()),
        json.loads(args.challenger.read_text()),
        args.minimum_speedup,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
