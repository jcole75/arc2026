#!/usr/bin/env python3
"""Compare matched MTP and DFlash2 multi-turn benchmark documents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


def response_hashes(document: dict[str, Any]) -> list[list[list[str]]]:
    return [
        [
            [
                row.get("semantic_response_sha256", row["response_sha256"])
                for row in session["rounds"]
            ]
            for session in repetition["sessions"]
        ]
        for repetition in document["repetitions"]
    ]


def response_profiles(document: dict[str, Any]) -> list[list[list[dict[str, Any]]]]:
    """Return behavior that must match even when a response hits the cap."""
    return [
        [
            [
                {
                    "finish_reason": row.get("finish_reason"),
                    "prompt_tokens": int(row.get("prompt_tokens") or 0),
                    "completion_tokens": int(row.get("completion_tokens") or 0),
                    "tool_calls": int(row.get("tool_calls") or 0),
                }
                for row in session["rounds"]
            ]
            for session in repetition["sessions"]
        ]
        for repetition in document["repetitions"]
    ]


def summarize(document: dict[str, Any]) -> dict[str, Any]:
    repetitions = document["repetitions"]
    return {
        "median_wall_seconds": statistics.median(row["wall_seconds"] for row in repetitions),
        "median_completion_tokens_per_second": statistics.median(
            row["aggregate_completion_tokens_per_second"] for row in repetitions
        ),
        "prompt_tokens": [row["prompt_tokens"] for row in repetitions],
        "completion_tokens": [row["completion_tokens"] for row in repetitions],
        "tool_calls": [row["tool_calls"] for row in repetitions],
    }


def compare(mtp: dict[str, Any], dflash: dict[str, Any], minimum_speedup: float) -> dict[str, Any]:
    mtp_summary = summarize(mtp)
    dflash_summary = summarize(dflash)
    contract_equal = mtp.get("contract") == dflash.get("contract")
    outputs_equal = response_hashes(mtp) == response_hashes(dflash)
    response_profiles_equal = response_profiles(mtp) == response_profiles(dflash)
    prompt_accounting_equal = mtp_summary["prompt_tokens"] == dflash_summary["prompt_tokens"]
    completion_accounting_equal = (
        mtp_summary["completion_tokens"] == dflash_summary["completion_tokens"]
    )
    throughput_speedup = (
        dflash_summary["median_completion_tokens_per_second"]
        / mtp_summary["median_completion_tokens_per_second"]
    )
    wall_speedup = mtp_summary["median_wall_seconds"] / dflash_summary["median_wall_seconds"]
    promoted = bool(
        contract_equal
        and outputs_equal
        and response_profiles_equal
        and prompt_accounting_equal
        and completion_accounting_equal
        and wall_speedup >= minimum_speedup
        and throughput_speedup >= minimum_speedup
    )
    return {
        "promoted": promoted,
        "minimum_speedup": minimum_speedup,
        "contract_equal": contract_equal,
        "outputs_equal": outputs_equal,
        "response_profiles_equal": response_profiles_equal,
        "prompt_accounting_equal": prompt_accounting_equal,
        "completion_accounting_equal": completion_accounting_equal,
        "wall_speedup": wall_speedup,
        "throughput_speedup": throughput_speedup,
        "mtp": mtp_summary,
        "dflash": dflash_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", type=Path, required=True)
    parser.add_argument("--dflash", type=Path, required=True)
    parser.add_argument("--minimum-speedup", type=float, default=1.10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        json.loads(args.mtp.read_text()),
        json.loads(args.dflash.read_text()),
        args.minimum_speedup,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
