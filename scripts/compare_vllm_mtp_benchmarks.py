#!/usr/bin/env python3
"""Compare matched no-MTP and MTP K=1 multi-turn benchmark documents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compare_vllm_spec_decode_benchmarks import response_hashes, summarize


ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens_total"
DRAFT_METRIC = "vllm:spec_decode_num_draft_tokens_total"


def mtp_acceptance(document: dict[str, Any]) -> tuple[float, float, float]:
    accepted = sum(
        float((row.get("speculative_metric_delta") or {}).get(ACCEPTED_METRIC) or 0.0)
        for row in document["repetitions"]
    )
    drafted = sum(
        float((row.get("speculative_metric_delta") or {}).get(DRAFT_METRIC) or 0.0)
        for row in document["repetitions"]
    )
    return accepted, drafted, accepted / drafted if drafted else 0.0


def compare(
    baseline: dict[str, Any],
    mtp: dict[str, Any],
    *,
    minimum_speedup: float,
    minimum_acceptance: float,
) -> dict[str, Any]:
    baseline_summary = summarize(baseline)
    mtp_summary = summarize(mtp)
    accepted, drafted, acceptance = mtp_acceptance(mtp)
    contract_equal = baseline.get("contract") == mtp.get("contract")
    outputs_equal = response_hashes(baseline) == response_hashes(mtp)
    prompt_accounting_equal = baseline_summary["prompt_tokens"] == mtp_summary["prompt_tokens"]
    completion_accounting_equal = (
        baseline_summary["completion_tokens"] == mtp_summary["completion_tokens"]
    )
    throughput_speedup = (
        mtp_summary["median_completion_tokens_per_second"]
        / baseline_summary["median_completion_tokens_per_second"]
    )
    wall_speedup = baseline_summary["median_wall_seconds"] / mtp_summary["median_wall_seconds"]
    promoted = bool(
        contract_equal
        and outputs_equal
        and prompt_accounting_equal
        and completion_accounting_equal
        and acceptance >= minimum_acceptance
        and throughput_speedup >= minimum_speedup
        and wall_speedup >= minimum_speedup
    )
    return {
        "promoted": promoted,
        "minimum_speedup": minimum_speedup,
        "minimum_acceptance": minimum_acceptance,
        "contract_equal": contract_equal,
        "outputs_equal": outputs_equal,
        "prompt_accounting_equal": prompt_accounting_equal,
        "completion_accounting_equal": completion_accounting_equal,
        "throughput_speedup": throughput_speedup,
        "wall_speedup": wall_speedup,
        "mtp_accepted_tokens": accepted,
        "mtp_draft_tokens": drafted,
        "mtp_acceptance": acceptance,
        "nomtp": baseline_summary,
        "mtp": mtp_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nomtp", type=Path, required=True)
    parser.add_argument("--mtp", type=Path, required=True)
    parser.add_argument("--minimum-speedup", type=float, default=1.05)
    parser.add_argument("--minimum-acceptance", type=float, default=0.80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        json.loads(args.nomtp.read_text()),
        json.loads(args.mtp.read_text()),
        minimum_speedup=args.minimum_speedup,
        minimum_acceptance=args.minimum_acceptance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
