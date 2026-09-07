#!/usr/bin/env python3
"""Summarize NVARC Qwen 2B memory/LR probes and select a safe common batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


STRESS_ROW_INDICES = [124987, 1001572, 2000714]
MIN_STRESS_SEQUENCE_LENGTH = 1800


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-total-mib", type=int, default=97871)
    parser.add_argument("--max-memory-fraction", type=float, default=0.85)
    return parser.parse_args()


def terminal_record(path: Path) -> dict[str, Any]:
    result_path = path / "result.json"
    failed_path = path / "FAILED"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        return {
            "status": result.get("status"),
            "batch_size": result["batch_size"],
            "mode": result["mode"],
            "fixed_row_indices": result.get("fixed_row_indices", []),
            "pairs_per_instance": result.get("pairs_per_instance"),
            "initial_loss": result.get("initial_loss_since_resume"),
            "final_loss": result.get("final_loss"),
            "last_20_mean_loss": result.get("last_20_mean_loss"),
            "examples_per_second": (
                result["examples_seen_total"] / result["elapsed_seconds_since_resume"]
            ),
            "tokens_per_second": (
                result["tokens_seen_since_resume"] / result["elapsed_seconds_since_resume"]
            ),
            "max_sequence_length_seen": result.get("max_sequence_length_seen"),
            "peak_allocated_bytes": result["peak_allocated_bytes"],
            "peak_reserved_bytes": result["peak_reserved_bytes"],
            "result_path": str(result_path),
        }
    return {
        "status": "failed" if failed_path.is_file() else "incomplete",
        "failure": failed_path.read_text(encoding="utf-8").strip() if failed_path.is_file() else None,
        "result_path": str(result_path),
    }


def main() -> int:
    args = parse_args()
    if not 0 < args.max_memory_fraction < 1:
        raise ValueError("--max-memory-fraction must lie in (0, 1)")
    root = args.root.resolve()
    records = [terminal_record(path) for path in sorted(root.glob("*_b*")) if path.is_dir()]
    limit = int(args.gpu_total_mib * 2**20 * args.max_memory_fraction)
    by_mode: dict[str, dict[int, dict[str, Any]]] = {"none": {}, "factorized": {}}
    contract_errors = []
    for record in records:
        if record.get("status") != "complete":
            continue
        errors = []
        if record.get("fixed_row_indices") != STRESS_ROW_INDICES:
            errors.append("fixed_row_indices")
        if int(record.get("pairs_per_instance") or 0) != 4:
            errors.append("pairs_per_instance")
        if int(record.get("max_sequence_length_seen") or 0) < MIN_STRESS_SEQUENCE_LENGTH:
            errors.append("max_sequence_length_seen")
        if errors:
            contract_errors.append(
                {
                    "mode": record.get("mode"),
                    "batch_size": record.get("batch_size"),
                    "errors": errors,
                }
            )
            continue
        by_mode[record["mode"]][int(record["batch_size"])] = record
    common = sorted(set(by_mode["none"]) & set(by_mode["factorized"]))
    safe = [
        batch
        for batch in common
        if max(by_mode[mode][batch]["peak_reserved_bytes"] for mode in by_mode) <= limit
    ]
    selected = max(safe) if safe else None
    summary = {
        "status": (
            "invalid_probe_contract"
            if contract_errors
            else "complete" if selected is not None else "no_safe_common_batch"
        ),
        "gpu_total_mib": args.gpu_total_mib,
        "max_memory_fraction": args.max_memory_fraction,
        "reserved_memory_limit_bytes": limit,
        "common_successful_batches": common,
        "safe_common_batches": safe,
        "selected_batch_size": selected,
        "stress_row_indices": STRESS_ROW_INDICES,
        "minimum_stress_sequence_length": MIN_STRESS_SEQUENCE_LENGTH,
        "probe_contract_errors": contract_errors,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if selected is not None and not contract_errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
