#!/usr/bin/env python3
"""Aggregate retained ARC SDG program-consensus records."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
from typing import Any


def summarize_records(records: list[dict[str, Any]], paths: list[Path]) -> dict[str, Any]:
    task_rows: list[dict[str, Any]] = []
    for record, path in zip(records, paths, strict=True):
        inputs = record.get("input_attempts") or []
        outputs = record.get("output_attempts") or []
        consensus = record.get("consensus") or {}
        task_rows.append(
            {
                "task_id": record.get("task_id"),
                "accepted": bool(record.get("accepted")),
                "input_attempts": len(inputs),
                "input_programs_valid": sum(bool(item.get("sandbox", {}).get("ok")) for item in inputs),
                "output_attempts": len(outputs),
                "output_programs_sandbox_ok": sum(bool(item.get("sandbox_ok")) for item in outputs),
                "output_programs_demo_exact": sum(bool(item.get("demo_exact")) for item in outputs),
                "accepted_pairs": int(consensus.get("accepted_pair_count") or 0),
                "globally_consistent_programs": len(consensus.get("globally_consistent_program_ids") or []),
                "artifact": str(path),
                "artifact_bytes": path.stat().st_size,
                "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return {
        "records": len(task_rows),
        "accepted": sum(bool(row["accepted"]) for row in task_rows),
        "input_attempts": sum(int(row["input_attempts"]) for row in task_rows),
        "input_programs_valid": sum(int(row["input_programs_valid"]) for row in task_rows),
        "output_attempts": sum(int(row["output_attempts"]) for row in task_rows),
        "output_programs_sandbox_ok": sum(int(row["output_programs_sandbox_ok"]) for row in task_rows),
        "output_programs_demo_exact": sum(int(row["output_programs_demo_exact"]) for row in task_rows),
        "accepted_pairs": sum(int(row["accepted_pairs"]) for row in task_rows),
        "artifact_bytes": sum(int(row["artifact_bytes"]) for row in task_rows),
        "tasks": task_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = [Path(path) for path in sorted(glob.glob(args.input_glob))]
    if not paths:
        raise FileNotFoundError(f"no records match: {args.input_glob}")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    summary = summarize_records(records, paths)
    summary["input_glob"] = args.input_glob
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in summary if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
