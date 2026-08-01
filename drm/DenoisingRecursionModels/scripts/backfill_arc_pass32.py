#!/usr/bin/env python3
"""Deterministically add omitted ARC pass@32 metrics from saved candidates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_step", type=Path)
    args = parser.parse_args()
    root = args.evaluation_step
    metrics_path = root / "metrics.json"
    diagnostics_path = root / "evaluators" / "ARC" / "candidate_diagnostics.json"
    metrics_payload = json.loads(metrics_path.read_text())
    metrics = metrics_payload["metrics"]
    if "ARC/pass@32" in metrics:
        return 0
    diagnostics = json.loads(diagnostics_path.read_text())
    grouped: dict[str, list[bool]] = defaultdict(list)
    group_names: dict[str, str | None] = {}
    for query in diagnostics["queries"]:
        task = str(query["task_name"])
        rank = query.get("correct_rank")
        grouped[task].append(rank is not None and int(rank) <= 32)
        group_names[task] = query.get("task_group")
    task_scores = {task: sum(values) / len(values) for task, values in grouped.items()}
    metrics["ARC/pass@32"] = sum(task_scores.values()) / len(task_scores)
    for group in sorted({value for value in group_names.values() if value is not None}):
        scores = [score for task, score in task_scores.items() if group_names[task] == group]
        metrics[f"ARC/{group}/pass@32"] = sum(scores) / len(scores)
    original = root / "metrics.pre_pass32.json"
    if not original.exists():
        original.write_text(metrics_path.read_text())
    temporary = metrics_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(metrics_path)
    audit = {
        "schema_version": 1,
        "source": str(diagnostics_path),
        "method": "mean task fraction with correct candidate rank <= 32",
        "ARC/pass@32": metrics["ARC/pass@32"],
    }
    (root / "pass32_backfill.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
