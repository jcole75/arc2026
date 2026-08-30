#!/usr/bin/env python3
"""Independently audit a merged-adapter Qwen3.8 OPSD dev8 confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.eval_qwen38_opsd_merged_adapter_dev8 import (
    _query_keys,
    validate_frozen_inputs,
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def audit(
    run: dict[str, Any],
    protocol: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    dev_ids, reference_keys = validate_frozen_inputs(protocol, reference)
    if run.get("status") != "complete" or run.get("adapter_merged") is not True:
        raise ValueError("run is not a complete merged-adapter evaluation")
    if run.get("query_labels_used_for_training") is not False:
        raise ValueError("run does not preserve the label-safe training contract")
    if run.get("development_labels_in_model_prompt") is not False:
        raise ValueError("run does not exclude development labels from model prompts")
    if [str(value) for value in run.get("dev_task_ids", [])] != dev_ids:
        raise ValueError("run development tasks differ from the frozen protocol")
    evaluation = run.get("merged_evaluation")
    if not isinstance(evaluation, dict) or _query_keys(evaluation) != reference_keys:
        raise ValueError("merged evaluation query keys differ from the reference")
    rows = evaluation.get("rows_detail")
    if not isinstance(rows, list):
        raise ValueError("merged evaluation is missing row detail")
    exact_rows = sum(row.get("prediction") == row.get("target") for row in rows)
    task_hits: dict[str, list[bool]] = {}
    for row in rows:
        exact = row.get("prediction") == row.get("target")
        if bool(row.get("exact")) != exact:
            raise ValueError("stored exact flag disagrees with prediction and target")
        task_hits.setdefault(str(row.get("task_id")), []).append(exact)
    exact_tasks = sum(all(hits) for hits in task_hits.values())
    if int(evaluation.get("rows", -1)) != 11 or int(evaluation.get("tasks", -1)) != 8:
        raise ValueError("merged evaluation is not exactly eight tasks and eleven queries")
    if int(evaluation.get("exact_rows", -1)) != exact_rows:
        raise ValueError("stored exact-row count is incorrect")
    if int(evaluation.get("exact_tasks", -1)) != exact_tasks:
        raise ValueError("stored exact-task count is incorrect")
    reference_seconds = float(reference.get("elapsed_seconds", 0.0))
    merged_seconds = float(evaluation.get("elapsed_seconds", 0.0))
    return {
        "status": "passed",
        "adapter_merged": True,
        "task_count": len(task_hits),
        "query_count": len(rows),
        "exact_tasks": exact_tasks,
        "exact_queries": exact_rows,
        "reference_exact_tasks": int(reference.get("exact_tasks", -1)),
        "reference_exact_queries": int(reference.get("exact_rows", -1)),
        "quality_delta_exact_tasks": exact_tasks - int(reference.get("exact_tasks", -1)),
        "quality_delta_exact_queries": exact_rows - int(reference.get("exact_rows", -1)),
        "merged_evaluation_seconds": merged_seconds,
        "reference_evaluation_seconds": reference_seconds,
        "evaluation_speedup_vs_reference": (
            reference_seconds / merged_seconds if reference_seconds > 0 and merged_seconds > 0 else None
        ),
        "query_labels_used_for_training": False,
        "development_labels_in_model_prompt": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(_load(args.run), _load(args.protocol), _load(args.reference_evaluation))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "Merged OPSD dev8 audit passed: "
        f"exact_tasks={result['exact_tasks']}/8 "
        f"speedup={float(result['evaluation_speedup_vs_reference'] or 0):.3f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
