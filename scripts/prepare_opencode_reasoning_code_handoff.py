#!/usr/bin/env python3
"""Freeze a label-safe reasoning-to-code handoff from completed 8K repairs.

The resulting cohort contains the original failed attempt, its training-only
feedback, the complete prior reasoning response, and the prior visible draft.
It deliberately keeps query inputs but rejects query labels/outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _checked_task(task: dict) -> dict:
    if not task.get("train") or not task.get("test"):
        raise ValueError("task must contain train and test")
    tests = []
    for row in task["test"]:
        if set(row) != {"input"}:
            raise ValueError("query labels/outputs are present")
        tests.append({"input": row["input"]})
    return {
        "train": [
            {"input": row["input"], "output": row["output"]}
            for row in task["train"]
        ],
        "test": tests,
    }


def build_handoff(
    cohort_bytes: bytes,
    records_bytes: bytes,
    cohort: dict,
    records: dict,
    prior_results: Path,
) -> dict:
    prior = {
        row["task_id"]: row
        for row in records.get("records", [])
        if row.get("arm") == "repair_think4k"
    }
    if len(prior) != len(cohort["items"]):
        raise ValueError(
            f"expected one completed 8K repair per cohort task; got "
            f"{len(prior)} for {len(cohort['items'])} tasks"
        )

    items = []
    for item in cohort["items"]:
        task_id = item["task_id"]
        result = prior.get(task_id)
        if result is None:
            raise ValueError(f"missing repair_think4k result for {task_id}")
        if result.get("training_ok") is True:
            raise ValueError(f"handoff source unexpectedly training-perfect: {task_id}")
        raw_path = prior_results / "repair_think4k" / task_id / "repair.json"
        raw_bytes = raw_path.read_bytes()
        raw = json.loads(raw_bytes)
        model_result = raw.get("model_result") or {}
        usage = model_result.get("usage") or {}
        if model_result.get("max_tokens") != 8192:
            raise ValueError(f"source is not the completed 8K arm: {task_id}")
        if model_result.get("thinking_token_budget") != 4096:
            raise ValueError(f"source is not the 4K reasoning arm: {task_id}")
        task = _checked_task(item["task"])
        delivery_class = "malformed_or_unextractable" if not result.get("source") else "semantic_training_failure"
        items.append(
            {
                "task_id": task_id,
                "task": task,
                "view": item["view"],
                "source_sample_key": item["source_sample_key"],
                "source": item["source"],
                "feedback": item["feedback"],
                "seed": item["seed"],
                "selected_by": item["selected_by"],
                "prior_arm": "repair_think4k",
                "prior_content": str(raw.get("content") or ""),
                "prior_reasoning": str(raw.get("reasoning") or ""),
                "prior_model_result": model_result,
                "prior_usage": usage,
                "prior_seconds": raw.get("seconds"),
                "prior_repair_json_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "prior_training_ok": bool(result.get("training_ok")),
                "prior_source_available": bool(result.get("source")),
                "prior_delivery_class": delivery_class,
                "prior_error": result.get("error"),
            }
        )
    items.sort(key=lambda row: row["task_id"])
    return {
        "schema": "opencode-reasoning-code-handoff-v1",
        "selection": (
            "All fourteen tasks from the frozen budget comparison, using the "
            "completed repair_think4k response as the prior analysis; no query "
            "scores or query outputs were used."
        ),
        "source_cohort_sha256": hashlib.sha256(cohort_bytes).hexdigest(),
        "source_records_sha256": hashlib.sha256(records_bytes).hexdigest(),
        "source_prior_arm": "repair_think4k",
        "source_prior_results_root": str(prior_results),
        "query_inputs_visible": True,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--prior-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohort_bytes = args.cohort.read_bytes()
    records_bytes = args.records.read_bytes()
    cohort = json.loads(cohort_bytes)
    records = json.loads(records_bytes)
    payload = build_handoff(
        cohort_bytes, records_bytes, cohort, records, args.prior_results
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        json.dumps(
            {
                "items": len(payload["items"]),
                "output": str(args.output),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
