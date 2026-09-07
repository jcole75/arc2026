#!/usr/bin/env python3
"""Evaluate the visible actual-L4 quality gate for the v23 notebook.

This gate is intentionally separate from Kaggle's hidden competition score.
It independently scores the frozen visible records on four preregistered
positive controls, verifies the exact serving/solver settings recorded by the
runner, and checks the downloaded kernel log for four L4 devices and four ready
servers.  Passing authorizes submission consideration; it is not itself a
hidden-score estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_standalone_v23_coverage_notebook as v23  # noqa: E402
from independent_rescore_opencode_records import rescore  # noqa: E402


EXPECTED_QUERY_COUNTS = {
    "16de56c4": 2,
    "221dfab4": 2,
    "247ef758": 2,
    "4a21e3da": 2,
}


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def evaluate(
    *,
    records_payload: dict[str, Any],
    solutions: dict[str, list[Any]],
    kernel_log: str,
    notebook_path: Path,
    maximum_wall_seconds: float = 1_800.0,
    minimum_official_top2_points: float = 2.0,
) -> dict[str, Any]:
    expected_tasks = list(v23.POLICY_DELTA["EVAL_ONLY_KEYS"])
    solution_manifest_match = all(
        len(solutions.get(task_id) or []) == EXPECTED_QUERY_COUNTS[task_id]
        for task_id in expected_tasks
    )
    expected_queries = sum(EXPECTED_QUERY_COUNTS.values())
    score = rescore(records_payload, solutions)
    actual_tasks = sorted(row["task_id"] for row in score["tasks"])
    exact_panel = actual_tasks == sorted(expected_tasks)

    metadata = records_payload.get("metadata") or {}
    settings = {
        "model_id": metadata.get("model_id"),
        "context_size": metadata.get("context_size"),
        "output_limit": metadata.get("output_limit"),
        "stage_timeout": metadata.get("stage_timeout"),
        "precommit_timeout": metadata.get("precommit_timeout"),
        "precommit_reasoning_budget": metadata.get("precommit_reasoning_budget"),
        "precommit_output_limit": metadata.get("precommit_output_limit"),
        "concurrency": metadata.get("concurrency"),
        "airv_mode": metadata.get("airv_mode"),
        "job_order": metadata.get("job_order"),
    }
    expected_settings = {
        "model_id": "qwen3.8-27b-ud-q4-k-xl",
        "context_size": 65_536,
        "output_limit": 32_768,
        "stage_timeout": 1_200.0,
        "precommit_timeout": 1.0,
        "precommit_reasoning_budget": 0,
        "precommit_output_limit": 1,
        "concurrency": 4,
        "airv_mode": "single",
        "job_order": "visible-sjf",
    }
    settings_match = settings == expected_settings

    l4_count = kernel_log.count("NVIDIA L4")
    ready_count = kernel_log.count("Qwen server ready:")
    visible_mode = (
        '"KAGGLE_IS_COMPETITION_RERUN": false' in kernel_log
        and '"mode": "visible_smoke"' in kernel_log
    )
    environment_pass = l4_count >= 4 and ready_count == 4 and visible_mode

    notebook_raw = notebook_path.read_bytes()
    notebook = json.loads(notebook_raw)
    notebook_metadata = (notebook.get("metadata") or {}).get(
        "arc2026_v23_coverage"
    ) or {}
    notebook_panel = notebook_metadata.get("visible_actual_l4_gate_task_ids")
    notebook_pass = notebook_panel == expected_tasks

    quality_pass = float(score["official_top2_points"]) >= float(
        minimum_official_top2_points
    )
    protocol_pass = (
        score["task_count"] == len(expected_tasks)
        and score["query_count"] == expected_queries
        and score["protocol_clean_tasks"] == len(expected_tasks)
        and score["successful_forbidden_executions"] == 0
        and score["task_time_complete"] is True
        and records_payload.get("metadata", {}).get("finished_unix") is not None
    )
    wall = float(score.get("orchestrator_wall_seconds") or 0.0)
    runtime_pass = 0.0 < wall <= maximum_wall_seconds
    approved = all(
        (
            exact_panel,
            solution_manifest_match,
            settings_match,
            environment_pass,
            notebook_pass,
            quality_pass,
            protocol_pass,
            runtime_pass,
        )
    )
    return {
        "protocol": "qwen38-kaggle-v23-visible-actual-l4-gate-v1",
        "approved": approved,
        "decision": "eligible_for_submission_review" if approved else "do_not_submit_v23",
        "scope": "biased visible regression gate; not a hidden-score estimate",
        "expected_task_ids": expected_tasks,
        "exact_panel": exact_panel,
        "solution_manifest_match": solution_manifest_match,
        "settings": settings,
        "expected_settings": expected_settings,
        "settings_match": settings_match,
        "environment": {
            "nvidia_l4_mentions": l4_count,
            "ready_server_count": ready_count,
            "visible_mode": visible_mode,
            "passed": environment_pass,
        },
        "notebook": {
            "path": str(notebook_path),
            "sha256": hashlib.sha256(notebook_raw).hexdigest(),
            "panel_matches": notebook_pass,
        },
        "score": score,
        "gates": {
            "minimum_official_top2_points": minimum_official_top2_points,
            "quality_pass": quality_pass,
            "protocol_pass": protocol_pass,
            "maximum_wall_seconds": maximum_wall_seconds,
            "runtime_pass": runtime_pass,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--kernel-log", type=Path, required=True)
    parser.add_argument(
        "--notebook",
        type=Path,
        default=v23.OUTPUT_NOTEBOOK,
    )
    parser.add_argument("--maximum-wall-seconds", type=float, default=1_800.0)
    parser.add_argument("--minimum-official-top2-points", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-approved", action="store_true")
    args = parser.parse_args()
    report = evaluate(
        records_payload=_load_object(args.records),
        solutions=_load_object(args.solutions),
        kernel_log=args.kernel_log.read_text(),
        notebook_path=args.notebook,
        maximum_wall_seconds=args.maximum_wall_seconds,
        minimum_official_top2_points=args.minimum_official_top2_points,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if (report["approved"] or not args.require_approved) else 2


if __name__ == "__main__":
    raise SystemExit(main())
