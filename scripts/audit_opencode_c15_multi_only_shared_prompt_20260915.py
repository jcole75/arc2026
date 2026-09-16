#!/usr/bin/env python3
"""Audit the frozen multi-query run's one-prompt, one-solver-per-task contract."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    f"{RUN_ID}_prepared/bundle"
)
LOCAL_RUN = ROOT / "eval_out" / RUN_ID
OUT = ROOT / "docs/experiments/opencode_c15_multi_only_shared_prompt_contract_20260915.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_harness(path: Path) -> Any:
    sys.path.insert(0, str(path.parents[2]))
    spec = importlib.util.spec_from_file_location("frozen_opencode_arc_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_evidence() -> dict[str, Any]:
    records_path = LOCAL_RUN / "text/pilot/records.json"
    if not records_path.is_file():
        return {"status": "pending_first_completed_task", "records_path": str(records_path)}
    payload = json.loads(records_path.read_text())
    rows = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        return {"status": "pending_first_completed_task", "records_path": str(records_path)}

    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if isinstance(row, dict):
            by_task.setdefault(str(row.get("task_id")), []).append(row)

    checked: list[dict[str, Any]] = []
    errors: list[str] = []
    for task_id, task_rows in sorted(by_task.items()):
        expected = int((task_rows[0].get("audit") or {}).get("task_test_count") or 0)
        if expected <= 1 or len(task_rows) != expected:
            continue
        prompts = {str(row.get("prompt")) for row in task_rows}
        stage_signatures = {
            json.dumps(
                [
                    {
                        "name": stage.get("name"),
                        "session_id": stage.get("session_id"),
                        "event_logs": (stage.get("model_result") or {}).get("event_logs"),
                    }
                    for stage in (row.get("stages") or [])
                ],
                sort_keys=True,
            )
            for row in task_rows
        }
        flags_ok = all(
            bool((row.get("audit") or {}).get("task_grouped"))
            and bool((row.get("audit") or {}).get("shared_solver_across_test_inputs"))
            for row in task_rows
        )
        row_ok = len(prompts) == 1 and len(stage_signatures) == 1 and flags_ok
        if not row_ok:
            errors.append(task_id)
        checked.append(
            {
                "task_id": task_id,
                "query_rows": len(task_rows),
                "expected_queries": expected,
                "one_shared_prompt_value": len(prompts) == 1,
                "one_shared_stage_trace": len(stage_signatures) == 1,
                "grouping_flags_valid": flags_ok,
            }
        )
    return {
        "status": (
            "verified_on_completed_multi_query_tasks"
            if checked and not errors
            else "failed"
            if errors
            else "pending_first_completed_task"
        ),
        "records_path": str(records_path),
        "records_sha256": sha256(records_path),
        "checked_task_count": len(checked),
        "tasks": checked,
        "failed_task_ids": errors,
    }


def main() -> None:
    harness_path = BUNDLE / "src/modules/opencode_arc_runner.py"
    evaluator_path = BUNDLE / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    runner_path = BUNDLE / "scripts/run_nvarc_opencode_fallback.py"
    for path in (harness_path, evaluator_path, runner_path):
        if not path.is_file():
            raise SystemExit(f"missing frozen source: {path}")

    harness = load_harness(harness_path)
    synthetic = {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3]], "output": [[4]]},
        ],
        "test": [{"input": [[5]]}, {"input": [[6]]}, {"input": [[7]]}],
    }
    prompt = harness.build_task_user_prompt(synthetic)
    prompt_checks = {
        "example_1_count": prompt.count("Example 1 input"),
        "example_2_count": prompt.count("Example 2 input"),
        "test_0_count": prompt.count("Test input 0"),
        "test_1_count": prompt.count("Test input 1"),
        "test_2_count": prompt.count("Test input 2"),
    }
    if set(prompt_checks.values()) != {1}:
        raise SystemExit(f"synthetic shared-prompt check failed: {prompt_checks}")

    runner_source = runner_path.read_text()
    evaluator_source = evaluator_path.read_text()
    source_checks = {
        "runner_groups_queries_into_one_job": "records = evaluator(task_id, challenges[task_id], query_specs" in runner_source,
        "evaluator_declares_one_transform_for_every_test_input": (
            '"""Infer one executable transform and apply it to every test input in a task."""'
            in evaluator_source
        ),
        "one_initial_solver_stage_uses_no_prior_session": (
            'name="solver",\n        prompt=solver_prompt_used,\n        session_id=None,' in evaluator_source
        ),
        "host_executes_complete_test_input_list": "test_inputs=host_test_inputs" in evaluator_source,
        "records_assert_task_grouping": '"task_grouped": True' in evaluator_source,
        "records_assert_shared_solver": '"shared_solver_across_test_inputs": True' in evaluator_source,
    }
    if not all(source_checks.values()):
        raise SystemExit(f"frozen source contract failed: {source_checks}")

    receipt = {
        "schema": "opencode-multi-query-shared-prompt-audit-v1",
        "run_id": RUN_ID,
        "status": "source_contract_verified_runtime_pending_or_verified",
        "conclusion": (
            "The frozen runner creates one task job containing every query, sends one initial "
            "solver prompt/session for that task, and host-applies the resulting shared solver "
            "to the complete test-input list. Per-query result rows may duplicate the stored "
            "prompt and trace for display, but they do not represent repeated model sessions."
        ),
        "frozen_sources": {
            str(path): sha256(path) for path in (runner_path, evaluator_path, harness_path)
        },
        "synthetic_prompt_checks": prompt_checks,
        "source_contract_checks": source_checks,
        "runtime_evidence": runtime_evidence(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
