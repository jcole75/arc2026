#!/usr/bin/env python3
"""Verify the compact addendum in persisted completed task trajectories."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
TREATMENT = "opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1"
OUT = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_runtime_audit_20260915.json"


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guidance() -> str:
    path = RUNS / f"{TREATMENT}_prepared/bundle/scripts/eval_opencode_precommit_reconcile_arc2.py"
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "COMPACT_ARC_SKILL_REQUIREMENT"
                for target in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise RuntimeError("compact guidance constant missing")


def grouped(run_id: str) -> tuple[dict[str, list[dict]], Path]:
    path = ROOT / "eval_out" / run_id / "text/pilot/records.json"
    payload = read(path)
    rows = payload.get("records")
    if not isinstance(rows, list):
        raise RuntimeError(f"records list missing: {path}")
    result: dict[str, list[dict]] = {}
    for row in rows:
        if isinstance(row, dict):
            result.setdefault(str(row.get("task_id")), []).append(row)
    return result, path


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    addendum = guidance()
    source, source_path = grouped(SOURCE)
    treatment, treatment_path = grouped(TREATMENT)
    if not treatment:
        raise RuntimeError("no completed treatment trajectories")
    rows, failed = [], []
    for task_id, task_rows in sorted(treatment.items()):
        prompts = {str(row.get("prompt")) for row in task_rows}
        prompt = next(iter(prompts)) if len(prompts) == 1 else ""
        settings_ok = all((row.get("settings") or {}).get("compact_arc_skill") is True
                          for row in task_rows)
        grouping_ok = all(
            (row.get("audit") or {}).get("task_grouped") is True
            and (row.get("audit") or {}).get("shared_solver_across_test_inputs") is True
            for row in task_rows
        )
        expected = int((task_rows[0].get("audit") or {}).get("task_test_count") or 0)
        base_prompt = prompt[:-(len(addendum) + 2)] if prompt.endswith("\n\n" + addendum) else None
        source_prompts = {str(row.get("prompt")) for row in source.get(task_id, [])}
        source_match = (base_prompt in source_prompts) if source_prompts else None
        ok = (len(prompts) == 1 and prompt.count(addendum) == 1 and settings_ok
              and grouping_ok and len(task_rows) == expected
              and source_match is not False)
        if not ok:
            failed.append(task_id)
        rows.append({
            "task_id": task_id,
            "query_rows": len(task_rows),
            "expected_queries": expected,
            "one_shared_prompt": len(prompts) == 1,
            "compact_addendum_count": prompt.count(addendum),
            "settings_identity_valid": settings_ok,
            "grouping_flags_valid": grouping_ok,
            "base_prompt_matches_source_when_available": source_match,
        })
    source_system = ROOT / "eval_out" / SOURCE / "SYSTEM_PROMPT.json"
    treatment_system = ROOT / "eval_out" / TREATMENT / "SYSTEM_PROMPT.json"
    source_system_value, treatment_system_value = read(source_system), read(treatment_system)
    system_prompt_same = source_system_value.get("sha256") == treatment_system_value.get("sha256")
    if failed or not system_prompt_same:
        raise RuntimeError(f"runtime compact contract failed: tasks={failed}, system={system_prompt_same}")
    result = {
        "schema": "opencode-c15-multi-only-compact-skill-runtime-audit-v1",
        "status": "persisted_model_input_contract_verified",
        "generated_unix": time.time(),
        "source_run_id": SOURCE,
        "treatment_run_id": TREATMENT,
        "compact_guidance_sha256": hashlib.sha256(addendum.encode()).hexdigest(),
        "treatment_completed_task_count": len(rows),
        "overlapping_returned_task_count": sum(
            row["base_prompt_matches_source_when_available"] is True for row in rows
        ),
        "system_prompt_same": system_prompt_same,
        "system_prompt_sha256": treatment_system_value.get("sha256"),
        "tasks": rows,
        "failed_task_ids": failed,
        "evidence": {
            "source_records_path": str(source_path.relative_to(ROOT)),
            "source_records_sha256": sha(source_path),
            "treatment_records_path": str(treatment_path.relative_to(ROOT)),
            "treatment_records_sha256": sha(treatment_path),
            "source_system_prompt_sha256": sha(source_system),
            "treatment_system_prompt_receipt_sha256": sha(treatment_system),
        },
        "limit": "Verifies persisted completed task inputs and identities; interrupted unpersisted request tails remain outside this receipt.",
        "query_labels_deployed": False,
    }
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
