#!/usr/bin/env python3
"""Authorize only the visible actual-L4 v23 smoke from audited GH200 evidence.

This is deliberately narrower than the post-smoke submission gate.  A PASS
allows pushing one private Kaggle kernel version so the exact four-L4 runtime
can be measured.  It never authorizes a competition submission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED_COMPARISON_PROTOCOL = "qwen38-precommit-only-intervention-ab8-c4x2-gh200b-v1"
EXPECTED_NOTEBOOK_PROTOCOL = "qwen38-kaggle-v23-standard-noprecommit-1200-v1"
EXPECTED_PANEL = ["16de56c4", "221dfab4", "247ef758", "4a21e3da"]


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_manifest(archive: Path) -> tuple[bool, list[str]]:
    manifest = archive / "SHA256SUMS"
    if not manifest.is_file():
        return False, ["missing SHA256SUMS"]
    errors: list[str] = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        path = archive / relative.removeprefix("*").removeprefix("./")
        if not path.is_file():
            errors.append(f"missing {relative}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            errors.append(f"hash mismatch {relative}")
    return not errors, errors


def evaluate(*, archive: Path, notebook_path: Path, plan_path: Path) -> dict[str, Any]:
    manifest_pass, manifest_errors = _verify_manifest(archive)
    audit_complete = (archive / "AUDIT_COMPLETE").is_file()
    comparison = _load_object(archive / "comparison.json")
    control = _load_object(archive / "control.independent_score.json")
    candidate = _load_object(archive / "candidate.independent_score.json")
    plan = _load_object(plan_path)
    notebook_raw = notebook_path.read_bytes()
    notebook = json.loads(notebook_raw)
    notebook_meta = (notebook.get("metadata") or {}).get("arc2026_v23_coverage") or {}

    comparison_pass = all(
        (
            comparison.get("protocol") == EXPECTED_COMPARISON_PROTOCOL,
            comparison.get("decision") == "promote_for_actual_l4_review",
            comparison.get("generation_received_solution_labels") is False,
            comparison.get("panel_is_unbiased_score_estimate") is False,
            (comparison.get("gates") or {}).get("generation_protocol_clean") is True,
            (comparison.get("gates") or {}).get("official_and_strict_no_loss") is True,
            (comparison.get("gates") or {}).get(
                "worker_seconds_reduction_at_least_10_percent"
            )
            is True,
            float(comparison.get("candidate_worker_seconds_ratio") or 1.0) <= 0.90,
        )
    )
    score_pass = all(
        (
            control.get("task_count") == candidate.get("task_count") == 8,
            control.get("query_count") == candidate.get("query_count") == 14,
            control.get("protocol_clean_tasks") == candidate.get("protocol_clean_tasks") == 8,
            control.get("successful_forbidden_executions")
            == candidate.get("successful_forbidden_executions")
            == 0,
            control.get("task_time_complete") is True,
            candidate.get("task_time_complete") is True,
            float(candidate.get("official_top2_points") or 0)
            >= float(control.get("official_top2_points") or 0),
            float(candidate.get("strict_top2_points") or 0)
            >= float(control.get("strict_top2_points") or 0),
        )
    )
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    notebook_pass = all(
        (
            plan.get("protocol") == EXPECTED_NOTEBOOK_PROTOCOL,
            plan.get("status") == "prepared_not_pushed_pending_actual_l4_quality_gate",
            (plan.get("candidate") or {}).get("visible_actual_l4_gate_task_ids")
            == EXPECTED_PANEL,
            notebook_meta.get("plan_sha256") == plan_sha,
            notebook_meta.get("push_status")
            == "not_pushed_pending_actual_l4_quality_gate",
            notebook_meta.get("visible_actual_l4_gate_task_ids") == EXPECTED_PANEL,
            (notebook.get("metadata") or {}).get("kaggle", {}).get("accelerator")
            == "nvidiaL4",
            (notebook.get("metadata") or {}).get("kaggle", {}).get(
                "isInternetEnabled"
            )
            is False,
        )
    )
    approved = all(
        (
            manifest_pass,
            audit_complete,
            comparison_pass,
            score_pass,
            notebook_pass,
        )
    )
    return {
        "protocol": "qwen38-kaggle-v23-visible-smoke-push-authorization-v1",
        "approved": approved,
        "decision": "push_visible_smoke_only" if approved else "do_not_push_v23",
        "submission_authorized": False,
        "scope": (
            "Private visible-run actual-L4 quality/runtime smoke only; this biased "
            "gate is not a hidden-score estimate and never authorizes submission."
        ),
        "archive": {
            "path": str(archive),
            "audit_complete": audit_complete,
            "manifest_pass": manifest_pass,
            "manifest_errors": manifest_errors,
        },
        "comparison_pass": comparison_pass,
        "score_pass": score_pass,
        "notebook": {
            "path": str(notebook_path),
            "sha256": hashlib.sha256(notebook_raw).hexdigest(),
            "plan_sha256": plan_sha,
            "panel": EXPECTED_PANEL,
            "passed": notebook_pass,
        },
        "metrics": {
            "control_official_top2_points": control.get("official_top2_points"),
            "candidate_official_top2_points": candidate.get("official_top2_points"),
            "control_strict_top2_points": control.get("strict_top2_points"),
            "candidate_strict_top2_points": candidate.get("strict_top2_points"),
            "candidate_worker_seconds_ratio": comparison.get(
                "candidate_worker_seconds_ratio"
            ),
            "successful_forbidden_executions": candidate.get(
                "successful_forbidden_executions"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-approved", action="store_true")
    args = parser.parse_args()
    report = evaluate(
        archive=args.archive,
        notebook_path=args.notebook,
        plan_path=args.plan,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["approved"] or not args.require_approved else 2


if __name__ == "__main__":
    raise SystemExit(main())
