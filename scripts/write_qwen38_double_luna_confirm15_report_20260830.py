#!/usr/bin/env python3
"""Render the audited doubled-Luna confirm15 comparison as a repo report."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"expected a JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value: float) -> str:
    return f"{float(value):.6g}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    comparison_path = (
        args.archive
        / "result"
        / "qwen38_double_luna_confirm15_20260830.comparison.json"
    )
    comparison = load(comparison_path)
    plan = load(args.plan)
    panel = load(args.panel)
    if comparison.get("status") != "audited":
        raise SystemExit("comparison is not audited")
    if plan.get("panel", {}).get("manifest_sha256") != sha256(args.panel):
        raise SystemExit("plan/panel SHA-256 mismatch")
    if comparison.get("panel_manifest_sha256") != sha256(args.panel):
        raise SystemExit("comparison/panel SHA-256 mismatch")
    task_ids = [str(value) for value in panel.get("dev_task_ids") or []]
    if len(task_ids) != 15 or panel.get("query_count") != 25:
        raise SystemExit("panel is not the frozen 15-task/25-query contract")
    if comparison.get("protocol_clean_task_count") != 15:
        raise SystemExit("comparison is not protocol-clean on all tasks")
    if comparison.get("successful_forbidden_executions") != 0:
        raise SystemExit("comparison records forbidden execution")
    if comparison.get("attempt_1_preserved_byte_identically") is not True:
        raise SystemExit("frozen primary was not preserved")

    frozen = comparison["frozen_qwen_primary"]
    final = comparison["final_hybrid"]
    goal = comparison["goal"]
    frozen_tasks = {row["task_id"]: row for row in frozen["tasks"]}
    final_tasks = {row["task_id"]: row for row in final["tasks"]}
    if set(frozen_tasks) != set(task_ids) or set(final_tasks) != set(task_ids):
        raise SystemExit("comparison task manifest mismatch")
    achieved = goal.get("achieved") is True
    verdict = "achieved" if achieved else "not achieved"

    rows = []
    for task_id in task_ids:
        before = frozen_tasks[task_id]
        after = final_tasks[task_id]
        before_points = float(before["official_top2_points"])
        after_points = float(after["official_top2_points"])
        rows.append(
            f"| `{task_id}` | {fmt(before_points)} | {fmt(after_points)} | "
            f"{fmt(after_points - before_points)} | "
            f"{after['query_hit_count']}/{after['query_count']} |"
        )

    text = (
        "# Qwen3.8 doubled-Luna ARC-2 confirm15 evaluation\n\n"
        f"Status: **{verdict}**. The audited hybrid scored "
        f"**{fmt(final['official_top2_points'])}/15** "
        f"({final['query_top2']}/25 exact queries) against the preregistered "
        f"11.0/15 target.\n\n"
        "## Frozen contract\n\n"
        f"- Luna-Max baseline: {fmt(goal['luna_baseline_points'])}/15.\n"
        f"- Doubled target: {fmt(goal['target_points'])}/15.\n"
        f"- Frozen Qwen attempt-1 baseline: {fmt(frozen['official_top2_points'])}/15.\n"
        f"- Final additive lift over frozen Qwen: "
        f"{float(comparison['delta_over_frozen_qwen_primary']):+.6g} points.\n"
        f"- Final multiplier over Luna: {fmt(goal['achieved_multiplier_over_luna'])}x.\n\n"
        "The task panel was frozen before generation at 15 tasks and 25 queries. "
        "Qwen received training input/output pairs and test inputs only. Holdout "
        "solutions were first opened by the terminal independent scorer; no "
        "solution-feedback retries or label-based candidate selection were allowed.\n\n"
        "## Paired task results\n\n"
        "| task | frozen Qwen top-2 points | final hybrid points | lift | final query hits |\n"
        "|---|---:|---:|---:|---:|\n"
        + "\n".join(rows)
        + "\n\n## Audit evidence\n\n"
        "- All 15 tasks were protocol-clean.\n"
        "- Bubblewrap network isolation and workspace/tool-trace audits passed.\n"
        "- Static solver-source audit found no test-grid literals or test-index branching.\n"
        "- Successful forbidden executions: 0.\n"
        "- Every frozen `attempt_1` candidate was preserved byte-identically.\n"
        "- The immutable archive passed its complete `SHA256SUMS` manifest.\n\n"
        f"Archive: `{args.archive}`\n\n"
        f"Rendered at {datetime.now(timezone.utc).isoformat()} from "
        f"comparison SHA-256 `{sha256(comparison_path)}`.\n"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"report={args.output} verdict={verdict} points={final['official_top2_points']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
