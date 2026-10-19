#!/usr/bin/env python3
"""Analyze the incremental no-thinking replacement-code pass on dev16."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_rows(path: Path) -> dict[str, dict]:
    return {
        row["task_id"]: row
        for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    }


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    row, col, total = a + b, a + c, a + b + c + d
    denominator = math.comb(total, row)
    return sum(
        math.comb(col, x) * math.comb(total - col, row - x) / denominator
        for x in range(a, min(row, col) + 1)
        if 0 <= row - x <= total - col
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--repair", type=Path, required=True)
    parser.add_argument("--repair-summary", type=Path, required=True)
    parser.add_argument("--pair-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    first = read_rows(args.first)
    repair = read_rows(args.repair)
    repair_summary = json.loads(args.repair_summary.read_text())
    pair = json.loads(args.pair_result.read_text())
    labels = pair["repair_on"]["task_rows"]

    rows = []
    for task_id, initial in first.items():
        attempts = [initial] + ([repair[task_id]] if task_id in repair else [])
        verifications = [attempt["normalized"]["verification"] for attempt in attempts]
        visible_any_pair = any(any(v.get("train_pair_exact") or []) for v in verifications)
        visible_all = any(bool(v.get("demo_exact")) for v in verifications)
        heldout = any(any(v.get("test_query_exact") or []) for v in verifications)
        all_training = any(bool(v.get("solved")) for v in verifications)
        label = int((labels[task_id].get("top2_hits") or 0) > 0)
        rows.append(
            {
                "task_id": task_id,
                "repair_attempted": task_id in repair,
                "repair_visible_all": bool(
                    task_id in repair and repair[task_id]["normalized"]["verification"].get("demo_exact")
                ),
                "repair_heldout": bool(
                    task_id in repair and any(repair[task_id]["normalized"]["verification"].get("test_query_exact") or [])
                ),
                "repair_all_training": bool(
                    task_id in repair and repair[task_id]["normalized"]["verification"].get("solved")
                ),
                "two_pass_any_visible_pair": visible_any_pair,
                "two_pass_visible_all": visible_all,
                "two_pass_heldout": heldout,
                "two_pass_all_training": all_training,
                "repair_on_opencode_solved": label,
            }
        )

    gates = {}
    for feature in (
        "two_pass_any_visible_pair", "two_pass_visible_all", "two_pass_heldout", "two_pass_all_training"
    ):
        selected = [row for row in rows if row[feature]]
        rejected = [row for row in rows if not row[feature]]
        a = sum(row["repair_on_opencode_solved"] for row in selected)
        c = sum(row["repair_on_opencode_solved"] for row in rejected)
        gates[feature] = {
            "selected_tasks": len(selected), "selected_solves": a,
            "rejected_tasks": len(rejected), "rejected_solves": c,
            "fisher_greater_p": fisher_greater(a, len(selected)-a, c, len(rejected)-c)
            if selected and rejected else None,
        }
    result = {
        "schema": "qwen27-loo-code-repair-dev16-analysis-v1",
        "status": "complete",
        "task_count": len(rows),
        "repair_attempts": len(repair),
        "incremental_generation_wall_seconds": repair_summary["generation"]["wall_seconds"],
        "incremental_completion_tokens": repair_summary["generation"]["completion_tokens"],
        "repair_candidate_counts": {
            "any_visible_pair": sum(any(row["normalized"]["verification"].get("train_pair_exact") or []) for row in repair.values()),
            "all_visible_pairs": sum(bool(row["normalized"]["verification"].get("demo_exact")) for row in repair.values()),
            "heldout_pair": sum(any(row["normalized"]["verification"].get("test_query_exact") or []) for row in repair.values()),
            "all_training_pairs": sum(bool(row["normalized"]["verification"].get("solved")) for row in repair.values()),
        },
        "two_pass_gates": gates,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    counts = result["repair_candidate_counts"]
    lines = [
        "# Qwen-27B fast replacement-code pass · dev16", "",
        f"Repaired {len(repair)} first-pass failures in {result['incremental_generation_wall_seconds']:.1f}s "
        f"using {result['incremental_completion_tokens']:,} completion tokens.", "",
        f"Repair candidates: {counts['any_visible_pair']} passed at least one visible pair; "
        f"{counts['all_visible_pairs']} passed all visible pairs; {counts['heldout_pair']} passed the "
        f"withheld pair; {counts['all_training_pairs']} passed every training pair.", "",
        "| Two-pass gate | Selected OpenCode solves/tasks | Rejected solves/tasks | Fisher p |",
        "|---|---:|---:|---:|",
    ]
    for feature, gate in gates.items():
        p = gate["fisher_greater_p"]
        lines.append(
            f"| `{feature}` | {gate['selected_solves']}/{gate['selected_tasks']} | "
            f"{gate['rejected_solves']}/{gate['rejected_tasks']} | {'n/a' if p is None else f'{p:.3f}'} |"
        )
    lines += ["", "This is an exploratory mechanism test on a panel whose OpenCode outcomes are already known.", ""]
    args.markdown.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
