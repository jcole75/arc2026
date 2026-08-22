#!/usr/bin/env python3
"""Create a paired, dev-selected comparison of two Qwen3.5 ARC LoRA runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from qwen38_arc_session_report import cell_stats
from summarize_qwen35_arc_text_lora import build_report


def _key(row: dict[str, Any]) -> tuple[str, int, int]:
    return str(row["task_id"]), int(row["test_index"]), int(row.get("view", 0))


def paired_split(base: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    base_rows = base.get("rows_detail") or []
    candidate_rows = candidate.get("rows_detail") or []
    base_keys = [_key(row) for row in base_rows]
    candidate_keys = [_key(row) for row in candidate_rows]
    if base_keys != candidate_keys:
        raise ValueError(
            f"Paired query keys differ: base={len(base_keys)} candidate={len(candidate_keys)}"
        )

    query_transitions = {"both_exact": 0, "base_only": 0, "candidate_only": 0, "neither": 0}
    base_task_rows: dict[str, list[bool]] = {}
    candidate_task_rows: dict[str, list[bool]] = {}
    base_cells = candidate_cells = cell_total = changed = 0
    for base_row, candidate_row in zip(base_rows, candidate_rows, strict=True):
        if base_row.get("target") != candidate_row.get("target"):
            raise ValueError(f"Paired targets differ for {_key(base_row)}")
        base_exact = bool(base_row.get("exact"))
        candidate_exact = bool(candidate_row.get("exact"))
        if base_exact and candidate_exact:
            query_transitions["both_exact"] += 1
        elif base_exact:
            query_transitions["base_only"] += 1
        elif candidate_exact:
            query_transitions["candidate_only"] += 1
        else:
            query_transitions["neither"] += 1
        task_id = str(base_row["task_id"])
        base_task_rows.setdefault(task_id, []).append(base_exact)
        candidate_task_rows.setdefault(task_id, []).append(candidate_exact)
        base_stats = cell_stats(base_row.get("prediction"), base_row.get("target"))
        candidate_stats = cell_stats(candidate_row.get("prediction"), candidate_row.get("target"))
        if int(base_stats["cell_total"]) != int(candidate_stats["cell_total"]):
            raise ValueError(f"Paired cell totals differ for {_key(base_row)}")
        base_cells += int(base_stats["cell_correct"])
        candidate_cells += int(candidate_stats["cell_correct"])
        cell_total += int(base_stats["cell_total"])
        changed += int(base_row.get("prediction") != candidate_row.get("prediction"))

    task_transitions = {"both_exact": 0, "base_only": 0, "candidate_only": 0, "neither": 0}
    for task_id in base_task_rows:
        base_exact = all(base_task_rows[task_id])
        candidate_exact = all(candidate_task_rows[task_id])
        if base_exact and candidate_exact:
            task_transitions["both_exact"] += 1
        elif base_exact:
            task_transitions["base_only"] += 1
        elif candidate_exact:
            task_transitions["candidate_only"] += 1
        else:
            task_transitions["neither"] += 1
    return {
        "queries": len(base_rows),
        "tasks": len(base_task_rows),
        "query_transitions": query_transitions,
        "task_transitions": task_transitions,
        "exact_query_delta": query_transitions["candidate_only"] - query_transitions["base_only"],
        "exact_task_delta": task_transitions["candidate_only"] - task_transitions["base_only"],
        "base_cell_accuracy": base_cells / cell_total if cell_total else 0.0,
        "candidate_cell_accuracy": candidate_cells / cell_total if cell_total else 0.0,
        "cell_accuracy_delta": (candidate_cells - base_cells) / cell_total if cell_total else 0.0,
        "changed_predictions": changed,
    }


def build_comparison(
    base_run: dict[str, Any],
    candidate_run: dict[str, Any],
    base_path: Path,
    candidate_path: Path,
) -> dict[str, Any]:
    paired = {
        split: paired_split(base_run[split], candidate_run[split])
        for split in ("dev", "holdout30")
    }
    dev_delta = int(paired["dev"]["exact_task_delta"])
    selection = "candidate" if dev_delta > 0 else "base" if dev_delta < 0 else "inconclusive_tie"
    return {
        "status": "complete",
        "base_run_json": str(base_path),
        "candidate_run_json": str(candidate_path),
        "selection_split": "dev",
        "selection": selection,
        "holdout_used_for_selection": False,
        "repeatability_warning": "This is one matched rank ablation, not a multi-seed replication.",
        "base_summary": build_report(base_run, base_path),
        "candidate_summary": build_report(candidate_run, candidate_path),
        "paired": paired,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Qwen3.5-27B LoRA paired rank comparison",
        "",
        f"Dev-only selection: **{report['selection']}**. Holdout30 was not used for selection.",
        "",
        "| Split | r16-only exact queries | r32-only exact queries | Exact-task delta | Cell delta | Changed predictions |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("dev", "holdout30"):
        row = report["paired"][split]
        lines.append(
            f"| {split} | {row['query_transitions']['base_only']} | "
            f"{row['query_transitions']['candidate_only']} | {row['exact_task_delta']:+d} | "
            f"{100 * row['cell_accuracy_delta']:+.2f} pp | {row['changed_predictions']}/{row['queries']} |"
        )
    lines.extend(["", f"Warning: {report['repeatability_warning']}", ""])
    return "\n".join(lines)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_run_json", type=Path)
    parser.add_argument("candidate_run_json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base_run = json.loads(args.base_run_json.read_text(encoding="utf-8"))
    candidate_run = json.loads(args.candidate_run_json.read_text(encoding="utf-8"))
    report = build_comparison(base_run, candidate_run, args.base_run_json, args.candidate_run_json)
    _atomic_write(args.output, json.dumps(report, indent=2) + "\n")
    _atomic_write(args.output.with_suffix(".md"), render_markdown(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
