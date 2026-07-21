#!/usr/bin/env python3
"""Summarize matched CodeT5 component-ablation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCORE_FIELDS = (
    "top1_score",
    "top2_score",
    "top_max_score",
    "pixel_acc_top1",
    "pixel_acc_top2",
)


def parse_report_spec(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError("report must have the form LABEL=PATH")
    return label, Path(raw_path)


def load_report(label: str, path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    combinations = payload.get("combinations") or []
    successful = [row for row in combinations if row.get("status") == "success"]
    if len(successful) != 1:
        raise ValueError(f"{path}: expected one successful combination, found {len(successful)}")
    combination = successful[0]
    score = combination.get("score") or {}
    missing = [field for field in SCORE_FIELDS if field not in score]
    if missing:
        raise ValueError(f"{path}: missing score fields: {', '.join(missing)}")
    return {
        "label": label,
        "report": str(path.resolve()),
        "run_id": payload.get("run_id"),
        "duration_sec": combination.get("duration_sec"),
        **{field: score[field] for field in SCORE_FIELDS},
        "top1_solved_task_ids": score.get("top1_solved_task_ids", []),
        "top2_solved_task_ids": score.get("top2_solved_task_ids", []),
        "top_max_solved_task_ids": score.get("top_max_solved_task_ids", []),
    }


def markdown_table(rows: list[dict[str, Any]]) -> str:
    baseline = rows[0]
    lines = [
        "# CodeT5 ARC-AGI-2 holdout30 component sweep",
        "",
        "| Variant | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 | Δ Top-2 | Runtime |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        runtime = row["duration_sec"]
        runtime_text = f"{runtime / 60:.1f}m" if isinstance(runtime, (int, float)) else "n/a"
        lines.append(
            "| {label} | {top1_score:.4f} | {top2_score:.4f} | "
            "{top_max_score:.4f} | {pixel_acc_top1:.4f} | {pixel_acc_top2:.4f} | "
            "{delta:+.4f} | {runtime} |".format(
                **row,
                delta=row["top2_score"] - baseline["top2_score"],
                runtime=runtime_text,
            )
        )
    lines.extend(["", "## Exact-solve task changes versus baseline", ""])
    baseline_top2 = set(baseline["top2_solved_task_ids"])
    baseline_topmax = set(baseline["top_max_solved_task_ids"])
    for row in rows[1:]:
        top2 = set(row["top2_solved_task_ids"])
        topmax = set(row["top_max_solved_task_ids"])
        lines.extend(
            [
                f"- **{row['label']}**: top-2 added "
                f"{sorted(top2 - baseline_top2) or 'none'}, lost "
                f"{sorted(baseline_top2 - top2) or 'none'}; top-max added "
                f"{sorted(topmax - baseline_topmax) or 'none'}, lost "
                f"{sorted(baseline_topmax - topmax) or 'none'}.",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", required=True, type=parse_report_spec)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    rows = [load_report(label, path) for label, path in args.report]
    if rows[0]["label"] != "baseline":
        raise ValueError("the first report must be labeled baseline")
    result = {
        "protocol": {
            "dataset": "ARC-AGI-2 fixed holdout30",
            "ttt_items": 20_000,
            "airv_items": 10_000,
            "seed": 42,
            "decoding": "standard, no LBR",
        },
        "variants": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    args.output_markdown.write_text(markdown_table(rows))
    print(args.output_markdown.read_text(), end="")


if __name__ == "__main__":
    main()
