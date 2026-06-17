#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _count(score: dict[str, Any], key: str) -> int:
    count_key = f"{key}_solved_tasks"
    if count_key in score:
        return int(score[count_key])
    total = int(score.get("num_test_cases") or score.get("total_tasks") or 100)
    return int(round(float(score.get(f"{key}_score", 0.0)) * total))


def _task_set(score: dict[str, Any], key: str) -> set[str]:
    return set(score.get(f"{key}_solved_task_ids") or [])


def _param(params: dict[str, Any], name: str, default: int | None = None) -> int | None:
    value = params.get(name, default)
    if value is None:
        return None
    return int(value)


def _load_rows(path: Path, default_inference_items: int | None) -> list[dict[str, Any]]:
    report = json.loads(path.read_text())
    rows: list[dict[str, Any]] = []
    for combo in report.get("combinations") or []:
        if combo.get("status") != "success":
            continue
        score = combo.get("score") or {}
        params = combo.get("parameters_used") or {}
        ttt_items = _param(params, "training.target_total_ttt_items")
        inference_items = _param(
            params,
            "inference.target_total_inference_items",
            default_inference_items,
        )
        if ttt_items is None or inference_items is None:
            continue
        rows.append(
            {
                "report": str(path),
                "combo": combo.get("combination_id"),
                "ttt_items": ttt_items,
                "inference_items": inference_items,
                "top1": _count(score, "top1"),
                "top2": _count(score, "top2"),
                "topmax": _count(score, "top_max"),
                "pixel_acc_top2": float(score.get("pixel_acc_top2", 0.0)),
                "avg_pos": score.get("avg_correct_position"),
                "median_pos": score.get("median_correct_position"),
                "duration_h": float(combo.get("duration_sec") or 0.0) / 3600.0,
                "top1_set": _task_set(score, "top1"),
                "top2_set": _task_set(score, "top2"),
                "topmax_set": _task_set(score, "top_max"),
            }
        )
    return rows


def _fmt_float(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.3f}"


def _print_rows(rows: list[dict[str, Any]]) -> None:
    print("rows")
    print(
        "\t".join(
            [
                "ttt",
                "airv",
                "top1",
                "top2",
                "topmax",
                "gap_max_to_top2",
                "avg_pos",
                "median_pos",
                "pixel2",
                "duration_h",
                "report",
                "combo",
            ]
        )
    )
    for row in sorted(rows, key=lambda r: (r["ttt_items"], r["inference_items"], str(r["report"]))):
        print(
            "\t".join(
                [
                    str(row["ttt_items"]),
                    str(row["inference_items"]),
                    str(row["top1"]),
                    str(row["top2"]),
                    str(row["topmax"]),
                    str(row["topmax"] - row["top2"]),
                    _fmt_float(row["avg_pos"]),
                    _fmt_float(row["median_pos"]),
                    _fmt_float(row["pixel_acc_top2"]),
                    _fmt_float(row["duration_h"]),
                    row["report"],
                    str(row["combo"]),
                ]
            )
        )


def _pair_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_max = before["topmax_set"]
    after_max = after["topmax_set"]
    before_top2 = before["top2_set"]
    after_top2 = after["top2_set"]
    before_top1 = before["top1_set"]
    after_top1 = after["top1_set"]
    avg_before = before.get("avg_pos")
    avg_after = after.get("avg_pos")
    return {
        "top1_delta": after["top1"] - before["top1"],
        "top2_delta": after["top2"] - before["top2"],
        "topmax_delta": after["topmax"] - before["topmax"],
        "new_topmax": len(after_max - before_max),
        "lost_topmax": len(before_max - after_max),
        "promoted_max_to_top2": len((before_max - before_top2) & after_top2),
        "promoted_max_to_top1": len((before_max - before_top1) & after_top1),
        "lost_top2": len(before_top2 - after_top2),
        "avg_pos_delta": None
        if avg_before is None or avg_after is None
        else float(avg_after) - float(avg_before),
    }


def _print_axis(rows: list[dict[str, Any]], group_key: str, sweep_key: str, title: str) -> None:
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row[group_key], []).append(row)
    print()
    print(title)
    print(
        "\t".join(
            [
                "fixed",
                "from",
                "to",
                "d_top1",
                "d_top2",
                "d_topmax",
                "new_topmax",
                "lost_topmax",
                "promoted_max_to_top2",
                "promoted_max_to_top1",
                "lost_top2",
                "d_avg_pos",
            ]
        )
    )
    for fixed, group_rows in sorted(groups.items()):
        ordered = sorted(group_rows, key=lambda row: row[sweep_key])
        for before, after in zip(ordered, ordered[1:]):
            delta = _pair_delta(before, after)
            print(
                "\t".join(
                    [
                        str(fixed),
                        str(before[sweep_key]),
                        str(after[sweep_key]),
                        str(delta["top1_delta"]),
                        str(delta["top2_delta"]),
                        str(delta["topmax_delta"]),
                        str(delta["new_topmax"]),
                        str(delta["lost_topmax"]),
                        str(delta["promoted_max_to_top2"]),
                        str(delta["promoted_max_to_top1"]),
                        str(delta["lost_top2"]),
                        _fmt_float(delta["avg_pos_delta"]),
                    ]
                )
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize CodeT5 SidecarRank-AIRV TTT/inference scaling reports."
    )
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument(
        "--default-inference-items",
        type=int,
        default=None,
        help="Used for older reports whose grid did not include inference item count.",
    )
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for report in args.reports:
        rows.extend(_load_rows(report, args.default_inference_items))

    if not rows:
        print("No successful rows with TTT and inference item counts found.")
        return 1

    _print_rows(rows)
    _print_axis(rows, "inference_items", "ttt_items", "ttt_sweep_fixed_airv")
    _print_axis(rows, "ttt_items", "inference_items", "airv_sweep_fixed_ttt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
