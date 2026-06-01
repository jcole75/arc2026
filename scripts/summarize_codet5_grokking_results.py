#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any


def _fmt_score(value: Any, total: int | None = 120) -> str:
    if value is None:
        return ""
    try:
        numeric = float(value)
    except Exception:
        return str(value)
    if total:
        solved = numeric * total
        return f"{solved:.3g}/{total}"
    return f"{numeric:.4f}"


def _fmt_pct(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return str(value)


def _fmt_count(value: Any, total: int = 120) -> str:
    if value is None:
        return ""
    try:
        return f"{int(value)}/{total}"
    except Exception:
        return str(value)


def _fmt_duration(seconds: Any) -> str:
    if seconds is None:
        return ""
    try:
        seconds_f = float(seconds)
    except Exception:
        return str(seconds)
    hours = int(seconds_f // 3600)
    minutes = int((seconds_f % 3600) // 60)
    return f"{hours}h{minutes:02d}m"


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        data = json.load(f)

    rows: list[dict[str, Any]] = []
    title = data.get("title", path.stem)
    run_group = data.get("run_id", "")
    model = "codet5-large" if "large" in title.lower() or "large" in path.name.lower() else "codet5-small"

    for combo in data.get("combinations", []):
        score = combo.get("score") or {}
        params = combo.get("parameters_used") or {}
        rows.append(
            {
                "file": str(path),
                "model": model,
                "run_group": run_group,
                "combo": combo.get("combination_id"),
                "status": combo.get("status"),
                "ttt_items": params.get("training.target_total_ttt_items"),
                "epochs": params.get("training.num_train_epochs"),
                "top1_score": score.get("top1_score"),
                "top2_score": score.get("top2_score"),
                "topmax_score": score.get("top_max_score"),
                "top1_solved": score.get("top1_solved_tasks"),
                "top2_solved": score.get("top2_solved_tasks"),
                "topmax_solved": score.get("top_max_solved_tasks"),
                "pixel_top1": score.get("pixel_acc_top1"),
                "pixel_top2": score.get("pixel_acc_top2"),
                "duration_sec": combo.get("duration_sec"),
                "run_id": combo.get("run_id"),
                "error": combo.get("error"),
            }
        )
    return rows


def _sort_key(row: dict[str, Any]) -> tuple[str, int]:
    combo = row.get("combo")
    try:
        combo_i = int(combo)
    except Exception:
        combo_i = 999999
    return str(row.get("file")), combo_i


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize CodeT5 grokking grid result JSON files.")
    parser.add_argument("paths", nargs="*", help="JSON files or glob patterns to summarize.")
    args = parser.parse_args()

    patterns = args.paths or ["test_reports/*codet5_*arc2_eval_grokking*.json"]
    files: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            files.extend(Path(match) for match in matches)
        else:
            path = Path(pattern)
            if path.exists():
                files.append(path)

    files = sorted(set(files))
    if not files:
        print("No matching result JSON files found.")
        return 1

    rows: list[dict[str, Any]] = []
    for path in files:
        rows.extend(_load_rows(path))

    if not rows:
        print("No combinations found.")
        return 1

    rows.sort(key=_sort_key)

    headers = [
        "Model",
        "Combo",
        "TTT x Epochs",
        "Status",
        "Top-1",
        "IDs @1",
        "Top-2",
        "IDs @2",
        "Top-Max",
        "IDs @max",
        "Pixel @2",
        "Runtime",
        "Run ID",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        ttt = row.get("ttt_items")
        epochs = row.get("epochs")
        setting = f"{ttt} x {epochs}" if ttt is not None and epochs is not None else ""
        print(
            "| "
            + " | ".join(
                [
                    str(row.get("model") or ""),
                    str(row.get("combo") if row.get("combo") is not None else ""),
                    setting,
                    str(row.get("status") or ""),
                    _fmt_score(row.get("top1_score")),
                    _fmt_count(row.get("top1_solved")),
                    _fmt_score(row.get("top2_score")),
                    _fmt_count(row.get("top2_solved")),
                    _fmt_score(row.get("topmax_score")),
                    _fmt_count(row.get("topmax_solved")),
                    _fmt_pct(row.get("pixel_top2")),
                    _fmt_duration(row.get("duration_sec")),
                    str(row.get("run_id") or ""),
                ]
            )
            + " |"
        )

    successful = [row for row in rows if row.get("status") == "success" and row.get("top2_score") is not None]
    if successful:
        best = max(
            successful,
            key=lambda row: (
                float(row.get("top2_score") or 0),
                float(row.get("pixel_top2") or 0),
                float(row.get("topmax_score") or 0),
            ),
        )
        print()
        print(
            "Best by top-2: "
            f"{best.get('model')} combo {best.get('combo')} "
            f"({best.get('ttt_items')} x {best.get('epochs')}), "
            f"top-2={_fmt_score(best.get('top2_score'))}, "
            f"raw IDs @2={_fmt_count(best.get('top2_solved'))}, "
            f"pixel@2={_fmt_pct(best.get('pixel_top2'))}."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
