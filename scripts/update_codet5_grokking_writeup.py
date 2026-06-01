#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime
from pathlib import Path
from typing import Any


START = "<!-- CODET5_GROKKING_AUTO_RESULTS_START -->"
END = "<!-- CODET5_GROKKING_AUTO_RESULTS_END -->"


def _fmt_score(value: Any, total: int = 120) -> str:
    if value is None:
        return ""
    try:
        solved = float(value) * total
    except Exception:
        return str(value)
    return f"{solved:.3g}/{total}"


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


def _load_rows(patterns: list[str]) -> list[dict[str, Any]]:
    files: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        files.extend(Path(match) for match in matches)
    files = sorted(set(files))

    rows: list[dict[str, Any]] = []
    for path in files:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        title = str(data.get("title") or path.name).lower()
        name = path.name.lower()
        model = "codet5-large" if "large" in title or "large" in name else "codet5-small"
        for combo in data.get("combinations", []):
            if not isinstance(combo, dict):
                continue
            score = combo.get("score") or {}
            params = combo.get("parameters_used") or {}
            rows.append(
                {
                    "file": str(path),
                    "model": model,
                    "combo": combo.get("combination_id"),
                    "status": combo.get("status"),
                    "ttt_items": params.get("training.target_total_ttt_items"),
                    "epochs": params.get("training.num_train_epochs"),
                    "top1": score.get("top1_score"),
                    "top2": score.get("top2_score"),
                    "topmax": score.get("top_max_score"),
                    "top1_solved": score.get("top1_solved_tasks"),
                    "top2_solved": score.get("top2_solved_tasks"),
                    "topmax_solved": score.get("top_max_solved_tasks"),
                    "pixel2": score.get("pixel_acc_top2"),
                    "duration": combo.get("duration_sec"),
                    "run_id": combo.get("run_id"),
                    "error": combo.get("error"),
                }
            )
    return rows


def _sort_key(row: dict[str, Any]) -> tuple[str, int]:
    try:
        combo = int(row.get("combo"))
    except Exception:
        combo = 999999
    return str(row.get("model")), combo


def _table(rows: list[dict[str, Any]]) -> list[str]:
    out = [
        "| Model | Combo | TTT x Epochs | Status | Top-1 | IDs @1 | Top-2 | IDs @2 | Top-Max | IDs @max | Pixel @2 | Runtime | Run ID |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in sorted(rows, key=_sort_key):
        setting = ""
        if row.get("ttt_items") is not None and row.get("epochs") is not None:
            setting = f"{row['ttt_items']} x {row['epochs']}"
        out.append(
            "| "
            + " | ".join(
                [
                    str(row.get("model") or ""),
                    str(row.get("combo") if row.get("combo") is not None else ""),
                    setting,
                    str(row.get("status") or ""),
                    _fmt_score(row.get("top1")),
                    _fmt_count(row.get("top1_solved")),
                    _fmt_score(row.get("top2")),
                    _fmt_count(row.get("top2_solved")),
                    _fmt_score(row.get("topmax")),
                    _fmt_count(row.get("topmax_solved")),
                    _fmt_pct(row.get("pixel2")),
                    _fmt_duration(row.get("duration")),
                    str(row.get("run_id") or ""),
                ]
            )
            + " |"
        )
    return out


def _best_line(rows: list[dict[str, Any]], label: str) -> str:
    best = _best_row(rows)
    if best is None:
        return f"No completed {label} rows found yet."
    return (
        f"Best completed {label} row so far: `{best.get('ttt_items')} x {best.get('epochs')}` "
        f"(combo {best.get('combo')}), top-2 `{_fmt_score(best.get('top2'))}`, "
        f"raw IDs @2 `{_fmt_count(best.get('top2_solved'))}`, "
        f"pixel @2 `{_fmt_pct(best.get('pixel2'))}`."
    )


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    successful = [
        row for row in rows
        if row.get("status") == "success" and row.get("top2") is not None
    ]
    if not successful:
        return None
    return max(
        successful,
        key=lambda row: (
            float(row.get("top2") or 0.0),
            float(row.get("pixel2") or 0.0),
            float(row.get("topmax") or 0.0),
        ),
    )


def _setting(row: dict[str, Any] | None) -> str:
    if not row:
        return ""
    if row.get("ttt_items") is None or row.get("epochs") is None:
        return str(row.get("combo") or "")
    return f"{row.get('ttt_items')} x {row.get('epochs')}"


def _float_value(row: dict[str, Any] | None, key: str) -> float | None:
    if not row or row.get(key) is None:
        return None
    try:
        return float(row.get(key))
    except Exception:
        return None


def _large_conclusion(large_rows: list[dict[str, Any]], small_rows: list[dict[str, Any]]) -> str:
    completed_large = [row for row in large_rows if row.get("status") == "success"]
    if len(completed_large) < 3:
        return f"Large grid status: {len(completed_large)}/3 rows complete; final repetition conclusion pending."

    best_large = _best_row(large_rows)
    best_small = _best_row(small_rows)
    baseline = next(
        (
            row for row in completed_large
            if str(row.get("ttt_items")) == "20000" and str(row.get("epochs")) == "1"
        ),
        completed_large[0] if completed_large else None,
    )
    best_top2 = _float_value(best_large, "top2") or 0.0
    baseline_top2 = _float_value(baseline, "top2") or 0.0
    delta = (best_top2 - baseline_top2) * 120
    if best_large and baseline and best_large is not baseline:
        repetition = (
            f"Repetition changed the large-model best from `{_setting(baseline)}` "
            f"to `{_setting(best_large)}` ({delta:+.3g}/120 top-2 weighted points)."
        )
    else:
        repetition = (
            f"Repeated smaller TTT rows did not beat the large-model baseline "
            f"`{_setting(baseline)}` on top-2."
        )

    if best_small:
        large_vs_small = ((_float_value(best_large, "top2") or 0.0) - (_float_value(best_small, "top2") or 0.0)) * 120
        comparison = (
            f"Best CodeT5-large is `{_setting(best_large)}` at "
            f"{_fmt_score(best_large.get('top2'))}, versus best CodeT5-small "
            f"`{_setting(best_small)}` at {_fmt_score(best_small.get('top2'))} "
            f"({large_vs_small:+.3g}/120 top-2 weighted points)."
        )
    else:
        comparison = f"Best CodeT5-large is `{_setting(best_large)}` at {_fmt_score(best_large.get('top2'))}."

    return f"Final large-grid conclusion: {repetition} {comparison}"


def _build_block(rows: list[dict[str, Any]]) -> str:
    large_rows = [row for row in rows if row.get("model") == "codet5-large"]
    completed_large = [row for row in large_rows if row.get("status") == "success"]
    lines = [
        START,
        "",
        f"Auto-updated CodeT5 ARC-AGI-2 grokking result snapshot: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.",
        "",
    ]
    if large_rows:
        lines.append("CodeT5-large completed/attempted rows:")
        lines.append("")
        lines.extend(_table(large_rows))
        lines.append("")
        lines.append(_best_line(large_rows, "CodeT5-large"))
        lines.append("")
        small_rows = [row for row in rows if row.get("model") == "codet5-small"]
        lines.append(_large_conclusion(large_rows, small_rows))
    else:
        lines.append("No CodeT5-large report rows have been written yet.")
    lines.append("")
    if completed_large:
        all_rows = [row for row in rows if row.get("model") in {"codet5-small", "codet5-large"}]
        lines.append("Small-vs-large context table:")
        lines.append("")
        lines.extend(_table(all_rows))
        lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Update CodeT5 grokking results block in the writeup.")
    parser.add_argument("--docs-path", default="docs/RESULTS_2026_WRITEUP.md")
    parser.add_argument(
        "--reports",
        nargs="*",
        default=["test_reports/*codet5_*arc2_eval_grokking*.json"],
        help="Report globs to include.",
    )
    args = parser.parse_args()

    docs_path = Path(args.docs_path)
    text = docs_path.read_text(encoding="utf-8")
    rows = _load_rows(args.reports)
    block = _build_block(rows)

    if START in text and END in text:
        before = text.split(START, 1)[0]
        after = text.split(END, 1)[1]
        updated = before + block + after
    else:
        anchor = "\nAn earlier CodeT5-large attempt,"
        if anchor not in text:
            raise RuntimeError(f"Could not find insertion anchor in {docs_path}")
        updated = text.replace(anchor, "\n" + block + "\n" + anchor, 1)

    if updated != text:
        docs_path.write_text(updated, encoding="utf-8")
        print(f"Updated {docs_path}")
    else:
        print(f"No changes needed in {docs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
