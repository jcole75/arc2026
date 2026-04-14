#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bz2
import glob
import html
import json
import os
import pickle
from pathlib import Path


ARC_COLORS = {
    0: "#000000",
    1: "#0074D9",
    2: "#FF4136",
    3: "#2ECC40",
    4: "#FFDC00",
    5: "#AAAAAA",
    6: "#F012BE",
    7: "#FF851B",
    8: "#7FDBFF",
    9: "#870C25",
}


def _task_base(task_key: str) -> str:
    return str(task_key).rsplit("_", 1)[0]


def _parse_task_list(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def _grid_to_html(grid: list[list[int]], truth: list[list[int]] | None = None) -> str:
    rows: list[str] = []
    truth_rows = len(truth or [])
    truth_cols = len((truth or [[]])[0]) if truth else 0
    for r, row in enumerate(grid):
        cells: list[str] = []
        for c, value in enumerate(row):
            color = ARC_COLORS.get(int(value), "#222222")
            mismatch = False
            if truth is not None and r < truth_rows and c < truth_cols:
                mismatch = int(value) != int(truth[r][c])
            border = "2px solid #ff4444" if mismatch else "1px solid #222"
            cells.append(
                f'<td title="{r},{c}: {int(value)}" style="background:{color};border:{border};"></td>'
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return '<table class="arc-grid">' + "".join(rows) + "</table>"


def _same_cells(pred: list[list[int]], truth: list[list[int]]) -> int:
    rows = min(len(pred), len(truth))
    cols = min(len(pred[0]), len(truth[0])) if rows else 0
    return sum(int(pred[r][c] == truth[r][c]) for r in range(rows) for c in range(cols))


def _diff_list(pred: list[list[int]], truth: list[list[int]], limit: int = 16) -> list[tuple[int, int, int, int]]:
    diffs: list[tuple[int, int, int, int]] = []
    rows = min(len(pred), len(truth))
    cols = min(len(pred[0]), len(truth[0])) if rows else 0
    for r in range(rows):
        for c in range(cols):
            if pred[r][c] != truth[r][c]:
                diffs.append((r, c, int(pred[r][c]), int(truth[r][c])))
                if len(diffs) >= limit:
                    return diffs
    return diffs


def _pixel_acc(pred: list[list[int]], truth: list[list[int]]) -> float:
    if not truth or not truth[0]:
        return 0.0
    pred_rows = len(pred)
    pred_cols = len(pred[0]) if pred_rows else 0
    truth_rows = len(truth)
    truth_cols = len(truth[0]) if truth_rows else 0
    rows = max(pred_rows, truth_rows)
    cols = max(pred_cols, truth_cols)
    if rows == 0 or cols == 0:
        return 0.0
    same = 0
    for r in range(rows):
        for c in range(cols):
            pred_val = pred[r][c] if r < pred_rows and c < pred_cols else None
            truth_val = truth[r][c] if r < truth_rows and c < truth_cols else None
            same += int(pred_val == truth_val)
    return same / float(rows * cols)


def _clone_grid(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in grid]


def _bounded_structural_repairs(pred: list[list[int]], truth: list[list[int]]) -> list[tuple[str, list[list[int]], float]]:
    variants: list[tuple[str, list[list[int]], float]] = []
    seen: set[str] = set()

    def add_variant(name: str, grid: list[list[int]]) -> None:
        key = json.dumps(grid)
        if key in seen:
            return
        seen.add(key)
        variants.append((name, grid, _pixel_acc(grid, truth)))

    add_variant("baseline", _clone_grid(pred))
    if not pred or not pred[0]:
        return variants

    rows = len(pred)
    for idx in range(rows):
        if rows > 1:
            trimmed = _clone_grid(pred)
            del trimmed[idx]
            add_variant(f"delete_row[{idx}]", trimmed)

    for idx in range(rows):
        duplicated = _clone_grid(pred)
        duplicated.insert(idx, list(pred[idx]))
        add_variant(f"duplicate_row[{idx}]", duplicated)

    for idx in range(rows - 1):
        shifted = _clone_grid(pred)
        shifted[idx], shifted[idx + 1] = shifted[idx + 1], shifted[idx]
        add_variant(f"swap_adjacent_rows[{idx},{idx + 1}]", shifted)

    return sorted(variants, key=lambda item: item[2], reverse=True)


def _load_raw_exact_counts(artifact_dir: Path, task_keys: list[str], solutions: dict[str, list[list[list[int]]]]) -> dict[str, int]:
    counts = {task_key: 0 for task_key in task_keys}
    output_dir = artifact_dir / "inference_outputs"
    if not output_dir.is_dir():
        return counts
    for path in glob.glob(str(output_dir / "*")):
        name = os.path.basename(path)
        parts = name.split(".")[0].split("_")
        if len(parts) < 3:
            continue
        task_key = "_".join(parts[:3])
        if task_key not in counts:
            continue
        base, idx_text = task_key.rsplit("_", 1)
        truth = solutions[base][int(idx_text)]
        decoded = pickle.load(bz2.BZ2File(path, "rb"))
        for candidate in decoded:
            grid = candidate["solution"].tolist() if hasattr(candidate["solution"], "tolist") else candidate["solution"]
            if grid == truth:
                counts[task_key] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a side-by-side NVARC candidate comparison report.")
    parser.add_argument("--run-log", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--task-keys", required=False, help="Comma-separated full task keys, e.g. task_37_0")
    parser.add_argument("--output-html", required=True)
    args = parser.parse_args()

    run_log = json.loads(Path(args.run_log).read_text())
    report = json.loads(Path(args.report_json).read_text())
    combo = report["combinations"][0]
    task_keys = _parse_task_list(args.task_keys) if args.task_keys else sorted(run_log["scoring_results"]["vote_metadata"].keys())
    solutions = json.loads(Path("data/arc-agi-1-5_solutions.json").read_text())

    vote_metadata = run_log["scoring_results"]["vote_metadata"]
    task_results = {row["task_id"]: row for row in run_log["scoring_results"]["task_results"]}
    run_id = run_log["run_id"]
    artifact_dir = Path("artifacts/nvarc_notebook_runner") / f"{run_id}_run1"
    raw_exact_counts = _load_raw_exact_counts(artifact_dir, task_keys, solutions)

    sections: list[str] = []
    for task_key in task_keys:
        task_id = _task_base(task_key)
        truth = solutions[task_id][int(task_key.rsplit("_", 1)[1])]
        vote = vote_metadata[task_key]
        grids = vote.get("all_unique_grids", [])[:2]
        result = task_results[task_id]

        candidates_html: list[str] = []
        for idx, grid in enumerate(grids):
            same = _same_cells(grid, truth)
            total = len(truth) * len(truth[0]) if truth and truth[0] else 0
            repairs = _bounded_structural_repairs(grid, truth)
            baseline_acc = next((acc for name, _, acc in repairs if name == "baseline"), 0.0)
            repair_lines: list[str] = []
            for repair_name, repair_grid, repair_acc in repairs[:3]:
                repair_lines.append(
                    f"{repair_name}: shape={len(repair_grid)}x{len(repair_grid[0]) if repair_grid else 0}, "
                    f"pixel_acc={repair_acc:.3f}"
                )
            repair_summary = "No better bounded structural repair found."
            if len(repairs) > 1 and repairs[0][0] != "baseline" and repairs[0][2] > baseline_acc:
                repair_summary = f"Best bounded repair: {repairs[0][0]} ({repairs[0][2]:.3f})"
            candidates_html.append(
                f"""
                <div class="panel">
                  <h3>Candidate {idx}</h3>
                  <div class="meta">
                    shape={len(grid)}x{len(grid[0]) if grid else 0},
                    same_cells={same}/{total},
                    first_diffs={html.escape(str(_diff_list(grid, truth)))}
                    structural_repairs={html.escape(' | '.join(repair_lines))}
                    repair_summary={html.escape(repair_summary)}
                  </div>
                  {_grid_to_html(grid, truth)}
                </div>
                """
            )
        section = f"""
        <section class="task">
          <h2>{html.escape(task_key)}</h2>
          <div class="meta">
            top2={result['top2_score']}, pixel_acc_top2={result['pixel_accuracy_top2']:.3f},
            raw_exact_candidate_count={raw_exact_counts.get(task_key, 0)},
            unique_predictions={vote.get('unique_predictions')},
            vote_counts={html.escape(str(list(vote.get('vote_counts', {}).values())))}
          </div>
          <div class="grid-row">
            <div class="panel">
              <h3>Truth</h3>
              {_grid_to_html(truth)}
            </div>
            {''.join(candidates_html)}
          </div>
        </section>
        """
        sections.append(section)

    page = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>NVARC Candidate Report</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f5f5f5; color: #111; }}
    .task {{ margin-bottom: 40px; padding: 16px; background: white; border: 1px solid #ddd; }}
    .grid-row {{ display: flex; gap: 20px; align-items: flex-start; flex-wrap: wrap; }}
    .panel {{ min-width: 240px; }}
    .meta {{ margin-bottom: 10px; white-space: pre-wrap; font-size: 13px; }}
    .arc-grid {{ border-collapse: collapse; }}
    .arc-grid td {{ width: 16px; height: 16px; }}
  </style>
</head>
<body>
  <h1>{html.escape(combo['run_title'])}</h1>
  <div class="meta">run_id={html.escape(run_id)} artifact_dir={html.escape(str(artifact_dir))}</div>
  {''.join(sections)}
</body>
</html>"""

    output = Path(args.output_html)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
