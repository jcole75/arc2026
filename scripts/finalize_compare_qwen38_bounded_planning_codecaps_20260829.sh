#!/usr/bin/env bash
set -Eeuo pipefail

runs=/media/jcole75/8T/arc2026-runs
output=$runs/qwen38-bounded-planning-codecap-selection-20260829
a8c32=$runs/qwen38_27b_nvfp4_kaggle_bounded8k_code32k_easy4_c4_gh200a_20260829
a4c32=$runs/qwen38_27b_nvfp4_bounded4k_code32k_easy4_c4_gh200a_20260829
a8c30=$runs/qwen38_27b_nvfp4_bounded8k_code30k_easy4_c4_gh200a_20260829
b8c32=$runs/qwen38_27b_nvfp4_bounded8k_code32k_holdout15_c8_gh200b_20260829
b8c30=$runs/qwen38_27b_nvfp4_bounded8k_code30k_holdout15_c8_gh200b_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ ! -e "$output" ]]
for archive in "$a8c32" "$a4c32" "$a8c30" "$b8c32" "$b8c30"; do
  say "waiting for immutable audit: $archive"
  while [[ ! -e "$archive/AUDIT_COMPLETE" || ! -s "$archive/independent_score.json" || ! -s "$archive/SHA256SUMS" ]]; do
    sleep 20
  done
  (cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
done

mkdir "$output"
python3 - \
  "$a8c32/independent_score.json" \
  "$a4c32/independent_score.json" \
  "$a8c30/independent_score.json" \
  "$b8c32/independent_score.json" \
  "$b8c30/independent_score.json" \
  "$output/comparison.json" "$output/COMPARISON.md" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

score_paths = [Path(value) for value in sys.argv[1:6]]
output_path, markdown_path = map(Path, sys.argv[6:8])
specs = (
    ("A easy4 8K-plan/32K-code", "easy4", 8192, 32768, 4),
    ("A easy4 4K-plan/32K-code", "easy4", 4096, 32768, 4),
    ("A easy4 8K-plan/30K-code", "easy4", 8192, 30000, 4),
    ("B holdout15 8K-plan/32K-code", "holdout15", 8192, 32768, 8),
    ("B holdout15 8K-plan/30K-code", "holdout15", 8192, 30000, 8),
)
rows = []
for path, (label, panel, planning, coding, concurrency) in zip(score_paths, specs, strict=True):
    raw = path.read_bytes()
    score = json.loads(raw)
    wall = float(score["orchestrator_wall_seconds"])
    exact = int(score["fully_solved_tasks_top2"])
    official = float(score["official_top2_points"])
    strict = float(score["strict_top2_points"])
    rows.append({
        "label": label,
        "panel": panel,
        "planning_budget": planning,
        "coding_limit": coding,
        "concurrency": concurrency,
        "task_ids": [task["task_id"] for task in score["tasks"]],
        "task_count": score["task_count"],
        "query_count": score["query_count"],
        "official_top2_points": official,
        "strict_top2_points": strict,
        "fully_solved_tasks_top2": exact,
        "error_queries": score["error_queries"],
        "wall_seconds": wall,
        "official_points_per_hour": official * 3600.0 / wall,
        "exact_solves_per_hour": exact * 3600.0 / wall,
        "score_path": str(path),
        "score_sha256": hashlib.sha256(raw).hexdigest(),
    })

for panel in {row["panel"] for row in rows}:
    task_sets = {tuple(row["task_ids"]) for row in rows if row["panel"] == panel}
    if len(task_sets) != 1:
        raise SystemExit(f"{panel} comparison does not use one exact task panel")
for row in rows:
    if row["task_count"] != len(row["task_ids"]):
        raise SystemExit(f"{row['label']} task-count mismatch")

def select(panel_rows):
    # User priority: retain arms within one exact solve of the panel maximum,
    # then maximize official points/hour, total official points, strict points,
    # exact solves/hour, and finally prefer the smaller token envelope.
    max_exact = max(row["fully_solved_tasks_top2"] for row in panel_rows)
    eligible = [row for row in panel_rows if row["fully_solved_tasks_top2"] >= max_exact - 1]
    return max(eligible, key=lambda row: (
        row["official_points_per_hour"],
        row["official_top2_points"],
        row["strict_top2_points"],
        row["exact_solves_per_hour"],
        -row["planning_budget"],
        -row["coding_limit"],
    ))

selections = {
    panel: select([row for row in rows if row["panel"] == panel])["label"]
    for panel in ("easy4", "holdout15")
}
payload = {
    "status": "complete",
    "protocol": "bounded-planning-codecap-selection-v1",
    "selection_rule": (
        "within one exact solve of panel maximum; then official points/hour, "
        "official points, strict points, exact solves/hour, smaller envelope"
    ),
    "kaggle_constraint": (
        "32K coding is infrastructure-invalid on the current Kaggle OpenCode "
        "path because 33,537 input plus 32,000 requested output exceeds 65,536"
    ),
    "rows": rows,
    "panel_selections": selections,
}
output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
lines = [
    "# Qwen3.8 bounded-planning and coding-cap comparison",
    "",
    f"Easy4 selection: **{selections['easy4']}**.",
    f"Holdout15 selection: **{selections['holdout15']}**.",
    "",
    "| Arm | Official | Strict | Exact | Errors | Wall h | Official/h | Exact/h |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for row in rows:
    lines.append(
        f"| {row['label']} | {row['official_top2_points']:.3f} | "
        f"{row['strict_top2_points']:.3f} | {row['fully_solved_tasks_top2']} | "
        f"{row['error_queries']} | {row['wall_seconds']/3600:.3f} | "
        f"{row['official_points_per_hour']:.3f} | {row['exact_solves_per_hour']:.3f} |"
    )
markdown_path.write_text("\n".join(lines) + "\n")
PY
find "$output" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$output/SHA256SUMS"
(cd "$output" && sha256sum -c SHA256SUMS >/dev/null)
touch "$output/AUDIT_COMPLETE"
say "terminal bounded planning/code-cap comparison written to $output"
