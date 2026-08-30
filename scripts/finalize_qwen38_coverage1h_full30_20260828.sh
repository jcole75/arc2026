#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
archive=/media/jcole75/8T/arc2026-runs/qwen38-codeonly-ctx16k-coverage1h-full30-20260828
expected=$repo/eval_out/qwen38_codeonly_ctx16k_coverage1h_expected_settings_20260828.json

a_first=$dashboard/grouped-gh200a-codeonly-xhigh-ctx16k-coverage1h-c8-holdout15-20260828.json
a_second=$dashboard/grouped-gh200a-codeonly-xhigh-ctx16k-coverage1h-c8-second15-20260828.json
b_first=$dashboard/grouped-gh200b-codeonly-medium-ctx16k-coverage1h-c8-holdout15-20260828.json
b_second=$dashboard/grouped-gh200b-codeonly-medium-ctx16k-coverage1h-c8-second15-20260828.json
a_full=$dashboard/grouped-gh200a-codeonly-xhigh-ctx16k-coverage1h-c8-full30-20260828.json
b_full=$dashboard/grouped-gh200b-codeonly-medium-ctx16k-coverage1h-c8-full30-20260828.json

cd "$repo"
[[ ! -e "$archive" ]]

is_final() {
  local path=$1
  [[ -s "$path" ]] && python3 - "$path" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
raise SystemExit(0 if (d.get("state") or {}).get("final") else 1)
PY
}

echo "[$(date -Is)] waiting for four terminal coverage dashboards"
while ! is_final "$a_first" || ! is_final "$a_second" ||
      ! is_final "$b_first" || ! is_final "$b_second"; do
  sleep 30
done

# Freeze dashboard sources before aggregation so their provenance hashes cannot
# drift merely because a completed watcher refreshed its timestamp.
systemctl --user stop \
  arc-dashboard-gh200a-codeonly-xhigh16k-coverage1h-20260828.service \
  arc-dashboard-gh200a-codeonly-xhigh16k-coverage1h-second15-20260828.service \
  arc-dashboard-gh200b-codeonly-medium16k-coverage1h-20260828.service \
  arc-dashboard-gh200b-codeonly-medium16k-coverage1h-second15-20260828.service

python3 scripts/aggregate_arc_taskgroup_dashboards.py \
  "$a_first" "$a_second" \
  --expected-settings-json "$expected" \
  --output-json "$a_full" \
  --output-html "${a_full%.json}.html"
python3 scripts/aggregate_arc_taskgroup_dashboards.py \
  "$b_first" "$b_second" \
  --expected-settings-json "$expected" \
  --output-json "$b_full" \
  --output-html "${b_full%.json}.html"

mkdir "$archive"
python3 - "$a_full" "$b_full" "$a_first" "$a_second" "$b_first" "$b_second" "$archive/comparison.json" "$archive/AUDIT.md" <<'PY'
import json, sys
from pathlib import Path

a_path, b_path = map(Path, sys.argv[1:3])
source_paths = list(map(Path, sys.argv[3:7]))
comparison_path, audit_path = map(Path, sys.argv[7:9])

def summarize(label, full_path, sources):
    data = json.load(open(full_path))
    metrics = data["metrics"]
    if not (data.get("state") or {}).get("final"):
        raise SystemExit(f"{label} aggregate is not terminal")
    if metrics.get("expected_tasks") != 30 or metrics.get("completed_protocol_clean_tasks") != 30:
        raise SystemExit(f"{label} is not 30/30 protocol-clean")
    if (data.get("protocol_metrics") or {}).get("successful_forbidden_tasks") != 0:
        raise SystemExit(f"{label} contains successful forbidden access")
    source_wall = 0.0
    source_hashes = {}
    import hashlib
    for path in sources:
        raw = path.read_bytes()
        source_hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        source = json.loads(raw)
        wall = (source.get("state") or {}).get("wall_seconds")
        if not isinstance(wall, (int, float)) or wall <= 0:
            raise SystemExit(f"{label} source has no positive wall time: {path}")
        source_wall += float(wall)
    hours = source_wall / 3600.0
    solved_top1 = int(metrics.get("fully_solved_tasks_top1") or 0)
    solved_top2 = int(metrics.get("fully_solved_tasks_top2") or 0)
    return {
        "label": label,
        "full_dashboard": str(full_path),
        "source_dashboard_sha256": source_hashes,
        "source_wall_seconds_sum": source_wall,
        "official_top1_points": metrics["official_top1_points"],
        "official_top2_points": metrics["official_top2_points"],
        "strict_top1_points": metrics["strict_no_test_execution_top1_points"],
        "strict_top2_points": metrics["strict_no_test_execution_top2_points"],
        "fully_solved_tasks_top1": solved_top1,
        "fully_solved_tasks_top2": solved_top2,
        "fully_solved_tasks_top1_per_hour": solved_top1 / hours,
        "fully_solved_tasks_top2_per_hour": solved_top2 / hours,
        "official_top2_points_per_hour": metrics["official_top2_points"] / hours,
        "errors": metrics["errors"],
    }

a = summarize("xhigh", a_path, source_paths[:2])
b = summarize("medium", b_path, source_paths[2:])
ranked = sorted(
    [a, b],
    key=lambda row: (
        -row["fully_solved_tasks_top2"],
        -row["official_top2_points"],
        -row["strict_top2_points"],
        row["source_wall_seconds_sum"],
    ),
)
payload = {
    "protocol": "qwen38-codeonly-ctx16k-coverage1h-full30-comparison-v1",
    "primary_metric": "fully_solved_tasks_top2_then_official_top2_then_strict_top2_then_wall",
    "arms": [a, b],
    "winner": ranked[0]["label"],
}
comparison_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
audit_path.write_text(
    "# Qwen3.8 coverage-first full30 audit\n\n"
    f"Winner by preregistered ordering: **{payload['winner']}**.\n\n"
    "Both arms contain 30/30 completed protocol-clean tasks, zero successful "
    "forbidden accesses, and exact 16K/12K/3600-second settings. Scores were "
    "independently recomputed from the two disjoint dashboard shards.\n"
)
PY

for path in "$a_first" "${a_first%.json}.html" "$a_second" "${a_second%.json}.html" \
            "$b_first" "${b_first%.json}.html" "$b_second" "${b_second%.json}.html" \
            "$a_full" "${a_full%.json}.html" "$b_full" "${b_full%.json}.html" \
            "$expected"; do
  cp --reflink=auto "$path" "$archive/"
done
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
echo "[$(date -Is)] immutable coverage full30 archive: $archive"
