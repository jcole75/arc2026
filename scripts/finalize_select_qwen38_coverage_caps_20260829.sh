#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runs=/media/jcole75/8T/arc2026-runs
dashboard_root=$runs/arc-sandbox-c30-dashboard
selection_root=$runs/qwen38-coverage-cap-selection-20260829
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
# This audit covers the tool copied into each isolated agent workspace.  The
# host-side OpenCode runner necessarily owns process and socket orchestration,
# so auditing it as though it were the sandbox tool is a category error.
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

wait_terminal() {
  local host=$1 remote_root=$2
  while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "python3 - '$remote_root/orchestrator.state.json'" <<'PY'
import json, sys
try:
    state = json.load(open(sys.argv[1]))
except (FileNotFoundError, json.JSONDecodeError):
    raise SystemExit(1)
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
raise SystemExit(0 if len(statuses) == 15 and all(x == "complete" for x in statuses) else 1)
PY
  do
    sleep 30
  done
}

wait_dashboard() {
  local json_path=$1
  while [[ ! -s "$json_path" ]] || ! python3 - "$json_path" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
raise SystemExit(0 if (data.get("state") or {}).get("final") else 1)
PY
  do
    sleep 10
  done
}

archive_arm() {
  local label=$1 host=$2 remote_root=$3 arm=$4 archive=$5 dashboard=$6 unit=$7 plan=$8 settings=$9
  say "waiting for terminal $label"
  wait_terminal "$host" "$remote_root"
  wait_dashboard "$dashboard.json"
  if [[ "$(systemctl --user show -p LoadState --value "$unit" 2>/dev/null || true)" == loaded ]]; then
    systemctl --user stop "$unit"
  fi
  if [[ -s "$archive/SHA256SUMS" ]]; then
    (cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
    say "verified existing immutable $label archive at $archive"
    return 0
  fi
  if [[ -e "$archive" ]]; then
    # Resume only a structurally complete interrupted archive.  Never replace
    # or silently merge a partial remote copy.
    [[ -d "$archive/run/$arm" ]]
    [[ -s "$archive/run/$arm/aggregate.records.json" ]]
    [[ -s "$archive/run/orchestrator.state.json" ]]
    [[ -s "$archive/$(basename "$dashboard").json" ]]
    say "resuming audit of structurally complete $label archive at $archive"
  else
    mkdir "$archive"
    mkdir "$archive/run"
    rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
    cp --reflink=auto "$dashboard.json" "$dashboard.html" "$plan" "$settings" "$archive/"
  fi

  .venv/bin/python scripts/independent_rescore_opencode_records.py \
    --records "$archive/run/$arm/aggregate.records.json" \
    --solutions "$solutions" \
    --orchestrator-state "$archive/run/orchestrator.state.json" \
    --output "$archive/independent_rescore.json"
  .venv/bin/python scripts/audit_opencode_sandbox_run.py \
    --records "$archive/run/$arm/aggregate.records.json" \
    --challenges "$challenges" \
    --scratch-root "$archive/run/$arm" \
    --runtime-tool "$runtime_tool" \
    --output "$archive/independent_protocol_audit.json"
  .venv/bin/python - "$archive/independent_rescore.json" "$archive/independent_protocol_audit.json" <<'PY'
import json, sys
score, audit = (json.load(open(path)) for path in sys.argv[1:])
for key, expected in {
    "task_count": 15,
    "query_count": 25,
    "protocol_clean_tasks": 15,
    "successful_forbidden_executions": 0,
}.items():
    if score.get(key) != expected:
        raise SystemExit(f"cap arm failed {key}: {score.get(key)} != {expected}")
if not audit.get("clean"):
    raise SystemExit("cap arm protocol audit is not clean")
if (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("cap arm has successful forbidden tool access")
if (audit.get("workspace_audit") or {}).get("issue_count") != 0:
    raise SystemExit("cap arm has a workspace issue")
PY
  find "$archive" -type f ! -name SHA256SUMS -print0 \
    | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
  (cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
  say "archived and audited $label at $archive"
}

cd "$repo"
[[ ! -e "$selection_root" ]]
[[ "$(sha256sum "$runtime_tool" | awk '{print $1}')" == 59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3 ]]

a28_remote=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_coverage1h_pre28k_xhigh_c8_holdout15_gh200a_20260828
a28_archive=$runs/qwen38_27b_nvfp4_coverage1h_pre28k_xhigh_c8_holdout15_gh200a_20260828
b30_remote=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_coverage1h_pre30k_xhigh_c8_holdout15_gh200b_20260828
b30_archive=$runs/qwen38_27b_nvfp4_coverage1h_pre30k_xhigh_c8_holdout15_gh200b_20260828
a32_archive=$runs/qwen38_27b_nvfp4_coverage1h_pre32k_xhigh_c8_holdout15_gh200a_20260828

archive_arm \
  a28 ubuntu@192.222.50.245 "$a28_remote" \
  coverage1h_pre28k_promptonly_stop_xhigh_c8_holdout15 "$a28_archive" \
  "$dashboard_root/grouped-gh200a-coverage1h-pre28k-xhigh-c8-holdout15-20260828" \
  arc-dashboard-gh200a-coverage1h-pre28k-xhigh-c8-holdout15-20260828.service \
  "$repo/docs/experiments/gh200a_coverage1h_pre28k_xhigh_c8_holdout15_plan_20260828.json" \
  "$repo/docs/experiments/gh200a_coverage1h_pre28k_xhigh_c8_holdout15_dashboard_settings_20260828.json"

archive_arm \
  b30 ubuntu@192.222.56.189 "$b30_remote" \
  coverage1h_pre30k_promptonly_stop_xhigh_c8_holdout15 "$b30_archive" \
  "$dashboard_root/grouped-gh200b-coverage1h-pre30k-xhigh-c8-holdout15-20260828" \
  arc-dashboard-gh200b-coverage1h-pre30k-xhigh-c8-holdout15-20260828.service \
  "$repo/docs/experiments/gh200b_coverage1h_pre30k_xhigh_c8_holdout15_plan_20260828.json" \
  "$repo/docs/experiments/gh200b_coverage1h_pre30k_xhigh_c8_holdout15_dashboard_settings_20260828.json"

(cd "$a32_archive" && sha256sum -c SHA256SUMS >/dev/null)
mkdir "$selection_root"
.venv/bin/python - \
  "$a28_archive/independent_rescore.json" \
  "$b30_archive/independent_rescore.json" \
  "$a32_archive/independent_rescore.json" \
  "$selection_root/selection.json" \
  "$selection_root/COMPARISON.md" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

paths = list(map(Path, sys.argv[1:4]))
output, markdown = map(Path, sys.argv[4:6])
specs = (
    ("28K", 28672, 28672, "GH200A"),
    ("30K", 32768, 30720, "GH200B"),
    ("32K", 32768, 32768, "GH200A"),
)
arms = []
for path, (label, output_limit, precommit_limit, host) in zip(paths, specs, strict=True):
    raw = path.read_bytes()
    score = json.loads(raw)
    wall = float(score["orchestrator_wall_seconds"])
    exact = int(score["fully_solved_tasks_top2"])
    arms.append({
        "label": label,
        "host": host,
        "output_limit": output_limit,
        "precommit_output_limit": precommit_limit,
        "score_path": str(path),
        "score_sha256": hashlib.sha256(raw).hexdigest(),
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "strict_top1_points": score["strict_top1_points"],
        "strict_top2_points": score["strict_top2_points"],
        "fully_solved_tasks_top2": exact,
        "error_queries": score["error_queries"],
        "wall_seconds": wall,
        "exact_solves_per_hour": exact * 3600.0 / wall,
        "official_top2_points_per_hour": score["official_top2_points"] * 3600.0 / wall,
    })

max_exact = max(row["fully_solved_tasks_top2"] for row in arms)
eligible = [row for row in arms if row["fully_solved_tasks_top2"] >= max_exact - 1]
selected = max(
    eligible,
    key=lambda row: (
        row["exact_solves_per_hour"],
        row["fully_solved_tasks_top2"],
        row["official_top2_points_per_hour"],
        row["official_top2_points"],
        row["strict_top2_points"],
        -row["precommit_output_limit"],
    ),
)
payload = {
    "status": "complete",
    "protocol": "coverage-cap-selection-v1",
    "task_panel": "same ARC-2 holdout first15, 25 queries",
    "selection_rule": (
        "retain arms within one exact solve of the maximum, then maximize exact "
        "solves/hour, total exact solves, official points/hour, official points, "
        "strict points, and finally the smaller cap"
    ),
    "arms": arms,
    "selected_label": selected["label"],
    "selected_output_limit": selected["output_limit"],
    "selected_precommit_output_limit": selected["precommit_output_limit"],
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
lines = [
    "# Qwen3.8 coverage-cap terminal comparison",
    "",
    f"Selected **{selected['label']}** by the frozen solves/hour plus total-solves rule.",
    "",
    "| Arm | Exact | Official | Strict | Wall h | Exact/h | Official points/h |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for row in arms:
    lines.append(
        f"| {row['label']} | {row['fully_solved_tasks_top2']} | "
        f"{row['official_top2_points']:.3f} | {row['strict_top2_points']:.3f} | "
        f"{row['wall_seconds']/3600:.3f} | {row['exact_solves_per_hour']:.3f} | "
        f"{row['official_top2_points_per_hour']:.3f} |"
    )
markdown.write_text("\n".join(lines) + "\n")
PY
find "$selection_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$selection_root/SHA256SUMS"
(cd "$selection_root" && sha256sum -c SHA256SUMS >/dev/null)
say "terminal cap selection written to $selection_root/selection.json"
