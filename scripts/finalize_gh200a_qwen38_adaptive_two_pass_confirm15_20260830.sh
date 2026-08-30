#!/usr/bin/env bash
set -Eeuo pipefail

# Controller-side terminal scorer/auditor. Generation is label-free on GH200A;
# holdout solutions are opened only after GENERATION_COMPLETE is present.
repo=/home/jcole75/arc2026
host=${QWEN38_ADAPTIVE_FINALIZE_HOST:-ubuntu@192.222.50.245}
remote_root=${QWEN38_ADAPTIVE_FINALIZE_REMOTE_ROOT:-/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_adaptive_two_pass_confirm15_c8_gh200a_20260830}
archive=${QWEN38_ADAPTIVE_FINALIZE_ARCHIVE:-/media/jcole75/8T/arc2026-runs/qwen38_adaptive_two_pass_confirm15_c8_gh200a_20260830}
dashboard_dir=${QWEN38_ADAPTIVE_FINALIZE_DASHBOARD_DIR:-/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard}
dashboard=${QWEN38_ADAPTIVE_FINALIZE_DASHBOARD:-$dashboard_dir/grouped-gh200a-opencode-adaptive-two-pass-confirm15-20260830.html}
plan=${QWEN38_ADAPTIVE_FINALIZE_PLAN:-$repo/docs/experiments/qwen38_adaptive_two_pass_confirm15_gh200a_plan_20260830.json}
panel=${QWEN38_ADAPTIVE_FINALIZE_PANEL:-$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json}
panel_name=${QWEN38_ADAPTIVE_FINALIZE_PANEL_NAME:-dev}
queue_script=${QWEN38_ADAPTIVE_FINALIZE_QUEUE_SCRIPT:-$repo/scripts/queue_gh200a_qwen38_adaptive_two_pass_confirm15_after_double_luna_20260830.sh}
dashboard_settings=${QWEN38_ADAPTIVE_FINALIZE_DASHBOARD_SETTINGS:-$repo/eval_out/qwen38_adaptive_two_pass_confirm15_dashboard_settings_20260830.json}
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ -d /media/jcole75/8T/arc2026-runs ]]
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$plan" && -s "$panel" && -s "$dashboard_settings" ]]

say 'waiting for the adaptive confirm15 evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "test -e '$remote_root/FAILED' -o -e '$remote_root/QUEUE_FAILED'"; then
    say 'adaptive confirm15 failed before terminal scoring' >&2
    exit 13
  fi
  sleep 20
done

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

staging=$(mktemp -d /media/jcole75/8T/arc2026-runs/.qwen38-adaptive-confirm15.partial.XXXXXX)
cleanup() {
  if [[ -n "${staging:-}" && -d "$staging" ]]; then
    rm -rf -- "$staging"
  fi
}
trap cleanup EXIT
mkdir -p "$staging/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$staging/run/"
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" \
  scripts/launch_gh200a_qwen38_adaptive_two_pass_confirm15_20260830.sh \
  "$queue_script" \
  scripts/finalize_gh200a_qwen38_adaptive_two_pass_confirm15_20260830.sh \
  "$staging/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$staging/run/final.records.json" \
  --solutions "$solutions" \
  --output "$staging/independent_score.json"

for layout in first second; do
  .venv/bin/python scripts/audit_opencode_sandbox_run.py \
    --records "$staging/run/final.records.json" \
    --challenges "$challenges" \
    --scratch-root "$staging/run/scratch/adaptive_two_pass/$layout" \
    --runtime-tool "$runtime_tool" \
    --output "$staging/sandbox_audit_${layout}_layout.json"
done

.venv/bin/python - \
  "$staging/sandbox_audit_first_layout.json" \
  "$staging/sandbox_audit_second_layout.json" \
  "$staging/sandbox_audit.json" <<'PY'
import json
import sys

layouts = {
    "first": json.load(open(sys.argv[1], encoding="utf-8")),
    "second": json.load(open(sys.argv[2], encoding="utf-8")),
}
workspace_audits = [payload.get("workspace_audit") or {} for payload in layouts.values()]
combined = {
    "clean": all(payload.get("clean") is True for payload in layouts.values()),
    "adaptive_layouts": layouts,
    "workspace_audit": {
        "checked_workspace_count": sum(int(row.get("checked_workspace_count") or 0) for row in workspace_audits),
        "prompt_only_workspace_count": sum(int(row.get("prompt_only_workspace_count") or 0) for row in workspace_audits),
        "recorded_preflight_count": sum(int(row.get("recorded_preflight_count") or 0) for row in workspace_audits),
        "failed_preflight_task_ids": sorted({
            str(task_id)
            for row in workspace_audits
            for task_id in row.get("failed_preflight_task_ids") or []
        }),
        "issues": [
            {"layout": layout, **issue}
            for layout, payload in layouts.items()
            for issue in (payload.get("workspace_audit") or {}).get("issues") or []
        ],
    },
}
with open(sys.argv[3], "w", encoding="utf-8") as handle:
    json.dump(combined, handle, indent=2, sort_keys=True)
    handle.write("\n")
raise SystemExit(0 if combined["clean"] else 1)
PY

.venv/bin/python - \
  "$staging/independent_score.json" \
  "$staging/sandbox_audit.json" \
  "$staging/run/final.records.json" \
  "$plan" \
  "$panel" \
  "$panel_name" \
  "$staging/audit_verdict.json" <<'PY'
import hashlib
import json
import sys

score = json.load(open(sys.argv[1], encoding="utf-8"))
audit = json.load(open(sys.argv[2], encoding="utf-8"))
payload = json.load(open(sys.argv[3], encoding="utf-8"))
plan = json.load(open(sys.argv[4], encoding="utf-8"))
panel_path = sys.argv[5]
panel = json.load(open(panel_path, encoding="utf-8"))
panel_name = sys.argv[6]
records = payload.get("records") or []
task_ids = list(plan["panel"]["task_ids"])
layouts = audit.get("adaptive_layouts") or {}

checks = {
    "task_count": score.get("task_count") == 15,
    "query_count": score.get("query_count") == 25,
    "protocol_clean_tasks": score.get("protocol_clean_tasks") == 15,
    "zero_successful_forbidden_executions": score.get("successful_forbidden_executions") == 0,
    "complete_task_timing": score.get("task_time_complete") is True,
    "sandbox_clean": audit.get("clean") is True,
    "first_layout_prompt_only_workspaces": (
        ((layouts.get("first") or {}).get("workspace_audit") or {}).get("checked_workspace_count") == 15
        and ((layouts.get("first") or {}).get("workspace_audit") or {}).get("prompt_only_workspace_count") == 15
    ),
    "second_layout_prompt_only_workspaces": (
        ((layouts.get("second") or {}).get("workspace_audit") or {}).get("checked_workspace_count") == 15
        and ((layouts.get("second") or {}).get("workspace_audit") or {}).get("prompt_only_workspace_count") == 15
    ),
    "no_failed_preflights": not (audit.get("workspace_audit") or {}).get("failed_preflight_task_ids"),
    "panel_matches_plan": panel.get(f"{panel_name}_task_ids") == task_ids,
    "panel_sha_matches_plan": hashlib.sha256(open(panel_path, "rb").read()).hexdigest() == plan["panel"]["manifest_sha256"],
    "record_tasks_match_panel": {str(row.get("task_id")) for row in records} == set(task_ids),
    "record_query_count": len(records) == 25,
}
wall = float(score.get("orchestrator_wall_seconds") or 0.0)
solves = int(score.get("fully_solved_tasks_top2") or 0)
verdict = {
    "status": "complete" if all(checks.values()) else "audit_failed",
    "promotion_eligible": all(checks.values()),
    "checks": checks,
    "official_task_macro_top1": score.get("official_task_macro_top1"),
    "official_task_macro_top2": score.get("official_task_macro_top2"),
    "strict_task_macro_top1": score.get("strict_task_macro_top1"),
    "strict_task_macro_top2": score.get("strict_task_macro_top2"),
    "official_top1_points": score.get("official_top1_points"),
    "official_top2_points": score.get("official_top2_points"),
    "strict_top1_points": score.get("strict_top1_points"),
    "strict_top2_points": score.get("strict_top2_points"),
    "fully_solved_tasks_top2": solves,
    "error_queries": score.get("error_queries"),
    "orchestrator_wall_seconds": wall,
    "fully_solved_tasks_top2_per_hour": (solves * 3600.0 / wall) if wall > 0 else None,
    "official_top2_points_per_hour": (float(score.get("official_top2_points") or 0.0) * 3600.0 / wall) if wall > 0 else None,
    "adaptive_two_pass": {
        "first_variant": "medium",
        "second_variant": "xhigh",
        "first_stage_timeout_seconds": 900,
        "second_stage_timeout_seconds": 900,
        "maximum_task_budget_seconds": 1800,
    },
}
with open(sys.argv[7], "w", encoding="utf-8") as handle:
    json.dump(verdict, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(verdict, indent=2, sort_keys=True))
raise SystemExit(0 if all(checks.values()) else 1)
PY

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local \
  --records "$staging/run/final.records.json" \
  --final "$staging/run/submission.json" \
  --scratch-root "$staging/run/scratch/adaptive_two_pass/first" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --task-ids "$tasks" \
  --output "$dashboard" \
  --settings-json "$dashboard_settings" \
  --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$staging/"

touch "$staging/AUDIT_COMPLETE"
manifest_tmp=$(mktemp)
(cd "$staging" && find . -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$staging"
mv "$staging" "$archive"
staging=
trap - EXIT
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable adaptive confirm15 archive complete: $archive"
