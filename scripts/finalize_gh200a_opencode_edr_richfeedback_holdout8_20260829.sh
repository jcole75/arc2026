#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_edr_richfeedback_rescue_holdout8_c8_gh200a_20260829
remote_stage1800_control=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage1800_holdout15_c8_gh200a_20260829
archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_opencode_edr_richfeedback_rescue_holdout8_c8_gh200a_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-opencode-edr-richfeedback-rescue-holdout8-20260829
dashboard_unit=arc-dashboard-gh200a-opencode-edr-richfeedback-rescue-holdout8-20260829.service
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py
plan=$repo/docs/experiments/qwen38_opencode_edr_richfeedback_rescue_holdout8_plan_20260829.json

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
  say "verified existing immutable archive: $archive"
  exit 0
fi

say 'waiting for the preregistered EDR8 evaluator to start'
until ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do
  sleep 10
done
say 'waiting for the preregistered EDR8 evaluator to finish'
while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "pid=\$(cat '$remote_root/evaluator.pid' 2>/dev/null || true); [[ \$pid =~ ^[0-9]+$ ]] && kill -0 \$pid 2>/dev/null"; do
  sleep 20
done
ssh "$host" "test -s '$remote_root/records.json' && cp '$remote_root/records.json' '$remote_root/final.records.json' && printf '%s\\n' \"\$(date -Is)\" > '$remote_root/COMPLETE'"

while [[ ! -s "$dashboard.json" ]] || ! python3 - "$dashboard.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
raise SystemExit(0 if bool((data.get("state") or {}).get("final") or (data.get("summary") or {}).get("run_final")) else 1)
PY
do
  sleep 10
done
systemctl --user stop "$dashboard_unit" 2>/dev/null || true

mkdir -p "$archive" "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
rsync -a --protect-args \
  "$host:$remote_stage1800_control/final.records.json" \
  "$archive/stage1800_control.final.records.json"
dashboard_html=$dashboard
[[ -s "$dashboard_html" ]] || dashboard_html=$dashboard.html
cp --reflink=auto "$dashboard.json" "$archive/$(basename "$dashboard").json"
cp --reflink=auto "$dashboard_html" "$archive/$(basename "$dashboard").html"
cp --reflink=auto "$plan" "$archive/"
cp --reflink=auto scripts/launch_gh200_opencode_edr_richfeedback_holdout8_20260829.sh "$archive/"
cp --reflink=auto docs/experiments/opencode_arc2_exhaustive_review_and_edr_plan_20260829.md "$archive/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$archive/run/final.records.json" \
  --solutions "$solutions" \
  --output "$archive/independent_score.json"
audit_rc=0
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$archive/run/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$archive/run/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$archive/sandbox_audit.json" || audit_rc=$?
if [[ $audit_rc -ne 0 ]]; then
  say "sandbox audit is not completely clean (exit status $audit_rc); refusing promotion" >&2
  printf '%s\n' "$(date -Is)" >"$archive/AUDIT_FAILED"
  exit "$audit_rc"
fi

.venv/bin/python - \
  "$archive/independent_score.json" \
  "$archive/sandbox_audit.json" \
  "$archive/run/final.records.json" \
  "$archive/stage1800_control.final.records.json" \
  "$plan" \
  "$archive/audit_verdict.json" <<'PY'
import json, sys

score = json.load(open(sys.argv[1]))
audit = json.load(open(sys.argv[2]))
payload = json.load(open(sys.argv[3]))
control_payload = json.load(open(sys.argv[4]))
plan = json.load(open(sys.argv[5]))
records = payload.get("records") or []
control_records = control_payload.get("records") or []

for key, expected in {
    "task_count": 8,
    "query_count": 14,
    "protocol_clean_tasks": 8,
    "successful_forbidden_executions": 0,
}.items():
    if score.get(key) != expected:
        raise SystemExit(f"EDR8 audit failed {key}: {score.get(key)!r} != {expected!r}")
if score.get("task_time_complete") is not True:
    raise SystemExit("EDR8 audit lacks complete task timing")
if (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("EDR8 audit found successful forbidden access")
if not (audit.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("EDR8 runtime tool audit is not clean")
if audit.get("clean") is not True:
    raise SystemExit("EDR8 aggregate sandbox audit is not clean")
workspace = audit.get("workspace_audit") or {}
for key, expected in {
    "issue_count": 0,
    "checked_workspace_count": 8,
    "recorded_preflight_count": 8,
    "prompt_only_workspace_count": 8,
}.items():
    if workspace.get(key) != expected:
        raise SystemExit(
            f"EDR8 workspace audit failed {key}: "
            f"{workspace.get(key)!r} != {expected!r}"
        )
if workspace.get("failed_preflight_task_ids"):
    raise SystemExit("EDR8 workspace audit found failed preflights")
if workspace.get("skipped_unrecorded_workspace_task_ids"):
    raise SystemExit("EDR8 workspace audit skipped an unrecorded workspace")

by_task = {}
for record in records:
    by_task.setdefault(str(record.get("task_id")), record)
untouched = sorted(
    task_id
    for task_id, record in by_task.items()
    if "NotImplementedError" in str(record.get("solver_source_final") or "")
)
rescued = sorted(
    task_id
    for task_id, record in by_task.items()
    if record.get("no_write_rescue_ran")
    and record.get("no_write_rescue_training_ok_immediate") is True
    and record.get("no_write_rescue_session_reused") is True
)
wall = float(score.get("orchestrator_wall_seconds") or 0)
points = float(score.get("official_top2_points") or 0)
points_per_hour = points * 3600.0 / wall if wall > 0 else 0.0
panel_task_ids = set(plan["panel"]["task_ids"])
control_by_task = {}
for record in control_records:
    task_id = str(record.get("task_id") or "")
    if task_id in panel_task_ids:
        control_by_task.setdefault(task_id, record)
if set(control_by_task) != panel_task_ids:
    missing = sorted(panel_task_ids - set(control_by_task))
    raise SystemExit(f"matched stage1800 control is incomplete: missing={missing}")
control_seconds = max(float(row.get("seconds") or 0) for row in control_by_task.values())
edr_seconds = max(float(row.get("seconds") or 0) for row in by_task.values())
stage1800_control = next(
    row for row in plan["controls"] if row.get("role") == "exact stage-time control"
)
control_points = float(stage1800_control["matched_panel_official_points"])
best_control_points_per_hour = (
    control_points * 3600.0 / control_seconds if control_seconds > 0 else 0.0
)
matched_points_per_hour = points * 3600.0 / edr_seconds if edr_seconds > 0 else 0.0
gate = plan["promotion_gate"]
checks = {
    "official_points": points >= float(gate["minimum_official_points"]),
    "fully_solved_tasks": int(score.get("fully_solved_tasks_top2") or 0)
    >= int(gate["minimum_fully_solved_tasks"]),
    "matched_points_per_hour": matched_points_per_hour
    >= best_control_points_per_hour
    * float(gate["minimum_points_per_hour_ratio_vs_best_matched_control"]),
    "untouched_solver_tasks": len(untouched)
    <= int(gate["maximum_untouched_solver_tasks"]),
    "successful_rescues": len(rescued)
    >= int(gate["required_no_write_rescue_successes"]),
    "protocol": score.get("protocol_clean_tasks") == 8
    and score.get("successful_forbidden_executions") == 0,
    "complete_sandbox_audit": audit.get("clean") is True,
}
verdict = {
    "status": "complete",
    "promotion_eligible": all(checks.values()),
    "checks": checks,
    "official_top2_points": points,
    "strict_top2_points": score.get("strict_top2_points"),
    "fully_solved_tasks_top2": score.get("fully_solved_tasks_top2"),
    "orchestrator_wall_seconds": wall,
    "official_points_per_hour": points_per_hour,
    "matched_batch_span_proxy_seconds": edr_seconds,
    "matched_official_points_per_hour": matched_points_per_hour,
    "best_matched_control_points_per_hour": best_control_points_per_hour,
    "best_matched_control_batch_span_proxy_seconds": control_seconds,
    "best_matched_control_official_points": control_points,
    "untouched_solver_tasks": untouched,
    "successful_no_write_rescue_tasks": rescued,
}
with open(sys.argv[6], "w", encoding="utf-8") as handle:
    json.dump(verdict, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(verdict, indent=2, sort_keys=True))
PY

find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
printf '%s\n' "$(date -Is)" >"$archive/AUDIT_COMPLETE"
say "immutable EDR8 archive complete: $archive"
