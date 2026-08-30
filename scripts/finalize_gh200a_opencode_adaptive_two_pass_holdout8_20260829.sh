#!/usr/bin/env bash
set -Eeuo pipefail

# Host-side finalizer. It only reads the remote run, performs independent
# scoring/auditing, and archives immutable evidence; it never stops vLLM.
repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_adaptive_two_pass_holdout8_c8_gh200a_20260829
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_adaptive_two_pass_holdout8_c8_gh200a_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-opencode-adaptive-two-pass-holdout8-20260829
plan=$repo/docs/experiments/qwen38_opencode_adaptive_two_pass_holdout8_plan_20260829.json
dashboard_settings=$repo/eval_out/qwen38_opencode_adaptive_two_pass_holdout8_dashboard_settings_20260829.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py
tasks=2d0172a1,332f06d7,53fb4810,88bcf3b4,8f215267,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
resume_incomplete_archive=false
if [[ -e "$archive" ]]; then
  archived_plan="$archive/$(basename "$plan")"
  if [[ -e "$archive/AUDIT_FAILED" \
        && -s "$archive/run/final.records.json" \
        && -s "$archived_plan" \
        && -d "$archive/run/scratch/adaptive_two_pass/first" \
        && -d "$archive/run/scratch/adaptive_two_pass/second" ]] \
      && cmp -s "$plan" "$archived_plan"; then
    resume_incomplete_archive=true
    say "resuming the provenance-matched incomplete adaptive archive: $archive"
  else
    say "refusing to overwrite an unrecognized incomplete archive: $archive" >&2
    exit 12
  fi
fi

if [[ "$resume_incomplete_archive" != true ]]; then
  say 'waiting for the adaptive queue to create its root'
  until ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -e '$remote_root/QUEUED' -o -e '$remote_root/LAUNCHED'"; do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/QUEUE_FAILED'"; then
      say 'adaptive queue failed before launch' >&2
      exit 13
    fi
    sleep 20
  done

  say 'waiting for the adaptive evaluator to start'
  until ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -s '$remote_root/evaluator.pid'"; do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/QUEUE_FAILED'"; then
      say 'adaptive queue failed before evaluator start' >&2
      exit 13
    fi
    sleep 20
  done

  say 'waiting for the adaptive evaluator to finish'
  while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "pid=\$(cat '$remote_root/evaluator.pid' 2>/dev/null || true); [[ \$pid =~ ^[0-9]+$ ]] && kill -0 \$pid 2>/dev/null"; do
    sleep 20
  done
  until ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -s '$remote_root/records.json'"; do
    sleep 10
  done
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "cp -- '$remote_root/records.json' '$remote_root/final.records.json' && printf '%s\\n' \"\$(date -Is)\" > '$remote_root/COMPLETE'"

  mkdir -p "$archive/run"
  rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
  dashboard_html=$dashboard
  [[ -s "$dashboard_html" ]] || dashboard_html=$dashboard.html
  if [[ -s "$dashboard_html" ]]; then
    cp --reflink=auto "$dashboard_html" "$archive/$(basename "$dashboard_html")"
  fi
  dashboard_json=${dashboard_html%.html}.json
  if [[ -s "$dashboard_json" ]]; then
    cp --reflink=auto "$dashboard_json" "$archive/$(basename "$dashboard_json")"
  fi
  cp --reflink=auto "$plan" "$dashboard_settings" \
    scripts/launch_gh200a_opencode_adaptive_two_pass_holdout8_20260829.sh \
    scripts/queue_gh200a_opencode_adaptive_two_pass_holdout8_20260829.sh \
    scripts/finalize_gh200a_opencode_adaptive_two_pass_holdout8_20260829.sh \
    "$archive/"
fi

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$archive/run/final.records.json" \
  --solutions "$solutions" \
  --output "$archive/independent_score.json"

for layout in first second; do
  audit_rc=0
  .venv/bin/python scripts/audit_opencode_sandbox_run.py \
    --records "$archive/run/final.records.json" \
    --challenges "$challenges" \
    --scratch-root "$archive/run/scratch/adaptive_two_pass/$layout" \
    --runtime-tool "$runtime_tool" \
    --output "$archive/sandbox_audit_${layout}_layout.json" || audit_rc=$?
  if [[ $audit_rc -ne 0 ]]; then
    say "$layout sandbox audit is not clean (exit status $audit_rc); refusing completion" >&2
    printf '%s\n' "$(date -Is)" >"$archive/AUDIT_FAILED"
    exit "$audit_rc"
  fi
done

.venv/bin/python - \
  "$archive/sandbox_audit_first_layout.json" \
  "$archive/sandbox_audit_second_layout.json" \
  "$archive/sandbox_audit.json" <<'PY'
import json
import sys

first = json.load(open(sys.argv[1], encoding="utf-8"))
second = json.load(open(sys.argv[2], encoding="utf-8"))
layouts = {"first": first, "second": second}
workspace_audits = [payload.get("workspace_audit") or {} for payload in layouts.values()]
combined = {
    "clean": all(payload.get("clean") is True for payload in layouts.values()),
    "adaptive_layouts": layouts,
    "workspace_audit": {
        "checked_workspace_count": sum(
            int(row.get("checked_workspace_count") or 0) for row in workspace_audits
        ),
        "prompt_only_workspace_count": sum(
            int(row.get("prompt_only_workspace_count") or 0) for row in workspace_audits
        ),
        "recorded_preflight_count": sum(
            int(row.get("recorded_preflight_count") or 0) for row in workspace_audits
        ),
        "failed_preflight_task_ids": sorted(
            {
                str(task_id)
                for row in workspace_audits
                for task_id in row.get("failed_preflight_task_ids") or []
            }
        ),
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
  "$archive/independent_score.json" \
  "$archive/sandbox_audit.json" \
  "$archive/run/final.records.json" \
  "$plan" \
  "$archive/audit_verdict.json" <<'PY'
import json
import sys

score = json.load(open(sys.argv[1], encoding="utf-8"))
audit = json.load(open(sys.argv[2], encoding="utf-8"))
payload = json.load(open(sys.argv[3], encoding="utf-8"))
plan = json.load(open(sys.argv[4], encoding="utf-8"))
records = payload.get("records") or []
layouts = audit.get("adaptive_layouts") or {}
first_workspace = (layouts.get("first") or {}).get("workspace_audit") or {}
second_workspace = (layouts.get("second") or {}).get("workspace_audit") or {}
checks = {
    "task_count": score.get("task_count") == 8,
    "query_count": score.get("query_count") == 14,
    "protocol_clean_tasks": score.get("protocol_clean_tasks") == 8,
    "zero_successful_forbidden_executions": score.get(
        "successful_forbidden_executions"
    ) == 0,
    "complete_task_timing": score.get("task_time_complete") is True,
    "sandbox_clean": audit.get("clean") is True,
    "first_layout_prompt_only_workspaces": (
        first_workspace.get("checked_workspace_count") == 8
        and first_workspace.get("prompt_only_workspace_count") == 8
    ),
    "second_layout_prompt_only_workspaces": (
        second_workspace.get("checked_workspace_count") == 8
        and second_workspace.get("prompt_only_workspace_count") == 8
    ),
    "no_failed_preflights_in_either_layout": not (
        first_workspace.get("failed_preflight_task_ids")
        or second_workspace.get("failed_preflight_task_ids")
    ),
    "panel_matches_plan": sorted(
        plan["panel"]["task_ids"]
    ) == sorted({str(row.get("task_id")) for row in records}),
}
verdict = {
    "status": "complete",
    "promotion_eligible": all(checks.values()),
    "checks": checks,
    "official_task_macro_top1": score.get("official_task_macro_top1"),
    "official_task_macro_top2": score.get("official_task_macro_top2"),
    "strict_task_macro_top1": score.get("strict_task_macro_top1"),
    "strict_task_macro_top2": score.get("strict_task_macro_top2"),
    "official_top2_points": score.get("official_top2_points"),
    "strict_top2_points": score.get("strict_top2_points"),
    "fully_solved_tasks_top2": score.get("fully_solved_tasks_top2"),
    "error_queries": score.get("error_queries"),
    "task_time_known_tasks": score.get("task_time_known_tasks"),
    "adaptive_two_pass": {
        "first_variant": "medium",
        "second_variant": "xhigh",
        "first_stage_timeout_seconds": 900,
        "second_stage_timeout_seconds": 900,
        "maximum_task_budget_seconds": 1800,
    },
}
with open(sys.argv[5], "w", encoding="utf-8") as handle:
    json.dump(verdict, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(verdict, indent=2, sort_keys=True))
raise SystemExit(0 if all(checks.values()) else 1)
PY

rm -f "$archive/AUDIT_FAILED"
cp --reflink=auto \
  scripts/finalize_gh200a_opencode_adaptive_two_pass_holdout8_20260829.sh \
  "$archive/"
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
printf '%s\n' "$(date -Is)" >"$archive/AUDIT_COMPLETE"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\\n' \"\$(date -Is)\" > '$remote_root/AUDIT_COMPLETE'"
say "immutable adaptive archive complete: $archive"
