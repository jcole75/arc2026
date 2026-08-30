#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor=arc-gh200a-opencode-edr8-after-opsd-20260829.service
edr8_root=$repo/eval_out/qwen38_27b_nvfp4_opencode_edr_richfeedback_rescue_holdout8_c8_gh200a_20260829
score=$edr8_root/holdout15b_admission_score.json
audit=$edr8_root/holdout15b_admission_sandbox_audit.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py
edr15b_root=qwen38_27b_nvfp4_opencode_edr_richfeedback_rescue_holdout15b_c8_gh200a_20260829
legacy_root=qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage3000_holdout15b_c8_gh200a_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "waiting for exact EDR8 predecessor $predecessor"
while systemctl is-active --quiet "$predecessor"; do
  sleep 10
done

if [[ ! -s "$edr8_root/records.json" || ! -s "$edr8_root/submission.json" ]]; then
  say "EDR8 terminal artifacts missing; falling back to legacy holdout15b"
  exec runuser -u ubuntu -- \
    "$repo/scripts/launch_gh200_codeonly_phase2_timeout_holdout15b_20260829.sh" \
    gh200a 32768 3000 "$legacy_root"
fi

python3 "$repo/scripts/independent_rescore_opencode_records.py" \
  --records "$edr8_root/records.json" \
  --solutions "$solutions" \
  --output "$score"
audit_rc=0
python3 "$repo/scripts/audit_opencode_sandbox_run.py" \
  --records "$edr8_root/records.json" \
  --challenges "$challenges" \
  --scratch-root "$edr8_root/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$audit" || audit_rc=$?
if [[ $audit_rc -ne 0 ]]; then
  say "EDR8 audit was incomplete or unclean (rc=$audit_rc); falling back to legacy holdout15b"
  exec runuser -u ubuntu -- \
    "$repo/scripts/launch_gh200_codeonly_phase2_timeout_holdout15b_20260829.sh" \
    gh200a 32768 3000 "$legacy_root"
fi

if python3 - "$score" "$audit" <<'PY'
import json
import sys

score = json.load(open(sys.argv[1]))
audit = json.load(open(sys.argv[2]))
workspace = audit.get("workspace_audit") or {}
checks = {
    "task_count": score.get("task_count") == 8,
    "query_count": score.get("query_count") == 14,
    "official_points": float(score.get("official_top2_points") or 0) >= 3.0,
    "exact_tasks": int(score.get("fully_solved_tasks_top2") or 0) >= 3,
    "score_protocol": score.get("protocol_clean_tasks") == 8
    and score.get("successful_forbidden_executions") == 0,
    "tool_trace": (audit.get("tool_trace_audit") or {}).get(
        "successful_forbidden_count"
    )
    == 0,
    "runtime_tool": bool((audit.get("runtime_tool_audit") or {}).get("clean")),
    "audit_clean": audit.get("clean") is True,
    "workspace_issue_count": workspace.get("issue_count") == 0,
    "all_workspaces_checked": workspace.get("checked_workspace_count") == 8,
    "all_preflights_recorded": workspace.get("recorded_preflight_count") == 8,
    "all_prompt_only_workspaces": workspace.get("prompt_only_workspace_count") == 8,
    "no_failed_preflights": not workspace.get("failed_preflight_task_ids"),
    "no_skipped_workspaces": not workspace.get(
        "skipped_unrecorded_workspace_task_ids"
    ),
}
print(json.dumps(checks, sort_keys=True))
raise SystemExit(0 if all(checks.values()) else 1)
PY
then
  say "EDR8 admission passed; launching matched EDR holdout15b confirmation"
  exec runuser -u ubuntu -- \
    "$repo/scripts/launch_gh200_opencode_edr_richfeedback_holdout15b_20260829.sh" \
    gh200a 32768 1800 "$edr15b_root"
fi

say "EDR8 admission failed; launching preregistered legacy holdout15b fallback"
exec runuser -u ubuntu -- \
  "$repo/scripts/launch_gh200_codeonly_phase2_timeout_holdout15b_20260829.sh" \
  gh200a 32768 3000 "$legacy_root"
