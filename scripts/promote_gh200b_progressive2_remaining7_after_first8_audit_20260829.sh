#!/usr/bin/env bash
set -Eeuo pipefail

archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c8_first8_gh200b_retry_20260829
score=$archive/independent_score.json
audit=$archive/sandbox_audit.json
marker=/tmp/PROMOTE_REMAINING7_20260829
remote_marker=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c8_first8_gh200b_retry_20260829/PROMOTE_REMAINING7

while [[ ! -s "$archive/SHA256SUMS" || ! -s "$score" || ! -s "$audit" ]]; do sleep 15; done
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
python3 - "$score" "$audit" <<'PY'
import json, sys
s=json.load(open(sys.argv[1])); a=json.load(open(sys.argv[2]))
checks = [
    s.get("task_count") == 8,
    s.get("query_count") == 13,
    float(s.get("official_top2_points", 0)) >= 3.0,
    float(s.get("strict_top2_points", 0)) >= 3.0,
    int(s.get("fully_solved_tasks_top2", 0)) >= 3,
    int(s.get("error_queries", 0)) == 0,
    s.get("protocol_clean_tasks") == 8,
    s.get("successful_forbidden_executions") == 0,
    (a.get("runtime_tool_audit") or {}).get("clean") is True,
    (a.get("workspace_audit") or {}).get("issue_count", 0) == 0,
]
if not all(checks):
    raise SystemExit("first8 progressive2 promotion gate failed")
PY
printf '%s\n' PROMOTE_PROGRESSIVE2_REMAINING7_20260829 >"$marker"
scp -q "$marker" ubuntu@192.222.56.189:"$remote_marker"
printf '[%s] promoted independently audited progressive2 to the non-overlapping remaining7\n' "$(date -Is)"
