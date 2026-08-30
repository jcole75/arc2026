#!/usr/bin/env bash
set -euo pipefail

host=ubuntu@192.222.50.245
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-codeonly-medium-ctx16k-c8-holdout15-20260828.json
expected_pid=3579635
expected_starttime=520872484
expected_command_fragment=qwen38_27b_nvfp4_opencode_codeonly_medium_ctx16k_c8_holdout15_hostA_20260828
remote_pid_file=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_medium_ctx16k_c8_holdout15_hostA_20260828/orchestrator.pid
remote_stop_receipt=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_medium_ctx16k_c8_holdout15_hostA_20260828/registered_stop_gate.json

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

while true; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "test -r /proc/$expected_pid/stat && test \"\$(cut -d ' ' -f 22 /proc/$expected_pid/stat)\" = '$expected_starttime'"; then
    log "exact deferred lineage is no longer active; leaving vLLM untouched"
    exit 0
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "test -s '$remote_pid_file' && test \"\$(cat '$remote_pid_file')\" = '$expected_pid' && tr '\0' ' ' </proc/$expected_pid/cmdline | grep -Fq '$expected_command_fragment'"; then
    break
  fi
  sleep 30
done
log "captured exact ctx16K evaluator pid=$expected_pid starttime=$expected_starttime"

while true; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "test -r /proc/$expected_pid/stat && test \"\$(cut -d ' ' -f 22 /proc/$expected_pid/stat)\" = '$expected_starttime' && tr '\0' ' ' </proc/$expected_pid/cmdline | grep -Fq '$expected_command_fragment'"; then
    log "exact ctx16K evaluator is no longer active; leaving vLLM untouched"
    exit 0
  fi
  if [[ -s "$dashboard" ]]; then
    matched=$(jq -r '.expectation.matched_tasks // 0' "$dashboard")
    reference=$(jq -r '.expectation.reference_top1_points // 0' "$dashboard")
    ease=$(jq -r '.expectation.historical_ease_ratio // 0' "$dashboard")
    top1=$(jq -r '.expectation.top1_ratio // 1' "$dashboard")
    top2=$(jq -r '.expectation.top2_ratio // 1' "$dashboard")
    gate=$(jq -r '(.expectation.matched_tasks // 0) >= 8
      and (.expectation.reference_top1_points // 0) >= 2
      and (.expectation.historical_ease_ratio // 0) >= 0.8
      and (.expectation.top1_ratio // 1) < 0.5
      and (.expectation.top2_ratio // 1) < 0.5' "$dashboard")
    log "matched=$matched reference=$reference ease=$ease top1_ratio=$top1 top2_ratio=$top2 stop=$gate"
    if [[ "$gate" == true ]]; then
      dashboard_sha=$(sha256sum "$dashboard" | awk '{print $1}')
      ssh -o BatchMode=yes "$host" python3 - \
        "$remote_stop_receipt" "$matched" "$reference" "$ease" "$top1" "$top2" "$dashboard_sha" <<'PY'
import json, os, sys, time
path, matched, reference, ease, top1, top2, dashboard_sha = sys.argv[1:]
payload = {
    "format_version": 1,
    "reason": "registered_matched_reference_stop_gate",
    "created_unix": time.time(),
    "matched_tasks": int(matched),
    "reference_top1_points": float(reference),
    "historical_ease_ratio": float(ease),
    "top1_ratio": float(top1),
    "top2_ratio": float(top2),
    "dashboard_sha256": dashboard_sha,
    "plan_canonical_sha256": "91ca86988625222bdd9758c5f09d56708bf5cbbba4b6a35792a2dda470b215cf",
}
temporary = path + ".tmp"
with open(temporary, "w") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(temporary, path)
PY
      log "registered stop gate crossed; terminating exact orchestrator pid=$expected_pid"
      ssh -o BatchMode=yes "$host" "kill -TERM $expected_pid"
      for _ in $(seq 1 30); do
        if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -e /proc/$expected_pid"; then
          break
        fi
        sleep 2
      done
      if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -e /proc/$expected_pid"; then
        log "orchestrator did not exit after SIGTERM; refusing escalation"
        exit 1
      fi
      health=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
        "curl -fsS http://127.0.0.1:8000/health >/dev/null && printf healthy || printf unhealthy")
      log "exact ctx16K evaluator stopped; preserved vLLM is $health"
      exit 0
    fi
  fi
  sleep 30
done
