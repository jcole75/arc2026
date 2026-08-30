#!/usr/bin/env bash
set -euo pipefail

host=ubuntu@192.222.50.245
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-codeonly-xhigh-pre32k-c8-holdout15-20260828.json
expected_pid=3172276
expected_starttime=520273941
expected_command_fragment=qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15_hostA_20260828

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

while true; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "test -r /proc/$expected_pid/stat && test \"\$(cut -d ' ' -f 22 /proc/$expected_pid/stat)\" = '$expected_starttime' && tr '\\0' ' ' </proc/$expected_pid/cmdline | grep -Fq '$expected_command_fragment'"; then
    log "exact code-only evaluator is no longer active; leaving vLLM untouched"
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
      log "exact code-only evaluator stopped; preserved vLLM is $health"
      exit 0
    fi
  fi
  sleep 30
done
