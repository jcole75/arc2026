#!/usr/bin/env bash
set -euo pipefail

host=ubuntu@192.222.56.189
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-qwen36-35b-a3b-nothink-codeonly-ctx16k-c8-holdout15-20260828.json
expected_pid=1230956
expected_starttime=519200659
expected_command_fragment=qwen36_35b_a3b_nothink_codeonly_ctx16k_c8_holdout15_gh200b_20260828
remote_stop_receipt=/home/ubuntu/arc2026/eval_out/qwen36_35b_a3b_nothink_codeonly_ctx16k_c8_holdout15_gh200b_20260828/registered_stop_receipt.json

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

while true; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "test -r /proc/$expected_pid/stat && test \"\$(awk '{print \$22}' /proc/$expected_pid/stat)\" = '$expected_starttime' && tr '\\0' ' ' </proc/$expected_pid/cmdline | grep -Fq '$expected_command_fragment'"; then
    log "exact Qwen3.6 orchestrator is no longer active; leaving its server and artifacts untouched"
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
      receipt_tmp=$(mktemp /tmp/qwen36-stop-receipt.XXXXXX.json)
      python3 - "$dashboard" "$receipt_tmp" "$dashboard_sha" <<'PY'
import json, pathlib, sys
dashboard_path, output_path, dashboard_sha = sys.argv[1:]
d = json.load(open(dashboard_path))
e = d.get("expectation") or {}
payload = {
    "format_version": 1,
    "gate_crossed": True,
    "matched_task_ids": e.get("matched_task_ids") or [],
    "matched_tasks": int(e.get("matched_tasks") or 0),
    "reference_top1_points": float(e.get("reference_top1_points") or 0),
    "reference_top2_points": float(e.get("reference_top2_points") or 0),
    "historical_ease_ratio": float(e.get("historical_ease_ratio") or 0),
    "top1_ratio": float(e.get("top1_ratio") or 0),
    "top2_ratio": float(e.get("top2_ratio") or 0),
    "dashboard_sha256": dashboard_sha,
    "dashboard_updated_at": d.get("updated_at"),
}
pathlib.Path(output_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
      scp -q "$receipt_tmp" "$host:$remote_stop_receipt.tmp"
      rm -f "$receipt_tmp"
      ssh -o BatchMode=yes "$host" "mv '$remote_stop_receipt.tmp' '$remote_stop_receipt'"
      log "registered stop gate crossed; terminating exact Qwen3.6 orchestrator pid=$expected_pid"
      ssh -o BatchMode=yes "$host" "kill -TERM '$expected_pid'"
      for _ in $(seq 1 45); do
        if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -e /proc/$expected_pid"; then
          break
        fi
        sleep 2
      done
      if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -e /proc/$expected_pid"; then
        log "orchestrator did not exit after SIGTERM; refusing escalation"
        exit 1
      fi
      log "exact Qwen3.6 orchestrator stopped; parent transition will restore preserved Qwen3.8"
      exit 0
    fi
  fi
  sleep 15
done
