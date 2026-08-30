#!/usr/bin/env bash
set -euo pipefail

current_pid=11440
state=/workspace/eval_out/qwen38_fp8_tp2_nocustomar_nomtp_codeonly_low_promptonly_16k_c8_holdout15_v3_vast49013012_20260828/orchestrator.state.json
next=/workspace/arc2026/scripts/run_vast_qwen38_fp8_nothink_direct_airv4_consensus3_holdout15_20260828.sh
log=/workspace/eval_out/qwen38_fp8_tp2_nocustomar_nothink_direct_airv4_consensus3_holdout15_vast49013012_20260828/waiter.log

mkdir -p "$(dirname "$log")"
exec > >(tee -a "$log") 2>&1

while kill -0 "$current_pid" 2>/dev/null; do
  sleep 10
done

python3 - "$state" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
jobs = list((state.get("jobs") or {}).values())
statuses = [job.get("status") for job in jobs]
if len(statuses) != 15 or any(status != "complete" for status in statuses):
    raise SystemExit(f"preceding quality arm was not a clean natural terminal: {statuses}")
if int(state.get("failed_count") or 0) != 0:
    raise SystemExit("preceding quality arm recorded failed jobs")
print("preceding quality arm terminal: 15/15 complete, zero failed")
PY

exec "$next"
