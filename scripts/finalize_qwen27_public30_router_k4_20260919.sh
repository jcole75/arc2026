#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
run_id=${ROUTER_RUN_ID:-qwen27_public30_router_k4_20260919_v1}
root=$repo/eval_out/$run_id
while [[ ! -f "$root/SEARCH_COMPLETE" ]]; do
  [[ ! -f "$root/FAILED" ]] || exit 1
  sleep 15
done
python3 "$repo/scripts/analyze_qwen27_public30_router_k4_20260919.py" \
  --search "$root/search" \
  --output "$repo/docs/experiments/qwen27_public30_router_k4_result_20260919.json" \
  >"$root/analysis.log" 2>&1
touch "$root/ANALYSIS_COMPLETE"
