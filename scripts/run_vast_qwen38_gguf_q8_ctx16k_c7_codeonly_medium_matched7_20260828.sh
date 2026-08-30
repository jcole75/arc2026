#!/usr/bin/env bash
set -euo pipefail

root=/workspace/arc2026
output_root=/workspace/eval_out/qwen38_27b_gguf_q8_ctx16k_c7_codeonly_medium_matched7_vast_20260828
state="$output_root/orchestrator.state.json"
pid_file="$output_root/orchestrator.pid"
plan=eval_out/vast_qwen38_gguf_q8_ctx16k_c7_codeonly_medium_matched7_plan_20260828.json

cd "$root"
mkdir -p "$output_root"

exec /usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$plan" \
  --output-root "$output_root" \
  --state "$state" \
  --pid-file "$pid_file" \
  --poll-seconds 2

