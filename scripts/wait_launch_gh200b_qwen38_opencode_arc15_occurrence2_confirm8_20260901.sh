#!/usr/bin/env bash
set -Eeuo pipefail

predecessor=arc-gh200b-qwen38-opencode-l4-early-handoff4-retry2-20260901.service
predecessor_complete=/home/ubuntu/arc2026/eval_out/qwen38_opencode_l4_early_handoff4_c4_gh200b_20260901/COMPLETE
launcher=/home/ubuntu/arc2026-staged/qwen38-opencode-arc15-occurrence2-confirm8-20260901/scripts/launch_gh200b_qwen38_opencode_arc15_occurrence2_confirm8_20260901.sh

for _ in $(seq 1 240); do
  state=$(systemctl is-active "$predecessor" 2>/dev/null || true)
  if [[ "$state" != active && "$state" != activating ]]; then
    break
  fi
  sleep 15
done
state=$(systemctl is-active "$predecessor" 2>/dev/null || true)
[[ "$state" != active && "$state" != activating ]]
[[ -f "$predecessor_complete" ]]

for _ in $(seq 1 20); do
  running=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_running\{/{print $2}')
  waiting=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_waiting\{/{print $2}')
  if [[ "$running" == 0.0 && "$waiting" == 0.0 ]]; then
    sleep 5
    running=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_running\{/{print $2}')
    waiting=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_waiting\{/{print $2}')
    [[ "$running" == 0.0 && "$waiting" == 0.0 ]] && exec /bin/bash "$launcher"
  fi
  sleep 15
done

echo "timed out waiting for idle Qwen endpoint" >&2
exit 17
