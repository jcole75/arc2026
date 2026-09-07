#!/usr/bin/env bash
set -euo pipefail

PREDECESSOR=arc-gh200b-qwen38-opencode-rank31-60-c8-20260901.service
PREDECESSOR_ROOT=/home/ubuntu/arc2026/eval_out/qwen38_opencode_prompt_ranks31_60_c8_gh200b_20260901
SUCCESSOR=arc-gh200b-qwen38-opencode-two-pair-reveal-dev4-20260901.service
STAGE=/home/ubuntu/arc2026-staged/qwen38_opencode_two_pair_reveal_dev4_20260901
OUTPUT=/home/ubuntu/arc2026/eval_out/qwen38_opencode_two_pair_reveal_dev4_gh200b_20260901

for _ in $(seq 1 480); do
  state=$(systemctl is-active "$PREDECESSOR" 2>/dev/null || true)
  if [[ "$state" != active && "$state" != activating ]]; then
    break
  fi
  sleep 30
done

state=$(systemctl is-active "$PREDECESSOR" 2>/dev/null || true)
[[ "$state" != active && "$state" != activating ]]
[[ -f "$PREDECESSOR_ROOT/COMPLETE" ]]
[[ -f "$PREDECESSOR_ROOT/final.records.json" ]]
[[ ! -e "$PREDECESSOR_ROOT/FAILED" ]]
[[ ! -e "$OUTPUT" ]]
(cd "$STAGE" && sha256sum -c --quiet SHA256SUMS)

mapfile -t other_arc_units < <(
  systemctl list-units --type=service --state=active 'arc-*' --no-legend \
    | awk '{print $1}' \
    | grep -v -F "$SUCCESSOR" || true
)
[[ ${#other_arc_units[@]} -eq 0 ]]

curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | grep -q '"id":"qwen38-nvfp4"'
running=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_running\{/{print $2; exit}')
waiting=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_waiting\{/{print $2; exit}')
[[ "$running" == 0.0 && "$waiting" == 0.0 ]]

date -Is >"$STAGE/HANDOFF_READY"
exec "$STAGE/launch.sh"
