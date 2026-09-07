#!/usr/bin/env bash
set -euo pipefail

HOST=ubuntu@192.222.56.189
READY=/home/ubuntu/arc2026-staged/qwen38_opencode_two_pair_reveal_dev4_20260901/HANDOFF_READY
UNIT=arc-gh200b-qwen38-opencode-two-pair-reveal-dev4-20260901.service

for _ in $(seq 1 480); do
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" "test -f '$READY'"; then
    exec /home/jcole75/arc2026/scripts/collect_qwen38_opencode_two_pair_reveal_dev4_20260901.sh
  fi
  state=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" \
    "systemctl is-active '$UNIT' 2>/dev/null || true")
  if [[ "$state" != active && "$state" != activating ]]; then
    echo "successor waiter ended before HANDOFF_READY: $state" >&2
    exit 1
  fi
  sleep 30
done

echo "timed out waiting for successor HANDOFF_READY" >&2
exit 1
