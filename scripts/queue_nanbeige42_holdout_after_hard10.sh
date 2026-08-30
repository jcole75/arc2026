#!/usr/bin/env bash
# Wait for the tuning checkpoint to finish before exposing the frozen holdout run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHECKPOINT="${NANBEIGE42_TUNE_CHECKPOINT:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/hard10_identity_xhigh_160k_unlimited.checkpoint.json}"
TUNE_OUTPUT="${NANBEIGE42_TUNE_OUTPUT:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/hard10_identity_xhigh_160k_unlimited.json}"
QUEUE_LOG="${NANBEIGE42_QUEUE_LOG:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/holdout30_identity_xhigh_160k_unlimited.queue.log}"

mkdir -p "$(dirname "$QUEUE_LOG")"
exec >>"$QUEUE_LOG" 2>&1
echo "$(date -Ins) waiting for the completed hard10 checkpoint"

while :; do
  completed="$(jq -r '.completed_view_jobs // 0' "$CHECKPOINT" 2>/dev/null || printf '0')"
  clean="$(jq -r '.summary.protocol_clean // false' "$CHECKPOINT" 2>/dev/null || printf 'false')"
  if [[ "$completed" == "10" && "$clean" == "true" && -s "$TUNE_OUTPUT" ]]; then
    break
  fi
  sleep 30
done

echo "$(date -Ins) hard10 complete and protocol-clean; starting frozen holdout30"
exec "$ROOT/scripts/run_nanbeige42_arc2_holdout30_identity.sh"
