#!/usr/bin/env bash
set -euo pipefail

# Wait for the elastic-TTT head-to-head to finish, then run fixed-C4 TTT on the
# same edit pretrained checkpoint.

HEADTOHEAD="${DRM_HEADTOHEAD_RUN:-/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_adamatan2_airv300_20260804}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${DRM_QUEUE_LOG:-/media/jcole75/8T/arc2026-runs/queue_step1225k_edit_fixedc4_after_headtohead.log}"
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -Is)] waiting for head-to-head COMPLETE under $HEADTOHEAD"
while true; do
  if [[ -f "$HEADTOHEAD/COMPLETE" && -s "$HEADTOHEAD/summary.json" ]]; then
    echo "[$(date -Is)] head-to-head complete; starting fixed-C4 TTT repeat"
    break
  fi
  if ! pgrep -f 'run_local_w2048_headtohead_step1225k_airv300.sh' >/dev/null; then
    if [[ -f "$HEADTOHEAD/COMPLETE" && -s "$HEADTOHEAD/summary.json" ]]; then
      echo "[$(date -Is)] head-to-head complete (process gone); starting fixed-C4 TTT"
      break
    fi
    echo "[$(date -Is)] head-to-head process exited without COMPLETE" >&2
    exit 1
  fi
  sleep 120
done

exec bash "$ROOT/scripts/run_local_w2048_step1225k_edit_fixedc4_ttt_airv300.sh"
