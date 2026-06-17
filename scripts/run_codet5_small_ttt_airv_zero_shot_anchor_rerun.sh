#!/usr/bin/env bash
set -euo pipefail

# Re-run the zero-shot anchor rows that previously used AIRV=0 incorrectly.
# Inference item count 0 now disables AIRV and runs one zero-shot prompt per task.

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
export CODET5_TTT_AIRV_ANCHOR_STAMP="${CODET5_TTT_AIRV_ANCHOR_STAMP:-$(date +%Y%m%d_%H%M%S)}"
export CODET5_BASE_AIRV_ANCHOR_ITEMS="${CODET5_BASE_AIRV_ANCHOR_ITEMS:-0}"
export CODET5_SAVED_200K_AIRV_ANCHOR_ITEMS="${CODET5_SAVED_200K_AIRV_ANCHOR_ITEMS:-0}"

exec "$ROOT_DIR/scripts/run_codet5_small_ttt_airv_missing_anchor_queue.sh"
