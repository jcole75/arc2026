#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SESSION="${DRM_SESSION:-drm_w2048_lr_recovery_l8c1}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session already exists: $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" \
  bash -lc "cd '$ROOT_DIR' && exec bash scripts/run_w2048_lr_recovery_and_layer_extension_gh200.sh"
echo "started session=$SESSION"
