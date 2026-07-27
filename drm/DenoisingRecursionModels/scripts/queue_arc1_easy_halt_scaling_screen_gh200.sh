#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SESSION="${DRM_SESSION:-drm_arc1_easy_halt_scaling_screen}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session already exists: $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" \
  bash -lc "cd '$ROOT_DIR' && exec bash scripts/run_arc1_easy_halt_scaling_screen_gh200.sh"
echo "queued session=$SESSION"
