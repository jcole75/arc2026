#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"

cd "$ROOT_DIR"
bash scripts/run_step200_ttt_lr_pair_gh200.sh
DRM_TTT_SELECTION_FILE="$REMOTE_BASE/runs/drm_step200_ttt_lr_pair_20260724/selection.json" \
  bash scripts/run_w768_depthmatch_pretrained_gh200.sh
