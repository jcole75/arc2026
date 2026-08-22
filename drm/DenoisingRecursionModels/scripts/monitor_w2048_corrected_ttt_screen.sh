#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SCREEN="${DRM_SCREEN_ROOT:-$BASE/runs/drm_w2048_corrected_ttt_screen_20260812}"
CONFIRM_BASE="${DRM_CONFIRM_ROOT:-$BASE/runs/drm_w2048_corrected_ttt_confirmation_20260812_seed${DRM_CONFIRM_SEED:?set DRM_CONFIRM_SEED}}"
ARMS=(adamatan_3e5 adamatan_6e5 adamatan_1e4_const adamw_1e4 muon_0015 muon_0020)

while :; do
  incomplete=0
  for arm in "${ARMS[@]}"; do test -f "$SCREEN/$arm/COMPLETE" || incomplete=$((incomplete+1)); done
  test "$incomplete" -eq 0 && break
  echo "[$(date -Is)] waiting for $incomplete corrected TTT screen arm(s)"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
exec 8>"$SCREEN/selection.lock"
flock -x 8
"$PY" scripts/summarize_w2048_corrected_ttt_screen.py "$SCREEN" \
  --output "$SCREEN/summary.json" >/dev/null
WINNER="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["arm"])' "$SCREEN/summary.json")"
flock -u 8

# Confirmation is a fresh augmentation trajectory from the immutable pretrain
# source, not a continuation from the label-selected screen checkpoint.
cp "$ROOT/scripts/run_gh200_w2048_corrected_ttt_arm.sh" \
  "/tmp/run_w2048_corrected_ttt_confirm_seed${DRM_CONFIRM_SEED}.sh"
DRM_ARM="$WINNER" DRM_RUN_BASE="$CONFIRM_BASE" \
  DRM_TRAIN_SEED="$DRM_CONFIRM_SEED" \
  DRM_TTT_STEPS=828 DRM_EMA_RATE=0.9980581222942139 \
  bash "/tmp/run_w2048_corrected_ttt_confirm_seed${DRM_CONFIRM_SEED}.sh"
touch "$CONFIRM_BASE/CONFIRMATION_COMPLETE"
