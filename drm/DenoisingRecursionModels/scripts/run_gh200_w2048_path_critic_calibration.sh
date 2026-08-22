#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
WAIT_MARKER="${DRM_WAIT_MARKER:?set DRM_WAIT_MARKER to a terminal marker for the serialized GH200 queue}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_path_critic_calibration_20260809}"
SOURCE_CONFIG="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000"
SOURCE_SHA256="f603c5d8033712b4df3a2a5260482b157b9fedb4c2a8993efa88a185ce2b4d0b"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"

mkdir -p "$RUN_ROOT"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# This launcher is intentionally not attached to a live tmux session yet.
# Requiring an explicit terminal marker prevents it from racing the existing
# post-conjoint evaluation/RL queues for the single GH200.
while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized queue marker: $WAIT_MARKER"
  sleep 30
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_path_critic_calibration.py
  "$PY" -m py_compile scripts/train_drm_path_critic_calibration.py
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

if ! test -f "$RUN_ROOT/PATH_CRITIC_CALIBRATION_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online \
    "$PY" -u scripts/train_drm_path_critic_calibration.py \
      --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$SOURCE_CHECKPOINT" \
      --expected-checkpoint-sha256 "$SOURCE_SHA256" \
      --data-path "$TRAIN_DATA" \
      --output-dir "$RUN_ROOT" \
      --steps 200 \
      --prompt-batch-size 8 \
      --group-size 4 \
      --augmentation-views 2 \
      --gradient-boundaries 4 \
      --calibration-prompts 32 \
      --holdout-fraction 0.20 \
      --critic-hidden-size 256 \
      --critic-learning-rate 3e-4 \
      --critic-epochs 1 \
      --critic-polyak 0.995 \
      --token-temperature 0.9 \
      --position-temperature 0.5 \
      --checkpoint-interval 25 \
      --seed 820081 \
      --wandb-project ARC-2026-DRM-RL \
      --run-name drm_w2048_path_critic_support_holdout_calibration_seed820081
fi

test -f "$RUN_ROOT/summary.json"
test -f "$RUN_ROOT/PATH_CRITIC_CALIBRATION_COMPLETE"
echo "[$(date -Is)] frozen-DRM held-out support critic calibration complete"
