#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRM_REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"

SOURCE_RUN="${DRM_RL_SOURCE_RUN:-support_aux_20k_ablation_20260717_vicreg}"
SOURCE_CONFIG="${DRM_RL_SOURCE_CONFIG:-$DRM_REMOTE_BASE/checkpoints/$SOURCE_RUN/all_config.yaml}"
LOAD_CHECKPOINT="${DRM_RL_LOAD_CHECKPOINT:-$DRM_REMOTE_BASE/checkpoints/$SOURCE_RUN/step_20000}"
RUN_ID="${DRM_RL_RUN_ID:-drm_maskaware_rl_vicreg_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${DRM_RL_OUTPUT_DIR:-$DRM_REMOTE_BASE/checkpoints/$RUN_ID}"
LOG_DIR="${DRM_RL_LOG_DIR:-$DRM_REMOTE_BASE/runs/$RUN_ID}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
cd "$ROOT_DIR"

{
  echo "run_id=$RUN_ID"
  echo "source_config=$SOURCE_CONFIG"
  echo "load_checkpoint=$LOAD_CHECKPOINT"
  echo "output_dir=$OUTPUT_DIR"
  echo "host=$(hostname)"
  echo "started_at=$(date -Is)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} | tee "$LOG_DIR/manifest.txt"

exec "$PYTHON_BIN" -u train_drm_rl.py \
  --source-config "$SOURCE_CONFIG" \
  --load-checkpoint "$LOAD_CHECKPOINT" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$RUN_ID" \
  --steps "${DRM_RL_STEPS:-1000}" \
  --prompt-batch-size "${DRM_RL_PROMPT_BATCH_SIZE:-4}" \
  --group-size "${DRM_RL_GROUP_SIZE:-6}" \
  --learning-rate "${DRM_RL_LEARNING_RATE:-1e-6}" \
  --sft-coef "${DRM_RL_SFT_COEF:-0.25}" \
  --position-coef "${DRM_RL_POSITION_COEF:-1.0}" \
  --entropy-coef "${DRM_RL_ENTROPY_COEF:-0.001}" \
  --token-temperature "${DRM_RL_TOKEN_TEMPERATURE:-0.9}" \
  --position-temperature "${DRM_RL_POSITION_TEMPERATURE:-0.5}" \
  --gradient-boundaries "${DRM_RL_GRADIENT_BOUNDARIES:-4}" \
  --checkpoint-interval "${DRM_RL_CHECKPOINT_INTERVAL:-100}" \
  --max-grad-norm "${DRM_RL_MAX_GRAD_NORM:-1.0}" \
  --seed "${DRM_RL_SEED:-42}" \
  --wandb-project "${DRM_RL_WANDB_PROJECT:-ARC-2026-DRM-RL}" \
  --disable-compile \
  2>&1 | tee "$LOG_DIR/train.log"
