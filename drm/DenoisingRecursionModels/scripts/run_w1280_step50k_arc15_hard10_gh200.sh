#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON="${DRM_PYTHON:-$REMOTE_BASE/venv/bin/python}"
CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_w1280_c4_long_2week_20260721/control/step_50000}"
DATA_PATH="${DRM_DATA_PATH:-$REMOTE_BASE/data/arc15_hard10_aug300}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/w1280_step50k_arc15_hard10_20260728}"
EXPECTED_CHECKPOINT_SHA256="64c2f37275beb51b5a3722ddccad4285dfd5502ede5fa6e1cb28ca865bd8a3d7"

actual_checkpoint_sha256="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_checkpoint_sha256" != "$EXPECTED_CHECKPOINT_SHA256" ]]; then
  echo "Checkpoint SHA-256 mismatch: $actual_checkpoint_sha256" >&2
  exit 2
fi

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q '[0-9]'; do
  echo "[w1280-step50k-hard10] $(date -Is) waiting for GH200"
  sleep 30
done

mkdir -p "$RUN_ROOT"
cd "$ROOT"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true

# Record the unadapted baseline before applying the matched TTT stream.
if [[ ! -s "$RUN_ROOT/zero_shot_airv300/step_50000/metrics.json" ]]; then
  PYTHONPATH="$ROOT" "$PYTHON" evaluate_checkpoint.py \
    --config-name cfg_full_ttt_airv_support_w1280_c4_muon002_arc15_hard10_eval \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$RUN_ROOT/zero_shot_airv300" \
    "global_batch_size=256" \
    "data_paths=[$DATA_PATH]" \
    "data_paths_test=[$DATA_PATH]"
fi

# The ClockFiLM result ended at 4,994 optimizer updates because eleven
# 1,000-epoch chunks each drop a partial batch. Reproduce that exact TTT
# exposure deliberately for the model comparison.
DRM_PYTHON="$PYTHON" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w1280_c4_muon002_arc15_hard10_eval \
DRM_TTT_BATCH_SIZE=88 \
DRM_TTT_ADAPT_EPOCHS=11000 \
DRM_TTT_MAX_STEPS=4994 \
DRM_TTT_COMPILE=1 \
DRM_TTT_RESUME=1 \
DRM_EVAL_BATCH_SIZE=256 \
DRM_ADAPT_DIR="$RUN_ROOT/adapted_ttt4994_b88_muon2e3" \
DRM_EVAL_DIR="$RUN_ROOT/adapted_airv300_b256" \
DRM_WANDB_MODE=online \
DRM_WANDB_PROJECT=arc2026-drm \
DRM_WANDB_RUN_NAME=w1280-step50k-arc15hard10-ttt4994 \
DRM_WANDB_RUN_ID=w1280-step50k-arc15hard10-ttt4994 \
bash "$ROOT/scripts/run_local_bounded_full_eval.sh" \
  "$CHECKPOINT" \
  "$DATA_PATH" \
  w1280-step50k-arc15hard10-ttt4994-airv300
