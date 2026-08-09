#!/usr/bin/env bash
set -euo pipefail

# Reclaim the host at the next atomic width-1280 step-225k checkpoint, run
# the width-2048 step-250k model for the same 800k TTT-example budget, then
# resume width-1280 from step 225k through step 400k.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
GROUP_1280="drm_w1280_c4_long_2week_20260721"
RUN_ID="${GROUP_1280}_halt_detached_replay75k"
RUN_ROOT="$REMOTE_BASE/runs/$GROUP_1280/halt_detached_replay75k"
CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$GROUP_1280/halt_detached_replay75k"
TRAIN_CONFIG="cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached"
GROUP_2048="drm_w2048_c4_long_20260722_lr3e5_h1600k"
CHECKPOINT_2048="$REMOTE_BASE/checkpoints/$GROUP_2048/halt_detached_after100k/step_250000"
EVAL_DATA="$REMOTE_BASE/data/arc2_holdout30_aug300"
BRANCH_2048="halt_detached_arc2_selected_flat1e4_12p5k_800k_examples"
LOG_FILE="$RUN_ROOT/cut225_equal_exposure.log"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}" WANDB_MODE=online

valid_checkpoint() {
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import sys
import torch
path, expected = sys.argv[1], int(sys.argv[2])
payload = torch.load(path, map_location="cpu", weights_only=False)
actual = int(payload.get("step", -1))
if actual != expected:
    raise SystemExit(f"{path}: expected step {expected}, found {actual}")
print(f"validated checkpoint={path} step={actual}")
PY
}

echo "[$(date -Is)] waiting for atomic width-1280 step-225000 checkpoint"
until [[ -s "$CHECKPOINT_DIR/step_225000" ]] && valid_checkpoint "$CHECKPOINT_DIR/step_225000" 225000; do
  sleep 30
done

echo "[$(date -Is)] stopping width-1280 trainer after atomic step-225000"
mapfile -t TRAIN_PIDS < <(pgrep -f "pretrain.py --config-name $TRAIN_CONFIG" || true)
if ((${#TRAIN_PIDS[@]})); then
  kill -TERM "${TRAIN_PIDS[@]}" 2>/dev/null || true
fi
for _ in {1..60}; do
  if ! pgrep -f "pretrain.py --config-name $TRAIN_CONFIG" >/dev/null 2>&1; then
    break
  fi
  sleep 5
done
mapfile -t TRAIN_PIDS < <(pgrep -f "pretrain.py --config-name $TRAIN_CONFIG" || true)
if ((${#TRAIN_PIDS[@]})); then
  echo "trainer did not exit after SIGTERM; sending SIGKILL to exact trainer PIDs=${TRAIN_PIDS[*]}" >&2
  kill -KILL "${TRAIN_PIDS[@]}" 2>/dev/null || true
fi
if tmux has-session -t drm_w1280_resume_after_all 2>/dev/null; then
  tmux kill-session -t drm_w1280_resume_after_all
fi

valid_checkpoint "$CHECKPOINT_DIR/step_225000" 225000
valid_checkpoint "$CHECKPOINT_2048" 250000

echo "[$(date -Is)] running 2048 step-250k with 800k TTT examples (12500 x batch64)"
DRM_LONG_GROUP_ID="$GROUP_2048" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr1e4_flat_eval \
DRM_EVAL_DATA_PATH="$EVAL_DATA" \
DRM_TTT_BATCH_SIZE=64 \
DRM_TTT_ADAPT_EPOCHS=100000 \
DRM_TTT_MAX_STEPS=12500 \
DRM_EVAL_BATCH_SIZE=512 \
DRM_AIRV_VIEWS=300 \
DRM_ARCH_CACHE_TAG=w2048_c4_step250_equal800k \
  bash scripts/run_long_checkpoint_full_eval.sh \
    "$CHECKPOINT_2048" "$BRANCH_2048" 250000

echo "[$(date -Is)] resuming width-1280 from atomic step-225000 through step-400000"
DRM_CONFIG_NAME="$TRAIN_CONFIG" \
DRM_RUN_ID="$RUN_ID" \
DRM_RUN_ROOT="$RUN_ROOT" \
DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
DRM_GLOBAL_BATCH_SIZE=128 \
DRM_TOTAL_STEPS=1600000 \
DRM_START_STEP=225000 \
DRM_STOP_STEP=400000 \
DRM_LOAD_CHECKPOINT="$CHECKPOINT_DIR/step_225000" \
  bash scripts/run_long_pretrain_chunk.sh

touch "$RUN_ROOT/COMPLETE_400K"
echo "[$(date -Is)] equal-exposure evaluation complete; width-1280 continuation checkpoint=$CHECKPOINT_DIR/step_400000"
