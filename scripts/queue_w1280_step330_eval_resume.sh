#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/lambda/nfs/east-3/arc2026-drm/repo}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"

GROUP_ID="drm_w1280_c4_long_2week_20260721"
CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/halt_detached_replay75k"
BASE_CHECKPOINT="$CHECKPOINT_DIR/step_325000"
SOURCE_CHECKPOINT="$CHECKPOINT_DIR/step_330000"
SOURCE_SESSION="drm_latest_eval_then_resume"
EVAL_DATA="$REMOTE_BASE/data/arc2_holdout30_aug300"
EVAL_BRANCH="latest_flat1e4_2500_step330k"
BOUNDARY_RUN_ID="${GROUP_ID}_boundary330_for_eval"
BOUNDARY_RUN_ROOT="$REMOTE_BASE/runs/$GROUP_ID/boundary330_for_eval"
RESUME_RUN_ID="${GROUP_ID}_resume_after_step330_eval"
RESUME_RUN_ROOT="$REMOTE_BASE/runs/$GROUP_ID/resume_after_step330_eval"

cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=online
export WANDB_PROJECT=arc2026-drm

validate_checkpoint() {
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

validate_checkpoint "$BASE_CHECKPOINT" 325000

echo "[$(date -Is)] stopping current width-1280 trainer"
if tmux has-session -t "$SOURCE_SESSION" 2>/dev/null; then
  tmux kill-session -t "$SOURCE_SESSION"
fi

for _ in $(seq 1 60); do
  if ! pgrep -f -- "pretrain.py.*${GROUP_ID}.*resume_after_eval_latest" >/dev/null; then
    break
  fi
  sleep 2
done
if pgrep -f -- "pretrain.py.*${GROUP_ID}.*resume_after_eval_latest" >/dev/null; then
  echo "source trainer remained alive after tmux shutdown" >&2
  exit 1
fi

if [[ ! -s "$SOURCE_CHECKPOINT" ]]; then
  echo "[$(date -Is)] replaying atomic step-325000 to step-330000 boundary"
  ROOT_DIR="$ROOT_DIR" \
  DRM_REMOTE_BASE="$REMOTE_BASE" \
  PYTHON_BIN="$PYTHON_BIN" \
  DRM_CONFIG_NAME=cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached \
  DRM_RUN_ID="$BOUNDARY_RUN_ID" \
  DRM_RUN_ROOT="$BOUNDARY_RUN_ROOT" \
  DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
  DRM_GLOBAL_BATCH_SIZE=128 \
  DRM_TOTAL_STEPS=1600000 \
  DRM_START_STEP=325000 \
  DRM_STOP_STEP=330000 \
  DRM_LOAD_CHECKPOINT="$BASE_CHECKPOINT" \
  DRM_LONG_GROUP_ID="$GROUP_ID" \
    bash scripts/run_long_pretrain_chunk.sh
fi
validate_checkpoint "$SOURCE_CHECKPOINT" 330000

echo "[$(date -Is)] evaluating width-1280 step-330000"
DRM_LONG_GROUP_ID="$GROUP_ID" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_lr1e4_flat_eval \
DRM_EVAL_DATA_PATH="$EVAL_DATA" \
DRM_TTT_BATCH_SIZE=160 \
DRM_TTT_ADAPT_EPOCHS=100000 \
DRM_TTT_MAX_STEPS=2500 \
DRM_EVAL_BATCH_SIZE=1024 \
DRM_AIRV_VIEWS=300 \
DRM_ARCH_CACHE_TAG=w1280_c4_step330k \
  bash scripts/run_long_checkpoint_full_eval.sh \
    "$SOURCE_CHECKPOINT" "$EVAL_BRANCH" 330000

echo "[$(date -Is)] resuming width-1280 from atomic step-330000"
ROOT_DIR="$ROOT_DIR" \
DRM_REMOTE_BASE="$REMOTE_BASE" \
PYTHON_BIN="$PYTHON_BIN" \
DRM_CONFIG_NAME=cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached \
DRM_RUN_ID="$RESUME_RUN_ID" \
DRM_RUN_ROOT="$RESUME_RUN_ROOT" \
DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
DRM_GLOBAL_BATCH_SIZE=128 \
DRM_TOTAL_STEPS=1600000 \
DRM_START_STEP=330000 \
DRM_STOP_STEP=400000 \
DRM_LOAD_CHECKPOINT="$SOURCE_CHECKPOINT" \
DRM_LONG_GROUP_ID="$GROUP_ID" \
  bash scripts/run_long_pretrain_chunk.sh

touch "$RESUME_RUN_ROOT/COMPLETE_400K"
echo "[$(date -Is)] width-1280 resume complete through step-400000"
