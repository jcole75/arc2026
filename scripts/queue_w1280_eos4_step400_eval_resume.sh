#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/lambda/nfs/east-3/arc2026-drm/repo}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"

GROUP_ID="drm_w1280_boundary_selected_eos4_from330000"
EOS4_ROOT="$REMOTE_BASE/runs/drm_w1280_boundary_objective_screen_20260726/eos4"
CHECKPOINT_DIR="$EOS4_ROOT/checkpoints"
SOURCE_CHECKPOINT="$CHECKPOINT_DIR/step_400000"
EVAL_DATA="$REMOTE_BASE/data/arc2_holdout30_aug300"
EVAL_BRANCH="eos4_flat1e4_nowarmup_2500_step400k"
RESUME_RUN_ID="drm_w1280_boundary_selected_eos4_from400000"
RESUME_RUN_ROOT="$EOS4_ROOT/resume_from400000"

cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=online
export WANDB_PROJECT=arc2026-drm

"$PYTHON_BIN" - "$SOURCE_CHECKPOINT" <<'PY'
import sys
import torch

path = sys.argv[1]
payload = torch.load(path, map_location="cpu", weights_only=False)
actual = int(payload.get("step", -1))
if actual != 400000:
    raise SystemExit(f"{path}: expected step 400000, found {actual}")
if not payload.get("optimizer_state_dicts"):
    raise SystemExit(f"{path}: missing optimizer state")
print(f"validated checkpoint={path} step={actual}")
PY

echo "[$(date -Is)] evaluating EOS4 width-1280 step-400000"
DRM_LONG_GROUP_ID="$GROUP_ID" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_lr1e4_flat_eos4_eval \
DRM_EVAL_DATA_PATH="$EVAL_DATA" \
DRM_TTT_BATCH_SIZE=160 \
DRM_TTT_ADAPT_EPOCHS=100000 \
DRM_TTT_MAX_STEPS=2500 \
DRM_EVAL_BATCH_SIZE=1024 \
DRM_AIRV_VIEWS=300 \
DRM_ARCH_CACHE_TAG=w1280_c4_eos4_step400k \
  bash scripts/run_long_checkpoint_full_eval.sh \
    "$SOURCE_CHECKPOINT" "$EVAL_BRANCH" 400000

echo "[$(date -Is)] resuming EOS4 width-1280 from step-400000 to step-500000"
ROOT_DIR="$ROOT_DIR" \
DRM_REMOTE_BASE="$REMOTE_BASE" \
PYTHON_BIN="$PYTHON_BIN" \
DRM_CONFIG_NAME=cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached_eos4 \
DRM_RUN_ID="$RESUME_RUN_ID" \
DRM_RUN_ROOT="$RESUME_RUN_ROOT" \
DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
DRM_GLOBAL_BATCH_SIZE=128 \
DRM_TOTAL_STEPS=1600000 \
DRM_START_STEP=400000 \
DRM_STOP_STEP=500000 \
DRM_LOAD_CHECKPOINT="$SOURCE_CHECKPOINT" \
DRM_LONG_GROUP_ID="$GROUP_ID" \
  bash scripts/run_long_pretrain_chunk.sh

touch "$RESUME_RUN_ROOT/COMPLETE_500K"
echo "[$(date -Is)] EOS4 width-1280 resume complete through step-500000"
