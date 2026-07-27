#!/usr/bin/env bash
set -euo pipefail

# Reclaimed GH200 queue: evaluate the latest valid 1280 and 2048 atomic
# checkpoints, then resume the interrupted 1280 continuation from step 325k.

ROOT_DIR="${ROOT_DIR:-/lambda/nfs/east-3/arc2026-drm/repo}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
EVAL_DATA="$REMOTE_BASE/data/arc2_holdout30_aug300"

GROUP_1280="drm_w1280_c4_long_2week_20260721"
CHECKPOINT_1280="$REMOTE_BASE/checkpoints/$GROUP_1280/halt_detached_replay75k/step_325000"
GROUP_2048="drm_w2048_c4_long_20260722_lr3e5_h1600k"
CHECKPOINT_2048="$REMOTE_BASE/checkpoints/$GROUP_2048/halt_detached_after100k/step_425000"

RUN_ID="drm_w1280_c4_long_2week_20260721_resume_after_eval_latest"
RUN_ROOT="$REMOTE_BASE/runs/$GROUP_1280/resume_after_eval_latest"
CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$GROUP_1280/halt_detached_replay75k"

cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=online
export WANDB_PROJECT=arc2026-drm

validate_checkpoint() {
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import sys, torch
path, expected = sys.argv[1], int(sys.argv[2])
payload = torch.load(path, map_location="cpu", weights_only=False)
actual = int(payload.get("step", -1))
if actual != expected:
    raise SystemExit(f"{path}: expected step {expected}, found {actual}")
print(f"validated checkpoint={path} step={actual}")
PY
}

run_eval() {
  local group="$1" checkpoint="$2" config="$3" branch="$4" ttt_batch="$5" eval_batch="$6" arch_tag="$7" step="$8"
  DRM_LONG_GROUP_ID="$group" \
  DRM_EVAL_CONFIG_NAME="$config" \
  DRM_EVAL_DATA_PATH="$EVAL_DATA" \
  DRM_TTT_BATCH_SIZE="$ttt_batch" \
  DRM_TTT_ADAPT_EPOCHS=100000 \
  DRM_TTT_MAX_STEPS=2500 \
  DRM_EVAL_BATCH_SIZE="$eval_batch" \
  DRM_AIRV_VIEWS=300 \
  DRM_ARCH_CACHE_TAG="$arch_tag" \
    bash scripts/run_long_checkpoint_full_eval.sh "$checkpoint" "$branch" "$step"
}

validate_checkpoint "$CHECKPOINT_1280" 325000
validate_checkpoint "$CHECKPOINT_2048" 425000
test -s "$EVAL_DATA/eval_suite_manifest.json"

echo "[$(date -Is)] evaluating width-1280 step-325000, flat-1e-4, TTT=2500, AIRV=300"
run_eval "$GROUP_1280" "$CHECKPOINT_1280" \
  cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_lr1e4_flat_eval \
  latest_flat1e4_2500_v2 160 1024 w1280_c4_latest 325000

echo "[$(date -Is)] evaluating width-2048 step-425000, flat-1e-4, TTT=2500, AIRV=300"
run_eval "$GROUP_2048" "$CHECKPOINT_2048" \
  cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr1e4_flat_eval \
  latest_flat1e4_2500_v2 64 512 w2048_c4_latest 425000

echo "[$(date -Is)] evaluations complete; resuming width-1280 from atomic step-325000"
ROOT_DIR="$ROOT_DIR" \
DRM_REMOTE_BASE="$REMOTE_BASE" \
PYTHON_BIN="$PYTHON_BIN" \
DRM_CONFIG_NAME=cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached \
DRM_RUN_ID="$RUN_ID" \
DRM_RUN_ROOT="$RUN_ROOT" \
DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
DRM_GLOBAL_BATCH_SIZE=128 \
DRM_TOTAL_STEPS=1600000 \
DRM_START_STEP=325000 \
DRM_STOP_STEP=400000 \
DRM_LOAD_CHECKPOINT="$CHECKPOINT_DIR/step_325000" \
DRM_LONG_GROUP_ID="$GROUP_1280" \
  bash scripts/run_long_pretrain_chunk.sh

touch "$RUN_ROOT/COMPLETE_400K"
echo "[$(date -Is)] width-1280 resume complete through step-400000"
