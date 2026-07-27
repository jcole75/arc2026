#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
GROUP_2048="${DRM_GROUP_2048:-drm_w2048_c4_long_20260722_lr3e5_h1600k}"
CHECKPOINT="$REMOTE_BASE/checkpoints/$GROUP_2048/halt_detached_after100k/step_250000"
SELECTION="$REMOTE_BASE/runs/drm_step200_ttt_lr_pair_20260724/selection.json"

until [[ -s "$CHECKPOINT" ]]; do
  echo "[$(date -Is)] waiting for width-2048 atomic step-250k checkpoint"
  sleep 60
done

WINNER="$("$PYTHON_BIN" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' \
  "$SELECTION")"
case "$WINNER" in
  cosine6e5)
    CONFIG=cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr6e5_cos_eval
    BRANCH=halt_detached_arc2_selected_cosine6e5_5k
    ;;
  flat1e4)
    CONFIG=cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr1e4_flat_eval
    BRANCH=halt_detached_arc2_selected_flat1e4_5k
    ;;
  *)
    echo "unknown selected TTT schedule: $WINNER" >&2
    exit 1
    ;;
esac

cd "$ROOT_DIR"
DRM_LONG_GROUP_ID="$GROUP_2048" \
DRM_EVAL_CONFIG_NAME="$CONFIG" \
DRM_EVAL_DATA_PATH="$REMOTE_BASE/data/arc2_holdout30_aug300" \
DRM_TTT_BATCH_SIZE=64 \
DRM_TTT_ADAPT_EPOCHS=100000 \
DRM_TTT_MAX_STEPS=5000 \
DRM_EVAL_BATCH_SIZE=512 \
DRM_AIRV_VIEWS=300 \
DRM_ARCH_CACHE_TAG=w2048_c4_step250_selected \
  bash scripts/run_long_checkpoint_full_eval.sh \
    "$CHECKPOINT" "$BRANCH" 250000
