#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
RUN_ID="${DRM_RUN_ID:?Set DRM_RUN_ID}"
TRAIN_SESSION="${DRM_TRAIN_SESSION:-arc_drm_support_idfree}"
SOURCE_CHECKPOINT="$REMOTE_BASE/checkpoints/$RUN_ID/step_100000"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
EVAL_NAME="${DRM_EVAL_NAME:-step100000_support_idfree_ttt2k_airv_aug1000_20260716}"
PROBE_ROOT="$REMOTE_BASE/runs/$RUN_ID/evals/probes/$EVAL_NAME"
ADAPT_DIR="$REMOTE_BASE/checkpoints/full_ttt_airv/$EVAL_NAME"
EVAL_DIR="$REMOTE_BASE/runs/$RUN_ID/evals/full_ttt_airv/$EVAL_NAME"

while tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; do
  sleep 60
done
if [[ ! -s "$SOURCE_CHECKPOINT" ]]; then
  echo "[queue] training ended without $SOURCE_CHECKPOINT" >&2
  exit 1
fi

cd "$ROOT_DIR"
echo "[queue] probing support-ID-free TTT and AIRV batches"
SOURCE_CHECKPOINT="$SOURCE_CHECKPOINT" \
DATA_PATH="$DATA_PATH" \
PROBE_ROOT="$PROBE_ROOT" \
ROOT_DIR="$ROOT_DIR" \
PYTHON_BIN="$PYTHON_BIN" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_eval \
TTT_BATCHES=160 TTT_PROBE_STEPS=20 TTT_COMPILE=1 \
INFER_BATCHES=512 INFER_PROBE_BATCHES=2 \
PROBE_TIMEOUT=1800 \
bash scripts/probe_full_eval_batches.sh

echo "[queue] running matched full-weight TTT and complete 1,000-view AIRV"
DRM_PYTHON="$PYTHON_BIN" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_eval \
DRM_TTT_BATCH_SIZE=160 DRM_TTT_ADAPT_EPOCHS=2000 DRM_TTT_MAX_STEPS=2000 \
DRM_TTT_COMPILE=1 DRM_EVAL_BATCH_SIZE=512 \
DRM_ADAPT_DIR="$ADAPT_DIR" DRM_EVAL_DIR="$EVAL_DIR" \
bash scripts/run_local_bounded_full_eval.sh \
  "$SOURCE_CHECKPOINT" "$DATA_PATH" "$EVAL_NAME"

echo "[queue] complete results=$EVAL_DIR"
