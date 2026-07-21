#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PRIOR_EVAL_SESSION="${DRM_PRIOR_EVAL_SESSION:-arc_drm_support_eval_queue}"
PRIOR_EVAL_METRICS="${DRM_PRIOR_EVAL_METRICS:?Set DRM_PRIOR_EVAL_METRICS}"

TOTAL_FAMILIES="${DRM_TOTAL_FAMILIES:-2400000}"
RUN_ID="${DRM_RUN_ID:-drm_w1024_support_idfree_diverse2p4m_80_15_5_100k_20260716}"
DATASET_DIR="${DRM_DATASET_DIR:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$RUN_ID}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$RUN_ID}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
EVAL_NAME="${DRM_EVAL_NAME:-step100000_support_idfree_diverse2p4m_ttt2k_airv_aug1000_20260717}"
PROBE_ROOT="$RUN_ROOT/evals/probes/$EVAL_NAME"
ADAPT_DIR="$REMOTE_BASE/checkpoints/full_ttt_airv/$EVAL_NAME"
EVAL_DIR="$RUN_ROOT/evals/full_ttt_airv/$EVAL_NAME"

mkdir -p "$RUN_ROOT"
echo "[queue] waiting for prior evaluation session=$PRIOR_EVAL_SESSION"
while tmux has-session -t "$PRIOR_EVAL_SESSION" 2>/dev/null; do
  sleep 60
done
if [[ ! -s "$PRIOR_EVAL_METRICS" ]] || ! "$PYTHON_BIN" - "$PRIOR_EVAL_METRICS" <<'PY'
import json
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not isinstance(payload, dict) or not payload:
    raise SystemExit("prior evaluation metrics are not a nonempty JSON object")
PY
then
  echo "[queue] prior evaluation ended without metrics: $PRIOR_EVAL_METRICS" >&2
  exit 1
fi

echo "[queue] prior evaluation complete; starting high-diversity pretraining"
echo "[queue] run_id=$RUN_ID total_families=$TOTAL_FAMILIES dataset=$DATASET_DIR"

ROOT_DIR="$ROOT_DIR" \
PYTHON_BIN="$PYTHON_BIN" \
DRM_REMOTE_BASE="$REMOTE_BASE" \
DRM_DATASET_DIR="$DATASET_DIR" \
DRM_TOTAL_FAMILIES="$TOTAL_FAMILIES" \
DRM_SEED=42 \
DRM_RUN_ID="$RUN_ID" \
DRM_RUN_ROOT="$RUN_ROOT" \
DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
DRM_GLOBAL_BATCH_SIZE=128 \
DRM_MAX_STEPS=100000 \
DRM_EPOCHS=3 \
DRM_CHECKPOINT_INTERVAL=5000 \
DRM_CONFIG_NAME=cfg_pretrain_support_idfree \
bash "$ROOT_DIR/scripts/run_pretrain_80_15_5.sh"

SOURCE_CHECKPOINT="$CHECKPOINT_DIR/step_100000"
if [[ ! -s "$SOURCE_CHECKPOINT" ]]; then
  echo "[queue] diverse pretraining ended without $SOURCE_CHECKPOINT" >&2
  exit 1
fi

echo "[queue] diverse pretraining complete; probing TTT and AIRV batches"
SOURCE_CHECKPOINT="$SOURCE_CHECKPOINT" \
DATA_PATH="$EVAL_DATA_PATH" \
PROBE_ROOT="$PROBE_ROOT" \
ROOT_DIR="$ROOT_DIR" \
PYTHON_BIN="$PYTHON_BIN" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_eval \
TTT_BATCHES=160 TTT_PROBE_STEPS=20 TTT_COMPILE=1 \
INFER_BATCHES=512 INFER_PROBE_BATCHES=2 \
PROBE_TIMEOUT=1800 \
bash "$ROOT_DIR/scripts/probe_full_eval_batches.sh"

echo "[queue] running matched full-weight TTT and complete 1,000-view AIRV"
DRM_PYTHON="$PYTHON_BIN" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_eval \
DRM_TTT_BATCH_SIZE=160 DRM_TTT_ADAPT_EPOCHS=2000 DRM_TTT_MAX_STEPS=2000 \
DRM_TTT_COMPILE=1 DRM_EVAL_BATCH_SIZE=512 \
DRM_ADAPT_DIR="$ADAPT_DIR" DRM_EVAL_DIR="$EVAL_DIR" \
bash "$ROOT_DIR/scripts/run_local_bounded_full_eval.sh" \
  "$SOURCE_CHECKPOINT" "$EVAL_DATA_PATH" "$EVAL_NAME"

echo "[queue] complete results=$EVAL_DIR"
