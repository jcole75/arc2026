#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
if [[ -z "${PYTHON_BIN:-}" && -x "$REMOTE_BASE/venv/bin/python" ]]; then
  PYTHON_BIN="$REMOTE_BASE/venv/bin/python"
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_NAME="${DRM_CONFIG_NAME:?Set DRM_CONFIG_NAME}"
RUN_ID="${DRM_RUN_ID:?Set DRM_RUN_ID}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:?Set DRM_CHECKPOINT_DIR}"
START_STEP="${DRM_START_STEP:?Set DRM_START_STEP}"
STOP_STEP="${DRM_STOP_STEP:?Set DRM_STOP_STEP}"
GLOBAL_BATCH_SIZE="${DRM_GLOBAL_BATCH_SIZE:-128}"
TOTAL_STEPS="${DRM_TOTAL_STEPS:-2000000}"
PROJECT_NAME="${WANDB_PROJECT:-arc2026-drm}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$RUN_ID}"

NVARC_DIR="${DRM_NVARC_POOL:-$REMOTE_BASE/data/drm_pool_nvarc_v2_all_seed42}"
MEGA_DIR="${DRM_MEGA_POOL:-$REMOTE_BASE/data/drm_pool_arc_mega_8m_seed1039}"
ARCGEN_DIR="${DRM_ARCGEN_POOL:-$REMOTE_BASE/data/drm_pool_arc_gen_v2_all_seed2036}"
DATA_PATHS_VALUE="${DRM_DATA_PATHS_OVERRIDE:-[$NVARC_DIR,$MEGA_DIR,$ARCGEN_DIR]}"
SAMPLING_WEIGHTS_VALUE="${DRM_DATA_SAMPLING_WEIGHTS_OVERRIDE:-[0.80,0.15,0.05]}"

if (( STOP_STEP <= START_STEP || STOP_STEP > TOTAL_STEPS )); then
  echo "invalid chunk bounds start=$START_STEP stop=$STOP_STEP total=$TOTAL_STEPS" >&2
  exit 2
fi
if [[ -z "${DRM_DATA_PATHS_OVERRIDE:-}" ]]; then
  for path in "$NVARC_DIR" "$MEGA_DIR" "$ARCGEN_DIR"; do
    if [[ ! -s "$path/mixture_manifest.json" ]]; then
      echo "missing completed source pool: $path" >&2
      exit 1
    fi
  done
elif [[ -n "${DRM_REQUIRED_DATA_PATH:-}" && ! -s "$DRM_REQUIRED_DATA_PATH/mixture_manifest.json" ]]; then
  echo "missing completed bootstrap corpus: $DRM_REQUIRED_DATA_PATH" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT/chunks" "$CHECKPOINT_DIR"
CHUNK_LOG="$RUN_ROOT/chunks/${START_STEP}_to_${STOP_STEP}.log"
exec > >(tee -a "$CHUNK_LOG") 2>&1

cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export WANDB_MODE=online
export WANDB_PROJECT="$PROJECT_NAME"
export WANDB_DIR="${WANDB_DIR:-$RUN_ROOT/wandb}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_ID}"
export WANDB_RESUME=allow
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-${DRM_LONG_GROUP_ID:-drm_w1280_c4_long_2week_20260721}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$REMOTE_BASE/cache/torchinductor_drm_w1280_c4_b${GLOBAL_BATCH_SIZE}}"
mkdir -p "$WANDB_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "WANDB_API_KEY is unavailable; refusing to start an offline long run" >&2
  exit 1
fi

LOAD_OVERRIDE=()
if (( START_STEP > 0 )); then
  LOAD_CHECKPOINT="${DRM_LOAD_CHECKPOINT:-$CHECKPOINT_DIR/step_$START_STEP}"
  if [[ ! -s "$LOAD_CHECKPOINT" ]]; then
    echo "missing resume checkpoint: $LOAD_CHECKPOINT" >&2
    exit 1
  fi
  LOAD_OVERRIDE+=("load_checkpoint=$LOAD_CHECKPOINT" "resume_checkpoint_state=true")
fi
SCHEDULE_OVERRIDE=()
if [[ -n "${DRM_EPOCHS_OVERRIDE:-}" ]]; then
  SCHEDULE_OVERRIDE+=("epochs=$DRM_EPOCHS_OVERRIDE")
fi
if [[ -n "${DRM_EVAL_INTERVAL_OVERRIDE:-}" ]]; then
  SCHEDULE_OVERRIDE+=("eval_interval=$DRM_EVAL_INTERVAL_OVERRIDE")
fi

echo "[$(date -Is)] long DRM pretraining chunk"
echo "run_id=$RUN_ID config=$CONFIG_NAME start=$START_STEP stop=$STOP_STEP total=$TOTAL_STEPS"
echo "batch=$GLOBAL_BATCH_SIZE data_paths=$DATA_PATHS_VALUE weights=$SAMPLING_WEIGHTS_VALUE wandb_mode=$WANDB_MODE"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader

"$PYTHON_BIN" -m torch.distributed.run --nproc-per-node 1 \
  --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
  pretrain.py --config-name "$CONFIG_NAME" \
  "data_paths=$DATA_PATHS_VALUE" \
  "data_sampling_weights=$SAMPLING_WEIGHTS_VALUE" \
  "data_seed_offset=$START_STEP" \
  "global_batch_size=$GLOBAL_BATCH_SIZE" \
  "max_steps=$TOTAL_STEPS" \
  "stop_after_steps=$STOP_STEP" \
  "checkpoint_interval_steps=25000" \
  "checkpoint_keep=80" \
  "run_name=$RUN_ID" \
  "project_name=$PROJECT_NAME" \
  "checkpoint_path=$CHECKPOINT_DIR" \
  "${SCHEDULE_OVERRIDE[@]}" \
  "${LOAD_OVERRIDE[@]}"

if [[ ! -s "$CHECKPOINT_DIR/step_$STOP_STEP" ]]; then
  echo "chunk ended without checkpoint step_$STOP_STEP" >&2
  exit 1
fi
echo "[$(date -Is)] chunk complete checkpoint=$CHECKPOINT_DIR/step_$STOP_STEP"
