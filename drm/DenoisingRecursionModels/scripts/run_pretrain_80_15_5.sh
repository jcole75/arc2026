#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
DATASET_DIR="${DRM_DATASET_DIR:-$REMOTE_BASE/data/drm_hf_80_15_5_50k}"
TOTAL_FAMILIES="${DRM_TOTAL_FAMILIES:-50000}"
SHUFFLE_BUFFER="${DRM_SHUFFLE_BUFFER:-8192}"
SEED="${DRM_SEED:-42}"
STAMP="${DRM_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ID="${DRM_RUN_ID:-drm_w1024_nvarcv2_80_arcmega15_arcgen2_5_${STAMP}}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$RUN_ID}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$RUN_ID}"
GLOBAL_BATCH_SIZE="${DRM_GLOBAL_BATCH_SIZE:-32}"
MAX_STEPS="${DRM_MAX_STEPS:-100000}"
EPOCHS="${DRM_EPOCHS:-1000}"
CHECKPOINT_INTERVAL="${DRM_CHECKPOINT_INTERVAL:-5000}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_pretrain_80_15_5}"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR" "$(dirname "$DATASET_DIR")"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$REMOTE_BASE/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"
export WANDB_DIR="${WANDB_DIR:-$RUN_ROOT/wandb}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_ID}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" "$WANDB_DIR"

echo "[$(date -Is)] DRM 80/15/5 pretraining"
echo "run_id=$RUN_ID"
echo "dataset=$DATASET_DIR total_families=$TOTAL_FAMILIES seed=$SEED"
echo "config=$CONFIG_NAME batch=$GLOBAL_BATCH_SIZE max_steps=$MAX_STEPS epochs=$EPOCHS checkpoint_interval=$CHECKPOINT_INTERVAL"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader

"$PYTHON_BIN" -m dataset.build_hf_arc_mixture \
  --output-dir "$DATASET_DIR" \
  --total-families "$TOTAL_FAMILIES" \
  --seed "$SEED" \
  --shuffle-buffer "$SHUFFLE_BUFFER"

cp "$DATASET_DIR/mixture_manifest.json" "$RUN_ROOT/mixture_manifest.json"
cp "configs/$CONFIG_NAME.yaml" "$RUN_ROOT/launch_config.yaml"

LOAD_OVERRIDE=()
if [[ -n "${DRM_LOAD_CHECKPOINT:-}" ]]; then
  LOAD_OVERRIDE+=("load_checkpoint=$DRM_LOAD_CHECKPOINT")
fi

"$PYTHON_BIN" -m torch.distributed.run --nproc-per-node 1 --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:0 --nnodes=1 \
  pretrain.py --config-name "$CONFIG_NAME" \
  "data_paths=[$DATASET_DIR]" \
  "global_batch_size=$GLOBAL_BATCH_SIZE" \
  "max_steps=$MAX_STEPS" \
  "epochs=$EPOCHS" \
  "checkpoint_interval_steps=$CHECKPOINT_INTERVAL" \
  "seed=$SEED" \
  "run_name=$RUN_ID" \
  "project_name=$WANDB_PROJECT" \
  "checkpoint_path=$CHECKPOINT_DIR" \
  "${LOAD_OVERRIDE[@]}"

echo "[$(date -Is)] Training complete: $CHECKPOINT_DIR"
