#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
BATCH_SIZE="${DRM_SMOKE_BATCH_SIZE:-8}"
STAMP="${DRM_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ID="drm_w1024_smoke_b${BATCH_SIZE}_${STAMP}"
DATASET_DIR="$REMOTE_BASE/data/drm_hf_80_15_5_smoke200_v3"
RUN_ROOT="$REMOTE_BASE/runs/$RUN_ID"
CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$RUN_ID"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$REMOTE_BASE/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export WANDB_MODE=offline
export WANDB_DIR="$RUN_ROOT/wandb"
if [[ "${DRM_SMOKE_COMPILE:-0}" == "1" ]]; then
  unset DISABLE_COMPILE
else
  export DISABLE_COMPILE=1
fi
mkdir -p "$WANDB_DIR"

"$PYTHON_BIN" -m dataset.build_hf_arc_mixture \
  --output-dir "$DATASET_DIR" \
  --total-families 200 \
  --seed 4242 \
  --shuffle-buffer 128

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
"$PYTHON_BIN" -m torch.distributed.run --nproc-per-node 1 --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:0 --nnodes=1 \
  pretrain.py --config-name cfg_pretrain_80_15_5 \
  "data_paths=[$DATASET_DIR]" \
  "global_batch_size=$BATCH_SIZE" \
  max_steps=1 epochs=2 checkpoint_interval_steps=1 checkpoint_keep=1 \
  "run_name=$RUN_ID" project_name=arc2026-drm-smoke \
  "checkpoint_path=$CHECKPOINT_DIR"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "SMOKE_OK batch=$BATCH_SIZE run=$RUN_ID"
