#!/usr/bin/env bash
set -euo pipefail

experiment_base="${MDLARC_ID_BASE:-/lambda/nfs/east-3/arc2026-drm-mdlarc-id-20260902}"
repo="${MDLARC_ID_REPO:-$experiment_base/repo}"
dataset="${MDLARC_ID_DATASET:-$experiment_base/dataset}"
run="${MDLARC_ID_RUN:-$experiment_base/runs/w1280_id_b32_steps1700_clean11_gh200b}"
python_bin="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"

mkdir -p "$run/checkpoints" "$run/wandb"
cd "$repo"

export PYTHONPATH="$repo"
export DISABLE_COMPILE=1
export WANDB_MODE=disabled
export WANDB_DIR="$run/wandb"
export DRM_TRAIN_METRICS_JSONL="$run/train_metrics.jsonl"

date -Is > "$run/started_at.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader > "$run/gpu.txt"

set +e
/usr/bin/time -v "$python_bin" -u pretrain.py \
  --config-name cfg_pretrain_mdlarc_matched_id_w1280_c4_local3090 \
  "data_paths=[$dataset]" \
  project_name=mdlarc-matched-drm-id \
  run_name=w1280_id_b32_steps1700_clean11_gh200b \
  checkpoint_path="$run/checkpoints" \
  global_batch_size=32 \
  max_steps=1700 \
  epochs=11 \
  checkpoint_interval_steps=170 \
  2>&1 | tee "$run/train.log"
status=${PIPESTATUS[0]}
set -e

date -Is > "$run/finished_at.txt"
printf '%s\n' "$status" > "$run/exit_status.txt"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader > "$run/gpu_after.txt"
exit "$status"
