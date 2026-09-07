#!/usr/bin/env bash
set -euo pipefail

experiment_base="${MDLARC_ID_BASE:-/lambda/nfs/east-3/arc2026-drm-mdlarc-id-20260902}"
repo="${MDLARC_ID_REPO:-$experiment_base/repo}"
dataset="${MDLARC_ID_DATASET:-$experiment_base/dataset}"
run="${MDLARC_ID_RUN:-$experiment_base/runs/w1280_id_b32_steps1700_gh200b}"
source_checkpoint="${MDLARC_ID_LOAD_CHECKPOINT:-$run/checkpoints/step_1614}"
python_bin="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"

test -f "$source_checkpoint"
cd "$repo"

export PYTHONPATH="$repo"
export DISABLE_COMPILE=1
export WANDB_MODE=disabled
export WANDB_DIR="$run/wandb"
export DRM_TRAIN_METRICS_JSONL="$run/train_metrics.jsonl"

date -Is > "$run/resume_started_at.txt"
set +e
/usr/bin/time -v "$python_bin" -u pretrain.py \
  --config-name cfg_pretrain_mdlarc_matched_id_w1280_c4_local3090 \
  "data_paths=[$dataset]" \
  project_name=mdlarc-matched-drm-id \
  run_name=w1280_id_b32_steps1700_gh200b \
  checkpoint_path="$run/checkpoints" \
  load_checkpoint="$source_checkpoint" \
  global_batch_size=32 \
  max_steps=1700 \
  epochs=11 \
  checkpoint_interval_steps=170 \
  2>&1 | tee -a "$run/train.log"
status=${PIPESTATUS[0]}
set -e

date -Is > "$run/resume_finished_at.txt"
printf '%s\n' "$status" > "$run/resume_exit_status.txt"
exit "$status"
