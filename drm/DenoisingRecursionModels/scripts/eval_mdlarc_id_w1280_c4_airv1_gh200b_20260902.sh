#!/usr/bin/env bash
set -euo pipefail

experiment_base="${MDLARC_ID_BASE:-/lambda/nfs/east-3/arc2026-drm-mdlarc-id-20260902}"
repo="${MDLARC_ID_REPO:-$experiment_base/repo}"
dataset="${MDLARC_ID_DATASET:-$experiment_base/dataset}"
run="${MDLARC_ID_RUN:-$experiment_base/runs/w1280_id_b32_steps1700_gh200b}"
checkpoint="${MDLARC_ID_CHECKPOINT:-$run/checkpoints/step_1700}"
output="${MDLARC_ID_EVAL_OUTPUT:-$experiment_base/evals/w1280_id_b32_steps1700_airv1_gh200b}"
python_bin="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"

test -f "$checkpoint"
mkdir -p "$output"
cd "$repo"

export PYTHONPATH="$repo"
export DISABLE_COMPILE=1
export WANDB_MODE=disabled

date -Is > "$output/started_at.txt"
set +e
/usr/bin/time -v "$python_bin" -u evaluate_checkpoint.py \
  --config-name cfg_eval_mdlarc_matched_id_w1280_c4_local3090 \
  --checkpoint "$checkpoint" \
  --output-dir "$output" \
  --step 1700 \
  global_batch_size=32 \
  "data_paths=[$dataset]" \
  "data_paths_test=[$dataset]" \
  2>&1 | tee "$output/eval.log"
status=${PIPESTATUS[0]}
set -e

date -Is > "$output/finished_at.txt"
printf '%s\n' "$status" > "$output/exit_status.txt"
exit "$status"
