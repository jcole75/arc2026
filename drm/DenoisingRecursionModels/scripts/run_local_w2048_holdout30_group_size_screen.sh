#!/usr/bin/env bash
set -euo pipefail
ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
BASE="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w2048_holdout30_group_size_screen_20260811}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
DATA="${DRM_HOLDOUT30_ROOT:-/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test}"
CHALLENGES="$DATA/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS="$DATA/arc-agi-2_evaluation_holdout30_solutions.json"
TOTAL=3500
read -r -a GROUP_SIZES <<< "${DRM_GROUP_SIZES:-1 2 4 8 all}"
CONFIG_NAME="${DRM_CONFIG_NAME_OVERRIDE:-cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE_OVERRIDE:-12}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE_OVERRIDE:-32}"
HYDRA_OVERRIDES="${DRM_HYDRA_OVERRIDES_OVERRIDE:-augment_train=true augment_dihedral=true augment_color=true augment_translate=true}"
LR_WARMUP_FRACTION="${DRM_LR_WARMUP_FRACTION_OVERRIDE:-0.14285714285714285}"
test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE" && test -s "$CHALLENGES" && test -s "$SOLUTIONS"
mkdir -p "$BASE"
exec 9>"$BASE/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$BASE/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] waiting for local CUDA compute process"
  sleep 30
done
for group in "${GROUP_SIZES[@]}"; do
  if [[ "$group" == all ]]; then cohort_count=1; label=all; group_arg=all; else cohort_count=$(( (30 + group - 1) / group )); label="g$group"; group_arg="$group"; fi
  cap=$(( (TOTAL + cohort_count - 1) / cohort_count ))
  run="$BASE/$label"
  mkdir -p "$run"
  test -f "$run/COMPLETE" && continue
  echo "[$(date -Is)] starting $label cohorts=$cohort_count cap=$cap"
  export DRM_CHECKPOINT_PATH="$SOURCE" DRM_CHALLENGES_PATH="$CHALLENGES" DRM_SOLUTIONS_PATH="$SOLUTIONS"
  export DRM_OUTPUT_DIR="$run/output" DRM_SUBMISSION_PATH="$run/submission.json"
  export DRM_CONFIG_NAME="$CONFIG_NAME"
  export DRM_HYDRA_OVERRIDES="$HYDRA_OVERRIDES"
  export DRM_TASK_GROUP_SIZE="$group_arg" DRM_NUM_GPUS=1 DRM_BALANCE_COHORT_COSTS=true DRM_PUBLIC_MAX_TASKS=0
  export DRM_TTT_TASK_EPOCHS_PER_PARENT=3500 DRM_TTT_MAX_STEPS="$cap" DRM_TTT_BUDGET_MODE=per-cohort
  export DRM_TTT_BATCH_SIZE="$TTT_BATCH_SIZE" DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0 DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=8 DRM_EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
  export DRM_TTT_SNAPSHOT_EVERY=0 DRM_SEED=20260811 DRM_EVAL_SEED=20260811 DRM_TTT_EMA_RATE=0.999 DRM_LR_WARMUP_FRACTION="$LR_WARMUP_FRACTION"
  export DRM_OOM_RETRIES=3 DRM_COMPILE=false DRM_RESUME=true DRM_DEADLINE_SECONDS=43200 DRM_DEADLINE_BUFFER_SECONDS=600 DRM_PROGRESS_INTERVAL_SECONDS=60
  unset KAGGLE_IS_COMPETITION_RERUN
  "$PY" -u kaggle_drm_runner.py
  touch "$run/COMPLETE"
done
touch "$BASE/COMPLETE"
echo "[$(date -Is)] group-size screen complete"
