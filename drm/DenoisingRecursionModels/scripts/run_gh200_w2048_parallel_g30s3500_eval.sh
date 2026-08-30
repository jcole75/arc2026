#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_ttt_scheduler_20260822}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CHECKPOINT="${DRM_CHECKPOINT:-$BASE/checkpoints/drm_w2048_full_mask_top2_selected_1600k_to3200k_lr4p5e6_to2e6_20260822/step_1700000}"
CHECKPOINT_SHA="${DRM_CHECKPOINT_SHA:-4cffa39b1f9e2ec8898ff9ed53e0a84a7f9b071178c98dfb040f918065049aed}"
FROZEN="$BASE/runs/frozen_w1280_g30s3500_20260817"
CHAIN_ROOT="$BASE/runs/drm_longt51800k_w2048fullmask_latest_g30s3500_holdout30_20260823"
RUN="$CHAIN_ROOT/w2048_full_mask_step_1700000"
RUNNER="$ROOT/kaggle_drm_runner.py"
SCORER="$ROOT/scripts/score_holdout30_official.py"

test -x "$PY"
test -s "$CHECKPOINT"
test "$(sha256sum "$CHECKPOINT" | awk '{print $1}')" = "$CHECKPOINT_SHA"
test -s "$FROZEN/suite/challenges.json"
test -s "$FROZEN/suite/solutions.json"

mkdir -p "$RUN/suite" "$RUN/output/cohorts/cohort_0000/data"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "parallel W2048 evaluation already owns $RUN"; exit 0; }
exec > >(tee -a "$RUN/parallel_chain.log") 2>&1

if test -f "$RUN/COMPLETE"; then
  echo "[$(date -Is)] already complete"
  exit 0
fi

cp -f "$FROZEN/suite/challenges.json" "$RUN/suite/challenges.json"
cp -f "$FROZEN/suite/solutions.json" "$RUN/suite/solutions.json"
for split in ttt airv; do
  source="$FROZEN/output/cohorts/cohort_0000/data/$split"
  target="$RUN/output/cohorts/cohort_0000/data/$split"
  if test -L "$target"; then
    test "$(readlink -f "$target")" = "$(readlink -f "$source")"
  elif test -e "$target"; then
    echo "refusing non-symlink data target: $target" >&2
    exit 1
  else
    ln -s "$source" "$target"
  fi
done

cat >"$RUN/protocol.json" <<JSON
{
  "checkpoint": "$CHECKPOINT",
  "checkpoint_sha256": "$CHECKPOINT_SHA",
  "frozen_source": "$FROZEN",
  "group_size": 30,
  "steps": 3500,
  "optimizer": "adam_atan2",
  "lr": 0.00006,
  "lr_schedule": "cosine",
  "lr_min_ratio": 0.1,
  "warmup_steps": 500,
  "ttt_batch": 12,
  "ema": 0.999,
  "airv": 8,
  "eval_batch": 32,
  "seed": 20260817,
  "parallel_with_pretraining": true
}
JSON

export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DRM_CHECKPOINT_PATH="$CHECKPOINT"
export DRM_CHALLENGES_PATH="$RUN/suite/challenges.json"
export DRM_SOLUTIONS_PATH="$RUN/suite/solutions.json"
export DRM_OUTPUT_DIR="$RUN/output"
export DRM_SUBMISSION_PATH="$RUN/submission.json"
export DRM_SCORE_REPORT_PATH="$RUN/score_report.json"
export DRM_CONFIG_NAME=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
export DRM_HYDRA_OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=0.1 +lr_schedule=cosine"
export DRM_TASK_GROUP_SIZE=30 DRM_MAX_GROUP_SIZE=30 DRM_NUM_GPUS=1
export DRM_BALANCE_COHORT_COSTS=false DRM_PUBLIC_MAX_TASKS=0
export DRM_TTT_TASK_EPOCHS_PER_PARENT=3500 DRM_TTT_MAX_STEPS=3500
export DRM_TTT_BUDGET_MODE=per-cohort DRM_TTT_BATCH_SIZE=12
export DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0
export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=8 DRM_EVAL_BATCH_SIZE=32
export DRM_TTT_SNAPSHOT_EVERY=0 DRM_SEED=20260817 DRM_EVAL_SEED=20260817
export DRM_TTT_EMA_RATE=0.999 DRM_LR_WARMUP_FRACTION=0.14285714285714285
export DRM_OOM_RETRIES=3 DRM_COMPILE=false DRM_RESUME=true
export DRM_DEADLINE_SECONDS=0 DRM_DEADLINE_BUFFER_SECONDS=0
export DRM_PROGRESS_INTERVAL_SECONDS=60 DRM_TTT_DETERMINISTIC=true
export DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
unset KAGGLE_IS_COMPETITION_RERUN

echo "[$(date -Is)] starting parallel W2048 evaluation"
(cd "$ROOT" && "$PY" -u "$RUNNER") 2>&1 | tee -a "$RUN/run.log"
"$PY" "$SCORER" --submission "$RUN/submission.json" \
  --solutions "$RUN/suite/solutions.json" \
  --challenges "$RUN/suite/challenges.json" \
  --output "$RUN/official_score.json"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] complete"
