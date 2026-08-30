#!/usr/bin/env bash
set -euo pipefail

# ARC-2 holdout30 evaluation of the stopped LongT5-conditioned W1280 checkpoint
# and the latest durable W2048 full-mask checkpoint.  The first screen reuses
# the historical single clean 30-task cohort at 3,500 updates.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_ttt_scheduler_20260822}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_longt51800k_w2048fullmask_latest_g30s3500_holdout30_20260823}"
FROZEN_ARM="${DRM_FROZEN_ARM:-$BASE/runs/frozen_w1280_g30s3500_20260817}"
LONGT5_CHECKPOINT="${DRM_LONGT5_CHECKPOINT:-$BASE/checkpoints/drm_w1280_longt5_layerdo_full_edit_corrected_qwen4b_mix_pretrain_20260818/step_1800000}"
LONGT5_SHA256="${DRM_LONGT5_SHA256:-aabd11f936b9cdc4906968575e2e7765d5fe9df5d4a386ab6f84ca1ae949c4f9}"
LONGT5_MODEL="${DRM_LONGT5_MODEL:-$BASE/models/longt5_large_layerdo_gcs_20260816}"
W2048_CHECKPOINT_ROOT="${DRM_W2048_CHECKPOINT_ROOT:-$BASE/checkpoints/drm_w2048_full_mask_top2_selected_1600k_to3200k_lr4p5e6_to2e6_20260822}"
SCORER="$ROOT/scripts/score_holdout30_official.py"
RUNNER="$ROOT/kaggle_drm_runner.py"

test -x "$PY"
test -s "$SCORER"
test -s "$RUNNER"
test -s "$FROZEN_ARM/suite/challenges.json"
test -s "$FROZEN_ARM/suite/solutions.json"
test -d "$LONGT5_MODEL"
test -s "$LONGT5_CHECKPOINT"
test "$(sha256sum "$LONGT5_CHECKPOINT" | awk '{print $1}')" = "$LONGT5_SHA256"

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "evaluation chain already owns $RUN_ROOT"; exit 0; }
exec > >(tee -a "$RUN_ROOT/chain.log") 2>&1

checkpoint_step() {
  "$PY" - "$1" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
meta = json.loads((root / "latest_checkpoint.json").read_text())
name = meta["checkpoint"]
path = root / name
if not path.is_file() or path.stat().st_size < 1_000_000:
    raise SystemExit(f"invalid latest checkpoint: {path}")
print(path)
PY
}

prepare_frozen_data() {
  local run="$1"
  mkdir -p "$run/suite" "$run/output/cohorts"
  cp -f "$FROZEN_ARM/suite/challenges.json" "$run/suite/challenges.json"
  cp -f "$FROZEN_ARM/suite/solutions.json" "$run/suite/solutions.json"
  local cohort split source target
  local cohort_index
  for cohort_index in 0; do
    printf -v cohort '%04d' "$cohort_index"
    mkdir -p "$run/output/cohorts/cohort_${cohort}/data"
    for split in ttt airv; do
      source="$FROZEN_ARM/output/cohorts/cohort_${cohort}/data/$split"
      target="$run/output/cohorts/cohort_${cohort}/data/$split"
      test -d "$source"
      if test -L "$target"; then
        test "$(readlink -f "$target")" = "$(readlink -f "$source")"
      elif test -e "$target"; then
        echo "refusing non-symlink frozen-data target: $target" >&2
        exit 1
      else
        ln -s "$source" "$target"
      fi
    done
  done
}

run_eval() {
  local label="$1" checkpoint="$2" config="$3" overrides="$4"
  local run="$RUN_ROOT/$label"
  if test -f "$run/COMPLETE"; then
    echo "[$(date -Is)] already complete: $label"
    return
  fi
  prepare_frozen_data "$run"
  local checkpoint_sha
  checkpoint_sha="$(sha256sum "$checkpoint" | awk '{print $1}')"
  cat >"$run/protocol.json" <<JSON
{
  "label": "$label",
  "checkpoint": "$checkpoint",
  "checkpoint_sha256": "$checkpoint_sha",
  "frozen_source_arm": "$FROZEN_ARM",
  "group_size": 30,
  "steps_per_cohort": 3500,
  "total_updates": 3500,
  "optimizer": "adam_atan2",
  "lr": 0.00006,
  "lr_schedule": "cosine",
  "lr_min_ratio": 0.1,
  "warmup_steps": 500,
  "ttt_batch": 12,
  "ema": 0.999,
  "airv": 8,
  "seed": 20260817
}
JSON
  echo "[$(date -Is)] starting $label checkpoint=$checkpoint sha256=$checkpoint_sha"
  export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export DRM_CHECKPOINT_PATH="$checkpoint"
  export DRM_CHALLENGES_PATH="$run/suite/challenges.json"
  export DRM_SOLUTIONS_PATH="$run/suite/solutions.json"
  export DRM_OUTPUT_DIR="$run/output"
  export DRM_SUBMISSION_PATH="$run/submission.json"
  export DRM_SCORE_REPORT_PATH="$run/score_report.json"
  export DRM_CONFIG_NAME="$config"
  export DRM_HYDRA_OVERRIDES="$overrides"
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
  (cd "$ROOT" && "$PY" -u "$RUNNER") 2>&1 | tee -a "$run/run.log"
  "$PY" "$SCORER" \
    --submission "$run/submission.json" \
    --solutions "$run/suite/solutions.json" \
    --challenges "$run/suite/challenges.json" \
    --output "$run/official_score.json"
  touch "$run/COMPLETE"
  echo "[$(date -Is)] complete $label"
}

LONGT5_OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=0.1 +lr_schedule=cosine arch.support_codet5_model_path=$LONGT5_MODEL arch.support_codet5_max_length=3400 arch.support_codet5_prompt_format=legacy arch.support_codet5_truncation_side=left arch.support_codet5_sort_by_length=true arch.support_codet5_attention_backend=eager arch.support_codet5_encoder_layer_limit=0 arch.support_codet5_encoder_layer_indices=[] arch.support_codet5_encoder_microbatch_size=16"
W2048_OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=0.1 +lr_schedule=cosine"

run_eval \
  longt5_w1280_step1800000 \
  "$LONGT5_CHECKPOINT" \
  cfg_eval_support_w1280_edit_longt5_large_arc2_holdout30 \
  "$LONGT5_OVERRIDES"

# Select only after the first evaluation, so this is the newest durable W2048
# checkpoint available when its evaluation actually begins.
W2048_CHECKPOINT="$(checkpoint_step "$W2048_CHECKPOINT_ROOT")"
run_eval \
  "w2048_full_mask_$(basename "$W2048_CHECKPOINT")" \
  "$W2048_CHECKPOINT" \
  cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval \
  "$W2048_OVERRIDES"

touch "$RUN_ROOT/COMPLETE"
echo "[$(date -Is)] matched evaluation chain complete"
