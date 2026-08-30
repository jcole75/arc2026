#!/usr/bin/env bash
set -euo pipefail

# Transfer the two best W1280 holdout30 group schedules to the stopped
# LongT5-W1280 step-1.800M and pinned W2048 step-1.700M checkpoints.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_ttt_scheduler_20260822}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SCHEDULE_ROOT="$BASE/runs/drm_w1280_step1600k_g1_g3_schedule_frontier_20260822_v3_parallel"
LONGT5_CHECKPOINT="$BASE/checkpoints/drm_w1280_longt5_layerdo_full_edit_corrected_qwen4b_mix_pretrain_20260818/step_1800000"
LONGT5_SHA256="aabd11f936b9cdc4906968575e2e7765d5fe9df5d4a386ab6f84ca1ae949c4f9"
LONGT5_MODEL="$BASE/models/longt5_large_layerdo_gcs_20260816"
W2048_CHECKPOINT="$BASE/checkpoints/drm_w2048_full_mask_top2_selected_1600k_to3200k_lr4p5e6_to2e6_20260822/step_1700000"
W2048_SHA256="4cffa39b1f9e2ec8898ff9ed53e0a84a7f9b071178c98dfb040f918065049aed"
SCORER="$ROOT/scripts/score_holdout30_official.py"
RUNNER="$ROOT/kaggle_drm_runner.py"

test -x "$PY"
test -s "$RUNNER"
test -s "$SCORER"
test -d "$LONGT5_MODEL"
test -s "$LONGT5_CHECKPOINT"
test -s "$W2048_CHECKPOINT"
test "$(sha256sum "$LONGT5_CHECKPOINT" | awk '{print $1}')" = "$LONGT5_SHA256"
test "$(sha256sum "$W2048_CHECKPOINT" | awk '{print $1}')" = "$W2048_SHA256"

checkpoint_config() {
  case "$1" in
    longt5)
      MODEL_LABEL=longt5_w1280_step1800000
      CHECKPOINT="$LONGT5_CHECKPOINT"
      CONFIG=cfg_eval_support_w1280_edit_longt5_large_arc2_holdout30
      OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=1.0 +lr_schedule=constant arch.support_codet5_model_path=$LONGT5_MODEL arch.support_codet5_max_length=3400 arch.support_codet5_prompt_format=legacy arch.support_codet5_truncation_side=left arch.support_codet5_sort_by_length=true arch.support_codet5_attention_backend=eager arch.support_codet5_encoder_layer_limit=0 arch.support_codet5_encoder_layer_indices=[] arch.support_codet5_encoder_microbatch_size=16"
      ;;
    w2048)
      MODEL_LABEL=w2048_full_mask_step_1700000
      CHECKPOINT="$W2048_CHECKPOINT"
      CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
      OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=1.0 +lr_schedule=constant"
      ;;
    *) echo "unknown model: $1" >&2; return 2 ;;
  esac
}

arm_config() {
  case "$1" in
    g3s1750)
      GROUP_SIZE=3
      STEPS=1750
      FROZEN_ARM="$SCHEDULE_ROOT/g3_s1400_total14000_constant6e5_nowarm"
      RUN_ROOT="$BASE/runs/drm_longt51800k_w2048fullmask_latest_g3s1750_holdout30_20260823"
      ;;
    g1s800)
      GROUP_SIZE=1
      STEPS=800
      FROZEN_ARM="$SCHEDULE_ROOT/g1_s800_total24000_constant6e5_nowarm"
      RUN_ROOT="$BASE/runs/drm_longt51800k_w2048fullmask_step1700k_g1s800_holdout30_20260824"
      ;;
    *) echo "unknown arm: $1" >&2; return 2 ;;
  esac
  test -s "$FROZEN_ARM/suite/challenges.json"
  test -s "$FROZEN_ARM/suite/solutions.json"
}

prepare_frozen_data() {
  local run="$1" source cohort split target
  mkdir -p "$run/suite" "$run/output/cohorts"
  cp -f "$FROZEN_ARM/suite/challenges.json" "$run/suite/challenges.json"
  cp -f "$FROZEN_ARM/suite/solutions.json" "$run/suite/solutions.json"
  shopt -s nullglob
  local sources=("$FROZEN_ARM"/output/cohorts/cohort_*)
  test "${#sources[@]}" -eq "$((30 / GROUP_SIZE))"
  for source in "${sources[@]}"; do
    cohort="$(basename "$source")"
    mkdir -p "$run/output/cohorts/$cohort/data"
    for split in ttt airv; do
      source="$FROZEN_ARM/output/cohorts/$cohort/data/$split"
      target="$run/output/cohorts/$cohort/data/$split"
      test -d "$source"
      if test -L "$target"; then
        test "$(readlink -f "$target")" = "$(readlink -f "$source")"
      elif test -e "$target"; then
        echo "refusing non-symlink frozen-data target: $target" >&2
        return 1
      else
        ln -s "$source" "$target"
      fi
    done
  done
}

run_model() {
  local model="$1" run checkpoint_sha
  checkpoint_config "$model"
  run="$RUN_ROOT/$MODEL_LABEL"
  if test -f "$run/COMPLETE"; then
    echo "[$(date -Is)] already complete: $run"
    return
  fi
  prepare_frozen_data "$run"
  checkpoint_sha="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
  cat >"$run/protocol.json" <<JSON
{
  "label": "$MODEL_LABEL",
  "checkpoint": "$CHECKPOINT",
  "checkpoint_sha256": "$checkpoint_sha",
  "frozen_source_arm": "$FROZEN_ARM",
  "group_size": $GROUP_SIZE,
  "steps_per_cohort": $STEPS,
  "total_updates": $((30 / GROUP_SIZE * STEPS)),
  "optimizer": "adam_atan2",
  "lr": 0.00006,
  "lr_schedule": "constant",
  "warmup_fraction": 0.0,
  "ttt_batch": 12,
  "ema": 0.999,
  "airv": 8,
  "seed": 20260817
}
JSON

  export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export DRM_CHECKPOINT_PATH="$CHECKPOINT"
  export DRM_CHALLENGES_PATH="$run/suite/challenges.json"
  export DRM_SOLUTIONS_PATH="$run/suite/solutions.json"
  export DRM_OUTPUT_DIR="$run/output"
  export DRM_SUBMISSION_PATH="$run/submission.json"
  export DRM_SCORE_REPORT_PATH="$run/score_report.json"
  export DRM_CONFIG_NAME="$CONFIG" DRM_HYDRA_OVERRIDES="$OVERRIDES"
  export DRM_TASK_GROUP_SIZE="$GROUP_SIZE" DRM_MAX_GROUP_SIZE="$GROUP_SIZE" DRM_NUM_GPUS=1
  export DRM_BALANCE_COHORT_COSTS=false DRM_PUBLIC_MAX_TASKS=0
  # Grossly overprovision materialized epochs and let --max-steps define the
  # experiment. The runner's metadata-based `auto` estimator can overestimate
  # realized loader length on small/low-support cohorts, silently ending early.
  # 10k exceeds the measured requirement even for the smallest g1 cohort while
  # the hard max-step cap keeps actual optimization at STEPS.
  export DRM_TTT_TASK_EPOCHS_PER_PARENT=3500 DRM_TTT_MAX_STEPS="$STEPS"
  export DRM_TTT_ADAPT_EPOCHS=10000
  export DRM_TTT_BUDGET_MODE=per-cohort DRM_TTT_BATCH_SIZE=12
  export DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0
  export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=8 DRM_EVAL_BATCH_SIZE=32
  export DRM_TTT_SNAPSHOT_EVERY=0 DRM_SEED=20260817 DRM_EVAL_SEED=20260817
  export DRM_TTT_EMA_RATE=0.999 DRM_LR_WARMUP_FRACTION=0
  export DRM_OOM_RETRIES=3 DRM_COMPILE=false DRM_RESUME=true
  export DRM_DEADLINE_SECONDS=0 DRM_DEADLINE_BUFFER_SECONDS=0
  export DRM_PROGRESS_INTERVAL_SECONDS=60 DRM_TTT_DETERMINISTIC=true
  export DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
  unset KAGGLE_IS_COMPETITION_RERUN

  echo "[$(date -Is)] starting arm=$ARM model=$MODEL_LABEL"
  (cd "$ROOT" && "$PY" -u "$RUNNER") 2>&1 | tee -a "$run/run.log"
  "$PY" - "$run/output/run_report.json" "$STEPS" <<'PY'
import json
import pathlib
import sys

report_path = pathlib.Path(sys.argv[1])
expected = int(sys.argv[2])
report = json.loads(report_path.read_text())
mismatches = {}
for label, row in report["cohorts"].items():
    checkpoint = pathlib.Path(row.get("adapted_checkpoint", ""))
    observed = (
        row.get("effective_max_steps"),
        row.get("estimated_optimizer_steps"),
        checkpoint.name,
    )
    wanted = (expected, expected, f"step_{expected}")
    if observed != wanted or not checkpoint.is_file():
        mismatches[label] = {"observed": observed, "wanted": wanted}
if mismatches:
    raise SystemExit(f"exact-step validation failed: {mismatches}")
(report_path.parent.parent / "STEP_BUDGET_VALIDATED").write_text(
    f"optimizer_steps_per_cohort={expected}\n"
)
PY
  "$PY" "$SCORER" --submission "$run/submission.json" \
    --solutions "$run/suite/solutions.json" \
    --challenges "$run/suite/challenges.json" \
    --output "$run/official_score.json"
  touch "$run/COMPLETE"
}

for ARM in g3s1750 g1s800; do
  arm_config "$ARM"
  mkdir -p "$RUN_ROOT"
  exec 9>"$RUN_ROOT/launcher.lock"
  flock -n 9 || { echo "another launcher owns $RUN_ROOT" >&2; exit 1; }
  exec > >(tee -a "$RUN_ROOT/chain.log") 2>&1
  run_model longt5
  run_model w2048
  touch "$RUN_ROOT/COMPLETE"
  flock -u 9
done

echo "[$(date -Is)] best-group transfer queue complete"
