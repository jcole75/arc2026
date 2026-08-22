#!/usr/bin/env bash
set -euo pipefail

# Evaluate the 1.8M W1280 continuation against the exact materialized cohort
# tensors used by the 2026-08-17 g15_3500 winner.  Rebuilding from the same
# seed is not equivalent: the converter/runtime changed and produces different
# translated support views while retaining the same manifest-level metadata.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/w1280_second_epoch_lr6e6_to3e6_step1800000_20260820/step_1800000}"
FROZEN="${DRM_FROZEN_G15_ROOT:-/media/jcole75/8T/arc2026-runs/drm_w1280_holdout30_horizon_explore_20260817/g15_3500/output/cohorts}"
RUN="${DRM_RUN_ROOT:-/media/jcole75/8T/arc2026-runs/drm_w1280_second_epoch_lr6e6_step1800k_frozen_g15x3500_holdout30_20260820}"

EXPECTED_CHECKPOINT_SHA256="${DRM_EXPECTED_CHECKPOINT_SHA256:-c39af342c241a23947bb8fa5ab9226a6393d9dac226082692965cba11132c93b}"
EXPECTED_C0_TTT_SHA256="285180181fe52dd62d326aa47ffbb879034f1ff439fdfb687a65eb146c61abe8"
EXPECTED_C0_AIRV_SHA256="9eeb00e64ca2a6b34252eb3b14652a9f9228331e1298a735511adf9516fe6969"
EXPECTED_C1_TTT_SHA256="1b682552d2cb57893bbc16f151a70330ec09e3bfc24cc88b8b60e808ac43bad5"
EXPECTED_C1_AIRV_SHA256="2e7b1352905baf5c569982212a31b7c8e82bf3b26b8ec48ebfac176bb344b768"

tree_sha256() {
  local directory="$1"
  (
    cd "$directory"
    find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
  )
}

test -x "$ROOT/scripts/run_local_w1280_holdout30_group_size_pad_screen.sh"
test -s "$SOURCE"
test "$(sha256sum "$SOURCE" | awk '{print $1}')" = "$EXPECTED_CHECKPOINT_SHA256"

for cohort in 0000 0001; do
  for split in ttt airv; do
    test -s "$FROZEN/cohort_${cohort}/data/$split/submission_dataset_manifest.json"
  done
done
test "$(tree_sha256 "$FROZEN/cohort_0000/data/ttt")" = "$EXPECTED_C0_TTT_SHA256"
test "$(tree_sha256 "$FROZEN/cohort_0000/data/airv")" = "$EXPECTED_C0_AIRV_SHA256"
test "$(tree_sha256 "$FROZEN/cohort_0001/data/ttt")" = "$EXPECTED_C1_TTT_SHA256"
test "$(tree_sha256 "$FROZEN/cohort_0001/data/airv")" = "$EXPECTED_C1_AIRV_SHA256"

for cohort in 0000 0001; do
  data="$RUN/g15_3500/output/cohorts/cohort_${cohort}/data"
  mkdir -p "$data"
  for split in ttt airv; do
    target="$data/$split"
    source="$FROZEN/cohort_${cohort}/data/$split"
    if test -L "$target"; then
      test "$(readlink -f "$target")" = "$(readlink -f "$source")"
    elif test -e "$target"; then
      echo "refusing to replace existing non-symlink dataset: $target" >&2
      exit 1
    else
      ln -s "$source" "$target"
    fi
  done
done

echo "[$(date -Is)] frozen-data preflight passed"
echo "source=$SOURCE"
echo "checkpoint_sha256=$EXPECTED_CHECKPOINT_SHA256"
echo "frozen_data=$FROZEN"
echo "ttt_batch=12 (prior measured peak allocated 7.91 GiB; reserved 8.22 GiB)"
echo "eval_batch=32"

export DRM_ROOT="$ROOT"
export DRM_SOURCE_CHECKPOINT="$SOURCE"
export DRM_RUN_ROOT="$RUN"
export DRM_GROUP_ARMS="g15_3500:15:0"
export DRM_TTT_TOTAL_STEPS="${DRM_TTT_TOTAL_STEPS:-7000}"
export DRM_TTT_BATCH_SIZE_OVERRIDE="${DRM_TTT_BATCH_SIZE_OVERRIDE:-12}"
export DRM_EVAL_BATCH_SIZE_OVERRIDE="${DRM_EVAL_BATCH_SIZE_OVERRIDE:-32}"
export DRM_LR_WARMUP_FRACTION_OVERRIDE="${DRM_LR_WARMUP_FRACTION_OVERRIDE:-0.14285714285714285}"
export DRM_CONFIG_NAME_OVERRIDE="${DRM_CONFIG_NAME_OVERRIDE:-cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval}"
export DRM_HYDRA_OVERRIDES_OVERRIDE="${DRM_HYDRA_OVERRIDES_OVERRIDE:-augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2}"
export DRM_TTT_DETERMINISTIC="${DRM_TTT_DETERMINISTIC:-true}"
export DRM_TTT_DETERMINISTIC_SDPA_BACKEND="${DRM_TTT_DETERMINISTIC_SDPA_BACKEND:-flash}"

exec "$ROOT/scripts/run_local_w1280_holdout30_group_size_pad_screen.sh"
