#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
CONTROL_SESSION="${DRM_CONTROL_SESSION:-w1280_1600k_deterministic_eval}"
CONTROL_RUN="${DRM_CONTROL_RUN:-$EXT/arc2026-runs/drm_w1280_step1600k_frozen_g15x3500_holdout30_deterministic_20260820}"
WRAPPER="$ROOT/scripts/run_local_w1280_step1800k_frozen_g15_holdout30.sh"
QUEUE_RUN="${DRM_QUEUE_RUN:-$EXT/arc2026-runs/drm_w1280_original_checkpoint_deterministic_eval_queue_20260820}"

W1280_1800="$EXT/arc2026-models/drm/w1280_second_epoch_lr6e6_to3e6_step1800000_20260820/step_1800000"
W1280_1800_SHA256=c39af342c241a23947bb8fa5ab9226a6393d9dac226082692965cba11132c93b
W1280_1800_RUN="$EXT/arc2026-runs/drm_w1280_step1800k_frozen_g15x3500_holdout30_deterministic_20260820"

LONGT5_DRM="$EXT/arc2026-models/drm/w1280_longt5_step1650000_20260820/step_1650000"
LONGT5_DRM_SHA256=defbf77c136e25d28f24f2e4691618a6bd0526e73d4c96144de349b0fe9e1a0b
LONGT5_MODEL="$EXT/arc2026-models/longt5_large_layerdo_gcs_20260816"
LONGT5_RUN="$EXT/arc2026-runs/drm_w1280_longt5_step1650k_frozen_g15x3500_holdout30_deterministic_20260820"

mkdir -p "$QUEUE_RUN"
exec 9>"$QUEUE_RUN/queue.lock"
flock -n 9 || exit 0
exec > >(tee -a "$QUEUE_RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date --iso-8601=seconds)" "$status" >"$QUEUE_RUN/FAILED"; exit "$status"' ERR

test -x "$WRAPPER"
test -s "$W1280_1800"
test -s "$LONGT5_DRM"
test -s "$LONGT5_MODEL/model.safetensors"

while tmux has-session -t "$CONTROL_SESSION" 2>/dev/null; do
  echo "[$(date --iso-8601=seconds)] waiting for deterministic 1.6M control"
  sleep 60
done
test -f "$CONTROL_RUN/COMPLETE"

echo "[$(date --iso-8601=seconds)] starting deterministic W1280 1.8M evaluation"
DRM_SOURCE_CHECKPOINT="$W1280_1800" \
DRM_EXPECTED_CHECKPOINT_SHA256="$W1280_1800_SHA256" \
DRM_RUN_ROOT="$W1280_1800_RUN" \
bash "$WRAPPER"
test -f "$W1280_1800_RUN/COMPLETE"

echo "[$(date --iso-8601=seconds)] starting deterministic LongT5+DRM 1.65M evaluation"
DRM_SOURCE_CHECKPOINT="$LONGT5_DRM" \
DRM_EXPECTED_CHECKPOINT_SHA256="$LONGT5_DRM_SHA256" \
DRM_RUN_ROOT="$LONGT5_RUN" \
DRM_CONFIG_NAME_OVERRIDE=cfg_eval_support_w1280_edit_longt5_large_arc2_holdout30 \
DRM_HYDRA_OVERRIDES_OVERRIDE="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 arch.support_codet5_model_path=$LONGT5_MODEL arch.support_codet5_encoder_microbatch_size=16" \
bash "$WRAPPER"
test -f "$LONGT5_RUN/COMPLETE"

touch "$QUEUE_RUN/COMPLETE"
rm -f "$QUEUE_RUN/FAILED"
trap - ERR
echo "[$(date --iso-8601=seconds)] original checkpoint evaluation queue complete"
