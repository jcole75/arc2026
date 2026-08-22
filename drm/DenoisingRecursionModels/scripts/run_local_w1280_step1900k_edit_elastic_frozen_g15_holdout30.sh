#!/usr/bin/env bash
set -Eeuo pipefail

# Evaluate the durable 1.9M anchored elastic+edit continuation against the
# exact frozen cohort tensors used by the established W1280 controls.

RUNTIME="${DRM_RUNTIME_ROOT:-/media/jcole75/8T/arc2026-runtimes/drm_w1280_step1900k_edit_elastic_eval_20260821}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_second_epoch_edit_elastic_step1900k_20260821/step_1900000}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_second_epoch_edit_elastic_step1900k_frozen_g15x3500_lr6e5_cosine_holdout30_20260821}"
EXPECTED_SHA256="${DRM_EXPECTED_CHECKPOINT_SHA256:-38441815d539c05a293dde52092cf15b2f5abe7f5ab2cc676e60f03901fac823}"
EXPECTED_RM_SHA256="d721580dab6c355f1369c647112cb64e0c28a6d1e2d392a16ec192186882df78"
EXPECTED_LOSSES_SHA256="4ec7db93a440e7b21a8b1f35868dfeabb61e95451cb2f1c452cac23e331680b0"

test -x "$RUNTIME/scripts/run_local_w1280_step1800k_frozen_g15_holdout30.sh"
test -s "$SOURCE"
test "$(sha256sum "$SOURCE" | awk '{print $1}')" = "$EXPECTED_SHA256"
test "$(sha256sum "$RUNTIME/models/recursive_reasoning/rm.py" | awk '{print $1}')" = "$EXPECTED_RM_SHA256"
test "$(sha256sum "$RUNTIME/models/losses.py" | awk '{print $1}')" = "$EXPECTED_LOSSES_SHA256"
test -s "$RUNTIME/configs/cfg_full_ttt_airv_support_w1280_c4_elastic_edit_anchored_arc2_holdout30_eval.yaml"

export DRM_ROOT="$RUNTIME"
export DRM_SOURCE_CHECKPOINT="$SOURCE"
export DRM_EXPECTED_CHECKPOINT_SHA256="$EXPECTED_SHA256"
export DRM_RUN_ROOT="$RUN"
export DRM_CONFIG_NAME_OVERRIDE="cfg_full_ttt_airv_support_w1280_c4_elastic_edit_anchored_arc2_holdout30_eval"
# Pin the established W1280 TTT optimizer schedule explicitly.  The elastic+edit
# config inherits the flat-1e-4 diagnostic defaults, which are not the matched
# g15/3500 evaluation protocol and can destabilize late adaptation.
export DRM_HYDRA_OVERRIDES_OVERRIDE="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=0.1"
export DRM_LR_WARMUP_FRACTION_OVERRIDE="0.14285714285714285"
export DRM_TTT_DETERMINISTIC=true
export DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
export DRM_TTT_TOTAL_STEPS=7000
export DRM_TTT_BATCH_SIZE_OVERRIDE=12
export DRM_EVAL_BATCH_SIZE_OVERRIDE=32

exec "$RUNTIME/scripts/run_local_w1280_step1800k_frozen_g15_holdout30.sh"
