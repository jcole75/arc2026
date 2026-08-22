#!/usr/bin/env bash
set -euo pipefail

# Deterministically evaluate the final durable checkpoint from the abandoned
# ordinary W2048 continuation. Reuse the frozen two-cohort tensors from the
# established g15 x 3500 contract so checkpoint quality is not confounded by
# rebuilding translated TTT/AIRV views.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w2048_standard_continuation_step2050k_20260820/step_2050000}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w2048_standard_continuation_step2050k_frozen_g15x3500_holdout30_20260820}"
EXPECTED_SHA256="${DRM_EXPECTED_CHECKPOINT_SHA256:-a76674c643700f7a1cca63aa79af9a3db18239c69ea59840d56eda762350c232}"

test -x "$ROOT/scripts/run_local_w1280_step1800k_frozen_g15_holdout30.sh"
test -s "$SOURCE"
test "$(sha256sum "$SOURCE" | awk '{print $1}')" = "$EXPECTED_SHA256"

export DRM_ROOT="$ROOT"
export DRM_SOURCE_CHECKPOINT="$SOURCE"
export DRM_EXPECTED_CHECKPOINT_SHA256="$EXPECTED_SHA256"
export DRM_RUN_ROOT="$RUN"
export DRM_CONFIG_NAME_OVERRIDE="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
export DRM_HYDRA_OVERRIDES_OVERRIDE="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2"
export DRM_TTT_DETERMINISTIC="true"
export DRM_TTT_DETERMINISTIC_SDPA_BACKEND="flash"
export DRM_TTT_TOTAL_STEPS="7000"
export DRM_TTT_BATCH_SIZE_OVERRIDE="12"
export DRM_EVAL_BATCH_SIZE_OVERRIDE="32"

exec "$ROOT/scripts/run_local_w1280_step1800k_frozen_g15_holdout30.sh"
