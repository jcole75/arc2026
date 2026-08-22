#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
HARNESS="$ROOT/scripts/run_local_w2048_holdout30_group_size_screen.sh"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
BASE="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w1280_step1600k_holdout30_staged_all_20260812}"

test -s "$SOURCE"
mkdir -p "$BASE"
exec 9>"$BASE/staged_launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$BASE/staged_run.log") 2>&1

current="$SOURCE"
for stage in 1 2 3; do
  stage_root="$BASE/stage${stage}"
  if test -f "$stage_root/COMPLETE"; then
    current="$("$PY" - "$stage_root/all/output/run_report.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["cohorts"]["cohort_0000"]["adapted_checkpoint"])
PY
)"
    continue
  fi
  echo "[$(date -Is)] stage=$stage source=$current"
  DRM_SOURCE_CHECKPOINT="$current" \
  DRM_RUN_ROOT="$stage_root" \
  DRM_GROUP_SIZES=all \
  DRM_CONFIG_NAME_OVERRIDE=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval \
  DRM_TTT_BATCH_SIZE_OVERRIDE=12 \
  DRM_EVAL_BATCH_SIZE_OVERRIDE=32 \
  DRM_LR_WARMUP_FRACTION_OVERRIDE=0 \
  DRM_HYDRA_OVERRIDES_OVERRIDE='augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=1e-4 lr_min_ratio=1.0' \
    bash "$HARNESS"
  current="$("$PY" - "$stage_root/all/output/run_report.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["cohorts"]["cohort_0000"]["adapted_checkpoint"])
PY
)"
done

touch "$BASE/COMPLETE"
echo "[$(date -Is)] W1280 staged all-group replication complete"
