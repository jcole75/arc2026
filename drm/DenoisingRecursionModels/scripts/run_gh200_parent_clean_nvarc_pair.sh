#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
ROOT="${DRM_SOURCE_ROOT:-$BASE/repo_nvarc_clean_data_comparison_20260817}"
LAUNCHER="${DRM_REPLICATION_LAUNCHER:-$BASE/repo_codet5_policy_supplemental_20260817/scripts/run_local_nvarc_replication.sh}"
FINALS="${DRM_FINALS_RUN:-$BASE/runs/drm_w1280_codet5_compute_matched_finals_20260816}"
SOURCE_VARIANT="${DRM_SOURCE_VARIANT:-$BASE/runs/drm_w1280_codet5_clean_data_pair_inputs/source_variant/step_1600000}"
CODET5="${DRM_CODET5_MODEL_PATH:-$BASE/models/codet5_small_nvarc_augmented_20260815}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc2_holdout27_encoder_parent_clean_aug32_20260817}"
V2_DATA="${DRM_V2_DATA:-$BASE/data/nvarc_v2_comparison_20260817}"
CLEAN_DATA="${DRM_CLEAN_DATA:-$BASE/data/nvarc_original_parent_clean_comparison_20260817}"
V2_RUN="${DRM_V2_RUN:-$BASE/runs/drm_w1280_codet5_nvarc_v2_trainseed2_gh200_20260817}"
CLEAN_RUN="${DRM_CLEAN_RUN:-$BASE/runs/drm_w1280_codet5_original_parent_clean_trainseed2_gh200_20260817}"

while [[ ! -s "$FINALS/COMPLETE" ]]; do
  if [[ -s "$FINALS/FAILED" ]]; then
    echo "architecture finals failed: $FINALS" >&2
    exit 1
  fi
  sleep 30
done

"$PY" - "$V2_DATA/experiment_dataset_manifest.json" "$CLEAN_DATA/experiment_dataset_manifest.json" <<'PY'
import json
from pathlib import Path
import sys

v2 = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
clean = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert v2["status"] == clean["status"] == "complete"
assert v2["arms"]["nvarc_v2"]["support_pairs"] == 32768
assert clean["arms"]["nvarc_original"]["support_pairs"] == 32768
assert clean["lineage_filter"]["enabled"] is True
assert clean["lineage_filter"]["excluded_rows"] > 0
assert clean["holdout_audit"]["canonical_overlap_count"] == 0
PY

common=(
  DRM_EXTERNAL_BASE="$BASE"
  DRM_SOURCE_ROOT="$ROOT"
  DRM_PYTHON="$PY"
  DRM_SOURCE_VARIANT="$SOURCE_VARIANT"
  DRM_CODET5_MODEL_PATH="$CODET5"
  DRM_EVAL_DATA="$EVAL_DATA"
  DRM_EXPERIMENT_SEED=20260818
  DRM_TRAINING_SEED=2
)

env "${common[@]}" \
  DRM_EXPERIMENT_DATA="$V2_DATA" \
  DRM_RUN_ROOT="$V2_RUN" \
  DRM_REPLICATION_ARMS=nvarc_v2 \
  bash "$LAUNCHER"

env "${common[@]}" \
  DRM_EXPERIMENT_DATA="$CLEAN_DATA" \
  DRM_RUN_ROOT="$CLEAN_RUN" \
  DRM_REPLICATION_ARMS=nvarc_original \
  bash "$LAUNCHER"
