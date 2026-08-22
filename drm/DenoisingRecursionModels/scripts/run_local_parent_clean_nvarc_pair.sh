#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_EXTERNAL_BASE:-/media/jcole75/8T}"
ROOT="${DRM_SOURCE_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
CLEAN_DATA="${DRM_CLEAN_ORIGINAL_DATA:-$BASE/arc2026-data/drm/nvarc_original_parent_clean_comparison_20260817}"
V2_RUN="${DRM_V2_SEED1_RUN:-$BASE/arc2026-runs/drm_w1280_codet5_nvarc_v2_trainseed1_20260817}"
CLEAN_RUN="${DRM_CLEAN_ORIGINAL_RUN:-$BASE/arc2026-runs/drm_w1280_codet5_original_parent_clean_trainseed1_20260817}"
EVAL_DATA="${DRM_PARENT_CLEAN_EVAL_DATA:-$BASE/arc2026-data/drm/arc2_holdout27_encoder_parent_clean_aug32_20260817}"
EVAL_SOURCE_ROOT="${DRM_EVAL_SOURCE_ROOT:-$BASE/arc2026-runs/drm_w1280_codet5_concept_forge_data_20260815_attempt3_b16x2/recovery_source_snapshot}"
CODET5="${DRM_CODET5_MODEL_PATH:-$BASE/root-model-archive/2026-08-08/home-jcole75/arc2026/model_pretrained/codet5_small_nvarc_augmented}"
LAUNCHER="$ROOT/scripts/run_local_nvarc_replication.sh"

while [[ ! -s "$CLEAN_DATA/experiment_dataset_manifest.json" ]]; do
  sleep 30
done

"$PY" - "$CLEAN_DATA/experiment_dataset_manifest.json" <<'PY'
import json
from pathlib import Path
import sys

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert manifest["status"] == "complete"
assert manifest["requested_support_pairs"] == 32768
assert manifest["arms"]["nvarc_original"]["support_pairs"] == 32768
assert manifest["lineage_filter"]["enabled"] is True
assert manifest["lineage_filter"]["excluded_rows"] > 0
assert manifest["holdout_audit"]["canonical_overlap_count"] == 0
PY

while [[ ! -s "$V2_RUN/COMPLETE" ]]; do
  if [[ -s "$V2_RUN/FAILED" ]]; then
    echo "v2 seed-1 control failed: $V2_RUN" >&2
    exit 1
  fi
  sleep 30
done

V2_CHECKPOINT="$V2_RUN/checkpoints/nvarc_v2/step_3500"
V2_CLEAN_RESULTS="$V2_RUN/results_parent_clean27/nvarc_v2"
V2_CLEAN_METRICS="$V2_CLEAN_RESULTS/step_3500/metrics.json"
if [[ ! -s "$V2_CLEAN_METRICS" ]]; then
  test -d "$EVAL_SOURCE_ROOT"
  test -s "$V2_CHECKPOINT"
  test -s "$CODET5/model.safetensors"
  test -s "$EVAL_DATA/test/dataset.json"
  (
    cd "$EVAL_SOURCE_ROOT"
    export PYTHONPATH="$EVAL_SOURCE_ROOT" DISABLE_COMPILE=1 USE_TF=0 TRANSFORMERS_NO_TF=1 WANDB_MODE=disabled
    export DRM_CODET5_MODEL_PATH="$CODET5"
    "$PY" -u evaluate_checkpoint.py \
      --config-name cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval \
      --checkpoint "$V2_CHECKPOINT" \
      --output-dir "$V2_CLEAN_RESULTS" \
      --step 3500 \
      global_batch_size=16 \
      "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" \
      eval_seed=20260817
  )
fi

"$PY" - "$V2_CLEAN_METRICS" "$EVAL_DATA" "$V2_RUN/parent_clean27_rescore.json" <<'PY'
import json
import os
from pathlib import Path
import sys

metrics_path, evaluation_root, output_path = map(Path, sys.argv[1:])
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
manifest = json.loads(
    (evaluation_root / "eval_suite_manifest.json").read_text(encoding="utf-8")
)
payload = {
    "format_version": 1,
    "status": "complete",
    "training_seed": 1,
    "evaluation_seed": 20260817,
    "evaluation_dataset": str(evaluation_root.resolve()),
    "evaluation_task_count": sum(
        int(row["tasks"]) for row in manifest["task_groups"].values()
    ),
    "cell_accuracy": metrics["all"]["accuracy"],
    "lm_loss": metrics["all"]["lm_loss"],
    **{
        f"pass_at_{k}": metrics[f"ARC/arc2_holdout30/pass@{k}"]
        for k in (1, 2, 5, 10, 32, 100, 300)
    },
    "metrics_path": str(metrics_path.resolve()),
}
temporary = output_path.with_name(output_path.name + f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output_path)
PY

env \
  DRM_EXPERIMENT_DATA="$CLEAN_DATA" \
  DRM_RUN_ROOT="$CLEAN_RUN" \
  DRM_REPLICATION_ARMS=nvarc_original \
  DRM_EXPERIMENT_SEED=20260817 \
  DRM_TRAINING_SEED=1 \
  DRM_EVAL_DATA="$EVAL_DATA" \
  bash "$LAUNCHER"
