#!/usr/bin/env bash
set -euo pipefail

# Compare recurrent call-level representation geometry on one identical,
# support-only full-suite batch. This is a label-informed diagnostic, not an
# ARC evaluator and not a model-selection source.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_recurrent_collapse_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FULL_EVAL_RUN="${DRM_FULL_EVAL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
CHECKPOINT_ROOT="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808"
SOURCE_ROOT="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5"
DATA="${DRM_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_recurrent_collapse_diagnostic_20260810}"
SEED="${DRM_SEED:-826101}"

mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$FULL_EVAL_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for the matched full-suite evaluator"
  sleep 60
done

for path in \
  "$SOURCE_ROOT/step_1600000" "$SOURCE_ROOT/all_config.yaml" \
  "$CHECKPOINT_ROOT/matched_control/step_1650000" \
  "$CHECKPOINT_ROOT/matched_control/all_config.yaml" \
  "$CHECKPOINT_ROOT/input_denoising_lite/step_1650000" \
  "$CHECKPOINT_ROOT/input_denoising_lite/all_config.yaml" \
  "$DATA/train/all__inputs.npy" "$DATA/train/all__labels.npy"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

run_arm() {
  local arm="$1" checkpoint="$2" config="$3"
  local output="$RUN_ROOT/$arm.json"
  if test -s "$output"; then
    echo "[$(date -Is)] reusing recurrent-collapse arm=$arm"
    return
  fi
  echo "[$(date -Is)] recurrent-collapse arm=$arm"
  "$PY" -u scripts/analyze_drm_recurrent_collapse.py \
    --source-config "$config" --checkpoint "$checkpoint" --data "$DATA" \
    --output "$output" --batch-size 2 --mask-ratios 1.0 0.5 0.1 \
    --max-rows 256 --max-features 512 --seed "$SEED"
}

run_arm source "$SOURCE_ROOT/step_1600000" "$SOURCE_ROOT/all_config.yaml"
run_arm matched_control "$CHECKPOINT_ROOT/matched_control/step_1650000" \
  "$CHECKPOINT_ROOT/matched_control/all_config.yaml"
run_arm conjoint_input_output "$CHECKPOINT_ROOT/input_denoising_lite/step_1650000" \
  "$CHECKPOINT_ROOT/input_denoising_lite/all_config.yaml"

if test -n "${DRM_RL_CHECKPOINT:-}"; then
  test -n "${DRM_RL_CONFIG:-}" || {
    echo "DRM_RL_CONFIG is required with DRM_RL_CHECKPOINT" >&2
    exit 1
  }
  test -s "$DRM_RL_CHECKPOINT" && test -s "$DRM_RL_CONFIG"
  run_arm promoted_rl "$DRM_RL_CHECKPOINT" "$DRM_RL_CONFIG"
fi

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
arms = {}
for path in sorted(root.glob("*.json")):
    payload = json.loads(path.read_text())
    if "states" not in payload:
        continue
    states = {}
    for state, report in payload["states"].items():
        calls = report["calls"]
        transitions = report["successive_transitions"]
        tail = transitions[-8:]
        states[state] = {
            "calls": len(calls),
            "minimum_effective_rank": min(row["effective_rank"] for row in calls),
            "final_effective_rank": calls[-1]["effective_rank"],
            "maximum_top1_energy_fraction": max(row["top1_energy_fraction"] for row in calls),
            "maximum_feature_rms_outlier_ratio": max(row["max_to_median_feature_rms"] for row in calls),
            "mean_tail_linear_cka": sum(row["linear_cka"] for row in tail) / len(tail),
            "mean_tail_relative_update_rms": sum(row["relative_update_rms"] for row in tail) / len(tail),
        }
    arms[path.stem] = {
        "checkpoint": payload["checkpoint"],
        "checkpoint_sha256": payload["checkpoint_sha256"],
        "states": states,
    }
summary = {
    "diagnostic": "matched DRM recurrent call-level representation geometry",
    "selection_status": "label-informed support-only diagnostic; not ARC evaluation",
    "query_labels_loaded": False,
    "seed": int(next(iter(json.loads(p.read_text())["seed"] for p in sorted(root.glob("*.json")) if "states" in json.loads(p.read_text())))),
    "arms": arms,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps({"arms": sorted(arms), "output": str(root / "summary.json")}, sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/RECURRENT_COLLAPSE_DIAGNOSTIC_COMPLETE"
echo "[$(date -Is)] recurrent-collapse diagnostic complete"
