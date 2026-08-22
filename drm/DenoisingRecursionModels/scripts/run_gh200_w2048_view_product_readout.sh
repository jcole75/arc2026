#!/usr/bin/env bash
set -euo pipefail

# Equal-forward-count cross-view product screen.  This reuses the exact
# post-TTT matched-control checkpoint, AIRV-32 dataset, and evaluation seed
# from the complete conjoint experiment.  Only the label-free readout changes.
ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_view_product_20260810}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_matched_control_view_product_20260810}"
DATA="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
CHECKPOINT="$FULL_RUN/ttt/matched_control/step_6250"
BASELINE="$FULL_RUN/evals/post_ttt/matched_control/airv32/step_6250"
OUTPUT="$RUN_ROOT/eval"
METRICS="$OUTPUT/step_6250/metrics.json"
EVALUATOR_DIR="$OUTPUT/step_6250/evaluators/ARC"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval

mkdir -p "$RUN_ROOT" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$FULL_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for complete matched full-suite baseline"
  sleep 60
done

for path in "$CHECKPOINT" "$BASELINE/metrics.json" \
  "$BASELINE/evaluators/ARC/candidate_diagnostics.json" \
  "$DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if test ! -s "$METRICS"; then
  mkdir -p "$OUTPUT"
  env DISABLE_COMPILE=1 \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$OUTPUT" --step 6250 \
      global_batch_size=192 "data_paths=[$DATA]" "data_paths_test=[$DATA]" \
      eval_seed=20260808 arch.diffusion_inference_confidence_masking=false \
      evaluators.0.candidate_ranking=view_product \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
fi

"$PY" - "$BASELINE" "$OUTPUT/step_6250" "$RUN_ROOT/summary.json" <<'PY'
import json
import sys
from pathlib import Path

baseline_root, product_root, output = map(Path, sys.argv[1:])
baseline = json.loads((baseline_root / "metrics.json").read_text())
product = json.loads((product_root / "metrics.json").read_text())
baseline_diag = json.loads(
    (baseline_root / "evaluators/ARC/candidate_diagnostics.json").read_text()
)
product_diag = json.loads(
    (product_root / "evaluators/ARC/candidate_diagnostics.json").read_text()
)

assert baseline["checkpoint"] == product["checkpoint"]
assert baseline["step"] == product["step"] == 6250
assert baseline["benchmark"]["diffusion_num_inference_steps"] == product["benchmark"]["diffusion_num_inference_steps"]
assert baseline["benchmark"]["drm_refinement"]["total_model_calls_per_view"] == product["benchmark"]["drm_refinement"]["total_model_calls_per_view"]
assert baseline_diag["pass_Ks"] == product_diag["pass_Ks"] == [1, 2, 5, 10, 32]
assert product_diag["candidate_ranking"] == "view_product"
readout = product_diag["view_product_readout"]
assert readout["enabled"] is True
assert readout["uses_query_labels"] is False
assert readout["additional_model_forwards"] == 0

baseline_keys = {
    (row["task_name"], row["query_index"]) for row in baseline_diag["queries"]
}
product_keys = {
    (row["task_name"], row["query_index"]) for row in product_diag["queries"]
}
assert baseline_keys == product_keys and len(product_keys) == 272
source_counts = {"view_product": 0, "independent_view": 0}
for query in product_diag["queries"]:
    for candidate in query["ranked_candidates"]:
        source_counts[candidate["candidate_source"]] += 1
assert source_counts["view_product"] > 0

groups = ("arc15_hard100", "arc2_full120")
cuts = (1, 2, 5, 10, 32)
rows = {}
no_max_coverage_loss = True
early_improvement = False
for group in groups:
    prefix = f"ARC/{group}/pass@"
    base_row = {str(k): float(baseline["metrics"][prefix + str(k)]) for k in cuts}
    product_row = {str(k): float(product["metrics"][prefix + str(k)]) for k in cuts}
    delta = {str(k): product_row[str(k)] - base_row[str(k)] for k in cuts}
    rows[group] = {"baseline": base_row, "view_product": product_row, "delta": delta}
    no_max_coverage_loss &= delta["32"] >= 0
    early_improvement |= delta["1"] > 0 or delta["2"] > 0

summary = {
    "format_version": 1,
    "status": "pass",
    "protocol": "shape-conditioned cross-view geometric product with independent AIRV fallback",
    "checkpoint": product["checkpoint"],
    "step": product["step"],
    "eval_seed": 20260808,
    "airv_views": 32,
    "query_count": len(product_keys),
    "uses_query_labels_for_readout": False,
    "equal_model_forward_count": True,
    "source_counts_in_saved_candidate_prefixes": source_counts,
    "rows": rows,
    "gate": {
        "early_pass_improvement": early_improvement,
        "no_pass32_coverage_loss": no_max_coverage_loss,
        "advance_to_ess_resampling": early_improvement and no_max_coverage_loss,
    },
}
output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

touch "$RUN_ROOT/VIEW_PRODUCT_READOUT_COMPLETE"
echo "[$(date -Is)] view-product readout screen complete"
