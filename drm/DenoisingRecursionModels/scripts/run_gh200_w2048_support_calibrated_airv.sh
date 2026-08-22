#!/usr/bin/env bash
set -euo pipefail

# Label-free support-reconstruction screen for AIRV view weighting.  This is
# queued after the serialized RL tail and does not claim true leave-one-out:
# ordinary TTT saw the support labels.  AIRV-64 is the matched-call control for
# one query plus one support probe per AIRV-32 view on holdout30.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_slim_rl_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
SLIM_RUN="${DRM_SLIM_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_slim_rl_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_support_calibrated_airv_20260809}"
CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
STEP=5000
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$SLIM_RUN/SLIM_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for serialized SLIM-RL completion"
  sleep 60
done

for path in "$CHECKPOINT" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug64/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q \
    tests/test_arc_candidate_diagnostics.py \
    tests/test_analyze_support_calibrated_airv.py
  "$PY" -m py_compile \
    evaluators/arc.py scripts/analyze_support_calibrated_airv.py
  bash -n scripts/run_gh200_w2048_support_calibrated_airv.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
source_checkpoint=$CHECKPOINT
source_ttt_step=$STEP
query_views=32
support_probe_policy=one deterministic support example per task/view
support_weight_cell_shape=0.25 + 0.75 * cell accuracy if shape exact else 0.25
support_weight_exact=0.25 + 0.75 * exact
matched_control=ordinary AIRV64
query_labels_used_for_ranking=false
deployment_status=screen_only_not_true_leave_one_out
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH
EOF

run_eval() {
  local split="$1" views="$2" output="$3"
  shift 3
  local metrics="$output/step_$STEP/metrics.json"
  if test -s "$metrics"; then return; fi
  mkdir -p "$output"
  env DISABLE_COMPILE=1 \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --split "$split" --checkpoint "$CHECKPOINT" --output-dir "$output" \
      --step "$STEP" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]" "$@"
  test -s "$metrics"
}

QUERY_OUT="$RUN_ROOT/query_airv32"
SUPPORT_OUT="$RUN_ROOT/support_probe_pool_airv32"
CONTROL_OUT="$RUN_ROOT/control_airv64"

run_eval test 32 "$QUERY_OUT" +evaluators.0.save_view_diagnostics=true
run_eval train 32 "$SUPPORT_OUT" \
  +evaluators.0.save_view_diagnostics=true \
  +evaluators.0.save_support_view_outcomes=true
run_eval test 64 "$CONTROL_OUT"

QUERY_STEP="$QUERY_OUT/step_$STEP/evaluators/ARC"
SUPPORT_STEP="$SUPPORT_OUT/step_$STEP/evaluators/ARC"
for path in "$QUERY_STEP/view_diagnostics.json" \
  "$QUERY_STEP/candidate_diagnostics.json" \
  "$SUPPORT_STEP/view_diagnostics.json"; do
  test -s "$path" || { echo "missing view artifact: $path" >&2; exit 1; }
done

"$PY" scripts/analyze_support_calibrated_airv.py \
  --query-views "$QUERY_STEP/view_diagnostics.json" \
  --support-views "$SUPPORT_STEP/view_diagnostics.json" \
  --candidate-diagnostics "$QUERY_STEP/candidate_diagnostics.json" \
  --output "$RUN_ROOT/support_calibrated_summary.json"

"$PY" - "$RUN_ROOT" "$CONTROL_OUT/step_$STEP/metrics.json" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
screen=json.loads((root/'support_calibrated_summary.json').read_text())
control=json.loads(Path(sys.argv[2]).read_text())['metrics']
screen['ordinary_airv64_control']={
    f'pass@{k}':control[f'ARC/arc2_holdout30/pass@{k}']
    for k in (1,2,5,10,64)
}
(root/'summary.json').write_text(json.dumps(screen,indent=2)+'\n')
print(json.dumps({
  'support_calibrated':screen['policies'],
  'ordinary_airv64_control':screen['ordinary_airv64_control'],
  'compute':screen['compute_accounting'],
},indent=2))
PY_SUMMARY

touch "$RUN_ROOT/SUPPORT_CALIBRATED_AIRV_COMPLETE"
echo "[$(date -Is)] support-calibrated AIRV screen complete"
