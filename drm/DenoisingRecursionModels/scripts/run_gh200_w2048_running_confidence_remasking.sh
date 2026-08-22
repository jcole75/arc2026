#!/usr/bin/env bash
set -euo pipefail

# Training-free MDPO/RCR inference screen on the matched 100k-example TTT
# control. Every arm uses the same checkpoint, views, augmentations, seed, and
# number of model calls; only the reverse-process remasking rule changes.
ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_rcr_20260810}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_matched_control_rcr_screen_20260810}"
DATA="$BASE/data/arc15_hard100_arc2_full120_aug8_seed20260808"
CHECKPOINT="$FULL_RUN/ttt/matched_control/step_6250"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$FULL_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for complete matched full-suite baseline"
  sleep 60
done
for path in "$CHECKPOINT" "$DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

evaluate_mode() {
  local mode="$1"
  local views="$2"
  local confidence=false
  local running=false
  case "$mode" in
    random) ;;
    historical_confidence) confidence=true ;;
    running_confidence) running=true ;;
    *) echo "unknown mode: $mode" >&2; return 1 ;;
  esac
  local out="$RUN_ROOT/evals/${mode}_airv${views}"
  local metrics="$out/step_6250/metrics.json"
  if test -s "$metrics"; then
    return
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] remasking=$mode AIRV-$views full suites"
  env DISABLE_COMPILE=1 \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step 6250 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      arch.diffusion_inference_running_confidence_remasking="$running" \
      arch.diffusion_inference_iddm=false \
      "evaluators.0.pass_Ks=[1,2,5,$views]"
}

for mode in random historical_confidence running_confidence; do
  evaluate_mode "$mode" 8
done

"$PY" - "$RUN_ROOT" "$CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint = sys.argv[2]
rows = []
reference_queries = None
reference_calls = None
for mode in ("random", "historical_confidence", "running_confidence"):
    path = root / "evals" / f"{mode}_airv8" / "step_6250" / "metrics.json"
    payload = json.loads(path.read_text())
    diagnostics = json.loads(
        (path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text()
    )
    assert payload["checkpoint"] == checkpoint
    assert payload["step"] == 6250
    assert diagnostics["pass_Ks"] == [1, 2, 5, 8]
    rcr = payload["benchmark"]["drm_running_confidence_remasking"]
    assert bool(rcr["enabled"]) is (mode == "running_confidence")
    calls = payload["benchmark"]["drm_refinement"]["total_model_calls_per_view"]
    if reference_calls is None:
        reference_calls = calls
    assert calls == reference_calls
    queries = {
        (query["task_name"], int(query["query_index"]))
        for query in diagnostics["queries"]
    }
    if reference_queries is None:
        reference_queries = queries
    assert queries == reference_queries and len(queries) == 272
    row = {
        "mode": mode,
        "metrics_path": str(path),
        "cell_accuracy": float(payload["metrics"]["all"]["accuracy"]),
    }
    for group in ("arc15_hard100", "arc2_full120"):
        row[group] = {
            f"pass@{cut}": float(payload["metrics"][f"ARC/{group}/pass@{cut}"])
            for cut in (1, 2, 5, 8)
        }
    rows.append(row)

baseline = next(row for row in rows if row["mode"] == "random")
rcr = next(row for row in rows if row["mode"] == "running_confidence")
for row in rows:
    row["delta_vs_random"] = {
        group: {
            metric: value - baseline[group][metric]
            for metric, value in row[group].items()
        }
        for group in ("arc15_hard100", "arc2_full120")
    }

no_max_loss = all(
    rcr[group]["pass@8"] >= baseline[group]["pass@8"]
    for group in ("arc15_hard100", "arc2_full120")
)
early_gain = any(
    rcr[group][metric] > baseline[group][metric]
    for group in ("arc15_hard100", "arc2_full120")
    for metric in ("pass@1", "pass@2")
)
summary = {
    "format_version": 1,
    "status": "pass",
    "protocol": "MDPO-style running confidence remasking",
    "checkpoint": checkpoint,
    "step": 6250,
    "airv_views": 8,
    "eval_seed": 20260808,
    "query_count": len(reference_queries),
    "equal_model_forward_count": True,
    "selection_uses_query_labels": True,
    "deployable_selection": False,
    "rows": rows,
    "gate": {
        "rcr_early_pass_improvement_vs_random": early_gain,
        "rcr_no_pass8_coverage_loss_vs_random": no_max_loss,
        "advance_rcr_to_airv32": early_gain and no_max_loss,
    },
}
(root / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

if "$PY" - "$RUN_ROOT/summary.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1]))["gate"]["advance_rcr_to_airv32"] else 1)
PY
then
  evaluate_mode running_confidence 32
fi

touch "$RUN_ROOT/RCR_SCREEN_COMPLETE"
echo "[$(date -Is)] running-confidence remasking screen complete"
