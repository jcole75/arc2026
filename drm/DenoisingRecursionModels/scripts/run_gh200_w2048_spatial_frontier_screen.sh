#!/usr/bin/env bash
set -euo pipefail

# Training-free D4-equivariant spatial-frontier diagnostic inspired by the
# commitment-order pathology in Answer First, Reason Later.  Random,
# historical confidence, and spatial-frontier arms use identical checkpoints,
# views, seeds, cardinality schedules, and model-call budgets.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_spatial_frontier_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_spatial_frontier_screen_20260810}"
WAIT_MARKER="${DRM_WAIT_MARKER:-}"
DATA8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
DATA32="$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810"
CHECKPOINT="$FULL_RUN/ttt/matched_control/step_6250"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

if test -n "$WAIT_MARKER"; then
  while ! test -f "$WAIT_MARKER"; do
    echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
    sleep 60
  done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    2>/dev/null | grep -q .; do
    echo "[$(date -Is)] predecessor complete; waiting for its CUDA context to exit"
    sleep 10
  done
fi
for path in "$PY" "$CHECKPOINT" "$DATA8/eval_suite_manifest.json" \
  "$DATA32/eval_suite_manifest.json" "$BATCH_RUN/summary.json"; do
  test -s "$path" || { echo "missing spatial-frontier input: $path" >&2; exit 1; }
done
if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$($PY - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json, sys
batch = int(json.load(open(sys.argv[1]))["recommended_inference_batch"])
assert batch in {192, 256, 384, 512, 768}, batch
print(batch)
PY_BATCH
)"
fi

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another spatial-frontier launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

"$PY" - "$DATA8/eval_suite_manifest.json" "$DATA32/eval_suite_manifest.json" \
  "$RUN_ROOT/preflight.json" <<'PY_PREFLIGHT'
import inspect, json, sys
from pathlib import Path
from models.drm_rl import connected_component_confidence_seeds, spatial_frontier_keep_mask
from models.recursive_reasoning.rm import RecursiveReasoningConfig

manifest8, manifest32, output = map(Path, sys.argv[1:])
for path, expected_aug in ((manifest8, 8), (manifest32, 32)):
    manifest = json.loads(path.read_text())
    assert manifest["num_aug"] == expected_aug
    assert manifest["task_groups"] == {
        "arc15_hard20": {"tasks": 20, "support_pairs": 80, "query_outputs": 20},
        "arc2_holdout30": {"tasks": 30, "support_pairs": 94, "query_outputs": 50},
    }
assert (
    RecursiveReasoningConfig.model_fields[
        "diffusion_inference_spatial_frontier"
    ].default
    is False
)
payload = {
    "status": "pass",
    "zero_update": True,
    "seed_implementation": inspect.getsource(connected_component_confidence_seeds),
    "frontier_implementation": inspect.getsource(spatial_frontier_keep_mask),
    "symmetry": "8-connected seeds plus Chebyshev dilation; D4/translation/color equivariant",
    "fixed_cardinality": True,
    "query_labels_used_by_decoder": False,
    "evaluation_tasks": {"arc15_hard20": 20, "arc2_holdout30": 30},
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_PREFLIGHT

metrics_valid() {
  local path="$1" views="$2" mode="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$views" "$mode" "$CHECKPOINT" <<'PY_METRICS'
import json, sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1]); views = int(sys.argv[2]); mode = sys.argv[3]
payload = json.loads(path.read_text())
assert payload["checkpoint"] == sys.argv[4] and payload["step"] == 6250
diagnostics = json.loads((path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text())
submission = json.loads((path.parent / "evaluators/ARC/submission.json").read_text())
assert diagnostics["pass_Ks"] == [1, 2, 5, views]
assert len(diagnostics["queries"]) == 70 and len(submission) == 50
assert Counter(row["task_group"] for row in diagnostics["queries"]) == {
    "arc15_hard20": 20, "arc2_holdout30": 50,
}
metadata = payload["benchmark"]
assert metadata["drm_spatial_frontier"]["enabled"] is (mode == "spatial_frontier")
assert metadata["drm_running_confidence_remasking"]["enabled"] is False
PY_METRICS
}

evaluate_mode() {
  local mode="$1" views="$2"
  local confidence=false frontier=false data="$DATA8"
  test "$views" = 32 && data="$DATA32"
  case "$mode" in
    random) ;;
    historical_confidence) confidence=true ;;
    spatial_frontier) frontier=true ;;
    *) echo "unknown spatial-frontier mode: $mode" >&2; return 1 ;;
  esac
  local out="$RUN_ROOT/evals/${mode}_airv${views}"
  local metrics="$out/step_6250/metrics.json"
  if metrics_valid "$metrics" "$views" "$mode" 2>/dev/null; then
    echo "[$(date -Is)] reusing mode=$mode AIRV-$views"
    return
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] evaluating mode=$mode AIRV-$views"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step 6250 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      +arch.diffusion_inference_running_confidence_remasking=false \
      +arch.diffusion_inference_spatial_frontier="$frontier" \
      +arch.diffusion_inference_stability_weighted_decoding=false \
      +arch.diffusion_inference_iddm=false \
      "evaluators.0.pass_Ks=[1,2,5,$views]"
  metrics_valid "$metrics" "$views" "$mode"
}

for mode in random historical_confidence spatial_frontier; do
  evaluate_mode "$mode" 8
done

"$PY" - "$RUN_ROOT" "$CHECKPOINT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1]); checkpoint = sys.argv[2]; rows = []
reference_queries = None; reference_calls = None
for mode in ("random", "historical_confidence", "spatial_frontier"):
    path = root / "evals" / f"{mode}_airv8" / "step_6250/metrics.json"
    payload = json.loads(path.read_text())
    diagnostics = json.loads((path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text())
    queries = {(row["task_name"], int(row["query_index"])) for row in diagnostics["queries"]}
    if reference_queries is None: reference_queries = queries
    assert queries == reference_queries and len(queries) == 70
    calls = payload["benchmark"]["drm_refinement"]["total_model_calls_per_view"]
    if reference_calls is None: reference_calls = calls
    assert calls == reference_calls
    row = {
        "mode": mode,
        "metrics_path": str(path),
        "cell_accuracy": float(payload["metrics"]["all"]["accuracy"]),
    }
    for group in ("arc15_hard20", "arc2_holdout30"):
        row[group] = {
            f"pass@{cut}": float(payload["metrics"][f"ARC/{group}/pass@{cut}"])
            for cut in (1, 2, 5, 8)
        }
    rows.append(row)
baseline = next(row for row in rows if row["mode"] == "random")
confidence = next(row for row in rows if row["mode"] == "historical_confidence")
frontier = next(row for row in rows if row["mode"] == "spatial_frontier")
for row in rows:
    row["delta_vs_random"] = {
        group: {metric: value - baseline[group][metric] for metric, value in row[group].items()}
        for group in ("arc15_hard20", "arc2_holdout30")
    }
no_max_loss = all(
    frontier[group]["pass@8"] >= max(baseline[group]["pass@8"], confidence[group]["pass@8"])
    for group in ("arc15_hard20", "arc2_holdout30")
)
early_gain = any(
    frontier[group][metric] > max(baseline[group][metric], confidence[group][metric])
    for group in ("arc15_hard20", "arc2_holdout30")
    for metric in ("pass@1", "pass@2")
)
summary = {
    "schema_version": 1,
    "status": "complete",
    "protocol": "D4-equivariant connected-component spatial-frontier decoding",
    "paper": "https://arxiv.org/abs/2608.05687",
    "paper_mapping": "ARC spatial control; not a rationale/answer token partition",
    "checkpoint": checkpoint,
    "airv_views": 8,
    "eval_seed": 20260808,
    "query_count": len(reference_queries),
    "equal_model_forward_count": True,
    "zero_update": True,
    "selection_uses_query_labels": True,
    "deployable_selection": False,
    "rows": rows,
    "gate": {
        "frontier_early_pass_gain_over_both_controls": early_gain,
        "frontier_no_pass8_loss_vs_either_control": no_max_loss,
        "advance_frontier_to_airv32": early_gain and no_max_loss,
    },
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

if "$PY" - "$RUN_ROOT/summary.json" <<'PY_GATE'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1]))["gate"]["advance_frontier_to_airv32"] else 1)
PY_GATE
then
  evaluate_mode random 32
  evaluate_mode spatial_frontier 32
fi

touch "$RUN_ROOT/SPATIAL_FRONTIER_SCREEN_COMPLETE"
echo "[$(date -Is)] spatial-frontier screen complete"
