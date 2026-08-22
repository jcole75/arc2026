#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
TOOL_DIR="${DRM_ADAPTIVE_TOOL_DIR:-$BASE/analysis_tools/adaptive_compute_20260810}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
DATA_RUN="${DRM_ADAPTIVE_DATA_RUN_ROOT:-$BASE/runs/drm_w2048_adaptive_compute_data_20260810}"
QUERY_ROOT="${DRM_ADAPTIVE_QUERY_ROOT:-$BASE/data/adaptive_depth_breadth_query_full220_seed20260810}"
SUPPORT_ROOT="${DRM_ADAPTIVE_SUPPORT_ROOT:-$BASE/data/adaptive_depth_breadth_support_full220_seed20260810}"
RUN_ROOT="${DRM_ADAPTIVE_RUN_ROOT:-$BASE/runs/drm_w2048_adaptive_depth_breadth_20260810}"
CHECKPOINT="$FULL_RUN/ttt/matched_control/step_6250"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
EVAL_BATCH="${DRM_ADAPTIVE_EVAL_BATCH:-192}"
EVAL_SEED="${DRM_ADAPTIVE_EVAL_SEED:-20260810}"

mkdir -p "$RUN_ROOT/evals/query" "$RUN_ROOT/evals/support" \
  "$RUN_ROOT/support_scores" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# This experiment is intentionally not another branch immediately after the
# conjoint checkpoint.  It consumes the already audited matched-control TTT
# endpoint only after the complete conjoint table exists.
test -f "$FULL_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE" || {
  echo "full conjoint evaluation is not complete" >&2
  exit 1
}
test -f "$DATA_RUN/ADAPTIVE_COMPUTE_DATA_COMPLETE" || {
  echo "adaptive-compute datasets are not complete" >&2
  exit 1
}
for path in "$CHECKPOINT" \
  "$TOOL_DIR/build_adaptive_support_scores.py" \
  "$TOOL_DIR/select_adaptive_drm_compute.py"; do
  test -s "$path" || { echo "missing adaptive-compute input: $path" >&2; exit 1; }
done

actions=("4:32:31" "8:16:15" "16:8:7" "32:4:3")

metrics_valid() {
  local metrics="$1" diagnostics="$2" steps="$3"
  test -s "$metrics" && test -s "$diagnostics" || return 1
  "$PY" - "$metrics" "$diagnostics" "$CHECKPOINT" "$steps" <<'PY_METRICS'
import json
import sys

metrics = json.load(open(sys.argv[1]))
diagnostics = json.load(open(sys.argv[2]))
assert metrics["checkpoint"] == sys.argv[3]
assert metrics["step"] == 6250
assert metrics["benchmark"]["diffusion_num_inference_steps"] == int(sys.argv[4])
assert diagnostics["pass_Ks"] == [1, 2, 4]
assert len(diagnostics["queries"]) in {272, 758}
PY_METRICS
}

evaluate_action() {
  local split="$1" steps="$2" views="$3" augmentations="$4" data="$5"
  local action="depth${steps}_views${views}"
  local out="$RUN_ROOT/evals/$split/$action"
  local metrics="$out/step_6250/metrics.json"
  local diagnostics="$out/step_6250/evaluators/ARC/candidate_diagnostics.json"
  if metrics_valid "$metrics" "$diagnostics" "$steps"; then
    echo "[$(date -Is)] reusing $split $action"
    return
  fi
  test "$((steps * views))" -eq 128
  test "$((augmentations + 1))" -eq "$views"
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step 6250 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps="$steps" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,4]"
  metrics_valid "$metrics" "$diagnostics" "$steps"
}

for spec in "${actions[@]}"; do
  IFS=: read -r steps views augmentations <<<"$spec"
  suffix="depth${steps}_views${views}_aug${augmentations}"
  query_data="$QUERY_ROOT/$suffix"
  support_data="$SUPPORT_ROOT/$suffix"
  evaluate_action query "$steps" "$views" "$augmentations" "$query_data"
  evaluate_action support "$steps" "$views" "$augmentations" "$support_data"
  action="depth${steps}_views${views}"
  evaluator="$RUN_ROOT/evals/support/$action/step_6250/evaluators/ARC"
  "$PY" "$TOOL_DIR/build_adaptive_support_scores.py" \
    --candidate-diagnostics "$evaluator/candidate_diagnostics.json" \
    --submission "$evaluator/submission.json" \
    --support-puzzles "$support_data/test_puzzles.json" \
    --selection-split support_reconstruction \
    --output "$RUN_ROOT/support_scores/$action.json"
done

"$PY" - "$RUN_ROOT" <<'PY_MANIFEST'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
actions = ((4, 32, 31), (8, 16, 15), (16, 8, 7), (32, 4, 3))
payload = {
    "format_version": 1,
    "contains_query_labels_for_selection": False,
    "actions": [],
}
for steps, views, augmentations in actions:
    name = f"depth{steps}_views{views}"
    payload["actions"].append(
        {
            "name": name,
            "denoising_steps": steps,
            "candidate_views": views,
            "offline_augmentations": augmentations,
            "model_calls_per_query": steps * views,
            "support_scores": str(root / "support_scores" / f"{name}.json"),
            "query_diagnostics": str(
                root
                / "evals"
                / "query"
                / name
                / "step_6250"
                / "evaluators"
                / "ARC"
                / "candidate_diagnostics.json"
            ),
        }
    )
temporary = root / "adaptive_manifest.json.tmp"
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(root / "adaptive_manifest.json")
PY_MANIFEST

# The selector loads all support scores and freezes/hash-binds every task's
# action before it opens any query candidate diagnostic.
"$PY" "$TOOL_DIR/select_adaptive_drm_compute.py" \
  --manifest "$RUN_ROOT/adaptive_manifest.json" \
  --output "$RUN_ROOT/adaptive_result.json"

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for metrics_path in sorted((root / "evals" / "query").glob("*/step_6250/metrics.json")):
    payload = json.loads(metrics_path.read_text())
    rows.append(
        {
            "action": metrics_path.parents[1].name,
            "checkpoint": payload["checkpoint"],
            "diffusion_num_inference_steps": payload["benchmark"][
                "diffusion_num_inference_steps"
            ],
            "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
            "metrics": {
                key: value
                for key, value in payload["metrics"].items()
                if key.startswith("ARC/")
            },
        }
    )
adaptive = json.loads((root / "adaptive_result.json").read_text())
checkpoints = {row["checkpoint"] for row in rows}
assert len(checkpoints) == 1, checkpoints
summary = {
    "format_version": 1,
    "status": "pass",
    "checkpoint": next(iter(checkpoints)),
    "selection_uses_query_labels": False,
    "model_calls_per_query": 128,
    "static_actions": rows,
    "adaptive": {
        "metrics": adaptive["metrics"],
        "action_counts": adaptive["selection"]["action_counts"],
        "choice_sha256": adaptive["selection"]["choice_sha256"],
    },
}
(root / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

test -s "$RUN_ROOT/summary.json"
touch "$RUN_ROOT/ADAPTIVE_DEPTH_BREADTH_COMPLETE"
echo "[$(date -Is)] adaptive equal-call depth/breadth evaluation complete"
