#!/usr/bin/env bash
set -euo pipefail

# IDDM-inspired inference-only forgetting screen. Lambda=1 is the historical
# fully forgetting random-remasking endpoint for this linear MASK schedule;
# lower values preserve progressively more of the current discrete state.
ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_iddm_20260810}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_matched_control_iddm_screen_20260810}"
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

for forgetting in 0.0 0.25 0.5 0.75 1.0; do
  tag="lambda_${forgetting//./p}"
  out="$RUN_ROOT/evals/$tag"
  metrics="$out/step_6250/metrics.json"
  if test ! -s "$metrics"; then
    mkdir -p "$out"
    echo "[$(date -Is)] IDDM screen lambda=$forgetting AIRV-8 full suites"
    env DISABLE_COMPILE=1 \
      TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$CHECKPOINT" --output-dir "$out" --step 6250 \
        global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" \
        "data_paths_test=[$DATA]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        arch.diffusion_inference_iddm=true \
        arch.diffusion_inference_iddm_lambda="$forgetting" \
        "evaluators.0.pass_Ks=[1,2,5,8]"
  fi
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
for path in sorted((root / "evals").glob("lambda_*/step_6250/metrics.json")):
    payload = json.loads(path.read_text())
    diagnostics = json.loads(
        (path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text()
    )
    assert payload["checkpoint"] == checkpoint
    assert payload["step"] == 6250
    assert diagnostics["pass_Ks"] == [1, 2, 5, 8]
    iddm = payload["benchmark"]["drm_iddm"]
    assert iddm["enabled"] is True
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
        "lambda": float(iddm["lambda"]),
        "metrics_path": str(path),
        "cell_accuracy": float(payload["metrics"]["all"]["accuracy"]),
    }
    for group in ("arc15_hard100", "arc2_full120"):
        row[group] = {
            f"pass@{cut}": float(payload["metrics"][f"ARC/{group}/pass@{cut}"])
            for cut in (1, 2, 5, 8)
        }
    rows.append(row)

assert {row["lambda"] for row in rows} == {0.0, 0.25, 0.5, 0.75, 1.0}
baseline = next(row for row in rows if row["lambda"] == 1.0)
for row in rows:
    row["delta_vs_lambda1"] = {
        group: {
            metric: value - baseline[group][metric]
            for metric, value in row[group].items()
        }
        for group in ("arc15_hard100", "arc2_full120")
    }

def rank(row):
    a = row["arc2_full120"]
    b = row["arc15_hard100"]
    return (
        a["pass@2"], b["pass@2"], a["pass@1"], b["pass@1"],
        a["pass@5"], b["pass@5"], a["pass@8"], b["pass@8"],
        row["cell_accuracy"],
    )

winner = max(rows, key=rank)
no_max_loss = (
    winner["arc15_hard100"]["pass@8"] >= baseline["arc15_hard100"]["pass@8"]
    and winner["arc2_full120"]["pass@8"] >= baseline["arc2_full120"]["pass@8"]
)
early_gain = (
    winner["arc15_hard100"]["pass@2"] > baseline["arc15_hard100"]["pass@2"]
    or winner["arc2_full120"]["pass@2"] > baseline["arc2_full120"]["pass@2"]
)
summary = {
    "format_version": 1,
    "status": "pass",
    "protocol": "IDDM-inspired hard-goal stay/absorbing-MASK-prior/flip",
    "checkpoint": checkpoint,
    "step": 6250,
    "airv_views": 8,
    "eval_seed": 20260808,
    "query_count": len(reference_queries),
    "equal_model_forward_count": True,
    "selection_uses_query_labels": True,
    "deployable_selection": False,
    "rows": sorted(rows, key=lambda row: row["lambda"]),
    "winner": winner,
    "gate": {
        "early_pass_improvement": early_gain,
        "no_pass8_coverage_loss": no_max_loss,
        "advance_winner_to_airv32": winner["lambda"] < 1.0 and early_gain and no_max_loss,
    },
}
(root / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

touch "$RUN_ROOT/IDDM_LAMBDA_SCREEN_COMPLETE"
echo "[$(date -Is)] IDDM lambda screen complete"
