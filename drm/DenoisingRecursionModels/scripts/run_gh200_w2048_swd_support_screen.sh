#!/usr/bin/env bash
set -euo pipefail

# Stability-Weighted Decoding (SWD) screen. Lambda is selected exclusively on
# official support-pair reconstructions, then frozen before any query result is
# opened. Every arm uses depth 16 x AIRV 8 = 128 model calls per output.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_swd_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_swd_support_screen_20260810}"
SUPPORT_DATA="$BASE/data/adaptive_depth_breadth_support_full220_seed20260810/depth16_views8_aug7"
QUERY_DATA="$BASE/data/adaptive_depth_breadth_query_full220_seed20260810/depth16_views8_aug7"
CHECKPOINT="$FULL_RUN/ttt/matched_control/step_6250"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
EVAL_BATCH="${DRM_SWD_EVAL_BATCH:-192}"
EVAL_SEED="${DRM_SWD_EVAL_SEED:-20260810}"

mkdir -p "$RUN_ROOT/evals/support" "$RUN_ROOT/evals/query" \
  "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -f "$FULL_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE" || {
  echo "full conjoint evaluation is not complete" >&2
  exit 1
}
for path in "$CHECKPOINT" "$SUPPORT_DATA/eval_suite_manifest.json" \
  "$QUERY_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing SWD input: $path" >&2; exit 1; }
done

metrics_valid() {
  local metrics="$1" split="$2" penalty="$3"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$CHECKPOINT" "$split" "$penalty" <<'PY_VALID'
import json
import sys

payload = json.load(open(sys.argv[1]))
assert payload["checkpoint"] == sys.argv[2]
assert payload["step"] == 6250
assert payload["benchmark"]["diffusion_num_inference_steps"] == 16
swd = payload["benchmark"]["drm_stability_weighted_decoding"]
assert swd["enabled"] is True
assert float(swd["penalty"]) == float(sys.argv[4])
assert payload["metrics"]["ARC/pass@1"] >= 0
if sys.argv[3] == "support":
    all_metrics = payload["metrics"]["all"]
    for name in (
        "swd_correct_commit_kl_sum",
        "swd_correct_commit_cell_count",
        "swd_incorrect_commit_kl_sum",
        "swd_incorrect_commit_cell_count",
    ):
        assert name in all_metrics, name
PY_VALID
}

evaluate_swd() {
  local split="$1" penalty="$2" data="$3"
  local tag="lambda${penalty//./p}"
  local out="$RUN_ROOT/evals/$split/$tag"
  local metrics="$out/step_6250/metrics.json"
  if metrics_valid "$metrics" "$split" "$penalty"; then
    echo "[$(date -Is)] reusing SWD split=$split lambda=$penalty"
    return
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] SWD split=$split lambda=$penalty depth=16 AIRV=8"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step 6250 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps=16 \
      arch.diffusion_inference_confidence_masking=false \
      arch.diffusion_inference_running_confidence_remasking=false \
      arch.diffusion_inference_stability_weighted_decoding=true \
      arch.diffusion_inference_stability_penalty="$penalty" \
      arch.diffusion_inference_iddm=false \
      "evaluators.0.pass_Ks=[1,2,4,8]"
  metrics_valid "$metrics" "$split" "$penalty"
}

for penalty in 0 1 2.5 5 10; do
  evaluate_swd support "$penalty" "$SUPPORT_DATA"
done

# Freeze the global lambda using support labels before reading query metrics.
"$PY" - "$RUN_ROOT" "$CHECKPOINT" <<'PY_SELECT'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint = sys.argv[2]
penalties = (0.0, 1.0, 2.5, 5.0, 10.0)
rows = []
for penalty in penalties:
    tag = f"lambda{format(penalty, 'g').replace('.', 'p')}"
    path = root / "evals" / "support" / tag / "step_6250" / "metrics.json"
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    all_metrics = metrics["all"]
    correct_count = float(all_metrics["swd_correct_commit_cell_count"])
    incorrect_count = float(all_metrics["swd_incorrect_commit_cell_count"])
    correct_kl = (
        float(all_metrics["swd_correct_commit_kl_sum"]) / correct_count
        if correct_count > 0 else None
    )
    incorrect_kl = (
        float(all_metrics["swd_incorrect_commit_kl_sum"]) / incorrect_count
        if incorrect_count > 0 else None
    )
    rows.append({
        "penalty": penalty,
        "metrics_path": str(path),
        "pass@1": float(metrics["ARC/pass@1"]),
        "pass@2": float(metrics["ARC/pass@2"]),
        "pass@4": float(metrics["ARC/pass@4"]),
        "pass@8": float(metrics["ARC/pass@8"]),
        "cell_accuracy": float(all_metrics["accuracy"]),
        "correct_commit_kl": correct_kl,
        "incorrect_commit_kl": incorrect_kl,
        "correct_commit_cells_per_output": correct_count,
        "incorrect_commit_cells_per_output": incorrect_count,
    })

baseline = rows[0]
positive = rows[1:]
# The user-designated priority is top-2. Pass@1, broader exact coverage, then
# dense cell accuracy break ties; this ordering is fixed before query access.
best = max(
    positive,
    key=lambda row: (
        row["pass@2"], row["pass@1"], row["pass@4"],
        row["pass@8"], row["cell_accuracy"], -row["penalty"],
    ),
)
separates = (
    best["correct_commit_kl"] is not None
    and best["incorrect_commit_kl"] is not None
    and best["correct_commit_kl"] < best["incorrect_commit_kl"]
)
no_coverage_loss = best["pass@8"] >= baseline["pass@8"]
early_gain = (
    best["pass@2"] > baseline["pass@2"]
    or best["pass@1"] > baseline["pass@1"]
)
advance = bool(separates and no_coverage_loss and early_gain)
selection = {
    "format_version": 1,
    "status": "pass",
    "checkpoint": checkpoint,
    "selection_split": "official_support_pair_reconstruction",
    "selection_uses_query_labels": False,
    "support_output_count": 758,
    "denoising_steps": 16,
    "candidate_views": 8,
    "model_calls_per_output": 128,
    "paper_default_penalty": 5.0,
    "rows": rows,
    "selected_penalty": best["penalty"],
    "gate": {
        "correct_commit_kl_below_incorrect": separates,
        "no_support_pass8_loss_vs_lambda0": no_coverage_loss,
        "support_pass1_or_pass2_gain_vs_lambda0": early_gain,
        "advance_to_query": advance,
    },
}
encoded = (json.dumps(selection, indent=2, sort_keys=True) + "\n").encode()
selection["pre_query_selection_sha256"] = hashlib.sha256(encoded).hexdigest()
temporary = root / "support_selection.json.tmp"
temporary.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
temporary.replace(root / "support_selection.json")
print(json.dumps(selection, indent=2, sort_keys=True))
PY_SELECT
touch "$RUN_ROOT/SUPPORT_SELECTION_FROZEN"

read -r advance selected_penalty < <(
  "$PY" - "$RUN_ROOT/support_selection.json" <<'PY_GATE'
import json, sys
x = json.load(open(sys.argv[1]))
print(str(bool(x["gate"]["advance_to_query"])).lower(), x["selected_penalty"])
PY_GATE
)
if test "$advance" = true; then
  evaluate_swd query "$selected_penalty" "$QUERY_DATA"
fi

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
selection = json.loads((root / "support_selection.json").read_text())
penalty = float(selection["selected_penalty"])
tag = "lambda" + format(penalty, "g").replace(".", "p")
query_path = root / "evals" / "query" / tag / "step_6250" / "metrics.json"
summary = {
    "format_version": 1,
    "status": "pass",
    "support_selection": selection,
    "query_evaluated": query_path.is_file(),
    "query_metrics_path": str(query_path) if query_path.is_file() else None,
}
if query_path.is_file():
    payload = json.loads(query_path.read_text())
    summary["query_metrics"] = payload["metrics"]
(root / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/SWD_SUPPORT_SCREEN_COMPLETE"
echo "[$(date -Is)] SWD support-calibrated screen complete"
