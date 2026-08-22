#!/usr/bin/env bash
set -euo pipefail

# Compute-matched same-model draft/refine screen on the established width-2048
# post-TTT checkpoint. AIRV-8 screens both 17- and 33-call budgets: treatments
# spend one explicit completed-draft scoring pass before remasking; only a
# within-budget winner is promoted to AIRV-32 confirmation.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
CHECKPOINT="${DRM_CHECKPOINT:-$EXTERNAL/arc2026-runs/drm_w2048_step1600k_dynamic_eval_20260808/checkpoints/step_3500}"
CHECKPOINT_SHA256=0e525ffb02e41be911d99de06e0e241155d92f63d0e1a5ba1c5c0db5670775c2
SUITES_BASE="${DRM_SUITES_BASE:-$EXTERNAL/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
# CAPO is the sole direct successor of the tau/budget screen.  Waiting on its
# terminal marker prevents both launchers from observing the same idle-GPU
# instant and starting two width-2048 jobs concurrently.
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_capo_sequence_calibration_20260810/CAPO_SEQUENCE_CALIBRATION_DIAGNOSTIC_COMPLETE}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_draft_refine_screen_20260809}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH="${DRM_EVAL_BATCH:-128}"
EVAL_SEED=20260803

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
test -x "$PY" || { echo "missing Python environment: $PY" >&2; exit 1; }
test -s "$CHECKPOINT" || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
echo "$CHECKPOINT_SHA256  $CHECKPOINT" | sha256sum -c -
for a in 8 32; do
  test -s "$SUITES_BASE/aug$a/test_puzzles.json" || {
    echo "missing AIRV-$a suite: $SUITES_BASE/aug$a" >&2
    exit 1
  }
done

mkdir -p "$RUN" "$RUN/evals_airv8" "$RUN/evals_airv32" \
  "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another draft/refine launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized CAPO diagnostic"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA compute process present; waiting"
  sleep 30
done

evaluate_arm() {
  local views="$1" arm="$2" steps="$3" passes="$4" mode="$5"
  local sampling_temperature="${6:-0.1}"
  local suite="$SUITES_BASE/aug$views"
  local out="$RUN/evals_airv$views/$arm"
  local metrics="$out/step_3500/metrics.json"
  local pass_ks="[1,2,5,${views}]"
  if test "$views" -ge 10; then pass_ks="[1,2,5,10,${views}]"; fi
  if test -s "$metrics"; then
    echo "[$(date -Is)] reusing arm=$arm AIRV-$views"
    return
  fi
  local score_pass=false
  test "$passes" -eq 1 && score_pass=true
  echo "[$(date -Is)] evaluating arm=$arm AIRV-$views calls=$((steps * (1 + passes) + passes))"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step 3500 \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$suite]" "data_paths_test=[$suite]" \
      eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps="$steps" \
      +eval_drm_refinement_passes="$passes" \
      +eval_drm_refinement_initial_mask_fraction=0.25 \
      +eval_drm_refinement_mask_mode="$mode" \
      +eval_drm_refinement_score_pass="$score_pass" \
      +eval_drm_refinement_sampling_temperature="$sampling_temperature" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=$pass_ks"
  test -s "$metrics"
}

# Budget 17: ordinary-17 versus 8-call draft + score + 8-call refine.
evaluate_arm 8 ordinary17 17 0 random
evaluate_arm 8 draft8_refine8_random25 8 1 random
evaluate_arm 8 draft8_refine8_confidence25 8 1 confidence
evaluate_arm 8 draft8_refine8_stochastic_confidence25_tau005 \
  8 1 stochastic_confidence 0.05
evaluate_arm 8 draft8_refine8_stochastic_confidence25_tau020 \
  8 1 stochastic_confidence 0.20

# Budget 33: ordinary-33 versus 16-call draft + score + 16-call refine.
evaluate_arm 8 ordinary33 33 0 random
evaluate_arm 8 draft16_refine16_random25 16 1 random
evaluate_arm 8 draft16_refine16_confidence25 16 1 confidence
evaluate_arm 8 draft16_refine16_stochastic_confidence25_tau005 \
  16 1 stochastic_confidence 0.05
evaluate_arm 8 draft16_refine16_stochastic_confidence25_tau020 \
  16 1 stochastic_confidence 0.20

"$PY" - "$RUN" <<'PY_SELECT'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted((root / "evals_airv8").glob("*/step_3500/metrics.json")):
    payload = json.loads(path.read_text())
    arm = path.parents[1].name
    metrics = payload["metrics"]
    benchmark = payload["benchmark"]
    row = {
        "arm": arm,
        "checkpoint": payload["checkpoint"],
        "checkpoint_step": payload["step"],
        "airv": 8,
        "pass@1": metrics["ARC/pass@1"],
        "pass@2": metrics["ARC/pass@2"],
        "pass@5": metrics["ARC/pass@5"],
        "pass@8": metrics["ARC/pass@8"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "shape_accuracy": metrics["all"]["shape_accuracy"],
        "evaluation_seconds": benchmark["evaluation_seconds"],
        "refinement": benchmark["drm_refinement"],
    }
    rows.append(row)
by_arm = {row["arm"]: row for row in rows}
assert set(by_arm) == {
    "ordinary17", "draft8_refine8_random25",
    "draft8_refine8_confidence25",
    "draft8_refine8_stochastic_confidence25_tau005",
    "draft8_refine8_stochastic_confidence25_tau020", "ordinary33",
    "draft16_refine16_random25", "draft16_refine16_confidence25",
    "draft16_refine16_stochastic_confidence25_tau005",
    "draft16_refine16_stochastic_confidence25_tau020",
}

def rank(row):
    return (row["pass@2"], row["pass@1"], row["pass@5"],
            row["pass@8"], row["cell_accuracy"])

promoted = []
comparisons = {}
for budget, control, candidates in (
    (17, "ordinary17", (
        "draft8_refine8_random25", "draft8_refine8_confidence25",
        "draft8_refine8_stochastic_confidence25_tau005",
        "draft8_refine8_stochastic_confidence25_tau020",
    )),
    (33, "ordinary33", (
        "draft16_refine16_random25", "draft16_refine16_confidence25",
        "draft16_refine16_stochastic_confidence25_tau005",
        "draft16_refine16_stochastic_confidence25_tau020",
    )),
):
    winner = max(candidates, key=lambda name: rank(by_arm[name]))
    improved = rank(by_arm[winner]) > rank(by_arm[control])
    comparisons[str(budget)] = {
        "control": control,
        "best_refinement": winner,
        "control_rank": rank(by_arm[control]),
        "best_refinement_rank": rank(by_arm[winner]),
        "promote": improved,
    }
    if improved:
        promoted.append(winner)

summary = {
    "selection_is_label_informed_screening": True,
    "selection_order": ["pass@2", "pass@1", "pass@5", "pass@8", "cell_accuracy"],
    "rows": rows,
    "comparisons": comparisons,
    "promoted_to_airv32": promoted,
}
(root / "airv8_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SELECT

mapfile -t promoted < <("$PY" -c \
  'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["promoted_to_airv32"]))' \
  "$RUN/airv8_summary.json")
for arm in "${promoted[@]}"; do
  case "$arm" in
    draft8_refine8_random25) evaluate_arm 32 "$arm" 8 1 random ;;
    draft8_refine8_confidence25) evaluate_arm 32 "$arm" 8 1 confidence ;;
    draft8_refine8_stochastic_confidence25_tau005) \
      evaluate_arm 32 "$arm" 8 1 stochastic_confidence 0.05 ;;
    draft8_refine8_stochastic_confidence25_tau020) \
      evaluate_arm 32 "$arm" 8 1 stochastic_confidence 0.20 ;;
    draft16_refine16_random25) evaluate_arm 32 "$arm" 16 1 random ;;
    draft16_refine16_confidence25) evaluate_arm 32 "$arm" 16 1 confidence ;;
    draft16_refine16_stochastic_confidence25_tau005) \
      evaluate_arm 32 "$arm" 16 1 stochastic_confidence 0.05 ;;
    draft16_refine16_stochastic_confidence25_tau020) \
      evaluate_arm 32 "$arm" 16 1 stochastic_confidence 0.20 ;;
    *) echo "unexpected promoted arm: $arm" >&2; exit 1 ;;
  esac
done

# Confirm against the ordinary control at the same total call budget.
if printf '%s\n' "${promoted[@]}" | grep -Eq '^draft8_'; then
  evaluate_arm 32 ordinary17 17 0 random
fi
if printf '%s\n' "${promoted[@]}" | grep -Eq '^draft16_'; then
  evaluate_arm 32 ordinary33 33 0 random
fi

"$PY" - "$RUN" <<'PY_FINAL'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
screen = json.loads((root / "airv8_summary.json").read_text())
confirmation = {}
for path in sorted((root / "evals_airv32").glob("*/step_3500/metrics.json")):
    payload = json.loads(path.read_text())
    m = payload["metrics"]
    confirmation[path.parents[1].name] = {
        "pass@1": m["ARC/pass@1"], "pass@2": m["ARC/pass@2"],
        "pass@5": m["ARC/pass@5"], "pass@10": m["ARC/pass@10"],
        "pass@32": m["ARC/pass@32"],
        "cell_accuracy": m["all"]["accuracy"],
        "shape_accuracy": m["all"]["shape_accuracy"],
        "refinement": payload["benchmark"]["drm_refinement"],
    }
result = {"airv8_screen": screen, "airv32_confirmation": confirmation}
(root / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, indent=2, sort_keys=True))
PY_FINAL

touch "$RUN/DRAFT_REFINE_SCREEN_COMPLETE"
echo "[$(date -Is)] compute-matched draft/refine screen complete"
