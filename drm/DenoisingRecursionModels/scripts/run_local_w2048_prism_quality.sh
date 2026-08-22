#!/usr/bin/env bash
set -euo pipefail

# Train a support-only PRISM cell-quality head on the frozen post-TTT W2048
# DRM, then combine it with NAVIRA's decoupled completed-draft score/remask/
# refine procedure.  Learned selectors must beat confidence-based selectors
# under identical forward-call budgets before AIRV-32 confirmation.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_step1600k_dynamic_eval_20260808/checkpoints}"
CHECKPOINT="${DRM_CHECKPOINT:-$SOURCE_ROOT/step_3500}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$SOURCE_ROOT/all_config.yaml}"
CHECKPOINT_SHA256=0e525ffb02e41be911d99de06e0e241155d92f63d0e1a5ba1c5c0db5670775c2
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
SUITES_BASE="${DRM_SUITES_BASE:-$EXTERNAL/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
DRAFT_RUN="${DRM_DRAFT_RUN:-$EXTERNAL/arc2026-runs/drm_w2048_draft_refine_screen_20260809}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_xflow_policy_grpo_20260809/XFLOW_POLICY_SCREEN_COMPLETE}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_prism_quality_20260809}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH="${DRM_EVAL_BATCH:-128}"
EVAL_SEED=20260803

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
test -x "$PY" || { echo "missing Python environment: $PY" >&2; exit 1; }
test -s "$CHECKPOINT" || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
test -s "$SOURCE_CONFIG" || { echo "missing source config: $SOURCE_CONFIG" >&2; exit 1; }
echo "$CHECKPOINT_SHA256  $CHECKPOINT" | sha256sum -c -
test -s "$TRAIN_DATA/train/all__inputs.npy" || { echo "missing aug0 training data" >&2; exit 1; }
for views in 8 32; do
  test -s "$SUITES_BASE/aug$views/test_puzzles.json" || {
    echo "missing AIRV-$views suite" >&2
    exit 1
  }
done

mkdir -p "$RUN/train" "$RUN/evals/airv8" "$RUN/evals/airv32" \
  "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another PRISM launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export HF_HOME="$EXTERNAL/arc2026-cache/huggingface"
export TORCH_HOME="$EXTERNAL/arc2026-cache/torch"
export TMPDIR="$EXTERNAL/arc2026-cache/tmp"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TMPDIR"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized local DRM experiments"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA compute process present; waiting"
  sleep 30
done

if ! test -f "$RUN/train/PRISM_QUALITY_TRAINING_COMPLETE"; then
  "$PY" -u scripts/train_drm_prism_quality.py \
    --source-config "$SOURCE_CONFIG" \
    --load-checkpoint "$CHECKPOINT" \
    --expected-checkpoint-sha256 "$CHECKPOINT_SHA256" \
    --data-path "$TRAIN_DATA" \
    --output-dir "$RUN/train" \
    --steps 200 \
    --prompt-batch-size 2 \
    --unmasked-tokens 4 \
    --target-variants 8 \
    --state-distribution completed_draft \
    --nucleus-probability 0.9 \
    --learning-rate 3e-4 \
    --holdout-fraction 0.20 \
    --calibration-prompts 32 \
    --checkpoint-interval 25 \
    --seed 826091 \
    --wandb-project ARC-2026-DRM-RL \
    --run-name drm_w2048_prism_quality_completed_draft_k4_ny8 \
    --wandb-mode online
fi

if ! test -f "$RUN/train/PRISM_QUALITY_GATE_PASSED"; then
  echo "[$(date -Is)] learned quality failed held-out support calibration gate"
  touch "$RUN/PRISM_DECODING_SKIPPED" "$RUN/PRISM_SCREEN_COMPLETE"
  exit 0
fi

read -r QUALITY_STEP QUALITY_CHECKPOINT <<<"$("$PY" - "$RUN/train/summary.json" <<'PY_WINNER'
import json, sys
x = json.load(open(sys.argv[1]))["winner"]
print(x["step"], x["checkpoint"])
PY_WINNER
)"
test -s "$QUALITY_CHECKPOINT"

evaluate_one() {
  local views="$1" arm="$2" steps="$3" passes="$4" mode="$5"
  local temperature="${6:-0.1}" quality_checkpoint="${7:-}"
  local suite="$SUITES_BASE/aug$views"
  local out="$RUN/evals/airv$views/$arm"
  local metrics="$out/step_$QUALITY_STEP/metrics.json"
  local pass_ks="[1,2,5,$views]"
  if test "$views" -ge 10; then pass_ks="[1,2,5,10,$views]"; fi
  if test -s "$metrics"; then return; fi
  local score_pass=false
  test "$passes" -eq 1 && score_pass=true
  local quality_args=()
  if test -n "$quality_checkpoint"; then
    quality_args=(--prism-quality-head-checkpoint "$quality_checkpoint")
  fi
  echo "[$(date -Is)] evaluating arm=$arm AIRV-$views calls=$((steps * (1 + passes) + passes))"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" "${quality_args[@]}" \
      --output-dir "$out" --step "$QUALITY_STEP" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$suite]" "data_paths_test=[$suite]" \
      eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps="$steps" \
      +eval_drm_refinement_passes="$passes" \
      +eval_drm_refinement_initial_mask_fraction=0.25 \
      +eval_drm_refinement_mask_mode="$mode" \
      +eval_drm_refinement_score_pass="$score_pass" \
      +eval_drm_refinement_sampling_temperature="$temperature" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=$pass_ks"
  test -s "$metrics"
}

# Only learned arms are new at AIRV-8; causal controls come from the completed
# compute-matched NAVIRA screen that this launcher is serialized after.
evaluate_one 8 prism8_refine8 8 1 prism_quality 0.1 "$QUALITY_CHECKPOINT"
evaluate_one 8 stochastic_prism8_refine8_tau005 \
  8 1 stochastic_prism_quality 0.05 "$QUALITY_CHECKPOINT"
evaluate_one 8 stochastic_prism8_refine8_tau020 \
  8 1 stochastic_prism_quality 0.20 "$QUALITY_CHECKPOINT"
evaluate_one 8 prism16_refine16 16 1 prism_quality 0.1 "$QUALITY_CHECKPOINT"
evaluate_one 8 stochastic_prism16_refine16_tau005 \
  16 1 stochastic_prism_quality 0.05 "$QUALITY_CHECKPOINT"
evaluate_one 8 stochastic_prism16_refine16_tau020 \
  16 1 stochastic_prism_quality 0.20 "$QUALITY_CHECKPOINT"

"$PY" - "$RUN" "$DRAFT_RUN" "$QUALITY_STEP" <<'PY_SELECT'
import json
import sys
from pathlib import Path

root, draft = map(Path, sys.argv[1:3])
quality_step = int(sys.argv[3])

def metrics_row(path, arm, budget, source):
    x = json.loads(path.read_text()); m = x["metrics"]
    return {
        "arm": arm, "budget": budget, "source": source,
        **{f"pass@{k}": float(m[f"ARC/pass@{k}"]) for k in (1, 2, 5, 8)},
        "cell_accuracy": float(m["all"]["accuracy"]),
        "shape_accuracy": float(m["all"]["shape_accuracy"]),
        "metrics_path": str(path),
    }

learned = []
for path in sorted((root / "evals/airv8").glob(f"*/step_{quality_step}/metrics.json")):
    arm = path.parents[1].name
    budget = 17 if "8_refine8" in arm else 33
    learned.append(metrics_row(path, arm, budget, "learned_prism"))

controls_by_budget = {
    17: ["ordinary17", "draft8_refine8_random25", "draft8_refine8_confidence25",
         "draft8_refine8_stochastic_confidence25_tau005",
         "draft8_refine8_stochastic_confidence25_tau020"],
    33: ["ordinary33", "draft16_refine16_random25", "draft16_refine16_confidence25",
         "draft16_refine16_stochastic_confidence25_tau005",
         "draft16_refine16_stochastic_confidence25_tau020"],
}
controls = []
for budget, names in controls_by_budget.items():
    for arm in names:
        path = draft / "evals_airv8" / arm / "step_3500" / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        controls.append(metrics_row(path, arm, budget, "navira_control"))

def rank(row):
    return tuple(row[key] for key in ("pass@2", "pass@1", "pass@5", "pass@8", "cell_accuracy"))

comparisons = {}
promoted = []
for budget in (17, 33):
    candidate = max((row for row in learned if row["budget"] == budget), key=rank)
    control = max((row for row in controls if row["budget"] == budget), key=rank)
    passed = rank(candidate) > rank(control)
    comparisons[str(budget)] = {
        "best_learned": candidate,
        "best_compute_matched_control": control,
        "promote": passed,
    }
    if passed:
        promoted.append(candidate)

winner = max(promoted, key=rank) if promoted else None
summary = {
    "quality_step": quality_step,
    "selection_is_label_informed": True,
    "selection_order": ["pass@2", "pass@1", "pass@5", "pass@8", "cell_accuracy"],
    "learned_rows": learned,
    "control_rows": controls,
    "comparisons": comparisons,
    "winner_promoted_to_airv32": winner,
}
(root / "airv8_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SELECT

if ! "$PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["winner_promoted_to_airv32"]' "$RUN/airv8_summary.json"; then
  touch "$RUN/PRISM_DECODING_REJECTED" "$RUN/PRISM_SCREEN_COMPLETE"
  echo "[$(date -Is)] learned quality did not beat compute-matched confidence controls"
  exit 0
fi

read -r WINNER_ARM WINNER_BUDGET <<<"$("$PY" - "$RUN/airv8_summary.json" <<'PY_PROMOTED'
import json, sys
w = json.load(open(sys.argv[1]))["winner_promoted_to_airv32"]
print(w["arm"], w["budget"])
PY_PROMOTED
)"

if test "$WINNER_BUDGET" -eq 17; then
  STEPS=8
  evaluate_one 32 ordinary17 17 0 random
  evaluate_one 32 draft8_refine8_random25 8 1 random
  evaluate_one 32 draft8_refine8_confidence25 8 1 confidence
  evaluate_one 32 draft8_refine8_stochastic_confidence25_tau005 8 1 stochastic_confidence 0.05
  evaluate_one 32 draft8_refine8_stochastic_confidence25_tau020 8 1 stochastic_confidence 0.20
else
  STEPS=16
  evaluate_one 32 ordinary33 33 0 random
  evaluate_one 32 draft16_refine16_random25 16 1 random
  evaluate_one 32 draft16_refine16_confidence25 16 1 confidence
  evaluate_one 32 draft16_refine16_stochastic_confidence25_tau005 16 1 stochastic_confidence 0.05
  evaluate_one 32 draft16_refine16_stochastic_confidence25_tau020 16 1 stochastic_confidence 0.20
fi
case "$WINNER_ARM" in
  prism*) evaluate_one 32 "$WINNER_ARM" "$STEPS" 1 prism_quality 0.1 "$QUALITY_CHECKPOINT" ;;
  *tau005) evaluate_one 32 "$WINNER_ARM" "$STEPS" 1 stochastic_prism_quality 0.05 "$QUALITY_CHECKPOINT" ;;
  *tau020) evaluate_one 32 "$WINNER_ARM" "$STEPS" 1 stochastic_prism_quality 0.20 "$QUALITY_CHECKPOINT" ;;
  *) echo "unknown PRISM winner: $WINNER_ARM" >&2; exit 1 ;;
esac

"$PY" - "$RUN" "$QUALITY_STEP" "$WINNER_ARM" "$WINNER_BUDGET" <<'PY_FINAL'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); step = int(sys.argv[2]); winner = sys.argv[3]; budget = int(sys.argv[4])
rows = []
for path in sorted((root / "evals/airv32").glob(f"*/step_{step}/metrics.json")):
    x = json.loads(path.read_text()); m = x["metrics"]
    rows.append({"arm": path.parents[1].name,
        **{f"pass@{k}": float(m[f"ARC/pass@{k}"]) for k in (1, 2, 5, 10, 32)},
        "cell_accuracy": float(m["all"]["accuracy"]),
        "shape_accuracy": float(m["all"]["shape_accuracy"]),
        "metrics_path": str(path)})
def rank(row): return tuple(row[key] for key in ("pass@2", "pass@1", "pass@5", "pass@10", "cell_accuracy"))
treatment = next(row for row in rows if row["arm"] == winner)
control = max((row for row in rows if row["arm"] != winner), key=rank)
passed = rank(treatment) > rank(control)
summary = {"airv8_screen": json.loads((root / "airv8_summary.json").read_text()),
    "airv32_rows": rows, "airv32_treatment": treatment,
    "airv32_best_compute_matched_control": control,
    "airv32_confirmation_passed": passed, "forward_call_budget": budget}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
(root / ("PRISM_DECODING_CONFIRMED" if passed else "PRISM_DECODING_REJECTED")).touch()
print(json.dumps(summary, indent=2, sort_keys=True))
PY_FINAL

touch "$RUN/PRISM_SCREEN_COMPLETE"
echo "[$(date -Is)] PRISM quality/NAVIRA decoding screen complete"
