#!/usr/bin/env bash
set -euo pipefail

# Self-generated-error TTT screen.  The original partial-draft treatment has a
# matched no-gradient draft control.  The ProSeCo-inspired full-draft treatment
# has a stronger dual-denoising control: both arms receive two loss-bearing
# forwards, while only the treatment feeds the stop-gradient full draft into
# the second pass.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
SOURCE_SHA256=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
SUITES_BASE="${DRM_SUITES_BASE:-$EXTERNAL/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_draft_refine_screen_20260809/DRAFT_REFINE_SCREEN_COMPLETE}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_self_generated_error_ttt_20260809}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TTT_BATCH=12
PRIMARY_STEPS=1000
FORWARD_MATCHED_STEPS=2000
EVAL_BATCH=128
EVAL_SEED=20260803

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
test -x "$PY" || { echo "missing Python environment: $PY" >&2; exit 1; }
test -s "$SOURCE" || { echo "missing source checkpoint: $SOURCE" >&2; exit 1; }
echo "$SOURCE_SHA256  $SOURCE" | sha256sum -c -
for path in "$TRAIN_DATA/train/all__inputs.npy" \
  "$SUITES_BASE/aug8/test_puzzles.json" "$SUITES_BASE/aug32/test_puzzles.json"; do
  test -s "$path" || { echo "missing dataset artifact: $path" >&2; exit 1; }
done

mkdir -p "$RUN/checkpoints" "$RUN/evals_airv8" "$RUN/evals_airv32" \
  "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another self-generated-error launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for draft/refine decoder screen"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA compute process present; waiting"
  sleep 30
done

adapt_arm() {
  local arm="$1" steps="$2" mode="$3"
  local out="$RUN/checkpoints/$arm"
  local checkpoint="$out/step_$steps"
  if test -s "$checkpoint"; then
    echo "[$(date -Is)] reusing TTT arm=$arm step=$steps"
    return
  fi
  local overrides=()
  if test "$mode" != ordinary; then
    overrides+=(+arch.self_generated_error_training=true)
    overrides+=(+arch.self_generated_error_probability=1.0)
    overrides+=(+arch.self_generated_error_min_mask_ratio=0.15)
    overrides+=(+arch.self_generated_error_max_mask_ratio=0.75)
    overrides+=(+arch.self_generated_error_mode="$mode")
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] TTT arm=$arm steps=$steps mode=$mode"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$out" --adapt-epochs "$steps" --max-steps "$steps" \
      --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
      --ema-snapshot-steps "$steps" --ema-rate 0.99 --wandb-mode disabled \
      global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
      lr=3e-5 lr_min_ratio=0.1 lr_warmup_steps=500 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true "${overrides[@]}"
  test -s "$checkpoint"
}

evaluate_arm() {
  local views="$1" arm="$2" steps="$3"
  local checkpoint="$RUN/checkpoints/$arm/step_$steps"
  local suite="$SUITES_BASE/aug$views"
  local out="$RUN/evals_airv$views/$arm"
  local metrics="$out/step_$steps/metrics.json"
  local pass_ks="[1,2,5,${views}]"
  if test "$views" -ge 10; then pass_ks="[1,2,5,10,${views}]"; fi
  if test -s "$metrics"; then
    echo "[$(date -Is)] reusing evaluation arm=$arm AIRV-$views"
    return
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$steps" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$suite]" "data_paths_test=[$suite]" \
      eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=$pass_ks"
  test -s "$metrics"
}

# Update-matched ordinary TTT, total-forward-matched ordinary TTT, the original
# no-gradient partial-draft pair, and the two-gradient full-draft ProSeCo pair.
adapt_arm ordinary_update_matched "$PRIMARY_STEPS" ordinary
adapt_arm ordinary_forward_matched "$FORWARD_MATCHED_STEPS" ordinary
adapt_arm two_pass_compute_control "$PRIMARY_STEPS" compute_control
adapt_arm self_generated_error "$PRIMARY_STEPS" draft
adapt_arm dual_denoise_control "$PRIMARY_STEPS" dual_denoise_control
adapt_arm proseco_full_draft "$PRIMARY_STEPS" proseco

evaluate_arm 8 ordinary_update_matched "$PRIMARY_STEPS"
evaluate_arm 8 ordinary_forward_matched "$FORWARD_MATCHED_STEPS"
evaluate_arm 8 two_pass_compute_control "$PRIMARY_STEPS"
evaluate_arm 8 self_generated_error "$PRIMARY_STEPS"
evaluate_arm 8 dual_denoise_control "$PRIMARY_STEPS"
evaluate_arm 8 proseco_full_draft "$PRIMARY_STEPS"

"$PY" - "$RUN" <<'PY_SELECT'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted((root / "evals_airv8").glob("*/step_*/metrics.json")):
    x = json.loads(path.read_text())
    m = x["metrics"]
    rows.append({
        "arm": path.parents[1].name,
        "checkpoint": x["checkpoint"],
        "step": x["step"],
        "pass@1": m["ARC/pass@1"], "pass@2": m["ARC/pass@2"],
        "pass@5": m["ARC/pass@5"], "pass@8": m["ARC/pass@8"],
        "cell_accuracy": m["all"]["accuracy"],
        "shape_accuracy": m["all"]["shape_accuracy"],
    })
by_arm = {row["arm"]: row for row in rows}
expected = {"ordinary_update_matched", "ordinary_forward_matched",
            "two_pass_compute_control", "self_generated_error",
            "dual_denoise_control", "proseco_full_draft"}
assert set(by_arm) == expected, (set(by_arm), expected)
def rank(row):
    return (row["pass@2"], row["pass@1"], row["pass@5"],
            row["pass@8"], row["cell_accuracy"])
partial = by_arm["self_generated_error"]
partial_control = by_arm["two_pass_compute_control"]
proseco = by_arm["proseco_full_draft"]
proseco_control = by_arm["dual_denoise_control"]
forward = by_arm["ordinary_forward_matched"]
partial_promote = rank(partial) > rank(partial_control)
proseco_promote = rank(proseco) > rank(proseco_control)
promote = partial_promote or proseco_promote
summary = {
    "rows": rows,
    "selection_is_label_informed_screening": True,
    "partial_draft_causal_control": "two_pass_compute_control",
    "proseco_causal_control": "dual_denoise_control",
    "forward_cost_control": "ordinary_forward_matched",
    "selection_order": ["pass@2", "pass@1", "pass@5", "pass@8", "cell_accuracy"],
    "partial_draft_minus_control_rank": {
        "treatment": rank(partial), "control": rank(partial_control),
        "treatment_better": partial_promote,
    },
    "proseco_minus_control_rank": {
        "treatment": rank(proseco), "control": rank(proseco_control),
        "treatment_better": proseco_promote,
    },
    "proseco_minus_forward_matched_rank": {
        "treatment": rank(proseco), "control": rank(forward),
        "treatment_better": rank(proseco) > rank(forward),
    },
    "promoting_treatments": [name for name, selected in (
        ("self_generated_error", partial_promote),
        ("proseco_full_draft", proseco_promote),
    ) if selected],
    "promote_to_airv32": promote,
}
(root / "airv8_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SELECT

promote="$($PY -c 'import json,sys; print("true" if json.load(open(sys.argv[1]))["promote_to_airv32"] else "false")' "$RUN/airv8_summary.json")"
if test "$promote" = true; then
  evaluate_arm 32 two_pass_compute_control "$PRIMARY_STEPS"
  evaluate_arm 32 self_generated_error "$PRIMARY_STEPS"
  evaluate_arm 32 dual_denoise_control "$PRIMARY_STEPS"
  evaluate_arm 32 proseco_full_draft "$PRIMARY_STEPS"
  evaluate_arm 32 ordinary_forward_matched "$FORWARD_MATCHED_STEPS"
fi

"$PY" - "$RUN" <<'PY_FINAL'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
screen = json.loads((root / "airv8_summary.json").read_text())
confirmation = {}
for path in sorted((root / "evals_airv32").glob("*/step_*/metrics.json")):
    x = json.loads(path.read_text()); m = x["metrics"]
    confirmation[path.parents[1].name] = {
        "pass@1": m["ARC/pass@1"], "pass@2": m["ARC/pass@2"],
        "pass@5": m["ARC/pass@5"], "pass@10": m["ARC/pass@10"],
        "pass@32": m["ARC/pass@32"],
        "cell_accuracy": m["all"]["accuracy"],
        "shape_accuracy": m["all"]["shape_accuracy"],
    }
payload = {"airv8_screen": screen, "airv32_confirmation": confirmation}
(root / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_FINAL

touch "$RUN/SELF_GENERATED_ERROR_TTT_COMPLETE"
echo "[$(date -Is)] self-generated-error TTT screen complete"
