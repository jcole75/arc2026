#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_625000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
EVAL_DATA_32="${DRM_EVAL_DATA_32:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug32}"
EVAL_DATA_300="${DRM_EVAL_DATA_300:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
PRIOR_MUON_RUN="${DRM_PRIOR_MUON_RUN:-/media/jcole75/8T/arc2026-runs/drm_w2048_step625k_muon25e4_aux8e5_flat_airv32_20260730}"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step625k_matched_optimizer_horizon_20260731}"
CONFIG_32="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_airv32_eval"
CONFIG_300="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval"
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-20}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
MUON_STEPS=(2500 5000)
ADAM_STEPS=(2500 5000)

cd "$ROOT"
[[ -x "$PY" && -s "$SOURCE" ]]
[[ -s "$TRAIN_DATA/eval_suite_manifest.json" ]]
[[ -s "$EVAL_DATA_32/eval_suite_manifest.json" ]]
[[ -s "$EVAL_DATA_300/eval_suite_manifest.json" ]]
[[ -s "$PRIOR_MUON_RUN/checkpoints/muon/training_state_step_1000.pt" ]]
[[ -s "$PRIOR_MUON_RUN/evals/muon/step_1000/metrics.json" ]]

mkdir -p "$RUN/checkpoints/muon_aux8e5" "$RUN/checkpoints/adam_atan2" \
  "$RUN/evals_airv32" "$RUN/evals_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

"$PY" - "$SOURCE" "$EVAL_DATA_32" "$EVAL_DATA_300" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, eval32, eval300 = map(Path, sys.argv[1:])
manifests = []
for root, expected_aug, expected_seed in (
    (eval32, 32, 626262),
    (eval300, 300, 42),
):
    manifest = json.loads((root / "eval_suite_manifest.json").read_text())
    assert manifest["version"] == "drm-arc2-checkpoint-eval-suite-v1"
    assert manifest["seed"] == expected_seed
    assert manifest["num_aug"] == expected_aug
    assert manifest["task_groups"]["arc2_holdout30"]["tasks"] == 30
    manifests.append(manifest)
assert (
    manifests[0]["task_groups"]["arc2_holdout30"]
    == manifests[1]["task_groups"]["arc2_holdout30"]
)
print(f"[protocol] source_sha256={hashlib.sha256(source.read_bytes()).hexdigest()}")
print(f"[protocol] airv32={eval32} airv300={eval300}")
PY

printf '%s\n' \
  "source=$SOURCE" \
  "ttt_batch=$TTT_BATCH" \
  'matched_examples=50000,100000' \
  'muon_hidden_lr=0.0025' \
  'muon_aux_adam_lr=0.00008' \
  'muon_schedule=flat,warmup25,ema0.99,wd0.05' \
  'adam_atan2_lr=0.00006' \
  'adam_atan2_schedule=flat,warmup400,ema0.999,wd0.1' \
  "eval_batch=$EVAL_BATCH" \
  "started_at=$(date -Is)"

MUON_DIR="$RUN/checkpoints/muon_aux8e5"
if [[ ! -s "$MUON_DIR/step_5000" || ! -s "$MUON_DIR/finetune_report.json" ]]; then
  muon_resume=(--resume-from "$PRIOR_MUON_RUN/checkpoints/muon/training_state_step_1000.pt")
  if [[ -s "$MUON_DIR/latest_training_state.json" ]]; then
    muon_resume=(--resume)
  fi
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG_32" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$MUON_DIR" --adapt-epochs 5000 --max-steps 5000 \
      --log-every 25 --checkpoint-every 500 --recovery-keep 9 \
      --ema-snapshot-steps 2500 "${muon_resume[@]}" \
      --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step625k-muon25e4-aux8e5-flat-horizon \
      --wandb-run-id muon25e4aux8e5flat625k20260731 --ema-rate 0.99 \
      "global_batch_size=$TTT_BATCH" seed=42 lr_min_ratio=1.0 \
      lr_warmup_steps=25 ema=true optimizer=muon lr=8e-5 \
      muon_lr=0.0025 muon_momentum=0.95 weight_decay=0.05
fi
for step in "${MUON_STEPS[@]}"; do
  [[ -s "$MUON_DIR/step_$step" ]]
done

ADAM_DIR="$RUN/checkpoints/adam_atan2"
if [[ ! -s "$ADAM_DIR/step_5000" || ! -s "$ADAM_DIR/finetune_report.json" ]]; then
  adam_resume=()
  if [[ -s "$ADAM_DIR/latest_training_state.json" ]]; then
    adam_resume=(--resume)
  fi
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG_32" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$ADAM_DIR" --adapt-epochs 5000 --max-steps 5000 \
      --log-every 25 --checkpoint-every 500 --recovery-keep 9 \
      --ema-snapshot-steps 2500 "${adam_resume[@]}" \
      --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step625k-adam-atan2-flat6e5-horizon \
      --wandb-run-id adamatan2flat6e5step625k20260731 --ema-rate 0.999 \
      "global_batch_size=$TTT_BATCH" seed=42 lr_min_ratio=1.0 \
      lr_warmup_steps=400 ema=true optimizer=adam_atan2 lr=6e-5 \
      weight_decay=0.1
fi
for step in "${ADAM_STEPS[@]}"; do
  [[ -s "$ADAM_DIR/step_$step" ]]
done

evaluate_airv32() {
  local label="$1" checkpoint="$2" step="$3"
  local output="$RUN/evals_airv32/$label"
  local metrics="$output/step_$step/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$output"
    env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
      TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_matched_airv32 \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG_32" \
        --checkpoint "$checkpoint" --output-dir "$output" --step "$step" \
        "global_batch_size=$EVAL_BATCH" "data_paths=[$EVAL_DATA_32]" \
        "data_paths_test=[$EVAL_DATA_32]" eval_seed=4242
  fi
  [[ -s "$metrics" ]]
}

# Preserve the already-completed 20k-example Muon result in the matched table.
mkdir -p "$RUN/evals_airv32/muon_aux8e5"
if [[ ! -s "$RUN/evals_airv32/muon_aux8e5/step_1000/metrics.json" ]]; then
  ln -s "$PRIOR_MUON_RUN/evals/muon/step_1000" \
    "$RUN/evals_airv32/muon_aux8e5/step_1000"
fi

for step in "${MUON_STEPS[@]}"; do
  evaluate_airv32 muon_aux8e5 "$MUON_DIR/step_$step" "$step"
done
for step in "${ADAM_STEPS[@]}"; do
  evaluate_airv32 adam_atan2 "$ADAM_DIR/step_$step" "$step"
done

"$PY" - "$RUN" "$PRIOR_MUON_RUN" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
prior = Path(sys.argv[2])
specs = [
    ("muon_aux8e5", 1000, prior / "checkpoints/muon/step_1000"),
    ("muon_aux8e5", 2500, root / "checkpoints/muon_aux8e5/step_2500"),
    ("muon_aux8e5", 5000, root / "checkpoints/muon_aux8e5/step_5000"),
    ("adam_atan2", 2500, root / "checkpoints/adam_atan2/step_2500"),
    ("adam_atan2", 5000, root / "checkpoints/adam_atan2/step_5000"),
]
rows = []
for label, step, checkpoint in specs:
    path = root / "evals_airv32" / label / f"step_{step}" / "metrics.json"
    metrics = json.loads(path.read_text())["metrics"]
    row = {
        "label": label,
        "checkpoint": str(checkpoint),
        "ttt_steps": step,
        "ttt_batch": 20,
        "ttt_examples": step * 20,
        "dense_accuracy": metrics["all"]["accuracy"],
        "exact_accuracy": metrics["all"]["exact_accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
    }
    for k in (1, 2, 5, 10, 32):
        row[f"pass@{k}"] = metrics.get(
            f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
        )
    rows.append(row)

def rank(row):
    return (
        row["pass@2"],
        row["pass@1"],
        row["pass@32"],
        row["dense_accuracy"],
        -row["lm_loss"],
    )

winner = max(rows, key=rank)
(root / "airv32_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
(root / "selection.json").write_text(
    json.dumps({"selection_order": ["pass@2", "pass@1", "pass@32", "dense_accuracy", "-lm_loss"], "winner": winner}, indent=2) + "\n"
)
print(json.dumps({"rows": rows, "winner": winner}, indent=2))
PY

selected_label="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["label"])' "$RUN/selection.json")"
selected_step="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["ttt_steps"])' "$RUN/selection.json")"
selected_checkpoint="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["checkpoint"])' "$RUN/selection.json")"
FULL_OUTPUT="$RUN/evals_airv300/${selected_label}_step${selected_step}"
FULL_METRICS="$FULL_OUTPUT/step_$selected_step/metrics.json"
if [[ ! -s "$FULL_METRICS" ]]; then
  mkdir -p "$FULL_OUTPUT"
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_matched_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG_300" \
      --checkpoint "$selected_checkpoint" --output-dir "$FULL_OUTPUT" \
      --step "$selected_step" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA_300]" "data_paths_test=[$EVAL_DATA_300]" \
      eval_seed=4242
fi
[[ -s "$FULL_METRICS" ]]

"$PY" - "$RUN" "$FULL_METRICS" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
selection = json.loads((root / "selection.json").read_text())
metrics = json.loads(Path(sys.argv[2]).read_text())["metrics"]
full = {
    "label": selection["winner"]["label"],
    "ttt_steps": selection["winner"]["ttt_steps"],
    "ttt_examples": selection["winner"]["ttt_examples"],
    "dense_accuracy": metrics["all"]["accuracy"],
    "exact_accuracy": metrics["all"]["exact_accuracy"],
    "lm_loss": metrics["all"]["lm_loss"],
}
for k in (1, 2, 5, 10, 100, 300):
    full[f"pass@{k}"] = metrics.get(
        f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
    )
payload = {
    "airv32": json.loads((root / "airv32_summary.json").read_text()),
    "selection": selection,
    "airv300_winner": full,
}
(root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
PY

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
