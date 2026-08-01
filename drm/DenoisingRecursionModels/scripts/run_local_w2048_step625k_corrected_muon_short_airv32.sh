#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_625000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
EVAL_DATA="${DRM_EVAL_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug32}"
OLD_AGGRESSIVE="${DRM_OLD_AGGRESSIVE_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step625k_muon5k_airv300_20260730/checkpoints/muon}"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step625k_muon_corrected_short_airv32_20260730}"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_airv32_eval"
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-20}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
STEPS=(100 250 500 750 1000)

cd "$ROOT"
[[ -x "$PY" && -s "$SOURCE" ]]
[[ -s "$TRAIN_DATA/eval_suite_manifest.json" ]]
[[ -s "$EVAL_DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints/corrected" "$RUN/evals"
exec > >(tee -a "$RUN/run.log") 2>&1

"$PY" - "$SOURCE" "$TRAIN_DATA" "$EVAL_DATA" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, train_root, eval_root = map(Path, sys.argv[1:])
manifest = json.loads((eval_root / "eval_suite_manifest.json").read_text())
assert manifest["version"] == "drm-arc2-checkpoint-eval-suite-v1"
assert manifest["seed"] == 626262
assert manifest["num_aug"] == 32
assert manifest["task_groups"]["arc2_holdout30"]["tasks"] == 30
digest = hashlib.sha256(source.read_bytes()).hexdigest()
print(
    f"[protocol] source={source} sha256={digest} train={train_root} "
    f"eval={eval_root} airv=32"
)
PY

printf '%s\n' \
  'optimizer=muon' \
  'muon_lr=0.0005' \
  'aux_adam_lr=0.00006' \
  'momentum=0.95' \
  'weight_decay=0.05' \
  'lr_schedule=cosine_to_0.1' \
  'warmup_steps=50' \
  'ema=0.999' \
  "ttt_batch=$TTT_BATCH" \
  "milestones=${STEPS[*]}" \
  "eval_batch=$EVAL_BATCH" \
  "started_at=$(date -Is)"

CORRECTED="$RUN/checkpoints/corrected"
if [[ ! -s "$CORRECTED/step_1000" || ! -s "$CORRECTED/finetune_report.json" ]]; then
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$CORRECTED" \
      --adapt-epochs 1000 --max-steps 1000 --log-every 25 \
      --checkpoint-every 250 --recovery-keep 5 \
      --ema-snapshot-steps 100 250 500 750 \
      --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step625k-muon5e4-aux6e5-short \
      --ema-rate 0.999 \
      "global_batch_size=$TTT_BATCH" seed=42 \
      lr_min_ratio=0.1 lr_warmup_steps=50 ema=true \
      optimizer=muon lr=6e-5 muon_lr=5e-4 \
      muon_momentum=0.95 weight_decay=0.05
fi

for step in "${STEPS[@]}"; do
  [[ -s "$CORRECTED/step_$step" ]]
done

evaluate_one() {
  local label="$1" checkpoint="$2" step="$3"
  local output="$RUN/evals/$label"
  local metrics="$output/step_$step/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$output"
    env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
      TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_short_airv32 \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$output" --step "$step" \
        "global_batch_size=$EVAL_BATCH" \
        "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
        eval_seed=4242
  fi
  [[ -s "$metrics" ]]
}

# Reuse the already-completed aggressive run's exact step-1k recovery state as
# a direct AIRV-32 control; no additional aggressive optimization is performed.
if [[ -s "$OLD_AGGRESSIVE/training_state_step_1000.pt" ]]; then
  if [[ ! -s "$OLD_AGGRESSIVE/step_1000" ]]; then
    "$PY" scripts/materialize_ttt_ema_snapshots.py \
      --checkpoint-dir "$OLD_AGGRESSIVE" --steps 1000 --ema-rate 0.99
  fi
  evaluate_one aggressive_muon1k "$OLD_AGGRESSIVE/step_1000" 1000
fi

for step in "${STEPS[@]}"; do
  evaluate_one corrected "$CORRECTED/step_$step" "$step"
done

"$PY" - "$RUN" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
specs = [("aggressive_muon1k", 1000, "aggressive_control")]
specs.extend(("corrected", step, "corrected") for step in (100, 250, 500, 750, 1000))
for label, step, recipe in specs:
    path = root / "evals" / label / f"step_{step}" / "metrics.json"
    if not path.is_file():
        continue
    metrics = json.loads(path.read_text())["metrics"]
    row = {
        "recipe": recipe,
        "ttt_steps": step,
        "ttt_examples": step * 20,
        "dense_accuracy": metrics["all"]["accuracy"],
        "exact_accuracy": metrics["all"]["exact_accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "shape_accuracy": metrics["all"]["shape_accuracy"],
    }
    for k in (1, 2, 5, 10, 32):
        row[f"pass@{k}"] = metrics.get(
            f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
        )
    rows.append(row)
(root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=2))
PY

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
