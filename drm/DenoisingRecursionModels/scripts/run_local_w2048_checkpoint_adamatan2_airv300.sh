#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
CHECKPOINT_STEP="${DRM_CHECKPOINT_STEP:?set DRM_CHECKPOINT_STEP}"
SOURCE="${DRM_SOURCE_CHECKPOINT:?set DRM_SOURCE_CHECKPOINT}"
TRAIN_DATA="${DRM_TRAIN_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
EVAL_DATA="${DRM_EVAL_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
RUN="${DRM_RUN_DIR:?set DRM_RUN_DIR}"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval"
TTT_STEPS="${DRM_TTT_STEPS:-5000}"
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-20}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-w2048s${CHECKPOINT_STEP}adamatan2ttt${TTT_STEPS}}"

cd "$ROOT"
[[ -x "$PY" && -s "$SOURCE" ]]
[[ -s "$TRAIN_DATA/eval_suite_manifest.json" ]]
[[ -s "$EVAL_DATA/eval_suite_manifest.json" ]]

mkdir -p "$RUN/checkpoints" "$RUN/eval_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

"$PY" - "$SOURCE" "$CHECKPOINT_STEP" "$TRAIN_DATA" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
expected_step = int(sys.argv[2])
data = Path(sys.argv[3])
manifest = json.loads((data / "eval_suite_manifest.json").read_text())
assert manifest["version"] == "drm-arc2-checkpoint-eval-suite-v1"
assert manifest["seed"] == 42
assert manifest["num_aug"] == 300
assert manifest["task_groups"]["arc2_holdout30"]["tasks"] == 30
print(f"[protocol] checkpoint_step={expected_step}")
print(f"[protocol] source_sha256={hashlib.sha256(source.read_bytes()).hexdigest()}")
PY

printf '%s\n' \
  "checkpoint_step=$CHECKPOINT_STEP" \
  "source=$SOURCE" \
  "ttt_optimizer=adam_atan2" \
  "ttt_steps=$TTT_STEPS" \
  "ttt_batch=$TTT_BATCH" \
  "ttt_examples=$((TTT_STEPS * TTT_BATCH))" \
  'ttt_lr=0.00006' \
  'ttt_schedule=flat,warmup400,ema0.999,wd0.1' \
  "airv_candidates=300" \
  "eval_batch=$EVAL_BATCH" \
  "started_at=$(date -Is)"

ADAPT_DIR="$RUN/checkpoints"
if [[ ! -s "$ADAPT_DIR/step_$TTT_STEPS" || ! -s "$ADAPT_DIR/finetune_report.json" ]]; then
  resume=()
  if [[ -s "$ADAPT_DIR/latest_training_state.json" ]]; then
    resume=(--resume)
  fi
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$ADAPT_DIR" --adapt-epochs "$TTT_STEPS" \
      --max-steps "$TTT_STEPS" --log-every 25 --checkpoint-every 1000 \
      --recovery-keep 7 --ema-snapshot-steps "$TTT_STEPS" "${resume[@]}" \
      --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name "w2048-step${CHECKPOINT_STEP}-adam-atan2-flat6e5-ttt${TTT_STEPS}" \
      --wandb-run-id "$WANDB_RUN_ID" --ema-rate 0.999 \
      "global_batch_size=$TTT_BATCH" seed=42 lr_min_ratio=1.0 \
      lr_warmup_steps=400 ema=true optimizer=adam_atan2 lr=6e-5 \
      weight_decay=0.1
fi
[[ -s "$ADAPT_DIR/step_$TTT_STEPS" ]]

METRICS="$RUN/eval_airv300/step_$TTT_STEPS/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_adamatan2_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$ADAPT_DIR/step_$TTT_STEPS" \
      --output-dir "$RUN/eval_airv300" --step "$TTT_STEPS" \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed=4242
fi
[[ -s "$METRICS" ]]

"$PY" - "$CHECKPOINT_STEP" "$TTT_STEPS" "$TTT_BATCH" "$METRICS" "$RUN/summary.json" <<'PY'
import json
import sys
from pathlib import Path

checkpoint_step, ttt_steps, ttt_batch = map(int, sys.argv[1:4])
metrics = json.loads(Path(sys.argv[4]).read_text())["metrics"]
summary = {
    "checkpoint_step": checkpoint_step,
    "optimizer": "adam_atan2",
    "ttt_steps": ttt_steps,
    "ttt_batch": ttt_batch,
    "ttt_examples": ttt_steps * ttt_batch,
    "dense_accuracy": metrics["all"]["accuracy"],
    "exact_accuracy": metrics["all"]["exact_accuracy"],
    "lm_loss": metrics["all"]["lm_loss"],
}
for k in (1, 2, 5, 10, 100, 300):
    summary[f"pass@{k}"] = metrics.get(
        f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
    )
Path(sys.argv[5]).write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
