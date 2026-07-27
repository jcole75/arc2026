#!/usr/bin/env bash
set -euo pipefail

# Compare flat TTT learning rates at the two horizons that actually produced
# ARC2 exact solves.  Every arm starts from the same pretrained checkpoint.
# Batch 20 is the measured local throughput optimum; steps 2k and 5k therefore
# expose the same 40k and 100k examples as the earlier batch-4 steps 10k and
# 25k.  A 400-step warmup likewise preserves the earlier 8k-example warmup.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$SOURCE_ROOT/step_375000}"
TRAIN_DATA="${DRM_TRAIN_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug1000}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug100}"
RUN_BASE="${DRM_RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN="${DRM_RUN_DIR:-$RUN_BASE/drm_w2048_step375k_arc2_ttt5k_b20_flat_lr_horizon_sweep_airv100_b192_20260726}"
CONFIG="${DRM_CONFIG_NAME:-cfg_full_ttt_airv_support_w2048_c4_generalized_rl_arc2_100kex_eval}"
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-20}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_SEED="${DRM_EVAL_SEED:-626262}"
TRAIN_SEED="${DRM_TTT_LR_HORIZON_SEED:-605301}"
WANDB_MODE="${DRM_WANDB_MODE:-online}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm}"

# The earlier pretrained width-2048 comparison selected flat 1e-4 over cosine
# 6e-5 at 5k TTT (7.22% versus 6.11% pass@2).  Sweep one flat arm below that
# winner and one above it to isolate LR without changing schedule shape.
ARMS=(
  "flat1e4:1e-4"
  "flat6e5:6e-5"
  "flat1p5e4:1.5e-4"
)

cd "$ROOT"
[[ -x "$PY" ]]
[[ -s "$SOURCE" ]]
[[ -s "$TRAIN_DATA/eval_suite_manifest.json" ]]
[[ -s "$EVAL_DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints" "$RUN/evals"

{
  printf 'run_id=drm_w2048_step375k_arc2_ttt5k_b20_flat_lr_horizon_sweep_airv100\n'
  printf 'started_at=%s\n' "$(date -Is)"
  printf 'source=%s\n' "$SOURCE"
  printf 'source_bytes=%s\n' "$(stat -c %s "$SOURCE")"
  printf 'source_sha256=%s\n' "$(sha256sum "$SOURCE" | awk '{print $1}')"
  printf 'train_data=%s\n' "$TRAIN_DATA"
  printf 'eval_data=%s\n' "$EVAL_DATA"
  printf 'lrs=6e-5,1e-4,1.5e-4\n'
  printf 'steps=2000,5000\n'
  printf 'examples=40000,100000\n'
  printf 'schedule=flat_after_warmup\n'
  printf 'lr_min_ratio=1.0\n'
  printf 'warmup_steps=400\n'
  printf 'ttt_batch=%s\n' "$TTT_BATCH"
  printf 'eval_batch=%s\n' "$EVAL_BATCH"
  printf 'airv=100\n'
  printf 'train_seed=%s\n' "$TRAIN_SEED"
  printf 'eval_seed=%s\n' "$EVAL_SEED"
  printf 'wandb_mode=%s\n' "$WANDB_MODE"
} | tee "$RUN/manifest.txt"

evaluate() {
  local checkpoint="$1" label="$2" step="$3"
  local output="$RUN/evals/$label"
  local metrics="$output/step_$step/metrics.json"
  [[ -s "$metrics" ]] && return
  mkdir -p "$output"
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_w2048_arc2_eval}" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$output" --step "$step" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
      "data_sampling_weights=null" "eval_seed=$EVAL_SEED"
  [[ -s "$metrics" ]]
}

train_arm() {
  local label="$1" lr="$2"
  local output="$RUN/checkpoints/$label"
  if [[ ! -s "$output/step_5000" || ! -s "$output/finetune_report.json" ]]; then
    mkdir -p "$output"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$output" --adapt-epochs 5000 --max-steps 5000 \
        --log-every 50 --checkpoint-every 1000 --recovery-keep 1 \
        --ema-snapshot-steps 2000 \
        --wandb-mode "$WANDB_MODE" --wandb-project "$WANDB_PROJECT" \
        --wandb-run-name "w2048-step375k-arc2-ttt5k-b20-$label" \
        "global_batch_size=$TTT_BATCH" "seed=$TRAIN_SEED" "lr=$lr" \
        "lr_min_ratio=1.0" "lr_warmup_steps=400"
  fi

  evaluate "$output/step_2000" "$label" 2000
  evaluate "$output/step_5000" "$label" 5000
}

for arm in "${ARMS[@]}"; do
  label="${arm%%:*}"
  lr="${arm#*:}"
  train_arm "$label" "$lr"
done

"$PY" - "$RUN" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
specs = []
for label, lr in (
    ("flat6e5", 6e-5),
    ("flat1e4", 1e-4),
    ("flat1p5e4", 1.5e-4),
):
    specs.extend(((label, lr, 2_000), (label, lr, 5_000)))

for label, lr, step in specs:
    path = root / "evals" / label / f"step_{step}" / "metrics.json"
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    row = {
        "label": label,
        "lr": lr,
        "ttt_steps": step,
        "examples_seen": step * 20,
        "checkpoint": payload["checkpoint"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "exact_accuracy": metrics["all"].get("exact_accuracy"),
        "shape_accuracy": metrics["all"].get("shape_accuracy"),
    }
    for k in (1, 2, 5, 10, 100, 1000):
        row[f"pass@{k}"] = metrics.get(
            f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
        )
    rows.append(row)

(root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=2))
PY

touch "$RUN/COMPLETE"
