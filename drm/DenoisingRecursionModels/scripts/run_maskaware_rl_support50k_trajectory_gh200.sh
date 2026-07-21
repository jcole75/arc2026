#!/usr/bin/env bash
set -euo pipefail

# Strongest full-suite DRM checkpoint -> one continuous 10k mask-aware RL
# trajectory. Retain every 1k milestone and evaluate 1k/2k/5k/10k against a
# freshly matched control with confidence and random remasking.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
SOURCE_NAME="${DRM_SOURCE_NAME:-support50k_source100k_control20k_ttt20k_airv1000_20260719}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$REMOTE_BASE/checkpoints/support50k_matched_long_ttt/$SOURCE_NAME}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$SOURCE_ROOT/step_20000}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$SOURCE_ROOT/all_config.yaml}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
GROUP_ID="${DRM_GROUP_ID:-maskaware_rl_support50k_trajectory_10k_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
RL_DIR="${DRM_RL_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/rl}"
TRAIN_STEPS="${DRM_RL_STEPS:-10000}"
CHECKPOINT_INTERVAL="${DRM_RL_CHECKPOINT_INTERVAL:-1000}"
CHECKPOINT_KEEP="${DRM_RL_CHECKPOINT_KEEP:-12}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
EVAL_SEED="${DRM_EVAL_SEED:-515050}"
MILESTONES=(1000 2000 5000 10000)

mkdir -p "$GROUP_ROOT" "$RL_DIR"
cd "$ROOT_DIR"

validate_rl_checkpoint() {
  local step="$1"
  local checkpoint="$RL_DIR/step_$step"
  [[ -s "$checkpoint" && -s "$RL_DIR/rl_run.json" ]] || return 1
  "$PYTHON_BIN" - "$checkpoint" "$RL_DIR/rl_run.json" "$SOURCE_CHECKPOINT" "$DATA_PATH" "$step" <<'PY'
import json
from pathlib import Path
import sys
import torch

checkpoint_path, metadata_path, source, data_path, expected_step = sys.argv[1:]
metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
assert metadata["load_checkpoint"] == source
assert metadata["data_path"] == data_path
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
assert int(payload["step"]) == int(expected_step)
assert int(payload["total_steps"]) == 10000
assert "model_state_dict" in payload
PY
}

validate_metrics() {
  local path="$1" checkpoint="$2" step="$3"
  [[ -s "$path" ]] || return 1
  "$PYTHON_BIN" - "$path" "$checkpoint" "$step" <<'PY'
import json
import math
from pathlib import Path
import sys

path, checkpoint, expected_step = sys.argv[1:]
payload = json.loads(Path(path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == checkpoint
assert int(payload["step"]) == int(expected_step)
metrics = payload["metrics"]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@100", "ARC/pass@1000"):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

evaluate_one() {
  local remasking="$1" label="$2" checkpoint="$3" step="$4"
  local confidence=false
  [[ "$remasking" == confidence ]] && confidence=true
  local output_dir="$GROUP_ROOT/${remasking}_${label}"
  local metrics="$output_dir/step_$step/metrics.json"

  if validate_metrics "$metrics" "$checkpoint" "$step"; then
    echo "[support50k-rl] already complete remasking=$remasking label=$label step=$step"
    return
  fi

  mkdir -p "$output_dir"
  echo "[support50k-rl] evaluating remasking=$remasking label=$label step=$step seed=$EVAL_SEED batch=$EVAL_BATCH_SIZE"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_eval}" \
    "$PYTHON_BIN" -u evaluate_checkpoint.py \
      --config-name cfg_full_ttt_airv_support_eval \
      --checkpoint "$checkpoint" \
      --output-dir "$output_dir" \
      --step "$step" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "eval_seed=$EVAL_SEED" \
      "arch.diffusion_inference_confidence_masking=$confidence"
  validate_metrics "$metrics" "$checkpoint" "$step"
}

for required in "$SOURCE_CHECKPOINT" "$SOURCE_CONFIG" "$DATA_PATH"; do
  if [[ ! -e "$required" ]]; then
    echo "[support50k-rl] required artifact is missing: $required" >&2
    exit 1
  fi
done

{
  echo "group_id=$GROUP_ID"
  echo "host=$(hostname)"
  echo "started_at=$(date -Is)"
  echo "protocol=support50k_best_ttt20k_then_continuous_rl_trajectory"
  echo "source_checkpoint=$SOURCE_CHECKPOINT"
  echo "rl_steps=$TRAIN_STEPS"
  echo "checkpoint_interval=$CHECKPOINT_INTERVAL"
  echo "checkpoint_keep=$CHECKPOINT_KEEP"
  echo "milestones=${MILESTONES[*]}"
  echo "eval_seed=$EVAL_SEED"
  echo "eval_batch=$EVAL_BATCH_SIZE"
  echo "dataset=$DATA_PATH"
} | tee "$GROUP_ROOT/manifest.txt"

if validate_rl_checkpoint "$TRAIN_STEPS"; then
  echo "[support50k-rl] reusing complete trajectory=$RL_DIR/step_$TRAIN_STEPS"
else
  if [[ -e "$RL_DIR/rl_run.json" || -e "$RL_DIR/step_$TRAIN_STEPS" ]]; then
    echo "[support50k-rl] incomplete trajectory exists in $RL_DIR; refusing to restart over it" >&2
    exit 1
  fi
  echo "[support50k-rl] training continuous trajectory steps=$TRAIN_STEPS"
  "$PYTHON_BIN" -u train_drm_rl.py \
    --source-config "$SOURCE_CONFIG" \
    --load-checkpoint "$SOURCE_CHECKPOINT" \
    --data-path "$DATA_PATH" \
    --output-dir "$RL_DIR" \
    --run-name "${GROUP_ID}_support_rl" \
    --steps "$TRAIN_STEPS" \
    --prompt-batch-size 4 \
    --group-size 6 \
    --learning-rate 1e-6 \
    --sft-coef 0.25 \
    --position-coef 1.0 \
    --entropy-coef 0.001 \
    --token-temperature 0.9 \
    --position-temperature 0.5 \
    --gradient-boundaries 4 \
    --checkpoint-interval "$CHECKPOINT_INTERVAL" \
    --checkpoint-keep "$CHECKPOINT_KEEP" \
    --max-grad-norm 1.0 \
    --seed 42 \
    --wandb-project ARC-2026-DRM-RL \
    --disable-compile
fi

for step in "${MILESTONES[@]}"; do
  validate_rl_checkpoint "$step"
done

# Confidence is the primary policy and is evaluated first. Random remasking is
# retained as the mechanism control. Every treatment uses a freshly matched
# source-checkpoint control with the same explicit seed.
for remasking in confidence random; do
  evaluate_one "$remasking" control "$SOURCE_CHECKPOINT" 20000
  for step in "${MILESTONES[@]}"; do
    evaluate_one "$remasking" "rl_$step" "$RL_DIR/step_$step" "$step"
  done
done

"$PYTHON_BIN" - "$GROUP_ROOT" "${MILESTONES[@]}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
milestones = [int(value) for value in sys.argv[2:]]
summary = {}
for remasking in ("confidence", "random"):
    arms = [("control", 20000)] + [(f"rl_{step}", step) for step in milestones]
    for label, step in arms:
        path = root / f"{remasking}_{label}" / f"step_{step}" / "metrics.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        summary[f"{remasking}_{label}"] = {
            "checkpoint": payload["checkpoint"],
            "pass@1": metrics["ARC/pass@1"],
            "pass@2": metrics["ARC/pass@2"],
            "pass@5": metrics["ARC/pass@5"],
            "pass@10": metrics["ARC/pass@10"],
            "pass@100": metrics["ARC/pass@100"],
            "pass@1000": metrics["ARC/pass@1000"],
            "cell_accuracy": metrics["all"]["accuracy"],
            "benchmark": payload["benchmark"],
        }
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[support50k-rl] complete summary=$GROUP_ROOT/summary.json"
