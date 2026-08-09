#!/usr/bin/env bash
set -euo pipefail

# Exact matched arm for the learned-ID 50k-family follow-up:
# support-ID-free step-100k -> fresh 20k reconstruction-only continuation ->
# 20k full-weight TTT -> complete 1,000-view AIRV.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-arc_drm_idembed50k_long_eval_recovery}"

SOURCE_RUN_ID="${DRM_SOURCE_RUN_ID:-drm_w1024_support_idfree_nvarcv2_80_arcmega15_arcgen2_5_20260715}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/$SOURCE_RUN_ID/step_100000}"
DATASET_DIR="${DRM_DATASET_DIR:-$REMOTE_BASE/data/drm_hf_80_15_5_50k}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"

CONTINUATION_RUN_ID="${DRM_CONTINUATION_RUN_ID:-support50k_control20k_matched_20260719}"
CONTINUATION_RUN_ROOT="${DRM_CONTINUATION_RUN_ROOT:-$REMOTE_BASE/runs/$CONTINUATION_RUN_ID}"
CONTINUATION_CHECKPOINT_DIR="${DRM_CONTINUATION_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$CONTINUATION_RUN_ID}"
CONTINUED_CHECKPOINT="$CONTINUATION_CHECKPOINT_DIR/step_20000"

EVAL_NAME="${DRM_EVAL_NAME:-support50k_source100k_control20k_ttt20k_airv1000_20260719}"
ADAPT_DIR="${DRM_ADAPT_DIR:-$REMOTE_BASE/checkpoints/support50k_matched_long_ttt/$EVAL_NAME}"
ADAPTED_CHECKPOINT="$ADAPT_DIR/step_20000"
EVAL_DIR="${DRM_EVAL_DIR:-$CONTINUATION_RUN_ROOT/evals/full_ttt_airv/$EVAL_NAME}"
METRICS="$EVAL_DIR/step_20000/metrics.json"

TTT_STEPS="${DRM_TTT_MAX_STEPS:-20000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-20000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"

mkdir -p "$CONTINUATION_RUN_ROOT" "$CONTINUATION_CHECKPOINT_DIR"

validate_continuation() {
  local checkpoint="$1"
  local config_path="$CONTINUATION_CHECKPOINT_DIR/all_config.yaml"
  [[ -s "$checkpoint" ]] || return 1
  [[ -s "$config_path" ]] || return 1
  "$PYTHON_BIN" - "$checkpoint" "$config_path" "$SOURCE_CHECKPOINT" 2>/dev/null <<'PY'
from pathlib import Path
import sys
import torch
import yaml

checkpoint_path, config_path, source_checkpoint = sys.argv[1:]
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
assert int(payload["step"]) == 20000
assert int(payload["total_steps"]) == 20000
config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
assert config["load_checkpoint"] == source_checkpoint
assert config["resume_checkpoint_state"] is False
assert int(config["max_steps"]) == 20000
assert int(config["global_batch_size"]) == 128
assert config["support_aux_loss"] == "none"
assert float(config["support_aux_weight"]) == 0.0
assert bool(config["support_context"]) is True
assert int(config["arch"]["puzzle_emb_ndim"]) == 0
state = payload["model_state_dict"]
assert any(".support_encoder." in key for key in state)
assert not any(".puzzle_emb." in key for key in state)
assert Path(checkpoint_path).is_file()
PY
}

validate_adaptation() {
  local report="$ADAPT_DIR/finetune_report.json"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$CONTINUED_CHECKPOINT" "$TTT_STEPS" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source_checkpoint, expected_steps = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source_checkpoint
assert int(adaptation["optimizer_steps"]) == int(expected_steps)
assert int(adaptation["global_batch_size"]) == 160
assert int(config["arch"]["puzzle_emb_ndim"]) == 0
assert bool(config["support_context"]) is True
assert config["support_aux_loss"] == "none"
assert float(config["support_aux_weight"]) == 0.0
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  [[ -s "$METRICS" ]] || return 1
  "$PYTHON_BIN" - "$METRICS" "$ADAPTED_CHECKPOINT" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

metrics_path, adapted_checkpoint = sys.argv[1:]
payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == adapted_checkpoint
metrics = payload["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@5",
    "ARC/pass@10",
    "ARC/pass@100",
    "ARC/pass@1000",
    "ARC/arc2_holdout30/pass@1",
    "ARC/arc15_hard100/pass@1",
    "all",
):
    assert key in metrics
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

echo "[support50k-matched] waiting for prior session=$PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do
  sleep 60
done

for required in "$SOURCE_CHECKPOINT" "$DATASET_DIR" "$EVAL_DATA_PATH"; do
  if [[ ! -e "$required" ]]; then
    echo "[support50k-matched] required artifact is missing: $required" >&2
    exit 1
  fi
done

if validate_metrics; then
  echo "[support50k-matched] already complete metrics=$METRICS"
  exit 0
fi

if validate_continuation "$CONTINUED_CHECKPOINT"; then
  echo "[support50k-matched] reusing validated continuation=$CONTINUED_CHECKPOINT"
else
  if [[ -e "$CONTINUED_CHECKPOINT" ]]; then
    echo "[support50k-matched] invalid existing continuation: $CONTINUED_CHECKPOINT" >&2
    exit 1
  fi
  echo "[support50k-matched] starting ID-free 50k control continuation"
  ROOT_DIR="$ROOT_DIR" \
  PYTHON_BIN="$PYTHON_BIN" \
  DRM_REMOTE_BASE="$REMOTE_BASE" \
  DRM_DATASET_DIR="$DATASET_DIR" \
  DRM_TOTAL_FAMILIES=50000 \
  DRM_SEED=42 \
  DRM_RUN_ID="$CONTINUATION_RUN_ID" \
  DRM_RUN_ROOT="$CONTINUATION_RUN_ROOT" \
  DRM_CHECKPOINT_DIR="$CONTINUATION_CHECKPOINT_DIR" \
  DRM_GLOBAL_BATCH_SIZE=128 \
  DRM_MAX_STEPS=20000 \
  DRM_EPOCHS=10 \
  DRM_CHECKPOINT_INTERVAL=5000 \
  DRM_CONFIG_NAME=cfg_pretrain_support_idfree_control20k \
  DRM_LOAD_CHECKPOINT="$SOURCE_CHECKPOINT" \
  WANDB_RUN_ID="$CONTINUATION_RUN_ID" \
  WANDB_RESUME=allow \
  bash "$ROOT_DIR/scripts/run_pretrain_80_15_5.sh"
  validate_continuation "$CONTINUED_CHECKPOINT"
fi

if validate_adaptation; then
  echo "[support50k-matched] reusing validated adaptation=$ADAPTED_CHECKPOINT"
else
  if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED_CHECKPOINT" ]]; then
    echo "[support50k-matched] invalid existing adaptation in $ADAPT_DIR" >&2
    exit 1
  fi
  mkdir -p "$ADAPT_DIR"
  echo "[support50k-matched] starting TTT steps=$TTT_STEPS batch=$TTT_BATCH_SIZE"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
      --config-name cfg_full_ttt_airv_support_eval \
      --checkpoint "$CONTINUED_CHECKPOINT" \
      --data-path "$EVAL_DATA_PATH" \
      --output-dir "$ADAPT_DIR" \
      --adapt-epochs "$TTT_EPOCHS" \
      --max-steps "$TTT_STEPS" \
      --log-every 100 \
      "global_batch_size=$TTT_BATCH_SIZE"
  validate_adaptation
fi

echo "[support50k-matched] starting AIRV-1000 batch=$EVAL_BATCH_SIZE"
mkdir -p "$EVAL_DIR"
env -u DISABLE_COMPILE \
  PYTHONPATH="$ROOT_DIR" \
  TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_eval}" \
  "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
    --config-name cfg_full_ttt_airv_support_eval \
    --checkpoint "$ADAPTED_CHECKPOINT" \
    --output-dir "$EVAL_DIR" \
    "global_batch_size=$EVAL_BATCH_SIZE" \
    "data_paths=[$EVAL_DATA_PATH]" \
    "data_paths_test=[$EVAL_DATA_PATH]"

validate_metrics
printf '%s\n' "$METRICS" > "$CONTINUATION_RUN_ROOT/final_metrics_path.txt"
echo "[support50k-matched] complete metrics=$METRICS"
