#!/usr/bin/env bash
set -euo pipefail

# Matched transfer of the ARC1-easy depth result into diverse pretraining:
# width 768, 2 layers x 4 recurrences versus 4 layers x 2 recurrences.
# Both use halt-detached 6e-5 pretraining. TTT uses the schedule selected by
# the width-2048 step-200k LR comparison.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-drm_w768_depthmatch_20kpre_5kttt_airv300_20260724}"
GROUP_ROOT="$REMOTE_BASE/runs/$GROUP_ID"
CHECKPOINT_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID"
DATASET_DIR="${DRM_DATASET_DIR:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug300}"
SELECTION="${DRM_TTT_SELECTION_FILE:-$REMOTE_BASE/runs/drm_step200_ttt_lr_pair_20260724/selection.json}"
PRETRAIN_STEPS="${DRM_PRETRAIN_STEPS:-20000}"
PRETRAIN_BATCH="${DRM_PRETRAIN_BATCH_SIZE:-128}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-5000}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-2048}"

mkdir -p "$GROUP_ROOT" "$CHECKPOINT_ROOT"
exec > >(tee -a "$GROUP_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=online
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"

for required in "$DATASET_DIR/mixture_manifest.json" \
                "$EVAL_DATA/eval_suite_manifest.json" "$SELECTION"; do
  if [[ ! -s "$required" ]]; then
    echo "missing required artifact: $required" >&2
    exit 1
  fi
done

WINNER="$("$PYTHON_BIN" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' \
  "$SELECTION")"
case "$WINNER" in
  cosine6e5)
    TTT_LR=6e-5
    TTT_MIN_RATIO=0.1
    TTT_WARMUP=500
    ;;
  flat1e4)
    TTT_LR=1e-4
    TTT_MIN_RATIO=1.0
    TTT_WARMUP=2000
    ;;
  *)
    echo "unknown TTT schedule in $SELECTION: $WINNER" >&2
    exit 1
    ;;
esac
echo "[$(date -Is)] matched depth experiment using selected TTT schedule=$WINNER"

arm_settings() {
  local arm="$1"
  case "$arm" in
    l2c4)
      LAYERS=2
      CYCLES=4
      PRETRAIN_CONFIG=cfg_pretrain_support_idfree_w768_c4_halt_detached_lr6e5
      EVAL_CONFIG=cfg_full_ttt_airv_support_w768_c4_halt_detached_arc2_eval
      ;;
    l4c2)
      LAYERS=4
      CYCLES=2
      PRETRAIN_CONFIG=cfg_pretrain_support_idfree_w768_l4_c2_halt_detached_lr6e5
      EVAL_CONFIG=cfg_full_ttt_airv_support_w768_l4_c2_halt_detached_arc2_eval
      ;;
    *)
      echo "unknown arm: $arm" >&2
      exit 1
      ;;
  esac
  RUN_ID="${GROUP_ID}_${arm}_pretrain"
  RUN_ROOT="$GROUP_ROOT/$arm/pretrain"
  PRETRAIN_DIR="$CHECKPOINT_ROOT/pretrain/$arm"
  SOURCE="$PRETRAIN_DIR/step_$PRETRAIN_STEPS"
  ADAPT_DIR="$CHECKPOINT_ROOT/adapted/$arm"
  ADAPTED="$ADAPT_DIR/step_$TTT_STEPS"
  EVAL_DIR="$GROUP_ROOT/$arm/eval"
  METRICS="$EVAL_DIR/step_$TTT_STEPS/metrics.json"
  PROBE_ROOT="$GROUP_ROOT/$arm/batch_probes"
}

validate_pretrain() {
  [[ -s "$SOURCE" && -s "$PRETRAIN_DIR/all_config.yaml" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE" "$PRETRAIN_DIR/all_config.yaml" \
    "$LAYERS" "$CYCLES" "$PRETRAIN_STEPS" "$PRETRAIN_BATCH" <<'PY'
from pathlib import Path
import math
import sys
import torch
import yaml

checkpoint, config_path, layers, cycles, steps, batch = sys.argv[1:]
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
config = yaml.safe_load(Path(config_path).read_text())
assert int(payload["step"]) == int(steps)
assert int(config["global_batch_size"]) == int(batch)
assert int(config["arch"]["hidden_size"]) == 768
assert int(config["arch"]["L_layers"]) == int(layers)
assert int(config["arch"]["L_cycles"]) == int(cycles)
assert not bool(config["arch"]["halt_loss_backprop_to_backbone"])
assert math.isclose(float(config["lr"]), 6e-5, rel_tol=0, abs_tol=1e-12)
assert math.isclose(float(config["lr_min_ratio"]), 0.1, rel_tol=0, abs_tol=1e-12)
assert int(config["lr_warmup_steps"]) == 2000
PY
}

select_ttt_batch() {
  local batch
  for batch in 160 144 128; do
    if [[ ! -s "$PROBE_ROOT/ttt/batch_$batch/finetune_report.json" ]]; then
      SOURCE_CHECKPOINT="$SOURCE" \
      DATA_PATH="$EVAL_DATA" \
      PROBE_ROOT="$PROBE_ROOT" \
      TTT_BATCHES="$batch" \
      TTT_PROBE_STEPS=20 \
      TTT_PROBE_EPOCHS=100000 \
      TTT_COMPILE=1 \
      RUN_TTT=1 \
      RUN_INFERENCE=0 \
      PYTHON_BIN="$PYTHON_BIN" \
      DRM_EVAL_CONFIG_NAME="$EVAL_CONFIG" \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/$arm/probe" \
        bash scripts/probe_full_eval_batches.sh >&2
    fi
    if [[ -s "$PROBE_ROOT/ttt/batch_$batch/finetune_report.json" ]]; then
      echo "$batch"
      return
    fi
  done
  echo "no safe TTT batch found for arm=$arm" >&2
  return 1
}

run_arm() {
  local arm="$1"
  arm_settings "$arm"
  mkdir -p "$RUN_ROOT" "$PRETRAIN_DIR"

  if validate_pretrain; then
    echo "[$(date -Is)] arm=$arm reusing valid pretraining=$SOURCE"
  else
    if [[ -e "$SOURCE" ]]; then
      echo "invalid pretraining artifact exists: $SOURCE" >&2
      exit 1
    fi
    echo "[$(date -Is)] arm=$arm pretraining layers=$LAYERS cycles=$CYCLES"
    ROOT_DIR="$ROOT_DIR" \
    PYTHON_BIN="$PYTHON_BIN" \
    DRM_REMOTE_BASE="$REMOTE_BASE" \
    DRM_DATASET_DIR="$DATASET_DIR" \
    DRM_TOTAL_FAMILIES=2400000 \
    DRM_SEED=42 \
    DRM_RUN_ID="$RUN_ID" \
    DRM_RUN_ROOT="$RUN_ROOT" \
    DRM_CHECKPOINT_DIR="$PRETRAIN_DIR" \
    DRM_GLOBAL_BATCH_SIZE="$PRETRAIN_BATCH" \
    DRM_MAX_STEPS="$PRETRAIN_STEPS" \
    DRM_EPOCHS=1 \
    DRM_CHECKPOINT_INTERVAL=5000 \
    DRM_CONFIG_NAME="$PRETRAIN_CONFIG" \
    WANDB_RUN_ID="$RUN_ID" \
    WANDB_RESUME=allow \
      bash scripts/run_pretrain_80_15_5.sh
    validate_pretrain
  fi

  local ttt_batch
  ttt_batch="$(select_ttt_batch)"
  echo "[$(date -Is)] arm=$arm selected compiled TTT batch=$ttt_batch"

  if [[ ! -s "$ADAPT_DIR/finetune_report.json" || ! -s "$ADAPTED" ]]; then
    if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED" ]]; then
      echo "incomplete adaptation exists: $ADAPT_DIR" >&2
      exit 1
    fi
    mkdir -p "$ADAPT_DIR"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/$arm/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$EVAL_CONFIG" \
        --checkpoint "$SOURCE" \
        --data-path "$EVAL_DATA" \
        --output-dir "$ADAPT_DIR" \
        --adapt-epochs 100000 \
        --max-steps "$TTT_STEPS" \
        --log-every 50 \
        --wandb-mode online \
        --wandb-project "$WANDB_PROJECT" \
        --wandb-run-name "${GROUP_ID}_${arm}_ttt" \
        --wandb-run-id "${GROUP_ID}_${arm}_ttt" \
        "global_batch_size=$ttt_batch" \
        "lr=$TTT_LR" \
        "lr_min_ratio=$TTT_MIN_RATIO" \
        "lr_warmup_steps=$TTT_WARMUP"
  fi

  "$PYTHON_BIN" - "$ADAPT_DIR/finetune_report.json" "$SOURCE" \
    "$LAYERS" "$CYCLES" "$TTT_STEPS" "$ttt_batch" \
    "$TTT_LR" "$TTT_MIN_RATIO" "$TTT_WARMUP" <<'PY'
import json
import math
from pathlib import Path
import sys

(report_path, source, layers, cycles, steps, batch, lr, ratio, warmup) = sys.argv[1:]
report = json.loads(Path(report_path).read_text())
adapt = report["adaptation"]
config = adapt["config"]
assert report["source"]["checkpoint"] == source
assert int(adapt["optimizer_steps"]) == int(steps)
assert int(adapt["global_batch_size"]) == int(batch)
assert int(config["arch"]["L_layers"]) == int(layers)
assert int(config["arch"]["L_cycles"]) == int(cycles)
assert not bool(config["arch"]["halt_loss_backprop_to_backbone"])
assert math.isclose(float(config["lr"]), float(lr), rel_tol=0, abs_tol=1e-12)
assert math.isclose(float(config["lr_min_ratio"]), float(ratio), rel_tol=0, abs_tol=1e-12)
assert int(config["lr_warmup_steps"]) == int(warmup)
PY

  if [[ ! -s "$METRICS" ]]; then
    mkdir -p "$EVAL_DIR"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/$arm/eval" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$EVAL_CONFIG" \
        --checkpoint "$ADAPTED" \
        --output-dir "$EVAL_DIR" \
        "global_batch_size=$EVAL_BATCH" \
        "data_paths=[$EVAL_DATA]" \
        "data_paths_test=[$EVAL_DATA]"
  fi

  "$PYTHON_BIN" scripts/log_eval_metrics_wandb.py "$METRICS" \
    --project "$WANDB_PROJECT" \
    --name "${GROUP_ID}_${arm}_eval" \
    --run-id "${GROUP_ID}_${arm}_eval" \
    --group "$GROUP_ID" \
    --pretrain-step "$PRETRAIN_STEPS" \
    --branch "$arm"
}

run_arm l2c4
run_arm l4c2

"$PYTHON_BIN" - "$GROUP_ROOT" "$SELECTION" <<'PY'
import json
import os
from pathlib import Path
import sys

root, selection_path = map(Path, sys.argv[1:])
rows = {}
for arm in ("l2c4", "l4c2"):
    path = root / arm / "eval" / "step_5000" / "metrics.json"
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    rows[arm] = {
        "metrics_path": str(path),
        "pass@1": float(metrics["ARC/arc2_holdout30/pass@1"]),
        "pass@2": float(metrics["ARC/arc2_holdout30/pass@2"]),
        "pass@5": float(metrics["ARC/arc2_holdout30/pass@5"]),
        "pass@10": float(metrics["ARC/arc2_holdout30/pass@10"]),
        "pass@100": float(metrics["ARC/arc2_holdout30/pass@100"]),
        "pass@300": float(metrics["ARC/arc2_holdout30/pass@300"]),
        "dense_accuracy": float(metrics["all"]["accuracy"]),
        "exact_accuracy": float(metrics["all"]["exact_accuracy"]),
        "lm_loss": float(metrics["all"]["lm_loss"]),
    }
payload = {
    "group_id": root.name,
    "protocol": {
        "width": 768,
        "pretraining_steps": 20000,
        "pretraining_batch": 128,
        "pretraining_lr": 6e-5,
        "pretraining_halt_backprop": False,
        "ttt_steps": 5000,
        "airv_views": 300,
        "ttt_selection": json.loads(selection_path.read_text()),
    },
    "arms": rows,
}
output = root / "summary.json"
temporary = root / f".summary.json.tmp-{os.getpid()}"
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, sort_keys=True))
PY

touch "$GROUP_ROOT/COMPLETE"
echo "[$(date -Is)] matched width-768 pretrained depth experiment complete"
