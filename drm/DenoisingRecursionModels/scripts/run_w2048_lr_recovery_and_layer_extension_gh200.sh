#!/usr/bin/env bash
set -euo pipefail

# On the freed width-1280 GH200:
#   1. Re-evaluate the width-2048 step-125k checkpoint with a matched 6e-5
#      cosine TTT schedule.
#   2. Hold the peak fixed and test the winning flat/no-decay TTT shape.
#   3. Complete the fixed-eight-application layer/recurrence screen with 8x1.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
GROUP_2048="${DRM_GROUP_2048:-drm_w2048_c4_long_20260722_lr3e5_h1600k}"
CHECKPOINT_2048="$REMOTE_BASE/checkpoints/$GROUP_2048/halt_detached_after100k/step_125000"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug300}"
PAIR_ROOT="$REMOTE_BASE/runs/drm_w2048_step125k_ttt_lr_recovery_20260724"

DEPTH_GROUP="${DRM_DEPTH_GROUP:-drm_arc1_easy_depth_l8c1_ttt5k_airv32_20260724}"
DEPTH_DATA="${DRM_DEPTH_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
DEPTH_SOURCE="$REMOTE_BASE/checkpoints/$DEPTH_GROUP/sources_seed42"
DEPTH_ADAPT="$REMOTE_BASE/checkpoints/$DEPTH_GROUP/adapted_l8c1"
DEPTH_RUN="$REMOTE_BASE/runs/$DEPTH_GROUP"
PRIOR_DEPTH_RUN="$REMOTE_BASE/runs/drm_arc1_easy_halt_depth_width_ttt5k_airv32_20260723"

mkdir -p "$PAIR_ROOT" "$DEPTH_RUN"
exec > >(tee -a "$PAIR_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=online
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"

wait_for_file() {
  local path="$1" label="$2"
  until [[ -s "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 15
  done
}

validate_checkpoint() {
  local path="$1" expected_step="$2"
  "$PYTHON_BIN" - "$path" "$expected_step" <<'PY'
import sys
import torch

path, expected = sys.argv[1], int(sys.argv[2])
payload = torch.load(path, map_location="cpu", weights_only=False)
actual = int(payload.get("step", -1))
if actual != expected:
    raise SystemExit(f"{path}: expected step {expected}, found {actual}")
print(f"validated checkpoint={path} step={actual}")
PY
}

run_2048_eval() {
  local config_name="$1" branch="$2"
  local selection="$REMOTE_BASE/runs/$GROUP_2048/halt_detached_after100k/batch_probes/eval/selected.json"
  local ttt_batch=64
  local inference_batch=512
  if [[ -s "$selection" ]]; then
    ttt_batch="$("$PYTHON_BIN" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["ttt_batch"])' \
      "$selection")"
    inference_batch="$("$PYTHON_BIN" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["inference_batch"])' \
      "$selection")"
  fi
  echo "[$(date -Is)] width-2048 branch=$branch TTT batch=$ttt_batch inference batch=$inference_batch"
  DRM_LONG_GROUP_ID="$GROUP_2048" \
  DRM_EVAL_CONFIG_NAME="$config_name" \
  DRM_EVAL_DATA_PATH="$EVAL_DATA" \
  DRM_TTT_BATCH_SIZE="$ttt_batch" \
  DRM_TTT_ADAPT_EPOCHS=100000 \
  DRM_TTT_MAX_STEPS=5000 \
  DRM_EVAL_BATCH_SIZE="$inference_batch" \
  DRM_AIRV_VIEWS=300 \
  DRM_ARCH_CACHE_TAG=w2048_c4_arc2_ttt_lr_recovery \
    bash scripts/run_long_checkpoint_full_eval.sh \
      "$CHECKPOINT_2048" "$branch" 125000
}

run_l8c1() {
  local source="$DEPTH_SOURCE/w512_l8_c1/step_0"
  local checkpoint="$DEPTH_ADAPT/step_5000"
  local metrics="$DEPTH_RUN/depth_l8_c1/step_5000/metrics.json"
  local wandb_id="${DEPTH_GROUP}_depth_l8_c1"

  if [[ ! -s "$DEPTH_SOURCE/initialization_manifest.json" ]]; then
    if [[ -e "$DEPTH_SOURCE" ]]; then
      echo "incomplete depth source root exists: $DEPTH_SOURCE" >&2
      exit 1
    fi
    env DISABLE_COMPILE=1 "$PYTHON_BIN" initialize_untrained_support_variants.py \
      --data-path "$DEPTH_DATA" \
      --output-root "$DEPTH_SOURCE" \
      --seed 42 \
      --global-batch-size 160 \
      --variant w512_l8_c1=cfg_local_arc1_easy_support_w512_l8_c1_eval
  fi

  if [[ ! -s "$DEPTH_ADAPT/finetune_report.json" || ! -s "$checkpoint" ]]; then
    if [[ -e "$DEPTH_ADAPT/finetune_report.json" || -e "$checkpoint" ]]; then
      echo "incomplete depth adaptation exists: $DEPTH_ADAPT" >&2
      exit 1
    fi
    mkdir -p "$DEPTH_ADAPT"
    echo "[$(date -Is)] depth_l8_c1 TTT=5000 batch=160 halt-detached lr=1e-4 flat"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$DEPTH_RUN/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name cfg_local_arc1_easy_support_w512_l8_c1_eval \
        --checkpoint "$source" \
        --data-path "$DEPTH_DATA" \
        --output-dir "$DEPTH_ADAPT" \
        --adapt-epochs 100000 \
        --max-steps 5000 \
        --log-every 50 \
        --wandb-mode online \
        --wandb-project "$WANDB_PROJECT" \
        --wandb-run-name "${wandb_id}_ttt" \
        --wandb-run-id "${wandb_id}_ttt" \
        "global_batch_size=160" \
        "+arch.halt_loss_backprop_to_backbone=false" \
        "lr=1e-4" \
        "lr_min_ratio=1.0" \
        "lr_warmup_steps=2000"
  fi

  "$PYTHON_BIN" - "$DEPTH_ADAPT/finetune_report.json" <<'PY'
import json
import math
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
cfg = report["adaptation"]["config"]
assert report["stage"] == "full_weight_ttt"
assert int(report["adaptation"]["optimizer_steps"]) == 5000
assert int(cfg["arch"]["L_layers"]) == 8
assert int(cfg["arch"]["L_cycles"]) == 1
assert not bool(cfg["arch"]["halt_loss_backprop_to_backbone"])
assert math.isclose(float(cfg["lr"]), 1e-4, rel_tol=0, abs_tol=1e-12)
assert math.isclose(float(cfg["lr_min_ratio"]), 1.0, rel_tol=0, abs_tol=1e-12)
assert int(cfg["lr_warmup_steps"]) == 2000
PY

  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$DEPTH_RUN/depth_l8_c1"
    echo "[$(date -Is)] depth_l8_c1 AIRV-32 batch=2048"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$DEPTH_RUN/compile_cache/eval" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name cfg_local_arc1_easy_support_w512_l8_c1_eval \
        --checkpoint "$checkpoint" \
        --output-dir "$DEPTH_RUN/depth_l8_c1" \
        "global_batch_size=2048" \
        "data_paths=[$DEPTH_DATA]" \
        "data_paths_test=[$DEPTH_DATA]" \
        "+arch.halt_loss_backprop_to_backbone=false"
  fi

  "$PYTHON_BIN" scripts/log_eval_metrics_wandb.py "$metrics" \
    --project "$WANDB_PROJECT" \
    --name "${wandb_id}_eval" \
    --run-id "${wandb_id}_eval" \
    --group "$DEPTH_GROUP" \
    --pretrain-step 0 \
    --branch depth_l8_c1

  "$PYTHON_BIN" - "$metrics" "$DEPTH_ADAPT/finetune_report.json" \
    "$PRIOR_DEPTH_RUN/summary.json" "$DEPTH_RUN/summary.json" <<'PY'
import json
import os
from pathlib import Path
import sys

metrics_path, report_path, prior_path, output_path = map(Path, sys.argv[1:])
metrics = json.loads(metrics_path.read_text())["metrics"]
report = json.loads(report_path.read_text())
cfg = report["adaptation"]["config"]
new_row = {
    "arm": "depth_l8_c1",
    "width": int(cfg["arch"]["hidden_size"]),
    "layers": int(cfg["arch"]["L_layers"]),
    "recurrences": int(cfg["arch"]["L_cycles"]),
    "halt_backprop": bool(cfg["arch"]["halt_loss_backprop_to_backbone"]),
    "lr": float(cfg["lr"]),
    "lr_min_ratio": float(cfg["lr_min_ratio"]),
    "lr_warmup_steps": int(cfg["lr_warmup_steps"]),
    "pass@1": float(metrics["ARC/arc1_easy/pass@1"]),
    "pass@2": float(metrics["ARC/arc1_easy/pass@2"]),
    "pass@5": float(metrics["ARC/arc1_easy/pass@5"]),
    "pass@10": float(metrics["ARC/arc1_easy/pass@10"]),
    "pass@32": float(metrics["ARC/arc1_easy/pass@32"]),
    "dense_accuracy": float(metrics["all"]["accuracy"]),
    "ttt_seconds": float(
        report["runtime_seconds"]["training_loop_including_interval_saves"]
    ),
}
prior = json.loads(prior_path.read_text())
wanted = {"depth_l1_c8", "detached_flat1e4", "depth_l4_c2"}
matched = [row for row in prior["rows"] if row["arm"] in wanted]
matched.append(new_row)
payload = {
    "group_id": output_path.parent.name,
    "protocol": prior["protocol"],
    "purpose": "complete_fixed_eight_layer_application_depth_recurrence_sequence",
    "matched_eight_applications": matched,
    "new_row": new_row,
}
temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output_path)
print(json.dumps(new_row, sort_keys=True))
PY
}

wait_for_file "$CHECKPOINT_2048" "width-2048 step-125k checkpoint"
validate_checkpoint "$CHECKPOINT_2048" 125000
wait_for_file "$EVAL_DATA/eval_suite_manifest.json" "ARC2 holdout-30 AIRV-300 suite"
wait_for_file "$DEPTH_DATA/easy_suite_manifest.json" "ARC1 easy-24 screen dataset"
wait_for_file "$PRIOR_DEPTH_RUN/summary.json" "prior depth/width screen summary"

run_2048_eval \
  cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr6e5_cos_eval \
  halt_detached_arc2_cosine6e5_5k
run_2048_eval \
  cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr6e5_flat_eval \
  halt_detached_arc2_flat6e5_5k
touch "$PAIR_ROOT/COMPLETE"

run_l8c1
touch "$DEPTH_RUN/COMPLETE"
echo "[$(date -Is)] width-2048 LR recovery and 8x1 layer extension complete"
