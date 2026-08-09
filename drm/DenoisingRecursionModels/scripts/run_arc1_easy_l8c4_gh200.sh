#!/usr/bin/env bash
set -euo pipefail

# Follow the matched 8x1 boundary test with an 8-layer/4-recurrence compute
# expansion. This is intentionally not a fixed-application comparison: 8x4
# executes 32 block applications versus eight for 1x8/2x4/4x2/8x1.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_w2048_lr_recovery_l8c1}"
GROUP_ID="${DRM_GROUP_ID:-drm_arc1_easy_depth_l8c4_ttt5k_airv32_20260724}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
SOURCE_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/sources_seed42"
ADAPT_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/adapted_l8c4"
GROUP_ROOT="$REMOTE_BASE/runs/$GROUP_ID"
PRIOR_DEPTH_RUN="$REMOTE_BASE/runs/drm_arc1_easy_halt_depth_width_ttt5k_airv32_20260723"
L8C1_RUN="$REMOTE_BASE/runs/drm_arc1_easy_depth_l8c1_ttt5k_airv32_20260724"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-5000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-2048}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
exec > >(tee -a "$GROUP_ROOT/orchestrator.log") 2>&1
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

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for the GH200 to become idle"
    sleep 15
  done
}

echo "[$(date -Is)] queued behind session=$PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do sleep 30; done
wait_for_gpu
wait_for_file "$DATA_PATH/easy_suite_manifest.json" "ARC1 easy-24 dataset"
wait_for_file "$PRIOR_DEPTH_RUN/summary.json" "prior depth/width summary"
wait_for_file "$L8C1_RUN/summary.json" "8x1 depth-extension summary"

if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "incomplete source root exists: $SOURCE_ROOT" >&2
    exit 1
  fi
  echo "[$(date -Is)] creating seed-42 width-512 8x4 zero-pretraining source"
  env DISABLE_COMPILE=1 "$PYTHON_BIN" initialize_untrained_support_variants.py \
    --data-path "$DATA_PATH" \
    --output-root "$SOURCE_ROOT" \
    --seed 42 \
    --global-batch-size "$TTT_BATCH_SIZE" \
    --variant w512_l8_c4=cfg_local_arc1_easy_support_w512_l8_c4_eval
fi

SOURCE="$SOURCE_ROOT/w512_l8_c4/step_0"
CHECKPOINT="$ADAPT_ROOT/step_$TTT_STEPS"
EVAL_DIR="$GROUP_ROOT/depth_l8_c4"
METRICS="$EVAL_DIR/step_$TTT_STEPS/metrics.json"
WANDB_ID="${GROUP_ID}_depth_l8_c4"
PROBE_ROOT="$GROUP_ROOT/batch_probe_b${TTT_BATCH_SIZE}"

if [[ ! -s "$PROBE_ROOT/ttt/batch_$TTT_BATCH_SIZE/finetune_report.json" ]]; then
  echo "[$(date -Is)] probing compiled TTT batch=$TTT_BATCH_SIZE for 20 real updates"
  SOURCE_CHECKPOINT="$SOURCE" \
  DATA_PATH="$DATA_PATH" \
  PROBE_ROOT="$PROBE_ROOT" \
  TTT_BATCHES="$TTT_BATCH_SIZE" \
  TTT_PROBE_STEPS=20 \
  TTT_COMPILE=1 \
  RUN_TTT=1 \
  RUN_INFERENCE=0 \
  PYTHON_BIN="$PYTHON_BIN" \
  DRM_EVAL_CONFIG_NAME=cfg_local_arc1_easy_support_w512_l8_c4_eval \
  TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt" \
    bash scripts/probe_full_eval_batches.sh
fi
if [[ ! -s "$PROBE_ROOT/ttt/batch_$TTT_BATCH_SIZE/finetune_report.json" ]]; then
  echo "compiled width-512 8x4 TTT batch $TTT_BATCH_SIZE failed its probe" >&2
  exit 42
fi

if [[ ! -s "$ADAPT_ROOT/finetune_report.json" || ! -s "$CHECKPOINT" ]]; then
  if [[ -e "$ADAPT_ROOT/finetune_report.json" || -e "$CHECKPOINT" ]]; then
    echo "incomplete adaptation exists: $ADAPT_ROOT" >&2
    exit 1
  fi
  echo "[$(date -Is)] depth_l8_c4 TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE halt-detached lr=1e-4 flat"
  env -u DISABLE_COMPILE \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name cfg_local_arc1_easy_support_w512_l8_c4_eval \
      --checkpoint "$SOURCE" \
      --data-path "$DATA_PATH" \
      --output-dir "$ADAPT_ROOT" \
      --adapt-epochs 100000 \
      --max-steps "$TTT_STEPS" \
      --log-every 50 \
      --wandb-mode online \
      --wandb-project "$WANDB_PROJECT" \
      --wandb-run-name "${WANDB_ID}_ttt" \
      --wandb-run-id "${WANDB_ID}_ttt" \
      "global_batch_size=$TTT_BATCH_SIZE" \
      "+arch.halt_loss_backprop_to_backbone=false" \
      "lr=1e-4" \
      "lr_min_ratio=1.0" \
      "lr_warmup_steps=2000"
fi

"$PYTHON_BIN" - "$ADAPT_ROOT/finetune_report.json" "$TTT_STEPS" \
  "$TTT_BATCH_SIZE" <<'PY'
import json
import math
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
steps, batch = map(int, sys.argv[2:])
cfg = report["adaptation"]["config"]
actual_ttt_batch = int(report["adaptation"]["global_batch_size"])
assert report["stage"] == "full_weight_ttt"
assert int(report["adaptation"]["optimizer_steps"]) == steps
assert int(report["adaptation"]["global_batch_size"]) == batch
assert int(cfg["arch"]["hidden_size"]) == 512
assert int(cfg["arch"]["L_layers"]) == 8
assert int(cfg["arch"]["L_cycles"]) == 4
assert not bool(cfg["arch"]["halt_loss_backprop_to_backbone"])
assert math.isclose(float(cfg["lr"]), 1e-4, rel_tol=0, abs_tol=1e-12)
assert math.isclose(float(cfg["lr_min_ratio"]), 1.0, rel_tol=0, abs_tol=1e-12)
assert int(cfg["lr_warmup_steps"]) == 2000
PY

if [[ ! -s "$METRICS" ]]; then
  mkdir -p "$EVAL_DIR"
  echo "[$(date -Is)] depth_l8_c4 AIRV-32 batch=$EVAL_BATCH_SIZE"
  env -u DISABLE_COMPILE \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/eval" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name cfg_local_arc1_easy_support_w512_l8_c4_eval \
      --checkpoint "$CHECKPOINT" \
      --output-dir "$EVAL_DIR" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "+arch.halt_loss_backprop_to_backbone=false"
fi

"$PYTHON_BIN" scripts/log_eval_metrics_wandb.py "$METRICS" \
  --project "$WANDB_PROJECT" \
  --name "${WANDB_ID}_eval" \
  --run-id "${WANDB_ID}_eval" \
  --group "$GROUP_ID" \
  --pretrain-step 0 \
  --branch depth_l8_c4

"$PYTHON_BIN" - "$METRICS" "$ADAPT_ROOT/finetune_report.json" \
  "$PRIOR_DEPTH_RUN/summary.json" "$L8C1_RUN/summary.json" \
  "$GROUP_ROOT/summary.json" <<'PY'
import json
import os
from pathlib import Path
import sys

metrics_path, report_path, prior_path, l8c1_path, output_path = map(
    Path, sys.argv[1:]
)
metrics = json.loads(metrics_path.read_text())["metrics"]
report = json.loads(report_path.read_text())
cfg = report["adaptation"]["config"]
actual_ttt_batch = int(report["adaptation"]["global_batch_size"])
new_row = {
    "arm": "depth_l8_c4",
    "width": int(cfg["arch"]["hidden_size"]),
    "layers": int(cfg["arch"]["L_layers"]),
    "recurrences": int(cfg["arch"]["L_cycles"]),
    "layer_applications": (
        int(cfg["arch"]["L_layers"]) * int(cfg["arch"]["L_cycles"])
    ),
    "ttt_batch": actual_ttt_batch,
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
l8c1 = json.loads(l8c1_path.read_text())["new_row"]
wanted = {"depth_l1_c8", "detached_flat1e4", "depth_l4_c2"}
fixed_eight = [row for row in prior["rows"] if row["arm"] in wanted]
fixed_eight.append(l8c1)
payload = {
    "group_id": output_path.parent.name,
    "protocol": {**prior["protocol"], "ttt_batch": actual_ttt_batch},
    "protocol_deviation": (
        None if actual_ttt_batch == 160 else
        (
            "Compiled TTT batch 160 OOMed; used batch 144 after a "
            "successful 20-update compiled probe."
            if actual_ttt_batch == 144 else
            "Compiled TTT batches 160 and 144 OOMed; used the recorded "
            "smaller batch after a successful 20-update compiled probe."
        )
    ),
    "comparison_note": (
        "8x4 executes 32 block applications and is a compute expansion, "
        "not part of the matched-eight-application depth series"
    ),
    "matched_eight_applications": fixed_eight,
    "compute_expansion": new_row,
}
temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output_path)
print(json.dumps(new_row, sort_keys=True))
PY

touch "$GROUP_ROOT/COMPLETE"
echo "[$(date -Is)] width-512 8x4 TTT/AIRV test complete"
