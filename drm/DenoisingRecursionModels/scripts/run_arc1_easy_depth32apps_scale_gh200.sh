#!/usr/bin/env bash
set -euo pipefail

# Extend the width-512 8x4 anchor along a fixed 32-block-application curve:
# 8x4 -> 16x2 -> 32x1. The already-scheduled width-2048 step-175k evaluation
# retains priority between the 8x4 anchor and these two new arms.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_arc1_easy_l8c4}"
EVAL_175_MARKER="${DRM_175K_EVAL_MARKER:-$REMOTE_BASE/runs/drm_w2048_step175k_best_ttt_airv300_20260724/COMPLETE}"
GROUP_ID="${DRM_GROUP_ID:-drm_arc1_easy_depth32apps_scale_ttt5k_airv32_20260724}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
SOURCE_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/sources_seed42"
ADAPT_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/adapted"
GROUP_ROOT="$REMOTE_BASE/runs/$GROUP_ID"
L8C4_RUN="$REMOTE_BASE/runs/drm_arc1_easy_depth_l8c4_ttt5k_airv32_20260724"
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
    sleep 30
  done
}

wait_for_marker() {
  local path="$1" label="$2"
  until [[ -e "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 30
  done
}

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for the GH200 to become idle"
    sleep 15
  done
}

echo "[$(date -Is)] queued behind 8x4 session=$PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do sleep 30; done
wait_for_file "$L8C4_RUN/summary.json" "8x4 compute-anchor summary"
echo "[$(date -Is)] preserving priority for width-2048 step-175k ARC2 evaluation"
wait_for_marker "$EVAL_175_MARKER" "completed width-2048 step-175k evaluation"
wait_for_gpu
wait_for_file "$DATA_PATH/easy_suite_manifest.json" "ARC1 easy-24 dataset"

if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "incomplete source root exists: $SOURCE_ROOT" >&2
    exit 1
  fi
  echo "[$(date -Is)] creating seed-42 16x2 and 32x1 zero-pretraining sources"
  env DISABLE_COMPILE=1 "$PYTHON_BIN" initialize_untrained_support_variants.py \
    --data-path "$DATA_PATH" \
    --output-root "$SOURCE_ROOT" \
    --seed 42 \
    --global-batch-size "$TTT_BATCH_SIZE" \
    --variant w512_l16_c2=cfg_local_arc1_easy_support_w512_l16_c2_eval \
    --variant w512_l32_c1=cfg_local_arc1_easy_support_w512_l32_c1_eval
fi

run_arm() {
  local arm="$1" source_name="$2" config_name="$3"
  local source="$SOURCE_ROOT/$source_name/step_0"
  local adapt_dir="$ADAPT_ROOT/$arm"
  local checkpoint="$adapt_dir/step_$TTT_STEPS"
  local eval_dir="$GROUP_ROOT/$arm"
  local metrics="$eval_dir/step_$TTT_STEPS/metrics.json"
  local probe_root="$GROUP_ROOT/batch_probes/$arm"
  local wandb_id="${GROUP_ID}_${arm}"

  if [[ -s "$metrics" ]]; then
    echo "[$(date -Is)] arm=$arm already complete"
    return
  fi

  if [[ ! -s "$probe_root/ttt/batch_$TTT_BATCH_SIZE/finetune_report.json" ]]; then
    echo "[$(date -Is)] arm=$arm probing compiled TTT batch=$TTT_BATCH_SIZE"
    SOURCE_CHECKPOINT="$source" \
    DATA_PATH="$DATA_PATH" \
    PROBE_ROOT="$probe_root" \
    TTT_BATCHES="$TTT_BATCH_SIZE" \
    TTT_PROBE_STEPS=20 \
    TTT_COMPILE=1 \
    RUN_TTT=1 \
    RUN_INFERENCE=0 \
    PYTHON_BIN="$PYTHON_BIN" \
    DRM_EVAL_CONFIG_NAME="$config_name" \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/$arm/ttt" \
      bash scripts/probe_full_eval_batches.sh
  fi
  if [[ ! -s "$probe_root/ttt/batch_$TTT_BATCH_SIZE/finetune_report.json" ]]; then
    echo "arm=$arm compiled TTT batch $TTT_BATCH_SIZE failed its probe" >&2
    exit 42
  fi

  if [[ ! -s "$adapt_dir/finetune_report.json" || ! -s "$checkpoint" ]]; then
    if [[ -e "$adapt_dir/finetune_report.json" || -e "$checkpoint" ]]; then
      echo "incomplete adaptation exists: $adapt_dir" >&2
      exit 1
    fi
    mkdir -p "$adapt_dir"
    echo "[$(date -Is)] arm=$arm TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE halt-detached lr=1e-4 flat"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/$arm/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$source" \
        --data-path "$DATA_PATH" \
        --output-dir "$adapt_dir" \
        --adapt-epochs 100000 \
        --max-steps "$TTT_STEPS" \
        --log-every 50 \
        --wandb-mode online \
        --wandb-project "$WANDB_PROJECT" \
        --wandb-run-name "${wandb_id}_ttt" \
        --wandb-run-id "${wandb_id}_ttt" \
        "global_batch_size=$TTT_BATCH_SIZE" \
        "+arch.halt_loss_backprop_to_backbone=false" \
        "lr=1e-4" \
        "lr_min_ratio=1.0" \
        "lr_warmup_steps=2000"
  fi

  "$PYTHON_BIN" - "$adapt_dir/finetune_report.json" "$TTT_STEPS" \
    "$TTT_BATCH_SIZE" <<'PY'
import json
import math
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
steps, batch = map(int, sys.argv[2:])
cfg = report["adaptation"]["config"]
assert report["stage"] == "full_weight_ttt"
assert int(report["adaptation"]["optimizer_steps"]) == steps
assert int(report["adaptation"]["global_batch_size"]) == batch
assert int(cfg["arch"]["hidden_size"]) == 512
assert int(cfg["arch"]["L_layers"]) * int(cfg["arch"]["L_cycles"]) == 32
assert not bool(cfg["arch"]["halt_loss_backprop_to_backbone"])
assert math.isclose(float(cfg["lr"]), 1e-4, rel_tol=0, abs_tol=1e-12)
assert math.isclose(float(cfg["lr_min_ratio"]), 1.0, rel_tol=0, abs_tol=1e-12)
assert int(cfg["lr_warmup_steps"]) == 2000
PY

  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$eval_dir"
    echo "[$(date -Is)] arm=$arm AIRV-32 batch=$EVAL_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/$arm/eval" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$checkpoint" \
        --output-dir "$eval_dir" \
        "global_batch_size=$EVAL_BATCH_SIZE" \
        "data_paths=[$DATA_PATH]" \
        "data_paths_test=[$DATA_PATH]" \
        "+arch.halt_loss_backprop_to_backbone=false"
  fi

  "$PYTHON_BIN" scripts/log_eval_metrics_wandb.py "$metrics" \
    --project "$WANDB_PROJECT" \
    --name "${wandb_id}_eval" \
    --run-id "${wandb_id}_eval" \
    --group "$GROUP_ID" \
    --pretrain-step 0 \
    --branch "$arm"
}

run_arm depth_l16_c2 w512_l16_c2 cfg_local_arc1_easy_support_w512_l16_c2_eval
run_arm depth_l32_c1 w512_l32_c1 cfg_local_arc1_easy_support_w512_l32_c1_eval

"$PYTHON_BIN" - "$L8C4_RUN/summary.json" "$GROUP_ROOT" "$ADAPT_ROOT" \
  "$SOURCE_ROOT/initialization_manifest.json" <<'PY'
import json
import os
from pathlib import Path
import sys

l8c4_path, root, adapt_root, init_path = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    Path(sys.argv[4]),
)
rows = [json.loads(l8c4_path.read_text())["compute_expansion"]]
for arm in ("depth_l16_c2", "depth_l32_c1"):
    report = json.loads((adapt_root / arm / "finetune_report.json").read_text())
    cfg = report["adaptation"]["config"]
    actual_ttt_batch = int(report["adaptation"]["global_batch_size"])
    failed_probe_batches = [
        batch for batch in (160, 144, 128, 112, 96, 80, 64)
        if batch > actual_ttt_batch
    ]
    metrics = json.loads(
        (root / arm / "step_5000" / "metrics.json").read_text()
    )["metrics"]
    rows.append({
        "arm": arm,
        "width": int(cfg["arch"]["hidden_size"]),
        "layers": int(cfg["arch"]["L_layers"]),
        "recurrences": int(cfg["arch"]["L_cycles"]),
        "layer_applications": (
            int(cfg["arch"]["L_layers"]) * int(cfg["arch"]["L_cycles"])
        ),
        "ttt_batch": actual_ttt_batch,
        "failed_probe_batches": failed_probe_batches,
        "protocol_deviation": (
            None if not failed_probe_batches else
            f"Exact-20-update compiled probes OOMed at {failed_probe_batches}; "
            f"used batch {actual_ttt_batch}."
        ),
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
    })
rows[0].setdefault("failed_probe_batches", [160, 144])
rows[0].setdefault(
    "protocol_deviation",
    "Exact-20-update compiled probes OOMed at [160, 144]; used batch 128.",
)
manifest = json.loads(init_path.read_text())
parameters = {
    name: int(payload["dense_parameters"])
    for name, payload in manifest["variants"].items()
}
payload = {
    "group_id": root.name,
    "protocol": {
        "dataset": "arc1_easy24_aug32",
        "pretraining_steps": 0,
        "ttt_steps": 5000,
        "requested_ttt_batch": 160,
        "actual_ttt_batch_by_arm": {
            row["arm"]: row["ttt_batch"] for row in rows
        },
        "airv_views": 32,
        "seed": 42,
        "layer_applications": 32,
    },
    "rows": rows,
    "new_source_parameters": parameters,
}
path = root / "summary.json"
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY

touch "$GROUP_ROOT/COMPLETE"
echo "[$(date -Is)] fixed-32-application depth scaling complete"
