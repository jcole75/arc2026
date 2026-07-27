#!/usr/bin/env bash
set -euo pipefail

# Zero-pretraining screen queued behind the paired long-checkpoint evaluations.
# Phase 1 calibrates halt-gradient treatment and TTT LR. Phase 2 separates
# physical layer count from recurrent reuse at matched layer applications.
# Phase 3 measures width with the current two-layer/four-recurrence structure.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_w1280_stop175_eval_pair}"
GROUP_ID="${DRM_GROUP_ID:-drm_arc1_easy_halt_depth_width_ttt5k_airv32_20260723}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
SOURCE_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/sources_seed42"
ADAPT_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/adapted"
GROUP_ROOT="$REMOTE_BASE/runs/$GROUP_ID"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-5000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-100000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-2048}"
LOG_FILE="$GROUP_ROOT/orchestrator.log"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=online
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"

echo "[$(date -Is)] waiting for paired checkpoint evaluations: $PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do sleep 30; done

if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "incomplete source root exists: $SOURCE_ROOT" >&2
    exit 1
  fi
  echo "[$(date -Is)] creating matched seed-42 zero-pretraining sources"
  env DISABLE_COMPILE=1 "$PYTHON_BIN" initialize_untrained_support_variants.py \
    --data-path "$DATA_PATH" \
    --output-root "$SOURCE_ROOT" \
    --seed 42 \
    --global-batch-size "$TTT_BATCH_SIZE" \
    --variant w512_l2_c4=cfg_local_arc1_easy_support_eval \
    --variant w512_l1_c8=cfg_local_arc1_easy_support_w512_l1_c8_eval \
    --variant w512_l4_c2=cfg_local_arc1_easy_support_w512_l4_c2_eval \
    --variant w512_l1_c4=cfg_local_arc1_easy_support_w512_l1_c4_eval \
    --variant w512_l2_c2=cfg_local_arc1_easy_support_eval_w512_c2 \
    --variant w256_l2_c4=cfg_local_arc1_easy_support_w256_c4_eval \
    --variant w384_l2_c4=cfg_local_arc1_easy_support_w384_c4_eval \
    --variant w768_l2_c4=cfg_local_arc1_easy_support_w768_c4_eval \
    --variant w1024_l2_c4=cfg_local_arc1_easy_support_w1024_c4_eval
fi

run_arm() {
  local arm="$1" source_name="$2" config_name="$3" halt_backprop="$4"
  local peak_lr="$5" min_ratio="$6" warmup="$7"
  local source="$SOURCE_ROOT/$source_name/step_0"
  local adapt_dir="$ADAPT_ROOT/$arm"
  local checkpoint="$adapt_dir/step_$TTT_STEPS"
  local eval_dir="$GROUP_ROOT/$arm"
  local metrics="$eval_dir/step_$TTT_STEPS/metrics.json"
  local wandb_id="${GROUP_ID}_${arm}_ttt"

  if [[ -s "$metrics" ]]; then
    echo "[$(date -Is)] arm=$arm already complete"
    return
  fi
  if [[ ! -s "$source" ]]; then
    echo "missing source: $source" >&2
    exit 1
  fi
  if [[ ! -s "$adapt_dir/finetune_report.json" || ! -s "$checkpoint" ]]; then
    if [[ -e "$adapt_dir/finetune_report.json" || -e "$checkpoint" ]]; then
      echo "incomplete adaptation exists: $adapt_dir" >&2
      exit 1
    fi
    mkdir -p "$adapt_dir"
    echo "[$(date -Is)] arm=$arm TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE halt_backprop=$halt_backprop lr=$peak_lr->$min_ratio warmup=$warmup"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$source" \
        --data-path "$DATA_PATH" \
        --output-dir "$adapt_dir" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every 50 \
        --wandb-mode online \
        --wandb-project "$WANDB_PROJECT" \
        --wandb-run-name "$wandb_id" \
        --wandb-run-id "$wandb_id" \
        "global_batch_size=$TTT_BATCH_SIZE" \
        "+arch.halt_loss_backprop_to_backbone=$halt_backprop" \
        "lr=$peak_lr" \
        "lr_min_ratio=$min_ratio" \
        "lr_warmup_steps=$warmup"
  fi

  "$PYTHON_BIN" - "$adapt_dir/finetune_report.json" "$TTT_STEPS" \
    "$halt_backprop" "$peak_lr" "$min_ratio" "$warmup" <<'PY'
import json
import math
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
steps = int(sys.argv[2])
halt = sys.argv[3] == "true"
lr, ratio, warmup = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
cfg = report["adaptation"]["config"]
assert report["stage"] == "full_weight_ttt"
assert int(report["adaptation"]["optimizer_steps"]) == steps
assert bool(cfg["arch"]["halt_loss_backprop_to_backbone"]) is halt
assert math.isclose(float(cfg["lr"]), lr, rel_tol=0, abs_tol=1e-12)
assert math.isclose(float(cfg["lr_min_ratio"]), ratio, rel_tol=0, abs_tol=1e-12)
assert int(cfg["lr_warmup_steps"]) == warmup
PY

  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$eval_dir"
    echo "[$(date -Is)] arm=$arm AIRV-32 batch=$EVAL_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/eval" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$checkpoint" \
        --output-dir "$eval_dir" \
        "global_batch_size=$EVAL_BATCH_SIZE" \
        "data_paths=[$DATA_PATH]" \
        "data_paths_test=[$DATA_PATH]" \
        "+arch.halt_loss_backprop_to_backbone=$halt_backprop"
  fi

  "$PYTHON_BIN" scripts/log_eval_metrics_wandb.py "$metrics" \
    --project "$WANDB_PROJECT" \
    --name "${GROUP_ID}_${arm}_eval" \
    --run-id "${GROUP_ID}_${arm}_eval" \
    --group "$GROUP_ID" \
    --pretrain-step 0 \
    --branch "$arm"
}

# Phase 1: isolate the historical attached-halt recipe, halt detachment, and
# the two width-safe cosine candidates.
run_arm attached_flat1e4 w512_l2_c4 cfg_local_arc1_easy_support_eval true 1e-4 1.0 2000
run_arm detached_flat1e4 w512_l2_c4 cfg_local_arc1_easy_support_eval false 1e-4 1.0 2000
run_arm detached_cos6e5 w512_l2_c4 cfg_local_arc1_easy_support_eval false 6e-5 0.1 500
run_arm detached_cos3e5 w512_l2_c4 cfg_local_arc1_easy_support_eval false 3e-5 0.1 500

"$PYTHON_BIN" - "$GROUP_ROOT" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
recipes = {
    "detached_flat1e4": (1e-4, 1.0, 2000),
    "detached_cos6e5": (6e-5, 0.1, 500),
    "detached_cos3e5": (3e-5, 0.1, 500),
}
rows = []
for arm, recipe in recipes.items():
    payload = json.loads(
        (root / arm / "step_5000" / "metrics.json").read_text()
    )
    metrics = payload["metrics"]
    row = {
        "arm": arm,
        "lr": recipe[0],
        "lr_min_ratio": recipe[1],
        "lr_warmup_steps": recipe[2],
        "pass@1": float(metrics["ARC/arc1_easy/pass@1"]),
        "pass@2": float(metrics["ARC/arc1_easy/pass@2"]),
        "pass@10": float(metrics["ARC/arc1_easy/pass@10"]),
        "pass@32": float(metrics["ARC/arc1_easy/pass@32"]),
        "dense_accuracy": float(metrics["all"]["accuracy"]),
    }
    rows.append(row)
winner = max(
    rows,
    key=lambda r: (
        r["pass@2"],
        r["pass@1"],
        r["pass@32"],
        r["pass@10"],
        r["dense_accuracy"],
    ),
)
output = {"selection_rule": "pass2_pass1_pass32_pass10_dense", "rows": rows, "winner": winner}
path = root / "selected_detached_schedule.json"
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(winner, sort_keys=True))
PY

read -r WIN_LR WIN_RATIO WIN_WARMUP < <(
  "$PYTHON_BIN" -c \
    'import json,sys; w=json.load(open(sys.argv[1]))["winner"]; print(w["lr"], w["lr_min_ratio"], w["lr_warmup_steps"])' \
    "$GROUP_ROOT/selected_detached_schedule.json"
)

# Phase 2: compare distinct depth and recurrent reuse. The first two new arms
# and the existing 2x4 baseline each perform eight layer applications.
run_arm depth_l1_c8 w512_l1_c8 cfg_local_arc1_easy_support_w512_l1_c8_eval false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"
run_arm depth_l4_c2 w512_l4_c2 cfg_local_arc1_easy_support_w512_l4_c2_eval false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"
run_arm depth_l1_c4 w512_l1_c4 cfg_local_arc1_easy_support_w512_l1_c4_eval false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"
run_arm depth_l2_c2 w512_l2_c2 cfg_local_arc1_easy_support_eval_w512_c2 false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"

# Phase 3: independent width screen under the current 2-layer/4-recurrence
# structure and the selected detached schedule.
run_arm width_w256 w256_l2_c4 cfg_local_arc1_easy_support_w256_c4_eval false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"
run_arm width_w384 w384_l2_c4 cfg_local_arc1_easy_support_w384_c4_eval false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"
run_arm width_w768 w768_l2_c4 cfg_local_arc1_easy_support_w768_c4_eval false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"
run_arm width_w1024 w1024_l2_c4 cfg_local_arc1_easy_support_w1024_c4_eval false "$WIN_LR" "$WIN_RATIO" "$WIN_WARMUP"

"$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$SOURCE_ROOT" <<'PY'
import json
import os
from pathlib import Path
import sys

root, adapt_root, source_root = map(Path, sys.argv[1:])
arms = [
    "attached_flat1e4", "detached_flat1e4", "detached_cos6e5",
    "detached_cos3e5", "depth_l1_c8", "depth_l4_c2", "depth_l1_c4",
    "depth_l2_c2", "width_w256", "width_w384", "width_w768", "width_w1024",
]
rows = []
for arm in arms:
    metrics_path = root / arm / "step_5000" / "metrics.json"
    report_path = adapt_root / arm / "finetune_report.json"
    metrics = json.loads(metrics_path.read_text())["metrics"]
    report = json.loads(report_path.read_text())
    cfg = report["adaptation"]["config"]
    rows.append({
        "arm": arm,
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
        "ttt_seconds": float(report["runtime_seconds"]["training_loop_including_interval_saves"]),
    })
summary = {
    "group_id": root.name,
    "protocol": {
        "dataset": "arc1_easy24_aug32",
        "pretraining_steps": 0,
        "ttt_steps": 5000,
        "ttt_batch": 160,
        "airv_views": 32,
        "seed": 42,
    },
    "selected_schedule": json.loads((root / "selected_detached_schedule.json").read_text()),
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY

touch "$GROUP_ROOT/COMPLETE"
echo "[$(date -Is)] halt/depth/width screen complete: $GROUP_ROOT/summary.json"
