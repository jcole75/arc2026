#!/usr/bin/env bash
set -euo pipefail

# On the reclaimed GH200:
#   1. Compare cosine 6e-5 and flat 1e-4 TTT on width-2048 step 200k.
#   2. Select by pass@2, pass@1, pass@300, then dense accuracy.
#   3. Evaluate width-1280 step 200k with the selected schedule.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PAIR_ID="${DRM_PAIR_ID:-drm_step200_ttt_lr_pair_20260724}"
PAIR_ROOT="$REMOTE_BASE/runs/$PAIR_ID"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug300}"

GROUP_2048="${DRM_GROUP_2048:-drm_w2048_c4_long_20260722_lr3e5_h1600k}"
CHECKPOINT_2048="$REMOTE_BASE/checkpoints/$GROUP_2048/halt_detached_after100k/step_200000"
GROUP_1280="${DRM_GROUP_1280:-drm_w1280_c4_long_2week_20260721}"
CHECKPOINT_1280="$REMOTE_BASE/checkpoints/$GROUP_1280/halt_detached_replay75k/step_200000"

mkdir -p "$PAIR_ROOT"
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
    sleep 30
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

run_eval() {
  local group="$1" checkpoint="$2" config="$3" branch="$4"
  local ttt_batch="$5" eval_batch="$6" arch_tag="$7"
  DRM_LONG_GROUP_ID="$group" \
  DRM_EVAL_CONFIG_NAME="$config" \
  DRM_EVAL_DATA_PATH="$EVAL_DATA" \
  DRM_TTT_BATCH_SIZE="$ttt_batch" \
  DRM_TTT_ADAPT_EPOCHS=100000 \
  DRM_TTT_MAX_STEPS=5000 \
  DRM_EVAL_BATCH_SIZE="$eval_batch" \
  DRM_AIRV_VIEWS=300 \
  DRM_ARCH_CACHE_TAG="$arch_tag" \
    bash scripts/run_long_checkpoint_full_eval.sh \
      "$checkpoint" "$branch" 200000
}

wait_for_file "$CHECKPOINT_2048" "width-2048 step-200k checkpoint"
wait_for_file "$CHECKPOINT_1280" "width-1280 step-200k checkpoint"
wait_for_file "$EVAL_DATA/eval_suite_manifest.json" "ARC2 holdout30 AIRV-300 suite"
validate_checkpoint "$CHECKPOINT_2048" 200000
validate_checkpoint "$CHECKPOINT_1280" 200000

echo "[$(date -Is)] width-2048 step-200k cosine-6e-5 TTT"
run_eval \
  "$GROUP_2048" "$CHECKPOINT_2048" \
  cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr6e5_cos_eval \
  halt_detached_arc2_cosine6e5_5k 64 512 w2048_c4_step200_lr_pair

echo "[$(date -Is)] width-2048 step-200k flat-1e-4 TTT"
run_eval \
  "$GROUP_2048" "$CHECKPOINT_2048" \
  cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr1e4_flat_eval \
  halt_detached_arc2_flat1e4_5k 64 512 w2048_c4_step200_lr_pair

COS_METRICS="$REMOTE_BASE/runs/$GROUP_2048/evals/halt_detached_arc2_cosine6e5_5k/step_200000/step_5000/metrics.json"
FLAT_METRICS="$REMOTE_BASE/runs/$GROUP_2048/evals/halt_detached_arc2_flat1e4_5k/step_200000/step_5000/metrics.json"
SELECTION="$PAIR_ROOT/selection.json"
"$PYTHON_BIN" - "$COS_METRICS" "$FLAT_METRICS" "$SELECTION" <<'PY'
import json
import os
from pathlib import Path
import sys

cos_path, flat_path, output_path = map(Path, sys.argv[1:])

def row(name, path):
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    return {
        "schedule": name,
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

rows = [row("cosine6e5", cos_path), row("flat1e4", flat_path)]
ranking = ("pass@2", "pass@1", "pass@300", "dense_accuracy")
winner = max(rows, key=lambda item: tuple(item[key] for key in ranking))
payload = {
    "checkpoint": "width-2048-step-200000",
    "selection_order": list(ranking),
    "rows": rows,
    "winner": winner["schedule"],
}
temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output_path)
print(json.dumps(payload, sort_keys=True))
PY

WINNER="$("$PYTHON_BIN" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' \
  "$SELECTION")"
case "$WINNER" in
  cosine6e5)
    CONFIG_1280=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
    BRANCH_1280=halt_detached_arc2_selected_cosine6e5_5k
    ;;
  flat1e4)
    CONFIG_1280=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_lr1e4_flat_eval
    BRANCH_1280=halt_detached_arc2_selected_flat1e4_5k
    ;;
  *)
    echo "unknown selected schedule: $WINNER" >&2
    exit 1
    ;;
esac

echo "[$(date -Is)] selected schedule=$WINNER; evaluating width-1280 step-200k"
run_eval \
  "$GROUP_1280" "$CHECKPOINT_1280" \
  "$CONFIG_1280" "$BRANCH_1280" 160 1024 w1280_c4_step200_selected

touch "$PAIR_ROOT/COMPLETE"
echo "[$(date -Is)] step-200k TTT LR pair and selected width-1280 evaluation complete"
