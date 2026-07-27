#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_ID="${CODET5_POSTTTT_RUN_ID:-codet5_small_postttt_grpo_20260722}"
RUN_ROOT="${CODET5_POSTTTT_RUN_ROOT:-$ROOT_DIR/work/$RUN_ID}"
SOURCE_MODEL="${CODET5_POSTTTT_SOURCE_MODEL:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned}"
CHALLENGES="${CODET5_POSTTTT_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
SOLUTIONS="${CODET5_POSTTTT_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
INFERENCE_ITEMS="${CODET5_POSTTTT_EVAL_ITEMS:-10000}"
EVAL_SEED="${CODET5_POSTTTT_EVAL_SEED:-515151}"
GRPO_DIR="${CODET5_POSTTTT_GRPO_DIR:-$RUN_ROOT/grpo}"
EVAL_LABELS="${CODET5_POSTTTT_EVAL_LABELS:-control,rl_250,rl_500,rl_1000,rl_2000}"
FINAL_STEP="${CODET5_POSTTTT_FINAL_STEP:-2000}"

mkdir -p "$RUN_ROOT/evals" "$ROOT_DIR/run_logs" "$ROOT_DIR/test_reports"
cd "$ROOT_DIR"

wait_for_training() {
  local final_checkpoint="$GRPO_DIR/step_${FINAL_STEP}/model.safetensors"
  until [[ -s "$final_checkpoint" ]]; do
    echo "[$(date -Is)] waiting for final GRPO checkpoint: $final_checkpoint"
    sleep 60
  done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; do
    echo "[$(date -Is)] final checkpoint exists; waiting for GPU training process to exit"
    sleep 30
  done
}

evaluate_one() {
  local label="$1" checkpoint="$2"
  local marker="$RUN_ROOT/evals/${label}_seed${EVAL_SEED}.complete"
  if [[ -s "$marker" ]]; then
    echo "[$(date -Is)] already complete: $label"
    return
  fi
  for required in config.json model.safetensors tokenizer.json; do
    [[ -s "$checkpoint/$required" ]] || {
      echo "missing checkpoint artifact: $checkpoint/$required" >&2
      return 1
    }
  done
  local report_prefix="${RUN_ID}_${label}_seed${EVAL_SEED}_airv${INFERENCE_ITEMS}"
  local started_at
  started_at="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "[$(date -Is)] evaluating label=$label checkpoint=$checkpoint seed=$EVAL_SEED items=$INFERENCE_ITEMS"
  env \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    WANDB_MODE=disabled \
    CUDA_VISIBLE_DEVICES=0 \
    PYTHONPATH="$ROOT_DIR" \
    MODEL_CONFIG_MODULES=src.modules.config.model_configs.codet5_small_airv_decode_only \
    ARC_DATA_PATH="$CHALLENGES" \
    DATA_PATH="$CHALLENGES" \
    TEST_MODE=1 \
    ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
    TEST_MODE_SAMPLE_SEED="$EVAL_SEED" \
    TEST_MODE_NUM_TASKS=100 \
    TOTAL_TIME_MINUTES=720 \
    BUFFER_TIME_MINUTES=10 \
    SE=1 \
    GROUP_SIZE=100 \
    GLOBAL_TTT_ENABLED=false \
    TEST_MODE_TTT_ITEMS=0 \
    TEST_MODE_INFERENCE_ITEMS="$INFERENCE_ITEMS" \
    CODET5_AIRV_DECODE_INFERENCE_ITEMS="$INFERENCE_ITEMS" \
    CODET5_SMALL_MODEL_PATH="$checkpoint" \
    PRESERVE_FINETUNED_MODEL=true \
    CODET5_EVAL_BATCH_SIZE=16 \
    CODET5_PREVIEW_INTERVAL_BATCHES=0 \
    CODET5_LBR_ENABLED=0 \
    CODET5_GENERATION_MODE=standard \
    CODET5_LEGACY_METADATA_ENABLED=false \
    CODET5_GRID_FEATURES_ENABLED=false \
    CODET5_DIFFERENCE_MAP_ENABLED=false \
    CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false \
    CODET5_SYMBOLIC_FILTERS_ENABLED=false \
    SIDECARRANK_AIRV_ENABLED=false \
    "$PYTHON_BIN" -m src.main_implicit_grid_search --max-combinations 1 \
      --report-prefix "$report_prefix" \
      --title "CodeT5 post-TTT RL $label matched AIRV" \
      --run-title "${RUN_ID}_${label}"

  "$PYTHON_BIN" - "$ROOT_DIR" "$RUN_ROOT" "$label" "$report_prefix" "$started_at" "$EVAL_SEED" <<'PY'
import json
from pathlib import Path
import sys

root, run_root, label, prefix, started_at, eval_seed = sys.argv[1:]
reports = sorted(
    Path(root, "test_reports").glob(f"{prefix}*.json"),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)
if not reports:
    raise SystemExit(f"no report found for {prefix}")
payload = {
    "label": label,
    "report": str(reports[0]),
    "started_at": started_at,
}
marker = Path(run_root, "evals", f"{label}_seed{eval_seed}.complete")
marker.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
PY
}

expected_solutions="${CHALLENGES/challenges/solutions}"
[[ "$(realpath "$expected_solutions")" == "$(realpath "$SOLUTIONS")" ]] || {
  echo "configured solution mismatch: derived=$expected_solutions explicit=$SOLUTIONS" >&2
  exit 2
}
[[ -s "$CHALLENGES" && -s "$SOLUTIONS" ]] || {
  echo "missing challenge or solution file: $CHALLENGES $SOLUTIONS" >&2
  exit 2
}
echo "[$(date -Is)] resolved_eval challenge=$(realpath "$CHALLENGES") solution=$(realpath "$SOLUTIONS") seed=$EVAL_SEED labels=$EVAL_LABELS"

wait_for_training
IFS=',' read -r -a labels <<< "$EVAL_LABELS"
for label in "${labels[@]}"; do
  case "$label" in
    control) evaluate_one control "$SOURCE_MODEL" ;;
    rl_*|cell_*|seq_*|sft_*)
      step="${label##*_}"
      [[ "$step" =~ ^[0-9]+$ ]] || { echo "invalid checkpoint label: $label" >&2; exit 2; }
      evaluate_one "$label" "$GRPO_DIR/step_$step"
      ;;
    *) echo "unknown evaluation label: $label" >&2; exit 2 ;;
  esac
done

echo "[$(date -Is)] all matched CodeT5 post-TTT RL AIRV evaluations complete"
