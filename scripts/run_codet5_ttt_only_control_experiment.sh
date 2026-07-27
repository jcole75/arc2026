#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
SOURCE_MODEL="$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned"
CHALLENGES="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
SOLUTIONS="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json"
RUN_ID="codet5_small_ttt_only_control_20260725"
RUN_ROOT="$ROOT_DIR/work/$RUN_ID"
SEED="515151"
STEPS="100"
INFERENCE_ITEMS="1000"

mkdir -p "$RUN_ROOT/evals" "$ROOT_DIR/run_logs" "$ROOT_DIR/test_reports"
cd "$ROOT_DIR"

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
fi

echo "=========================================================================="
echo "Starting Pure TTT Control Experiment (Replacing RL with TTT)"
echo "Run ID: $RUN_ID"
echo "Root: $RUN_ROOT"
echo "Base Checkpoint: $SOURCE_MODEL"
echo "Sequence: Base -> TTT-100 -> TTT-200 -> TTT-300 -> TTT-400 -> AIRV"
echo "=========================================================================="

{
  echo "run_id=$RUN_ID"
  echo "started_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "source_model=$(realpath "$SOURCE_MODEL")"
  echo "challenges=$(realpath "$CHALLENGES")"
  echo "solutions=$(realpath "$SOLUTIONS")"
  echo "seed=$SEED"
  echo "steps_per_phase=$STEPS"
  echo "inference_items=$INFERENCE_ITEMS"
  echo "protocol=pure_ttt_control_100_200_300_400_steps"
} | tee "$RUN_ROOT/manifest.txt"

# Stage 1: TTT-100 (SFT 100 steps from Base)
STAGE1_DIR="$RUN_ROOT/stage1_ttt100"
if [[ ! -s "$STAGE1_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 1: TTT-100 (100 steps from Base)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE1_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage1_ttt100.log"
else
  echo "[$(date -Is)] Stage 1: TTT-100 already complete."
fi

# Stage 2: TTT-200 (SFT 100 steps from TTT-100 -> total 200 TTT steps)
STAGE2_DIR="$RUN_ROOT/stage2_ttt200"
if [[ ! -s "$STAGE2_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 2: TTT-200 (100 steps from TTT-100)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$STAGE1_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE2_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage2_ttt200.log"
else
  echo "[$(date -Is)] Stage 2: TTT-200 already complete."
fi

# Stage 3: TTT-300 (SFT 100 steps from TTT-200 -> total 300 TTT steps)
STAGE3_DIR="$RUN_ROOT/stage3_ttt300"
if [[ ! -s "$STAGE3_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 3: TTT-300 (100 steps from TTT-200)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$STAGE2_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE3_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage3_ttt300.log"
else
  echo "[$(date -Is)] Stage 3: TTT-300 already complete."
fi

# Stage 4: TTT-400 (SFT 100 steps from TTT-300 -> total 400 TTT steps)
STAGE4_DIR="$RUN_ROOT/stage4_ttt400"
if [[ ! -s "$STAGE4_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 4: TTT-400 (100 steps from TTT-300)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$STAGE3_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE4_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage4_ttt400.log"
else
  echo "[$(date -Is)] Stage 4: TTT-400 already complete."
fi

echo "=========================================================================="
echo "Training stages complete. Launching AIRV Evaluation on all TTT Control Checkpoints."
echo "=========================================================================="

evaluate_checkpoint() {
  local label="$1" checkpoint="$2"
  local marker="$RUN_ROOT/evals/${label}_seed${SEED}.complete"
  if [[ -s "$marker" ]]; then
    echo "[$(date -Is)] Evaluation already complete for $label"
    return
  fi

  local report_prefix="${RUN_ID}_${label}_seed${SEED}_airv${INFERENCE_ITEMS}"
  local started_at
  started_at="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "[$(date -Is)] Evaluating $label at checkpoint: $checkpoint"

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
    TEST_MODE_SAMPLE_SEED="$SEED" \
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
      --title "CodeT5 TTT-Only Control $label AIRV" \
      --run-title "${RUN_ID}_${label}"

  "$PYTHON_BIN" - "$ROOT_DIR" "$RUN_ROOT" "$label" "$report_prefix" "$started_at" "$SEED" <<'PY'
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
print(f"Recorded evaluation for {label}: {reports[0]}")
PY
}

evaluate_checkpoint "ctrl_ttt100" "$STAGE1_DIR/step_$STEPS"
evaluate_checkpoint "ctrl_ttt200" "$STAGE2_DIR/step_$STEPS"
evaluate_checkpoint "ctrl_ttt300" "$STAGE3_DIR/step_$STEPS"
evaluate_checkpoint "ctrl_ttt400" "$STAGE4_DIR/step_$STEPS"

echo "=========================================================================="
echo "Control evaluations complete."
echo "=========================================================================="
