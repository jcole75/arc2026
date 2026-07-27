#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
SOURCE_MODEL="$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned"
CHALLENGES="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
SOLUTIONS="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json"
RUN_ID="codet5_small_alternating_10k_20260725"
RUN_ROOT="$ROOT_DIR/work/$RUN_ID"
SEED="515151"
STEPS="10000"
MILESTONES="1000 2000 5000 10000"
INFERENCE_ITEMS="1000"

mkdir -p "$RUN_ROOT/evals" "$ROOT_DIR/run_logs" "$ROOT_DIR/test_reports"
cd "$ROOT_DIR"

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
fi

echo "=========================================================================="
echo "Starting Extended 10k Alternating TTT <-> RL Experiment"
echo "Run ID: $RUN_ID"
echo "Root: $RUN_ROOT"
echo "Base Checkpoint: $SOURCE_MODEL"
echo "Steps per phase: $STEPS"
echo "Milestones: $MILESTONES"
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
  echo "milestones=$MILESTONES"
  echo "inference_items=$INFERENCE_ITEMS"
  echo "sequence=Base -> TTT-1 (10k) -> RL-1 (10k) -> TTT-2 (10k) -> RL-2 (10k) -> AIRV"
} | tee "$RUN_ROOT/manifest.txt"

# Helper for AIRV evaluation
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
      --title "CodeT5 Alternating 10k $label AIRV" \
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

# Evaluate Base Model first
evaluate_checkpoint "0_base" "$SOURCE_MODEL"

# Stage 1: TTT-1 (10,000 steps from Base)
STAGE1_DIR="$RUN_ROOT/stage1_ttt"
if [[ ! -s "$STAGE1_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 1: TTT-1 (10,000 SFT steps from Base)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE1_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones $MILESTONES \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage1_ttt.log"
fi

for m in $MILESTONES; do
  evaluate_checkpoint "stage1_ttt_step$m" "$STAGE1_DIR/step_$m"
done

# Stage 2: RL-1 (10,000 steps 4-view GRPO from Stage 1 TTT step 10000)
STAGE2_DIR="$RUN_ROOT/stage2_rl"
if [[ ! -s "$STAGE2_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 2: RL-1 (10,000 GRPO steps from Stage 1 TTT step 10000)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment cell \
    --augmentation-views 4 \
    --group-size 8 \
    --temperature 0.5 \
    --top-p 0.95 \
    --learning-rate 1e-6 \
    --kl-coef 0.01 \
    --sft-coef 0.25 \
    --global-advantage-coef 1.0 \
    --cell-advantage-coef 1.0 \
    --generalization-minimum-weight 0.5 \
    --generalization-consistency-weight 0.25 \
    --generalization-advantage-coef 1.0 \
    --policy-microbatch-size 4 \
    --rollout-preflight-steps 10 \
    --rollout-min-mapped-step-fraction 0.0 \
    --rollout-min-dimension-step-fraction 0.0 \
    --rollout-min-active-policy-step-fraction 0.0 \
    --model-path "$STAGE1_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE2_DIR" \
    --steps "$STEPS" \
    --milestones $MILESTONES \
    --seed "$SEED" \
    2>&1 | tee "$RUN_ROOT/stage2_rl.log"
fi

for m in $MILESTONES; do
  evaluate_checkpoint "stage2_rl_step$m" "$STAGE2_DIR/step_$m"
done

# Stage 3: TTT-2 (10,000 steps SFT from Stage 2 RL step 10000)
STAGE3_DIR="$RUN_ROOT/stage3_ttt"
if [[ ! -s "$STAGE3_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 3: TTT-2 (10,000 SFT steps from Stage 2 RL step 10000)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$STAGE2_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE3_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones $MILESTONES \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage3_ttt.log"
fi

for m in $MILESTONES; do
  evaluate_checkpoint "stage3_ttt_step$m" "$STAGE3_DIR/step_$m"
done

# Stage 4: RL-2 (10,000 steps 4-view GRPO from Stage 3 TTT step 10000)
STAGE4_DIR="$RUN_ROOT/stage4_rl"
if [[ ! -s "$STAGE4_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 4: RL-2 (10,000 GRPO steps from Stage 3 TTT step 10000)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment cell \
    --augmentation-views 4 \
    --group-size 8 \
    --temperature 0.5 \
    --top-p 0.95 \
    --learning-rate 1e-6 \
    --kl-coef 0.01 \
    --sft-coef 0.25 \
    --global-advantage-coef 1.0 \
    --cell-advantage-coef 1.0 \
    --generalization-minimum-weight 0.5 \
    --generalization-consistency-weight 0.25 \
    --generalization-advantage-coef 1.0 \
    --policy-microbatch-size 4 \
    --rollout-preflight-steps 10 \
    --rollout-min-mapped-step-fraction 0.0 \
    --rollout-min-dimension-step-fraction 0.0 \
    --rollout-min-active-policy-step-fraction 0.0 \
    --model-path "$STAGE3_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE4_DIR" \
    --steps "$STEPS" \
    --milestones $MILESTONES \
    --seed "$SEED" \
    2>&1 | tee "$RUN_ROOT/stage4_rl.log"
fi

for m in $MILESTONES; do
  evaluate_checkpoint "stage4_rl_step$m" "$STAGE4_DIR/step_$m"
done

echo "=========================================================================="
echo "All 10k Training and Milestone Evaluations Complete!"
echo "=========================================================================="
