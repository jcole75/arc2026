#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
SOURCE_MODEL="${CODET5_CELL_RL_SOURCE_MODEL:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned}"
TRAIN_CHALLENGES="${CODET5_CELL_RL_TRAIN_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
EVAL_CHALLENGES="${CODET5_CELL_RL_EVAL_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
EVAL_SOLUTIONS="${CODET5_CELL_RL_EVAL_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_solutions.json}"
RUN_ID="${CODET5_CELL_RL_RUN_ID:-codet5_small_postttt_cell_grpo_20260722}"
RUN_ROOT="${CODET5_CELL_RL_RUN_ROOT:-$ROOT_DIR/work/$RUN_ID}"
SEED="${CODET5_CELL_RL_SEED:-515151}"
STEPS="${CODET5_CELL_RL_STEPS:-500}"
GROUP_SIZE="${CODET5_CELL_RL_GROUP_SIZE:-4}"
HOLD_FILE="${CODET5_CELL_RL_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"

mkdir -p "$RUN_ROOT" "$(dirname "$HOLD_FILE")"
touch "$HOLD_FILE"
cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
fi

cleanup() {
  rm -f "$HOLD_FILE"
}
trap cleanup EXIT

{
  echo "run_id=$RUN_ID"
  echo "started_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "source_model=$(realpath "$SOURCE_MODEL")"
  echo "train_challenges=$(realpath "$TRAIN_CHALLENGES")"
  echo "eval_challenges=$(realpath "$EVAL_CHALLENGES")"
  echo "eval_solutions=$(realpath "$EVAL_SOLUTIONS")"
  echo "seed=$SEED"
  echo "steps=$STEPS"
  echo "milestones=100,200,300,500"
  echo "protocol=matched_sft_vs_sequence_grpo_vs_cell_token_grpo"
} | tee "$RUN_ROOT/manifest.txt"

run_grpo_arm() {
  local arm="$1" credit="$2"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment "$credit" \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$RUN_ROOT/$arm" \
    --seed "$SEED" \
    --group-size "$GROUP_SIZE" \
    --steps "$STEPS" \
    --milestones 100 200 300 500 \
    --learning-rate "${CODET5_CELL_RL_LR:-1e-6}" \
    --kl-coef "${CODET5_CELL_RL_KL_COEF:-0.01}" \
    --sft-coef "${CODET5_CELL_RL_SFT_COEF:-0.25}" \
    --global-advantage-coef "${CODET5_CELL_RL_GLOBAL_COEF:-1.0}" \
    --cell-advantage-coef "${CODET5_CELL_RL_CELL_COEF:-1.0}" \
    --wandb-run-name "${RUN_ID}_${arm}" \
    2>&1 | tee "$RUN_ROOT/${arm}.log"
}

run_sft_arm() {
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$RUN_ROOT/sft" \
    --seed "$SEED" \
    --group-size "$GROUP_SIZE" \
    --steps "$STEPS" \
    --milestones 100 200 300 500 \
    --learning-rate "${CODET5_CELL_RL_LR:-1e-6}" \
    --wandb-run-name "${RUN_ID}_sft" \
    2>&1 | tee "$RUN_ROOT/sft.log"
}

# Run the requested cell arm first so its checkpoints and support metrics are
# available earliest, then produce strictly matched sequence-GRPO and SFT arms.
run_grpo_arm cell cell
run_grpo_arm sequence sequence
run_sft_arm

for arm in cell sequence sft; do
  case "$arm" in
    cell) labels="cell_100,cell_200,cell_300,cell_500" ;;
    sequence) labels="seq_100,seq_200,seq_300,seq_500" ;;
    sft) labels="sft_100,sft_200,sft_300,sft_500" ;;
  esac
  CODET5_POSTTTT_RUN_ID="$RUN_ID" \
  CODET5_POSTTTT_RUN_ROOT="$RUN_ROOT" \
  CODET5_POSTTTT_SOURCE_MODEL="$SOURCE_MODEL" \
  CODET5_POSTTTT_GRPO_DIR="$RUN_ROOT/$arm" \
  CODET5_POSTTTT_CHALLENGES="$EVAL_CHALLENGES" \
  CODET5_POSTTTT_SOLUTIONS="$EVAL_SOLUTIONS" \
  CODET5_POSTTTT_EVAL_LABELS="$labels" \
  CODET5_POSTTTT_EVAL_SEED="$SEED" \
  CODET5_POSTTTT_EVAL_ITEMS="${CODET5_CELL_RL_EVAL_ITEMS:-10000}" \
  CODET5_POSTTTT_FINAL_STEP="$STEPS" \
  bash scripts/eval_codet5_postttt_rl_checkpoints.sh \
    > "$RUN_ROOT/eval_${arm}.log" 2>&1
done

echo "completed_at=$(date -Is)" | tee -a "$RUN_ROOT/manifest.txt"
