#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
SOURCE_MODEL="${CODET5_CROSS_SOURCE_MODEL:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned}"
TRAIN_CHALLENGES="${CODET5_CROSS_TRAIN_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
EVAL_CHALLENGES="${CODET5_CROSS_EVAL_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
EVAL_SOLUTIONS="${CODET5_CROSS_EVAL_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_solutions.json}"
TRAIN_SEED="${CODET5_CROSS_TRAIN_SEED:-515153}"
RUN_ID="${CODET5_CROSS_RUN_ID:-codet5_small_postttt_selected_crossed_20260723}"
RUN_ROOT="${CODET5_CROSS_RUN_ROOT:-$ROOT_DIR/work/$RUN_ID}"
THIRD_ROOT="$RUN_ROOT/train_seed${TRAIN_SEED}"
HOLD_FILE="${CODET5_CROSS_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"

FIRST_ROOT="${CODET5_CROSS_FIRST_ROOT:-$ROOT_DIR/work/codet5_small_postttt_cell_grpo_20260722}"
SECOND_ROOT="${CODET5_CROSS_SECOND_ROOT:-$ROOT_DIR/work/codet5_small_postttt_cell_grpo_rep2_20260723}"

mkdir -p "$RUN_ROOT" "$THIRD_ROOT" "$(dirname "$HOLD_FILE")"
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
  echo "third_training_seed=$TRAIN_SEED"
  echo "selected_policies=cell_200,seq_300,sft_100"
  echo "crossed_existing=train515151_eval515152,train515152_eval515151"
} | tee "$RUN_ROOT/manifest.txt"

train_grpo() {
  local arm="$1" credit="$2" steps="$3"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment "$credit" \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$THIRD_ROOT/$arm" \
    --seed "$TRAIN_SEED" \
    --group-size 4 \
    --steps "$steps" \
    --milestones "$steps" \
    --learning-rate 1e-6 \
    --kl-coef 0.01 \
    --sft-coef 0.25 \
    --global-advantage-coef 1.0 \
    --cell-advantage-coef 1.0 \
    --wandb-run-name "${RUN_ID}_${arm}_t${TRAIN_SEED}" \
    2>&1 | tee "$THIRD_ROOT/${arm}.log"
}

train_sft() {
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$THIRD_ROOT/sft" \
    --seed "$TRAIN_SEED" \
    --group-size 4 \
    --steps 100 \
    --milestones 100 \
    --learning-rate 1e-6 \
    --wandb-run-name "${RUN_ID}_sft_t${TRAIN_SEED}" \
    2>&1 | tee "$THIRD_ROOT/sft.log"
}

train_grpo cell cell 200
train_grpo sequence sequence 300
train_sft

evaluate_selected() {
  local arm="$1" train_seed="$2" eval_seed="$3" step="$4" checkpoint_root="$5"
  local label
  case "$arm" in
    cell) label="cell_t${train_seed}_${step}" ;;
    sequence) label="seq_t${train_seed}_${step}" ;;
    sft) label="sft_t${train_seed}_${step}" ;;
    *) echo "unknown arm: $arm" >&2; return 2 ;;
  esac
  CODET5_POSTTTT_RUN_ID="$RUN_ID" \
  CODET5_POSTTTT_RUN_ROOT="$RUN_ROOT" \
  CODET5_POSTTTT_SOURCE_MODEL="$SOURCE_MODEL" \
  CODET5_POSTTTT_GRPO_DIR="$checkpoint_root/$arm" \
  CODET5_POSTTTT_CHALLENGES="$EVAL_CHALLENGES" \
  CODET5_POSTTTT_SOLUTIONS="$EVAL_SOLUTIONS" \
  CODET5_POSTTTT_EVAL_LABELS="$label" \
  CODET5_POSTTTT_EVAL_SEED="$eval_seed" \
  CODET5_POSTTTT_EVAL_ITEMS=10000 \
  CODET5_POSTTTT_FINAL_STEP="$step" \
  bash scripts/eval_codet5_postttt_rl_checkpoints.sh \
    > "$RUN_ROOT/eval_${label}_e${eval_seed}.log" 2>&1
}

# Third independent training seed with a matched third AIRV seed.
evaluate_selected cell "$TRAIN_SEED" 515153 200 "$THIRD_ROOT"
evaluate_selected sequence "$TRAIN_SEED" 515153 300 "$THIRD_ROOT"
evaluate_selected sft "$TRAIN_SEED" 515153 100 "$THIRD_ROOT"

# Complete a 2x2 cross for the first two training and inference seeds.
evaluate_selected cell 515151 515152 200 "$FIRST_ROOT"
evaluate_selected sequence 515151 515152 300 "$FIRST_ROOT"
evaluate_selected sft 515151 515152 100 "$FIRST_ROOT"

evaluate_selected cell 515152 515151 200 "$SECOND_ROOT"
evaluate_selected sequence 515152 515151 300 "$SECOND_ROOT"
evaluate_selected sft 515152 515151 100 "$SECOND_ROOT"

echo "completed_at=$(date -Is)" | tee -a "$RUN_ROOT/manifest.txt"
