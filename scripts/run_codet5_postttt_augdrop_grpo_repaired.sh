#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
SOURCE_MODEL="${CODET5_AUGDROP_SOURCE_MODEL:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned}"
TRAIN_CHALLENGES="${CODET5_AUGDROP_TRAIN_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
EVAL_CHALLENGES="${CODET5_AUGDROP_EVAL_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
EVAL_SOLUTIONS="${CODET5_AUGDROP_EVAL_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_solutions.json}"
RUN_ID="${CODET5_AUGDROP_RUN_ID:-codet5_small_postttt_augdrop_grpo_repaired_20260724}"
RUN_ROOT="${CODET5_AUGDROP_RUN_ROOT:-$ROOT_DIR/work/$RUN_ID}"
SEED="${CODET5_AUGDROP_SEED:-515154}"
MCDO_RATE="${CODET5_AUGDROP_MCDO_RATE:-0.025}"
HOLD_FILE="${CODET5_AUGDROP_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"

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
  echo "steps=200"
  echo "milestones=50,100,200"
  echo "temperature=0.5"
  echo "arms=standard,generalization,dropout,augdrop"
  echo "dropout_objective=group_relative_reinforce"
  echo "mc_dropout_rate=$MCDO_RATE"
  echo "mc_dropout_generation_mode=full_model_gc_suspended"
  echo "policy_token_alignment=decoder_start_stripped"
  echo "rollout_preflight_steps=10"
  echo "invalidates_run=codet5_small_postttt_augdrop_grpo_20260723"
} | tee "$RUN_ROOT/manifest.txt"

train_arm() {
  local arm="$1" views="$2" use_dropout="$3"
  local dropout_args=()
  if [[ "$use_dropout" == "true" ]]; then
    dropout_args+=(--mc-dropout --mc-dropout-rate "$MCDO_RATE" --mc-dropout-policy-objective reinforce)
  fi
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment cell \
    --augmentation-views "$views" \
    "${dropout_args[@]}" \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$RUN_ROOT/$arm" \
    --seed "$SEED" \
    --group-size 4 \
    --steps 200 \
    --milestones 50 100 200 \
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
    --rollout-preflight-steps 10 \
    --rollout-min-mapped-step-fraction 0.8 \
    --rollout-min-dimension-step-fraction 0.8 \
    --rollout-min-active-policy-step-fraction 0.5 \
    --wandb-run-name "${RUN_ID}_${arm}" \
    2>&1 | tee "$RUN_ROOT/${arm}.log"
}

train_arm standard 1 false
train_arm generalization 4 false
train_arm dropout 1 true
train_arm augdrop 4 true

evaluate_arm() {
  local arm="$1" label_prefix="$2"
  CODET5_POSTTTT_RUN_ID="$RUN_ID" \
  CODET5_POSTTTT_RUN_ROOT="$RUN_ROOT" \
  CODET5_POSTTTT_SOURCE_MODEL="$SOURCE_MODEL" \
  CODET5_POSTTTT_GRPO_DIR="$RUN_ROOT/$arm" \
  CODET5_POSTTTT_CHALLENGES="$EVAL_CHALLENGES" \
  CODET5_POSTTTT_SOLUTIONS="$EVAL_SOLUTIONS" \
  CODET5_POSTTTT_EVAL_LABELS="${label_prefix}_50,${label_prefix}_100,${label_prefix}_200" \
  CODET5_POSTTTT_EVAL_SEED="$SEED" \
  CODET5_POSTTTT_EVAL_ITEMS=10000 \
  CODET5_POSTTTT_FINAL_STEP=200 \
  bash scripts/eval_codet5_postttt_rl_checkpoints.sh \
    > "$RUN_ROOT/eval_${arm}.log" 2>&1
}

evaluate_arm standard cell_standard
evaluate_arm generalization cell_generalization
evaluate_arm dropout cell_dropout
evaluate_arm augdrop cell_augdrop

echo "completed_at=$(date -Is)" | tee -a "$RUN_ROOT/manifest.txt"
