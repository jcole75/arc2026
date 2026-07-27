#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
SOURCE_MODEL="${CODET5_GEN_SCALE_SOURCE_MODEL:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned}"
TRAIN_CHALLENGES="${CODET5_GEN_SCALE_TRAIN_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
EVAL_CHALLENGES="${CODET5_GEN_SCALE_EVAL_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
EVAL_SOLUTIONS="${CODET5_GEN_SCALE_EVAL_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_solutions.json}"
RUN_ID="${CODET5_GEN_SCALE_RUN_ID:-codet5_small_postttt_generalization_scale_20260724}"
RUN_ROOT="${CODET5_GEN_SCALE_RUN_ROOT:-$ROOT_DIR/work/$RUN_ID}"
PRIMARY_SEED="${CODET5_GEN_SCALE_PRIMARY_SEED:-515154}"
REPLICATION_SEED="${CODET5_GEN_SCALE_REPLICATION_SEED:-515155}"
EVAL_ITEMS="${CODET5_GEN_SCALE_EVAL_ITEMS:-10000}"
HOLD_FILE="${CODET5_GEN_SCALE_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"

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
  echo "primary_seed=$PRIMARY_SEED"
  echo "replication_seed=$REPLICATION_SEED"
  echo "protocol=matched_sft_plus_isolated_generalization_scale_axes"
  echo "arms=sft_primary,generalization_4v4g_replication,generalization_4v8g,generalization_8v4g"
  echo "generalization_milestones=50,100,150,200"
  echo "sft_milestones=100,200"
  echo "mc_dropout=false"
  echo "policy_token_alignment=decoder_start_stripped"
  echo "policy_microbatch_size=4"
  echo "rollout_preflight_steps=10"
} | tee "$RUN_ROOT/manifest.txt"

train_sft() {
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$RUN_ROOT/sft_primary" \
    --seed "$PRIMARY_SEED" \
    --steps 200 \
    --milestones 100 200 \
    --learning-rate 1e-6 \
    --wandb-run-name "${RUN_ID}_sft_primary" \
    2>&1 | tee "$RUN_ROOT/sft_primary.log"
}

train_generalization() {
  local arm="$1" seed="$2" views="$3" group_size="$4"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment cell \
    --augmentation-views "$views" \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$RUN_ROOT/$arm" \
    --seed "$seed" \
    --group-size "$group_size" \
    --steps 200 \
    --milestones 50 100 150 200 \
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
    --rollout-min-mapped-step-fraction 0.8 \
    --rollout-min-dimension-step-fraction 0.8 \
    --rollout-min-active-policy-step-fraction 0.5 \
    --wandb-run-name "${RUN_ID}_${arm}" \
    2>&1 | tee "$RUN_ROOT/${arm}.log"
}

[[ -s "$RUN_ROOT/sft_primary/step_200/model.safetensors" ]] \
  || train_sft
[[ -s "$RUN_ROOT/generalization_4v4g_replication/step_200/model.safetensors" ]] \
  || train_generalization generalization_4v4g_replication "$REPLICATION_SEED" 4 4
[[ -s "$RUN_ROOT/generalization_4v8g/step_200/model.safetensors" ]] \
  || train_generalization generalization_4v8g "$PRIMARY_SEED" 4 8
[[ -s "$RUN_ROOT/generalization_8v4g/step_200/model.safetensors" ]] \
  || train_generalization generalization_8v4g "$PRIMARY_SEED" 8 4

evaluate_arm() {
  local arm="$1" eval_seed="$2" labels="$3"
  CODET5_POSTTTT_RUN_ID="$RUN_ID" \
  CODET5_POSTTTT_RUN_ROOT="$RUN_ROOT" \
  CODET5_POSTTTT_SOURCE_MODEL="$SOURCE_MODEL" \
  CODET5_POSTTTT_GRPO_DIR="$RUN_ROOT/$arm" \
  CODET5_POSTTTT_CHALLENGES="$EVAL_CHALLENGES" \
  CODET5_POSTTTT_SOLUTIONS="$EVAL_SOLUTIONS" \
  CODET5_POSTTTT_EVAL_LABELS="$labels" \
  CODET5_POSTTTT_EVAL_SEED="$eval_seed" \
  CODET5_POSTTTT_EVAL_ITEMS="$EVAL_ITEMS" \
  CODET5_POSTTTT_FINAL_STEP=200 \
  bash scripts/eval_codet5_postttt_rl_checkpoints.sh \
    > "$RUN_ROOT/eval_${arm}.log" 2>&1
}

evaluate_arm sft_primary "$PRIMARY_SEED" "sft_100,sft_200"
evaluate_arm generalization_4v4g_replication "$REPLICATION_SEED" \
  "cell_rep_50,cell_rep_100,cell_rep_150,cell_rep_200"
evaluate_arm generalization_4v8g "$PRIMARY_SEED" \
  "cell_g8_50,cell_g8_100,cell_g8_150,cell_g8_200"
evaluate_arm generalization_8v4g "$PRIMARY_SEED" \
  "cell_v8_50,cell_v8_100,cell_v8_150,cell_v8_200"

echo "completed_at=$(date -Is)" | tee -a "$RUN_ROOT/manifest.txt"
