#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
SOURCE_MODEL="${CODET5_COMPUTE_MATCHED_SOURCE_MODEL:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned}"
TRAIN_CHALLENGES="${CODET5_COMPUTE_MATCHED_TRAIN_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
EVAL_CHALLENGES="${CODET5_COMPUTE_MATCHED_EVAL_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
EVAL_SOLUTIONS="${CODET5_COMPUTE_MATCHED_EVAL_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_solutions.json}"
RUN_ID="${CODET5_COMPUTE_MATCHED_RUN_ID:-codet5_small_postttt_compute_matched_views_20260725}"
RUN_ROOT="${CODET5_COMPUTE_MATCHED_RUN_ROOT:-$ROOT_DIR/work/$RUN_ID}"
REFERENCE_ROOT="${CODET5_COMPUTE_MATCHED_REFERENCE_ROOT:-$ROOT_DIR/work/codet5_small_postttt_generalization_scale_20260724}"
SEED="${CODET5_COMPUTE_MATCHED_SEED:-515154}"
EVAL_ITEMS="${CODET5_COMPUTE_MATCHED_EVAL_ITEMS:-10000}"
HOLD_FILE="${CODET5_COMPUTE_MATCHED_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"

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
  echo "protocol=compute_matched_views_times_group_equals_32"
  echo "new_arms=normal_1v32g,generalization_2v16g"
  echo "reused_arms=$REFERENCE_ROOT/generalization_4v8g,$REFERENCE_ROOT/generalization_8v4g"
  echo "milestones=50,100,150,200"
  echo "mc_dropout=false"
  echo "policy_microbatch_size=4"
  echo "one_view_generalization_advantage_coef=0"
} | tee "$RUN_ROOT/manifest.txt"

train_arm() {
  local arm="$1" views="$2" group_size="$3" generalization_coef="$4"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment cell \
    --augmentation-views "$views" \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$TRAIN_CHALLENGES" \
    --output-dir "$RUN_ROOT/$arm" \
    --seed "$SEED" \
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
    --generalization-advantage-coef "$generalization_coef" \
    --policy-microbatch-size 4 \
    --rollout-preflight-steps 10 \
    --rollout-min-mapped-step-fraction 0.8 \
    --rollout-min-dimension-step-fraction 0.8 \
    --rollout-min-active-policy-step-fraction 0.5 \
    --wandb-run-name "${RUN_ID}_${arm}" \
    2>&1 | tee "$RUN_ROOT/${arm}.log"
}

[[ -s "$RUN_ROOT/normal_1v32g/step_200/model.safetensors" ]] \
  || train_arm normal_1v32g 1 32 0.0
[[ -s "$RUN_ROOT/generalization_2v16g/step_200/model.safetensors" ]] \
  || train_arm generalization_2v16g 2 16 1.0

evaluate_arm() {
  local arm="$1" labels="$2"
  CODET5_POSTTTT_RUN_ID="$RUN_ID" \
  CODET5_POSTTTT_RUN_ROOT="$RUN_ROOT" \
  CODET5_POSTTTT_SOURCE_MODEL="$SOURCE_MODEL" \
  CODET5_POSTTTT_GRPO_DIR="$RUN_ROOT/$arm" \
  CODET5_POSTTTT_CHALLENGES="$EVAL_CHALLENGES" \
  CODET5_POSTTTT_SOLUTIONS="$EVAL_SOLUTIONS" \
  CODET5_POSTTTT_EVAL_LABELS="$labels" \
  CODET5_POSTTTT_EVAL_SEED="$SEED" \
  CODET5_POSTTTT_EVAL_ITEMS="$EVAL_ITEMS" \
  CODET5_POSTTTT_FINAL_STEP=200 \
  bash scripts/eval_codet5_postttt_rl_checkpoints.sh \
    > "$RUN_ROOT/eval_${arm}.log" 2>&1
}

evaluate_arm normal_1v32g \
  "cell_1v32g_50,cell_1v32g_100,cell_1v32g_150,cell_1v32g_200"
evaluate_arm generalization_2v16g \
  "cell_2v16g_50,cell_2v16g_100,cell_2v16g_150,cell_2v16g_200"

echo "completed_at=$(date -Is)" | tee -a "$RUN_ROOT/manifest.txt"
