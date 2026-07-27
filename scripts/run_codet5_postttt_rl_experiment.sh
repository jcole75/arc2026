#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
SOURCE_MODEL="${CODET5_POSTTTT_SOURCE_MODEL:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned}"
CHALLENGES="${CODET5_POSTTTT_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
RUN_ID="${CODET5_POSTTTT_RUN_ID:-codet5_small_postttt_grpo_20260722}"
RUN_ROOT="${CODET5_POSTTTT_RUN_ROOT:-$ROOT_DIR/work/$RUN_ID}"

mkdir -p "$RUN_ROOT"
cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
fi

{
  echo "run_id=$RUN_ID"
  echo "started_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "source_model=$SOURCE_MODEL"
  echo "challenge_path=$CHALLENGES"
  echo "protocol=support_only_verifier_then_postttt_sequence_grpo"
} | tee "$RUN_ROOT/manifest.txt"

"$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
  --mode verifier \
  --model-path "$SOURCE_MODEL" \
  --challenge-path "$CHALLENGES" \
  --output-dir "$RUN_ROOT/verifier" \
  --seed 515151 \
  --group-size "${CODET5_POSTTTT_VERIFIER_GROUP_SIZE:-6}" \
  --verifier-train-prompts "${CODET5_VERIFIER_TRAIN_PROMPTS:-400}" \
  --verifier-validation-prompts "${CODET5_VERIFIER_VALIDATION_PROMPTS:-100}" \
  --wandb-run-name "${RUN_ID}_verifier" \
  2>&1 | tee "$RUN_ROOT/verifier.log"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
  --mode grpo \
  --model-path "$SOURCE_MODEL" \
  --challenge-path "$CHALLENGES" \
  --output-dir "${CODET5_POSTTTT_GRPO_OUTPUT_DIR:-$RUN_ROOT/grpo}" \
  --seed 515151 \
  --group-size "${CODET5_POSTTTT_RL_GROUP_SIZE:-4}" \
  --steps "${CODET5_POSTTTT_RL_STEPS:-2000}" \
  --milestones 250 500 1000 2000 \
  --learning-rate "${CODET5_POSTTTT_LR:-1e-6}" \
  --kl-coef "${CODET5_POSTTTT_KL_COEF:-0.01}" \
  --sft-coef "${CODET5_POSTTTT_SFT_COEF:-0.25}" \
  --wandb-run-name "${RUN_ID}_grpo" \
  2>&1 | tee "$RUN_ROOT/grpo.log"

echo "completed_at=$(date -Is)" | tee -a "$RUN_ROOT/manifest.txt"
