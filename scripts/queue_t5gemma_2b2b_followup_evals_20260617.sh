#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
SOURCE_SESSION="${SOURCE_SESSION:-t5gemma2b2b_1k}"
SOURCE_RUN_NAME="${SOURCE_RUN_NAME:-t5gemma_2b2b_ul2_numericchars_pretrain1k_ttt256_airv50_hard3_20260617_194521}"
SOURCE_PRETRAINED_CKPT="${SOURCE_PRETRAINED_CKPT:-/media/jcole75/8T/arc2026-models/pretrained/${SOURCE_RUN_NAME}_pretrained}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
QUEUE_LOG_DIR="${QUEUE_LOG_DIR:-$RUN_BASE/t5gemma_2b2b_followups_20260617_queue}"
QUEUE_LOG="$QUEUE_LOG_DIR/queue.log"

mkdir -p "$QUEUE_LOG_DIR"
exec > >(tee -a "$QUEUE_LOG") 2>&1

cd "$ROOT_DIR"

echo "======================================================================"
echo "[$(date -Is)] T5Gemma 2B/2B follow-up queue"
echo "source_session=$SOURCE_SESSION"
echo "source_checkpoint=$SOURCE_PRETRAINED_CKPT"
echo "queue_log=$QUEUE_LOG"
echo "======================================================================"

if tmux has-session -t "$SOURCE_SESSION" 2>/dev/null; then
  echo "[$(date -Is)] Waiting for tmux session '$SOURCE_SESSION' to finish..."
  while tmux has-session -t "$SOURCE_SESSION" 2>/dev/null; do
    sleep 60
  done
fi

echo "[$(date -Is)] Source session is no longer active; checking checkpoint."
if [[ ! -f "$SOURCE_PRETRAINED_CKPT/adapter_config.json" ]]; then
  echo "[$(date -Is)] ERROR: expected adapter checkpoint is missing:"
  echo "  $SOURCE_PRETRAINED_CKPT/adapter_config.json"
  exit 1
fi

run_eval() {
  local label="$1"
  local data_path="$2"
  local task_ids="$3"
  local num_tasks="$4"
  local wandb_tags="$5"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local run_name="t5gemma_2b2b_ul2_pretrain1k_${label}_ttt256_airv50_${stamp}"
  local run_root="$RUN_BASE/$run_name"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] Starting eval: $label"
  echo "run_name=$run_name"
  echo "data_path=$data_path"
  echo "num_tasks=$num_tasks"
  echo "task_ids=$task_ids"
  echo "base_adapter=$SOURCE_PRETRAINED_CKPT"
  echo "======================================================================"

  RUN_NAME="$run_name" \
  RUN_ROOT="$run_root" \
  BASE_MODEL="$SOURCE_PRETRAINED_CKPT" \
  PRETRAIN_SUBDIR="${run_name}_unused_pretrain_skip" \
  DATA_PATH="$data_path" \
  TEST_MODE_TASK_IDS="$task_ids" \
  TEST_MODE_NUM_TASKS="$num_tasks" \
  TEST_MODE_SAMPLE_SEED=42 \
  PRETRAINING_EXAMPLES=0 \
  PRETRAINING_STEPS=0 \
  T5GEMMA_2B2B_TTT_ITEMS=256 \
  T5GEMMA_2B2B_INFERENCE_ITEMS=50 \
  T5GEMMA_2B2B_TASK_GROUP_SIZE=1 \
  T5GEMMA_2B2B_GROUP_ITEMIZED_TEST_ITEMS=true \
  T5GEMMA_2B2B_MAX_INPUT_LENGTH=8192 \
  T5GEMMA_2B2B_MAX_TARGET_LENGTH=1024 \
  T5GEMMA_2B2B_MAX_GENERATION_LENGTH=1024 \
  T5GEMMA_2B2B_TRAIN_BATCH_SIZE=4 \
  T5GEMMA_2B2B_GRADIENT_ACCUMULATION_STEPS=1 \
  T5GEMMA_2B2B_EVAL_BATCH_SIZE=8 \
  T5GEMMA_2B2B_REQUIRE_PRETRAINING_SUCCESS=false \
  WANDB_NAME="$run_name" \
  WANDB_TAGS="$wandb_tags" \
  PYTHON_BIN="$PYTHON_BIN" \
  scripts/run_t5gemma_2b2b_ul2_numericchars_pretrain1k_ttt_airv.sh
}

ARC15_DATA="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
ARC15_TASK_IDS="task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94"

ARC2_HOLDOUT_DIR="/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30"
ARC2_DATA="$ARC2_HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json"
ARC2_TASK_IDS="$(paste -sd, "$ARC2_HOLDOUT_DIR/holdout_ids.txt")"

run_eval "arc15_hard10" "$ARC15_DATA" "$ARC15_TASK_IDS" 10 \
  "t5gemma-2b2b-ul2,numericchars,nvarc,arc15,hard10,eval-only,ttt256,airv50"

run_eval "arc2_holdout30" "$ARC2_DATA" "$ARC2_TASK_IDS" 30 \
  "t5gemma-2b2b-ul2,numericchars,nvarc,arc2,holdout30,eval-only,ttt256,airv50"

echo
echo "[$(date -Is)] Follow-up queue complete."
