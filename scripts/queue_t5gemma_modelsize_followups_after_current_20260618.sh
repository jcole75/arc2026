#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
CURRENT_SESSION="${CURRENT_SESSION:-t5gemma2b2b_arc2_cache}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
QUEUE_ROOT="${QUEUE_ROOT:-$RUN_BASE/t5gemma_modelsize_followups_after_2b2b_20260618_queue}"
QUEUE_LOG="$QUEUE_ROOT/queue.log"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-60}"

T5GEMMA2_1B_CKPT="${T5GEMMA2_1B_CKPT:-/media/jcole75/Acer/arc2026-models/pretrained/t5gemma2_1b_numericchars_nvarc_v2_20260611_repretrain10k}"
T5GEMMA2_4B_CKPT="${T5GEMMA2_4B_CKPT:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_4b_numericchars_pretrain1k_ttt256_airv50_hard3_20260616_172106_pretrained}"
ARC2_HOLDOUT_DIR="${ARC2_HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$ARC2_HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC15_DATA="${ARC15_DATA:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
ARC15_TASK_IDS="${ARC15_TASK_IDS:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"

cd "$ROOT_DIR"
mkdir -p "$QUEUE_ROOT"
exec > >(tee -a "$QUEUE_LOG") 2>&1

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing required file: $path" >&2
    exit 1
  fi
}

wait_for_session() {
  local session="$1"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "[$(date -Is)] Waiting for tmux session '$session' to finish..."
    while tmux has-session -t "$session" 2>/dev/null; do
      sleep "$WAIT_POLL_SECONDS"
    done
  fi
  echo "[$(date -Is)] Session '$session' is not active."
}

wait_for_gpu_idle() {
  local idle_count=0
  while true; do
    local compute_pids
    compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -z "$compute_pids" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "[$(date -Is)] GPU compute idle for two polls."
        return 0
      fi
      echo "[$(date -Is)] GPU compute idle; confirming..."
    else
      idle_count=0
      echo "[$(date -Is)] Waiting for GPU idle; active PIDs: $compute_pids"
    fi
    sleep "$WAIT_POLL_SECONDS"
  done
}

run_1b_arc2() {
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local run_name="t5gemma2_1b_good10k_fullsupport8192_arc2_holdout30_ttt500_airv50_${stamp}"
  local run_root="$RUN_BASE/$run_name"
  local arc2_task_ids
  arc2_task_ids="$(paste -sd, "$ARC2_HOLDOUT_DIR/holdout_ids.txt")"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] Starting T5Gemma2 1B/1B good full-support ARC2 holdout30"
  echo "run_name=$run_name"
  echo "checkpoint=$T5GEMMA2_1B_CKPT"
  echo "data=$ARC2_DATA"
  echo "task_ids=$arc2_task_ids"
  echo "settings: ttt=500 airv=50 input=8192 train_bs=1 grad_acc=2 eval_bs=20"
  echo "======================================================================"

  RUN_ROOT="$run_root" \
  DATA_PATH="$ARC2_DATA" \
  TEST_MODE_TASK_IDS="$arc2_task_ids" \
  TEST_MODE_NUM_TASKS=30 \
  TEST_MODE_SAMPLE_SEED=42 \
  T5GEMMA2_1B_SUPPORT_STAMP="$run_name" \
  T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$T5GEMMA2_1B_CKPT" \
  T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE=original \
  T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE=original \
  T5GEMMA2_1B_GRID_TTT_ITEMS=500 \
  T5GEMMA2_1B_GRID_INFERENCE_ITEMS=50 \
  T5GEMMA2_1B_TASK_GROUP_SIZE=1 \
  T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS=true \
  T5GEMMA2_1B_TRAIN_BATCH_SIZE=1 \
  T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=2 \
  T5GEMMA2_1B_EVAL_BATCH_SIZE=20 \
  T5GEMMA2_1B_USE_DYNAMIC_BATCHING=false \
  T5GEMMA2_1B_MAX_INPUT_LENGTH=8192 \
  T5GEMMA2_1B_MAX_TARGET_LENGTH=1024 \
  T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024 \
  T5GEMMA2_1B_LEFT_TRUNCATION=true \
  T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true \
  T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none \
  T5GEMMA2_1B_GROUP_TTT_BATCHES=true \
  T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=false \
  PYTHON_BIN="$PYTHON_BIN" \
  bash "$ROOT_DIR/scripts/run_t5gemma2_1b_support_reduction_real1color.sh"
}

run_4b_eval() {
  local label="$1"
  local data_path="$2"
  local task_ids="$3"
  local num_tasks="$4"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local run_name="t5gemma2_4b_pretrain1k_${label}_ttt256_airv50_${stamp}"
  local run_root="$RUN_BASE/$run_name"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] Starting T5Gemma2 4B/4B eval: $label"
  echo "run_name=$run_name"
  echo "checkpoint=$T5GEMMA2_4B_CKPT"
  echo "data=$data_path"
  echo "num_tasks=$num_tasks"
  echo "task_ids=$task_ids"
  echo "settings: ttt=256 airv=50 input=2048 train_bs=1 grad_acc=2 eval_bs=4 cache=false"
  echo "======================================================================"

  RUN_NAME="$run_name" \
  RUN_ROOT="$run_root" \
  BASE_MODEL="$T5GEMMA2_4B_CKPT" \
  PRETRAIN_SUBDIR="${run_name}_unused_pretrain_skip" \
  DATA_PATH="$data_path" \
  TEST_MODE_TASK_IDS="$task_ids" \
  TEST_MODE_NUM_TASKS="$num_tasks" \
  TEST_MODE_SAMPLE_SEED=42 \
  PRETRAINING_EXAMPLES=0 \
  PRETRAINING_STEPS=0 \
  T5GEMMA2_4B_REQUIRE_PRETRAINING_SUCCESS=false \
  T5GEMMA2_4B_TTT_ITEMS=256 \
  T5GEMMA2_4B_INFERENCE_ITEMS=50 \
  T5GEMMA2_4B_TASK_GROUP_SIZE=1 \
  T5GEMMA2_4B_GROUP_ITEMIZED_TEST_ITEMS=true \
  T5GEMMA2_4B_MAX_INPUT_LENGTH=2048 \
  T5GEMMA2_4B_MAX_TARGET_LENGTH=1024 \
  T5GEMMA2_4B_MAX_GENERATION_LENGTH=1024 \
  T5GEMMA2_4B_LEFT_TRUNCATION=true \
  T5GEMMA2_4B_TRAIN_BATCH_SIZE=1 \
  T5GEMMA2_4B_GRADIENT_ACCUMULATION_STEPS=2 \
  T5GEMMA2_4B_EVAL_BATCH_SIZE=4 \
  T5GEMMA2_4B_GENERATION_USE_CACHE=false \
  WANDB_NAME="$run_name" \
  WANDB_TAGS="t5gemma2-4b,numericchars,nvarc,$label,eval-only,ttt256,airv50" \
  PYTHON_BIN="$PYTHON_BIN" \
  bash "$ROOT_DIR/scripts/run_t5gemma2_4b_numericchars_pretrain1k_ttt_airv.sh"
}

echo "======================================================================"
echo "[$(date -Is)] T5Gemma model-size follow-up queue"
echo "current_session=$CURRENT_SESSION"
echo "queue_log=$QUEUE_LOG"
echo "1b_checkpoint=$T5GEMMA2_1B_CKPT"
echo "4b_checkpoint=$T5GEMMA2_4B_CKPT"
echo "arc2_data=$ARC2_DATA"
echo "arc15_data=$ARC15_DATA"
echo "======================================================================"

require_file "$T5GEMMA2_1B_CKPT/adapter_config.json"
require_file "$T5GEMMA2_4B_CKPT/adapter_config.json"
require_file "$ARC2_DATA"
require_file "$ARC2_HOLDOUT_DIR/holdout_ids.txt"
require_file "$ARC15_DATA"

wait_for_session "$CURRENT_SESSION"
wait_for_gpu_idle

run_1b_arc2
wait_for_gpu_idle

run_4b_eval "arc15_hard10" "$ARC15_DATA" "$ARC15_TASK_IDS" 10
wait_for_gpu_idle

ARC2_TASK_IDS="$(paste -sd, "$ARC2_HOLDOUT_DIR/holdout_ids.txt")"
run_4b_eval "arc2_holdout30" "$ARC2_DATA" "$ARC2_TASK_IDS" 30

echo
echo "[$(date -Is)] T5Gemma model-size follow-up queue complete."
