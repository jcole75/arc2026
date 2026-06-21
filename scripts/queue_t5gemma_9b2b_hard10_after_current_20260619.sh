#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
WAIT_SESSION="${WAIT_SESSION:-t5gemma9b2b_pretrain2k}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
QUEUE_ROOT="${QUEUE_ROOT:-$RUN_BASE/t5gemma_9b2b_hard10_after_pretrain2k_20260619_queue}"
QUEUE_LOG="$QUEUE_ROOT/queue.log"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-60}"

SOURCE_RUN_NAME="${SOURCE_RUN_NAME:-t5gemma_9b2b_ul2_it_numericchars_pretrain2k_arc2_holdout30_ttt256_airv50_20260618_222510}"
SOURCE_PRETRAINED_CKPT="${SOURCE_PRETRAINED_CKPT:-/media/jcole75/8T/arc2026-models/pretrained/${SOURCE_RUN_NAME}_pretrained}"
ARC15_DATA="${ARC15_DATA:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
ARC15_SOLUTIONS="${ARC15_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
ARC15_HARD10_TASK_IDS="${ARC15_HARD10_TASK_IDS:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"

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

run_hard10() {
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local run_name="t5gemma_9b2b_ul2_it_pretrain2k_arc15_hard10_ttt256_airv50_${stamp}"
  local run_root="$RUN_BASE/$run_name"
  mkdir -p "$run_root" "$run_root/wandb" "$run_root/logs" "$run_root/training_logs" "$run_root/reload"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] Starting T5Gemma 9B/2B UL2-IT numericchars hard10 eval"
  echo "run_name=$run_name"
  echo "checkpoint=$SOURCE_PRETRAINED_CKPT"
  echo "data=$ARC15_DATA"
  echo "solutions=$ARC15_SOLUTIONS"
  echo "task_ids=$ARC15_HARD10_TASK_IDS"
  echo "settings: pretrain=skip ttt=256 airv=50 input=2048 target=1024 gen=1024 train_bs=4 ga=1 eval_bs=16 cache=true"
  echo "======================================================================"

  export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
  export ARC_DISABLE_UNSLOTH_IMPORT=1
  export TOKENIZERS_PARALLELISM=false
  export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

  export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
  export WANDB_MODE="${WANDB_MODE:-online}"
  export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma9b2b}"
  export WANDB_NAME="$run_name"
  export WANDB_RUN_NAME="$run_name"
  export WANDB_TAGS="${WANDB_TAGS:-t5gemma-9b2b-ul2-it,numericchars,arc15-hard10,pretrain2k,eval-only,ttt256,airv50,cache}"
  export WANDB_DIR="$run_root/wandb"

  export RUN_NAME="$run_name"
  export RUN_ROOT="$run_root"
  export DATA_PATH="$ARC15_DATA"
  export ARC_DATA_PATH="$ARC15_DATA"
  export SOLUTIONS_PATH="$ARC15_SOLUTIONS"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_TASK_IDS="$ARC15_HARD10_TASK_IDS"
  export TEST_MODE_NUM_TASKS=10
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS=256
  export TEST_MODE_INFERENCE_ITEMS=50
  export GLOBAL_TTT_ENABLED=true
  export SE=1

  export MODEL_CONFIG_MODULES=t5gemma_9b2b_ul2_it_numericchars_nvarc
  export MODEL_PATHS="$SOURCE_PRETRAINED_CKPT"
  export T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH="$SOURCE_PRETRAINED_CKPT"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$SOURCE_PRETRAINED_CKPT"
  export T5GEMMA_9B2B_FAST_BACKEND=transformers

  export ARC_PRETRAINED_DIR="/media/jcole75/8T/arc2026-models/pretrained"
  export ARC_LOG_DIR="$run_root/logs"
  export ARC_TRAINING_LOG_DIR="$run_root/training_logs"
  export RELOAD_PATH="$run_root/reload"

  export PRETRAINING_EXAMPLES=0
  export PRETRAINING_STEPS=0
  export T5GEMMA_9B2B_NVARC_PRETRAIN_EXAMPLES=0
  export T5GEMMA_9B2B_NVARC_PRETRAIN_STEPS=0
  export T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS=false

  export T5GEMMA_9B2B_TTT_ENABLED=true
  export T5GEMMA_9B2B_AIRV_ENABLED=true
  export T5GEMMA_9B2B_TTT_ITEMS=256
  export T5GEMMA_9B2B_INFERENCE_ITEMS=50
  export T5GEMMA_9B2B_TTT_SUPPORT_PAIR_MODE=original
  export T5GEMMA_9B2B_INFERENCE_SUPPORT_PAIR_MODE=original
  export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS=true
  export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
  export T5GEMMA_9B2B_TASK_GROUP_SIZE=1
  export T5GEMMA_9B2B_GROUP_ITEMIZED_TEST_ITEMS=true

  export T5GEMMA_9B2B_MAX_INPUT_LENGTH=2048
  export T5GEMMA_9B2B_MAX_TARGET_LENGTH=1024
  export T5GEMMA_9B2B_MAX_GENERATION_LENGTH=1024
  export T5GEMMA_9B2B_LEFT_TRUNCATION=true
  export T5GEMMA_9B2B_GENERATION_USE_CACHE=true
  export T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING=true
  export T5GEMMA_9B2B_TRAIN_BATCH_SIZE=4
  export T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS=1
  export T5GEMMA_9B2B_EVAL_BATCH_SIZE=16
  export T5GEMMA_9B2B_LOAD_IN_4BIT=true
  export T5GEMMA_9B2B_LEARNING_RATE=5e-5
  export T5GEMMA_9B2B_WEIGHT_DECAY=0.01
  export T5GEMMA_9B2B_WARMUP_RATIO=0.03
  export T5GEMMA_9B2B_LORA_R=16
  export T5GEMMA_9B2B_LORA_ALPHA=32
  export T5GEMMA_9B2B_LORA_DROPOUT=0.1
  export T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD=false
  export T5GEMMA_9B2B_LORA_MODULES_TO_SAVE=""
  export T5GEMMA_9B2B_SAVE_STEPS=1000
  export T5GEMMA_9B2B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA_9B2B_SAVE_OPTIMIZER=false
  export SAVE_TOTAL_LIMIT=2
  export TOTAL_TIME_HOURS=36
  export BUFFER_TIME_MINUTES=20

  cat > "$run_root/experiment_manifest.txt" <<EOF
run_name=$run_name
base_model=$SOURCE_PRETRAINED_CKPT
data_path=$DATA_PATH
solutions_path=$SOLUTIONS_PATH
test_mode_task_ids=$TEST_MODE_TASK_IDS
pretraining=skipped_existing_adapter
ttt_items=$T5GEMMA_9B2B_TTT_ITEMS
inference_items=$T5GEMMA_9B2B_INFERENCE_ITEMS
max_input_length=$T5GEMMA_9B2B_MAX_INPUT_LENGTH
max_target_length=$T5GEMMA_9B2B_MAX_TARGET_LENGTH
max_generation_length=$T5GEMMA_9B2B_MAX_GENERATION_LENGTH
generation_use_cache=$T5GEMMA_9B2B_GENERATION_USE_CACHE
train_batch_size=$T5GEMMA_9B2B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$T5GEMMA_9B2B_EVAL_BATCH_SIZE
load_in_4bit=$T5GEMMA_9B2B_LOAD_IN_4BIT
lora_r=$T5GEMMA_9B2B_LORA_R
lora_alpha=$T5GEMMA_9B2B_LORA_ALPHA
notes=ARC 1.5 hard10 eval-only follow-up using the 9B/2B UL2-IT numericchars adapter pretrained for 2000 examples in ${SOURCE_RUN_NAME}.
EOF

  if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "DRY_RUN=true; not launching src.main."
    return 0
  fi

  set +e
  "$PYTHON_BIN" -m src.main 2>&1 | tee "$run_root/run.log"
  local status=${PIPESTATUS[0]}
  set -e

  echo "[$(date -Is)] T5Gemma 9B/2B hard10 eval finished with status=$status"
  return "$status"
}

echo "======================================================================"
echo "[$(date -Is)] T5Gemma 9B/2B hard10 follow-up queue"
echo "wait_session=$WAIT_SESSION"
echo "queue_log=$QUEUE_LOG"
echo "source_checkpoint=$SOURCE_PRETRAINED_CKPT"
echo "hard10_task_ids=$ARC15_HARD10_TASK_IDS"
echo "======================================================================"

require_file "$SOURCE_PRETRAINED_CKPT/adapter_config.json"
require_file "$ARC15_DATA"
require_file "$ARC15_SOLUTIONS"

wait_for_session "$WAIT_SESSION"
wait_for_gpu_idle
run_hard10

echo
echo "[$(date -Is)] T5Gemma 9B/2B hard10 follow-up queue complete."
