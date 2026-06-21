#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/t5gemma2_1b_arcmega_earlystop_followups_${STAMP}}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"
CHECKPOINT="${CHECKPOINT:-$MODEL_BASE/t5gemma2_1b_numericchars_arcmega_good10k_20260619_180901}"

WAIT_SESSION="${WAIT_SESSION:-t5gemma1b_arcmega_good10k}"
WAIT_LOG="${WAIT_LOG:-/media/jcole75/8T/arc2026-runs/t5gemma2_1b_arcmega_good10k_20260619_180901/queue.log}"

ARC15_DATA="${ARC15_DATA:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
ARC15_SOLUTIONS="${ARC15_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
ARC15_HARD10_TASK_IDS="${ARC15_HARD10_TASK_IDS:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"

HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
HOLDOUT_IDS_FILE="${HOLDOUT_IDS_FILE:-$HOLDOUT_DIR/holdout_ids.txt}"

TTT_ITEMS="${TTT_ITEMS:-2000}"
INFERENCE_ITEMS_PER_TEST_ITEM="${INFERENCE_ITEMS_PER_TEST_ITEM:-50}"
EARLY_STOP_THRESHOLD="${EARLY_STOP_THRESHOLD:-100}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
EARLY_STOP_MAX_STEPS="${EARLY_STOP_MAX_STEPS:-2000}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/queue.log") 2>&1

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing required file: $path" >&2
    exit 1
  fi
}

has_model_weights() {
  local path="$1"
  [[ -f "$path/adapter_model.safetensors" || -f "$path/model.safetensors" || -f "$path/model.safetensors.index.json" || -f "$path/pytorch_model.bin" ]]
}

wait_for_current_queue() {
  if [[ -f "$WAIT_LOG" ]] && grep -q "Queue complete: T5Gemma2 1B arc-agi-mega good10k + evals" "$WAIT_LOG"; then
    echo "[$(date -Is)] Existing queue already complete."
    return 0
  fi
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
    echo "[$(date -Is)] Waiting for tmux session $WAIT_SESSION to finish..."
    sleep 300
    if [[ -f "$WAIT_LOG" ]] && grep -q "Queue complete: T5Gemma2 1B arc-agi-mega good10k + evals" "$WAIT_LOG"; then
      echo "[$(date -Is)] Existing queue log reports complete."
      return 0
    fi
  done
}

base_env() {
  export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
  export ARC_DISABLE_UNSLOTH_IMPORT=1
  export T5GEMMA2_1B_FAST_BACKEND=transformers
  export TOKENIZERS_PARALLELISM=false
  export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
  export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
  mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
}

wandb_env() {
  local name="$1"
  local job_type="$2"
  local dir="$3"
  export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
  export WANDB_MODE="${WANDB_MODE:-online}"
  export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-t5gemma2-1b-arcmega-earlystop-$STAMP}"
  export WANDB_GROUP="$WANDB_RUN_GROUP"
  export WANDB_NAME="$name"
  export WANDB_RUN_NAME="$name"
  export WANDB_JOB_TYPE="$job_type"
  export WANDB_DIR="$dir/wandb"
  mkdir -p "$WANDB_DIR"
}

run_eval() {
  local label="$1"
  local data_path="$2"
  local solutions_path="$3"
  local task_ids="$4"
  local num_tasks="$5"
  local total_hours="$6"
  local phase_root="$RUN_ROOT/$label"
  mkdir -p "$phase_root/logs" "$phase_root/training_logs" "$phase_root/reload"

  base_env
  wandb_env "t5gemma2-1b-arcmega-${label}-es${EARLY_STOP_THRESHOLD}p${EARLY_STOP_PATIENCE}-${STAMP}" "ttt_airv_eval" "$phase_root"

  export RUN_NAME="t5gemma2_1b_arcmega_${label}_es${EARLY_STOP_THRESHOLD}p${EARLY_STOP_PATIENCE}_${STAMP}"
  export DATA_PATH="$data_path"
  export ARC_DATA_PATH="$data_path"
  export SOLUTIONS_PATH="$solutions_path"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_TASK_IDS="$task_ids"
  export TEST_MODE_NUM_TASKS="$num_tasks"
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS="$TTT_ITEMS"
  export TEST_MODE_INFERENCE_ITEMS="$INFERENCE_ITEMS_PER_TEST_ITEM"
  export GLOBAL_TTT_ENABLED=true
  unset ARC_PRETRAIN_ONLY
  unset ARC_EXIT_AFTER_PRETRAINING
  export SE=1

  export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc_ttt_airv_grid
  export MODEL_PATHS="$CHECKPOINT"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$CHECKPOINT"
  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$phase_root/logs"
  export ARC_TRAINING_LOG_DIR="$phase_root/training_logs"
  export RELOAD_PATH="$phase_root/reload"

  export PRETRAINING_EXAMPLES=0
  export PRETRAINING_STEPS=0
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES=0
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS=0
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=false

  export T5GEMMA2_1B_TTT_ENABLED=true
  export T5GEMMA2_1B_AIRV_ENABLED=true
  export T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP="$TTT_ITEMS"
  export T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP="$TTT_ITEMS"
  export T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP="$TTT_ITEMS"
  export T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$INFERENCE_ITEMS_PER_TEST_ITEM"
  export T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$INFERENCE_ITEMS_PER_TEST_ITEM"
  export T5GEMMA2_1B_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$INFERENCE_ITEMS_PER_TEST_ITEM"
  export T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
  export T5GEMMA2_1B_TASK_GROUP_SIZE=1
  export T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS=true
  export T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS=false
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=false
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=false

  export T5GEMMA2_1B_EARLY_STOP_ENABLED=true
  export T5GEMMA2_1B_EARLY_STOP_ACCURACY="$EARLY_STOP_THRESHOLD"
  export T5GEMMA2_1B_EARLY_STOP_PATIENCE="$EARLY_STOP_PATIENCE"
  export T5GEMMA2_1B_EARLY_STOP_TRAIN_UNTIL_STOP=true
  export T5GEMMA2_1B_EARLY_STOP_MAX_STEPS="$EARLY_STOP_MAX_STEPS"
  export T5GEMMA2_1B_EARLY_STOP_MAX_EPOCHS=20

  export T5GEMMA2_1B_MAX_INPUT_LENGTH=8192
  export T5GEMMA2_1B_MAX_TARGET_LENGTH=1024
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_GENERATION_USE_CACHE=false
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE=1
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=2
  export T5GEMMA2_1B_EVAL_BATCH_SIZE=20
  export T5GEMMA2_1B_USE_DYNAMIC_BATCHING=false
  export T5GEMMA2_1B_MAX_TOKENS_PER_BATCH=120000
  export T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE=128
  export T5GEMMA2_1B_LEARNING_RATE=5e-5
  export T5GEMMA2_1B_WEIGHT_DECAY=0.01
  export T5GEMMA2_1B_WARMUP_RATIO=0.03
  export T5GEMMA2_1B_LORA_R=16
  export T5GEMMA2_1B_LORA_ALPHA=32
  export T5GEMMA2_1B_LORA_DROPOUT=0.1
  export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD="${EVAL_TRAIN_EMBEDDINGS_AND_LM_HEAD:-true}"
  export T5GEMMA2_1B_LORA_MODULES_TO_SAVE="${EVAL_LORA_MODULES_TO_SAVE:-embed_tokens,lm_head}"
  export T5GEMMA2_1B_SAVE_STEPS=1000
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA2_1B_SAVE_OPTIMIZER=false
  export T5GEMMA2_1B_LOGGING_STEPS=10
  export TOTAL_TIME_HOURS="$total_hours"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

  cat > "$phase_root/experiment_manifest.txt" <<EOF
phase=eval
label=$label
checkpoint=$CHECKPOINT
data_path=$DATA_PATH
solutions_path=$SOLUTIONS_PATH
task_ids=$TEST_MODE_TASK_IDS
num_tasks=$TEST_MODE_NUM_TASKS
ttt_items_per_group=$TTT_ITEMS
inference_items_per_test_item=$INFERENCE_ITEMS_PER_TEST_ITEM
early_stop_threshold=$EARLY_STOP_THRESHOLD
early_stop_patience=$EARLY_STOP_PATIENCE
early_stop_max_steps=$EARLY_STOP_MAX_STEPS
support_pair_mode=original
max_input_length=$T5GEMMA2_1B_MAX_INPUT_LENGTH
train_batch_size=$T5GEMMA2_1B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$T5GEMMA2_1B_EVAL_BATCH_SIZE
EOF

  echo "======================================================================"
  echo "[$(date -Is)] Eval $label from $CHECKPOINT"
  echo "data=$DATA_PATH"
  echo "tasks=$TEST_MODE_TASK_IDS"
  echo "settings: ttt=$TTT_ITEMS inf_per_test_item=$INFERENCE_ITEMS_PER_TEST_ITEM early_stop=${EARLY_STOP_THRESHOLD} patience=${EARLY_STOP_PATIENCE} max_steps=${EARLY_STOP_MAX_STEPS}"
  echo "======================================================================"

  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "t5gemma2_1b_arcmega_${label}_es${EARLY_STOP_THRESHOLD}p${EARLY_STOP_PATIENCE}_${STAMP}" \
    --title "T5Gemma2 1B arc-agi-mega ${label} early-stop" \
    --run-title "t5gemma2_1b_arcmega_${label}_es${EARLY_STOP_THRESHOLD}p${EARLY_STOP_PATIENCE}_combo{combo_id}" \
    2>&1 | tee "$phase_root/eval.log"

  if [[ -f submission.json ]]; then
    cp submission.json "$phase_root/submission.json"
  fi
  if [[ -d scoring_visualizations ]]; then
    mkdir -p "$phase_root/scoring_visualizations"
    cp -a scoring_visualizations/. "$phase_root/scoring_visualizations/"
  fi
}

require_file "$ARC15_DATA"
require_file "$ARC15_SOLUTIONS"
require_file "$ARC2_DATA"
require_file "$ARC2_SOLUTIONS"
require_file "$HOLDOUT_IDS_FILE"

if ! has_model_weights "$CHECKPOINT"; then
  echo "ERROR: expected current checkpoint not found or has no weights: $CHECKPOINT" >&2
  exit 1
fi

HOLDOUT_IDS="$(paste -sd, "$HOLDOUT_IDS_FILE")"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
run_root=$RUN_ROOT
checkpoint=$CHECKPOINT
wait_session=$WAIT_SESSION
wait_log=$WAIT_LOG
ttt_items=$TTT_ITEMS
inference_items_per_test_item=$INFERENCE_ITEMS_PER_TEST_ITEM
early_stop_threshold=$EARLY_STOP_THRESHOLD
early_stop_patience=$EARLY_STOP_PATIENCE
early_stop_max_steps=$EARLY_STOP_MAX_STEPS
evals=arc15_hard10_fullsupport8192_es100p3_max2000,arc2_holdout30_fullsupport8192_es100p3_max2000
EOF

echo "[$(date -Is)] Early-stop follow-up queue start"
echo "run_root=$RUN_ROOT"
echo "checkpoint=$CHECKPOINT"
echo "disk=$(df -h /media/jcole75/8T | tail -1)"

wait_for_current_queue

run_eval "arc15_hard10_fullsupport8192_es100p3_max2000" "$ARC15_DATA" "$ARC15_SOLUTIONS" "$ARC15_HARD10_TASK_IDS" 10 48
run_eval "arc2_holdout30_fullsupport8192_es100p3_max2000" "$ARC2_DATA" "$ARC2_SOLUTIONS" "$HOLDOUT_IDS" 30 72

echo "[$(date -Is)] Early-stop follow-up queue complete"
