#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/t5gemma2_1b_longmix_pretrain_${STAMP}}"

BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
PRETRAIN_SUBDIR="${PRETRAIN_SUBDIR:-t5gemma2_1b_longmix_pretrain_${STAMP}}"
CHECKPOINT_ROOT="$MODEL_BASE/$PRETRAIN_SUBDIR"

HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
HOLDOUT_IDS_FILE="${HOLDOUT_IDS_FILE:-$HOLDOUT_DIR/holdout_ids.txt}"

WAIT_SESSION="${WAIT_SESSION:-t5gemma1b_stopgrid_2048}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT" "$MODEL_BASE"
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
  [[ -f "$path/adapter_model.safetensors" || -f "$path/adapter_model.bin" || -f "$path/model.safetensors" || -f "$path/model.safetensors.index.json" || -f "$path/pytorch_model.bin" ]]
}

join_eval_steps() {
  local total="$1"
  local interval="$2"
  local out=""
  local step
  for ((step=interval; step<=total; step+=interval)); do
    if [[ -n "$out" ]]; then
      out+=","
    fi
    out+="$step"
  done
  echo "$out"
}

wait_for_prior_session() {
  if [[ -z "${WAIT_SESSION:-}" || "$WAIT_SESSION" == "none" ]]; then
    return 0
  fi
  if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux not available; not waiting for session $WAIT_SESSION"
    return 0
  fi
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
    echo "[$(date -Is)] Waiting for tmux session '$WAIT_SESSION' to finish..."
    sleep "${WAIT_POLL_SECONDS:-300}"
  done
}

base_env() {
  export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
  export ARC_DISABLE_UNSLOTH_IMPORT=1
  export TOKENIZERS_PARALLELISM=false
  export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
  export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
  mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"
}

wandb_pretrain_env() {
  export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
  export WANDB_MODE="${WANDB_MODE:-online}"
  export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-t5gemma2-1b-longmix-$STAMP}"
  export WANDB_GROUP="$WANDB_RUN_GROUP"
  export WANDB_NAME="${LONG_PRETRAIN_WANDB_NAME:-${WANDB_NAME:-t5gemma2-1b-longmix-pretrain-$STAMP}}"
  export WANDB_RUN_NAME="$WANDB_NAME"
  if [[ -n "${LONG_PRETRAIN_WANDB_RUN_ID:-}" ]]; then
    export WANDB_RUN_ID="$LONG_PRETRAIN_WANDB_RUN_ID"
    export WANDB_RESUME="${WANDB_RESUME:-allow}"
  fi
  export ARC_WANDB_USE_GLOBAL_STEP="${ARC_WANDB_USE_GLOBAL_STEP:-true}"
  export WANDB_JOB_TYPE=pretrain
  export WANDB_DIR="$RUN_ROOT/wandb"
  mkdir -p "$WANDB_DIR"
}

export LONG_PRETRAIN_BATCH_SIZE="${LONG_PRETRAIN_BATCH_SIZE:-2}"
export LONG_PRETRAIN_GRAD_ACC="${LONG_PRETRAIN_GRAD_ACC:-1}"
export LONG_PRETRAIN_NUM_PROCESSES="${LONG_PRETRAIN_NUM_PROCESSES:-${TRAIN_NUM_PROCESSES:-1}}"
export LONG_PRETRAIN_TARGET_EXAMPLES="${LONG_PRETRAIN_TARGET_EXAMPLES:-}"
export PRETRAINING_EXAMPLES="${LONG_PRETRAIN_EXAMPLES:-${PRETRAINING_EXAMPLES:-500000}}"
if [[ -n "$LONG_PRETRAIN_TARGET_EXAMPLES" && -z "${LONG_PRETRAIN_STEPS:-}" && -z "${PRETRAINING_STEPS:-}" ]]; then
  GLOBAL_PRETRAIN_BATCH=$(( LONG_PRETRAIN_BATCH_SIZE * LONG_PRETRAIN_GRAD_ACC * LONG_PRETRAIN_NUM_PROCESSES ))
  if (( GLOBAL_PRETRAIN_BATCH < 1 )); then
    GLOBAL_PRETRAIN_BATCH=1
  fi
  export PRETRAINING_STEPS="$(( (LONG_PRETRAIN_TARGET_EXAMPLES + GLOBAL_PRETRAIN_BATCH - 1) / GLOBAL_PRETRAIN_BATCH ))"
  if (( PRETRAINING_EXAMPLES < LONG_PRETRAIN_TARGET_EXAMPLES )); then
    export PRETRAINING_EXAMPLES="$LONG_PRETRAIN_TARGET_EXAMPLES"
  fi
else
  export PRETRAINING_STEPS="${LONG_PRETRAIN_STEPS:-${PRETRAINING_STEPS:-100000}}"
fi
export LONG_SAVE_STEPS="${LONG_SAVE_STEPS:-20000}"
export LONG_EVAL_STEPS_AFTER="${LONG_EVAL_STEPS_AFTER:-$(join_eval_steps "$PRETRAINING_STEPS" "$LONG_SAVE_STEPS")}"
export LONG_EVAL_WANDB_RUN_ID="${LONG_EVAL_WANDB_RUN_ID:-t5gemma2-1b-longmix-eval-$STAMP}"
export LONG_EVAL_WANDB_NAME="${LONG_EVAL_WANDB_NAME:-t5gemma2-1b-longmix-eval-$STAMP}"
export LONG_EVAL_REPORT_PREFIX="${LONG_EVAL_REPORT_PREFIX:-t5gemma2_1b_longmix_ckpt_${STAMP}}"

PRETRAIN_MIXTURE_JSON_DEFAULT='[
  {
    "name": "arcmega",
    "dataset_name": "mindware/arc-agi-mega",
    "weight": 0.70,
    "arc_source": "arc_json",
    "arc_json": {
      "prompt_format": "digits_holdout",
      "apply_augs": false,
      "variants_per_task": 1,
      "train_pairs_as_tests": true,
      "support_pack_policy": "anchor_then_left_trunc",
      "holdouts_per_row": "all",
      "holdout_strategy": "all"
    }
  },
  {
    "name": "arcgen_v2",
    "dataset_name": "mindware/nvarc-arc-gen-v2-addon",
    "weight": 0.05,
    "arc_source": "nvarc_messages",
    "support_pair_mode": "original",
    "support_pack_policy": "anchor_then_left_trunc",
    "max_support_pairs": -1,
    "holdouts_per_row": "all",
    "holdout_strategy": "all",
    "support_reorders_per_holdout": 1
  },
  {
    "name": "nvarc_rebuilt",
    "dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced",
    "weight": 0.25,
    "arc_source": "nvarc_messages",
    "support_pair_mode": "original",
    "support_pack_policy": "anchor_then_left_trunc",
    "max_support_pairs": -1,
    "holdouts_per_row": "all",
    "holdout_strategy": "all",
    "support_reorders_per_holdout": 1
  }
]'
export T5GEMMA2_1B_NVARC_HF_SOURCES_JSON="${T5GEMMA2_1B_NVARC_HF_SOURCES_JSON:-$PRETRAIN_MIXTURE_JSON_DEFAULT}"

run_eval_harness() {
  local eval_steps="$1"
  if [[ -z "$eval_steps" ]]; then
    echo "No eval steps requested; skipping eval harness."
    return 0
  fi
  base_env
  export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-t5gemma2-1b-longmix-$STAMP}"
  "$PYTHON_BIN" scripts/long_pretrain_eval_harness.py \
    --run-root "$RUN_ROOT/checkpoint_evals" \
    --base-model "$BASE_MODEL" \
    --checkpoint-root "$CHECKPOINT_ROOT" \
    --eval-steps "$eval_steps" \
    --data-path "$ARC2_DATA" \
    --solutions-path "$ARC2_SOLUTIONS" \
    --task-ids-file "$HOLDOUT_IDS_FILE" \
    --num-tasks "${LONG_EVAL_NUM_TASKS:-30}" \
    --ttt-items "${LONG_EVAL_TTT_ITEMS:-500}" \
    --inference-items-per-test-item "${LONG_EVAL_AIRV_ITEMS:-50}" \
    --train-batch-size "${LONG_EVAL_TRAIN_BATCH_SIZE:-2}" \
    --gradient-accumulation-steps "${LONG_EVAL_GRAD_ACC:-1}" \
    --eval-batch-size "${LONG_EVAL_BATCH_SIZE:-50}" \
    --loss-eval-batch-size "${LONG_LOSS_EVAL_BATCH_SIZE:-4}" \
    --max-input-length "${LONG_EVAL_MAX_INPUT_LENGTH:-2048}" \
    --max-target-length "${LONG_EVAL_MAX_TARGET_LENGTH:-1024}" \
    --max-generation-length "${LONG_EVAL_MAX_GENERATION_LENGTH:-1024}" \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-group "$WANDB_RUN_GROUP" \
    --wandb-name "$LONG_EVAL_WANDB_NAME" \
    --wandb-run-id "$LONG_EVAL_WANDB_RUN_ID"
}

run_pretrain() {
  local phase_root="$RUN_ROOT/pretrain"
  mkdir -p "$phase_root/logs" "$phase_root/training_logs"

  local runtime_env_file="${LONG_PRETRAIN_RUNTIME_ENV_FILE:-$RUN_ROOT/../state/pretrain_runtime.env}"
  if [[ -f "$runtime_env_file" ]]; then
    echo "[$(date -Is)] Sourcing runtime pretrain env: $runtime_env_file"
    set -a
    # shellcheck disable=SC1090
    source "$runtime_env_file"
    set +a
  fi

  export LONG_PRETRAIN_USE_SWP=false
  export LONG_PRETRAIN_SWP_SCALE=0.0
  export LONG_PRETRAIN_SWP_APPLY_AT_START=false

  base_env
  wandb_pretrain_env

  export DATA_PATH="${PRETRAIN_DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
  export ARC_DATA_PATH="$DATA_PATH"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_NUM_TASKS=1
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS=0
  export TEST_MODE_INFERENCE_ITEMS=0
  export GLOBAL_TTT_ENABLED=false
  export ARC_PRETRAIN_ONLY=1
  export ARC_EXIT_AFTER_PRETRAINING=1
  export SE=1

  export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc
  export MODEL_PATHS="$BASE_MODEL"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$BASE_MODEL"
  export T5GEMMA2_1B_TTT_ENABLED=false
  export T5GEMMA2_1B_AIRV_ENABLED=false
  export T5GEMMA2_1B_TTT_ITEMS=0
  export T5GEMMA2_1B_INFERENCE_ITEMS=0

  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$phase_root/logs"
  export ARC_TRAINING_LOG_DIR="$phase_root/training_logs"
  export RELOAD_PATH="$phase_root/reload"

  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$PRETRAIN_SUBDIR"
  export T5GEMMA2_1B_NVARC_HF_DATASET=mindware/arc-agi-mega
  export T5GEMMA2_1B_NVARC_HF_ARC_SOURCE=arc_json
  export T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER="${T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER:-8192}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SEED="${T5GEMMA2_1B_NVARC_PRETRAIN_SEED:-42}"
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=true
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PACK_POLICY="${T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PACK_POLICY:-anchor_then_left_trunc}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SNAKE_FRACTION="${LONG_PRETRAIN_SNAKE_FRACTION:-0.10}"

  export T5GEMMA2_1B_MAX_INPUT_LENGTH="${LONG_PRETRAIN_MAX_INPUT_LENGTH:-2048}"
  export T5GEMMA2_1B_MAX_TARGET_LENGTH="${LONG_PRETRAIN_MAX_TARGET_LENGTH:-1024}"
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH="${LONG_PRETRAIN_MAX_GENERATION_LENGTH:-1024}"
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING="${LONG_PRETRAIN_GRADIENT_CHECKPOINTING:-false}"
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$LONG_PRETRAIN_BATCH_SIZE"
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$LONG_PRETRAIN_GRAD_ACC"
  export T5GEMMA2_1B_TRAIN_NUM_PROCESSES="$LONG_PRETRAIN_NUM_PROCESSES"
  export T5GEMMA2_1B_COHORT_BATCHING="${LONG_PRETRAIN_COHORT_BATCHING:-true}"
  export T5GEMMA2_1B_COHORT_TASKS="${LONG_PRETRAIN_COHORT_TASKS:-4}"
  export T5GEMMA2_1B_EXAMPLES_PER_GROUP_PER_BATCH="${LONG_PRETRAIN_EXAMPLES_PER_GROUP_PER_BATCH:-2}"
  export T5GEMMA2_1B_LEARNING_RATE="${LONG_PRETRAIN_LR:-8e-6}"
  export T5GEMMA2_1B_WEIGHT_DECAY="${LONG_PRETRAIN_WEIGHT_DECAY:-0.01}"
  export T5GEMMA2_1B_WARMUP_RATIO="${LONG_PRETRAIN_WARMUP_RATIO:-0.03}"
  export T5GEMMA2_1B_LR_SCHEDULER_TYPE="${LONG_PRETRAIN_LR_SCHEDULER_TYPE:-linear}"
  export T5GEMMA2_1B_USE_SWP="${LONG_PRETRAIN_USE_SWP:-false}"
  export T5GEMMA2_1B_SWP_SCALE="${LONG_PRETRAIN_SWP_SCALE:-0.0}"
  export T5GEMMA2_1B_SWP_STEP_INTERVAL="${LONG_PRETRAIN_SWP_STEP_INTERVAL:-1}"
  export T5GEMMA2_1B_SWP_APPLY_AT_START="${LONG_PRETRAIN_SWP_APPLY_AT_START:-false}"
  export ARC_GLOBAL_STEP_OFFSET="${LONG_PRETRAIN_GLOBAL_STEP_OFFSET:-${ARC_GLOBAL_STEP_OFFSET:-0}}"
  export ARC_GLOBAL_EXAMPLE_OFFSET="${LONG_PRETRAIN_GLOBAL_EXAMPLE_OFFSET:-${ARC_GLOBAL_EXAMPLE_OFFSET:-0}}"
  export ARC_PRETRAIN_CHUNK_INDEX="${LONG_PRETRAIN_CHUNK_INDEX:-${ARC_PRETRAIN_CHUNK_INDEX:-0}}"
  export ARC_PRETRAIN_TOTAL_CHUNKS="${LONG_PRETRAIN_TOTAL_CHUNKS:-${ARC_PRETRAIN_TOTAL_CHUNKS:-0}}"
  export T5GEMMA2_1B_LORA_R="${LONG_PRETRAIN_LORA_R:-16}"
  export T5GEMMA2_1B_LORA_ALPHA="${LONG_PRETRAIN_LORA_ALPHA:-32}"
  export T5GEMMA2_1B_LORA_DROPOUT="${LONG_PRETRAIN_LORA_DROPOUT:-0.1}"
  export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD="${LONG_PRETRAIN_TRAIN_EMBEDDINGS_AND_LM_HEAD:-false}"
  if [[ "${T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD}" =~ ^(1|true|yes|on)$ ]]; then
    export T5GEMMA2_1B_LORA_MODULES_TO_SAVE="${LONG_PRETRAIN_LORA_MODULES_TO_SAVE:-embed_tokens,lm_head}"
  else
    export T5GEMMA2_1B_LORA_MODULES_TO_SAVE="${LONG_PRETRAIN_LORA_MODULES_TO_SAVE:-}"
  fi
  export T5GEMMA2_1B_SAVE_STEPS="$LONG_SAVE_STEPS"
  export SAVE_STEPS="$LONG_SAVE_STEPS"
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA2_1B_SAVE_OPTIMIZER="${LONG_PRETRAIN_SAVE_OPTIMIZER:-false}"
  export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-20}"
  export PRESERVE_FINETUNED_MODEL=true
  export TOTAL_TIME_HOURS="${LONG_PRETRAIN_TOTAL_TIME_HOURS:-240}"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-30}"

  cat > "$phase_root/experiment_manifest.txt" <<EOF
phase=pretrain
base_model=$BASE_MODEL
checkpoint_root=$CHECKPOINT_ROOT
pretraining_steps=$PRETRAINING_STEPS
pretraining_examples=$PRETRAINING_EXAMPLES
pretraining_seed=$T5GEMMA2_1B_NVARC_PRETRAIN_SEED
target_examples=${LONG_PRETRAIN_TARGET_EXAMPLES:-}
save_steps=$LONG_SAVE_STEPS
eval_steps_after=$LONG_EVAL_STEPS_AFTER
mixture=$T5GEMMA2_1B_NVARC_HF_SOURCES_JSON
max_input_length=$T5GEMMA2_1B_MAX_INPUT_LENGTH
max_target_length=$T5GEMMA2_1B_MAX_TARGET_LENGTH
train_batch_size=$T5GEMMA2_1B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS
num_processes=$T5GEMMA2_1B_TRAIN_NUM_PROCESSES
learning_rate=$T5GEMMA2_1B_LEARNING_RATE
lr_scheduler_type=$T5GEMMA2_1B_LR_SCHEDULER_TYPE
warmup_ratio=$T5GEMMA2_1B_WARMUP_RATIO
use_swp=$T5GEMMA2_1B_USE_SWP
swp_scale=$T5GEMMA2_1B_SWP_SCALE
swp_step_interval=$T5GEMMA2_1B_SWP_STEP_INTERVAL
swp_apply_at_start=$T5GEMMA2_1B_SWP_APPLY_AT_START
cohort_batching=$T5GEMMA2_1B_COHORT_BATCHING
cohort_tasks=$T5GEMMA2_1B_COHORT_TASKS
examples_per_group_per_batch=$T5GEMMA2_1B_EXAMPLES_PER_GROUP_PER_BATCH
support_pack_policy=$T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PACK_POLICY
snake_fraction=$T5GEMMA2_1B_NVARC_PRETRAIN_SNAKE_FRACTION
global_step_offset=$ARC_GLOBAL_STEP_OFFSET
global_example_offset=$ARC_GLOBAL_EXAMPLE_OFFSET
chunk_index=$ARC_PRETRAIN_CHUNK_INDEX
total_chunks=$ARC_PRETRAIN_TOTAL_CHUNKS
wandb_name=${WANDB_NAME:-}
wandb_run_id=${WANDB_RUN_ID:-}
wandb_run_group=${WANDB_RUN_GROUP:-}
wandb_use_global_step=${ARC_WANDB_USE_GLOBAL_STEP:-}
preserve_finetuned_model=$PRESERVE_FINETUNED_MODEL
save_total_limit=$SAVE_TOTAL_LIMIT
EOF

  echo "======================================================================"
  echo "[$(date -Is)] Long T5Gemma2 1B mixed pretrain"
  echo "run_root=$RUN_ROOT"
echo "checkpoint_root=$CHECKPOINT_ROOT"
echo "steps=$PRETRAINING_STEPS examples=$PRETRAINING_EXAMPLES save_steps=$LONG_SAVE_STEPS"
echo "pretraining_seed=$T5GEMMA2_1B_NVARC_PRETRAIN_SEED"
echo "batch=$T5GEMMA2_1B_TRAIN_BATCH_SIZE grad_acc=$T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS processes=$T5GEMMA2_1B_TRAIN_NUM_PROCESSES"
echo "======================================================================"

  if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "DRY_RUN=true; skipping pretrain launch."
    return 0
  fi

  "$PYTHON_BIN" -m src.main 2>&1 | tee "$phase_root/pretrain.log"
}

if [[ "${RUN_INITIAL_EVAL:-true}" =~ ^(1|true|yes|on)$ ]] || [[ ! "${RUN_CHECKPOINT_EVALS:-true}" =~ ^(0|false|no|off)$ ]]; then
  require_file "$ARC2_DATA"
  require_file "$ARC2_SOLUTIONS"
  require_file "$HOLDOUT_IDS_FILE"
fi

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
run_root=$RUN_ROOT
base_model=$BASE_MODEL
checkpoint_root=$CHECKPOINT_ROOT
pretrain_steps=$PRETRAINING_STEPS
pretrain_examples=$PRETRAINING_EXAMPLES
save_steps=$LONG_SAVE_STEPS
eval_steps_after=$LONG_EVAL_STEPS_AFTER
arc2_data=$ARC2_DATA
arc2_solutions=$ARC2_SOLUTIONS
holdout_ids_file=$HOLDOUT_IDS_FILE
EOF

echo "[$(date -Is)] Queue start: T5Gemma2 1B long mixed pretrain + checkpoint evals"
echo "run_root=$RUN_ROOT"
echo "checkpoint_root=$CHECKPOINT_ROOT"
echo "disk=$(df -h "$RUN_BASE" | tail -1)"

wait_for_prior_session

if [[ "${RUN_INITIAL_EVAL:-true}" =~ ^(1|true|yes|on)$ ]]; then
  echo "[$(date -Is)] Running untrained/base eval before pretraining"
  run_eval_harness "0"
fi

run_pretrain

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; queue validation complete."
  exit 0
fi

if [[ "${RUN_CHECKPOINT_EVALS:-true}" =~ ^(0|false|no|off)$ ]]; then
  echo "[$(date -Is)] RUN_CHECKPOINT_EVALS=false; pretraining phase complete, skipping checkpoint eval harness."
  exit 0
fi

if ! has_model_weights "$CHECKPOINT_ROOT"; then
  echo "ERROR: expected final checkpoint root missing weights: $CHECKPOINT_ROOT" >&2
  exit 1
fi

echo "[$(date -Is)] Running checkpoint evals: $LONG_EVAL_STEPS_AFTER"
run_eval_harness "$LONG_EVAL_STEPS_AFTER"

echo "[$(date -Is)] Queue complete: T5Gemma2 1B long mixed pretrain + checkpoint evals"
