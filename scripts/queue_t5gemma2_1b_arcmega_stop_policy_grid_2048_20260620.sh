#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/t5gemma2_1b_arcmega_stop_policy_grid_2048_${STAMP}}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"
CHECKPOINT="${CHECKPOINT:-$MODEL_BASE/t5gemma2_1b_numericchars_arcmega_good10k_20260619_180901}"

ARC15_DATA="${ARC15_DATA:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
ARC15_SOLUTIONS="${ARC15_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
ARC15_HARD10_TASK_IDS="${ARC15_HARD10_TASK_IDS:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"

MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-2048}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
MAX_GENERATION_LENGTH="${MAX_GENERATION_LENGTH:-1024}"
INFERENCE_ITEMS_PER_TEST_ITEM="${INFERENCE_ITEMS_PER_TEST_ITEM:-50}"
FIXED_TTT_ITEMS="${FIXED_TTT_ITEMS:-500}"
EARLY_STOP_TTT_ITEMS="${EARLY_STOP_TTT_ITEMS:-2000}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
EARLY_STOP_MAX_STEPS="${EARLY_STOP_MAX_STEPS:-2000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-50}"
RUN_ROWS="${RUN_ROWS:-hard10_fixed,hard10_es100,hard30_fixed,hard30_es999,hard30_es100}"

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
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-t5gemma2-1b-arcmega-stopgrid-2048-$STAMP}"
  export WANDB_GROUP="$WANDB_RUN_GROUP"
  export WANDB_NAME="$name"
  export WANDB_RUN_NAME="$name"
  export WANDB_JOB_TYPE="$job_type"
  export WANDB_DIR="$dir/wandb"
  mkdir -p "$WANDB_DIR"
}

arc15_hard30_ids() {
  "$PYTHON_BIN" - "$ARC15_DATA" "$ARC15_HARD10_TASK_IDS" <<'PY'
import json
import re
import sys

data_path = sys.argv[1]
seed_ids = [part.strip() for part in sys.argv[2].split(",") if part.strip()]
with open(data_path, "r", encoding="utf-8") as handle:
    data = json.load(handle)

def sort_key(task_id: str):
    match = re.search(r"(\d+)$", task_id)
    return (0, int(match.group(1))) if match else (1, task_id)

selected = []
for task_id in seed_ids:
    if task_id in data and task_id not in selected:
        selected.append(task_id)
for task_id in sorted(data, key=sort_key):
    if task_id not in selected:
        selected.append(task_id)
    if len(selected) >= 30:
        break
print(",".join(selected[:30]))
PY
}

run_eval() {
  local label="$1"
  local task_ids="$2"
  local num_tasks="$3"
  local ttt_items="$4"
  local early_stop_enabled="$5"
  local early_stop_threshold="$6"
  local total_hours="$7"
  local phase_root="$RUN_ROOT/$label"

  mkdir -p "$phase_root/logs" "$phase_root/training_logs" "$phase_root/reload"
  base_env
  wandb_env "t5gemma2-1b-arcmega-${label}-$STAMP" "ttt_airv_eval" "$phase_root"

  export RUN_NAME="t5gemma2_1b_arcmega_${label}_${STAMP}"
  export DATA_PATH="$ARC15_DATA"
  export ARC_DATA_PATH="$ARC15_DATA"
  export SOLUTIONS_PATH="$ARC15_SOLUTIONS"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_TASK_IDS="$task_ids"
  export TEST_MODE_NUM_TASKS="$num_tasks"
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS="$ttt_items"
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
  export T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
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

  export T5GEMMA2_1B_EARLY_STOP_ENABLED="$early_stop_enabled"
  export T5GEMMA2_1B_EARLY_STOP_ACCURACY="$early_stop_threshold"
  export T5GEMMA2_1B_EARLY_STOP_PATIENCE="$EARLY_STOP_PATIENCE"
  export T5GEMMA2_1B_EARLY_STOP_TRAIN_UNTIL_STOP="$early_stop_enabled"
  export T5GEMMA2_1B_EARLY_STOP_MAX_STEPS="$EARLY_STOP_MAX_STEPS"
  export T5GEMMA2_1B_EARLY_STOP_MAX_EPOCHS=20
  export T5GEMMA2_1B_MAX_STEPS=-1

  export T5GEMMA2_1B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
  export T5GEMMA2_1B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH="$MAX_GENERATION_LENGTH"
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_GENERATION_USE_CACHE=true
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE"
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$GRADIENT_ACCUMULATION_STEPS"
  export T5GEMMA2_1B_EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
  export T5GEMMA2_1B_USE_DYNAMIC_BATCHING=false
  export T5GEMMA2_1B_MAX_TOKENS_PER_BATCH=120000
  export T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE=128
  export T5GEMMA2_1B_LEARNING_RATE=5e-5
  export T5GEMMA2_1B_WEIGHT_DECAY=0.01
  export T5GEMMA2_1B_WARMUP_RATIO=0.03
  export T5GEMMA2_1B_LORA_R=16
  export T5GEMMA2_1B_LORA_ALPHA=32
  export T5GEMMA2_1B_LORA_DROPOUT=0.1
  export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD=true
  export T5GEMMA2_1B_LORA_MODULES_TO_SAVE=embed_tokens,lm_head
  export T5GEMMA2_1B_SAVE_STEPS=1000
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA2_1B_SAVE_OPTIMIZER=false
  export T5GEMMA2_1B_LOGGING_STEPS=10
  export ARC_SUBMISSION_OVERSIZE_GRID_POLICY="${ARC_SUBMISSION_OVERSIZE_GRID_POLICY:-clamp}"
  export TOTAL_TIME_HOURS="$total_hours"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

  cat > "$phase_root/experiment_manifest.txt" <<EOF
phase=eval
label=$label
checkpoint=$CHECKPOINT
data_path=$ARC15_DATA
solutions_path=$ARC15_SOLUTIONS
task_ids=$TEST_MODE_TASK_IDS
num_tasks=$TEST_MODE_NUM_TASKS
ttt_items_per_group=$ttt_items
inference_items_per_test_item=$INFERENCE_ITEMS_PER_TEST_ITEM
early_stop_enabled=$early_stop_enabled
early_stop_threshold=$early_stop_threshold
early_stop_patience=$EARLY_STOP_PATIENCE
early_stop_max_steps=$EARLY_STOP_MAX_STEPS
max_input_length=$MAX_INPUT_LENGTH
max_target_length=$MAX_TARGET_LENGTH
max_generation_length=$MAX_GENERATION_LENGTH
left_truncation=true
generation_use_cache=true
train_batch_size=$TRAIN_BATCH_SIZE
gradient_accumulation_steps=$GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$EVAL_BATCH_SIZE
EOF

  echo "======================================================================"
  echo "[$(date -Is)] Eval $label from $CHECKPOINT"
  echo "tasks=$TEST_MODE_TASK_IDS"
  echo "settings: ttt=$ttt_items inf_per_test_item=$INFERENCE_ITEMS_PER_TEST_ITEM input=$MAX_INPUT_LENGTH bs=$TRAIN_BATCH_SIZE ga=$GRADIENT_ACCUMULATION_STEPS eval_bs=$EVAL_BATCH_SIZE cache=true early_stop=$early_stop_enabled threshold=$early_stop_threshold patience=$EARLY_STOP_PATIENCE"
  echo "run_dir=$phase_root"
  echo "======================================================================"

  if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "DRY_RUN=true; skipping eval launch for $label."
    return 0
  fi

  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "t5gemma2_1b_arcmega_${label}_${STAMP}" \
    --title "T5Gemma2 1B arc-agi-mega ${label}" \
    --run-title "t5gemma2_1b_arcmega_${label}_combo{combo_id}" \
    2>&1 | tee "$phase_root/eval.log"

  if [[ -f submission.json ]]; then
    cp submission.json "$phase_root/submission.json"
  fi
  if [[ -d scoring_visualizations ]]; then
    mkdir -p "$phase_root/scoring_visualizations"
    cp -a scoring_visualizations/. "$phase_root/scoring_visualizations/"
  fi
}

run_row() {
  case "$1" in
    hard10_fixed)
      run_eval "arc15_hard10_2048_fixed500_airv50" "$ARC15_HARD10_TASK_IDS" 10 "$FIXED_TTT_ITEMS" false 100 12
      ;;
    hard10_es100)
      run_eval "arc15_hard10_2048_es100p3_max2000_airv50" "$ARC15_HARD10_TASK_IDS" 10 "$EARLY_STOP_TTT_ITEMS" true 100 18
      ;;
    hard30_fixed)
      run_eval "arc15_hard30_2048_fixed500_airv50" "$ARC15_HARD30_TASK_IDS" 30 "$FIXED_TTT_ITEMS" false 100 24
      ;;
    hard30_es999)
      run_eval "arc15_hard30_2048_es999p3_max2000_airv50" "$ARC15_HARD30_TASK_IDS" 30 "$EARLY_STOP_TTT_ITEMS" true 99.9 48
      ;;
    hard30_es100)
      run_eval "arc15_hard30_2048_es100p3_max2000_airv50" "$ARC15_HARD30_TASK_IDS" 30 "$EARLY_STOP_TTT_ITEMS" true 100 48
      ;;
    *)
      echo "ERROR: unknown row '$1'. Set RUN_ROWS to a comma-separated subset of hard10_fixed,hard10_es100,hard30_fixed,hard30_es999,hard30_es100." >&2
      exit 1
      ;;
  esac
}

require_file "$ARC15_DATA"
require_file "$ARC15_SOLUTIONS"

if ! has_model_weights "$CHECKPOINT"; then
  echo "ERROR: expected checkpoint not found or has no weights: $CHECKPOINT" >&2
  exit 1
fi

ARC15_HARD30_TASK_IDS="${ARC15_HARD30_TASK_IDS:-$(arc15_hard30_ids)}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
run_root=$RUN_ROOT
checkpoint=$CHECKPOINT
rows=$RUN_ROWS
arc15_hard10_task_ids=$ARC15_HARD10_TASK_IDS
arc15_hard30_task_ids=$ARC15_HARD30_TASK_IDS
max_input_length=$MAX_INPUT_LENGTH
fixed_ttt_items=$FIXED_TTT_ITEMS
early_stop_ttt_items=$EARLY_STOP_TTT_ITEMS
inference_items_per_test_item=$INFERENCE_ITEMS_PER_TEST_ITEM
early_stop_patience=$EARLY_STOP_PATIENCE
early_stop_max_steps=$EARLY_STOP_MAX_STEPS
train_batch_size=$TRAIN_BATCH_SIZE
gradient_accumulation_steps=$GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$EVAL_BATCH_SIZE
generation_use_cache=true
EOF

echo "[$(date -Is)] Queue start: T5Gemma2 1B ArcMega stop-policy grid at 2048"
echo "run_root=$RUN_ROOT"
echo "checkpoint=$CHECKPOINT"
echo "rows=$RUN_ROWS"
echo "disk=$(df -h /media/jcole75/8T | tail -1)"
echo "gpu=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits | head -1 || true)"

IFS=',' read -r -a selected_rows <<< "$RUN_ROWS"
for row_name in "${selected_rows[@]}"; do
  row_name="$(echo "$row_name" | xargs)"
  [[ -z "$row_name" ]] && continue
  run_row "$row_name"
done

echo "[$(date -Is)] Queue complete: T5Gemma2 1B ArcMega stop-policy grid at 2048"
