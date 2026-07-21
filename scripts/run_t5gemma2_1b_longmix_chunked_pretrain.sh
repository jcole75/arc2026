#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"

BASE_MODEL_INITIAL="${BASE_MODEL_INITIAL:-${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}}"
TOTAL_EXAMPLES="${TOTAL_EXAMPLES:-5000000}"
CHUNK_EXAMPLES="${CHUNK_EXAMPLES:-100000}"
INITIAL_COMPLETED_EXAMPLES="${INITIAL_COMPLETED_EXAMPLES:-0}"
INITIAL_COMPLETED_STEPS="${INITIAL_COMPLETED_STEPS:-0}"
CHUNK_INDEX_OFFSET="${CHUNK_INDEX_OFFSET:-0}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-1}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
SAVE_STEPS="${SAVE_STEPS:-}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-2048}"
RUN_ID="${RUN_ID:-t5gemma2_1b_longmix_5m_${STAMP}}"
RUN_ROOT_BASE="${RUN_ROOT_BASE:-$RUN_BASE/$RUN_ID}"
MODEL_ROOT="${MODEL_ROOT:-$MODEL_BASE/$RUN_ID}"
STATE_DIR="$RUN_ROOT_BASE/state"
CURRENT_MODEL_FILE="$STATE_DIR/current_model.txt"
STOP_AFTER_CHUNK="${STOP_AFTER_CHUNK:-0}"
STOP_AFTER_CURRENT_FILE="$STATE_DIR/stop_after_current_chunk"
RUN_CHUNK_EVALS="${RUN_CHUNK_EVALS:-false}"
EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-20000}"
PRETRAIN_WANDB_RUN_ID="${LONG_PRETRAIN_WANDB_RUN_ID:-${RUN_ID}_pretrain}"
PRETRAIN_WANDB_NAME="${LONG_PRETRAIN_WANDB_NAME:-${RUN_ID}_pretrain}"
PRETRAIN_WANDB_GROUP="${LONG_PRETRAIN_WANDB_GROUP:-$RUN_ID}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT_BASE" "$MODEL_ROOT" "$STATE_DIR"
exec > >(tee -a "$RUN_ROOT_BASE/chunked_pretrain.log") 2>&1

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  :
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

BASE_PRETRAIN_SEED="${BASE_PRETRAIN_SEED:-${T5GEMMA2_1B_NVARC_PRETRAIN_SEED:-42}}"
PRETRAIN_SEED_STRIDE="${PRETRAIN_SEED_STRIDE:-1009}"

if (( TRAIN_BATCH_SIZE < 1 || GRAD_ACC < 1 || NUM_PROCESSES < 1 )); then
  echo "ERROR: TRAIN_BATCH_SIZE, GRAD_ACC, and NUM_PROCESSES must be positive." >&2
  exit 1
fi
if (( TOTAL_EXAMPLES < 1 || CHUNK_EXAMPLES < 1 )); then
  echo "ERROR: TOTAL_EXAMPLES and CHUNK_EXAMPLES must be positive." >&2
  exit 1
fi
if [[ ! "$BASE_PRETRAIN_SEED" =~ ^-?[0-9]+$ || ! "$PRETRAIN_SEED_STRIDE" =~ ^[0-9]+$ || "$PRETRAIN_SEED_STRIDE" == "0" ]]; then
  echo "ERROR: BASE_PRETRAIN_SEED must be an integer and PRETRAIN_SEED_STRIDE must be a positive integer." >&2
  exit 1
fi

global_batch=$(( TRAIN_BATCH_SIZE * GRAD_ACC * NUM_PROCESSES ))
initial_remaining=$(( TOTAL_EXAMPLES - INITIAL_COMPLETED_EXAMPLES ))
if (( initial_remaining < 0 )); then
  initial_remaining=0
fi
planned_new_chunks=$(( (initial_remaining + CHUNK_EXAMPLES - 1) / CHUNK_EXAMPLES ))
total_chunks=$(( CHUNK_INDEX_OFFSET + planned_new_chunks ))
current_model="$BASE_MODEL_INITIAL"
completed_examples="$INITIAL_COMPLETED_EXAMPLES"
completed_steps="$INITIAL_COMPLETED_STEPS"
completed_chunks="$CHUNK_INDEX_OFFSET"
if [[ -s "$STATE_DIR/progress.tsv" ]]; then
  completed_chunks="$(awk 'NF && $1 ~ /^[0-9]+$/ {c=$1} END {print c+0}' "$STATE_DIR/progress.tsv")"
  completed_examples="$(awk 'NF && $1 ~ /^[0-9]+$/ {e=$2} END {print e+0}' "$STATE_DIR/progress.tsv")"
  completed_steps="$(awk 'NF && $1 ~ /^[0-9]+$/ {s=$4} END {print s+0}' "$STATE_DIR/progress.tsv")"
fi
if [[ -f "$CURRENT_MODEL_FILE" ]]; then
  current_model="$(<"$CURRENT_MODEL_FILE")"
fi

cat > "$RUN_ROOT_BASE/manifest.txt" <<EOF
run_id=$RUN_ID
stamp=$STAMP
root_dir=$ROOT_DIR
run_root=$RUN_ROOT_BASE
model_root=$MODEL_ROOT
base_model_initial=$BASE_MODEL_INITIAL
total_examples=$TOTAL_EXAMPLES
chunk_examples=$CHUNK_EXAMPLES
initial_completed_examples=$INITIAL_COMPLETED_EXAMPLES
initial_completed_steps=$INITIAL_COMPLETED_STEPS
chunk_index_offset=$CHUNK_INDEX_OFFSET
global_batch=$global_batch
train_batch_size=$TRAIN_BATCH_SIZE
grad_acc=$GRAD_ACC
num_processes=$NUM_PROCESSES
max_input_length=$MAX_INPUT_LENGTH
base_pretrain_seed=$BASE_PRETRAIN_SEED
pretrain_seed_stride=$PRETRAIN_SEED_STRIDE
pretrain_wandb_run_id=$PRETRAIN_WANDB_RUN_ID
pretrain_wandb_name=$PRETRAIN_WANDB_NAME
pretrain_wandb_group=$PRETRAIN_WANDB_GROUP
long_pretrain_lr=${LONG_PRETRAIN_LR:-8e-6}
long_pretrain_snake_fraction=${LONG_PRETRAIN_SNAKE_FRACTION:-0.10}
long_pretrain_use_swp=false
run_chunk_evals=$RUN_CHUNK_EVALS
eval_every_steps=$EVAL_EVERY_STEPS
EOF

echo "======================================================================"
echo "[$(date -Is)] Chunked T5Gemma2 1B long-mix pretraining"
echo "run_id=$RUN_ID"
echo "total_examples=$TOTAL_EXAMPLES chunk_examples=$CHUNK_EXAMPLES chunks=$total_chunks"
echo "initial_completed_examples=$INITIAL_COMPLETED_EXAMPLES initial_completed_steps=$INITIAL_COMPLETED_STEPS"
echo "resume_completed_examples=$completed_examples resume_completed_steps=$completed_steps completed_chunks=$completed_chunks"
echo "batch=$TRAIN_BATCH_SIZE grad_acc=$GRAD_ACC processes=$NUM_PROCESSES global_batch=$global_batch"
echo "base_pretrain_seed=$BASE_PRETRAIN_SEED pretrain_seed_stride=$PRETRAIN_SEED_STRIDE"
echo "model_root=$MODEL_ROOT"
echo "======================================================================"

run_chunk_eval() {
  local eval_step="$1"
  local model_path="$2"
  if [[ ! "$RUN_CHUNK_EVALS" =~ ^(1|true|yes|on)$ ]]; then
    return 0
  fi
  if (( EVAL_EVERY_STEPS > 0 && eval_step % EVAL_EVERY_STEPS != 0 )); then
    return 0
  fi
  local eval_root="$RUN_ROOT_BASE/checkpoint_evals"
  mkdir -p "$eval_root"
  echo "[$(date -Is)] Running checkpoint eval for cumulative_step=$eval_step model=$model_path"
  LONG_EVAL_CHECKPOINT_SPECS="$eval_step=$model_path" \
  LONG_EVAL_WANDB_RUN_ID="${LONG_EVAL_WANDB_RUN_ID:-${RUN_ID}_eval}" \
  LONG_EVAL_WANDB_NAME="${LONG_EVAL_WANDB_NAME:-${RUN_ID}_checkpoint_eval}" \
  WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$RUN_ID}" \
  WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/long_pretrain_eval_harness.py" \
    --run-root "$eval_root" \
    --base-model "$BASE_MODEL_INITIAL" \
    --checkpoint-root "$MODEL_ROOT" \
    --eval-steps "$eval_step" \
    --allow-missing-checkpoints
}

for ((chunk=completed_chunks + 1; chunk<=total_chunks; chunk++)); do
  remaining=$(( TOTAL_EXAMPLES - completed_examples ))
  if (( remaining <= 0 )); then
    break
  fi
  this_examples=$CHUNK_EXAMPLES
  if (( remaining < this_examples )); then
    this_examples=$remaining
  fi
  this_steps=$(( (this_examples + global_batch - 1) / global_batch ))
  if [[ -n "${SAVE_STEPS:-}" && "$SAVE_STEPS" =~ ^[0-9]+$ && "$SAVE_STEPS" -gt 0 ]]; then
    this_save_steps="$SAVE_STEPS"
  else
    this_save_steps="$this_steps"
  fi
  chunk_name="$(printf 'chunk_%04d' "$chunk")"
  chunk_run_root="$RUN_ROOT_BASE/$chunk_name"
  chunk_subdir="$RUN_ID/$chunk_name"
  chunk_model="$MODEL_BASE/$chunk_subdir"
  chunk_seed=$(( BASE_PRETRAIN_SEED + (chunk - 1) * PRETRAIN_SEED_STRIDE ))

  echo "----------------------------------------------------------------------"
  echo "[$(date -Is)] Starting $chunk_name/$total_chunks"
  echo "base_model=$current_model"
  echo "examples=$this_examples steps=$this_steps save_steps=$this_save_steps data_seed=$chunk_seed"
  echo "output=$chunk_model"
  echo "----------------------------------------------------------------------"

  BASE_MODEL="$current_model" \
  PRETRAIN_SUBDIR="$chunk_subdir" \
  RUN_ROOT="$chunk_run_root" \
  STAMP="${STAMP}_${chunk_name}" \
  WANDB_RUN_GROUP="$PRETRAIN_WANDB_GROUP" \
  WANDB_GROUP="$PRETRAIN_WANDB_GROUP" \
  WANDB_NAME="$PRETRAIN_WANDB_NAME" \
  WANDB_RUN_NAME="$PRETRAIN_WANDB_NAME" \
  WANDB_RUN_ID="$PRETRAIN_WANDB_RUN_ID" \
  WANDB_RESUME="${WANDB_RESUME:-allow}" \
  ARC_WANDB_USE_GLOBAL_STEP=true \
  LONG_PRETRAIN_WANDB_RUN_ID="$PRETRAIN_WANDB_RUN_ID" \
  LONG_PRETRAIN_WANDB_NAME="$PRETRAIN_WANDB_NAME" \
  WAIT_SESSION=none \
  RUN_INITIAL_EVAL=false \
  RUN_CHECKPOINT_EVALS=false \
  LONG_PRETRAIN_EXAMPLES="$this_examples" \
  LONG_PRETRAIN_STEPS="$this_steps" \
  LONG_PRETRAIN_GLOBAL_STEP_OFFSET="$completed_steps" \
  LONG_PRETRAIN_GLOBAL_EXAMPLE_OFFSET="$completed_examples" \
  LONG_PRETRAIN_CHUNK_INDEX="$chunk" \
  LONG_PRETRAIN_TOTAL_CHUNKS="$total_chunks" \
  T5GEMMA2_1B_NVARC_PRETRAIN_SEED="$chunk_seed" \
  PRETRAINING_SEED="$chunk_seed" \
  ARC_PRETRAIN_CHUNK_DATA_SEED="$chunk_seed" \
  LONG_PRETRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE" \
  LONG_PRETRAIN_GRAD_ACC="$GRAD_ACC" \
  LONG_PRETRAIN_NUM_PROCESSES="$NUM_PROCESSES" \
  LONG_PRETRAIN_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH" \
  LONG_PRETRAIN_LR="${LONG_PRETRAIN_LR:-8e-6}" \
  LONG_PRETRAIN_WARMUP_RATIO="${LONG_PRETRAIN_WARMUP_RATIO:-0.03}" \
  LONG_PRETRAIN_LR_SCHEDULER_TYPE="${LONG_PRETRAIN_LR_SCHEDULER_TYPE:-linear}" \
  LONG_PRETRAIN_USE_SWP=false \
  LONG_PRETRAIN_SWP_SCALE=0.0 \
  LONG_PRETRAIN_SWP_APPLY_AT_START=false \
  LONG_PRETRAIN_SNAKE_FRACTION="${LONG_PRETRAIN_SNAKE_FRACTION:-0.10}" \
  LONG_EVAL_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH" \
  LONG_SAVE_STEPS="$this_save_steps" \
  SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}" \
  bash "$ROOT_DIR/scripts/queue_t5gemma2_1b_longmix_pretrain_evals_20260621.sh"

  if [[ ! -f "$chunk_model/adapter_model.safetensors" && ! -f "$chunk_model/adapter_model.bin" ]]; then
    echo "ERROR: expected adapter weights missing after $chunk_name: $chunk_model" >&2
    exit 1
  fi
  current_model="$chunk_model"
  printf '%s\n' "$current_model" > "$CURRENT_MODEL_FILE"
  completed_examples=$(( completed_examples + this_examples ))
  completed_steps=$(( completed_steps + this_steps ))
  printf '%s\t%s\t%s\t%s\t%s\n' "$chunk" "$completed_examples" "$this_steps" "$completed_steps" "$current_model" >> "$STATE_DIR/progress.tsv"
  echo "[$(date -Is)] Completed $chunk_name; cumulative_examples=$completed_examples cumulative_steps=$completed_steps"
  run_chunk_eval "$completed_steps" "$current_model"
  if (( STOP_AFTER_CHUNK > 0 && chunk >= STOP_AFTER_CHUNK )); then
    echo "[$(date -Is)] STOP_AFTER_CHUNK=$STOP_AFTER_CHUNK reached after $chunk_name; exiting."
    exit 0
  fi
  if [[ -f "$STOP_AFTER_CURRENT_FILE" ]]; then
    echo "[$(date -Is)] stop-after-current sentinel found; exiting after $chunk_name."
    exit 0
  fi
done

echo "[$(date -Is)] Chunked pretraining complete. final_model=$current_model"
