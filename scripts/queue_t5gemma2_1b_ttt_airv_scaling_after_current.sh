#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${T5GEMMA2_1B_SCALING_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/work/t5gemma2_1b_ttt_airv_scaling_${STAMP}}"
WAIT_SESSION="${WAIT_SESSION:-t5gemma2_1b_repretrain10k_ttt500_inf50}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-300}"

CURRENT_10K_CHECKPOINT="${CURRENT_10K_CHECKPOINT:-/media/jcole75/Acer/arc2026-models/pretrained/t5gemma2_1b_numericchars_nvarc_v2_20260611_repretrain10k}"
export ARC_PRETRAINED_DIR="${ARC_PRETRAINED_DIR:-/media/jcole75/Acer/arc2026-models/pretrained}"
CONTINUED_SUBDIR="${CONTINUED_SUBDIR:-t5gemma2_1b_numericchars_nvarc_v2_${STAMP}_plus10k}"
CONTINUED_CHECKPOINT="$ARC_PRETRAINED_DIR/$CONTINUED_SUBDIR"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

load_env() {
  if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
  elif [[ -f "$ROOT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT_DIR/.env"
    set +a
  fi
  export HF_TOKEN="${HUGGINGFACE_TOKEN:-${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
}

checkpoint_ready() {
  local path="$1"
  [[ -f "$path/adapter_config.json" ]] || return 1
  [[ -f "$path/adapter_model.safetensors" || -f "$path/adapter_model.bin" ]] || return 1
}

wait_for_gpu_idle() {
  local idle_count=0
  while true; do
    local compute
    compute="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -z "$compute" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "[$(date -Is)] GPU compute idle for two polls."
        return 0
      fi
      echo "[$(date -Is)] GPU compute idle; waiting one more poll."
    else
      idle_count=0
      echo "[$(date -Is)] Waiting for GPU compute to go idle; active PIDs: $compute"
    fi
    sleep "${GPU_POLL_SECONDS:-60}"
  done
}

mkdir -p logs "$RUN_ROOT"
MASTER_LOG="logs/t5gemma2_1b_ttt_airv_scaling_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

load_env

echo "[$(date -Is)] T5Gemma2 1B numericchars TTT/AIRV scaling queue"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "run_root=$RUN_ROOT"
echo "master_log=$MASTER_LOG"
echo "wait_session=${WAIT_SESSION:-<none>}"
echo "current_10k_checkpoint=$CURRENT_10K_CHECKPOINT"
echo "continued_checkpoint=$CONTINUED_CHECKPOINT"

if [[ -n "$WAIT_SESSION" ]]; then
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
    echo "[$(date -Is)] Waiting for tmux session '$WAIT_SESSION' to finish..."
    sleep "$WAIT_POLL_SECONDS"
  done
fi
wait_for_gpu_idle

if ! checkpoint_ready "$CURRENT_10K_CHECKPOINT"; then
  echo "[$(date -Is)] Missing or incomplete 10k checkpoint: $CURRENT_10K_CHECKPOINT" >&2
  find "$CURRENT_10K_CHECKPOINT" -maxdepth 2 -type f -printf '%p %s\n' 2>/dev/null | head -n 40 >&2 || true
  exit 2
fi

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-1}"
export ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true
export ARC_DISABLE_UNSLOTH_IMPORT=1
export T5GEMMA2_1B_FAST_BACKEND=transformers

export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
export ARC_DATA_PATH="$DATA_PATH"
export TEST_MODE=true
export TEST_MODE_NUM_TASKS="${T5GEMMA2_1B_GRID_NUM_TASKS:-10}"
export TEST_MODE_SAMPLE_SEED="${T5GEMMA2_1B_GRID_SAMPLE_SEED:-42}"
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-}"
export GLOBAL_TTT_ENABLED=true
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-96}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export SE="${SE:-1}"

export T5GEMMA2_1B_GRID_TTT_ITEMS="${T5GEMMA2_1B_GRID_TTT_ITEMS:-0,100,500,1000}"
export T5GEMMA2_1B_GRID_INFERENCE_ITEMS="${T5GEMMA2_1B_GRID_INFERENCE_ITEMS:-0,25,50,100}"
export T5GEMMA2_1B_TASK_GROUP_SIZE=0
export T5GEMMA2_1B_TRAIN_BATCH_SIZE="${T5GEMMA2_1B_TRAIN_BATCH_SIZE:-2}"
export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="${T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS:-1}"
export T5GEMMA2_1B_EVAL_BATCH_SIZE="${T5GEMMA2_1B_EVAL_BATCH_SIZE:-25}"
export T5GEMMA2_1B_MAX_INPUT_LENGTH="${T5GEMMA2_1B_MAX_INPUT_LENGTH:-2048}"
export T5GEMMA2_1B_MAX_TARGET_LENGTH="${T5GEMMA2_1B_MAX_TARGET_LENGTH:-1024}"
export T5GEMMA2_1B_MAX_GENERATION_LENGTH="${T5GEMMA2_1B_MAX_GENERATION_LENGTH:-1024}"
export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING="${T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING:-false}"
export T5GEMMA2_1B_LEFT_TRUNCATION="${T5GEMMA2_1B_LEFT_TRUNCATION:-true}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
data_path=$DATA_PATH
test_mode_num_tasks=$TEST_MODE_NUM_TASKS
test_mode_sample_seed=$TEST_MODE_SAMPLE_SEED
ttt_items=$T5GEMMA2_1B_GRID_TTT_ITEMS
inference_items=$T5GEMMA2_1B_GRID_INFERENCE_ITEMS
task_group_size=0
current_10k_checkpoint=$CURRENT_10K_CHECKPOINT
continued_checkpoint=$CONTINUED_CHECKPOINT
continued_pretraining_steps=10000
continued_pretraining_examples=50000
EOF

run_grid() {
  local phase="$1"
  local checkpoint="$2"
  local title="$3"
  local report_prefix="t5gemma2_1b_ttt_airv_scaling_${STAMP}_${phase}"
  local run_log="logs/${report_prefix}.phase.log"

  echo "[$(date -Is)] Starting grid phase: $phase"
  echo "checkpoint=$checkpoint"
  echo "report_prefix=$report_prefix"
  export MODEL_CONFIG_MODULES="t5gemma2_1b_numericchars_nvarc_ttt_airv_grid"
  export MODEL_PATHS="$checkpoint"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$checkpoint"
  export RELOAD_PATH="$RUN_ROOT/reload_${phase}"
  export PRESERVE_FINETUNED_MODEL=false
  export ARC_LOG_DIR="$RUN_ROOT/logs_${phase}"
  export ARC_TRAINING_LOG_DIR="$RUN_ROOT/training_logs_${phase}"

  set +e
  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "$report_prefix" \
    --title "$title" \
    --run-title "t5gemma2_1b_${phase}_combo{combo_id}" \
    2>&1 | tee "$run_log"
  local status="${PIPESTATUS[0]}"
  set -e

  echo "[$(date -Is)] Finished grid phase: $phase status=$status"
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi
}

continue_pretrain() {
  if [[ "${SKIP_CONTINUE_PRETRAIN_IF_READY:-true}" =~ ^(1|true|yes|on)$ ]] && checkpoint_ready "$CONTINUED_CHECKPOINT"; then
    echo "[$(date -Is)] Reusing existing continued checkpoint: $CONTINUED_CHECKPOINT"
    return 0
  fi
  echo "[$(date -Is)] Starting +10k pretraining continuation"
  export MODEL_CONFIG_MODULES="t5gemma2_1b_numericchars_nvarc"
  export MODEL_PATHS="$CURRENT_10K_CHECKPOINT"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$CURRENT_10K_CHECKPOINT"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$CONTINUED_SUBDIR"
  export PRETRAINING_EXAMPLES="${T5GEMMA2_1B_CONTINUE_PRETRAIN_EXAMPLES:-50000}"
  export PRETRAINING_STEPS="${T5GEMMA2_1B_CONTINUE_PRETRAIN_STEPS:-10000}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
  export TEST_MODE_TTT_ITEMS=0
  export TEST_MODE_INFERENCE_ITEMS=0
  export T5GEMMA2_1B_TTT_ITEMS=0
  export T5GEMMA2_1B_INFERENCE_ITEMS=0
  export RELOAD_PATH="$RUN_ROOT/reload_continue_pretrain"
  export PRESERVE_FINETUNED_MODEL=false
  export ARC_LOG_DIR="$RUN_ROOT/logs_continue_pretrain"
  export ARC_TRAINING_LOG_DIR="$RUN_ROOT/training_logs_continue_pretrain"

  set +e
  "$PYTHON_BIN" -m src.main 2>&1 | tee "logs/t5gemma2_1b_continue_pretrain_${STAMP}.phase.log"
  local status="${PIPESTATUS[0]}"
  set -e

  echo "[$(date -Is)] Finished +10k pretraining continuation status=$status"
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi
  if ! checkpoint_ready "$CONTINUED_CHECKPOINT"; then
    echo "[$(date -Is)] Continued checkpoint missing or incomplete: $CONTINUED_CHECKPOINT" >&2
    find "$CONTINUED_CHECKPOINT" -maxdepth 2 -type f -printf '%p %s\n' 2>/dev/null | head -n 40 >&2 || true
    exit 3
  fi
}

run_grid \
  "pre10k" \
  "$CURRENT_10K_CHECKPOINT" \
  "T5Gemma2 1B numericchars ARC 1.5 10-task TTT/AIRV grid after 10k pretraining"

continue_pretrain

run_grid \
  "pre20k" \
  "$CONTINUED_CHECKPOINT" \
  "T5Gemma2 1B numericchars ARC 1.5 10-task TTT/AIRV grid after 20k total pretraining"

echo "[$(date -Is)] Reports written:"
ls -1t "test_reports/t5gemma2_1b_ttt_airv_scaling_${STAMP}"* 2>/dev/null || true
echo "[$(date -Is)] T5Gemma2 scaling queue complete"
