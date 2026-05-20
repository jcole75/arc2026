#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/jcole75/arc2026}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_DIR:-$ROOT/benchmark_results/local_qwen4b_codet5_submission_validation_${STAMP}}"
LOG_PATH="$RUN_DIR/run.log"

WAIT_FOR_GPU_FREE="${WAIT_FOR_GPU_FREE:-1}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-60}"
GPU_IDLE_POLLS="${GPU_IDLE_POLLS:-2}"
VALIDATION_TASKS="${VALIDATION_TASKS:-30}"
VALIDATION_SEED="${VALIDATION_SEED:-42}"
VALIDATION_TTT_ITEMS="${VALIDATION_TTT_ITEMS:-10000}"
VALIDATION_INFERENCE_ITEMS="${VALIDATION_INFERENCE_ITEMS:-5000}"

mkdir -p "$RUN_DIR"
cd "$ROOT"

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$LOG_PATH"
}

wait_for_gpu() {
  if [[ "$WAIT_FOR_GPU_FREE" != "1" ]]; then
    log "WAIT_FOR_GPU_FREE=$WAIT_FOR_GPU_FREE; starting immediately."
    return 0
  fi

  local idle_count=0
  while true; do
    local compute
    compute="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
    if [[ -z "$compute" ]]; then
      idle_count=$((idle_count + 1))
      log "GPU compute is idle ($idle_count/$GPU_IDLE_POLLS)."
      if [[ "$idle_count" -ge "$GPU_IDLE_POLLS" ]]; then
        return 0
      fi
    else
      idle_count=0
      log "Waiting for GPU compute to go idle; active PID(s): $compute"
    fi
    sleep "$GPU_POLL_SECONDS"
  done
}

wait_for_gpu

log "Starting local Qwen4B + CodeT5-large submission validation."
log "Run directory: $RUN_DIR"

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

# Keep this as a local evaluation run with known answers.
unset KAGGLE_IS_COMPETITION_RERUN
export ENVIRONMENT="local"
export ARC_DATA_PATH="$ROOT/data/arc-agi-2_evaluation_challenges.json"
export DATA_PATH="$ARC_DATA_PATH"
export MODEL_CONFIG_MODULES="nvarc_qwen3_4b,codet5_large"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

# Submission notebook model/pipeline settings.
export NVARC_MODEL_PATH="${NVARC_MODEL_PATH:-/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139}"
export CODET5_LARGE_MODEL_PATH="${CODET5_LARGE_MODEL_PATH:-Salesforce/codet5-large}"
export NVARC_USE_NOTEBOOK_AUG_COUNTS="true"
export GROUP_SIZE="0"
export NVARC_TASK_GROUP_SIZE="0"
export NVARC_MAX_SEQ_LENGTH="6000"
export NVARC_TRAIN_AUGS="16"
export NVARC_TTT_DATASET_MODE="direct"
export NVARC_MAX_SUPPORT_PAIRS="${NVARC_MAX_SUPPORT_PAIRS:-}"
export NVARC_MAX_TTT_PROMPT_TOKENS="${NVARC_MAX_TTT_PROMPT_TOKENS:-}"
export NVARC_EVAL_AUGS="2"
export NVARC_MAX_INFERENCE_PROMPT_TOKENS="${NVARC_MAX_INFERENCE_PROMPT_TOKENS:-}"
export NVARC_LOAD_IN_4BIT="0"
export NVARC_TRAINABLE_FP32="1"
export NVARC_INFERENCE_LOAD_IN_4BIT="0"
export NVARC_INFERENCE_TORCH_DTYPE="bfloat16"
export NVARC_ATTN_IMPLEMENTATION="auto"
export NVARC_TRAIN_BATCH_SIZE="1"
export NVARC_GRADIENT_ACCUMULATION_STEPS="1"
export NVARC_TRAIN_NUM_PROCESSES="1"
export NVARC_NOTEBOOK_NUM_PROCESSES="1"
export NVARC_NUM_PROCS="1"
export NVARC_NOTEBOOK_FORCE_SINGLE_TASK_WORKER="1"
export NVARC_LORA_R="64"
export NVARC_LORA_ALPHA="64"
export NVARC_USE_GRADIENT_CHECKPOINTING="0"
export NVARC_LEARNING_RATE="2e-5"
export NVARC_OPTIM="adamw_torch"
export NVARC_DISABLE_UNSLOTH_INFERENCE_IMPORT="false"
export NVARC_NOTEBOOK_RERANK_ENABLED="true"
export NVARC_NOTEBOOK_RERANK_SCORE_MODE="full"
export NVARC_NOTEBOOK_SELECTION_ALGORITHM="score_kgmon"
export NVARC_NOTEBOOK_RERANK_CANDIDATES="4"
export NVARC_NOTEBOOK_RERANK_SCORE_BATCH_SIZE="16"
export NVARC_USE_NOTEBOOK_RUNNER="true"
export NVARC_GLOBAL_INFERENCE_BACKEND="hf"
export NVARC_GENERATION_MODE="nvarc_notebook_dfs"
export NVARC_EVAL_BATCH_SIZE="8"
export NVARC_NOTEBOOK_DFS_BATCH_SIZE="8"

export NVARC_CONSENSUS_SYNTHESIS_ENABLED="true"
export NVARC_CONSENSUS_POLICY="qcons4v_fusion2div"
export NVARC_CONSENSUS_QWEN_TOP_K="4"
export NVARC_CONSENSUS_QWEN_WEIGHT_MODE="votes"
export NVARC_CONSENSUS_QWEN_MIN_AGREEMENT="0.94"
export NVARC_CONSENSUS_MIN_GROUP_SIZE="2"
export NVARC_CONSENSUS_FUSION_QWEN_WEIGHT="1.0"
export NVARC_CONSENSUS_FUSION_CODET5_WEIGHT="1.0"
export NVARC_CONSENSUS_FUSION_BOTH_WEIGHT="0.0"
export NVARC_CONSENSUS_FUSION_DIVERSITY_PENALTY="0.6"
export NVARC_CONSENSUS_FUSION_DIVERSE_WINDOW="16"
export NVARC_CONSENSUS_VERBOSE="true"
export NVARC_CONSENSUS_LOG_TASK_LIMIT="40"
export NVARC_CONSENSUS_SCORE_IF_SOLUTIONS="true"
export NVARC_TTT_NUM_TRAIN_EPOCHS="1"

export CODET5_PROMPT_FORMAT="legacy"
export CODET5_GENERATION_MODE="standard"
export CODET5_NVARC_NOTEBOOK_RERANK_ENABLED="false"
export CODET5_USE_NOTEBOOK_RUNNER="false"
export CODET5_NVARC_NOTEBOOK_NUM_GUESSES="2"
export CODET5_USE_BF16_TRAINING="${CODET5_USE_BF16_TRAINING:-false}"
export CODET5_USE_MIXED_PRECISION_INFERENCE="true"
export CODET5_EVAL_BATCH_SIZE="8"
export CODET5_SYMBOLIC_FILTERS_ENABLED="false"
export CODET5_SYMBOLIC_FILTER_RULES="zero_violation"

export TEST_MODE="true"
export TEST_MODE_NUM_TASKS="$VALIDATION_TASKS"
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-}"
export TEST_MODE_SAMPLE_SEED="$VALIDATION_SEED"
export TEST_MODE_TTT_ITEMS="$VALIDATION_TTT_ITEMS"
export TEST_MODE_INFERENCE_ITEMS="$VALIDATION_INFERENCE_ITEMS"
export GLOBAL_TTT_ENABLED="true"
export GLOBAL_TTT_SAMPLES="10000"
export GLOBAL_INF_SAMPLES="5000"
export SAVE_STEPS="2000"
export ARC_TORCH_OPTIMIZER="adamw"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="1"
export ARC_ENABLE_GIT_CHANGES_ARCHIVE="0"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-12}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-15}"
export MODEL_TIME_LIMIT_MINUTES=""
export MODEL_TIME_LIMITS_MINUTES=""
export MODEL_TIME_LIMITS_SECONDS=""
export MODEL_TIME_LIMIT_PROPORTIONAL="false"
export MODEL_TIME_WEIGHTS=""
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

log "Effective validation scope: ${VALIDATION_TASKS} task(s), seed=${VALIDATION_SEED}, CodeT5 TTT=${VALIDATION_TTT_ITEMS}, inference=${VALIDATION_INFERENCE_ITEMS}."
log "Qwen model: $NVARC_MODEL_PATH"
log "CodeT5 model: $CODET5_LARGE_MODEL_PATH"

rm -f "$ROOT/submission.json"
rm -rf "$ROOT/scoring_visualizations"

set +e
"$ROOT/.venv/bin/python" -u -m src.main 2>&1 | tee -a "$LOG_PATH"
status=${PIPESTATUS[0]}
set -e

log "src.main finished with status=$status"

if [[ -f "$ROOT/submission.json" ]]; then
  cp "$ROOT/submission.json" "$RUN_DIR/submission.json"
  log "Copied submission.json to $RUN_DIR/submission.json"
fi
if [[ -d "$ROOT/scoring_visualizations" ]]; then
  rm -rf "$RUN_DIR/scoring_visualizations"
  cp -a "$ROOT/scoring_visualizations" "$RUN_DIR/scoring_visualizations"
  log "Copied scoring visualizations to $RUN_DIR/scoring_visualizations"
fi

log "Local validation complete."
exit "$status"
