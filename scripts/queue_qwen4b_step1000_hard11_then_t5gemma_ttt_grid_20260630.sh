#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
LOG_DIR="$RUN_BASE/logs"
QUEUE_LOG="$LOG_DIR/qwen4b_step1000_hard11_then_t5gemma_ttt_grid_${STAMP}.log"

BASE_QWEN="${BASE_QWEN:-/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139}"
NEMO_STEP1000="${NEMO_STEP1000:-/media/jcole75/8T/arc2026-models/nvarc/nemo_qwen4b_highlr_step1000_20260630}"
NEMO_WEIGHTS="$NEMO_STEP1000/policy/weights/iter_0000000"
CONVERTED_QWEN="${CONVERTED_QWEN:-/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139_step1000_20260630}"
CONVERTER="${CONVERTER:-/media/jcole75/8T/1aaa-2026-arc-data/scripts/convert_nemo_qwen3_dcp_to_hf.py}"
DOWNLOAD_SESSION="${DOWNLOAD_SESSION:-nvarc_qwen4b_step1000_download}"

ARC15_HARD11_DATA="${ARC15_HARD11_DATA:-$ROOT_DIR/artifacts/kaggle_datasets/arc-1-5-hard-11/challenges.json}"
ARC15_HARD11_SOLUTIONS="${ARC15_HARD11_SOLUTIONS:-$ROOT_DIR/artifacts/kaggle_datasets/arc-1-5-hard-11/solutions.json}"

T5_MODEL_ROOT="${T5_MODEL_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_2048_from_3072chunk13_20260624}"
T5_CHUNK_INDEX="${T5_CHUNK_INDEX:-63}"
T5_CHUNK_NAME="$(printf 'chunk_%04d' "$T5_CHUNK_INDEX")"
T5_STEP=$(( T5_CHUNK_INDEX * 12500 ))
T5_MODEL_PATH="${T5_MODEL_PATH:-$T5_MODEL_ROOT/$T5_CHUNK_NAME}"
ARC2_HOLDOUT_DIR="${ARC2_HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$ARC2_HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$ARC2_HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
ARC2_TASK_IDS_FILE="${ARC2_TASK_IDS_FILE:-$ARC2_HOLDOUT_DIR/holdout_ids.txt}"
T5_TTT_GRID="${T5_TTT_GRID:-50,125,175,250}"
T5_AIRV_PER_TEST_ITEM="${T5_AIRV_PER_TEST_ITEM:-50}"

cd "$ROOT_DIR"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$QUEUE_LOG") 2>&1

echo "[$(date -Is)] queue start"
echo "queue_log=$QUEUE_LOG"
echo "download_session=$DOWNLOAD_SESSION"
echo "nemo_weights=$NEMO_WEIGHTS"
echo "converted_qwen=$CONVERTED_QWEN"
echo "t5_model=$T5_MODEL_PATH"

if [[ -f "$ROOT_DIR/.env" && "${ARC_SKIP_DOTENV:-false}" != "true" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

wait_for_qwen_download() {
  if tmux has-session -t "$DOWNLOAD_SESSION" 2>/dev/null; then
    while tmux has-session -t "$DOWNLOAD_SESSION" 2>/dev/null; do
      echo "[$(date -Is)] waiting for Qwen step1000 download session '$DOWNLOAD_SESSION'..."
      sleep "${WAIT_POLL_SECONDS:-300}"
    done
  fi
  if [[ ! -f "$NEMO_WEIGHTS/.metadata" || ! -f "$NEMO_WEIGHTS/__0_0.distcp" ]]; then
    echo "ERROR: missing Nemo DCP files under $NEMO_WEIGHTS" >&2
    exit 1
  fi
}

convert_qwen_if_needed() {
  if [[ -f "$CONVERTED_QWEN/model-00001-of-00002.safetensors" && -f "$CONVERTED_QWEN/model-00002-of-00002.safetensors" ]]; then
    echo "[$(date -Is)] converted Qwen checkpoint already present"
    return
  fi
  echo "[$(date -Is)] converting Nemo step1000 checkpoint to HF shards"
  rm -rf "$CONVERTED_QWEN"
  "$PYTHON_BIN" "$CONVERTER" \
    --weights-dir "$NEMO_WEIGHTS" \
    --base-model "$BASE_QWEN" \
    --output-dir "$CONVERTED_QWEN" \
    --overwrite
}

run_qwen_eval() {
  local label="$1"
  local model_path="$2"
  local run_root="$RUN_BASE/nvarc_qwen4b_${label}_arc15_hard11_${STAMP}"
  local report_prefix="nvarc_qwen4b_${label}_arc15_hard11_${STAMP}"
  mkdir -p "$run_root"
  echo "[$(date -Is)] Qwen hard11 eval: label=$label model=$model_path"
  env \
    PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}" \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}" \
    ARC_SKIP_GIT_CHANGES_ARCHIVE=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}" \
    HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}" \
    DATA_PATH="$ARC15_HARD11_DATA" \
    ARC_DATA_PATH="$ARC15_HARD11_DATA" \
    SOLUTIONS_PATH="$ARC15_HARD11_SOLUTIONS" \
    NVARC_DATA_PATH="$ARC15_HARD11_DATA" \
    TEST_MODE=true \
    TEST_MODE_NUM_TASKS=11 \
    TEST_MODE_TASK_IDS="" \
    TEST_MODE_SAMPLE_SEED=42 \
    TEST_MODE_TTT_ITEMS="${QWEN_TTT_ITEMS:-200}" \
    TEST_MODE_INFERENCE_ITEMS="${QWEN_INFERENCE_ITEMS:-200}" \
    MODEL_CONFIG_MODULES=nvarc_qwen3_4b \
    MODEL_PATHS="$model_path" \
    NVARC_MODEL_PATH="$model_path" \
    ARC_LOG_DIR="$run_root/logs" \
    ARC_TRAINING_LOG_DIR="$run_root/training_logs" \
    RELOAD_PATH="$run_root/reload" \
    PRESERVE_FINETUNED_MODEL=false \
    NVARC_MAX_SEQ_LENGTH="${QWEN_MAX_SEQ_LENGTH:-8192}" \
    NVARC_MAX_GENERATION_LENGTH="${QWEN_MAX_GENERATION_LENGTH:-931}" \
    NVARC_TRAIN_AUGS="${QWEN_TRAIN_AUGS:-16}" \
    NVARC_EVAL_AUGS="${QWEN_EVAL_AUGS:-2}" \
    RESCORE_AUG_PERMUTE_N="${QWEN_RESCORE_AUG_PERMUTE_N:-1}" \
    RESCORE_CANDIDATE_LIMIT="${QWEN_RESCORE_CANDIDATE_LIMIT:-32}" \
    NVARC_NOTEBOOK_RERANK_AUG_LIMIT="${QWEN_RERANK_AUG_LIMIT:-1}" \
    RESCORE_AUG_EXACT_COUNT="${QWEN_RESCORE_AUG_EXACT_COUNT:-none}" \
    NVARC_TRAIN_NUM_PROCESSES="${QWEN_TRAIN_NUM_PROCESSES:-4}" \
    NVARC_NOTEBOOK_NUM_PROCESSES="${QWEN_NOTEBOOK_NUM_PROCESSES:-${QWEN_TRAIN_NUM_PROCESSES:-4}}" \
    NVARC_NUM_PROCS="${QWEN_NOTEBOOK_NUM_PROCESSES:-${QWEN_TRAIN_NUM_PROCESSES:-4}}" \
    NVARC_NOTEBOOK_USE_STARTER_SUBPROCESS="${QWEN_NOTEBOOK_USE_STARTER_SUBPROCESS:-1}" \
    NVARC_TRAIN_BATCH_SIZE="${QWEN_TRAIN_BATCH_SIZE:-1}" \
    NVARC_GRADIENT_ACCUMULATION_STEPS="${QWEN_GRAD_ACC:-1}" \
    NVARC_EVAL_BATCH_SIZE="${QWEN_EVAL_BATCH_SIZE:-4}" \
    NVARC_NOTEBOOK_DFS_BATCH_SIZE="${QWEN_DFS_BATCH_SIZE:-4}" \
    NVARC_LORA_R="${QWEN_LORA_R:-256}" \
    NVARC_LORA_ALPHA="${QWEN_LORA_ALPHA:-32}" \
    NVARC_LEARNING_RATE="${QWEN_LEARNING_RATE:-5e-5}" \
    NVARC_OPTIM="${QWEN_OPTIM:-adamw_torch_fused}" \
    NVARC_LOAD_IN_4BIT="${QWEN_LOAD_IN_4BIT:-0}" \
    NVARC_INFERENCE_LOAD_IN_4BIT="${QWEN_INFERENCE_LOAD_IN_4BIT:-0}" \
    NVARC_INFERENCE_TORCH_DTYPE="${QWEN_INFERENCE_TORCH_DTYPE:-bfloat16}" \
    NVARC_LEFT_TRUNCATION="${QWEN_LEFT_TRUNCATION:-false}" \
    NVARC_MAX_SUPPORT_PAIRS="${QWEN_MAX_SUPPORT_PAIRS:-}" \
    NVARC_MAX_TTT_SUPPORT_PAIRS="${QWEN_MAX_TTT_SUPPORT_PAIRS:-}" \
    NVARC_MAX_INFERENCE_SUPPORT_PAIRS="${QWEN_MAX_INFERENCE_SUPPORT_PAIRS:-1}" \
    NVARC_USE_MIXED_PRECISION="${QWEN_USE_MIXED_PRECISION:-1}" \
    NVARC_ENABLE_EMBED_LORA="${QWEN_ENABLE_EMBED_LORA:-true}" \
    NVARC_TRAINABLE_FP32="${QWEN_TRAINABLE_FP32:-0}" \
    NVARC_USE_GRADIENT_CHECKPOINTING="${QWEN_USE_GRADIENT_CHECKPOINTING:-0}" \
    NVARC_ATTN_IMPLEMENTATION="${QWEN_ATTN_IMPLEMENTATION:-sdpa}" \
    NVARC_MAX_TTT_PROMPT_TOKENS="${QWEN_MAX_TTT_PROMPT_TOKENS:-}" \
    NVARC_MAX_INFERENCE_PROMPT_TOKENS="${QWEN_MAX_INFERENCE_PROMPT_TOKENS:-}" \
    "$PYTHON_BIN" scripts/nvarc_qwen_grid_search.py \
      --num-tasks 11 \
      --ttt-items "${QWEN_TTT_ITEMS:-200}" \
      --inference-items "${QWEN_INFERENCE_ITEMS:-200}" \
      --train-augs "${QWEN_TRAIN_AUGS:-16}" \
      --eval-augs "${QWEN_EVAL_AUGS:-2}" \
      --rerank-candidates "${QWEN_RERANK_CANDIDATES:-4}" \
      --group-sizes "${QWEN_GROUP_SIZES:-all}" \
      --internal-aug-modes "${QWEN_INTERNAL_AUG_MODES:-nvarc}" \
      --max-seq-length "${QWEN_MAX_SEQ_LENGTH:-8192}" \
      --max-combinations 1 \
      --report-prefix "$report_prefix" \
      --title "NVARC Qwen4B ${label} ARC 1.5 hard11" \
      --run-title "nvarc_qwen4b_${label}_hard11_combo{combo_id}" \
      2>&1 | tee "$run_root/eval.log"
}

run_t5gemma_grid() {
  local run_root="$RUN_BASE/t5gemma2_1b_longmix_${T5_CHUNK_NAME}_arc2_30_tttgrid_${STAMP}"
  local report_prefix="t5gemma2_1b_longmix_${T5_CHUNK_NAME}_arc2_30_tttgrid_${STAMP}"
  local task_ids
  task_ids="$(paste -sd, "$ARC2_TASK_IDS_FILE")"
  mkdir -p "$run_root"
  echo "[$(date -Is)] T5Gemma ARC2 holdout30 implicit grid: ttt=$T5_TTT_GRID airv_per_test=$T5_AIRV_PER_TEST_ITEM"
  env \
    PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}" \
    PYTHONUNBUFFERED=1 \
    ARC_SKIP_GIT_CHANGES_ARCHIVE=1 \
    ARC_DISABLE_UNSLOTH_IMPORT=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}" \
    HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}" \
    TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME:-/media/jcole75/8T/hf_cache}}" \
    DATA_PATH="$ARC2_DATA" \
    ARC_DATA_PATH="$ARC2_DATA" \
    SOLUTIONS_PATH="$ARC2_SOLUTIONS" \
    TEST_MODE=true \
    DETECT_TEST_MODE_ID=false \
    TEST_MODE_TASK_IDS="$task_ids" \
    TEST_MODE_NUM_TASKS=30 \
    TEST_MODE_SAMPLE_SEED=42 \
    TEST_MODE_TTT_ITEMS=50 \
    TEST_MODE_INFERENCE_ITEMS="$T5_AIRV_PER_TEST_ITEM" \
    GLOBAL_TTT_ENABLED=true \
    MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc_ttt_airv_grid \
    MODEL_PATHS="$T5_MODEL_PATH" \
    T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$T5_MODEL_PATH" \
    PRETRAINING_EXAMPLES=0 \
    PRETRAINING_STEPS=0 \
    T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES=0 \
    T5GEMMA2_1B_NVARC_PRETRAIN_STEPS=0 \
    T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=false \
    T5GEMMA2_1B_TTT_ENABLED=true \
    T5GEMMA2_1B_AIRV_ENABLED=true \
    T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP="$T5_TTT_GRID" \
    T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP="$T5_TTT_GRID" \
    T5GEMMA2_1B_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$T5_AIRV_PER_TEST_ITEM" \
    T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$T5_AIRV_PER_TEST_ITEM" \
    T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="${T5_SUPPORT_PAIR_MODE:-original}" \
    T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="${T5_SUPPORT_PAIR_MODE:-original}" \
    T5GEMMA2_1B_TTT_SUPPORT_PACK_POLICY="${T5_SUPPORT_PACK_POLICY:-anchor_then_left_trunc}" \
    T5GEMMA2_1B_INFERENCE_SUPPORT_PACK_POLICY="${T5_SUPPORT_PACK_POLICY:-anchor_then_left_trunc}" \
    T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS="${T5_MAX_SUPPORT_PAIRS:--1}" \
    T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS="${T5_MAX_SUPPORT_PAIRS:--1}" \
    T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true \
    T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none \
    T5GEMMA2_1B_TASK_GROUP_SIZE="${T5_TASK_GROUP_SIZE:-1}" \
    T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS=true \
    T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS=false \
    T5GEMMA2_1B_GROUP_TTT_BATCHES=false \
    T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=false \
    T5GEMMA2_1B_MAX_INPUT_LENGTH="${T5_MAX_INPUT_LENGTH:-2048}" \
    T5GEMMA2_1B_MAX_TARGET_LENGTH="${T5_MAX_TARGET_LENGTH:-1024}" \
    T5GEMMA2_1B_MAX_GENERATION_LENGTH="${T5_MAX_GENERATION_LENGTH:-1024}" \
    T5GEMMA2_1B_LEFT_TRUNCATION=true \
    T5GEMMA2_1B_GENERATION_USE_CACHE=true \
    T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false \
    T5GEMMA2_1B_TRAIN_BATCH_SIZE="${T5_TRAIN_BATCH_SIZE:-1}" \
    T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="${T5_GRAD_ACC:-2}" \
    T5GEMMA2_1B_EVAL_BATCH_SIZE="${T5_EVAL_BATCH_SIZE:-50}" \
    T5GEMMA2_1B_LEARNING_RATE="${T5_TTT_LR:-5e-5}" \
    T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD=true \
    T5GEMMA2_1B_LORA_MODULES_TO_SAVE=embed_tokens,lm_head \
    ARC_SAFE_UNIFORM_CROP="${ARC_SAFE_UNIFORM_CROP:-1}" \
    T5GEMMA2_1B_SAFE_UNIFORM_CROP="${T5GEMMA2_1B_SAFE_UNIFORM_CROP:-${ARC_SAFE_UNIFORM_CROP:-1}}" \
    ARC_ENABLE_WANDB=false \
    WANDB_DISABLED=true \
    TOTAL_TIME_HOURS="${T5_TOTAL_TIME_HOURS:-72}" \
    BUFFER_TIME_MINUTES="${T5_BUFFER_TIME_MINUTES:-20}" \
    ARC_LOG_DIR="$run_root/logs" \
    ARC_TRAINING_LOG_DIR="$run_root/training_logs" \
    RELOAD_PATH="$run_root/reload" \
    PRESERVE_FINETUNED_MODEL=false \
    "$PYTHON_BIN" -m src.main_implicit_grid_search \
      --report-prefix "$report_prefix" \
      --title "T5Gemma2 1B longmix ${T5_CHUNK_NAME} ARC2 holdout30 TTT grid" \
      --run-title "t5gemma2_1b_longmix_${T5_CHUNK_NAME}_arc2_tttgrid_combo{combo_id}" \
      2>&1 | tee "$run_root/eval.log"
}

wait_for_qwen_download
convert_qwen_if_needed
run_qwen_eval "base" "$BASE_QWEN"
run_qwen_eval "step1000" "$CONVERTED_QWEN"
run_t5gemma_grid

echo "[$(date -Is)] queue complete"
