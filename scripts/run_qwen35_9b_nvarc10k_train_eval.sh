#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -x /media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python ]]; then
  PYTHON="${PYTHON:-/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python}"
elif [[ -x /home/jcole75/arc2026/.venv/bin/python ]]; then
  PYTHON="${PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
else
  PYTHON="${PYTHON:-python}"
fi

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
DATA_DIR="${DATA_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/generated_task_datasets/nvarc_evalmix_100k_v1}"
RAW_TASKS="${RAW_TASKS:-${DATA_DIR}/tasks.jsonl}"
TRAIN_JSONL="${TRAIN_JSONL:-${DATA_DIR}/pretraining_nvarc_chat.jsonl.gz}"
MODEL_DIR="${MODEL_DIR:-/media/jcole75/8T/arc2026-models/qwen/qwen3.5-9b}"
ADAPTER_DIR="${ADAPTER_DIR:-/media/jcole75/8T/arc2026-models/qwen/qwen3.5-9b-nvarc-evalmix10k-lora-${STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/qwen35_9b_nvarc10k_${STAMP}}"
EVAL_DIR="${EVAL_DIR:-${RUN_ROOT}/eval_holdout30}"
TRAIN_ITEMS="${TRAIN_ITEMS:-10000}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
MAX_TRAIN_TOKENS="${MAX_TRAIN_TOKENS:-5000}"

mkdir -p "${RUN_ROOT}" "${EVAL_DIR}" "$(dirname "${ADAPTER_DIR}")"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export UNSLOTH_DISABLE_STATISTICS="${UNSLOTH_DISABLE_STATISTICS:-1}"
export NVARC_VLLM_USE_SUBPROCESS="${NVARC_VLLM_USE_SUBPROCESS:-1}"
export NVARC_VLLM_GPU_MEMORY_UTILIZATION="${NVARC_VLLM_GPU_MEMORY_UTILIZATION:-0.82}"
export NVARC_VLLM_TENSOR_PARALLEL_SIZE="${NVARC_VLLM_TENSOR_PARALLEL_SIZE:-1}"
export NVARC_NOTEBOOK_SHAPE_CANDIDATES="${NVARC_NOTEBOOK_SHAPE_CANDIDATES:-3}"
export NVARC_NOTEBOOK_SHAPE_PROMPT_GROUP_SIZE="${NVARC_NOTEBOOK_SHAPE_PROMPT_GROUP_SIZE:-64}"
export NVARC_NOTEBOOK_SHAPE_BATCH_SIZE="${NVARC_NOTEBOOK_SHAPE_BATCH_SIZE:-4}"
export NVARC_NOTEBOOK_HEURISTIC_LARGE_SHAPE_CELLS="${NVARC_NOTEBOOK_HEURISTIC_LARGE_SHAPE_CELLS:-256}"

{
  echo "[run] stamp=${STAMP}"
  echo "[run] python=${PYTHON}"
  echo "[run] dataset=${TRAIN_JSONL}"
  echo "[run] model=${MODEL_DIR}"
  echo "[run] adapter=${ADAPTER_DIR}"
  echo "[run] output=${RUN_ROOT}"
  echo "[run] train_items=${TRAIN_ITEMS} max_length=${MAX_LENGTH} max_train_tokens=${MAX_TRAIN_TOKENS}"

  echo "[run] regenerating notebook-format JSONL with preserved assistant newline"
  "${PYTHON}" scripts/build_nvarc_task_pretraining.py \
    --input "${RAW_TASKS}" \
    --output "${TRAIN_JSONL}" \
    --prompt-format nvarc_chat

  echo "[run] training global LoRA adapter"
  "${PYTHON}" scripts/train_qwen35_nvarc_notebook_lora.py \
    --dataset "${TRAIN_JSONL}" \
    --model-path "${MODEL_DIR}" \
    --output-dir "${ADAPTER_DIR}" \
    --train-items "${TRAIN_ITEMS}" \
    --max-length "${MAX_LENGTH}" \
    --max-train-tokens "${MAX_TRAIN_TOKENS}" \
    --sample-mode reservoir \
    --batch-size 1 \
    --gradient-accumulation-steps 1 \
    --learning-rate "${LEARNING_RATE:-5e-5}" \
    --lora-r "${LORA_R:-64}" \
    --lora-alpha "${LORA_ALPHA:-128}" \
    --log-every-items "${LOG_EVERY_ITEMS:-50}" \
    --longest-first \
    --no-shuffle

  echo "[run] evaluating adapter with NVARC external notebook pipeline"
  "${PYTHON}" scripts/eval_nvarc_notebook_adapter.py \
    --model-path "${MODEL_DIR}" \
    --adapter-path "${ADAPTER_DIR}" \
    --output-dir "${EVAL_DIR}" \
    --max-length "${MAX_LENGTH}" \
    --backend "${EVAL_BACKEND:-unsloth}" \
    --eval-augs "${EVAL_AUGS:-2}" \
    --num-guesses "${NUM_GUESSES:-2}" \
    --dfs-min-prob "${DFS_MIN_PROB:-0.2}" \
    --no-rerank \
    --end-seconds "${EVAL_END_SECONDS:-7200}" \
    --max-tasks "${EVAL_MAX_TASKS:-30}"

  echo "[run] done"
} 2>&1 | tee "${RUN_ROOT}/train_eval.log"
