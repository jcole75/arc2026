#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/zero_support_baseline5
CHALLENGES=data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=data/arc-agi-1-5_eval_set_100_hard_solutions.json
TASKS=task_5,task_7,task_20,task_24,task_30

mkdir -p "${RUN_ROOT}"
exec >> "${RUN_ROOT}/driver.log" 2>&1

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

run_arm() {
  local label=$1
  local views=$2
  local decode_batch=$3
  local output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed zero-support arm ${label}"
    return 0
  fi
  echo "Starting ${label} at $(date --iso-8601=seconds)"
  env \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    .venv/bin/python3 scripts/nvarc_qwen_task_aug_embedding_lora_ttt.py \
      --model "${MODEL}" \
      --challenges "${CHALLENGES}" \
      --solutions "${SOLUTIONS}" \
      --run-dir "${output}" \
      --task-ids "${TASKS}" \
      --mode factorized \
      --injection additive \
      --disable-prompt \
      --views "${views}" \
      --virtual-tokens 1 \
      --steps 0 \
      --train-batch-size 1 \
      --decode-batch-size "${decode_batch}" \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16
}

run_arm zero_support_airv4 4 4
run_arm zero_support_airv128 128 128

.venv/bin/python3 scripts/verify_nvarc_qwen2b_zero_support_baseline.py \
  --root "${RUN_ROOT}" \
  --challenges "${CHALLENGES}" \
  --solutions "${SOLUTIONS}"
echo "Zero-support baseline verified at $(date --iso-8601=seconds)"
