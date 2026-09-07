#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/small10_s64_v4_r16
TASKS=task_3,task_4,task_5,task_7,task_8,task_15,task_20,task_24,task_29,task_30

run_arm() {
  local label=$1
  shift
  local output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed arm ${label}"
    return
  fi
  env \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    .venv/bin/python3 scripts/nvarc_qwen_task_aug_embedding_lora_ttt.py \
      --model "${MODEL}" \
      --challenges data/arc-agi-1-5_eval_set_100_hard_challenges.json \
      --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json \
      --run-dir "${output}" \
      --task-ids "${TASKS}" \
      --injection additive \
      --views 4 \
      --virtual-tokens 4 \
      --steps 64 \
      --prompt-learning-rate 1e-4 \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16 \
      "$@"
}

run_arm no_id --disable-prompt
run_arm shared_task_id --mode shared
run_arm factorized_task_view_id --mode factorized
