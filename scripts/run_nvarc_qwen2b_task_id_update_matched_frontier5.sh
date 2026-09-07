#!/usr/bin/env bash
set -uo pipefail

cd /home/jcole75/arc2026

MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
BASE_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
MATCHED_EXAMPLE_ROOT="${BASE_ROOT}/batch_frontier5_e64_v4_r16"
RUN_ROOT="${BASE_ROOT}/batch_frontier5_u64_v4_r16"
STAGING_COMPLETE="${BASE_ROOT}/gh200_staging/STAGING_COMPLETE"
TASKS=task_5,task_7,task_20,task_24,task_30

mkdir -p "${RUN_ROOT}"
while [[ ! -f "${STAGING_COMPLETE}" ]]; do
  sleep 10
done
if [[ ! -f "${MATCHED_EXAMPLE_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "Refusing to launch: matched-example frontier is not independently verified" >&2
  exit 2
fi
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 10
done

run_arm() {
  local mode=$1
  local batch_size=$2
  local examples=$((64 * batch_size))
  local label="${mode}_b${batch_size}_u64"
  local output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed arm ${label}"
    return 0
  fi
  local prompt_args=(--mode factorized)
  if [[ "${mode}" == no_id ]]; then
    prompt_args=(--disable-prompt)
  fi
  echo "Starting ${label} at $(date --iso-8601=seconds)"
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
      --train-examples "${examples}" \
      --train-batch-size "${batch_size}" \
      --decode-batch-size 1 \
      --prompt-learning-rate 1e-4 \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16 \
      "${prompt_args[@]}"
  local status=$?
  if (( status != 0 )); then
    echo "Arm ${label} failed with status ${status}; continuing frontier" >&2
  fi
}

for batch_size in 4 8 16; do
  run_arm no_id "${batch_size}"
  run_arm factorized "${batch_size}"
done

touch "${RUN_ROOT}/FRONTIER_COMPLETE"
.venv/bin/python3 scripts/analyze_nvarc_task_id_batch_frontier.py \
  --run-root "${RUN_ROOT}" \
  --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json
if ! .venv/bin/python3 scripts/verify_nvarc_qwen2b_ttt_batch_frontier.py \
  --root "${RUN_ROOT}" \
  --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json \
  --kind update_matched; then
  echo "Update-matched frontier verification failed" >&2
  exit 2
fi
echo "Update-matched batch frontier complete at $(date --iso-8601=seconds)"
