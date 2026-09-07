#!/usr/bin/env bash
set -uo pipefail

cd /home/jcole75/arc2026

MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
BASE_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
RUN_ROOT="${BASE_ROOT}/id_stop_frontier5_s64_v4_r16"
UPDATE_FRONTIER="${BASE_ROOT}/batch_frontier5_u64_v4_r16/VERIFY_COMPLETE"
TASKS=task_5,task_7,task_20,task_24,task_30

mkdir -p "${RUN_ROOT}"
exec >> "${RUN_ROOT}/driver.log" 2>&1

while [[ ! -f "${UPDATE_FRONTIER}" ]]; do
  sleep 30
done
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

run_arm() {
  local label=$1
  shift
  local output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping terminal ID-stop arm ${label}"
    return 0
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
      --train-examples 64 \
      --train-batch-size 1 \
      --decode-batch-size 1 \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16 \
      "$@"
  local status=$?
  if (( status != 0 )); then
    echo "ID-stop arm ${label} failed with status ${status}; continuing" >&2
  fi
}

run_arm no_id_s64 --disable-prompt --prompt-learning-rate 1e-4
for prompt_steps in 8 16 32 64; do
  run_arm "shared_plr1e4_ps${prompt_steps}" \
    --mode shared --prompt-learning-rate 1e-4 --prompt-steps "${prompt_steps}"
  run_arm "factorized_plr1e4_ps${prompt_steps}" \
    --mode factorized --prompt-learning-rate 1e-4 --prompt-steps "${prompt_steps}"
done
for prompt_steps in 4 8 16 32; do
  run_arm "factorized_plr1e3_ps${prompt_steps}" \
    --mode factorized --prompt-learning-rate 1e-3 --prompt-steps "${prompt_steps}"
done

touch "${RUN_ROOT}/FRONTIER_COMPLETE"
.venv/bin/python3 scripts/analyze_nvarc_task_id_batch_frontier.py \
  --run-root "${RUN_ROOT}" \
  --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json
.venv/bin/python3 scripts/analyze_nvarc_qwen2b_id_stop_frontier.py \
  --analysis "${RUN_ROOT}/analysis.json" \
  --output "${RUN_ROOT}/selection.json"
touch "${RUN_ROOT}/ID_STOP_COMPLETE"
if ! .venv/bin/python3 scripts/verify_nvarc_qwen2b_id_stop_frontier.py \
  --root "${RUN_ROOT}" \
  --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json; then
  echo "ID-stopping frontier verification failed" >&2
  exit 2
fi
echo "Independent task-ID stopping frontier complete at $(date --iso-8601=seconds)"
