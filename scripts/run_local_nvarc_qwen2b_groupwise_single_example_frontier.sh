#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_single_example_frontier10_g1_2_5_10_s64_v4_r16
TASKS=task_3,task_4,task_5,task_7,task_8,task_15,task_20,task_24,task_29,task_30
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py
GROUPWISE_DEPENDENCY=${REPO}/scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_groupwise_single_example_frontier.py
SHARED_VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_groupwise_frontier.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_groupwise_single_example_frontier.sh

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
if [[ -f "${RUN_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "Verified single-example groupwise frontier already complete: ${RUN_ROOT}"
  exit 0
fi
for marker in FRONTIER_COMPLETE VERIFY_COMPLETE analysis.json analysis.md verification.json; do
  if [[ -e "${RUN_ROOT}/${marker}" ]]; then
    unlink "${RUN_ROOT}/${marker}"
  fi
done

"${PYTHON}" - "${CHALLENGES}" "${TASKS}" <<'PY'
import json
import sys
from pathlib import Path

challenges = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for task_id in sys.argv[2].split(","):
    task = challenges[task_id]
    if len(task["train"]) != 4 or len(task["test"]) != 1:
        raise SystemExit(f"unmatched support/query count: {task_id}")
    if any("output" in query for query in task["test"]):
        raise SystemExit(f"test output leaked into challenge: {task_id}")
print("fixed10 single-example challenge preflight passed", flush=True)
PY

evaluator_sha=$(sha256sum "${EVALUATOR}" | cut -d' ' -f1)
groupwise_dependency_sha=$(sha256sum "${GROUPWISE_DEPENDENCY}" | cut -d' ' -f1)
analyzer_sha=$(sha256sum "${ANALYZER}" | cut -d' ' -f1)
verifier_sha=$(sha256sum "${VERIFIER}" | cut -d' ' -f1)
shared_verifier_dependency_sha=$(sha256sum "${SHARED_VERIFIER}" | cut -d' ' -f1)
runner_sha=$(sha256sum "${RUNNER}" | cut -d' ' -f1)
challenge_sha=$(sha256sum "${CHALLENGES}" | cut -d' ' -f1)
model_config_sha=$(sha256sum "${MODEL}/config.json" | cut -d' ' -f1)
model_weights_sha=$(sha256sum "${MODEL}/model.safetensors" | cut -d' ' -f1)
preregistered_utc=$(date --utc --iso-8601=seconds)
jq -n \
  --arg repo "${REPO}" \
  --arg model "${MODEL}" \
  --arg challenges "${CHALLENGES}" \
  --arg solutions_path_recorded_but_unread "${SOLUTIONS}" \
  --arg preregistered_utc "${preregistered_utc}" \
  --arg evaluator_sha256 "${evaluator_sha}" \
  --arg groupwise_dependency_sha256 "${groupwise_dependency_sha}" \
  --arg analyzer_sha256 "${analyzer_sha}" \
  --arg verifier_sha256 "${verifier_sha}" \
  --arg shared_verifier_dependency_sha256 "${shared_verifier_dependency_sha}" \
  --arg runner_sha256 "${runner_sha}" \
  --arg challenge_sha256 "${challenge_sha}" \
  --arg model_config_sha256 "${model_config_sha}" \
  --arg model_weights_sha256 "${model_weights_sha}" \
  '{
    schema: "nvarc-qwen2b-groupwise-single-example-preregistration-v1",
    repo: $repo,
    model: $model,
    challenges: $challenges,
    solutions_path_recorded_but_unread: $solutions_path_recorded_but_unread,
    solutions_not_opened_or_hashed: true,
    preregistered_utc: $preregistered_utc,
    task_ids: ["task_3", "task_4", "task_5", "task_7", "task_8", "task_15", "task_20", "task_24", "task_29", "task_30"],
    group_sizes: [1, 2, 5, 10],
    id_lr_policies: ["unscaled", "linear"],
    support_pairs_per_task: 4,
    examples_per_task_per_update: 1,
    stream_contract: "view outer, support pair inner, repeated four times",
    steps_per_group: 64,
    training_examples_per_task: 64,
    total_training_examples_per_arm: 640,
    task_update_contributions_per_arm: 640,
    views: 4,
    lora_learning_rate: 0.00005,
    base_prompt_learning_rate: 0.001,
    prompt_optimizer_steps: 8,
    decode_batch_size: 64,
    seed: 42,
    evaluator_sha256: $evaluator_sha256,
    groupwise_dependency_sha256: $groupwise_dependency_sha256,
    analyzer_sha256: $analyzer_sha256,
    verifier_sha256: $verifier_sha256,
    shared_verifier_dependency_sha256: $shared_verifier_dependency_sha256,
    runner_sha256: $runner_sha256,
    challenge_sha256: $challenge_sha256,
    model_config_sha256: $model_config_sha256,
    model_weights_sha256: $model_weights_sha256,
    grouping_contract: "consecutive groups in explicit task order; no labels",
    label_safety: {
      evaluator_accepts_solutions: false,
      evaluator_environment_solution_variables_unset: true,
      predictions_finalize_before_solution_file_is_opened: true,
      scoring_is_host_side_after_frontier_marker: true
    }
  }' > "${RUN_ROOT}/frontier_config.json.tmp"
mv "${RUN_ROOT}/frontier_config.json.tmp" "${RUN_ROOT}/frontier_config.json"

wait_for_idle_gpu() {
  local pids
  while true; do
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')
    if [[ -z "${pids}" ]]; then
      return 0
    fi
    echo "Waiting for unrelated GPU compute PIDs: ${pids//$'\n'/,}" >&2
    sleep 10
  done
}

run_arm() {
  local group_size=$1
  local policy=$2
  local label
  local prompt_lr
  local prompt_args
  case "${policy}" in
    none)
      label="no_id_g${group_size}_b${group_size}"
      prompt_lr=0.001
      prompt_args=(--disable-prompt --mode factorized --prompt-steps 0)
      ;;
    unscaled)
      label="factorized_unscaled_g${group_size}_b${group_size}"
      prompt_lr=0.001
      prompt_args=(--mode factorized --prompt-steps 8)
      ;;
    linear)
      label="factorized_scaled_g${group_size}_b${group_size}"
      prompt_lr=$(awk -v group_size="${group_size}" 'BEGIN { printf "%.12g", 0.001 * group_size }')
      prompt_args=(--mode factorized --prompt-steps 8)
      ;;
    *)
      echo "Unknown ID LR policy: ${policy}" >&2
      exit 2
      ;;
  esac
  local output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then
    echo "Skipping completed prediction arm ${label}"
    return 0
  fi
  wait_for_idle_gpu
  echo "Starting ${label} at $(date --iso-8601=seconds)"
  env \
    -u SOLUTIONS \
    -u ARC_SOLUTIONS \
    -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" \
      --model "${MODEL}" \
      --challenges "${CHALLENGES}" \
      --run-dir "${output}" \
      --task-ids "${TASKS}" \
      --task-group-size "${group_size}" \
      --views 4 \
      --virtual-tokens 4 \
      --steps 64 \
      --prompt-learning-rate "${prompt_lr}" \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --decode-batch-size 64 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16 \
      "${prompt_args[@]}"
  if [[ ! -f "${output}/COMPLETE" || -f "${output}/FAILED" ]]; then
    echo "Prediction arm did not finalize cleanly: ${label}" >&2
    exit 2
  fi
}

for group_size in 1 2 5 10; do
  run_arm "${group_size}" none
  run_arm "${group_size}" unscaled
  if (( group_size > 1 )); then
    run_arm "${group_size}" linear
  fi
done

for group_size in 1 2 5 10; do
  labels=("no_id_g${group_size}_b${group_size}" "factorized_unscaled_g${group_size}_b${group_size}")
  if (( group_size > 1 )); then
    labels+=("factorized_scaled_g${group_size}_b${group_size}")
  fi
  for label in "${labels[@]}"; do
    if [[ ! -f "${RUN_ROOT}/${label}/COMPLETE" || -f "${RUN_ROOT}/${label}/FAILED" ]]; then
      echo "Refusing to open labels: incomplete arm ${label}" >&2
      exit 2
    fi
  done
done

touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Verified single-example groupwise frontier complete at $(date --iso-8601=seconds)"
