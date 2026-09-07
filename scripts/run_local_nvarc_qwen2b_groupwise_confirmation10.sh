#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_confirmation10_s64_v4_r16
TASKS=task_1,task_2,task_6,task_9,task_10,task_11,task_12,task_13,task_14,task_16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py
DEPENDENCY=${REPO}/scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_groupwise_confirmation10.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_groupwise_confirmation10.sh

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
if [[ -f "${RUN_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "Verified disjoint confirmation already complete: ${RUN_ROOT}"
  exit 0
fi
for marker in FRONTIER_COMPLETE VERIFY_COMPLETE analysis.json analysis.md verification.json; do
  [[ ! -e "${RUN_ROOT}/${marker}" ]] || unlink "${RUN_ROOT}/${marker}"
done

"${PYTHON}" - "${CHALLENGES}" "${TASKS}" <<'PY'
import json, re, sys
from pathlib import Path

challenges = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
used = {"task_3", "task_4", "task_5", "task_7", "task_8", "task_15", "task_20", "task_24", "task_29", "task_30"}
eligible = [
    task_id for task_id, task in challenges.items()
    if task_id not in used and len(task["train"]) == 4 and len(task["test"]) == 1
    and all("output" not in query for query in task["test"])
]
eligible.sort(key=lambda value: int(re.fullmatch(r"task_(\d+)", value).group(1)))
selected = sys.argv[2].split(",")
if selected != eligible[:10]:
    raise SystemExit(f"confirmation panel selection drift: {selected} != {eligible[:10]}")
print("disjoint confirmation10 challenge-only preflight passed", flush=True)
PY

file_sha() { sha256sum "$1" | cut -d' ' -f1; }
jq -n \
  --arg repo "${REPO}" --arg model "${MODEL}" --arg challenges "${CHALLENGES}" \
  --arg solutions_path_recorded_but_unread "${SOLUTIONS}" \
  --arg preregistered_utc "$(date --utc --iso-8601=seconds)" \
  --arg evaluator_sha256 "$(file_sha "${EVALUATOR}")" \
  --arg groupwise_dependency_sha256 "$(file_sha "${DEPENDENCY}")" \
  --arg analyzer_sha256 "$(file_sha "${ANALYZER}")" \
  --arg verifier_sha256 "$(file_sha "${VERIFIER}")" \
  --arg runner_sha256 "$(file_sha "${RUNNER}")" \
  --arg challenge_sha256 "$(file_sha "${CHALLENGES}")" \
  --arg model_config_sha256 "$(file_sha "${MODEL}/config.json")" \
  --arg model_weights_sha256 "$(file_sha "${MODEL}/model.safetensors")" \
  '{schema:"nvarc-qwen2b-groupwise-confirmation10-preregistration-v1",repo:$repo,model:$model,
    challenges:$challenges,solutions_path_recorded_but_unread:$solutions_path_recorded_but_unread,
    solutions_not_opened_or_hashed:true,preregistered_utc:$preregistered_utc,
    panel_role:"disjoint confirmation; recipes selected on prior fixed10 development panel",
    panel_selection_rule:"first ten numeric task IDs not in the development panel with exactly four support pairs and one unlabeled test query",
    development_task_ids:["task_3","task_4","task_5","task_7","task_8","task_15","task_20","task_24","task_29","task_30"],
    task_ids:["task_1","task_2","task_6","task_9","task_10","task_11","task_12","task_13","task_14","task_16"],
    recipes:{no_id_g5_selected:{task_group_size:5,lora_learning_rate:0.00025,prompt_enabled:false,prompt_learning_rate:0.005,prompt_steps:0},
      factorized_g5_selected:{task_group_size:5,lora_learning_rate:0.0005,prompt_enabled:true,prompt_learning_rate:0.005,prompt_steps:8},
      no_id_g10_selected:{task_group_size:10,lora_learning_rate:0.001,prompt_enabled:false,prompt_learning_rate:0.01,prompt_steps:0},
      factorized_g10_selected:{task_group_size:10,lora_learning_rate:0.0005,prompt_enabled:true,prompt_learning_rate:0.01,prompt_steps:8}},
    steps_per_group:64,training_examples_per_task:64,total_training_examples_per_arm:640,
    views:4,seed:42,evaluator_sha256:$evaluator_sha256,
    groupwise_dependency_sha256:$groupwise_dependency_sha256,analyzer_sha256:$analyzer_sha256,
    verifier_sha256:$verifier_sha256,runner_sha256:$runner_sha256,
    challenge_sha256:$challenge_sha256,model_config_sha256:$model_config_sha256,
    model_weights_sha256:$model_weights_sha256,
    label_safety:{evaluator_accepts_solutions:false,evaluator_environment_solution_variables_unset:true,
      predictions_finalize_before_solution_file_is_opened:true,scoring_is_host_side_after_frontier_marker:true}}' \
  > "${RUN_ROOT}/frontier_config.json.tmp"
mv "${RUN_ROOT}/frontier_config.json.tmp" "${RUN_ROOT}/frontier_config.json"

wait_for_idle_gpu() {
  while true; do
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')
    [[ -n "${pids}" ]] || return 0
    echo "Waiting for unrelated GPU compute PIDs: ${pids//$'\n'/,}" >&2
    sleep 10
  done
}

run_arm() {
  local label=$1 group_size=$2 lora_lr=$3 prompt_lr=$4 prompt_steps=$5 prompt_enabled=$6
  local output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then
    echo "Skipping completed prediction arm ${label}"
    return 0
  fi
  prompt_args=(--mode factorized --prompt-steps "${prompt_steps}")
  if [[ "${prompt_enabled}" == false ]]; then
    prompt_args=(--disable-prompt --mode factorized --prompt-steps 0)
  fi
  wait_for_idle_gpu
  echo "Starting ${label} at $(date --iso-8601=seconds)"
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" \
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size "${group_size}" --views 4 \
      --virtual-tokens 4 --steps 64 --prompt-learning-rate "${prompt_lr}" \
      --lora-learning-rate "${lora_lr}" --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 16 "${prompt_args[@]}"
  [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]
}

run_arm no_id_g5_selected 5 0.00025 0.005 0 false
run_arm factorized_g5_selected 5 0.0005 0.005 8 true
run_arm no_id_g10_selected 10 0.001 0.01 0 false
run_arm factorized_g10_selected 10 0.0005 0.01 8 true

for arm in no_id_g5_selected factorized_g5_selected no_id_g10_selected factorized_g10_selected; do
  [[ -f "${RUN_ROOT}/${arm}/COMPLETE" && ! -f "${RUN_ROOT}/${arm}/FAILED" ]]
done
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
set +e
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
analyzer_status=$?
set -e
[[ -f "${RUN_ROOT}/analysis.json" ]] || exit "${analyzer_status}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Verified disjoint confirmation10 complete at $(date --iso-8601=seconds)"
