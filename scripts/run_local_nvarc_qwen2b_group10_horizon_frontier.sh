#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/group10_total_horizon_frontier10_v4_r16
TASKS=task_3,task_4,task_5,task_7,task_8,task_15,task_20,task_24,task_29,task_30
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py
DEPENDENCY=${REPO}/scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_group10_horizon_frontier.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_group10_horizon_frontier.sh
LORA_LRS=(0.0005 0.001)
NO_ID_STEPS=(32 64 96 128)
ID_STEPS=(8 16 32 64)

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
if [[ -f "${RUN_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "Verified group-10 total-horizon frontier already complete: ${RUN_ROOT}"
  exit 0
fi
for marker in FRONTIER_COMPLETE VERIFY_COMPLETE analysis.json analysis.md verification.json; do
  [[ ! -e "${RUN_ROOT}/${marker}" ]] || unlink "${RUN_ROOT}/${marker}"
done

"${PYTHON}" - "${CHALLENGES}" "${TASKS}" <<'PY'
import json, sys
from pathlib import Path

challenges = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for task_id in sys.argv[2].split(","):
    task = challenges[task_id]
    if len(task["train"]) != 4 or len(task["test"]) != 1:
        raise SystemExit(f"unmatched support/query count: {task_id}")
    if any("output" in query for query in task["test"]):
        raise SystemExit(f"test output leaked into challenge: {task_id}")
print("group-10 total-horizon challenge-only preflight passed", flush=True)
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
  '{schema:"nvarc-qwen2b-group10-total-horizon-preregistration-v1",repo:$repo,model:$model,
    challenges:$challenges,solutions_path_recorded_but_unread:$solutions_path_recorded_but_unread,
    solutions_not_opened_or_hashed:true,preregistered_utc:$preregistered_utc,
    panel_role:"development-only arm-specific total-TTT horizon selection",
    task_ids:["task_3","task_4","task_5","task_7","task_8","task_15","task_20","task_24","task_29","task_30"],
    task_group_size:10,lora_learning_rates:[0.0005,0.001],
    no_id_total_steps:[32,64,96,128],factorized_total_steps:[8,16,32,64],
    factorized_prompt_learning_rate:0.01,factorized_prompt_steps_cap:8,
    views:4,seed:42,evaluator_sha256:$evaluator_sha256,
    groupwise_dependency_sha256:$groupwise_dependency_sha256,analyzer_sha256:$analyzer_sha256,
    verifier_sha256:$verifier_sha256,runner_sha256:$runner_sha256,
    challenge_sha256:$challenge_sha256,model_config_sha256:$model_config_sha256,
    model_weights_sha256:$model_weights_sha256,
    hypothesis:"factorized IDs reach their accuracy optimum at fewer total LoRA updates than no-ID TTT",
    selection_rule:"maximize exact tasks, then macro cell accuracy, then minimize TTT seconds independently within each family",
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
lr_label() { sed 's/\./p/g; s/-/m/g' <<<"$1"; }

run_arm() {
  local family=$1 steps=$2 lr=$3 label output
  label="${family}_g10_s${steps}_lr$(lr_label "${lr}")"
  output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then
    echo "Skipping completed prediction arm ${label}"
    return 0
  fi
  prompt_args=(--mode factorized --prompt-steps 8)
  if [[ "${family}" == no_id ]]; then
    prompt_args=(--disable-prompt --mode factorized --prompt-steps 0)
  fi
  wait_for_idle_gpu
  echo "Starting ${label} at $(date --iso-8601=seconds)"
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" \
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 10 --views 4 \
      --virtual-tokens 4 --steps "${steps}" --prompt-learning-rate 0.01 \
      --lora-learning-rate "${lr}" --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 16 "${prompt_args[@]}"
  [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]
}

for lr in "${LORA_LRS[@]}"; do
  for steps in "${ID_STEPS[@]}"; do run_arm factorized "${steps}" "${lr}"; done
  for steps in "${NO_ID_STEPS[@]}"; do run_arm no_id "${steps}" "${lr}"; done
done

for lr in "${LORA_LRS[@]}"; do
  for steps in "${ID_STEPS[@]}"; do
    arm="factorized_g10_s${steps}_lr$(lr_label "${lr}")"
    [[ -f "${RUN_ROOT}/${arm}/COMPLETE" && ! -f "${RUN_ROOT}/${arm}/FAILED" ]]
  done
  for steps in "${NO_ID_STEPS[@]}"; do
    arm="no_id_g10_s${steps}_lr$(lr_label "${lr}")"
    [[ -f "${RUN_ROOT}/${arm}/COMPLETE" && ! -f "${RUN_ROOT}/${arm}/FAILED" ]]
  done
done
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
set +e
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
analyzer_status=$?
set -e
[[ -f "${RUN_ROOT}/analysis.json" ]] || exit "${analyzer_status}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Verified group-10 total-horizon frontier complete at $(date --iso-8601=seconds)"
