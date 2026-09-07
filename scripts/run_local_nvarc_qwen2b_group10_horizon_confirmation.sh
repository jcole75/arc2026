#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
HORIZON_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/group10_total_horizon_frontier10_v4_r16
SELECTION_SOURCE=${HORIZON_ROOT}/verification.json
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/group10_horizon_confirmation10_v4_r16
TASKS=task_17,task_18,task_19,task_21,task_22,task_23,task_25,task_26,task_27,task_28
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py
DEPENDENCY=${REPO}/scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_group10_horizon_confirmation.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_group10_horizon_confirmation.sh

cd "${REPO}"
[[ -f "${HORIZON_ROOT}/VERIFY_COMPLETE" && -f "${SELECTION_SOURCE}" ]]
read -r no_id_steps no_id_lr id_steps id_lr id_prompt_steps < <(
  "${PYTHON}" - "${SELECTION_SOURCE}" <<'PY'
import json, sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("status") != "verified_complete":
    raise SystemExit("horizon source is not verified")
records = {row["arm"]: row for row in data["records"]}
no_id = records[data["family_best"]["no_id"]]
factorized = records[data["family_best"]["factorized"]]
print(
    no_id["total_steps"], no_id["lora_learning_rate"],
    factorized["total_steps"], factorized["lora_learning_rate"],
    factorized["prompt_steps"],
)
PY
)

mkdir -p "${RUN_ROOT}"
if [[ -f "${RUN_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "Verified horizon confirmation already complete: ${RUN_ROOT}"
  exit 0
fi
for marker in FRONTIER_COMPLETE VERIFY_COMPLETE analysis.json analysis.md verification.json; do
  [[ ! -e "${RUN_ROOT}/${marker}" ]] || unlink "${RUN_ROOT}/${marker}"
done

"${PYTHON}" - "${CHALLENGES}" "${TASKS}" <<'PY'
import json, re, sys
from pathlib import Path

challenges = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
excluded = {
    "task_1", "task_2", "task_3", "task_4", "task_5", "task_6", "task_7", "task_8",
    "task_9", "task_10", "task_11", "task_12", "task_13", "task_14", "task_15",
    "task_16", "task_20", "task_24", "task_29", "task_30",
}
eligible = [
    task_id for task_id, task in challenges.items()
    if task_id not in excluded and len(task["train"]) == 4 and len(task["test"]) == 1
    and all("output" not in query for query in task["test"])
]
eligible.sort(key=lambda value: int(re.fullmatch(r"task_(\d+)", value).group(1)))
selected = sys.argv[2].split(",")
if selected != eligible[:10]:
    raise SystemExit(f"horizon confirmation selection drift: {selected} != {eligible[:10]}")
print("horizon confirmation10 challenge-only preflight passed", flush=True)
PY

file_sha() { sha256sum "$1" | cut -d' ' -f1; }
jq -n \
  --arg repo "${REPO}" --arg model "${MODEL}" --arg challenges "${CHALLENGES}" \
  --arg solutions_path_recorded_but_unread "${SOLUTIONS}" \
  --arg selection_source "${SELECTION_SOURCE}" \
  --arg selection_source_sha256 "$(file_sha "${SELECTION_SOURCE}")" \
  --arg preregistered_utc "$(date --utc --iso-8601=seconds)" \
  --arg evaluator_sha256 "$(file_sha "${EVALUATOR}")" \
  --arg groupwise_dependency_sha256 "$(file_sha "${DEPENDENCY}")" \
  --arg analyzer_sha256 "$(file_sha "${ANALYZER}")" \
  --arg verifier_sha256 "$(file_sha "${VERIFIER}")" \
  --arg runner_sha256 "$(file_sha "${RUNNER}")" \
  --arg challenge_sha256 "$(file_sha "${CHALLENGES}")" \
  --arg model_config_sha256 "$(file_sha "${MODEL}/config.json")" \
  --arg model_weights_sha256 "$(file_sha "${MODEL}/model.safetensors")" \
  --argjson no_id_steps "${no_id_steps}" --argjson no_id_lr "${no_id_lr}" \
  --argjson id_steps "${id_steps}" --argjson id_lr "${id_lr}" \
  --argjson id_prompt_steps "${id_prompt_steps}" \
  '{schema:"nvarc-qwen2b-group10-horizon-confirmation-preregistration-v1",repo:$repo,model:$model,
    challenges:$challenges,solutions_path_recorded_but_unread:$solutions_path_recorded_but_unread,
    solutions_not_opened_or_hashed:true,selection_source:$selection_source,
    selection_source_sha256:$selection_source_sha256,preregistered_utc:$preregistered_utc,
    panel_role:"second disjoint confirmation of family-specific development-selected horizons",
    panel_selection_rule:"first ten numeric task IDs outside both prior panels with exactly four support pairs and one unlabeled test query",
    excluded_task_ids:["task_1","task_2","task_3","task_4","task_5","task_6","task_7","task_8","task_9","task_10","task_11","task_12","task_13","task_14","task_15","task_16","task_20","task_24","task_29","task_30"],
    task_ids:["task_17","task_18","task_19","task_21","task_22","task_23","task_25","task_26","task_27","task_28"],
    selected_recipes:{selected_no_id:{task_group_size:10,total_steps:$no_id_steps,lora_learning_rate:$no_id_lr,prompt_enabled:false,prompt_learning_rate:0.01,prompt_steps:0},
      selected_factorized:{task_group_size:10,total_steps:$id_steps,lora_learning_rate:$id_lr,prompt_enabled:true,prompt_learning_rate:0.01,prompt_steps:$id_prompt_steps}},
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
  local label=$1 steps=$2 lora_lr=$3 prompt_steps=$4 prompt_enabled=$5 output
  output="${RUN_ROOT}/${label}"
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
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 10 --views 4 \
      --virtual-tokens 4 --steps "${steps}" --prompt-learning-rate 0.01 \
      --lora-learning-rate "${lora_lr}" --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 16 "${prompt_args[@]}"
  [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]
}

run_arm selected_no_id "${no_id_steps}" "${no_id_lr}" 0 false
run_arm selected_factorized "${id_steps}" "${id_lr}" "${id_prompt_steps}" true
for arm in selected_no_id selected_factorized; do
  [[ -f "${RUN_ROOT}/${arm}/COMPLETE" && ! -f "${RUN_ROOT}/${arm}/FAILED" ]]
done
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
set +e
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
analyzer_status=$?
set -e
[[ -f "${RUN_ROOT}/analysis.json" ]] || exit "${analyzer_status}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Verified horizon confirmation complete at $(date --iso-8601=seconds)"
