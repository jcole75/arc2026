#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
DEPENDENCY=${REPO}/scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_shared_airv128_group30.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_groupwise_shared_airv128_group30.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_groupwise_shared_airv128_group30.sh

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
if [[ -f "${RUN_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "Verified group-30 frontier already complete: ${RUN_ROOT}"
  exit 0
fi
for marker in FRONTIER_COMPLETE VERIFY_COMPLETE analysis.json analysis.md verification.json; do
  [[ ! -e "${RUN_ROOT}/${marker}" ]] || unlink "${RUN_ROOT}/${marker}"
done

export REPO MODEL CHALLENGES SOLUTIONS RUN_ROOT TASKS EVALUATOR DEPENDENCY ANALYZER VERIFIER RUNNER
"${PYTHON}" - <<'PY'
import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path

def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()

task_ids = os.environ["TASKS"].split(",")
expected = [f"task_{index}" for index in range(1, 31)]
if task_ids != expected:
    raise SystemExit("group-30 task ordering drift")
challenges = json.loads(Path(os.environ["CHALLENGES"]).read_text(encoding="utf-8"))
for task_id in task_ids:
    task = challenges[task_id]
    if len(task["train"]) != 4 or len(task["test"]) != 1:
        raise SystemExit(f"unmatched support/query count: {task_id}")
    if any("output" in query for query in task["test"]):
        raise SystemExit(f"test output leaked into challenge: {task_id}")

recipes = {
    "no_id_lora1e3_s128": {"mode":"none","lora_learning_rate":1e-3,"prompt_learning_rate":3e-2,"prompt_steps":0,"lora_steps":128},
    "no_id_lora2e3_s128": {"mode":"none","lora_learning_rate":2e-3,"prompt_learning_rate":3e-2,"prompt_steps":0,"lora_steps":128},
    "no_id_lora3e3_s128": {"mode":"none","lora_learning_rate":3e-3,"prompt_learning_rate":3e-2,"prompt_steps":0,"lora_steps":128},
    "no_id_lora2e3_s192": {"mode":"none","lora_learning_rate":2e-3,"prompt_learning_rate":3e-2,"prompt_steps":0,"lora_steps":192},
    "shared_lora1e3_plr3e2_ps8_s64": {"mode":"shared","lora_learning_rate":1e-3,"prompt_learning_rate":3e-2,"prompt_steps":8,"lora_steps":64},
    "shared_lora2e3_plr3e2_ps8_s64": {"mode":"shared","lora_learning_rate":2e-3,"prompt_learning_rate":3e-2,"prompt_steps":8,"lora_steps":64},
    "shared_lora3e3_plr3e2_ps8_s64": {"mode":"shared","lora_learning_rate":3e-3,"prompt_learning_rate":3e-2,"prompt_steps":8,"lora_steps":64},
    "shared_lora2e3_plr3e2_ps8_s96": {"mode":"shared","lora_learning_rate":2e-3,"prompt_learning_rate":3e-2,"prompt_steps":8,"lora_steps":96},
    "factorized_lora2e3_plr3e2_ps8_s64": {"mode":"factorized","lora_learning_rate":2e-3,"prompt_learning_rate":3e-2,"prompt_steps":8,"lora_steps":64},
}
paths = {key: Path(os.environ[key]) for key in ("EVALUATOR","DEPENDENCY","ANALYZER","VERIFIER","RUNNER")}
receipt = {
    "schema":"nvarc-qwen2b-groupwise-shared-airv128-group30-preregistration-v1",
    "repo":os.environ["REPO"], "model":os.environ["MODEL"],
    "challenges":os.environ["CHALLENGES"],
    "solutions_path_recorded_but_unread":os.environ["SOLUTIONS"],
    "solutions_not_opened_or_hashed":True,
    "preregistered_utc":datetime.now(timezone.utc).isoformat(),
    "panel_role":"development-only maximum-group scaling; all task labels were opened in earlier studies",
    "task_ids":task_ids, "recipes":recipes,
    "selection_policy":"select independently within no-ID and shared-ID by exact tasks, macro cell accuracy, fewer total updates, TTT seconds, then arm name",
    "task_group_size":30, "physical_batch_size":30,
    "training_view_count":4, "decode_view_count":128, "decode_batch_size":64,
    "seed":42,
    "evaluator_sha256":digest(paths["EVALUATOR"]),
    "groupwise_dependency_sha256":digest(paths["DEPENDENCY"]),
    "analyzer_sha256":digest(paths["ANALYZER"]),
    "verifier_sha256":digest(paths["VERIFIER"]),
    "runner_sha256":digest(paths["RUNNER"]),
    "challenge_sha256":digest(os.environ["CHALLENGES"]),
    "model_config_sha256":digest(Path(os.environ["MODEL"]) / "config.json"),
    "model_weights_sha256":digest(Path(os.environ["MODEL"]) / "model.safetensors"),
    "label_safety":{
        "evaluator_accepts_solutions":False,
        "evaluator_environment_solution_variables_unset":True,
        "predictions_finalize_before_solution_file_is_opened":True,
        "scoring_is_host_side_after_frontier_marker":True,
    },
}
target = Path(os.environ["RUN_ROOT"]) / "frontier_config.json"
if target.exists():
    existing = json.loads(target.read_text(encoding="utf-8"))
    stable = {key:value for key,value in receipt.items() if key != "preregistered_utc"}
    old_stable = {key:value for key,value in existing.items() if key != "preregistered_utc"}
    if old_stable != stable:
        raise SystemExit("existing group-30 preregistration differs; refusing resume")
else:
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)
print("group-30 challenge-only preregistration passed", flush=True)
PY

wait_for_idle_gpu() {
  while true; do
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')
    [[ -n "${pids}" ]] || return 0
    echo "Waiting for unrelated GPU compute PIDs: ${pids//$'\n'/,}" >&2
    sleep 10
  done
}

run_arm() {
  local label=$1 mode=$2 lora_lr=$3 prompt_lr=$4 prompt_steps=$5 lora_steps=$6 output
  output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then
    echo "Skipping completed prediction arm ${label}"
    return 0
  fi
  prompt_args=(--mode "${mode}" --prompt-steps "${prompt_steps}")
  if [[ "${mode}" == none ]]; then
    prompt_args=(--disable-prompt --mode factorized --prompt-steps 0)
  fi
  wait_for_idle_gpu
  echo "Starting ${label} at $(date --iso-8601=seconds)"
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" \
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 30 \
      --views 128 --train-views 4 --virtual-tokens 4 --steps "${lora_steps}" \
      --prompt-learning-rate "${prompt_lr}" --lora-learning-rate "${lora_lr}" \
      --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 256 \
      --seed 42 --log-every 16 "${prompt_args[@]}"
  [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]
}

run_arm no_id_lora1e3_s128 none 0.001 0.03 0 128
run_arm no_id_lora2e3_s128 none 0.002 0.03 0 128
run_arm no_id_lora3e3_s128 none 0.003 0.03 0 128
run_arm no_id_lora2e3_s192 none 0.002 0.03 0 192
run_arm shared_lora1e3_plr3e2_ps8_s64 shared 0.001 0.03 8 64
run_arm shared_lora2e3_plr3e2_ps8_s64 shared 0.002 0.03 8 64
run_arm shared_lora3e3_plr3e2_ps8_s64 shared 0.003 0.03 8 64
run_arm shared_lora2e3_plr3e2_ps8_s96 shared 0.002 0.03 8 96
run_arm factorized_lora2e3_plr3e2_ps8_s64 factorized 0.002 0.03 8 64

while read -r arm; do
  [[ -f "${RUN_ROOT}/${arm}/COMPLETE" && ! -f "${RUN_ROOT}/${arm}/FAILED" ]]
done < <("${PYTHON}" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["recipes"]))' "${RUN_ROOT}/frontier_config.json")
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Verified group-30 AIRV128 frontier complete at $(date --iso-8601=seconds)"
