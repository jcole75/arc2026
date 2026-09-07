#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_disjoint10_id64_noid64_128_tv4_v128_db64_r16
TASKS=task_1,task_2,task_6,task_9,task_10,task_11,task_12,task_13,task_14,task_16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
DEPENDENCY=${REPO}/scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.sh

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
if [[ -f "${RUN_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "Verified groupwise shared-ID AIRV128 confirmation already complete: ${RUN_ROOT}"
  exit 0
fi
for marker in FRONTIER_COMPLETE VERIFY_COMPLETE analysis.json analysis.md verification.json; do
  [[ ! -e "${RUN_ROOT}/${marker}" ]] || unlink "${RUN_ROOT}/${marker}"
done

"${PYTHON}" - "${CHALLENGES}" "${TASKS}" <<'PY'
import json, re, sys
from pathlib import Path

challenges = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
development = {
    "task_3", "task_4", "task_5", "task_7", "task_8",
    "task_15", "task_20", "task_24", "task_29", "task_30",
}
eligible = [
    task_id for task_id, task in challenges.items()
    if task_id not in development and len(task["train"]) == 4
    and len(task["test"]) == 1
    and all("output" not in query for query in task["test"])
]
eligible.sort(key=lambda value: int(re.fullmatch(r"task_(\d+)", value).group(1)))
selected = sys.argv[2].split(",")
if selected != eligible[:10]:
    raise SystemExit(f"confirmation panel selection drift: {selected} != {eligible[:10]}")
print("groupwise AIRV128 disjoint10 challenge-only preflight passed", flush=True)
PY

export REPO MODEL CHALLENGES SOLUTIONS RUN_ROOT TASKS EVALUATOR DEPENDENCY ANALYZER VERIFIER RUNNER
"${PYTHON}" - <<'PY'
import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

recipes = {
    "no_id_lora1e3_s64": {"mode": "none", "lora_learning_rate": 1e-3, "prompt_learning_rate": 1e-2, "prompt_steps": 0, "lora_steps": 64},
    "no_id_lora1e3_s128": {"mode": "none", "lora_learning_rate": 1e-3, "prompt_learning_rate": 1e-2, "prompt_steps": 0, "lora_steps": 128},
    "factorized_lora1e3_plr1e2_ps8": {"mode": "factorized", "lora_learning_rate": 1e-3, "prompt_learning_rate": 1e-2, "prompt_steps": 8, "lora_steps": 64},
    "factorized_lora5e4_plr1e2_ps8": {"mode": "factorized", "lora_learning_rate": 5e-4, "prompt_learning_rate": 1e-2, "prompt_steps": 8, "lora_steps": 64},
    "shared_lora5e4_plr1e2_ps8": {"mode": "shared", "lora_learning_rate": 5e-4, "prompt_learning_rate": 1e-2, "prompt_steps": 8, "lora_steps": 64},
    "shared_lora1e3_plr1e2_ps4": {"mode": "shared", "lora_learning_rate": 1e-3, "prompt_learning_rate": 1e-2, "prompt_steps": 4, "lora_steps": 64},
    "shared_lora1e3_plr1e2_ps8": {"mode": "shared", "lora_learning_rate": 1e-3, "prompt_learning_rate": 1e-2, "prompt_steps": 8, "lora_steps": 64},
    "shared_lora1e3_plr1e2_ps16": {"mode": "shared", "lora_learning_rate": 1e-3, "prompt_learning_rate": 1e-2, "prompt_steps": 16, "lora_steps": 64},
}
paths = {key: os.environ[key] for key in ("EVALUATOR", "DEPENDENCY", "ANALYZER", "VERIFIER", "RUNNER")}
receipt = {
    "schema": "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-preregistration-v1",
    "repo": os.environ["REPO"],
    "model": os.environ["MODEL"],
    "challenges": os.environ["CHALLENGES"],
    "solutions_path_recorded_but_unread": os.environ["SOLUTIONS"],
    "solutions_not_opened_or_hashed": True,
    "preregistered_utc": datetime.now(timezone.utc).isoformat(),
    "panel_role": "disjoint confirmation; no task overlaps the development groupwise panel",
    "panel_selection_rule": "first ten numeric task IDs outside the development panel with four support pairs and one unlabeled query",
    "development_task_ids": ["task_3", "task_4", "task_5", "task_7", "task_8", "task_15", "task_20", "task_24", "task_29", "task_30"],
    "task_ids": os.environ["TASKS"].split(","),
    "recipes": recipes,
    "selection_policy": "shared arms only; maximize exact tasks, then macro cell accuracy, then minimize ID updates, TTT seconds, and arm name",
    "task_group_size": 10,
    "physical_batch_size": 10,
    "id_steps_per_group": 64,
    "no_id_steps_per_group": [64, 128],
    "training_view_count": 4,
    "decode_view_count": 128,
    "decode_batch_size": 64,
    "seed": 42,
    "evaluator_sha256": digest(paths["EVALUATOR"]),
    "groupwise_dependency_sha256": digest(paths["DEPENDENCY"]),
    "analyzer_sha256": digest(paths["ANALYZER"]),
    "verifier_sha256": digest(paths["VERIFIER"]),
    "runner_sha256": digest(paths["RUNNER"]),
    "challenge_sha256": digest(os.environ["CHALLENGES"]),
    "model_config_sha256": digest(Path(os.environ["MODEL"]) / "config.json"),
    "model_weights_sha256": digest(Path(os.environ["MODEL"]) / "model.safetensors"),
    "label_safety": {
        "evaluator_accepts_solutions": False,
        "evaluator_environment_solution_variables_unset": True,
        "predictions_finalize_before_solution_file_is_opened": True,
        "scoring_is_host_side_after_frontier_marker": True,
    },
}
path = Path(os.environ["RUN_ROOT"]) / "frontier_config.json"
temporary = path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
temporary.replace(path)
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
  local label=$1 mode=$2 lora_lr=$3 prompt_steps=$4 lora_steps=$5
  local output="${RUN_ROOT}/${label}"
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
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 10 \
      --views 128 --train-views 4 --virtual-tokens 4 --steps "${lora_steps}" \
      --prompt-learning-rate 0.01 --lora-learning-rate "${lora_lr}" \
      --lora-r 16 --lora-alpha 16 --decode-batch-size 64 \
      --max-new-tokens 256 --seed 42 --log-every 16 "${prompt_args[@]}"
  [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]
}

run_arm no_id_lora1e3_s64 none 0.001 0 64
run_arm no_id_lora1e3_s128 none 0.001 0 128
run_arm factorized_lora1e3_plr1e2_ps8 factorized 0.001 8 64
run_arm factorized_lora5e4_plr1e2_ps8 factorized 0.0005 8 64
run_arm shared_lora5e4_plr1e2_ps8 shared 0.0005 8 64
run_arm shared_lora1e3_plr1e2_ps4 shared 0.001 4 64
run_arm shared_lora1e3_plr1e2_ps8 shared 0.001 8 64
run_arm shared_lora1e3_plr1e2_ps16 shared 0.001 16 64

for arm in no_id_lora1e3_s64 no_id_lora1e3_s128 factorized_lora1e3_plr1e2_ps8 factorized_lora5e4_plr1e2_ps8 shared_lora5e4_plr1e2_ps8 shared_lora1e3_plr1e2_ps4 shared_lora1e3_plr1e2_ps8 shared_lora1e3_plr1e2_ps16; do
  [[ -f "${RUN_ROOT}/${arm}/COMPLETE" && ! -f "${RUN_ROOT}/${arm}/FAILED" ]]
done
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Verified groupwise shared-ID AIRV128 disjoint10 complete at $(date --iso-8601=seconds)"
