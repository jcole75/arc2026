#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
SOURCE_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_disjoint10_id64_noid64_128_tv4_v128_db64_r16
SELECTION_SOURCE=${SOURCE_ROOT}/verification.json
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_fresh31_40_selected_v128_db64_r16
TASKS=task_31,task_32,task_33,task_34,task_35,task_36,task_37,task_38,task_39,task_40
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
DEPENDENCY=${REPO}/scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_shared_airv128_fresh10.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_groupwise_shared_airv128_fresh10.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_groupwise_shared_airv128_fresh10.sh

cd "${REPO}"
[[ -f "${SOURCE_ROOT}/VERIFY_COMPLETE" && -f "${SELECTION_SOURCE}" ]]
mkdir -p "${RUN_ROOT}"
if [[ -f "${RUN_ROOT}/VERIFY_COMPLETE" || -f "${RUN_ROOT}/NOT_SELECTED" ]]; then
  echo "Fresh10 terminal marker already exists: ${RUN_ROOT}"
  exit 0
fi

export REPO MODEL CHALLENGES SOLUTIONS SELECTION_SOURCE RUN_ROOT TASKS EVALUATOR DEPENDENCY ANALYZER VERIFIER RUNNER
"${PYTHON}" - <<'PY'
import hashlib, json, os, re
from datetime import datetime, timezone
from pathlib import Path

def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()

def select_no_id(records):
    rows = [row for row in records if row["mode"] == "none"]
    return min(rows, key=lambda row: (
        -int(row["score"]["exact_task_count"]),
        -float(row["score"]["macro_best_attempt_cell_accuracy"]),
        int(row["global_optimizer_updates"]), float(row["ttt_seconds"]), row["arm"],
    ))

source_path = Path(os.environ["SELECTION_SOURCE"])
source = json.loads(source_path.read_text(encoding="utf-8"))
if source.get("status") != "verified_complete":
    raise SystemExit("selection source is not verified")
no_id = select_no_id(source["records"])
shared = source["best_shared_id"]
ns, ss = no_id["score"], shared["score"]
quality_match = (
    int(ss["exact_task_count"]) >= int(ns["exact_task_count"])
    and float(ss["macro_best_attempt_cell_accuracy"])
    >= float(ns["macro_best_attempt_cell_accuracy"]) - 0.01
)
efficient_near_match = (
    int(ss["exact_task_count"]) >= int(ns["exact_task_count"]) - 1
    and float(ss["macro_best_attempt_cell_accuracy"])
    >= float(ns["macro_best_attempt_cell_accuracy"]) - 0.02
    and float(shared["ttt_seconds"]) <= 0.75 * float(no_id["ttt_seconds"])
)
passed = quality_match or efficient_near_match
decision = {
    "schema": "nvarc-qwen2b-groupwise-shared-airv128-fresh10-selection-v1",
    "status": "selected" if passed else "not_selected",
    "selection_source": str(source_path.resolve()),
    "selection_source_sha256": digest(source_path),
    "criteria": {
        "quality_match": "shared exact >= no-ID exact and shared macro >= no-ID macro - 0.01",
        "efficient_near_match": "shared exact >= no-ID exact - 1, shared macro >= no-ID macro - 0.02, and shared TTT <= 0.75 * no-ID TTT",
    },
    "reasons": {"quality_match": quality_match, "efficient_near_match": efficient_near_match},
    "records": {"selected_no_id": no_id, "selected_shared": shared},
}
root = Path(os.environ["RUN_ROOT"])
(root / "selection_decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
if not passed:
    (root / "NOT_SELECTED").touch()
    print(json.dumps(decision, sort_keys=True))
    raise SystemExit(0)

challenges = json.loads(Path(os.environ["CHALLENGES"]).read_text(encoding="utf-8"))
excluded = {f"task_{index}" for index in range(1, 31)}
eligible = [
    task_id for task_id, task in challenges.items()
    if task_id not in excluded and len(task["train"]) == 4 and len(task["test"]) == 1
    and all("output" not in query for query in task["test"])
]
eligible.sort(key=lambda value: int(re.fullmatch(r"task_(\d+)", value).group(1)))
task_ids = os.environ["TASKS"].split(",")
if task_ids != eligible[:10]:
    raise SystemExit(f"fresh10 selection drift: {task_ids} != {eligible[:10]}")

recipes = {
    "selected_no_id": {
        "mode": "none", "total_steps": int(no_id["global_optimizer_updates"]),
        "lora_learning_rate": float(no_id["lora_learning_rate"]),
        "prompt_learning_rate": float(no_id["prompt_learning_rate"]), "prompt_steps": 0,
    },
    "selected_shared": {
        "mode": "shared", "total_steps": int(shared["global_optimizer_updates"]),
        "lora_learning_rate": float(shared["lora_learning_rate"]),
        "prompt_learning_rate": float(shared["prompt_learning_rate"]),
        "prompt_steps": int(shared["prompt_steps"]),
    },
}
paths = {key: Path(os.environ[key]) for key in ("EVALUATOR", "DEPENDENCY", "ANALYZER", "VERIFIER", "RUNNER")}
target = root / "frontier_config.json"
if target.exists():
    existing = json.loads(target.read_text(encoding="utf-8"))
    expected_hashes = {
        "evaluator_sha256": digest(paths["EVALUATOR"]),
        "groupwise_dependency_sha256": digest(paths["DEPENDENCY"]),
        "analyzer_sha256": digest(paths["ANALYZER"]),
        "verifier_sha256": digest(paths["VERIFIER"]),
        "runner_sha256": digest(paths["RUNNER"]),
        "challenge_sha256": digest(os.environ["CHALLENGES"]),
        "model_config_sha256": digest(Path(os.environ["MODEL"]) / "config.json"),
        "model_weights_sha256": digest(Path(os.environ["MODEL"]) / "model.safetensors"),
    }
    if (
        existing.get("schema")
        != "nvarc-qwen2b-groupwise-shared-airv128-fresh10-preregistration-v1"
        or existing.get("selection_source_sha256") != digest(source_path)
        or existing.get("selected_recipes") != recipes
        or existing.get("task_ids") != task_ids
        or any(existing.get(key) != value for key, value in expected_hashes.items())
    ):
        raise SystemExit("existing preregistration differs; refusing to resume")
    print("fresh10 verified preregistration resume", flush=True)
    raise SystemExit(0)
receipt = {
    "schema": "nvarc-qwen2b-groupwise-shared-airv128-fresh10-preregistration-v1",
    "repo": os.environ["REPO"], "model": os.environ["MODEL"],
    "challenges": os.environ["CHALLENGES"],
    "solutions_path_recorded_but_unread": os.environ["SOLUTIONS"],
    "solutions_not_opened_or_hashed": True,
    "selection_source": str(source_path.resolve()), "selection_source_sha256": digest(source_path),
    "selection_records": {"selected_no_id": no_id, "selected_shared": shared},
    "competitive": True,
    "competitive_reasons": {"quality_match": quality_match, "efficient_near_match": efficient_near_match},
    "preregistered_utc": datetime.now(timezone.utc).isoformat(),
    "panel_role": "fresh confirmation relative to all three prior local recipe-selection panels; base checkpoint validation exposure remains documented separately",
    "panel_selection_rule": "first ten numeric eligible task IDs after excluding task_1 through task_30",
    "excluded_task_ids": sorted(excluded, key=lambda value: int(value.split("_")[1])),
    "task_ids": task_ids, "selected_recipes": recipes,
    "task_group_size": 10, "training_view_count": 4, "decode_view_count": 128,
    "decode_batch_size": 64, "seed": 42,
    "evaluator_sha256": digest(paths["EVALUATOR"]),
    "groupwise_dependency_sha256": digest(paths["DEPENDENCY"]),
    "analyzer_sha256": digest(paths["ANALYZER"]),
    "verifier_sha256": digest(paths["VERIFIER"]), "runner_sha256": digest(paths["RUNNER"]),
    "challenge_sha256": digest(os.environ["CHALLENGES"]),
    "model_config_sha256": digest(Path(os.environ["MODEL"]) / "config.json"),
    "model_weights_sha256": digest(Path(os.environ["MODEL"]) / "model.safetensors"),
    "label_safety": {
        "evaluator_accepts_solutions": False,
        "evaluator_environment_solution_variables_unset": True,
        "predictions_finalize_before_solution_file_is_opened": True,
        "scoring_is_host_side_after_frontier_marker": True,
        "fresh_task_ids_created_locally": True,
    },
}
candidate = root / "frontier_config.candidate.json"
candidate.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
candidate.replace(target)
print("fresh10 challenge-only preregistration passed", flush=True)
PY

[[ ! -f "${RUN_ROOT}/NOT_SELECTED" ]] || exit 0
read -r no_id_steps no_id_lr shared_steps shared_lr shared_prompt_lr shared_prompt_steps < <(
  jq -r '[.selected_recipes.selected_no_id.total_steps,.selected_recipes.selected_no_id.lora_learning_rate,.selected_recipes.selected_shared.total_steps,.selected_recipes.selected_shared.lora_learning_rate,.selected_recipes.selected_shared.prompt_learning_rate,.selected_recipes.selected_shared.prompt_steps]|@tsv' "${RUN_ROOT}/frontier_config.json"
)

wait_for_idle_gpu() {
  while true; do
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')
    [[ -n "${pids}" ]] || return 0
    echo "Waiting for unrelated GPU compute PIDs: ${pids//$'\n'/,}" >&2
    sleep 10
  done
}
run_arm() {
  local label=$1 mode=$2 steps=$3 lora_lr=$4 prompt_lr=$5 prompt_steps=$6 output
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
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 10 \
      --views 128 --train-views 4 --virtual-tokens 4 --steps "${steps}" \
      --prompt-learning-rate "${prompt_lr}" --lora-learning-rate "${lora_lr}" \
      --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 256 \
      --seed 42 --log-every 16 "${prompt_args[@]}"
  [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]
}

run_arm selected_no_id none "${no_id_steps}" "${no_id_lr}" 0.01 0
run_arm selected_shared shared "${shared_steps}" "${shared_lr}" "${shared_prompt_lr}" "${shared_prompt_steps}"
for arm in selected_no_id selected_shared; do
  [[ -f "${RUN_ROOT}/${arm}/COMPLETE" && ! -f "${RUN_ROOT}/${arm}/FAILED" ]]
done
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Verified fresh tasks31-40 selected AIRV128 comparison at $(date --iso-8601=seconds)"
