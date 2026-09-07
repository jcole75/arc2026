#!/usr/bin/env bash
set -uo pipefail

cd /home/jcole75/arc2026

MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
BASE_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
SCREEN_ROOT="${BASE_ROOT}/shared_id_lr_stop_frontier5_s64_v4_db64_r16"
RUN_ROOT="${BASE_ROOT}/shared_id_lr_stop_frontier5_s64_v128_db64_r16"
EVALUATOR=/home/jcole75/arc2026/scripts/nvarc_qwen_task_aug_embedding_lora_ttt_decode_views.py
BASE_EVALUATOR=/home/jcole75/arc2026/scripts/nvarc_qwen_task_aug_embedding_lora_ttt.py
ANALYZER=/home/jcole75/arc2026/scripts/analyze_nvarc_task_id_batch_frontier.py
VERIFIER=/home/jcole75/arc2026/scripts/verify_nvarc_qwen2b_shared_id_lr_stop_airv128.py
RUNNER=/home/jcole75/arc2026/scripts/run_local_nvarc_qwen2b_shared_id_lr_stop_airv128.sh
CHALLENGES=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_solutions.json
TASKS=task_5,task_7,task_20,task_24,task_30

if [[ ! -f "${SCREEN_ROOT}/VERIFY_COMPLETE" ]]; then
  echo "AIRV4 screening verification is incomplete" >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}"
exec >> "${RUN_ROOT}/driver.log" 2>&1

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

export MODEL SCREEN_ROOT RUN_ROOT EVALUATOR BASE_EVALUATOR ANALYZER VERIFIER RUNNER CHALLENGES TASKS
.venv/bin/python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path


def digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


input_paths = {
    key: os.environ[key]
    for key in (
        "EVALUATOR",
        "BASE_EVALUATOR",
        "ANALYZER",
        "VERIFIER",
        "RUNNER",
        "CHALLENGES",
    )
}
input_paths["SCREENING_VERIFICATION"] = str(
    Path(os.environ["SCREEN_ROOT"]) / "verification.json"
)
inputs = {
    key: {"path": path, "sha256": digest(path)}
    for key, path in input_paths.items()
}
for name in ("config.json", "model.safetensors"):
    path = Path(os.environ["MODEL"]) / name
    inputs[f"MODEL_{name.upper().replace('.', '_')}"] = {
        "path": str(path),
        "sha256": digest(path),
    }
arms = ["no_id_s64_db64", "factorized_selected_plr1e3_ps8_db64"]
for learning_rate in (1e-4, 3e-4, 1e-3, 3e-3):
    label = str(learning_rate).replace(".", "p").replace("-", "m")
    for steps in (4, 8, 16, 32, 64):
        arms.append(f"shared_plr{label}_ps{steps}_db64")
receipt = {
    "schema": "nvarc-qwen2b-shared-id-lr-stop-airv128-preregistration-v1",
    "model": os.environ["MODEL"],
    "screening_root": os.environ["SCREEN_ROOT"],
    "screening_verification_sha256": digest(input_paths["SCREENING_VERIFICATION"]),
    "task_ids": os.environ["TASKS"].split(","),
    "arms": arms,
    "prompt_learning_rates": [1e-4, 3e-4, 1e-3, 3e-3],
    "prompt_steps": [4, 8, 16, 32, 64],
    "lora_steps": 64,
    "train_examples_per_task": 64,
    "train_batch_size": 1,
    "training_view_count": 4,
    "decode_view_count": 128,
    "views": 128,
    "decode_batch_size": 64,
    "training_stream_verification": (
        "per-task SHA256 over the exact ordered support-pair/view stream; "
        "must equal the four-view AIRV4 recipe"
    ),
    "selection_policy": (
        "shared-ID arms only; maximize exact tasks, then macro best-attempt cell "
        "accuracy, then minimize ID updates, TTT seconds, and arm name"
    ),
    "evaluator_processes_receive_solutions": False,
    "solutions_environment_variable_unset": True,
    "solutions_opened_after_all_submissions_are_finalized": True,
    "inputs": inputs,
}
path = Path(os.environ["RUN_ROOT"]) / "preregistration.json"
temporary = path.with_name(path.name + ".tmp")
temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
temporary.replace(path)
PY

run_arm() {
  local label=$1
  shift
  local output="${RUN_ROOT}/${label}"
  if [[ -f "${output}/COMPLETE" ]]; then
    echo "Skipping completed AIRV128 arm ${label}"
    return 0
  fi
  env \
    -u SOLUTIONS \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    .venv/bin/python3 "${EVALUATOR}" \
      --model "${MODEL}" \
      --challenges "${CHALLENGES}" \
      --run-dir "${output}" \
      --task-ids "${TASKS}" \
      --injection additive \
      --views 128 \
      --train-views 4 \
      --virtual-tokens 4 \
      --steps 64 \
      --train-examples 64 \
      --train-batch-size 1 \
      --decode-batch-size 64 \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16 \
      "$@"
  local status=$?
  if (( status != 0 )); then
    echo "AIRV128 arm ${label} failed with status ${status}; continuing" >&2
  fi
}

run_arm no_id_s64_db64 --disable-prompt --mode factorized --prompt-learning-rate 1e-4
run_arm factorized_selected_plr1e3_ps8_db64 \
  --mode factorized --prompt-learning-rate 1e-3 --prompt-steps 8
for learning_rate in 0.0001 0.0003 0.001 0.003; do
  label=${learning_rate/./p}
  label=${label/-/m}
  for prompt_steps in 4 8 16 32 64; do
    run_arm "shared_plr${label}_ps${prompt_steps}_db64" \
      --mode shared --prompt-learning-rate "${learning_rate}" \
      --prompt-steps "${prompt_steps}"
  done
done

expected_arms=22
complete_arms=$(find "${RUN_ROOT}" -mindepth 2 -maxdepth 2 -type f -name COMPLETE | wc -l)
if (( complete_arms != expected_arms )); then
  echo "AIRV128 frontier incomplete: ${complete_arms}/${expected_arms} arms" >&2
  exit 2
fi
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
.venv/bin/python3 "${ANALYZER}" \
  --run-root "${RUN_ROOT}" \
  --solutions "${SOLUTIONS}" \
  --require-prediction-only
.venv/bin/python3 "${VERIFIER}" \
  --root "${RUN_ROOT}" \
  --solutions "${SOLUTIONS}"
echo "Shared task-ID LR/stopping AIRV128 frontier complete at $(date --iso-8601=seconds)"
