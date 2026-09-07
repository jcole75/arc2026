#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_extension_v128_db64_r16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
[[ -f "${PARENT}/VERIFY_COMPLETE" ]]

export REPO MODEL CHALLENGES SOLUTIONS PARENT RUN_ROOT EVALUATOR AUDITOR ANALYZER TASKS
"${PYTHON}" - <<'PY'
import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

root = Path(os.environ["RUN_ROOT"])
parent = Path(os.environ["PARENT"])
task_ids = os.environ["TASKS"].split(",")
receipt = {
    "schema": "nvarc-qwen2b-factorized-horizon-group30-extension-v1",
    "status": "preregistered_prediction_only",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "purpose": "independently tune the shorter factorized-ID stopping point after the sealed 64-step parent frontier",
    "task_ids": task_ids,
    "recipes": {
        "factorized_lora2e3_plr3e2_ps8_s32": {"steps": 32, "prompt_steps": 8},
        "factorized_lora2e3_plr3e2_ps8_s48": {"steps": 48, "prompt_steps": 8},
    },
    "fixed": {
        "mode": "factorized", "lora_learning_rate": 0.002,
        "prompt_learning_rate": 0.03, "task_group_size": 30,
        "physical_batch_size": 30, "train_views": 4, "decode_views": 128,
        "decode_batch_size": 64, "virtual_tokens": 4, "lora_r": 16,
        "lora_alpha": 16, "max_new_tokens": 256, "seed": 42,
    },
    "selection_policy": "maximize exact tasks, then macro best-attempt cell accuracy, then minimize TTT seconds",
    "parent_verification_sha256": digest(parent / "verification.json"),
    "parent_factorized_submission_sha256": digest(parent / "factorized_lora2e3_plr3e2_ps8_s64" / "submission.json"),
    "challenge_sha256": digest(os.environ["CHALLENGES"]),
    "model_config_sha256": digest(Path(os.environ["MODEL"]) / "config.json"),
    "evaluator_sha256": digest(os.environ["EVALUATOR"]),
    "auditor_sha256": digest(os.environ["AUDITOR"]),
    "analyzer_sha256": digest(os.environ["ANALYZER"]),
    "solutions_path_recorded_but_unread": os.environ["SOLUTIONS"],
    "solutions_not_opened_or_hashed": True,
}
target = root / "frontier_config.json"
if target.exists():
    old = json.loads(target.read_text())
    for value in (old, receipt):
        value.pop("created_utc", None)
    if old != receipt:
        raise SystemExit("existing preregistration drift")
else:
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    tmp.replace(target)
PY

run_arm() {
  local label=$1 steps=$2 output=${RUN_ROOT}/$1
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then
    echo "Skipping completed ${label}"
    return
  fi
  echo "Starting ${label} at $(date --iso-8601=seconds)"
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" \
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 30 \
      --views 128 --train-views 4 --virtual-tokens 4 --steps "${steps}" \
      --prompt-learning-rate 0.03 --lora-learning-rate 0.002 \
      --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 256 \
      --seed 42 --log-every 8 --mode factorized --prompt-steps 8
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" \
    --output "${output}/prediction_audit.json"
}

run_arm factorized_lora2e3_plr3e2_ps8_s32 32
run_arm factorized_lora2e3_plr3e2_ps8_s48 48
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
echo "Factorized horizon extension scored at $(date --iso-8601=seconds)"
