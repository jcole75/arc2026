#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
RUNTIME=${REPO}/work/runtime/nvarc93k-kaggle2025-py311
PYTHON=${RUNTIME}/venv/bin/python
PTXAS=${RUNTIME}/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
NOTEBOOK=${REPO}/notebooks/nvarc-kaggle.ipynb
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
RUNNER=${REPO}/scripts/run_nvarc_notebook_local.py
AUDITOR=${REPO}/scripts/audit_nvarc_notebook_prediction_only.py
SCORER=${REPO}/scripts/score_nvarc_notebook_prediction.py
PILOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_pilot5_20260904
COMPARISON=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_pilot5_comparison_20260904
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_tasks6_30_20260904
TASKS=task_6,task_7,task_8,task_9,task_10,task_11,task_12,task_13,task_14,task_15,task_16,task_17,task_18,task_19,task_20,task_21,task_22,task_23,task_24,task_25,task_26,task_27,task_28,task_29,task_30

cd "${REPO}"
[[ -x "${PYTHON}" && -x "${PTXAS}" ]]
[[ -f "${MODEL}/model.safetensors" ]]
[[ -f "${PILOT}/COMPLETE" && -f "${COMPARISON}/COMPLETE" ]]
(cd "${PILOT}" && sha256sum -c --quiet SHA256SUMS)
mkdir -p "${RUN_ROOT}"

export REPO MODEL NOTEBOOK CHALLENGES SOLUTIONS RUNNER AUDITOR SCORER PILOT COMPARISON RUN_ROOT TASKS
"${PYTHON}" - <<'PY'
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

root = Path(os.environ["RUN_ROOT"])
task_ids = os.environ["TASKS"].split(",")
challenges = json.loads(Path(os.environ["CHALLENGES"]).read_text(encoding="utf-8"))
pilot_score_path = Path(os.environ["PILOT"]) / "score.json"
pilot_score = json.loads(pilot_score_path.read_text(encoding="utf-8"))
if pilot_score["score"]["exact_task_count"] != 5:
    raise SystemExit("native continuation gate no longer holds")
for task_id in task_ids:
    if len(challenges[task_id]["train"]) != 4 or len(challenges[task_id]["test"]) != 1:
        raise SystemExit(f"panel shape drift for {task_id}")
    if any("output" in query for query in challenges[task_id]["test"]):
        raise SystemExit(f"test output leaked into challenge {task_id}")
receipt = {
    "schema": "nvarc-qwen2b-native-full-support-airv128-tasks6-30-preregistration-v1",
    "status": "preregistered_prediction_only",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "purpose": "complete the native full-support holdout30 reference after the preregistered pilot expansion gate passed",
    "task_ids": task_ids,
    "development_selection_receipt": {
        "pilot_score_sha256": digest(pilot_score_path),
        "pilot_exact_task_count": 5,
        "pilot_task_count": 5,
        "comparison_sha256": digest(Path(os.environ["COMPARISON"]) / "comparison.json"),
    },
    "recipe": {
        "ttt_prompt_mode": "normal_full_support_leave_one_out",
        "inference_prompt_mode": "normal_full_support",
        "train_augmentations": 8,
        "decode_augmentations": 128,
        "ttt_batch_size": 1,
        "ttt_epochs": 1,
        "max_sequence_length": 3072,
        "load_in_4bit": True,
        "lora_r": 64,
        "lora_alpha": 64,
        "learning_rate": 2e-5,
        "attempts": 2,
    },
    "private_replay_contract": "run the same prediction path on unseen tasks without a solutions file; create and audit the submission before any optional host-side score",
    "solutions_path_recorded_but_unread_by_worker": os.environ["SOLUTIONS"],
    "challenge_sha256": digest(os.environ["CHALLENGES"]),
    "model_config_sha256": digest(Path(os.environ["MODEL"]) / "config.json"),
    "model_weights_sha256": digest(Path(os.environ["MODEL"]) / "model.safetensors"),
    "notebook_sha256": digest(os.environ["NOTEBOOK"]),
    "runner_sha256": digest(os.environ["RUNNER"]),
    "auditor_sha256": digest(os.environ["AUDITOR"]),
    "scorer_sha256": digest(os.environ["SCORER"]),
}
target = root / "preregistration.json"
if target.exists():
    old = json.loads(target.read_text(encoding="utf-8"))
    old.pop("created_utc", None)
    receipt.pop("created_utc", None)
    if old != receipt:
        raise SystemExit("existing preregistration drift")
else:
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)
PY

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 20
done

date -Is >"${RUN_ROOT}/STARTED"
nvidia-smi -q -x >"${RUN_ROOT}/GPU_BEFORE.xml"
monitor_pid=
cleanup_monitor() {
  if [[ -n "${monitor_pid}" ]]; then
    kill "${monitor_pid}" 2>/dev/null || true
    wait "${monitor_pid}" 2>/dev/null || true
  fi
}
trap cleanup_monitor EXIT
nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv,noheader,nounits -l 1 >"${RUN_ROOT}/gpu_samples.csv" &
monitor_pid=$!
set +e
env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
  CUDA_VISIBLE_DEVICES=0 \
  TRITON_PTXAS_PATH="${PTXAS}" \
  PYTHONDONTWRITEBYTECODE=1 \
  UNSLOTH_DISABLE_STATISTICS=1 \
  NVARC_MAX_SEQ_LENGTH=3072 \
  NVARC_TRAIN_AUGS=8 \
  NVARC_EVAL_AUGS=128 \
  NVARC_LOAD_IN_4BIT=1 \
  NVARC_LORA_R=64 \
  NVARC_LORA_ALPHA=64 \
  NVARC_LEARNING_RATE=2e-5 \
  NVARC_TTT_MODE=normal \
  NVARC_TTT_PROMPT_MODE=normal \
  NVARC_TTT_BATCH_SIZE=1 \
  NVARC_TTT_NUM_TRAIN_EPOCHS=1 \
  NVARC_INFERENCE_PROMPT_MODE=normal \
  timeout --signal=TERM --kill-after=60 28800 \
  "${PYTHON}" -u "${RUNNER}" \
    --notebook "${NOTEBOOK}" \
    --extract-dir "${RUN_ROOT}/extracted" \
    --data-path "${CHALLENGES}" \
    --no-score \
    --task-ids "${TASKS}" \
    --max-tasks 25 \
    --model-path "${MODEL}" \
    --output-dir "${RUN_ROOT}" \
    --end-seconds 27600 \
    >"${RUN_ROOT}/run.log" 2>&1
runner_rc=$?
set -e
cleanup_monitor
monitor_pid=
trap - EXIT
printf '%s\n' "${runner_rc}" >"${RUN_ROOT}/RUNNER_EXIT_CODE"
[[ "${runner_rc}" == 0 ]]

touch "${RUN_ROOT}/PREDICTION_COMPLETE"
"${PYTHON}" "${AUDITOR}" --run-dir "${RUN_ROOT}" --challenges "${CHALLENGES}" \
  --output "${RUN_ROOT}/prediction_audit.json"
touch "${RUN_ROOT}/PREDICTION_VERIFIED"
"${PYTHON}" "${SCORER}" --run-dir "${RUN_ROOT}" \
  --prediction-audit "${RUN_ROOT}/prediction_audit.json" --solutions "${SOLUTIONS}" \
  --output "${RUN_ROOT}/score.json"

nvidia-smi -q -x >"${RUN_ROOT}/GPU_AFTER.xml"
date -Is >"${RUN_ROOT}/COMPLETE"
manifest=$(mktemp /tmp/nvarc-qwen2b-full-support-tasks6-30-sha256.XXXXXX)
(
  cd "${RUN_ROOT}"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"${manifest}"
)
mv "${manifest}" "${RUN_ROOT}/SHA256SUMS"
(cd "${RUN_ROOT}" && sha256sum -c --quiet SHA256SUMS)
echo "Verified native full-support AIRV128 tasks6-30 complete at $(date -Is)"
