#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_upper_extension_v128_db64_r16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
PREFIX_AUDITOR=${REPO}/scripts/audit_nvarc_factorized_horizon_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_horizon_group30_upper_extension.py
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
[[ -f "${PARENT}/VERIFY_COMPLETE" ]]

export REPO MODEL CHALLENGES SOLUTIONS PARENT RUN_ROOT EVALUATOR AUDITOR PREFIX_AUDITOR ANALYZER VERIFIER TASKS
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
receipt = {
    "schema": "nvarc-qwen2b-factorized-horizon-group30-upper-extension-v1",
    "status": "preregistered_prediction_only",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "purpose": "bracket the factorized-ID stopping point at 1x/2x/4x the native full-support task-example exposure",
    "task_ids": os.environ["TASKS"].split(","),
    "recipes": {
        "factorized_lora2e3_plr3e2_ps128_s256": {"steps": 256, "prompt_steps": 128},
        "factorized_lora2e3_plr3e2_ps128_s512": {"steps": 512, "prompt_steps": 128},
        "factorized_lora2e3_plr3e2_ps128_s1024": {"steps": 1024, "prompt_steps": 128},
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
    "prefix_auditor_sha256": digest(os.environ["PREFIX_AUDITOR"]),
    "analyzer_sha256": digest(os.environ["ANALYZER"]),
    "verifier_sha256": digest(os.environ["VERIFIER"]),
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
      --seed 42 --log-every 16 --mode factorized --prompt-steps 128
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" \
    --output "${output}/prediction_audit.json"
}

run_arm factorized_lora2e3_plr3e2_ps128_s256 256
run_arm factorized_lora2e3_plr3e2_ps128_s512 512
run_arm factorized_lora2e3_plr3e2_ps128_s1024 1024
touch "${RUN_ROOT}/FRONTIER_COMPLETE"

S256=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps128_s256
S512=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps128_s512
S1024=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps128_s1024
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S256}" --long-dir "${S512}" \
  --output "${RUN_ROOT}/factorized_horizon_prefix_s256_s512.json"
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S512}" --long-dir "${S1024}" \
  --output "${RUN_ROOT}/factorized_horizon_prefix_s512_s1024.json"
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S256}" --long-dir "${S1024}" \
  --output "${RUN_ROOT}/factorized_horizon_prefix_s256_s1024.json"
touch "${RUN_ROOT}/PREFIX_AUDITS_COMPLETE"

"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --parent "${PARENT}" \
  --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
echo "Factorized upper-horizon extension verified at $(date --iso-8601=seconds)"
