#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
UPPER=${BASE}/factorized_horizon_group30_upper_extension_v128_db64_r16
RUN_ROOT=${BASE}/factorized_horizon_group30_adaptive_extension_v128_db64_r16
POLICY=${REPO}/docs/experiments/nvarc_qwen2b_groupwise_adaptive_horizon_policy_20260904.json
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
PREFIX_AUDITOR=${REPO}/scripts/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_horizon_group30_adaptive_extension.py
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

cd "${REPO}"
[[ -f "${UPPER}/VERIFY_COMPLETE" && -f "${UPPER}/HORIZON_EXTENSION_REQUIRED" ]]
mkdir -p "${RUN_ROOT}"

export REPO MODEL CHALLENGES SOLUTIONS UPPER RUN_ROOT POLICY EVALUATOR AUDITOR PREFIX_AUDITOR ANALYZER VERIFIER TASKS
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

root, upper = Path(os.environ["RUN_ROOT"]), Path(os.environ["UPPER"])
receipt = {
    "schema": "nvarc-qwen2b-factorized-horizon-group30-adaptive-extension-v1",
    "status": "preregistered_prediction_only",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "task_ids": os.environ["TASKS"].split(","),
    "candidate_horizons": [2048, 4096],
    "fixed": {"mode": "factorized", "lora_learning_rate": 0.002, "prompt_learning_rate": 0.03, "prompt_steps": 128, "task_group_size": 30, "train_views": 4, "decode_views": 128, "decode_batch_size": 64, "virtual_tokens": 4, "lora_r": 16, "lora_alpha": 16, "seed": 42},
    "decision_rule": "run 2048 after the preregistered 1024 trigger; run 4096 iff 2048 is lexicographically better than 1024 by exact tasks then macro cell accuracy",
    "policy_sha256": digest(os.environ["POLICY"]),
    "upper_selection_sha256": digest(upper / "horizon_selection.json"),
    "upper_verification_sha256": digest(upper / "verification.json"),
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
path = root / "frontier_config.json"
if path.exists():
    old = json.loads(path.read_text())
    for value in (old, receipt): value.pop("created_utc", None)
    if old != receipt: raise SystemExit("existing preregistration drift")
else:
    tmp = path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n"); tmp.replace(path)
PY

run_arm() {
  local label=$1 steps=$2 output=${RUN_ROOT}/$1
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then echo "Skipping completed ${label}"; return; fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" \
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 30 \
      --views 128 --train-views 4 --virtual-tokens 4 --steps "${steps}" \
      --prompt-learning-rate 0.03 --lora-learning-rate 0.002 --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 64 \
      --mode factorized --prompt-steps 128
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}

S1024=${UPPER}/factorized_lora2e3_plr3e2_ps128_s1024
S2048=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps128_s2048
S4096=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps128_s4096
run_arm factorized_lora2e3_plr3e2_ps128_s2048 2048
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S1024}" --long-dir "${S2048}" --prompt-enabled --output "${RUN_ROOT}/factorized_horizon_prefix_s1024_s2048.json"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
cp "${RUN_ROOT}/analysis.json" "${RUN_ROOT}/analysis_after_2048.json"

export RUN_ROOT UPPER
"${PYTHON}" - <<'PY'
import hashlib, json, os
from pathlib import Path
root, upper = Path(os.environ["RUN_ROOT"]), Path(os.environ["UPPER"])
analysis = json.loads((root / "analysis_after_2048.json").read_text())
candidate = analysis["records"][0]["score"]
previous = json.loads((upper / "verification.json").read_text())["scores"]["factorized_lora2e3_plr3e2_ps128_s1024"]
quality = lambda score: (int(score["exact_task_count"]), float(score["macro_best_attempt_cell_accuracy"]))
h = hashlib.sha256((root / "analysis_after_2048.json").read_bytes()).hexdigest()
receipt = {"schema": "nvarc-qwen2b-adaptive-horizon-decision-v1", "status": "verified_adaptive_decision", "previous_steps": 1024, "candidate_steps": 2048, "previous_score": previous, "candidate_score": candidate, "extend": quality(candidate) > quality(previous), "analysis_sha256": h}
path = root / "decision_after_2048.json"; tmp = path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n"); tmp.replace(path)
PY

extend=$("${PYTHON}" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["extend"]).lower())' "${RUN_ROOT}/decision_after_2048.json")
if [[ ${extend} == true ]]; then
  rm -f "${RUN_ROOT}/FRONTIER_COMPLETE"
  run_arm factorized_lora2e3_plr3e2_ps128_s4096 4096
  touch "${RUN_ROOT}/FRONTIER_COMPLETE"
  "${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S2048}" --long-dir "${S4096}" --prompt-enabled --output "${RUN_ROOT}/factorized_horizon_prefix_s2048_s4096.json"
  "${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
fi
touch "${RUN_ROOT}/ADAPTIVE_COMPLETE"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --upper-root "${UPPER}" --policy "${POLICY}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
