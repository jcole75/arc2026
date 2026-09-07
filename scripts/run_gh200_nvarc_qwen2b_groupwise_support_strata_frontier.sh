#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 VERIFIED_HORIZON_RECEIPT RUN_TAG" >&2
  exit 2
fi

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
REPO=${ROOT}/repo
LONG_ROOT=${ROOT}/runs/long_continue_b128_s5000_all32
CHALLENGES=${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/eval_holdout30/arc-agi-2_evaluation_holdout30_challenges.json
SOLUTIONS=${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/eval_holdout30/arc-agi-2_evaluation_holdout30_solutions.json
MODEL_ORIGINAL=${ROOT}/model/step17800-bfloat16
MODEL_NO_ID=${LONG_ROOT}/train/none/final_model
MODEL_FACTORIZED=${LONG_ROOT}/train/factorized/final_model
PROJECTION=${LONG_ROOT}/train/factorized/conditioning_projection.pt
LONG_VERIFICATION=${LONG_ROOT}/verification/final_verification.json
EVALUATOR=${REPO}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split_gh200_compat.py
PROJECTED_EVALUATOR=${REPO}/nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split_gh200_compat.py
AUDITOR=${REPO}/audit_nvarc_qwen_prediction_only.py
MERGER=${REPO}/merge_audit_nvarc_groupwise_support_strata.py
ANALYZER=${REPO}/analyze_nvarc_groupwise_support_strata_frontier.py
VERIFIER=${REPO}/verify_nvarc_groupwise_support_strata_frontier.py
SELECTION=$1
RUN_TAG=$2
RUN_ROOT=${LONG_ROOT}/groupwise_support_strata_${RUN_TAG}_airv128
STRATA_JSON=${RUN_ROOT}/support_strata.json
BASE_PROMPT_LR=0.001
BASE_LORA_LR=0.00006666666666666667

for path in "${SELECTION}" "${CHALLENGES}" "${MODEL_ORIGINAL}/config.json" \
  "${MODEL_NO_ID}/config.json" "${MODEL_FACTORIZED}/config.json" "${PROJECTION}" \
  "${MODEL_ORIGINAL}/SHA256_MANIFEST.json" "${MODEL_NO_ID}/SHA256_MANIFEST.json" \
  "${MODEL_FACTORIZED}/SHA256_MANIFEST.json" \
  "${LONG_VERIFICATION}" \
  "${EVALUATOR}" "${PROJECTED_EVALUATOR}" "${AUDITOR}" "${MERGER}" "${ANALYZER}" \
  "${VERIFIER}"; do
  [[ -f "${path}" ]] || { echo "missing required input: ${path}" >&2; exit 1; }
done
[[ -f "${LONG_ROOT}/verification/VERIFY_COMPLETE" ]]
read -r NO_ID_STEPS NO_ID_LORA_LR ID_STEPS ID_PROMPT_STEPS ID_LORA_LR ID_PROMPT_LR < <(
  "${PYTHON}" -c '
import json,sys
x=json.load(open(sys.argv[1]))
assert x["status"] == "verified"
no_id=x["no_id"]; fresh=x["fresh_id"]
ns=int(no_id["steps"]); ids=int(fresh["steps"]); prompt=int(fresh["prompt_steps"])
assert ns in (32,48,64,80,96,128,256,512,1024,2048,4096)
assert ids in (64,80,96,128,256) and 0 < prompt <= ids
print(ns,float(no_id["lora_learning_rate"]),ids,prompt,float(fresh["lora_learning_rate"]),float(fresh["prompt_learning_rate"]))
' "${SELECTION}"
)

mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
export ROOT RUN_ROOT CHALLENGES SELECTION EVALUATOR PROJECTED_EVALUATOR AUDITOR MERGER ANALYZER VERIFIER
export MODEL_ORIGINAL MODEL_NO_ID MODEL_FACTORIZED PROJECTION
export NO_ID_STEPS NO_ID_LORA_LR ID_STEPS ID_PROMPT_STEPS ID_LORA_LR ID_PROMPT_LR
export LONG_VERIFICATION
export BASE_PROMPT_LR BASE_LORA_LR STRATA_JSON
export SOLUTIONS_PATH_RECORDED=${SOLUTIONS}
export -n SOLUTIONS

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def verify_model(root):
    root=Path(root).resolve(); manifest=root/"SHA256_MANIFEST.json"
    entries=json.load(open(manifest)); assert entries
    seen=set()
    for entry in entries:
        rel=entry["path"]; assert rel not in seen; seen.add(rel)
        artifact=(root/rel).resolve(); assert artifact.is_relative_to(root)
        assert artifact.is_file() and artifact.stat().st_size == int(entry["bytes"])
        assert digest(artifact) == entry["sha256"]

for key in ("MODEL_ORIGINAL","MODEL_NO_ID","MODEL_FACTORIZED"):
    verify_model(os.environ[key])

challenges=json.load(open(os.environ["CHALLENGES"]))
strata={}
for task_id,task in sorted(challenges.items()):
    assert all("output" not in query for query in task["test"])
    strata.setdefault(str(len(task["train"])),[]).append(task_id)
Path(os.environ["STRATA_JSON"]).write_text(json.dumps(strata,indent=2,sort_keys=True)+"\n")
receipt={
    "schema":"nvarc-qwen2b-groupwise-support-strata-preregistration-v1",
    "status":"preregistered_prediction_only",
    "created_utc":datetime.now(timezone.utc).isoformat(),
    "recipes":{
        "original_no_id":{},
        "continued_no_id":{},
        "continued_factorized_model_no_id":{},
        "continued_factorized_fresh_projected_ids":{},
    },
    "independent_horizons":{
        "no_id":{"steps":int(os.environ["NO_ID_STEPS"]),"lora_learning_rate_group30":float(os.environ["NO_ID_LORA_LR"])},
        "fresh_id":{"steps":int(os.environ["ID_STEPS"]),"prompt_steps":int(os.environ["ID_PROMPT_STEPS"]),"lora_learning_rate_group30":float(os.environ["ID_LORA_LR"]),"prompt_learning_rate_group30":float(os.environ["ID_PROMPT_LR"])},
    },
    "views":128,
    "training_views":4,
    "decode_batch_size":64,
    "learning_rate_contract":"per-stratum LR equals the independently selected group30 LR times visible task count divided by 30",
    "support_strata":strata,
    "challenges_path":os.environ["CHALLENGES"],
    "grouping_uses":"visible len(task.train) only",
    "solutions_path_recorded_but_unread":os.environ["SOLUTIONS_PATH_RECORDED"],
    "solutions_not_opened_or_hashed":True,
    "selection_sha256":digest(os.environ["SELECTION"]),
    "selection_path":os.environ["SELECTION"],
    "verified_long_run_sha256":digest(os.environ["LONG_VERIFICATION"]),
    "verified_long_run_path":os.environ["LONG_VERIFICATION"],
    "challenge_sha256":digest(os.environ["CHALLENGES"]),
    "projection_sha256":digest(os.environ["PROJECTION"]),
    "projection_path":os.environ["PROJECTION"],
    "inputs":{
        key:{"path":os.environ[key],"sha256":digest(os.environ[key])}
        for key in ("EVALUATOR","PROJECTED_EVALUATOR","AUDITOR","MERGER","ANALYZER","VERIFIER")
    },
    "models":{
        key:{
            "path":os.environ[key],
            "config_sha256":digest(Path(os.environ[key])/"config.json"),
            "manifest_path":str(Path(os.environ[key])/"SHA256_MANIFEST.json"),
            "manifest_sha256":digest(Path(os.environ[key])/"SHA256_MANIFEST.json"),
        }
        for key in ("MODEL_ORIGINAL","MODEL_NO_ID","MODEL_FACTORIZED")
    },
    "private_test_contract":"challenge-only support-count grouping; fresh zero low-rank IDs; projection-only reuse",
}
target=Path(os.environ["RUN_ROOT"])/"frontier_config.json"
if target.exists():
    old=json.load(open(target))
    for x in (old,receipt): x.pop("created_utc",None)
    assert old == receipt, "existing preregistration drift"
else:
    tmp=target.with_suffix(".json.tmp"); tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n"); tmp.replace(target)
PY

scaled_lr() {
  "${PYTHON}" -c 'import sys; print(format(float(sys.argv[1])*int(sys.argv[2])/30, ".17g"))' "$1" "$2"
}

run_strata() {
  local arm=$1 model=$2 projected=$3 arm_root=${RUN_ROOT}/$1/strata
  while read -r support_count task_csv group_size; do
    local output=${arm_root}/support_${support_count}
    if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then
      continue
    fi
    local prompt_lr lora_lr steps prompt_steps
    if [[ ${projected} == yes ]]; then
      steps=${ID_STEPS}; prompt_steps=${ID_PROMPT_STEPS}
      prompt_lr=$(scaled_lr "${ID_PROMPT_LR}" "${group_size}")
      lora_lr=$(scaled_lr "${ID_LORA_LR}" "${group_size}")
    else
      steps=${NO_ID_STEPS}; prompt_steps=0
      prompt_lr=0
      lora_lr=$(scaled_lr "${NO_ID_LORA_LR}" "${group_size}")
    fi
    local command=("${PYTHON}")
    if [[ ${projected} == yes ]]; then
      command+=("${PROJECTED_EVALUATOR}" --conditioning-checkpoint "${PROJECTION}")
    else
      command+=("${EVALUATOR}")
    fi
    command+=(
      --model "${model}" --challenges "${CHALLENGES}" --run-dir "${output}"
      --task-ids "${task_csv}" --task-group-size "${group_size}" --mode factorized
      --views 128 --train-views 4 --virtual-tokens 1 --steps "${steps}"
      --prompt-learning-rate "${prompt_lr}" --lora-learning-rate "${lora_lr}"
      --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 920
      --seed 42 --log-every 32 --prompt-steps "${prompt_steps}"
    )
    if [[ ${projected} == disabled ]]; then
      command+=(--disable-prompt)
    fi
    env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
      "${command[@]}"
    "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" \
      --output "${output}/prediction_audit.json"
  done < <("${PYTHON}" -c '
import json,sys
for count,tasks in sorted(json.load(open(sys.argv[1])).items(),key=lambda x:int(x[0])):
 print(count,",".join(tasks),len(tasks))
' "${STRATA_JSON}")
  "${PYTHON}" "${MERGER}" --run-root "${arm_root}" --challenges "${CHALLENGES}" \
    --output-dir "${RUN_ROOT}/${arm}"
}

run_strata original_no_id "${MODEL_ORIGINAL}" disabled
run_strata continued_no_id "${MODEL_NO_ID}" disabled
run_strata continued_factorized_model_no_id "${MODEL_FACTORIZED}" disabled
run_strata continued_factorized_fresh_projected_ids "${MODEL_FACTORIZED}" yes

touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
touch "${RUN_ROOT}/ANALYSIS_COMPLETE"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}" \
  --output "${RUN_ROOT}/verification/final_verification.json"
touch "${RUN_ROOT}/verification/VERIFY_COMPLETE"
echo "Grouped support-strata frontier complete at $(date --iso-8601=seconds)"
