#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
REPO=${ROOT}/repo
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
MODEL=/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/hf_exports/qwen3_4b_nemo_fast_step93000_20260714_hf
CHALLENGES=${ROOT}/eval_data/hard100_challenges.json
RUN_ROOT=${ROOT}/runs/qwen4b_step93000_taskid_dev10_group10_s64_airv128_gh200b
MANIFEST=${RUN_ROOT}/model_manifest.json
EVALUATOR=${REPO}/nvarc_qwen_generic_groupwise_task_id_ttt_gh200_compat.py
BASE_EVALUATOR=${REPO}/nvarc_qwen_generic_groupwise_task_id_ttt.py
DEPENDENCY=${REPO}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/audit_nvarc_qwen_prediction_only.py
MANIFEST_TOOL=${REPO}/model_artifact_manifest.py
RUNNER=${REPO}/run_gh200b_nvarc_qwen4b_taskid_dev10_pilot.sh
TASKS=task_31,task_32,task_33,task_34,task_35,task_36,task_37,task_38,task_39,task_40

mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
trap 'touch "${RUN_ROOT}/FAILED"' ERR

for path in "${MODEL}/config.json" "${CHALLENGES}" "${EVALUATOR}" \
  "${BASE_EVALUATOR}" "${DEPENDENCY}" "${AUDITOR}" "${MANIFEST_TOOL}" "${RUNNER}"; do
  [[ -f "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done

if [[ ! -f "${MANIFEST}" ]]; then
  "${PYTHON}" "${MANIFEST_TOOL}" --root "${MODEL}" --output "${MANIFEST}"
fi
"${PYTHON}" "${MANIFEST_TOOL}" --root "${MODEL}" --output "${MANIFEST}" --verify

export MODEL CHALLENGES RUN_ROOT MANIFEST EVALUATOR BASE_EVALUATOR DEPENDENCY AUDITOR MANIFEST_TOOL RUNNER TASKS
"${PYTHON}" - <<'PY'
import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

challenges=json.load(open(os.environ['CHALLENGES']))
tasks=os.environ['TASKS'].split(',')
assert all(len(challenges[t]['train']) == 4 for t in tasks)
assert all(len(challenges[t]['test']) == 1 and set(challenges[t]['test'][0]) == {'input'} for t in tasks)
receipt={
  'schema':'nvarc-qwen4b-taskid-dev10-pilot-v1',
  'status':'preregistered_prediction_only',
  'created_utc':datetime.now(timezone.utc).isoformat(),
  'panel_role':'previously opened tasks31-40 development panel; excluded holdout30 unused',
  'task_ids':tasks,
  'arms':['no_id_s64','fresh_factorized_ps8_s64'],
  'fixed':{'steps':64,'prompt_steps_id':8,'task_group_size':10,'physical_batch_size':10,'training_views':4,'decode_views':128,'decode_batch_size':32,'virtual_tokens':1,'lora_learning_rate':0.0006666666666666666,'prompt_learning_rate':0.01,'lora_r':16,'lora_alpha':16,'max_new_tokens':256,'seed':42},
  'model_path':os.environ['MODEL'],
  'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),
  'model_manifest_path':os.environ['MANIFEST'],
  'model_manifest_sha256':digest(os.environ['MANIFEST']),
  'challenge_path':os.environ['CHALLENGES'],
  'challenge_sha256':digest(os.environ['CHALLENGES']),
  'fresh_id_contract':'fresh zero task and task/view rows; augmentation identity is separate from task identity',
  'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','BASE_EVALUATOR','DEPENDENCY','AUDITOR','MANIFEST_TOOL','RUNNER')},
}
p=Path(os.environ['RUN_ROOT'])/'preregistration.json'
if p.exists():
    old=json.load(open(p)); old.pop('created_utc',None); receipt.pop('created_utc',None); assert old == receipt
else:
    tmp=p.with_suffix('.json.tmp'); tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n'); tmp.replace(p)
PY

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; do sleep 30; done

run_arm() {
  local name=$1 id_mode=$2 output=${RUN_ROOT}/$1
  if [[ -f "${output}/COMPLETE" && -f "${output}/prediction_audit.json" ]]; then return; fi
  local command=("${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" \
    --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 10 --mode factorized \
    --views 128 --train-views 4 --virtual-tokens 1 --steps 64 --prompt-steps 8 \
    --prompt-learning-rate 0.01 --lora-learning-rate 0.0006666666666666666 \
    --lora-r 16 --lora-alpha 16 --decode-batch-size 32 --max-new-tokens 256 --seed 42 --log-every 8)
  if [[ "${id_mode}" == no-id ]]; then command+=(--disable-prompt --prompt-steps 0); fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTHONPATH="${ROOT}/python-packages:${REPO}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false "${command[@]}"
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" \
    --output "${output}/prediction_audit.json"
}

run_arm no_id_s64 no-id
run_arm fresh_factorized_ps8_s64 id
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
echo "Qwen4B task-ID dev10 predictions frozen at $(date --iso-8601=seconds)"
