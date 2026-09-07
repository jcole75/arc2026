#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
REPO=${ROOT}/repo
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
MODEL=/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/hf_exports/qwen3_4b_nemo_fast_step93000_20260714_hf
CHALLENGES=${ROOT}/eval_data/hard100_challenges.json
BASE=${ROOT}/runs/qwen4b_step93000_taskid_dev10_group10_s64_airv128_gh200b
RUN_ROOT=${ROOT}/runs/qwen4b_step93000_taskid_dev10_horizon_noid128_id32_airv128_gh200b
MANIFEST=${BASE}/model_manifest.json
EVALUATOR=${REPO}/nvarc_qwen_generic_groupwise_task_id_ttt_gh200_compat.py
AUDITOR=${REPO}/audit_nvarc_qwen_prediction_only.py
MANIFEST_TOOL=${REPO}/model_artifact_manifest.py
TASKS=task_31,task_32,task_33,task_34,task_35,task_36,task_37,task_38,task_39,task_40

mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
trap 'touch "${RUN_ROOT}/FAILED"' ERR
"${PYTHON}" "${MANIFEST_TOOL}" --root "${MODEL}" --output "${MANIFEST}" --verify

export MODEL CHALLENGES RUN_ROOT MANIFEST EVALUATOR AUDITOR MANIFEST_TOOL TASKS
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()
x={'schema':'nvarc-qwen4b-taskid-horizon-followup-v1','status':'preregistered_prediction_only','created_utc':datetime.now(timezone.utc).isoformat(),'panel_role':'previously opened tasks31-40 development panel; holdout30 unused','task_ids':os.environ['TASKS'].split(','),'arms':['no_id_s128','fresh_factorized_ps8_s32'],'fixed':{'training_views':4,'decode_views':128,'decode_batch_size':32,'task_group_size':10,'virtual_tokens':1,'lora_learning_rate':0.0006666666666666666,'prompt_learning_rate':0.01,'prompt_steps_id':8,'seed':42},'model_manifest_sha256':digest(os.environ['MANIFEST']),'challenge_sha256':digest(os.environ['CHALLENGES']),'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','AUDITOR','MANIFEST_TOOL')}}
p=Path(os.environ['RUN_ROOT'])/'preregistration.json'
if p.exists():
 old=json.load(open(p)); old.pop('created_utc',None); x.pop('created_utc',None); assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; do sleep 30; done
run_arm() {
  local name=$1 steps=$2 mode=$3 output=${RUN_ROOT}/$1
  if [[ -f ${output}/COMPLETE && -f ${output}/prediction_audit.json ]]; then return; fi
  local command=("${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 10 --mode factorized --views 128 --train-views 4 --virtual-tokens 1 --steps "${steps}" --prompt-steps 8 --prompt-learning-rate 0.01 --lora-learning-rate 0.0006666666666666666 --lora-r 16 --lora-alpha 16 --decode-batch-size 32 --max-new-tokens 256 --seed 42 --log-every 8)
  if [[ ${mode} == no-id ]]; then command+=(--disable-prompt --prompt-steps 0); fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTHONPATH="${ROOT}/python-packages:${REPO}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false "${command[@]}"
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}
run_arm no_id_s128 128 no-id
run_arm fresh_factorized_ps8_s32 32 id
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
