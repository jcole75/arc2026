#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
REPO=${ROOT}/repo
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
MODEL=${ROOT}/model/step17800-bfloat16
CHALLENGES=${ROOT}/eval_data/hard100_challenges.json
SOLUTIONS=${ROOT}/eval_data/hard100_solutions.json
UPPER=${ROOT}/runs/noid_horizon_group30_upper_s256_s512_s1024_airv128_gh200b
RUN_ROOT=${ROOT}/runs/noid_horizon_group30_adaptive_s2048_s4096_airv128_gh200b
EVALUATOR=${REPO}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split_gh200_compat.py
AUDITOR=${REPO}/audit_nvarc_qwen_prediction_only.py
SCHEDULE_AUDITOR=${REPO}/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/analyze_nvarc_qwen2b_single_group_frontier.py
VERIFIER=${REPO}/verify_nvarc_qwen2b_noid_group30_adaptive_gh200b.py
RUNNER=${REPO}/run_gh200b_nvarc_qwen2b_noid_group30_adaptive.sh
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

while [[ ! -f "${UPPER}/VERIFY_COMPLETE" ]]; do
  [[ ! -f "${UPPER}/FAILED" ]]
  sleep 30
done
extend=$("${PYTHON}" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["endpoint_extension_required"]).lower())' "${UPPER}/verification.json")
if [[ ${extend} != true ]]; then
  mkdir -p "${RUN_ROOT}"
  touch "${RUN_ROOT}/EXTENSION_NOT_REQUIRED"
  exit 0
fi
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; do sleep 10; done
mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
trap 'touch "${RUN_ROOT}/FAILED"' ERR
export MODEL CHALLENGES SOLUTIONS UPPER RUN_ROOT EVALUATOR AUDITOR SCHEDULE_AUDITOR ANALYZER VERIFIER RUNNER TASKS
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
x={'schema':'nvarc-qwen2b-noid-group30-adaptive-gh200b-v1','status':'preregistered_prediction_only','created_utc':datetime.now(timezone.utc).isoformat(),'task_ids':os.environ['TASKS'].split(','),'candidate_steps':[2048,4096],'decision_rule':'run 2048 after verified 1024 endpoint improvement; run 4096 iff 2048 improves lexicographically by exact tasks then macro cell accuracy','fixed':{'prompt_enabled':False,'lora_learning_rate':0.002,'task_group_size':30,'physical_batch_size':30,'training_views':4,'decode_views':128,'decode_batch_size':64,'virtual_tokens':1,'lora_r':16,'lora_alpha':16,'max_new_tokens':256,'seed':42},'upper_verification_sha256':digest(Path(os.environ['UPPER'])/'verification.json'),'challenge_sha256':digest(os.environ['CHALLENGES']),'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],'solutions_not_opened_or_hashed_during_prediction':True,'inputs':{k:{'path':os.environ[k],'sha256':digest(os.environ[k])} for k in ('EVALUATOR','AUDITOR','SCHEDULE_AUDITOR','ANALYZER','VERIFIER','RUNNER')}}
p=Path(os.environ['RUN_ROOT'])/'preregistration.json'
if p.exists():
 old=json.load(open(p)); [v.pop('created_utc',None) for v in (old,x)]; assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

run_arm() {
  local steps=$1 label=no_id_lora2e3_s$1 output=${RUN_ROOT}/no_id_lora2e3_s$1
  if [[ -f "${output}/COMPLETE" && -f "${output}/prediction_audit.json" && ! -f "${output}/FAILED" ]]; then return; fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTHONPATH="${ROOT}/python-packages:${REPO}" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${output}" \
      --task-ids "${TASKS}" --task-group-size 30 --views 128 --train-views 4 --virtual-tokens 1 \
      --steps "${steps}" --prompt-learning-rate 0.03 --lora-learning-rate 0.002 --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 64 --mode factorized --disable-prompt --prompt-steps 0
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}

run_arm 2048
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${UPPER}/no_id_lora2e3_s1024" --long-dir "${RUN_ROOT}/no_id_lora2e3_s2048" --output "${RUN_ROOT}/schedule_s1024_s2048.json"
PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
cp "${RUN_ROOT}/analysis.json" "${RUN_ROOT}/analysis_after_2048.json"
export RUN_ROOT UPPER
"${PYTHON}" - <<'PY'
import hashlib,json,os
from pathlib import Path
root,upper=Path(os.environ['RUN_ROOT']),Path(os.environ['UPPER'])
candidate=json.load(open(root/'analysis_after_2048.json'))['records'][0]['score']; previous=json.load(open(upper/'verification.json'))['scores']['no_id_lora2e3_s1024']
quality=lambda x:(int(x['exact_task_count']),float(x['macro_best_attempt_cell_accuracy']))
x={'schema':'nvarc-qwen2b-noid-adaptive-decision-v1','status':'verified_development_decision','previous_score':previous,'candidate_score':candidate,'extend':quality(candidate)>quality(previous),'analysis_sha256':hashlib.sha256((root/'analysis_after_2048.json').read_bytes()).hexdigest()}
p=root/'decision_after_2048.json'; t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY
run4096=$("${PYTHON}" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["extend"]).lower())' "${RUN_ROOT}/decision_after_2048.json")
if [[ ${run4096} == true ]]; then
  rm -f "${RUN_ROOT}/FRONTIER_COMPLETE"
  run_arm 4096
  touch "${RUN_ROOT}/FRONTIER_COMPLETE"
  "${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${RUN_ROOT}/no_id_lora2e3_s2048" --long-dir "${RUN_ROOT}/no_id_lora2e3_s4096" --output "${RUN_ROOT}/schedule_s2048_s4096.json"
  PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
fi
touch "${RUN_ROOT}/ADAPTIVE_COMPLETE"
PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --upper-root "${UPPER}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
