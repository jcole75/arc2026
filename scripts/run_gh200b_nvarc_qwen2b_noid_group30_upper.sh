#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
REPO=${ROOT}/repo
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
MODEL=${ROOT}/model/step17800-bfloat16
CHALLENGES=${ROOT}/eval_data/hard100_challenges.json
SOLUTIONS=${ROOT}/eval_data/hard100_solutions.json
PRIOR_GATE=${ROOT}/runs/long_continue_b128_s5000_all32/checkpoint1000_freshid_dev10_group10_s256_airv128_gh200b
RUN_ROOT=${ROOT}/runs/noid_horizon_group30_upper_s256_s512_s1024_airv128_gh200b
EVALUATOR=${REPO}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split_gh200_compat.py
BASE_EVALUATOR=${REPO}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
DEPENDENCY=${REPO}/nvarc_qwen_groupwise_task_id_lora_ttt.py
AUDITOR=${REPO}/audit_nvarc_qwen_prediction_only.py
SCHEDULE_AUDITOR=${REPO}/audit_nvarc_horizon_schedule_prefix.py
SCHEDULE_DEPENDENCY=${REPO}/audit_nvarc_noid_horizon_prefix.py
ANALYZER=${REPO}/analyze_nvarc_qwen2b_single_group_frontier.py
VERIFIER=${REPO}/verify_nvarc_qwen2b_noid_group30_upper_gh200b.py
RUNNER=${REPO}/run_gh200b_nvarc_qwen2b_noid_group30_upper.sh
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

while [[ ! -f "${PRIOR_GATE}/VERIFY_COMPLETE" ]]; do
  [[ ! -f "${PRIOR_GATE}/FAILED" ]]
  sleep 20
done
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; do sleep 10; done
mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
trap 'touch "${RUN_ROOT}/FAILED"' ERR
for path in "${MODEL}/config.json" "${CHALLENGES}" "${SOLUTIONS}" "${EVALUATOR}" "${BASE_EVALUATOR}" \
  "${DEPENDENCY}" "${AUDITOR}" "${SCHEDULE_AUDITOR}" "${SCHEDULE_DEPENDENCY}" "${ANALYZER}" "${VERIFIER}" "${RUNNER}"; do
  [[ -f "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done

export MODEL CHALLENGES SOLUTIONS RUN_ROOT EVALUATOR BASE_EVALUATOR DEPENDENCY AUDITOR SCHEDULE_AUDITOR SCHEDULE_DEPENDENCY ANALYZER VERIFIER RUNNER TASKS
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
x={'schema':'nvarc-qwen2b-noid-group30-upper-gh200b-v1','status':'preregistered_prediction_only','created_utc':datetime.now(timezone.utc).isoformat(),'task_ids':os.environ['TASKS'].split(','),'candidate_steps':[256,512,1024],'fixed':{'prompt_enabled':False,'lora_learning_rate':0.002,'task_group_size':30,'physical_batch_size':30,'training_views':4,'decode_views':128,'decode_batch_size':64,'virtual_tokens':1,'lora_r':16,'lora_alpha':16,'max_new_tokens':256,'seed':42},'selection_policy':'maximize exact tasks, then macro best-attempt cell accuracy, then minimize TTT seconds','challenge_sha256':digest(os.environ['CHALLENGES']),'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],'solutions_not_opened_or_hashed':True,'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','BASE_EVALUATOR','DEPENDENCY','AUDITOR','SCHEDULE_AUDITOR','SCHEDULE_DEPENDENCY','ANALYZER','VERIFIER','RUNNER')}}
p=Path(os.environ['RUN_ROOT'])/'preregistration.json'
if p.exists():
 old=json.load(open(p)); [v.pop('created_utc',None) for v in (old,x)]; assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

run_arm() {
  local steps=$1
  local label=no_id_lora2e3_s${steps}
  local output=${RUN_ROOT}/${label}
  if [[ -f "${output}/COMPLETE" && -f "${output}/prediction_audit.json" && ! -f "${output}/FAILED" ]]; then return; fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTHONPATH="${ROOT}/python-packages:${REPO}" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${output}" \
      --task-ids "${TASKS}" --task-group-size 30 --views 128 --train-views 4 --virtual-tokens 1 \
      --steps "${steps}" --prompt-learning-rate 0.03 --lora-learning-rate 0.002 --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 32 --mode factorized --disable-prompt --prompt-steps 0
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}

run_arm 256
run_arm 512
run_arm 1024
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${RUN_ROOT}/no_id_lora2e3_s256" --long-dir "${RUN_ROOT}/no_id_lora2e3_s512" --output "${RUN_ROOT}/schedule_s256_s512.json"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${RUN_ROOT}/no_id_lora2e3_s512" --long-dir "${RUN_ROOT}/no_id_lora2e3_s1024" --output "${RUN_ROOT}/schedule_s512_s1024.json"
touch "${RUN_ROOT}/SCHEDULE_AUDITS_COMPLETE"
env PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${ANALYZER}" \
  --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
env PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${VERIFIER}" \
  --root "${RUN_ROOT}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
