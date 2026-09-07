#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
REFINED=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_group30_refined_horizon_s80_s96_s128_v128_db64_r16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_group30_adaptive_horizon_s160_s192_s256_ps8_v128_db64_r16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
SCHEDULE_AUDITOR=${REPO}/scripts/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_single_group_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_group30_adaptive_horizon.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_factorized_group30_adaptive_horizon.sh
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

while [[ ! -f "${REFINED}/VERIFY_COMPLETE" ]]; do
  [[ ! -f "${REFINED}/FAILED" ]]
  sleep 30
done
selected=$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_arm"])' "${REFINED}/verification.json")
if [[ ${selected} != factorized_lora2e3_plr3e2_ps8_s128 ]]; then
  mkdir -p "${RUN_ROOT}"
  touch "${RUN_ROOT}/EXTENSION_NOT_REQUIRED"
  exit 0
fi
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; do sleep 10; done
mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
trap 'touch "${RUN_ROOT}/FAILED"' ERR
export MODEL CHALLENGES SOLUTIONS REFINED RUN_ROOT EVALUATOR AUDITOR SCHEDULE_AUDITOR ANALYZER VERIFIER RUNNER TASKS
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
x={'schema':'nvarc-qwen2b-factorized-group30-adaptive-horizon-v1','status':'preregistered_prediction_only','created_utc':datetime.now(timezone.utc).isoformat(),'purpose':'bracket a winning 128-update endpoint without increasing the eight-step ID horizon','task_ids':os.environ['TASKS'].split(','),'candidate_steps':[160,192,256],'fixed':{'mode':'factorized','lora_learning_rate':0.002,'prompt_learning_rate':0.03,'prompt_steps':8,'task_group_size':30,'physical_batch_size':30,'training_views':4,'decode_views':128,'decode_batch_size':64,'virtual_tokens':4,'lora_r':16,'lora_alpha':16,'max_new_tokens':256,'seed':42},'selection_policy':'maximum exact tasks, maximum macro cell accuracy, minimum TTT seconds, minimum updates','refined_verification_path':str(Path(os.environ['REFINED'])/'verification.json'),'refined_verification_sha256':digest(Path(os.environ['REFINED'])/'verification.json'),'challenge_sha256':digest(os.environ['CHALLENGES']),'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],'solutions_not_opened_or_hashed':True,'inputs':{k:{'path':os.environ[k],'sha256':digest(os.environ[k])} for k in ('EVALUATOR','AUDITOR','SCHEDULE_AUDITOR','ANALYZER','VERIFIER','RUNNER')}}
p=Path(os.environ['RUN_ROOT'])/'preregistration.json'
if p.exists():
 old=json.load(open(p)); [v.pop('created_utc',None) for v in (old,x)]; assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

run_arm() {
  local steps=$1 output=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s$1
  if [[ -f "${output}/COMPLETE" && -f "${output}/prediction_audit.json" && ! -f "${output}/FAILED" ]]; then return; fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${output}" \
      --task-ids "${TASKS}" --task-group-size 30 --views 128 --train-views 4 --virtual-tokens 4 \
      --steps "${steps}" --prompt-learning-rate 0.03 --lora-learning-rate 0.002 --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 16 --mode factorized --prompt-steps 8
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}

run_arm 160
run_arm 192
run_arm 256
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${REFINED}/factorized_lora2e3_plr3e2_ps8_s128" --long-dir "${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s160" --prompt-enabled --output "${RUN_ROOT}/schedule_s128_s160.json"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s160" --long-dir "${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s192" --prompt-enabled --output "${RUN_ROOT}/schedule_s160_s192.json"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s192" --long-dir "${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s256" --prompt-enabled --output "${RUN_ROOT}/schedule_s192_s256.json"
touch "${RUN_ROOT}/SCHEDULE_AUDITS_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
