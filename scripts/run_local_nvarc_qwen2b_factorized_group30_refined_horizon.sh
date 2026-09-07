#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_group30_refined_horizon_s80_s96_s128_v128_db64_r16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
SCHEDULE_AUDITOR=${REPO}/scripts/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_single_group_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_group30_refined_horizon.py
RUNNER=${REPO}/scripts/run_local_nvarc_qwen2b_factorized_group30_refined_horizon.sh
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

mkdir -p "${RUN_ROOT}"
trap 'touch "${RUN_ROOT}/FAILED"' ERR
[[ -f "${PARENT}/VERIFY_COMPLETE" ]]
[[ -f "${PARENT}/factorized_lora2e3_plr3e2_ps8_s64/COMPLETE" ]]

export REPO MODEL CHALLENGES SOLUTIONS PARENT RUN_ROOT EVALUATOR AUDITOR SCHEDULE_AUDITOR ANALYZER VERIFIER RUNNER TASKS
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
parent=Path(os.environ['PARENT']); root=Path(os.environ['RUN_ROOT'])
x={'schema':'nvarc-qwen2b-factorized-group30-refined-horizon-v1','status':'preregistered_prediction_only','created_utc':datetime.now(timezone.utc).isoformat(),'purpose':'bracket the factorized ID total-update optimum immediately above the verified 64-update arm','task_ids':os.environ['TASKS'].split(','),'baseline_arm':'factorized_lora2e3_plr3e2_ps8_s64','candidate_steps':[80,96,128],'fixed':{'mode':'factorized','lora_learning_rate':0.002,'prompt_learning_rate':0.03,'prompt_steps':8,'task_group_size':30,'physical_batch_size':30,'training_views':4,'decode_views':128,'decode_batch_size':64,'virtual_tokens':4,'lora_r':16,'lora_alpha':16,'max_new_tokens':256,'seed':42},'selection_policy':'maximize exact tasks, then macro best-attempt cell accuracy, then minimize TTT seconds','challenge_sha256':digest(os.environ['CHALLENGES']),'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),'parent_verification_sha256':digest(parent/'verification.json'),'parent_baseline_submission_sha256':digest(parent/'factorized_lora2e3_plr3e2_ps8_s64'/'submission.json'),'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],'solutions_not_opened_or_hashed':True,'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','AUDITOR','SCHEDULE_AUDITOR','ANALYZER','VERIFIER','RUNNER')}}
p=root/'preregistration.json'
if p.exists():
 old=json.load(open(p)); [v.pop('created_utc',None) for v in (old,x)]; assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

run_arm() {
  local steps=$1
  local label=factorized_lora2e3_plr3e2_ps8_s${steps}
  local output=${RUN_ROOT}/${label}
  if [[ -f "${output}/COMPLETE" && -f "${output}/prediction_audit.json" && ! -f "${output}/FAILED" ]]; then return; fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${output}" \
      --task-ids "${TASKS}" --task-group-size 30 --views 128 --train-views 4 --virtual-tokens 4 \
      --steps "${steps}" --prompt-learning-rate 0.03 --lora-learning-rate 0.002 --lora-r 16 --lora-alpha 16 \
      --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 16 --mode factorized --prompt-steps 8
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}

run_arm 80
run_arm 96
run_arm 128
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
BASE=${PARENT}/factorized_lora2e3_plr3e2_ps8_s64
S80=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s80
S96=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s96
S128=${RUN_ROOT}/factorized_lora2e3_plr3e2_ps8_s128
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${BASE}" --long-dir "${S80}" --prompt-enabled --output "${RUN_ROOT}/schedule_s64_s80.json"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${S80}" --long-dir "${S96}" --prompt-enabled --output "${RUN_ROOT}/schedule_s80_s96.json"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${S96}" --long-dir "${S128}" --prompt-enabled --output "${RUN_ROOT}/schedule_s96_s128.json"
touch "${RUN_ROOT}/SCHEDULE_AUDITS_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --parent "${PARENT}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
