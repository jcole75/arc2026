#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
REPO=${ROOT}/repo
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
LONG_ROOT=${ROOT}/runs/long_continue_b128_s5000_all32
RUN_ROOT=${LONG_ROOT}/checkpoint1000_freshid_dev10_group10_s256_airv128_gh200b
CHALLENGES=${ROOT}/eval_data/hard100_challenges.json
SOLUTIONS=${ROOT}/eval_data/hard100_solutions.json
MODEL_ORIGINAL=${ROOT}/model/step17800-bfloat16
MODEL_NO_ID=${LONG_ROOT}/train/none/checkpoint-step-00001000/model
MODEL_FACTORIZED=${LONG_ROOT}/train/factorized/checkpoint-step-00001000/model
PROJECTION=${LONG_ROOT}/train/factorized/checkpoint-step-00001000/conditioning.pt
NO_ID_MANIFEST=${LONG_ROOT}/train/none/checkpoint-step-00001000/SHA256_MANIFEST.json
FACTORIZED_MANIFEST=${LONG_ROOT}/train/factorized/checkpoint-step-00001000/SHA256_MANIFEST.json
EVALUATOR=${REPO}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split_gh200_compat.py
BASE_EVALUATOR=${REPO}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
DEPENDENCY=${REPO}/nvarc_qwen_groupwise_task_id_lora_ttt.py
PROJECTED_EVALUATOR=${REPO}/nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split_gh200_compat.py
BASE_PROJECTED_EVALUATOR=${REPO}/nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/audit_nvarc_qwen_prediction_only.py
ANALYZER=${REPO}/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/verify_nvarc_qwen2b_checkpoint1000_freshid_dev10.py
RUNNER=${REPO}/run_gh200b_nvarc_qwen2b_checkpoint1000_freshid_dev10.sh
TASKS=task_3,task_4,task_5,task_7,task_8,task_15,task_20,task_24,task_29,task_30
STEPS=256
PROMPT_STEPS=128
LORA_LR=0.0006666666666666666
PROMPT_LR=0.01

mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
trap 'touch "${RUN_ROOT}/FAILED"' ERR
echo "checkpoint1000 fresh-ID development gate waiting at $(date --iso-8601=seconds)"
while [[ ! -f "${FACTORIZED_MANIFEST}" || ! -f "${NO_ID_MANIFEST}" || ! -f "${PROJECTION}" ]]; do sleep 15; done
for path in "${CHALLENGES}" "${SOLUTIONS}" "${MODEL_ORIGINAL}/config.json" \
  "${MODEL_NO_ID}/config.json" "${MODEL_FACTORIZED}/config.json" "${EVALUATOR}" "${BASE_EVALUATOR}" "${DEPENDENCY}" \
  "${PROJECTED_EVALUATOR}" "${BASE_PROJECTED_EVALUATOR}" "${AUDITOR}" "${ANALYZER}" "${VERIFIER}" "${RUNNER}"; do
  [[ -f "${path}" ]] || { echo "missing input: ${path}" >&2; exit 1; }
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]

export ROOT RUN_ROOT CHALLENGES SOLUTIONS MODEL_ORIGINAL MODEL_NO_ID MODEL_FACTORIZED PROJECTION
export NO_ID_MANIFEST FACTORIZED_MANIFEST EVALUATOR BASE_EVALUATOR DEPENDENCY PROJECTED_EVALUATOR BASE_PROJECTED_EVALUATOR AUDITOR ANALYZER VERIFIER RUNNER
export TASKS STEPS PROMPT_STEPS LORA_LR PROMPT_LR
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
challenges=json.load(open(os.environ['CHALLENGES']))
tasks=os.environ['TASKS'].split(',')
assert all(len(challenges[t]['train']) == 4 for t in tasks)
assert all(len(challenges[t]['test']) == 1 and 'output' not in challenges[t]['test'][0] for t in tasks)
x={
 'schema':'nvarc-qwen2b-checkpoint1000-freshid-dev10-v1',
 'status':'preregistered_prediction_only',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'panel_role':'previously used fixed development panel; excluded holdout30 is not used',
 'task_ids':tasks,
 'arms':['original_step17800_no_id','checkpoint1000_continued_no_id','checkpoint1000_factorized_model_no_id','checkpoint1000_factorized_model_fresh_projected_ids'],
 'fixed':{'steps':int(os.environ['STEPS']),'prompt_steps':int(os.environ['PROMPT_STEPS']),'task_group_size':10,'physical_batch_size':10,'training_views':4,'decode_views':128,'decode_batch_size':64,'virtual_tokens':1,'lora_learning_rate':float(os.environ['LORA_LR']),'prompt_learning_rate':float(os.environ['PROMPT_LR']),'lora_r':16,'lora_alpha':16,'max_new_tokens':256,'seed':42},
 'prompt_contract':'one input board only; assistant support output only in loss; decoded query has no support pairs',
 'fresh_id_contract':'reuse frozen projection only; create fresh zero task and task/view rows for this evaluation panel',
 'selection_policy':'maximize exact tasks, then macro best-attempt cell accuracy, then minimize TTT seconds',
 'stop_signal_only':'factorized fresh projected IDs trail checkpoint1000 continued no-ID by at least 2 exact and 10 macro-cell points, or by at least 20 macro-cell points; stopping the other host requires a separate verified action',
 'challenge_sha256':digest(os.environ['CHALLENGES']),
 'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],
 'solutions_not_opened_or_hashed':True,
 'no_id_checkpoint_manifest_sha256':digest(os.environ['NO_ID_MANIFEST']),
 'factorized_checkpoint_manifest_sha256':digest(os.environ['FACTORIZED_MANIFEST']),
 'projection_sha256':digest(os.environ['PROJECTION']),
 'model_original_config_sha256':digest(Path(os.environ['MODEL_ORIGINAL'])/'config.json'),
 'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','BASE_EVALUATOR','DEPENDENCY','PROJECTED_EVALUATOR','BASE_PROJECTED_EVALUATOR','AUDITOR','ANALYZER','VERIFIER','RUNNER')},
}
p=Path(os.environ['RUN_ROOT'])/'preregistration.json'
if p.exists():
 old=json.load(open(p)); [v.pop('created_utc',None) for v in (old,x)]; assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

run_arm() {
  local label=$1 model=$2 prompt_mode=$3 output=${RUN_ROOT}/$1
  [[ ! -f "${output}/FAILED" ]]
  if [[ -f "${output}/COMPLETE" && -f "${output}/prediction_audit.json" ]]; then return; fi
  command=("${PYTHON}")
  if [[ ${prompt_mode} == projected ]]; then
    command+=("${PROJECTED_EVALUATOR}" --conditioning-checkpoint "${PROJECTION}")
  else
    command+=("${EVALUATOR}")
  fi
  command+=(--model "${model}" --challenges "${CHALLENGES}" --run-dir "${output}" --task-ids "${TASKS}"
    --task-group-size 10 --views 128 --train-views 4 --virtual-tokens 1 --steps "${STEPS}"
    --prompt-learning-rate "${PROMPT_LR}" --lora-learning-rate "${LORA_LR}" --lora-r 16 --lora-alpha 16
    --decode-batch-size 64 --max-new-tokens 256 --seed 42 --log-every 16 --mode factorized)
  if [[ ${prompt_mode} == projected ]]; then command+=(--prompt-steps "${PROMPT_STEPS}"); else command+=(--disable-prompt --prompt-steps 0); fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTHONPATH="${ROOT}/python-packages:${REPO}" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false "${command[@]}"
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}

run_arm original_step17800_no_id "${MODEL_ORIGINAL}" disabled
run_arm checkpoint1000_continued_no_id "${MODEL_NO_ID}" disabled
run_arm checkpoint1000_factorized_model_no_id "${MODEL_FACTORIZED}" disabled
run_arm checkpoint1000_factorized_model_fresh_projected_ids "${MODEL_FACTORIZED}" projected
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
echo "checkpoint1000 fresh-ID development gate verified at $(date --iso-8601=seconds)"
