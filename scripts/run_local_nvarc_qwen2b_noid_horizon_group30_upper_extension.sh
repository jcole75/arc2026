#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/noid_horizon_group30_upper_extension_v128_db64_r16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
PREFIX_AUDITOR=${REPO}/scripts/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_noid_horizon_group30_upper_extension.py
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

cd "${REPO}"
mkdir -p "${RUN_ROOT}"
trap 'touch "${RUN_ROOT}/FAILED"' ERR
[[ -f "${PARENT}/VERIFY_COMPLETE" ]]

export MODEL CHALLENGES SOLUTIONS PARENT RUN_ROOT EVALUATOR AUDITOR PREFIX_AUDITOR ANALYZER VERIFIER TASKS
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
root=Path(os.environ['RUN_ROOT']); parent=Path(os.environ['PARENT'])
x={
 'schema':'nvarc-qwen2b-noid-horizon-group30-upper-extension-v1',
 'status':'preregistered_prediction_only',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'purpose':'independently bracket the no-ID update horizon beyond its best tested endpoint at 128 updates',
 'task_ids':os.environ['TASKS'].split(','),
 'recipes':{f'no_id_lora2e3_s{s}':{'steps':s} for s in (256,512,1024)},
 'fixed':{'prompt_enabled':False,'lora_learning_rate':0.002,'task_group_size':30,
          'physical_batch_size':30,'train_views':4,'decode_views':128,
          'decode_batch_size':64,'virtual_tokens':4,'lora_r':16,'lora_alpha':16,
          'max_new_tokens':256,'seed':42},
 'selection_policy':'maximize exact tasks, then macro best-attempt cell accuracy, then minimize TTT seconds',
 'parent_verification_sha256':digest(parent/'verification.json'),
 'parent_noid_submission_sha256':digest(parent/'no_id_lora2e3_s128'/'submission.json'),
 'challenge_sha256':digest(os.environ['CHALLENGES']),
 'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),
 'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','AUDITOR','PREFIX_AUDITOR','ANALYZER','VERIFIER')},
 'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],
 'solutions_not_opened_or_hashed':True,
}
p=root/'frontier_config.json'
if p.exists():
 old=json.load(open(p)); old.pop('created_utc',None); x.pop('created_utc',None); assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

run_arm() {
  local label=$1 steps=$2 output=${RUN_ROOT}/$1
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then return; fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${MODEL}" --challenges "${CHALLENGES}" \
      --run-dir "${output}" --task-ids "${TASKS}" --task-group-size 30 \
      --views 128 --train-views 4 --virtual-tokens 4 --steps "${steps}" \
      --prompt-learning-rate 0.03 --lora-learning-rate 0.002 --disable-prompt \
      --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 256 \
      --seed 42 --log-every 16 --mode factorized --prompt-steps 0
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" \
    --output "${output}/prediction_audit.json"
}

run_arm no_id_lora2e3_s256 256
run_arm no_id_lora2e3_s512 512
run_arm no_id_lora2e3_s1024 1024
touch "${RUN_ROOT}/FRONTIER_COMPLETE"

S128=${PARENT}/no_id_lora2e3_s128
S256=${RUN_ROOT}/no_id_lora2e3_s256
S512=${RUN_ROOT}/no_id_lora2e3_s512
S1024=${RUN_ROOT}/no_id_lora2e3_s1024
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S128}" --long-dir "${S256}" --output "${RUN_ROOT}/noid_horizon_prefix_s128_s256.json"
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S256}" --long-dir "${S512}" --output "${RUN_ROOT}/noid_horizon_prefix_s256_s512.json"
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S512}" --long-dir "${S1024}" --output "${RUN_ROOT}/noid_horizon_prefix_s512_s1024.json"
touch "${RUN_ROOT}/PREFIX_AUDITS_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --parent "${PARENT}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
if "${PYTHON}" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["endpoint_extension_required"] else 1)' "${RUN_ROOT}/verification.json"; then
  touch "${RUN_ROOT}/HORIZON_EXTENSION_REQUIRED"
else
  touch "${RUN_ROOT}/HORIZON_SELECTION_COMPLETE"
fi
trap - ERR
