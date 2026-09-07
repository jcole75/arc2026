#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
UPPER=${BASE}/noid_horizon_group30_upper_extension_v128_db64_r16
RUN_ROOT=${BASE}/noid_horizon_group30_adaptive_extension_v128_db64_r16
PYTHON=${REPO}/.venv/bin/python3
EVALUATOR=${REPO}/scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
PREFIX_AUDITOR=${REPO}/scripts/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_noid_horizon_group30_adaptive_extension.py
TASKS=$(printf 'task_%s,' {1..30}); TASKS=${TASKS%,}

cd "${REPO}"
[[ -f "${UPPER}/VERIFY_COMPLETE" && -f "${UPPER}/HORIZON_EXTENSION_REQUIRED" ]]
mkdir -p "${RUN_ROOT}"
trap 'touch "${RUN_ROOT}/FAILED"' ERR
export MODEL CHALLENGES SOLUTIONS UPPER RUN_ROOT EVALUATOR AUDITOR PREFIX_AUDITOR ANALYZER VERIFIER TASKS
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
root,upper=Path(os.environ['RUN_ROOT']),Path(os.environ['UPPER'])
x={
 'schema':'nvarc-qwen2b-noid-horizon-group30-adaptive-extension-v1',
 'status':'preregistered_adaptive_development_frontier',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'task_ids':os.environ['TASKS'].split(','),
 'candidate_horizons':[2048,4096],
 'fixed':{'prompt_enabled':False,'lora_learning_rate':0.002,'task_group_size':30,
          'train_views':4,'decode_views':128,'decode_batch_size':64,
          'virtual_tokens':4,'lora_r':16,'lora_alpha':16,'seed':42},
 'decision_rule':'run 2048 after the verified 1024 trigger; run 4096 iff 2048 is lexicographically better than 1024 by exact tasks then macro cell accuracy',
 'upper_verification_sha256':digest(upper/'verification.json'),
 'challenge_sha256':digest(os.environ['CHALLENGES']),
 'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),
 'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','AUDITOR','PREFIX_AUDITOR','ANALYZER','VERIFIER')},
 'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],
 'solutions_not_opened_or_hashed_during_prediction':True,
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
      --seed 42 --log-every 64 --mode factorized --prompt-steps 0
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
}

S1024=${UPPER}/no_id_lora2e3_s1024
S2048=${RUN_ROOT}/no_id_lora2e3_s2048
S4096=${RUN_ROOT}/no_id_lora2e3_s4096
run_arm no_id_lora2e3_s2048 2048
touch "${RUN_ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S1024}" --long-dir "${S2048}" --output "${RUN_ROOT}/noid_horizon_prefix_s1024_s2048.json"
"${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
cp "${RUN_ROOT}/analysis.json" "${RUN_ROOT}/analysis_after_2048.json"

export RUN_ROOT UPPER
"${PYTHON}" - <<'PY'
import hashlib,json,os
from pathlib import Path
root,upper=Path(os.environ['RUN_ROOT']),Path(os.environ['UPPER'])
analysis=json.load(open(root/'analysis_after_2048.json'))
candidate=analysis['records'][0]['score']
previous=json.load(open(upper/'verification.json'))['scores']['no_id_lora2e3_s1024']
quality=lambda s:(int(s['exact_task_count']),float(s['macro_best_attempt_cell_accuracy']))
x={'schema':'nvarc-qwen2b-noid-adaptive-horizon-decision-v1','status':'verified_development_decision','previous_steps':1024,'candidate_steps':2048,'previous_score':previous,'candidate_score':candidate,'extend':quality(candidate)>quality(previous),'analysis_sha256':hashlib.sha256((root/'analysis_after_2048.json').read_bytes()).hexdigest()}
p=root/'decision_after_2048.json'; t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

extend=$("${PYTHON}" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["extend"]).lower())' "${RUN_ROOT}/decision_after_2048.json")
if [[ ${extend} == true ]]; then
  rm -f "${RUN_ROOT}/FRONTIER_COMPLETE"
  run_arm no_id_lora2e3_s4096 4096
  touch "${RUN_ROOT}/FRONTIER_COMPLETE"
  "${PYTHON}" "${PREFIX_AUDITOR}" --short-dir "${S2048}" --long-dir "${S4096}" --output "${RUN_ROOT}/noid_horizon_prefix_s2048_s4096.json"
  "${PYTHON}" "${ANALYZER}" --run-root "${RUN_ROOT}" --solutions "${SOLUTIONS}"
fi
touch "${RUN_ROOT}/ADAPTIVE_COMPLETE"
"${PYTHON}" "${VERIFIER}" --root "${RUN_ROOT}" --upper-root "${UPPER}" --solutions "${SOLUTIONS}" --output "${RUN_ROOT}/verification.json"
touch "${RUN_ROOT}/VERIFY_COMPLETE"
if "${PYTHON}" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["endpoint_bracketed"] else 1)' "${RUN_ROOT}/verification.json"; then
  touch "${RUN_ROOT}/HORIZON_SELECTION_COMPLETE"
else
  touch "${RUN_ROOT}/HORIZON_UNBRACKETED_AT_4096"
fi
trap - ERR
