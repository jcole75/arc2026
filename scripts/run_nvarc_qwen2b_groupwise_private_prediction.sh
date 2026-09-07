#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 PRIVATE_CHALLENGES FINAL_FRONTIER_VERIFICATION RUN_DIR" >&2
  exit 2
fi
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -n ${NVARC_PRIVATE_PYTHON:-} ]]; then
  PYTHON=${NVARC_PRIVATE_PYTHON}
elif [[ -x /lambda/nfs/east-3/arc2026-drm/venv/bin/python ]]; then
  PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
elif [[ -x ${SCRIPT_DIR}/../.venv/bin/python3 ]]; then
  PYTHON=${SCRIPT_DIR}/../.venv/bin/python3
else
  PYTHON=$(command -v python3)
fi
CHALLENGES=$(realpath "$1")
FINAL_VERIFICATION=$(realpath "$2")
RUN_DIR=$(realpath -m "$3")
FRONTIER_ROOT=$(dirname "$(dirname "${FINAL_VERIFICATION}")")
FRONTIER_CONFIG=${FRONTIER_ROOT}/frontier_config.json
USE_GH200_COMPAT=${NVARC_PRIVATE_USE_GH200_COMPAT:-}
if [[ -z ${USE_GH200_COMPAT} && ${PYTHON} == /lambda/nfs/east-3/arc2026-drm/venv/bin/python ]]; then
  USE_GH200_COMPAT=1
fi
if [[ ${USE_GH200_COMPAT:-0} == 1 ]]; then
  EVALUATOR=${SCRIPT_DIR}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split_gh200_compat.py
  PROJECTED_EVALUATOR=${SCRIPT_DIR}/nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split_gh200_compat.py
else
  EVALUATOR=${SCRIPT_DIR}/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py
  PROJECTED_EVALUATOR=${SCRIPT_DIR}/nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split.py
fi
EVALUATOR=${NVARC_PRIVATE_EVALUATOR:-${EVALUATOR}}
PROJECTED_EVALUATOR=${NVARC_PRIVATE_PROJECTED_EVALUATOR:-${PROJECTED_EVALUATOR}}
AUDITOR=${SCRIPT_DIR}/audit_nvarc_qwen_prediction_only.py
MERGER=${SCRIPT_DIR}/merge_audit_nvarc_groupwise_support_strata.py
VERIFIER=${SCRIPT_DIR}/verify_nvarc_qwen2b_groupwise_private_prediction.py
RUNNER=${SCRIPT_DIR}/run_nvarc_qwen2b_groupwise_private_prediction.sh
STRATA_JSON=${RUN_DIR}/support_strata.json

for path in "${CHALLENGES}" "${FINAL_VERIFICATION}" "${FRONTIER_CONFIG}" "${EVALUATOR}" \
  "${PROJECTED_EVALUATOR}" "${AUDITOR}" "${MERGER}" "${VERIFIER}"; do
  [[ -f "${path}" ]] || { echo "missing required input: ${path}" >&2; exit 1; }
done
mkdir -p "${RUN_DIR}"
export CHALLENGES FINAL_VERIFICATION FRONTIER_CONFIG RUN_DIR STRATA_JSON
export EVALUATOR PROJECTED_EVALUATOR AUDITOR MERGER VERIFIER RUNNER
read -r ARM MODEL PROJECTION STEPS PROMPT_STEPS LORA_LR PROMPT_LR MODE < <(
  "${PYTHON}" - <<'PY'
import json,os
from pathlib import Path
v=json.load(open(os.environ['FINAL_VERIFICATION'])); c=json.load(open(os.environ['FRONTIER_CONFIG']))
assert v['status']=='verified' and v['selected_arm'] in c['recipes']
arm=v['selected_arm']; models=c['models']; h=v['independent_horizons']
if arm=='original_no_id': model=models['MODEL_ORIGINAL']['path']; mode='disabled'; projection='-'; x=h['no_id']; prompt=0; plr=0
elif arm=='continued_no_id': model=models['MODEL_NO_ID']['path']; mode='disabled'; projection='-'; x=h['no_id']; prompt=0; plr=0
elif arm=='continued_factorized_model_no_id': model=models['MODEL_FACTORIZED']['path']; mode='disabled'; projection='-'; x=h['no_id']; prompt=0; plr=0
elif arm=='continued_factorized_fresh_projected_ids': model=models['MODEL_FACTORIZED']['path']; mode='projected'; projection=c['projection_path']; x=h['fresh_id']; prompt=int(x['prompt_steps']); plr=float(x['prompt_learning_rate_group30'])
else: raise SystemExit(f'unsupported selected arm: {arm}')
print(arm,model,projection,int(x['steps']),prompt,float(x['lora_learning_rate_group30']),plr,mode)
PY
)
export ARM MODEL PROJECTION STEPS PROMPT_STEPS LORA_LR PROMPT_LR MODE

"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
def verify_model(root):
 root=Path(root).resolve(); manifest=root/'SHA256_MANIFEST.json'; entries=json.load(open(manifest)); assert entries
 seen=set()
 for entry in entries:
  rel=entry['path']; assert rel not in seen; seen.add(rel)
  artifact=(root/rel).resolve(); assert artifact.is_relative_to(root)
  assert artifact.is_file() and artifact.stat().st_size == int(entry['bytes'])
  assert digest(artifact)==entry['sha256']
challenges=json.load(open(os.environ['CHALLENGES'])); strata={}
assert isinstance(challenges,dict) and challenges
for task_id,task in sorted(challenges.items()):
 assert task.get('train') and task.get('test')
 assert all(set(query)=={'input'} for query in task['test'])
 strata.setdefault(str(len(task['train'])),[]).append(task_id)
Path(os.environ['STRATA_JSON']).write_text(json.dumps(strata,indent=2,sort_keys=True)+'\n')
inputs={k:{'path':os.environ[k],'sha256':digest(os.environ[k])} for k in ('EVALUATOR','PROJECTED_EVALUATOR','AUDITOR','MERGER','VERIFIER','RUNNER')}
manifest=Path(os.environ['MODEL'])/'SHA256_MANIFEST.json'
assert manifest.is_file()
verify_model(os.environ['MODEL'])
x={'schema':'nvarc-qwen2b-groupwise-private-prediction-v1','status':'preregistered_label_free','created_utc':datetime.now(timezone.utc).isoformat(),'selected_arm':os.environ['ARM'],'model':os.environ['MODEL'],'model_config_sha256':digest(Path(os.environ['MODEL'])/'config.json'),'model_manifest_path':str(manifest),'model_manifest_sha256':digest(manifest),'conditioning_mode':os.environ['MODE'],'projection':None if os.environ['PROJECTION']=='-' else os.environ['PROJECTION'],'projection_sha256':None if os.environ['PROJECTION']=='-' else digest(os.environ['PROJECTION']),'steps':int(os.environ['STEPS']),'prompt_steps':int(os.environ['PROMPT_STEPS']),'lora_learning_rate_group30':float(os.environ['LORA_LR']),'prompt_learning_rate_group30':float(os.environ['PROMPT_LR']),'views':128,'training_views':4,'decode_batch_size':64,'max_new_tokens':920,'seed':42,'support_strata':strata,'grouping_contract':'visible len(task.train) only','challenge_path':os.environ['CHALLENGES'],'challenge_sha256':digest(os.environ['CHALLENGES']),'final_verification_path':os.environ['FINAL_VERIFICATION'],'final_verification_sha256':digest(os.environ['FINAL_VERIFICATION']),'frontier_config_path':os.environ['FRONTIER_CONFIG'],'frontier_config_sha256':digest(os.environ['FRONTIER_CONFIG']),'solutions_argument_supported':False,'solutions_environment_unset':True,'fresh_private_task_and_view_ids':True,'inputs':inputs}
p=Path(os.environ['RUN_DIR'])/'private_config.json'
if p.exists():
 old=json.load(open(p)); [v.pop('created_utc',None) for v in (old,x)]; assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

scaled_lr() {
  "${PYTHON}" -c 'import sys; print(format(float(sys.argv[1])*int(sys.argv[2])/30,".17g"))' "$1" "$2"
}
while read -r support_count task_csv group_size; do
  output=${RUN_DIR}/strata/support_${support_count}
  if [[ -f "${output}/COMPLETE" && -f "${output}/prediction_audit.json" ]]; then continue; fi
  lora_lr=$(scaled_lr "${LORA_LR}" "${group_size}")
  prompt_lr=$(scaled_lr "${PROMPT_LR}" "${group_size}")
  command=("${PYTHON}")
  if [[ ${MODE} == projected ]]; then
    command+=("${PROJECTED_EVALUATOR}" --conditioning-checkpoint "${PROJECTION}")
  else
    command+=("${EVALUATOR}")
  fi
  command+=(--model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${output}" --task-ids "${task_csv}" --task-group-size "${group_size}" --mode factorized --views 128 --train-views 4 --virtual-tokens 1 --steps "${STEPS}" --prompt-learning-rate "${prompt_lr}" --lora-learning-rate "${lora_lr}" --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 920 --seed 42 --log-every 32 --prompt-steps "${PROMPT_STEPS}")
  if [[ ${MODE} == disabled ]]; then command+=(--disable-prompt); fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false "${command[@]}"
  "${PYTHON}" "${AUDITOR}" --run-dir "${output}" --challenges "${CHALLENGES}" --output "${output}/prediction_audit.json"
done < <("${PYTHON}" -c 'import json,sys
for count,tasks in sorted(json.load(open(sys.argv[1])).items(),key=lambda x:int(x[0])): print(count,",".join(tasks),len(tasks))' "${STRATA_JSON}")

"${PYTHON}" "${MERGER}" --run-root "${RUN_DIR}/strata" --challenges "${CHALLENGES}" --output-dir "${RUN_DIR}/prediction"
"${PYTHON}" "${VERIFIER}" --root "${RUN_DIR}"
touch "${RUN_DIR}/PRIVATE_PREDICTION_COMPLETE"
