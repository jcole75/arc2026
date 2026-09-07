#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
REPO=${ROOT}/repo
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
CHECKPOINT=${ROOT}/runs/long_continue_b128_s5000_all32/train/factorized/checkpoint-step-00002500
MODEL=${CHECKPOINT}/model
PROJECTION=${CHECKPOINT}/conditioning.pt
MANIFEST=${CHECKPOINT}/SHA256_MANIFEST.json
CHALLENGES=${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/eval_holdout30/arc-agi-2_evaluation_holdout30_challenges.json
SOLUTIONS=${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/eval_holdout30/arc-agi-2_evaluation_holdout30_solutions.json
SELECTION=${ROOT}/receipts/groupwise_horizon/selection.json
RUN_ROOT=${ROOT}/runs/checkpoint2500_holdout30_fresh_projected_id_s80_airv128_gh200b
STRATA=${RUN_ROOT}/support_strata.json
EVALUATOR=${REPO}/nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split_gh200_compat.py
AUDITOR=${REPO}/audit_nvarc_qwen_prediction_only.py
MERGER=${REPO}/merge_audit_nvarc_groupwise_support_strata.py

mkdir -p "${RUN_ROOT}"
exec >>"${RUN_ROOT}/driver.log" 2>&1
trap 'touch "${RUN_ROOT}/FAILED"' ERR
for p in "${MODEL}/config.json" "${PROJECTION}" "${MANIFEST}" "${CHALLENGES}" "${SELECTION}" "${EVALUATOR}" "${AUDITOR}" "${MERGER}"; do [[ -f ${p} ]]; done

export CHECKPOINT MODEL PROJECTION MANIFEST CHALLENGES SOLUTIONS SELECTION RUN_ROOT STRATA EVALUATOR AUDITOR MERGER
read -r STEPS PROMPT_STEPS LORA_LR PROMPT_LR < <("${PYTHON}" -c '
import json,sys
x=json.load(open(sys.argv[1])); assert x["status"]=="verified" and x["fresh_id"]["endpoint_bracketed"]
y=x["fresh_id"]; print(int(y["steps"]),int(y["prompt_steps"]),float(y["lora_learning_rate"]),float(y["prompt_learning_rate"]))
' "${SELECTION}")
export STEPS PROMPT_STEPS LORA_LR PROMPT_LR

"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()
def verify_manifest():
 root=Path(os.environ['CHECKPOINT']).resolve(); entries=json.load(open(os.environ['MANIFEST'])); assert entries
 for e in entries:
  p=(root/e['path']).resolve(); assert p.is_relative_to(root) and p.is_file() and p.stat().st_size==int(e['bytes']) and digest(p)==e['sha256']
verify_manifest()
c=json.load(open(os.environ['CHALLENGES'])); assert all(t['train'] and all(set(q)=={'input'} for q in t['test']) for t in c.values())
strata={}
for task,t in sorted(c.items()): strata.setdefault(str(len(t['train'])),[]).append(task)
Path(os.environ['STRATA']).write_text(json.dumps(strata,indent=2,sort_keys=True)+'\n')
p=Path(os.environ['RUN_ROOT'])/'preregistration.json'
if not p.exists():
 x={'schema':'nvarc-qwen2b-checkpoint2500-holdout30-freshid-v1','status':'preregistered_prediction_only','created_utc':datetime.now(timezone.utc).isoformat(),'checkpoint_step':2500,'diagnostic_role':'single frozen-recipe interim checkpoint diagnostic; not a hyperparameter sweep','challenge_sha256':digest(os.environ['CHALLENGES']),'solutions_path_recorded_but_unread':os.environ['SOLUTIONS'],'solutions_not_opened_or_hashed':True,'selection_sha256':digest(os.environ['SELECTION']),'checkpoint_manifest_sha256':digest(os.environ['MANIFEST']),'projection_sha256':digest(os.environ['PROJECTION']),'support_strata':strata,'recipe':{'steps':int(os.environ['STEPS']),'prompt_steps':int(os.environ['PROMPT_STEPS']),'lora_learning_rate_group30':float(os.environ['LORA_LR']),'prompt_learning_rate_group30':float(os.environ['PROMPT_LR']),'training_views':4,'decode_views':128,'decode_batch_size':64,'max_new_tokens':920,'seed':42},'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','AUDITOR','MERGER')}}
 tmp=p.with_suffix('.json.tmp'); tmp.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); tmp.replace(p)
else:
 x=json.load(open(p)); assert x['status']=='preregistered_prediction_only' and x['checkpoint_step']==2500
 recovery=Path(os.environ['RUN_ROOT'])/'audit_recovery.json'
 if not recovery.exists():
  y={'schema':'nvarc-qwen-audit-recovery-v1','status':'query_count_auditor_fix','created_utc':datetime.now(timezone.utc).isoformat(),'reason':'original auditor assumed one test query per task; requested views are per query','preregistration_sha256':digest(p),'original_auditor_sha256':x['input_hashes']['AUDITOR'],'corrected_auditor_sha256':digest(os.environ['AUDITOR']),'predictions_reused_without_solution_access':True}
  tmp=recovery.with_suffix('.json.tmp'); tmp.write_text(json.dumps(y,indent=2,sort_keys=True)+'\n'); tmp.replace(recovery)
PY

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; do sleep 30; done

while read -r support_count tasks size; do
  out=${RUN_ROOT}/strata/support_${support_count}
  prompt_lr=$("${PYTHON}" -c 'import sys; print(float(sys.argv[1])*int(sys.argv[2])/30)' "${PROMPT_LR}" "${size}")
  lora_lr=$("${PYTHON}" -c 'import sys; print(float(sys.argv[1])*int(sys.argv[2])/30)' "${LORA_LR}" "${size}")
  if [[ ! -f ${out}/COMPLETE ]]; then
    env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH PYTHONPATH="${ROOT}/python-packages:${REPO}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
      "${PYTHON}" "${EVALUATOR}" --conditioning-checkpoint "${PROJECTION}" --model "${MODEL}" --challenges "${CHALLENGES}" --run-dir "${out}" --task-ids "${tasks}" --task-group-size "${size}" --mode factorized --views 128 --train-views 4 --virtual-tokens 1 --steps "${STEPS}" --prompt-steps "${PROMPT_STEPS}" --prompt-learning-rate "${prompt_lr}" --lora-learning-rate "${lora_lr}" --lora-r 16 --lora-alpha 16 --decode-batch-size 64 --max-new-tokens 920 --seed 42 --log-every 16
  fi
  "${PYTHON}" "${AUDITOR}" --run-dir "${out}" --challenges "${CHALLENGES}" --output "${out}/prediction_audit.json"
done < <("${PYTHON}" -c 'import json,sys
for k,v in sorted(json.load(open(sys.argv[1])).items(),key=lambda x:int(x[0])): print(k,",".join(v),len(v))' "${STRATA}")

"${PYTHON}" "${MERGER}" --run-root "${RUN_ROOT}/strata" --challenges "${CHALLENGES}" --output-dir "${RUN_ROOT}/merged"
touch "${RUN_ROOT}/PREDICTIONS_COMPLETE"

"${PYTHON}" - <<'PY'
import hashlib,json,os
from pathlib import Path
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sub=json.load(open(Path(os.environ['RUN_ROOT'])/'merged/submission.json')); sol=json.load(open(os.environ['SOLUTIONS']))
exact=[]; cells=[]
for task,queries in sub.items():
 ok=True
 for i,q in enumerate(queries):
  target=sol[task][i]; scores=[]
  for key in ('attempt_1','attempt_2'):
   pred=q[key]
   score=sum(a==b for x,y in zip(pred,target) for a,b in zip(x,y))/(len(target)*len(target[0])) if len(pred)==len(target) and pred and all(len(x)==len(y) for x,y in zip(pred,target)) else 0.0
   scores.append(score)
  best=max(scores); cells.append(best); ok &= best==1.0
 if ok: exact.append(task)
r=Path(os.environ['RUN_ROOT']); result=json.load(open(r/'merged/result.json'))
x={'schema':'nvarc-qwen2b-checkpoint2500-holdout30-score-v1','status':'verified_scored_after_predictions','checkpoint_step':2500,'exact_task_count':len(exact),'task_count':len(sub),'exact_tasks':exact,'macro_best_attempt_cell_accuracy':sum(cells)/len(cells),'ttt_seconds':result['ttt_seconds'],'decode_seconds':result['decode_seconds'],'submission_sha256':digest(r/'merged/submission.json'),'preregistration_sha256':digest(r/'preregistration.json'),'solutions_sha256':digest(os.environ['SOLUTIONS'])}
p=r/'score.json'; t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
print(json.dumps(x,indent=2,sort_keys=True))
PY
touch "${RUN_ROOT}/VERIFY_COMPLETE"
rm -f "${RUN_ROOT}/FAILED"
trap - ERR
