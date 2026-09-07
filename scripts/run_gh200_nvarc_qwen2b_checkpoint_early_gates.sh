#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
REPO=${ROOT}/repo
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
LONG_ROOT=${ROOT}/runs/long_continue_b128_s5000_all32
TRAIN_ROOT=${LONG_ROOT}/train
GATE_ROOT=${LONG_ROOT}/checkpoint_early_gates_seen_task_heldout_pair_airv32
PANEL_ROOT=${ROOT}/data/pretraining_seen_task_pair_holdout10_s500_audit2000
RETENTION_CHALLENGES=${PANEL_ROOT}/seen_task_heldout_pair_challenges.json
RETENTION_SOLUTIONS=${PANEL_ROOT}/seen_task_heldout_pair_solutions.json
PANEL_RECEIPT=${PANEL_ROOT}/panel_receipt.json
EVALUATOR=${REPO}/nvarc_qwen_task_aug_embedding_lora_ttt.py
ANALYZER=${REPO}/analyze_nvarc_task_id_batch_frontier.py
TRAINER=${REPO}/train_nvarc_qwen2b_taskid_continue.py
GATE_VERIFIER=${REPO}/verify_nvarc_qwen2b_checkpoint_early_gate.py
RUNNER=${REPO}/run_gh200_nvarc_qwen2b_taskid_long_continue.sh
NEXT_RUNNER=${REPO}/run_gh200_nvarc_qwen2b_taskid_long_continue.sh.next
LONG_VERIFIER=${REPO}/verify_nvarc_qwen2b_taskid_long_continue.py
NEXT_LONG_VERIFIER=${REPO}/verify_nvarc_qwen2b_taskid_long_continue.py.next
TRAIN_SERVICE=arc-nvarc-qwen2b-taskid-long-continue2-20260903.service
RETENTION_TASKS=$("${PYTHON}" -c 'import json,sys; print(",".join(sorted(json.load(open(sys.argv[1])))))' "${RETENTION_CHALLENGES}")
GATE_STEPS=(500 1000 2000)

mkdir -p "${GATE_ROOT}"
exec >>"${GATE_ROOT}/controller.log" 2>&1

verify_checkpoint() {
  local checkpoint=$1 expected=$2 require_latest=${3:-false}
  PYTHONPATH="${REPO}" "${PYTHON}" - "${checkpoint}" "${expected}" "${require_latest}" <<'PY'
import json,sys
from pathlib import Path
from train_nvarc_qwen2b_taskid_continue import verify_tree_manifest
p=Path(sys.argv[1]); expected=int(sys.argv[2]); require_latest=sys.argv[3]=='true'
verify_tree_manifest(p)
state=json.load(open(p/'trainer_state.json'))
assert int(state['step']) == expected
assert (p/'model'/'config.json').is_file()
if require_latest:
 latest=json.load(open(p.parent/'latest_checkpoint.json'))
 assert int(latest['step']) == expected
 assert Path(latest['path']).resolve() == p.resolve()
print(f'verified checkpoint {expected}: {p}')
PY
}

stop_owned_training() {
  local main_pid cgroup trainer_count
  if ! systemctl is-active --quiet "${TRAIN_SERVICE}"; then
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; then
      echo "trainer is already paused but GPU is not empty" >&2
      exit 1
    fi
    echo "owned trainer already paused by this checkpoint gate; continuing recovery"
    return
  fi
  main_pid=$(systemctl show "${TRAIN_SERVICE}" -p MainPID --value)
  [[ ${main_pid} =~ ^[1-9][0-9]*$ ]]
  cgroup=$(systemctl show "${TRAIN_SERVICE}" -p ControlGroup --value)
  trainer_count=0
  while read -r pid; do
    [[ -r /proc/${pid}/cmdline ]] || continue
    command=$(tr '\0' ' ' </proc/${pid}/cmdline)
    if [[ ${command} == *"${TRAINER}"* && ${command} == *"${TRAIN_ROOT}/factorized"* ]]; then
      trainer_count=$((trainer_count + 1))
    fi
  done <"/sys/fs/cgroup${cgroup}/cgroup.procs"
  [[ ${trainer_count} -eq 1 ]] || { echo "owned trainer count drift: ${trainer_count}" >&2; exit 1; }
  systemctl stop "${TRAIN_SERVICE}"
  while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do sleep 2; done
}

resume_owned_training() {
  local attempt load_state
  if [[ -f "${NEXT_RUNNER}" || -f "${NEXT_LONG_VERIFIER}" ]]; then
    [[ -f "${NEXT_RUNNER}" && -f "${NEXT_LONG_VERIFIER}" ]] || {
      echo "incomplete staged final-evaluation runner/verifier pair" >&2
      exit 1
    }
    bash -n "${NEXT_RUNNER}"
    "${PYTHON}" -m py_compile "${NEXT_LONG_VERIFIER}"
    mv -f "${NEXT_RUNNER}" "${RUNNER}"
    mv -f "${NEXT_LONG_VERIFIER}" "${LONG_VERIFIER}"
    echo "promoted corrected pretraining-seen final retention runner and verifier"
  fi
  # TRAIN_SERVICE is transient. After `systemctl stop`, systemd briefly reports
  # it as loaded even though it cannot be restarted and is about to disappear.
  # Waiting for the unload avoids the step-500 restart race.
  for attempt in $(seq 1 30); do
    load_state=$(systemctl show "${TRAIN_SERVICE}" -p LoadState --value 2>/dev/null || true)
    [[ ${load_state} != loaded ]] && break
    sleep 1
  done
  [[ ${load_state} != loaded ]] || {
    echo "owned transient trainer unit did not unload" >&2
    exit 1
  }
  systemd-run --unit="${TRAIN_SERVICE%.service}" --property=Restart=no --working-directory="${REPO}" /bin/bash "${RUNNER}"
  systemctl is-active --quiet "${TRAIN_SERVICE}"
}

run_prediction() {
  local label=$1 model=$2 output=$3
  if [[ -f "${output}/COMPLETE" && ! -f "${output}/FAILED" ]]; then return; fi
  env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
    PYTHONPATH="${ROOT}/python-packages" HF_HOME="${ROOT}/cache/huggingface" \
    TRANSFORMERS_CACHE="${ROOT}/cache/huggingface/transformers" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${EVALUATOR}" --model "${model}" --challenges "${RETENTION_CHALLENGES}" \
      --run-dir "${output}" --task-ids "${RETENTION_TASKS}" --mode factorized --injection additive \
      --views 32 --virtual-tokens 1 --steps 0 --train-batch-size 1 --decode-batch-size 64 \
      --prompt-learning-rate 1e-4 --lora-learning-rate 5e-5 --lora-r 16 --lora-alpha 16 \
      --max-new-tokens 920 --seed 42 --log-every 16
}

for step in "${GATE_STEPS[@]}"; do
  tag=$(printf '%04d' "${step}")
  gate=${GATE_ROOT}/step_${tag}
  [[ -f "${gate}/GATE_PASSED" ]] && continue
  [[ -f "${gate}/GATE_STOPPED" ]] && exit 0
  factor_checkpoint=${TRAIN_ROOT}/factorized/checkpoint-step-$(printf '%08d' "${step}")
  noid_checkpoint=${TRAIN_ROOT}/none/checkpoint-step-$(printf '%08d' "${step}")
  while [[ ! -f "${factor_checkpoint}/SHA256_MANIFEST.json" || ! -f "${TRAIN_ROOT}/factorized/latest_checkpoint.json" ]]; do
    systemctl is-active --quiet "${TRAIN_SERVICE}" || { echo "trainer stopped before checkpoint ${step}" >&2; exit 1; }
    sleep 15
  done
  verify_checkpoint "${factor_checkpoint}" "${step}" true
  verify_checkpoint "${noid_checkpoint}" "${step}" false
  mkdir -p "${gate}"
  export gate step RETENTION_TASKS RETENTION_CHALLENGES RETENTION_SOLUTIONS PANEL_RECEIPT factor_checkpoint noid_checkpoint EVALUATOR ANALYZER RUNNER TRAINER GATE_VERIFIER
  "${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
p=Path(os.environ['gate'])/'preregistration.json'; step=int(os.environ['step'])
x={'schema':'nvarc-qwen2b-checkpoint-early-gate-v4','status':'preregistered_prediction_only','created_utc':datetime.now(timezone.utc).isoformat(),'checkpoint_step':step,'retention_task_ids':os.environ['RETENTION_TASKS'].split(','),'retention_gate':{'contract':'pretraining-seen task family and augmentation row; exact query pair absent from sampled stream through step 2000; zero updates and input-board-only decode','decode_views':32,'arms':['continued_no_id_checkpoint_no_support','continued_factorized_checkpoint_no_support']},'excluded_holdout30_policy':'reserved exclusively for final task-local TTT using every provided support pair, fresh test-task IDs, and input-board-only AIRV decoding','stop_rule':'stop only if factorized loses at least 2 exact tasks and 10 macro-cell points, or loses at least 20 macro-cell points','retention_challenge_sha256':digest(os.environ['RETENTION_CHALLENGES']),'panel_receipt_sha256':digest(os.environ['PANEL_RECEIPT']),'factorized_checkpoint_manifest_sha256':digest(Path(os.environ['factor_checkpoint'])/'SHA256_MANIFEST.json'),'no_id_checkpoint_manifest_sha256':digest(Path(os.environ['noid_checkpoint'])/'SHA256_MANIFEST.json'),'input_hashes':{k:digest(os.environ[k]) for k in ('EVALUATOR','ANALYZER','RUNNER','TRAINER')},'gate_verifier_sha256':digest(os.environ['GATE_VERIFIER']),'retention_solutions_path_recorded_but_unread':os.environ['RETENTION_SOLUTIONS'],'solutions_not_opened_or_hashed':True}
if p.exists():
 old=json.load(open(p)); [v.pop('created_utc',None) for v in (old,x)]; assert old==x
else:
 t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY
  stop_owned_training
  run_prediction continued_no_id_checkpoint_no_support "${noid_checkpoint}/model" "${gate}/continued_no_id_checkpoint_no_support"
  run_prediction continued_factorized_checkpoint_no_support "${factor_checkpoint}/model" "${gate}/continued_factorized_checkpoint_no_support"
  touch "${gate}/FRONTIER_COMPLETE"
  PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${ANALYZER}" --run-root "${gate}" --solutions "${RETENTION_SOLUTIONS}" --require-prediction-only
  export gate
  decision=$("${PYTHON}" - <<'PY'
import hashlib,json,os
from pathlib import Path
p=Path(os.environ['gate']); a=json.load(open(p/'analysis.json'))
assert a['solutions_opened_after_frontier_complete'] and a['prediction_only_required'] and a['arm_count']==2
rows={x['arm']:x for x in a['arms']}; n=rows['continued_no_id_checkpoint_no_support']; f=rows['continued_factorized_checkpoint_no_support']
assert n['optimizer_updates']==f['optimizer_updates']==0
exact_gap=n['exact_task_count']-f['exact_task_count']; cell_gap=n['macro_best_attempt_cell_accuracy']-f['macro_best_attempt_cell_accuracy']
stop=(exact_gap>=2 and cell_gap>=0.10) or cell_gap>=0.20
x={'schema':'nvarc-qwen2b-checkpoint-early-gate-decision-v1','status':'stop' if stop else 'continue','checkpoint_step':int(os.environ['step']),'no_id':{'exact_task_count':n['exact_task_count'],'macro_best_attempt_cell_accuracy':n['macro_best_attempt_cell_accuracy'],'exact_tasks':n['exact_tasks']},'factorized':{'exact_task_count':f['exact_task_count'],'macro_best_attempt_cell_accuracy':f['macro_best_attempt_cell_accuracy'],'exact_tasks':f['exact_tasks']},'exact_deficit':exact_gap,'macro_cell_deficit':cell_gap,'analysis_sha256':hashlib.sha256((p/'analysis.json').read_bytes()).hexdigest()}
q=p/'decision.json'; t=q.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(q); print(x['status'])
PY
)
  if [[ ${decision} == stop ]]; then
    PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${GATE_VERIFIER}" --gate "${gate}" --repo "${REPO}" --retention-solutions "${RETENTION_SOLUTIONS}" --panel-receipt "${PANEL_RECEIPT}" --output "${gate}/verification.json"
    touch "${gate}/GATE_STOPPED"
    echo "Early gate stopped factorized continuation at checkpoint ${step}."
    exit 0
  fi
  PYTHONPATH="${ROOT}/python-packages:${REPO}" "${PYTHON}" "${GATE_VERIFIER}" --gate "${gate}" --repo "${REPO}" --retention-solutions "${RETENTION_SOLUTIONS}" --panel-receipt "${PANEL_RECEIPT}" --output "${gate}/verification.json"
  "${PYTHON}" -c 'import json,sys; assert json.load(open(sys.argv[1]))["gate_decision"] == "continue"' "${gate}/verification.json"
  touch "${gate}/GATE_PASSED"
  resume_owned_training
done

touch "${GATE_ROOT}/EARLY_GATES_COMPLETE"
