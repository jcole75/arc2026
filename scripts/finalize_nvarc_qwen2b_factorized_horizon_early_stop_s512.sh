#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_upper_extension_v128_db64_r16
PYTHON=${REPO}/.venv/bin/python3
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
AUDITOR=${REPO}/scripts/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_single_group_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_horizon_early_stop_s512.py
SELF=${REPO}/scripts/finalize_nvarc_qwen2b_factorized_horizon_early_stop_s512.sh
S256=${ROOT}/factorized_lora2e3_plr3e2_ps128_s256
S512=${ROOT}/factorized_lora2e3_plr3e2_ps128_s512
S1024=${ROOT}/factorized_lora2e3_plr3e2_ps128_s1024

trap 'touch "${ROOT}/EARLY_STOP_FINALIZE_FAILED"' ERR
for arm in "${S256}" "${S512}"; do
  for name in COMPLETE config.json result.json submission.json prediction_audit.json; do [[ -f "${arm}/${name}" ]]; done
done
[[ ! -f "${S1024}/COMPLETE" ]]
[[ -f "${S1024}/ABORTED_PREDICTION_VALIDITY_DOMINATED.txt" ]]

"${PYTHON}" "${AUDITOR}" --short-dir "${S256}" --long-dir "${S512}" --prompt-enabled \
  --output "${ROOT}/factorized_schedule_prefix_s256_s512.json"

export ROOT REPO AUDITOR ANALYZER VERIFIER SELF S256 S512 S1024
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
root=Path(os.environ['ROOT']); s256=Path(os.environ['S256']); s512=Path(os.environ['S512']); s1024=Path(os.environ['S1024'])
r256=json.load(open(s256/'result.json')); r512=json.load(open(s512/'result.json'))
a256=json.load(open(s256/'prediction_audit.json')); a512=json.load(open(s512/'prediction_audit.json'))
assert a256['valid_decode_views'] == 1883 and a512['valid_decode_views'] == 0
assert r512['group_reports'][0]['final_loss'] == 2.790865659713745
x={'schema':'nvarc-qwen2b-factorized-horizon-early-stop-v1','status':'predictions_frozen_before_scoring','created_utc':datetime.now(timezone.utc).isoformat(),'decision_basis':'prediction_validity_without_labels','task_ids':r256['task_ids'],'s256_valid_decode_views':a256['valid_decode_views'],'s512_valid_decode_views':a512['valid_decode_views'],'s512_final_loss':r512['group_reports'][0]['final_loss'],'s1024_abort_marker_sha256':digest(s1024/'ABORTED_PREDICTION_VALIDITY_DOMINATED.txt'),'solutions_path_recorded_but_unread':'/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_solutions.json','solutions_not_opened_or_hashed':True,'input_hashes':{k:digest(os.environ[k]) for k in ('AUDITOR','ANALYZER','VERIFIER','SELF')}}
p=root/'early_stop_decision.json'; t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY
touch "${ROOT}/EARLY_STOP_PREDICTIONS_FROZEN"
touch "${ROOT}/FRONTIER_COMPLETE"
"${PYTHON}" "${ANALYZER}" --run-root "${ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${ROOT}" --solutions "${SOLUTIONS}" --output "${ROOT}/verification.json"
touch "${ROOT}/HORIZON_SELECTION_COMPLETE"
touch "${ROOT}/VERIFY_COMPLETE"
rm -f "${ROOT}/EARLY_STOP_FINALIZE_FAILED"
trap - ERR
