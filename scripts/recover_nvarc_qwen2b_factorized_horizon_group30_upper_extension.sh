#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_upper_extension_v128_db64_r16
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
PYTHON=${REPO}/.venv/bin/python3
TRAIN_UNIT=arc-nvarc-qwen2b-factorized-long-frontier-20260904.service
OLD_AUDITOR=${REPO}/scripts/audit_nvarc_factorized_horizon_prefix.py
SCHEDULE_AUDITOR=${REPO}/scripts/audit_nvarc_horizon_schedule_prefix.py
ANALYZER=${REPO}/scripts/analyze_nvarc_qwen2b_groupwise_frontier.py
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_horizon_group30_upper_extension_v2.py
SELF=${REPO}/scripts/recover_nvarc_qwen2b_factorized_horizon_group30_upper_extension.sh

mkdir -p "${ROOT}"
trap 'touch "${ROOT}/RECOVERY_FAILED"' ERR
touch "${ROOT}/RECOVERY_ARMED"
while [[ ! -f "${ROOT}/FRONTIER_COMPLETE" ]]; do
  [[ $(systemctl --user show "${TRAIN_UNIT}" -p ActiveState --value) == active ]]
  sleep 30
done
while [[ $(systemctl --user show "${TRAIN_UNIT}" -p ActiveState --value) == active ]]; do sleep 10; done

S256=${ROOT}/factorized_lora2e3_plr3e2_ps128_s256
S512=${ROOT}/factorized_lora2e3_plr3e2_ps128_s512
S1024=${ROOT}/factorized_lora2e3_plr3e2_ps128_s1024
set +e
"${PYTHON}" "${OLD_AUDITOR}" --short-dir "${S256}" --long-dir "${S512}" \
  --output "${ROOT}/old_auditor_unexpected_output.json" >"${ROOT}/exact_loss_prefix_failure.log" 2>&1
old_rc=$?
set -e
[[ ${old_rc} -ne 0 ]]
grep -q 'loss prefix differs at full JSON precision' "${ROOT}/exact_loss_prefix_failure.log"

"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${S256}" --long-dir "${S512}" --prompt-enabled --output "${ROOT}/factorized_schedule_prefix_s256_s512.json"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${S512}" --long-dir "${S1024}" --prompt-enabled --output "${ROOT}/factorized_schedule_prefix_s512_s1024.json"
"${PYTHON}" "${SCHEDULE_AUDITOR}" --short-dir "${S256}" --long-dir "${S1024}" --prompt-enabled --output "${ROOT}/factorized_schedule_prefix_s256_s1024.json"
touch "${ROOT}/SCHEDULE_PREFIX_AUDITS_COMPLETE"

export ROOT REPO OLD_AUDITOR SCHEDULE_AUDITOR VERIFIER SELF old_rc
"${PYTHON}" - <<'PY'
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()
root=Path(os.environ['ROOT'])
x={
 'schema':'nvarc-horizon-audit-correction-v1',
 'status':'documented_exact-loss-prefix-rejection',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'reason':'Independent GPU runs used an identical deterministic data schedule but diverged numerically after the shared prefix; loss equality is diagnostic rather than schedule identity.',
 'old_auditor_exit_code':int(os.environ['old_rc']),
 'old_auditor_sha256':digest(os.environ['OLD_AUDITOR']),
 'old_failure_log_sha256':digest(root/'exact_loss_prefix_failure.log'),
 'schedule_auditor_sha256':digest(os.environ['SCHEDULE_AUDITOR']),
 'recovery_verifier_sha256':digest(os.environ['VERIFIER']),
 'recovery_runner_sha256':digest(os.environ['SELF']),
 'prediction_artifacts_unchanged':True,
}
p=root/'audit_correction.json'; t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n'); t.replace(p)
PY

"${PYTHON}" "${ANALYZER}" --run-root "${ROOT}" --solutions "${SOLUTIONS}"
"${PYTHON}" "${VERIFIER}" --root "${ROOT}" --parent "${PARENT}" --solutions "${SOLUTIONS}" --output "${ROOT}/verification.json"
touch "${ROOT}/VERIFY_COMPLETE"
touch "${ROOT}/RECOVERY_VERIFY_COMPLETE"
rm -f "${ROOT}/RECOVERY_FAILED"
trap - ERR
