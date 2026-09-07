#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
RUN_ROOT=${ROOT}/runs/long_continue_b128_s5000_all32
TRAIN_ROOT=${RUN_ROOT}/train
REPO=${ROOT}/repo
RUNNER=${REPO}/run_gh200_nvarc_qwen2b_taskid_long_continue.sh
OLD_WRAPPER_PID=569537
NO_ID_PID=640336
NEXT_UNIT=arc-nvarc-qwen2b-taskid-long-continue2-20260903
EXPECTED_RUNNER_SHA256=1640fc42c4fc62291352d3c6fca2fdf2afc1abc049a854f1fe87d0d6badf442b
EXPECTED_LAUNCH_RECEIPT_SHA256=a6cc4b9b265a0f2046d669129a3f7299a1adccc48d3d4c88d4a68f481eed2df3
STATE=${RUN_ROOT}/handoff_state.json

write_state() {
  local status=$1 detail=$2
  STATUS=${status} DETAIL=${detail} STATE=${STATE} python3 - <<'PY'
import json, os
from datetime import datetime, timezone
from pathlib import Path
p=Path(os.environ["STATE"])
value={"status":os.environ["STATUS"],"detail":os.environ["DETAIL"],"updated_utc":datetime.now(timezone.utc).isoformat()}
t=p.with_suffix(p.suffix+".tmp")
t.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n",encoding="utf-8")
t.replace(p)
PY
}

fail() {
  write_state failed "$1"
  echo "$1" >&2
  exit 2
}

process_cmdline() {
  tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null || true
}

[[ "$(sha256sum "${RUNNER}" | awk '{print $1}')" == "${EXPECTED_RUNNER_SHA256}" ]] || fail runner_hash_mismatch
[[ "$(sha256sum "${RUN_ROOT}/config.no_id_launch.json" | awk '{print $1}')" == "${EXPECTED_LAUNCH_RECEIPT_SHA256}" ]] || fail launch_receipt_hash_mismatch
initial_cmd=$(process_cmdline "${NO_ID_PID}")
[[ "${initial_cmd}" == *"train_nvarc_qwen2b_taskid_continue.py"* && "${initial_cmd}" == *"${TRAIN_ROOT}/none"* && "${initial_cmd}" == *"--mode none"* ]] || fail no_id_pid_identity_mismatch
write_state waiting_for_no_id "pid=${NO_ID_PID}"

while [[ -e "/proc/${NO_ID_PID}" ]]; do
  current_cmd=$(process_cmdline "${NO_ID_PID}")
  [[ "${current_cmd}" == "${initial_cmd}" ]] || fail no_id_pid_reused_or_changed
  sleep 30
done

NO_ID=${TRAIN_ROOT}/none
[[ -f "${NO_ID}/COMPLETE" && -f "${NO_ID}/result.json" && -f "${NO_ID}/final_model/SHA256_MANIFEST.json" ]] || fail no_id_terminal_artifacts_missing
NO_ID=${NO_ID} python3 - <<'PY' || exit 2
import json, os
from pathlib import Path
p=Path(os.environ["NO_ID"])
d=json.loads((p/"result.json").read_text())
if d.get("status") != "complete" or d.get("mode") != "none" or int(d.get("steps",-1)) != 5000:
    raise SystemExit("no-ID result terminal contract mismatch")
m=json.loads((p/"final_model"/"SHA256_MANIFEST.json").read_text())
bad=[]
for record in m:
    q=p/"final_model"/record["path"]
    if not q.is_file() or q.stat().st_size != int(record["bytes"]):
        bad.append(record["path"])
if bad:
    raise SystemExit(f"no-ID final-model manifest structure mismatch: {bad}")
PY

if pgrep -af 'train_nvarc_qwen2b_taskid_continue.py' | grep -F -- "${TRAIN_ROOT}/none" >/dev/null; then
  fail no_id_trainer_still_present_after_pid_exit
fi

[[ -e "/proc/${OLD_WRAPPER_PID}" ]] || fail obsolete_wrapper_missing
old_cmd=$(process_cmdline "${OLD_WRAPPER_PID}")
old_state=$(ps -o state= -p "${OLD_WRAPPER_PID}" | tr -d ' ')
[[ "${old_cmd}" == *"run_gh200_nvarc_qwen2b_taskid_long_continue.sh"* && "${old_state}" == T* ]] || fail obsolete_wrapper_identity_or_state_mismatch
kill -KILL "${OLD_WRAPPER_PID}"
write_state waiting_for_empty_gpu "validated no-ID; obsolete wrapper terminated"

while true; do
  compute_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
  [[ -z "${compute_pids}" ]] && break
  write_state waiting_for_empty_gpu "compute_pids=${compute_pids//$'\n'/,}"
  sleep 30
done

if systemctl is-active --quiet "${NEXT_UNIT}.service"; then
  fail next_unit_already_active
fi
write_state launching_factorized "unit=${NEXT_UNIT}"
sudo systemd-run --unit="${NEXT_UNIT}" --property=Restart=no --working-directory="${REPO}" /bin/bash "${RUNNER}"
sleep 5
systemctl is-active --quiet "${NEXT_UNIT}.service" || fail next_unit_failed_to_start
write_state factorized_launched "unit=${NEXT_UNIT}"
echo "Factorized continuation launched as ${NEXT_UNIT}.service"
