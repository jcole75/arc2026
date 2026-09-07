#!/usr/bin/env bash
set -Eeuo pipefail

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
RECEIPT=${RUN_ROOT}/handoff_recovery_receipt.json

write_json() {
  local status=$1 detail=$2
  STATUS=${status} DETAIL=${detail} STATE=${STATE} RECEIPT=${RECEIPT} python3 - <<'PY'
import json, os
from datetime import datetime, timezone
from pathlib import Path

now = datetime.now(timezone.utc).isoformat()
state = {"status": os.environ["STATUS"], "detail": os.environ["DETAIL"], "updated_utc": now}
for name in ("STATE", "RECEIPT"):
    path = Path(os.environ[name])
    value = state if name == "STATE" else {
        "schema": "nvarc-qwen2b-noid-factorized-handoff-recovery-v1",
        "status": os.environ["STATUS"],
        "detail": os.environ["DETAIL"],
        "updated_utc": now,
        "original_failure": "completed trainer remained a zombie under the intentionally stopped wrapper",
        "no_id_pid": 640336,
        "old_wrapper_pid": 569537,
        "next_unit": "arc-nvarc-qwen2b-taskid-long-continue2-20260903",
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
PY
}

fail() {
  write_json failed "$1"
  echo "$1" >&2
  exit 2
}

[[ "$(sha256sum "${RUNNER}" | awk '{print $1}')" == "${EXPECTED_RUNNER_SHA256}" ]] || fail runner_hash_mismatch
[[ "$(sha256sum "${RUN_ROOT}/config.no_id_launch.json" | awk '{print $1}')" == "${EXPECTED_LAUNCH_RECEIPT_SHA256}" ]] || fail launch_receipt_hash_mismatch

NO_ID=${TRAIN_ROOT}/none python3 - <<'PY' || fail no_id_artifact_verification_failed
import hashlib, json, os
from pathlib import Path

root = Path(os.environ["NO_ID"])
result = json.loads((root / "result.json").read_text(encoding="utf-8"))
if result.get("status") != "complete" or result.get("mode") != "none" or result.get("steps") != 5000:
    raise SystemExit("terminal result contract mismatch")
for relative in ("final_model", "checkpoint-step-00005000"):
    directory = root / relative
    manifest = json.loads((directory / "SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    for record in manifest:
        path = directory / record["path"]
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise SystemExit(f"artifact structure mismatch: {path}")
        value = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                value.update(chunk)
        if value.hexdigest() != record["sha256"]:
            raise SystemExit(f"artifact mismatch: {path}")
PY

wrapper_state=$(ps -o state= -p "${OLD_WRAPPER_PID}" | tr -d ' ')
wrapper_cmd=$(tr '\0' ' ' <"/proc/${OLD_WRAPPER_PID}/cmdline" 2>/dev/null || true)
trainer_state=$(ps -o state= -p "${NO_ID_PID}" | tr -d ' ')
trainer_parent=$(ps -o ppid= -p "${NO_ID_PID}" | tr -d ' ')
[[ "${wrapper_state}" == T* && "${wrapper_cmd}" == *"run_gh200_nvarc_qwen2b_taskid_long_continue.sh"* ]] || fail old_wrapper_identity_mismatch
[[ "${trainer_state}" == Z* && "${trainer_parent}" == "${OLD_WRAPPER_PID}" ]] || fail completed_trainer_is_not_expected_zombie
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]] || fail gpu_not_empty_before_recovery

write_json validated_no_id "full hashes valid; reaping owned stopped wrapper and trainer zombie"
kill -KILL "${OLD_WRAPPER_PID}"
for _ in $(seq 1 30); do
  [[ ! -e "/proc/${NO_ID_PID}" ]] && break
  sleep 1
done
[[ ! -e "/proc/${NO_ID_PID}" && ! -e "/proc/${OLD_WRAPPER_PID}" ]] || fail owned_processes_not_reaped
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]] || fail gpu_not_empty_after_recovery
systemctl is-active --quiet "${NEXT_UNIT}.service" && fail next_unit_already_active

write_json launching_factorized "validated no-ID final model; launching unchanged runner"
sudo systemd-run \
  --unit="${NEXT_UNIT}" \
  --property=Restart=no \
  --working-directory="${REPO}" \
  /bin/bash "${RUNNER}"
sleep 10
systemctl is-active --quiet "${NEXT_UNIT}.service" || fail factorized_unit_failed_to_start
factorized_pid=$(pgrep -f "train_nvarc_qwen2b_taskid_continue.py.*${TRAIN_ROOT}/factorized.*--mode factorized" | head -n 1)
[[ -n "${factorized_pid}" ]] || fail factorized_trainer_missing
write_json factorized_launched "unit=${NEXT_UNIT}; pid=${factorized_pid}; no-ID final model fully rehashed"
echo "Recovered handoff and launched factorized trainer pid=${factorized_pid}"
