#!/usr/bin/env bash
set -Eeuo pipefail

UPPER=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_upper_extension_v128_db64_r16
NOID=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/noid_horizon_group30_upper_extension_v128_db64_r16
NOID_ADAPTIVE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/noid_horizon_group30_adaptive_extension_v128_db64_r16
TRAIN_UNIT=arc-nvarc-qwen2b-factorized-long-frontier-20260904.service
NOID_UNIT=arc-nvarc-qwen2b-noid-long-frontier-20260904.service

while [[ ! -f "${UPPER}/HORIZON_EXTENSION_REQUIRED" && ! -f "${UPPER}/HORIZON_SELECTION_COMPLETE" ]]; do
  [[ ! -f "${UPPER}/FAILED" ]]
  state=$(systemctl --user show "${TRAIN_UNIT}" -p ActiveState --value)
  [[ ${state} == active ]] || { echo "upper frontier stopped before selection: ${state}" >&2; exit 1; }
  sleep 30
done

while [[ ! -f "${NOID}/VERIFY_COMPLETE" ]]; do
  [[ ! -f "${NOID}/FAILED" ]]
  state=$(systemctl --user show "${NOID_UNIT}" -p ActiveState --value)
  [[ ${state} == active ]] || { echo "no-ID frontier stopped before verification: ${state}" >&2; exit 1; }
  sleep 30
done

if [[ -f "${NOID}/HORIZON_EXTENSION_REQUIRED" ]]; then
  while [[ ! -f "${NOID_ADAPTIVE}/VERIFY_COMPLETE" ]]; do
    [[ ! -f "${NOID_ADAPTIVE}/FAILED" ]]
    sleep 30
  done
  endpoint=$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["endpoint_bracketed"]).lower())' "${NOID_ADAPTIVE}/verification.json")
  [[ ${endpoint} == true ]] || { echo "no-ID horizon remains unbracketed at 4096" >&2; exit 1; }
else
  [[ -f "${NOID}/HORIZON_SELECTION_COMPLETE" ]]
fi

if [[ -f "${UPPER}/HORIZON_SELECTION_COMPLETE" ]]; then
  echo "Upper frontier bracketed the horizon; adaptive extension is not required."
  exit 0
fi

exec /home/jcole75/arc2026/scripts/run_local_nvarc_qwen2b_factorized_horizon_group30_adaptive_extension.sh
