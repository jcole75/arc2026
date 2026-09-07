#!/usr/bin/env bash
set -Eeuo pipefail

UPPER=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_upper_extension_v128_db64_r16
TRAIN_UNIT=arc-nvarc-qwen2b-factorized-long-frontier-20260904.service

while [[ ! -f "${UPPER}/VERIFY_COMPLETE" ]]; do
  [[ ! -f "${UPPER}/FAILED" ]]
  [[ ! -f "${UPPER}/RECOVERY_FAILED" ]]
  state=$(systemctl --user show "${TRAIN_UNIT}" -p ActiveState --value)
  if [[ ${state} != active && ! -f "${UPPER}/FRONTIER_COMPLETE" ]]; then
    echo "factorized upper frontier stopped before predictions finalized: ${state}" >&2
    exit 1
  fi
  sleep 30
done

exec /home/jcole75/arc2026/scripts/run_local_nvarc_qwen2b_noid_horizon_group30_upper_extension.sh
