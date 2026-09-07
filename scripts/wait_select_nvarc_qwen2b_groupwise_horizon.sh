#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
PARENT=${BASE}/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
LOWER=${BASE}/factorized_horizon_group30_extension_v128_db64_r16
UPPER=${BASE}/factorized_horizon_group30_upper_extension_v128_db64_r16
SELECTOR=${REPO}/scripts/select_nvarc_qwen2b_groupwise_horizon.py
OUTPUT=${UPPER}/horizon_selection.json
TRAIN_UNIT=arc-nvarc-qwen2b-factorized-long-frontier-20260904.service

while [[ ! -f "${UPPER}/VERIFY_COMPLETE" ]]; do
  [[ ! -f "${UPPER}/FAILED" ]]
  state=$(systemctl --user show "${TRAIN_UNIT}" -p ActiveState --value)
  [[ ${state} == active ]] || {
    echo "training unit stopped before upper frontier verification: ${state}" >&2
    exit 1
  }
  sleep 30
done

"${REPO}/.venv/bin/python3" "${SELECTOR}" \
  --parent-root "${PARENT}" --lower-root "${LOWER}" --upper-root "${UPPER}" \
  --output "${OUTPUT}"
status=$("${REPO}/.venv/bin/python3" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "${OUTPUT}")
if [[ ${status} == verified ]]; then
  touch "${UPPER}/HORIZON_SELECTION_COMPLETE"
elif [[ ${status} == needs_extension ]]; then
  touch "${UPPER}/HORIZON_EXTENSION_REQUIRED"
else
  echo "unexpected horizon selection status: ${status}" >&2
  exit 1
fi
