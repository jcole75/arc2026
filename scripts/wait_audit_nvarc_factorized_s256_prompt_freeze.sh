#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_upper_extension_v128_db64_r16
RUN=${ROOT}/factorized_lora2e3_plr3e2_ps128_s256
OUTPUT=${ROOT}/factorized_s256_prompt_freeze_transition.json
UNIT=arc-nvarc-qwen2b-factorized-long-frontier-20260904.service

while [[ ! -f "${RUN}/prediction_audit.json" ]]; do
  [[ ! -f "${RUN}/FAILED" ]]
  [[ $(systemctl --user show "${UNIT}" -p ActiveState --value) == active ]]
  sleep 30
done
"${REPO}/.venv/bin/python3" \
  "${REPO}/scripts/audit_nvarc_factorized_prompt_freeze_transition.py" \
  --run-dir "${RUN}" --window 16 --output "${OUTPUT}"
touch "${ROOT}/PROMPT_FREEZE_AUDIT_COMPLETE"
