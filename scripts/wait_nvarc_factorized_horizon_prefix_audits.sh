#!/usr/bin/env bash
set -euo pipefail

REPO=/home/jcole75/arc2026
EXT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_extension_v128_db64_r16
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
AUDITOR=${REPO}/scripts/audit_nvarc_factorized_horizon_prefix.py
PYTHON=${REPO}/.venv/bin/python3
S32=${EXT}/factorized_lora2e3_plr3e2_ps8_s32
S48=${EXT}/factorized_lora2e3_plr3e2_ps8_s48
S64=${PARENT}/factorized_lora2e3_plr3e2_ps8_s64

for run in "${S32}" "${S48}" "${S64}"; do
  while [[ ! -f "${run}/COMPLETE" || ! -f "${run}/prediction_audit.json" ]]; do
    [[ ! -f "${run}/FAILED" ]] || { echo "failed arm: ${run}" >&2; exit 1; }
    sleep 20
  done
done

"${PYTHON}" "${AUDITOR}" --short-dir "${S32}" --long-dir "${S48}" \
  --output "${EXT}/factorized_horizon_prefix_s32_s48.json"
"${PYTHON}" "${AUDITOR}" --short-dir "${S48}" --long-dir "${S64}" \
  --output "${EXT}/factorized_horizon_prefix_s48_s64.json"
"${PYTHON}" "${AUDITOR}" --short-dir "${S32}" --long-dir "${S64}" \
  --output "${EXT}/factorized_horizon_prefix_s32_s64.json"
touch "${EXT}/PREFIX_AUDITS_COMPLETE"
