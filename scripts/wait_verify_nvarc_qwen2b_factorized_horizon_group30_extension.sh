#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
PYTHON=${REPO}/.venv/bin/python3
ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_extension_v128_db64_r16
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
VERIFIER=${REPO}/scripts/verify_nvarc_qwen2b_factorized_horizon_group30_extension.py

while [[ ! -f "${ROOT}/FRONTIER_COMPLETE" || ! -f "${ROOT}/PREFIX_AUDITS_COMPLETE" || ! -f "${ROOT}/analysis.json" ]]; do
  [[ ! -f "${ROOT}/factorized_lora2e3_plr3e2_ps8_s48/FAILED" ]] || exit 1
  sleep 20
done
"${PYTHON}" "${VERIFIER}" --root "${ROOT}" --parent "${PARENT}" \
  --solutions "${SOLUTIONS}" --output "${ROOT}/verification.json"
touch "${ROOT}/VERIFY_COMPLETE"
