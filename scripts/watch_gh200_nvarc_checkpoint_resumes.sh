#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
LONG_ROOT=${ROOT}/runs/long_continue_b128_s5000_all32
GATE_ROOT=${LONG_ROOT}/checkpoint_early_gates_seen_task_heldout_pair_airv32
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
VERIFIER=${ROOT}/repo/verify_nvarc_qwen2b_checkpoint_resume.py
TRAINER_SERVICE=arc-nvarc-qwen2b-taskid-long-continue2-20260903.service

for step in 1000 2000; do
  gate=${GATE_ROOT}/step_$(printf '%04d' "${step}")
  while [[ ! -f ${gate}/GATE_PASSED ]]; do
    [[ ! -f ${gate}/GATE_STOPPED ]]
    sleep 15
  done
  while ! systemctl is-active --quiet "${TRAINER_SERVICE}" || \
    ! "${PYTHON}" -c 'import json,sys; expected=int(sys.argv[3]); raise SystemExit(0 if all(int(json.load(open(path)).get("start_step",-1))==expected for path in sys.argv[1:3]) else 1)' \
      "${LONG_ROOT}/train/factorized/config.json" "${LONG_ROOT}/train/factorized/progress.json" "${step}"; do
    sleep 15
  done
  "${PYTHON}" "${VERIFIER}" --long-root "${LONG_ROOT}" --step "${step}" \
    --trainer-service "${TRAINER_SERVICE}" --output "${gate}/resume_verification.json"
  touch "${gate}/RESUME_VERIFY_COMPLETE"
done

touch "${GATE_ROOT}/RESUME_VERIFICATIONS_COMPLETE"
