#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
RUN_GLOB="${ROOT}/runs/long_continue_b*_s5000_all32"
VERIFIER="${ROOT}/repo/verify_nvarc_qwen2b_taskid_long_continue.py"

while ! compgen -G "${RUN_GLOB}/LONG_CONTINUE_COMPLETE" >/dev/null; do
  sleep 30
done
run_root="$(dirname "$(compgen -G "${RUN_GLOB}/LONG_CONTINUE_COMPLETE" | sort | tail -n 1)")"
mkdir -p "${run_root}/verification"
exec >> "${run_root}/verification/driver.log" 2>&1
"${PYTHON}" "${VERIFIER}" --root "${run_root}"
