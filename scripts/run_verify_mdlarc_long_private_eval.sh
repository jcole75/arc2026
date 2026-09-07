#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-mdlarc-nvarc-v2-20260902
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
VERIFY="${ROOT}/repo/verify_mdlarc_long_private_eval.py"
VERIFY_DIR="${ROOT}/verification"
MDL_UNIT=arc-mdlarc-long-private-20260902.service

mkdir -p "${VERIFY_DIR}"
exec >> "${VERIFY_DIR}/driver.log" 2>&1

while systemctl is-active --quiet "${MDL_UNIT}"; do
  sleep 30
done

if [[ -f "${VERIFY_DIR}/VERIFY_COMPLETE" ]]; then
  echo "mdlARC verification already complete"
  exit 0
fi

echo "Starting independent mdlARC verification at $(date --iso-8601=seconds)"
"${PYTHON}" "${VERIFY}" \
  --root "${ROOT}" \
  --train-run long_b192_lr4p15e3_e650_seed42 \
  --baseline-run long_b192_lr4p15e3_e650_seed42_holdout30_airv128 \
  --ttt-run long_b192_lr4p15e3_e650_seed42_holdout30_ttt1000_airv128
echo "Independent mdlARC verification complete at $(date --iso-8601=seconds)"
