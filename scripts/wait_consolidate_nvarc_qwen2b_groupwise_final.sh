#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
LONG_ROOT=${ROOT}/runs/long_continue_b128_s5000_all32
FRONTIER_ROOT=${LONG_ROOT}/groupwise_support_strata_adaptive_selected_airv128
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
CONSOLIDATOR=${ROOT}/repo/consolidate_nvarc_qwen2b_groupwise_final.py
MDL=/lambda/nfs/east-3/arc2026-mdlarc-nvarc-v2-20260902/verification/final_verification.json
LONG=${LONG_ROOT}/verification/final_verification.json
SELECTION=${ROOT}/receipts/groupwise_horizon/selection.json
FRONTIER=${FRONTIER_ROOT}/verification/final_verification.json
NATIVE=${ROOT}/receipts/native_full_support_full30/verification.json
PRIVATE_STAGING=${ROOT}/receipts/private_groupwise_replay/staging.json
LOCAL_EVIDENCE=${ROOT}/receipts/local_taskid_evidence/bundle.json
CHECKPOINT1000=${LONG_ROOT}/checkpoint1000_freshid_dev10_group10_s256_airv128_gh200b/verification.json
CHECKPOINT2000=${LONG_ROOT}/checkpoint2000_freshid_dev10_group10_s256_airv128_gh200b/verification.json
OUTPUT=${LONG_ROOT}/final_groupwise_consolidation

for path in "${CONSOLIDATOR}" "${MDL}" "${NATIVE}" "${PRIVATE_STAGING}" "${LOCAL_EVIDENCE}" "${CHECKPOINT1000}"; do
  [[ -f ${path} ]] || { echo "missing immutable consolidation input: ${path}" >&2; exit 1; }
done
while [[ ! -f ${LONG_ROOT}/verification/VERIFY_COMPLETE || ! -f ${ROOT}/receipts/groupwise_horizon/TRANSFER_COMPLETE || ! -f ${FRONTIER_ROOT}/verification/VERIFY_COMPLETE || ! -f ${LONG_ROOT}/checkpoint2000_freshid_dev10_group10_s256_airv128_gh200b/VERIFY_COMPLETE ]]; do
  sleep 30
done
"${PYTHON}" "${CONSOLIDATOR}" \
  --mdl-verification "${MDL}" \
  --long-verification "${LONG}" \
  --horizon-selection "${SELECTION}" \
  --frontier-verification "${FRONTIER}" \
  --native-full-support-verification "${NATIVE}" \
  --private-staging "${PRIVATE_STAGING}" \
  --local-evidence "${LOCAL_EVIDENCE}" \
  --checkpoint-verification "${CHECKPOINT1000}" \
  --checkpoint-verification "${CHECKPOINT2000}" \
  --output-root "${OUTPUT}"
