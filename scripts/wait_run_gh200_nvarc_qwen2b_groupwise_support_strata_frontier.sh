#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
SELECTION=${ROOT}/receipts/groupwise_horizon/selection.json
SELECTION_MARKER=${ROOT}/receipts/groupwise_horizon/TRANSFER_COMPLETE
LONG_VERIFY=${ROOT}/runs/long_continue_b128_s5000_all32/verification/VERIFY_COMPLETE
DRIVER=${ROOT}/repo/run_gh200_nvarc_qwen2b_groupwise_support_strata_frontier.sh

while [[ ! -f "${SELECTION_MARKER}" || ! -f "${LONG_VERIFY}" ]]; do
  sleep 30
done

exec "${DRIVER}" "${SELECTION}" adaptive_selected
