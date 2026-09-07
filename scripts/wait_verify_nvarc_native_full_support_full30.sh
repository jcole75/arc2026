#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
PYTHON=${REPO}/.venv/bin/python3
BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
PILOT=${BASE}/native_full_support_airv128_pilot5_20260904
REST=${BASE}/native_full_support_airv128_tasks6_30_fallback_recovered_20260904
FULL=${BASE}/native_full_support_airv128_full30_merged_20260904
COMPARE=${BASE}/native_full_support_airv128_full30_comparison_20260904
VERIFY=${BASE}/native_full_support_airv128_full30_independent_verification_20260904
PARENT=${BASE}/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
EXT=${BASE}/factorized_horizon_group30_extension_v128_db64_r16
FINALIZER_UNIT=arc-local3090-nvarc-native-full-support-full30-finalize-20260904.service

while [[ ! -f "${COMPARE}/COMPLETE" ]]; do
  if systemctl --user is-failed --quiet "${FINALIZER_UNIT}"; then
    echo "native full-30 comparison failed" >&2
    exit 1
  fi
  sleep 20
done

mkdir -p "${VERIFY}"
"${PYTHON}" "${REPO}/scripts/verify_nvarc_native_full_support_full30.py" \
  --full-dir "${FULL}" \
  --comparison-dir "${COMPARE}" \
  --partition-dir "${PILOT}" \
  --partition-dir "${REST}" \
  --input-analysis "${PARENT}/analysis.json" \
  --input-analysis "${EXT}/analysis.json" \
  --challenges "${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json" \
  --solutions "${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json" \
  --output-dir "${VERIFY}"

echo "Independent native full-support full-30 verification complete at $(date -Is)"
