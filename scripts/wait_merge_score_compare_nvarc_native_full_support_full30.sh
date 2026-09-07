#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
PYTHON=${REPO}/.venv/bin/python3
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json
MERGER=${REPO}/scripts/merge_nvarc_prediction_partitions.py
AUDITOR=${REPO}/scripts/audit_nvarc_notebook_prediction_only.py
SCORER=${REPO}/scripts/score_nvarc_notebook_prediction.py
COMPARATOR=${REPO}/scripts/compare_nvarc_native_full_support_pilot.py
PILOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_pilot5_20260904
REST=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_tasks6_30_fallback_recovered_20260904
FULL=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_full30_merged_20260904
COMPARE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_full30_comparison_20260904
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
EXT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_extension_v128_db64_r16
TASKS=task_1,task_2,task_3,task_4,task_5,task_6,task_7,task_8,task_9,task_10,task_11,task_12,task_13,task_14,task_15,task_16,task_17,task_18,task_19,task_20,task_21,task_22,task_23,task_24,task_25,task_26,task_27,task_28,task_29,task_30

while [[ ! -f "${REST}/COMPLETE" ]]; do
  if [[ -s "${REST}/RUNNER_EXIT_CODE" ]] && [[ "$(<"${REST}/RUNNER_EXIT_CODE")" != 0 ]]; then
    echo "native full-support tasks6-30 failed" >&2
    exit 1
  fi
  sleep 20
done
[[ -f "${PILOT}/COMPLETE" && -f "${PARENT}/VERIFY_COMPLETE" && -f "${EXT}/VERIFY_COMPLETE" ]]
(cd "${PILOT}" && sha256sum -c --quiet SHA256SUMS)
(cd "${REST}" && sha256sum -c --quiet SHA256SUMS)

mkdir -p "${FULL}" "${COMPARE}"
"${PYTHON}" "${MERGER}" \
  --run-dir "${PILOT}" \
  --run-dir "${REST}" \
  --output-dir "${FULL}" \
  --challenges "${CHALLENGES}" \
  --expected-task-ids "${TASKS}"
touch "${FULL}/PREDICTION_COMPLETE"
"${PYTHON}" "${AUDITOR}" --run-dir "${FULL}" --challenges "${CHALLENGES}" \
  --output "${FULL}/prediction_audit.json"
touch "${FULL}/PREDICTION_VERIFIED"
"${PYTHON}" "${SCORER}" --run-dir "${FULL}" \
  --prediction-audit "${FULL}/prediction_audit.json" --solutions "${SOLUTIONS}" \
  --output "${FULL}/score.json"
date -Is >"${FULL}/COMPLETE"
full_manifest=$(mktemp /tmp/nvarc-native-full-support-full30-sha256.XXXXXX)
(
  cd "${FULL}"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"${full_manifest}"
)
mv "${full_manifest}" "${FULL}/SHA256SUMS"
(cd "${FULL}" && sha256sum -c --quiet SHA256SUMS)

"${PYTHON}" "${COMPARATOR}" \
  --native-score "${FULL}/score.json" \
  --native-summary "${FULL}/summary.json" \
  --native-gpu-samples "${PILOT}/gpu_samples.csv" \
  --native-gpu-samples "${REST}/gpu_samples.csv" \
  --native-log "${PILOT}/run.log" \
  --native-log "${REST}/run.log" \
  --input-analysis "${PARENT}/analysis.json" \
  --input-analysis "${EXT}/analysis.json" \
  --output "${COMPARE}/comparison.json" \
  --markdown-output "${COMPARE}/comparison.md"
date -Is >"${COMPARE}/COMPLETE"
compare_manifest=$(mktemp /tmp/nvarc-native-full-support-full30-comparison-sha256.XXXXXX)
(
  cd "${COMPARE}"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"${compare_manifest}"
)
mv "${compare_manifest}" "${COMPARE}/SHA256SUMS"
(cd "${COMPARE}" && sha256sum -c --quiet SHA256SUMS)
echo "Verified native full-support full30 merge and comparison complete at $(date -Is)"
