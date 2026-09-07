#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
PYTHON=${REPO}/.venv/bin/python3
COMPARE=${REPO}/scripts/compare_nvarc_native_full_support_pilot.py
NATIVE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_pilot5_20260904
PARENT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16
EXT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/factorized_horizon_group30_extension_v128_db64_r16
OUTPUT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/native_full_support_airv128_pilot5_comparison_20260904

while [[ ! -f "${NATIVE}/COMPLETE" ]]; do
  if [[ -s "${NATIVE}/RUNNER_EXIT_CODE" ]] && [[ "$(<"${NATIVE}/RUNNER_EXIT_CODE")" != 0 ]]; then
    echo "native full-support pilot failed" >&2
    exit 1
  fi
  sleep 20
done
while [[ ! -f "${EXT}/FRONTIER_COMPLETE" || ! -f "${EXT}/PREFIX_AUDITS_COMPLETE" || ! -f "${EXT}/analysis.json" ]]; do
  [[ ! -f "${EXT}/factorized_lora2e3_plr3e2_ps8_s48/FAILED" ]] || {
    echo "factorized 48-step arm failed" >&2
    exit 1
  }
  sleep 20
done

(cd "${NATIVE}" && sha256sum -c --quiet SHA256SUMS)
[[ -f "${PARENT}/VERIFY_COMPLETE" ]]
mkdir -p "${OUTPUT}"
"${PYTHON}" "${COMPARE}" \
  --native-score "${NATIVE}/score.json" \
  --native-summary "${NATIVE}/summary.json" \
  --native-gpu-samples "${NATIVE}/gpu_samples.csv" \
  --native-log "${NATIVE}/run.log" \
  --input-analysis "${PARENT}/analysis.json" \
  --input-analysis "${EXT}/analysis.json" \
  --output "${OUTPUT}/comparison.json" \
  --markdown-output "${OUTPUT}/comparison.md"
date -Is >"${OUTPUT}/COMPLETE"
manifest=$(mktemp /tmp/nvarc-native-full-support-comparison-sha256.XXXXXX)
(
  cd "${OUTPUT}"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"${manifest}"
)
mv "${manifest}" "${OUTPUT}/SHA256SUMS"
(cd "${OUTPUT}" && sha256sum -c --quiet SHA256SUMS)
echo "Verified native/full-support comparison complete at $(date -Is)"
