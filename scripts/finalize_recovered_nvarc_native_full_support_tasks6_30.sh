#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
PYTHON=${REPO}/.venv/bin/python3
BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
SOURCE=${BASE}/native_full_support_airv128_tasks6_30_20260904
OUTPUT=${BASE}/native_full_support_airv128_tasks6_30_fallback_recovered_20260904
CHALLENGES=${REPO}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
SOLUTIONS=${REPO}/data/arc-agi-1-5_eval_set_100_hard_solutions.json

"${PYTHON}" "${REPO}/scripts/recover_nvarc_completed_fallback_partition.py" \
  --source-dir "${SOURCE}" \
  --output-dir "${OUTPUT}" \
  --challenges "${CHALLENGES}" \
  --expected-updates 256 \
  --expected-decode-batches 4

touch "${OUTPUT}/PREDICTION_COMPLETE"
"${PYTHON}" "${REPO}/scripts/audit_nvarc_notebook_prediction_only.py" \
  --run-dir "${OUTPUT}" \
  --challenges "${CHALLENGES}" \
  --output "${OUTPUT}/prediction_audit.json"
touch "${OUTPUT}/PREDICTION_VERIFIED"

# This is the first label read in the recovery process and happens only after
# the recovered prediction partition has passed the prediction-only audit.
"${PYTHON}" "${REPO}/scripts/score_nvarc_notebook_prediction.py" \
  --run-dir "${OUTPUT}" \
  --prediction-audit "${OUTPUT}/prediction_audit.json" \
  --solutions "${SOLUTIONS}" \
  --output "${OUTPUT}/score.json"

nvidia-smi -q -x >"${OUTPUT}/GPU_AFTER.xml"
date -Is >"${OUTPUT}/COMPLETE"
manifest=$(mktemp /tmp/nvarc-qwen2b-full-support-recovered-sha256.XXXXXX)
(
  cd "${OUTPUT}"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"${manifest}"
)
mv "${manifest}" "${OUTPUT}/SHA256SUMS"
(cd "${OUTPUT}" && sha256sum -c --quiet SHA256SUMS)
echo "Recovered native full-support tasks6-30 partition sealed at $(date -Is)"
