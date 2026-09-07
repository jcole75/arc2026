#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jcole75/arc2026
DATASET_ROOT=/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced_hf
DATA=${DATASET_ROOT}/data/train
CHALLENGES=${DATASET_ROOT}/eval_holdout30/arc-agi-2_evaluation_holdout30_challenges.json
PRIOR=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/full_visible_overlap_audit_tasks31_60
OUTPUT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/full_visible_overlap_audit_arc2_holdout30
REPORT=${OUTPUT}/audit.json

while [[ ! -f "${PRIOR}/AUDIT_COMPLETE" && ! -f "${PRIOR}/OVERLAP_DETECTED" ]]; do
  sleep 60
done

TASKS="$(${ROOT}/.venv/bin/python3 -c \
  'import json,sys; print(",".join(sorted(json.load(open(sys.argv[1])))))' \
  "${CHALLENGES}")"
if [[ "$(tr '\n' ',' < "${DATASET_ROOT}/eval_holdout30/holdout_ids.txt" | sed 's/,$//')" != "${TASKS}" ]]; then
  echo "ARC-2 holdout ID list disagrees with challenge keys" >&2
  exit 3
fi

mkdir -p "${OUTPUT}"
exec >> "${OUTPUT}/driver.log" 2>&1
rm -f "${OUTPUT}/AUDIT_COMPLETE" "${OUTPUT}/OVERLAP_DETECTED"

set +e
ionice -c 3 nice -n 15 "${ROOT}/.venv/bin/python3" \
  "${ROOT}/scripts/audit_nvarc_v2_full_visible_overlap.py" \
  --data-glob "${DATA}/*.parquet" \
  --challenges "${CHALLENGES}" \
  --task-ids "${TASKS}" \
  --output "${REPORT}"
status=$?
set -e

if (( status == 0 )); then
  touch "${OUTPUT}/AUDIT_COMPLETE"
elif (( status == 2 )); then
  touch "${OUTPUT}/OVERLAP_DETECTED"
fi
exit "${status}"
