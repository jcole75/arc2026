#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jcole75/arc2026
DATA=/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced_hf/data/train
CHALLENGES=${ROOT}/data/arc-agi-1-5_eval_set_100_hard_challenges.json
OUTPUT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/full_visible_overlap_audit_tasks31_60
REPORT=${OUTPUT}/audit.json
TASKS=task_31,task_32,task_33,task_34,task_35,task_36,task_37,task_38,task_39,task_40,task_41,task_42,task_43,task_44,task_45,task_46,task_47,task_48,task_49,task_50,task_51,task_52,task_53,task_54,task_55,task_56,task_57,task_58,task_59,task_60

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
