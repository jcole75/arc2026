#!/usr/bin/env bash
set -euo pipefail

SOURCE_DATA=/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced_hf
SOURCE_MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
FRONTIER_COMPLETE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/batch_frontier5_e64_v4_r16/VERIFY_COMPLETE
FRONTIER_UNIT=arc-nvarc-qwen2b-task-id-batch-frontier5-20260903.service
REMOTE=ubuntu@192.222.56.189
REMOTE_ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
RECEIPT_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/gh200_staging

while systemctl --user is-active --quiet "${FRONTIER_UNIT}"; do
  sleep 10
done
if [[ ! -f "${FRONTIER_COMPLETE}" ]]; then
  echo "Refusing to stage: batch frontier was not independently verified" >&2
  exit 2
fi

mkdir -p "${RECEIPT_ROOT}"
ssh -o BatchMode=yes "${REMOTE}" "mkdir -p '${REMOTE_ROOT}/data' '${REMOTE_ROOT}/model' '${REMOTE_ROOT}/receipts' && df -h '${REMOTE_ROOT}'"

rsync -a --partial --info=progress2 \
  "${SOURCE_DATA}/" \
  "${REMOTE}:${REMOTE_ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/"
rsync -a --partial --info=progress2 \
  "${SOURCE_MODEL}/" \
  "${REMOTE}:${REMOTE_ROOT}/model/step17800-bfloat16/"

(
  cd "${SOURCE_DATA}"
  find . -type f -print0 | sort -z | xargs -0 sha256sum
) > "${RECEIPT_ROOT}/data.sha256"
(
  cd "${SOURCE_MODEL}"
  find . -type f -print0 | sort -z | xargs -0 sha256sum
) > "${RECEIPT_ROOT}/model.sha256"

rsync -a "${RECEIPT_ROOT}/data.sha256" "${RECEIPT_ROOT}/model.sha256" "${REMOTE}:${REMOTE_ROOT}/receipts/"
ssh -o BatchMode=yes "${REMOTE}" "set -e; cd '${REMOTE_ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf'; sha256sum -c '${REMOTE_ROOT}/receipts/data.sha256'; cd '${REMOTE_ROOT}/model/step17800-bfloat16'; sha256sum -c '${REMOTE_ROOT}/receipts/model.sha256'; touch '${REMOTE_ROOT}/receipts/STAGING_COMPLETE'"
touch "${RECEIPT_ROOT}/STAGING_COMPLETE"
echo "Verified dataset and model staging at $(date --iso-8601=seconds)"
