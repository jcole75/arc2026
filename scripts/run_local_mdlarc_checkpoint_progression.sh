#!/usr/bin/env bash
set -uo pipefail

cd /home/jcole75/arc2026

REMOTE=ubuntu@192.222.56.189
REMOTE_ROOT=/lambda/nfs/east-3/arc2026-mdlarc-nvarc-v2-20260902
LOCAL_ROOT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
LOCAL_REPO="${LOCAL_ROOT}/repo"
LOCAL_DATA="${LOCAL_ROOT}/data"
CHECKPOINTS="${LOCAL_ROOT}/checkpoints"
RUNS="${LOCAL_ROOT}/runs"
PYTHON=/home/jcole75/arc2026/.venv/bin/python3
UPDATE_FRONTIER=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/batch_frontier5_u64_v4_r16/FRONTIER_COMPLETE
DECODE_FRONTIER=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/inputonly_decode_frontier3_v128/VERIFY_COMPLETE
EPOCHS=(50 100 200 300 400 500 600 650)

mkdir -p "${LOCAL_ROOT}" "${LOCAL_REPO}" "${LOCAL_DATA}" "${CHECKPOINTS}" "${RUNS}"
exec >> "${LOCAL_ROOT}/driver.log" 2>&1

# Keep the 3090 for the update-matched NVARC frontier first.
while [[ ! -f "${UPDATE_FRONTIER}" ]]; do
  sleep 30
done
while [[ ! -f "${DECODE_FRONTIER}" ]]; do
  sleep 30
done
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

echo "Staging mdlARC evaluation code and label-safe holdout at $(date --iso-8601=seconds)"
rsync -az --exclude='.git/' --exclude='__pycache__/' \
  "${REMOTE}:${REMOTE_ROOT}/repo/" "${LOCAL_REPO}/"
if ! rg -q '^def collate_examples_padded' "${LOCAL_REPO}/src/common.py"; then
  patch --batch --forward -d "${LOCAL_REPO}" -p1 \
    < /home/jcole75/arc2026/scripts/patches/mdlarc_padded_ttt.patch
fi
rsync -az \
  "${REMOTE}:${REMOTE_ROOT}/data/nvarc_v2_base_privateids_holdout30/holdout30_challenges.json" \
  "${REMOTE}:${REMOTE_ROOT}/data/nvarc_v2_base_privateids_holdout30/holdout30_solutions.json" \
  "${REMOTE}:${REMOTE_ROOT}/data/nvarc_v2_base_privateids_holdout30/manifest.json" \
  "${LOCAL_DATA}/"

CHALLENGES="${LOCAL_DATA}/holdout30_challenges.json"
SOLUTIONS="${LOCAL_DATA}/holdout30_solutions.json"
TASKS="$(${PYTHON} -c 'import json,sys; print(",".join(sorted(json.load(open(sys.argv[1])))[:10]))' "${CHALLENGES}")"

export PYTHONUNBUFFERED=1
export MDLARC_DISABLE_MODEL_COMPILE=1
export MDLARC_DISABLE_OPTIMIZER_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for epoch in "${EPOCHS[@]}"; do
  printf -v checkpoint_name 'model.epoch%03d.pt' "${epoch}"
  remote_checkpoint="${REMOTE_ROOT}/runs/long_b192_lr4p15e3_e650_seed42/${checkpoint_name}"
  checkpoint="${CHECKPOINTS}/${checkpoint_name}"
  checkpoint_receipt="${checkpoint}.sha256"
  while ! ssh -o BatchMode=yes "${REMOTE}" test -s "${remote_checkpoint}"; do
    if ssh -o BatchMode=yes "${REMOTE}" test -f "${REMOTE_ROOT}/runs/long_b192_lr4p15e3_e650_seed42/FAILED"; then
      echo "Remote mdlARC training failed before epoch ${epoch}" >&2
      exit 2
    fi
    if ssh -o BatchMode=yes "${REMOTE}" test -f "${REMOTE_ROOT}/runs/long_b192_lr4p15e3_e650_seed42/COMPLETE"; then
      echo "Completed remote training lacks expected checkpoint epoch ${epoch}" >&2
      exit 2
    fi
    sleep 60
  done
  # A valid local receipt makes service restarts cheap. Otherwise, a prior
  # interrupted rsync may have left a nonempty partial destination, so compare
  # hashes and resume/replace it as needed. Require the remote digest to remain
  # stable across the copy so a checkpoint still being written cannot be
  # accepted accidentally.
  local_sha=""
  receipt_sha=""
  if [[ -s "${checkpoint}" ]]; then
    local_sha="$(sha256sum "${checkpoint}" | awk '{print $1}')"
  fi
  if [[ -s "${checkpoint_receipt}" ]]; then
    receipt_sha="$(awk '{print $1}' "${checkpoint_receipt}")"
  fi
  if [[ -n "${local_sha}" && "${local_sha}" == "${receipt_sha}" ]]; then
    remote_sha="${local_sha}"
  else
    while true; do
    remote_sha_before="$(ssh -o BatchMode=yes "${REMOTE}" sha256sum "${remote_checkpoint}" | awk '{print $1}')"
    if [[ "${remote_sha_before}" != "${local_sha}" ]]; then
      rsync -az --partial "${REMOTE}:${remote_checkpoint}" "${checkpoint}"
      local_sha="$(sha256sum "${checkpoint}" | awk '{print $1}')"
    fi
    remote_sha_after="$(ssh -o BatchMode=yes "${REMOTE}" sha256sum "${remote_checkpoint}" | awk '{print $1}')"
    if [[ "${remote_sha_before}" == "${remote_sha_after}" && "${remote_sha_after}" == "${local_sha}" ]]; then
      remote_sha="${remote_sha_after}"
      break
    fi
    echo "Checkpoint epoch ${epoch} changed or mismatched during transfer; retrying" >&2
    sleep 10
    done
  fi
  printf '%s  %s\n' "${local_sha}" "$(basename "${checkpoint}")" > "${checkpoint_receipt}"

  baseline="${RUNS}/epoch${epoch}_holdout30_airv32"
  if [[ ! -f "${baseline}/COMPLETE" ]]; then
    # Recheck ownership before each missing evaluation; completed epochs must
    # remain cheap to audit after a worker restart.
    while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
      sleep 30
    done
    "${PYTHON}" "${LOCAL_REPO}/ttt_airv.py" \
      --checkpoint "${checkpoint}" \
      --challenges "${CHALLENGES}" \
      --solutions "${SOLUTIONS}" \
      --run-dir "${baseline}" \
      --ttt-steps 0 \
      --ttt-batch-size 32 \
      --airv-views 32 \
      --eval-batch-size 32 \
      --seed 42 || echo "AIRV32 failed for epoch ${epoch}; continuing" >&2
  fi

  ttt="${RUNS}/epoch${epoch}_first10_ttt100_airv32"
  if [[ ! -f "${ttt}/COMPLETE" ]]; then
    while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
      sleep 30
    done
    "${PYTHON}" "${LOCAL_REPO}/ttt_airv.py" \
      --checkpoint "${checkpoint}" \
      --challenges "${CHALLENGES}" \
      --solutions "${SOLUTIONS}" \
      --run-dir "${ttt}" \
      --task-ids "${TASKS}" \
      --ttt-steps 100 \
      --ttt-batch-size 32 \
      --ttt-max-augments 300 \
      --ttt-normuon-lr 0.0001 \
      --ttt-adamw-lr 0.0001 \
      --ttt-ema-rate 0.999 \
      --airv-views 32 \
      --eval-batch-size 32 \
      --seed 42 || echo "TTT100+AIRV32 failed for epoch ${epoch}; continuing" >&2
  fi
done

if ! "${PYTHON}" scripts/verify_mdlarc_checkpoint_progression.py --root "${LOCAL_ROOT}"; then
  echo "mdlARC checkpoint progression verification failed" >&2
  exit 2
fi

echo "mdlARC checkpoint progression terminal at $(date --iso-8601=seconds)"
