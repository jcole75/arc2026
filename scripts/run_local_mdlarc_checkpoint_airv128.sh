#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )) || [[ ! "$1" =~ ^[0-9]+$ ]]; then
  echo "usage: $0 EPOCH" >&2
  exit 2
fi

EPOCH=$1
ROOT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
REPO="${ROOT}/repo"
CHECKPOINT="$(printf '%s/checkpoints/model.epoch%03d.pt' "${ROOT}" "${EPOCH}")"
RUN="${ROOT}/runs/epoch${EPOCH}_holdout30_airv128"
PYTHON=/home/jcole75/arc2026/.venv/bin/python3

if [[ ! -s "${CHECKPOINT}" || ! -s "${CHECKPOINT}.sha256" ]]; then
  echo "missing verified checkpoint or receipt: ${CHECKPOINT}" >&2
  exit 2
fi
mkdir -p "${RUN}"
exec >> "${RUN}/driver.log" 2>&1

if [[ -f "${RUN}/COMPLETE" ]]; then
  echo "AIRV128 epoch ${EPOCH} already complete"
  exit 0
fi
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

export PYTHONUNBUFFERED=1
export MDLARC_DISABLE_MODEL_COMPILE=1
export MDLARC_DISABLE_OPTIMIZER_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${PYTHON}" "${REPO}/ttt_airv.py" \
  --checkpoint "${CHECKPOINT}" \
  --challenges "${ROOT}/data/holdout30_challenges.json" \
  --solutions "${ROOT}/data/holdout30_solutions.json" \
  --run-dir "${RUN}" \
  --ttt-steps 0 \
  --ttt-batch-size 32 \
  --airv-views 128 \
  --eval-batch-size 32 \
  --seed 42

"${PYTHON}" /home/jcole75/arc2026/scripts/verify_mdlarc_checkpoint_airv128.py \
  --root "${ROOT}" \
  --epoch "${EPOCH}"
