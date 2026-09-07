#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ ! "$1" =~ ^[0-9]+$ ]]; then
  echo "usage: $0 EPOCH [first10|full]" >&2
  exit 2
fi

EPOCH=$1
PANEL=${2:-first10}
if [[ "${PANEL}" != first10 && "${PANEL}" != full ]]; then
  echo "panel must be first10 or full" >&2
  exit 2
fi
ROOT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
REPO="${MDLARC_EVAL_REPO:-${ROOT}/repo}"
CHECKPOINT="$(printf '%s/checkpoints/model.epoch%03d.pt' "${ROOT}" "${EPOCH}")"
if [[ "${PANEL}" == first10 ]]; then
  RUN="${ROOT}/runs/epoch${EPOCH}_first10_ttt1000_airv128"
else
  RUN="${ROOT}/runs/epoch${EPOCH}_holdout30_ttt1000_airv128"
fi
PYTHON=/home/jcole75/arc2026/.venv/bin/python3

if [[ ! -s "${CHECKPOINT}" || ! -s "${CHECKPOINT}.sha256" ]]; then
  echo "missing verified checkpoint or receipt: ${CHECKPOINT}" >&2
  exit 2
fi
mkdir -p "${RUN}"
exec >> "${RUN}/driver.log" 2>&1

if [[ -f "${RUN}/VERIFY_COMPLETE" ]]; then
  echo "TTT1000+AIRV128 epoch ${EPOCH} already verified"
  exit 0
fi
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

task_args=()
if [[ "${PANEL}" == first10 ]]; then
  TASKS="$(${PYTHON} -c 'import json,sys; print(",".join(sorted(json.load(open(sys.argv[1])))[:10]))' "${ROOT}/data/holdout30_challenges.json")"
  task_args=(--task-ids "${TASKS}")
fi
export PYTHONUNBUFFERED=1
export MDLARC_DISABLE_MODEL_COMPILE=1
export MDLARC_DISABLE_OPTIMIZER_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${PYTHON}" "${REPO}/ttt_airv.py" \
  --checkpoint "${CHECKPOINT}" \
  --challenges "${ROOT}/data/holdout30_challenges.json" \
  --solutions "${ROOT}/data/holdout30_solutions.json" \
  --run-dir "${RUN}" \
  "${task_args[@]}" \
  --ttt-steps 1000 \
  --ttt-batch-size 32 \
  --ttt-max-augments 300 \
  --ttt-normuon-lr 0.0001 \
  --ttt-adamw-lr 0.0001 \
  --ttt-ema-rate 0.999 \
  --airv-views 128 \
  --eval-batch-size 32 \
  --seed 42

"${PYTHON}" /home/jcole75/arc2026/scripts/verify_mdlarc_checkpoint_airv128.py \
  --root "${ROOT}" \
  --epoch "${EPOCH}" \
  --ttt-steps 1000 \
  --panel "${PANEL}" \
  ${MDLARC_REQUIRE_TASK_RNG:+--require-task-rng}
