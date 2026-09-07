#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

ROOT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
REPO="${ROOT}/repo_task_embedding_only"
PYTHON=/home/jcole75/arc2026/.venv/bin/python3
ADAMW_LR=${1:-0.0001}
case "${ADAMW_LR}" in
  0.0001) RUN_NAME=epoch500_task_embedding_only_ttt1000_airv128 ;;
  0.001) RUN_NAME=epoch500_task_embedding_only_ttt1000_lr1e3_airv128 ;;
  *) echo "Unsupported prespecified task-embedding LR: ${ADAMW_LR}" >&2; exit 2 ;;
esac
RUN="${ROOT}/diagnostics/${RUN_NAME}"
TASKS="$(${PYTHON} -c 'import json,sys; print(",".join(sorted(json.load(open(sys.argv[1])))[:10]))' "${ROOT}/data/holdout30_challenges.json")"

mkdir -p "${RUN}"
exec >> "${RUN}/driver.log" 2>&1

if [[ ! -f "${RUN}/VERIFY_COMPLETE" ]]; then
  while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
    sleep 15
  done
  export PYTHONUNBUFFERED=1
  export MDLARC_DISABLE_MODEL_COMPILE=1
  export MDLARC_DISABLE_OPTIMIZER_COMPILE=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  "${PYTHON}" "${REPO}/ttt_airv.py" \
    --checkpoint "${ROOT}/checkpoints/model.epoch500.pt" \
    --challenges "${ROOT}/data/holdout30_challenges.json" \
    --solutions "${ROOT}/data/holdout30_solutions.json" \
    --run-dir "${RUN}" \
    --task-ids "${TASKS}" \
    --ttt-steps 1000 \
    --ttt-batch-size 32 \
    --ttt-max-augments 300 \
    --ttt-normuon-lr 0.0001 \
    --ttt-adamw-lr "${ADAMW_LR}" \
    --ttt-ema-rate 0.999 \
    --ttt-train-scope task_embedding \
    --airv-views 128 \
    --eval-batch-size 32 \
    --seed 42
  "${PYTHON}" scripts/verify_mdlarc_task_embedding_only_control.py \
    --root "${ROOT}" --run-dir "${RUN}" --evaluator "${REPO}/ttt_airv.py" \
    --adamw-lr "${ADAMW_LR}"
fi

echo "mdlARC task-embedding-only control verified at $(date --iso-8601=seconds)"
