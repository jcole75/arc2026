#!/usr/bin/env bash
set -uo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
TRAINER="${ROOT}/repo/train_nvarc_qwen2b_taskid_continue.py"
ANALYZER="${ROOT}/repo/analyze_nvarc_qwen2b_lr_probes.py"
MODEL="${ROOT}/model/step17800-bfloat16"
DATA_GLOB="${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/data/train/*.parquet"
DATA_INDEX="${ROOT}/data_index_first24.json"
DATASET_CACHE="${ROOT}/cache/datasets"
MEMORY_ROOT="${ROOT}/runs/memory_frontier_first24"
MEMORY_COMPLETE="${MEMORY_ROOT}/PROBES_COMPLETE"

while [[ ! -f "${MEMORY_COMPLETE}" ]]; do
  sleep 30
done
batch_size="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch_size"])' "${MEMORY_ROOT}/analysis.json")"
if [[ -z "${batch_size}" || "${batch_size}" == None ]]; then
  echo "No selected batch from memory frontier" >&2
  exit 2
fi

PROBE_ROOT="${ROOT}/runs/lr_frontier_b${batch_size}_s100_first24"
mkdir -p "${PROBE_ROOT}" "${DATASET_CACHE}"
exec >> "${PROBE_ROOT}/driver.log" 2>&1

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

run_probe() {
  local mode=$1
  local model_lr=$2
  local id_lr=$3
  local label="${mode}_mlr${model_lr}_ilr${id_lr}"
  local run_dir="${PROBE_ROOT}/${label}"
  if [[ -f "${run_dir}/COMPLETE" || -f "${run_dir}/FAILED" ]]; then
    echo "Skipping terminal LR probe ${label}"
    return 0
  fi
  echo "LR probe ${label} at $(date --iso-8601=seconds)"
  env \
    HF_HOME="${ROOT}/cache/huggingface" \
    HF_HUB_CACHE="${ROOT}/cache/huggingface/hub" \
    HF_DATASETS_CACHE="${DATASET_CACHE}" \
    TRANSFORMERS_CACHE="${ROOT}/cache/huggingface/transformers" \
    TORCH_HOME="${ROOT}/cache/torch" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${TRAINER}" \
      --model "${MODEL}" \
      --data-glob "${DATA_GLOB}" \
      --max-data-files 24 \
      --data-index "${DATA_INDEX}" \
      --dataset-cache "${DATASET_CACHE}" \
      --run-dir "${run_dir}" \
      --mode "${mode}" \
      --steps 100 \
      --batch-size "${batch_size}" \
      --pairs-per-instance 4 \
      --model-learning-rate "${model_lr}" \
      --task-learning-rate "${id_lr}" \
      --view-learning-rate "${id_lr}" \
      --virtual-tokens 1 \
      --id-dim 64 \
      --max-length 2048 \
      --warmup-steps 10 \
      --gradient-checkpointing \
      --no-save-final-model \
      --seed 42 \
      --log-every 10
  local status=$?
  if (( status != 0 )); then
    echo "LR probe ${label} failed with status ${status}; continuing" >&2
  fi
}

for model_lr in 1e-6 3e-6 1e-5; do
  run_probe none "${model_lr}" 1e-4
  for id_lr in 3e-5 1e-4 3e-4; do
    run_probe factorized "${model_lr}" "${id_lr}"
  done
done

if ! "${PYTHON}" "${ANALYZER}" \
  --root "${PROBE_ROOT}" \
  --output "${PROBE_ROOT}/analysis.json"; then
  echo "LR frontier did not yield a valid matched selection" >&2
  exit 2
fi
touch "${PROBE_ROOT}/LR_PROBES_COMPLETE"
echo "LR frontier complete at $(date --iso-8601=seconds)"
