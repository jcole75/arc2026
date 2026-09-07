#!/usr/bin/env bash
set -uo pipefail

ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
TRAINER="${ROOT}/repo/train_nvarc_qwen2b_taskid_continue.py"
ANALYZER="${ROOT}/repo/analyze_nvarc_qwen2b_pretrain_probes.py"
MODEL="${ROOT}/model/step17800-bfloat16"
DATA_GLOB="${ROOT}/data/nvarc_augmented_rebuilt_v2_balanced_hf/data/train/*.parquet"
DATA_INDEX="${ROOT}/data_index_first24.json"
DATASET_CACHE="${ROOT}/cache/datasets"
PROBE_ROOT="${ROOT}/runs/memory_frontier_first24"
STAGING_COMPLETE="${ROOT}/receipts/STAGING_COMPLETE"
MDL_UNIT=arc-mdlarc-long-private-20260902.service
MDL_ROOT=/lambda/nfs/east-3/arc2026-mdlarc-nvarc-v2-20260902
MDL_TRAIN="${MDL_ROOT}/runs/long_b192_lr4p15e3_e650_seed42"
MDL_TTT="${MDL_ROOT}/runs/long_b192_lr4p15e3_e650_seed42_holdout30_ttt1000_airv128"
MDL_VERIFIED="${MDL_ROOT}/verification/VERIFY_COMPLETE"

mkdir -p "${PROBE_ROOT}" "${DATASET_CACHE}"
exec >> "${PROBE_ROOT}/driver.log" 2>&1

while systemctl is-active --quiet "${MDL_UNIT}"; do
  sleep 30
done
if [[ ! -f "${MDL_TRAIN}/COMPLETE" || ! -f "${MDL_TTT}/COMPLETE" ]]; then
  echo "Refusing to take GH200: mdlARC pipeline did not complete" >&2
  exit 2
fi
while [[ ! -f "${MDL_VERIFIED}" ]]; do
  sleep 30
done
while [[ ! -f "${STAGING_COMPLETE}" ]]; do
  sleep 30
done

# Preserve any unrelated compute process that may have appeared after mdlARC.
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

echo "Starting Qwen 2B memory frontier at $(date --iso-8601=seconds)"
nvidia-smi

run_probe() {
  local mode=$1
  local batch_size=$2
  local run_dir="${PROBE_ROOT}/${mode}_b${batch_size}"
  if [[ -f "${run_dir}/COMPLETE" || -f "${run_dir}/FAILED" ]]; then
    echo "Skipping terminal probe ${mode}_b${batch_size}"
    return 0
  fi
  echo "Probe ${mode}_b${batch_size} at $(date --iso-8601=seconds)"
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
      --steps 3 \
      --batch-size "${batch_size}" \
      --pairs-per-instance 4 \
      --fixed-row-indices 124987,1001572,2000714 \
      --model-learning-rate 3e-6 \
      --task-learning-rate 1e-4 \
      --view-learning-rate 1e-4 \
      --virtual-tokens 1 \
      --id-dim 64 \
      --max-length 2048 \
      --warmup-steps 0 \
      --gradient-checkpointing \
      --no-save-final-model \
      --seed 42 \
      --log-every 1
  local status=$?
  if (( status != 0 )); then
    echo "Probe ${mode}_b${batch_size} failed with status ${status}; continuing" >&2
  fi
}

for mode in none factorized; do
  for batch_size in 8 16 32 64 128; do
    run_probe "${mode}" "${batch_size}"
  done
done

if ! "${PYTHON}" "${ANALYZER}" \
  --root "${PROBE_ROOT}" \
  --output "${PROBE_ROOT}/analysis.json" \
  --gpu-total-mib 97871 \
  --max-memory-fraction 0.85; then
  echo "Memory frontier has no safe common batch" >&2
  exit 2
fi
touch "${PROBE_ROOT}/PROBES_COMPLETE"
echo "Memory frontier terminal at $(date --iso-8601=seconds)"
