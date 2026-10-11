#!/usr/bin/env bash
set -euo pipefail
C1C_ROOT=/home/ubuntu/runs/opsd_c1c_hinted147_20261011
C1C_CODE=$C1C_ROOT/source_r1/scripts
C1C_PY=/home/ubuntu/arc2026-staged/c1b_20261011/train-venv/bin/python
C1B_ROOT=/home/ubuntu/runs/opsd_c1b_teacher147_20261011
cd "$C1C_ROOT"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME=$C1C_ROOT/cache/hf_home HF_HUB_CACHE=$C1C_ROOT/cache/hf_hub_cache
export HF_DATASETS_CACHE=$C1C_ROOT/cache/hf_datasets_cache
export TRANSFORMERS_CACHE=$C1C_ROOT/cache/transformers_cache
export TORCH_HOME=$C1C_ROOT/cache/torch_home WANDB_DIR=$C1C_ROOT/cache/wandb_dir
CUDA_VISIBLE_DEVICES='' "$C1C_PY" "$C1C_CODE/opsd/hinted_dataset.py" prepare \
  --inputs "$C1C_ROOT/inputs" --panel "$C1B_ROOT/data/panel" \
  --c1b-receipt "$C1B_ROOT/data/dataset_receipt.json" \
  --template "$C1C_CODE/arcprize_system_prompt.txt" --out "$C1C_ROOT/generation_inputs"
mkdir "$C1C_ROOT/generation"
exec python3 "$C1C_CODE/opsd/gpu_guard.py" \
  --host-policy h100 --schedule /home/ubuntu/H100_SCHEDULE.md \
  --lock /home/ubuntu/h100_gpu.lock --deadline-seconds 14400 \
  --cost-basis 'User-authorized 4h hinted generation; stop launches at 3.5h; no new cloud/API spend' \
  --job c1c_hinted_generation_h100_20261011 --receipt "$C1C_ROOT/generation/guard.json" \
  --owned-container opsd-c1-c1c-hinted-h100-20261011 -- \
  "$C1C_PY" "$C1C_CODE/opsd/server_worker.py" \
  --phase hinted-traces --panel "$C1B_ROOT/data/panel" \
  --hint-file "$C1C_ROOT/generation_inputs/hints.json" \
  --template "$C1C_CODE/arcprize_system_prompt.txt" \
  --container opsd-c1-c1c-hinted-h100-20261011 --out "$C1C_ROOT/generation/run" \
  --model-path /home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4 \
  --patch-root /home/ubuntu/arc2026-staged
