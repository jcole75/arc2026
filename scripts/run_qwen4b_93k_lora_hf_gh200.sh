#!/usr/bin/env bash
set -euo pipefail

BASE=/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b
MODEL="$BASE/hf_exports/qwen3_4b_nemo_fast_step93000_20260714_hf"
RUN_ROOT="$BASE/runs/qwen3_4b_93k_lora_r64_a128_lr4e6_constant_to150k_20260814"
SCRIPT="$BASE/repo/scripts/train_qwen4b_93k_lora_hf.py"

mkdir -p "$RUN_ROOT" "$BASE/cache/huggingface" "$BASE/cache/torch"
export HF_HOME="$BASE/cache/huggingface"
export TRANSFORMERS_CACHE="$BASE/cache/huggingface/transformers"
export TORCH_HOME="$BASE/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$BASE/cache/torchinductor_qwen4b_lora"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=arc2
export WANDB_NAME=qwen3_4b_93k_lora_r64_a128_lr4e6_constant_to150k_20260814
export WANDB_RUN_ID=w7x1ix66
export WANDB_RESUME=allow

echo "[$(date -Is)] starting adapter-only continuation from Qwen3-4B step 93000" | tee -a "$RUN_ROOT/run.log"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader | tee -a "$RUN_ROOT/run.log"

exec "$BASE/NeMo-RL/.venv/bin/python" -u "$SCRIPT" \
  --model "$MODEL" \
  --output-dir "$RUN_ROOT/checkpoints" \
  --base-step 93000 \
  --consumed-samples 4464000 \
  --max-steps 57000 \
  --learning-rate 4e-6 \
  --micro-batch-size 12 \
  --gradient-accumulation-steps 4 \
  --torch-compile \
  --lora-r 64 \
  --lora-alpha 128 \
  --save-steps 500 \
  --eval-steps 200 \
  2>&1 | tee -a "$RUN_ROOT/run.log"
