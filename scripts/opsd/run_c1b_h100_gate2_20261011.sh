#!/usr/bin/env bash
# Run with nohup setsid; the remote guard owns the GPU and survives its SSH client.
set -euo pipefail

C1B_ROOT=/home/ubuntu/runs/opsd_c1b_teacher147_20261011
C1B_CODE=$C1B_ROOT/source_r4/scripts
C1B_PY=/home/ubuntu/arc2026-staged/c1b_20261011/train-venv/bin/python
C1B_RESTART=$C1B_ROOT/gate2_restart
mkdir "$C1B_RESTART"
cd "$C1B_ROOT"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=$C1B_ROOT/cache/hf_home HF_HUB_CACHE=$C1B_ROOT/cache/hf_hub_cache
export HF_DATASETS_CACHE=$C1B_ROOT/cache/hf_datasets_cache
export TRANSFORMERS_CACHE=$C1B_ROOT/cache/transformers_cache
export TORCH_HOME=$C1B_ROOT/cache/torch_home WANDB_DIR=$C1B_ROOT/cache/wandb_dir

# Freeze the first loss decision at complete corpus coverage, before observing
# any updated held-out loss. Keep the original 200-step LR schedule and seed.
exec python3 "$C1B_CODE/opsd/gpu_guard.py" \
  --host-policy h100 --schedule /home/ubuntu/H100_SCHEDULE.md \
  --lock /home/ubuntu/h100_gpu.lock --deadline-seconds 3600 \
  --job c1b_gate2_restart_h100_20261011 \
  --receipt "$C1B_RESTART/guard.json" -- \
  "$C1B_PY" "$C1B_CODE/rft/train_trace_lora.py" \
  --model /home/ubuntu/models/Qwen3.8-27B-1d4bf0f2-20260829 \
  --rows "$C1B_ROOT/data/train.jsonl" --eval-data "$C1B_ROOT/data/validation.jsonl" \
  --task-disjoint --reject-truncation --out "$C1B_RESTART/lora" \
  --kernel-profile torch_segmented --offload-activations --ce-chunk 1024 \
  --lr 1e-4 --r 32 --alpha 64 --grad-accum 8 --max-len 49152 \
  --max-steps 200 --eval-every 19 --save-every 19 \
  --stop-if-no-eval-gain-by 19 --min-eval-improvement 0.0001 --stop-on-eval-gain
