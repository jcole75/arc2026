#!/usr/bin/env bash
# Explicit gate 3 only. Launch with nohup setsid after the corpus receipt passes.
set -euo pipefail

C1B_ROOT=/home/ubuntu/runs/opsd_c1b_teacher147_20261011
C1B_CODE=$C1B_ROOT/source_r4/scripts
C1B_PY=/home/ubuntu/arc2026-staged/c1b_20261011/train-venv/bin/python
C1B_TRAIN=$C1B_ROOT/gate2_restart/lora
C1B_STAGE=$C1B_ROOT/gate3_restart
cd "$C1B_ROOT"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME=$C1B_ROOT/cache/hf_home HF_HUB_CACHE=$C1B_ROOT/cache/hf_hub_cache
export HF_DATASETS_CACHE=$C1B_ROOT/cache/hf_datasets_cache
export TRANSFORMERS_CACHE=$C1B_ROOT/cache/transformers_cache
export TORCH_HOME=$C1B_ROOT/cache/torch_home WANDB_DIR=$C1B_ROOT/cache/wandb_dir

python3 - "$C1B_TRAIN/training_receipt.json" "$C1B_ROOT/gate2_restart/guard.json" <<'PY'
import json, sys
training, guard = [json.load(open(p)) for p in sys.argv[1:]]
assert guard["returncode"] == 0 and guard["reason"] == "completed", guard
assert training["passed_loss_gate"] is True and training["task_disjoint"] is True
assert training["kernel_profile"] == "torch_segmented" and training["rank"] == 32
assert training["seen_train_rows"] == training["train_rows"] == 151
assert training["baseline_eval_loss"] - training["best_eval_loss"] >= 0.0001
PY
mkdir "$C1B_STAGE"
test ! -e "$C1B_TRAIN/best_vllm"
CUDA_VISIBLE_DEVICES='' "$C1B_PY" "$C1B_CODE/rft/rename_adapter_for_vllm.py" \
  --adapter "$C1B_TRAIN/best" --out "$C1B_TRAIN/best_vllm" >"$C1B_STAGE/rename.out" 2>&1

exec python3 "$C1B_CODE/opsd/gpu_guard.py" \
  --host-policy h100 --schedule /home/ubuntu/H100_SCHEDULE.md \
  --lock /home/ubuntu/h100_gpu.lock --deadline-seconds 3600 \
  --job c1b_gate3_deployment_h100_20261011 \
  --receipt "$C1B_STAGE/guard.json" \
  --owned-container opsd-c1-c1b-deployment-h100-20261011 -- \
  "$C1B_PY" "$C1B_CODE/opsd/server_worker.py" \
  --phase proof --purpose deployment --panel "$C1B_ROOT/data/panel" \
  --adapter "$C1B_TRAIN/best_vllm" --source-adapter "$C1B_TRAIN/best" \
  --rows "$C1B_ROOT/data/overfit_two.jsonl" --training-dir "$C1B_TRAIN" \
  --template "$C1B_CODE/arcprize_system_prompt.txt" \
  --container opsd-c1-c1b-deployment-h100-20261011 --out "$C1B_STAGE/check" \
  --model-path /home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4 \
  --patch-root /home/ubuntu/arc2026-staged
