#!/usr/bin/env bash
# Explicit eval120 only; run with nohup setsid after gate 3 passes.
set -euo pipefail

C1B_ROOT=/home/ubuntu/runs/opsd_c1b_teacher147_20261011
C1B_CODE=$C1B_ROOT/source_r4/scripts
C1B_PY=/home/ubuntu/arc2026-staged/c1b_20261011/train-venv/bin/python
C1B_TRAIN=$C1B_ROOT/gate2_restart/lora
C1B_PROOF=$C1B_ROOT/gate3_restart/check/adapter_check.json
C1B_STAGE=$C1B_ROOT/gate4_restart
cd "$C1B_ROOT"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME=$C1B_ROOT/cache/hf_home HF_HUB_CACHE=$C1B_ROOT/cache/hf_hub_cache
export HF_DATASETS_CACHE=$C1B_ROOT/cache/hf_datasets_cache
export TRANSFORMERS_CACHE=$C1B_ROOT/cache/transformers_cache
export TORCH_HOME=$C1B_ROOT/cache/torch_home WANDB_DIR=$C1B_ROOT/cache/wandb_dir

python3 - "$C1B_PROOF" "$C1B_ROOT/gate3_restart/guard.json" <<'PY'
import json, sys
proof, guard = [json.load(open(p)) for p in sys.argv[1:]]
assert guard["returncode"] == 0 and guard["reason"] == "completed", guard
assert proof["passed"] is True and proof["purpose"] == "deployment", proof
PY
mkdir "$C1B_STAGE"

# The measured paired reference took 21054s on the GH200. Bound this requested
# H100 evaluation to the existing guard's 30000s maximum; preserve arm (e)'s
# 30000s client launch deadline. Missing/errors remain explicit if it times out.
exec python3 "$C1B_CODE/opsd/gpu_guard.py" \
  --host-policy h100 --schedule /home/ubuntu/H100_SCHEDULE.md \
  --lock /home/ubuntu/h100_gpu.lock --deadline-seconds 30000 \
  --cost-basis 'Requested eval120; arm (e) direct.log measured 21054s; fixed 30000s guard ceiling' \
  --job c1b_gate4_eval120_h100_20261011 --receipt "$C1B_STAGE/guard.json" \
  --owned-container opsd-c1-c1b-eval120-h100-20261011 -- \
  "$C1B_PY" "$C1B_CODE/opsd/server_worker.py" \
  --phase c1b-eval --panel "$C1B_ROOT/data/panel" \
  --adapter "$C1B_TRAIN/best_vllm" --deployment-proof "$C1B_PROOF" \
  --eval-challenges /home/ubuntu/arc2026-staged/eval120_challenges.json \
  --template "$C1B_CODE/arcprize_system_prompt.txt" \
  --container opsd-c1-c1b-eval120-h100-20261011 --out "$C1B_STAGE/run" \
  --model-path /home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4 \
  --patch-root /home/ubuntu/arc2026-staged
