#!/usr/bin/env bash
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs
pilot=$root/opencode_diffusiongemma_direct_pilot_20260912
baseline=$root/opencode_diffusiongemma_direct_eval_holdout15_20260912
airv=$root/opencode_diffusiongemma_direct_airv5_20260912
ttt=$root/opencode_diffusiongemma_direct_ttt_airv3_20260912
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model

test -f "$baseline/eval_run/COMPLETED"
test -f "$airv/run/COMPLETED"
test -f "$pilot/train_run/adapter-epoch-04/adapter_model.safetensors"
test ! -e "$ttt/run/STARTED"
test -f "$ttt/ttt.py"
sudo docker run -d \
    --name arc-diffusiongemma-direct-ttt-airv3-20260912 \
    --gpus all --shm-size 16g --entrypoint python3 \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$model:/model:ro" \
    -v "$pilot/train_run/adapter-epoch-04:/adapter:ro" \
    -v "$baseline/eval.py:/work/eval.py:ro" \
    -v "$airv/airv.py:/work/airv.py:ro" \
    -v "$ttt/ttt.py:/work/ttt.py:ro" \
    -v "$baseline/data:/data:ro" \
    -v "$ttt/run:/output" \
    arc/diffusiongemma-train:20260912 /work/ttt.py
