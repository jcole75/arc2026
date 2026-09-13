#!/usr/bin/env bash
set -euo pipefail

# Run on the GH200 only after the paired direct-grid holdout15 baseline has finished.
root=/lambda/nfs/east-3/arc2026-drm/runs
pilot=$root/opencode_diffusiongemma_direct_pilot_20260912
baseline=$root/opencode_diffusiongemma_direct_eval_holdout15_20260912
airv=$root/opencode_diffusiongemma_direct_airv5_20260912
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model

test -f "$pilot/train_run/COMPLETED"
test -f "$baseline/eval_run/COMPLETED"
test ! -e "$airv/run/STARTED"
test -f "$airv/airv.py"
sudo docker run -d \
    --name arc-diffusiongemma-direct-airv5-20260912 \
    --gpus all --shm-size 16g --entrypoint python3 \
    -v "$model:/model:ro" \
    -v "$pilot/train_run/adapter-epoch-04:/adapter:ro" \
    -v "$baseline/eval.py:/work/eval.py:ro" \
    -v "$airv/airv.py:/work/airv.py:ro" \
    -v "$baseline/data:/data:ro" \
    -v "$airv/run:/output" \
    arc/diffusiongemma-train:20260912 /work/airv.py
