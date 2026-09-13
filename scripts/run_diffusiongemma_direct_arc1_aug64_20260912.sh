#!/usr/bin/env bash
set -euo pipefail

mode=${1:?use airv64 or ttt256_airv64}
case "$mode" in airv64|ttt256_airv64) ;; *) exit 2 ;; esac
root=/lambda/nfs/east-3/arc2026-drm/runs
pilot=$root/opencode_diffusiongemma_direct_pilot_20260912
arc1=$root/opencode_diffusiongemma_direct_arc1train15_20260912
aug=$root/opencode_diffusiongemma_direct_arc1_aug64_20260912
output=$aug/$mode
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model

test -f "$arc1/run/COMPLETED"
if [[ "$mode" == ttt256_airv64 ]]; then
    test -f "$aug/airv64/COMPLETED"
fi
test ! -e "$output/STARTED"
mkdir -p "$output"
sudo docker run -d \
    --name "arc-diffusiongemma-direct-arc1-$mode-20260912" \
    --gpus all --shm-size 16g --entrypoint python3 \
    --env ARC_AUG64_MODE="$mode" \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$model:/model:ro" \
    -v "$pilot/train_run/adapter-epoch-04:/adapter:ro" \
    -v "$arc1/data:/data:ro" \
    -v "$aug/eval.py:/work/eval.py:ro" \
    -v "$aug/airv.py:/work/airv.py:ro" \
    -v "$aug/ttt_old.py:/work/ttt_old.py:ro" \
    -v "$aug/aug64.py:/work/aug64.py:ro" \
    -v "$aug/eval_aug64.py:/work/eval_aug64.py:ro" \
    -v "$output:/output" \
    arc/diffusiongemma-train:20260912 /work/eval_aug64.py
