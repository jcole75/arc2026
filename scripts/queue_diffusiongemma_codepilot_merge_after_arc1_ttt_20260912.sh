#!/usr/bin/env bash
set -euo pipefail

runs=/lambda/nfs/east-3/arc2026-drm/runs
ttt=$runs/opencode_diffusiongemma_direct_arc1_aug64_20260912/ttt256_airv64
code=$runs/opencode_diffusiongemma_code_pilot_20260912/train_run
merged=/lambda/nfs/east-3/arc2026-models/diffusiongemma-codepilot-merged-20260912
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model

test -f "$code/COMPLETED"
test -f "$code/adapter-epoch-04/adapter_model.safetensors"
test -f "$merged/merge.py"
test ! -e "$merged/STARTED"
printf '%s\n' "$(date -Is) queued after ARC-1 TTT" > "$merged/QUEUED"

ttt_exit=$(sudo docker wait arc-diffusiongemma-direct-arc1-ttt256_airv64-20260912)
if [[ "$ttt_exit" != 0 || ! -f "$ttt/COMPLETED" ]]; then
    printf '%s\n' "$(date -Is) TTT predecessor failed: exit=$ttt_exit" > "$merged/QUEUE_BLOCKED"
    exit 1
fi

sudo docker run -d \
    --name arc-diffusiongemma-codepilot-merge-20260912 \
    --gpus all --shm-size 16g --entrypoint python3 \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$model:/model:ro" \
    -v "$code/adapter-epoch-04:/adapter:ro" \
    -v "$merged/merge.py:/work/merge.py:ro" \
    -v "$merged:/output" \
    arc/diffusiongemma-train:20260912 /work/merge.py \
    > "$merged/CONTAINER_ID"
printf '%s\n' "$(date -Is) merge container started" > "$merged/DISPATCHED"
