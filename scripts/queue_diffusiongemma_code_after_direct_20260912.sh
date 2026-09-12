#!/usr/bin/env bash
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs
direct=$root/opencode_diffusiongemma_direct_pilot_20260912
code=$root/opencode_diffusiongemma_code_pilot_20260912
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model

test -f "$code/train.jsonl"
test -f "$code/train.holdout_audit.json"
test -f "$code/CODE_TOKEN_AUDIT.json"
test ! -e "$code/train_run/STARTED"
printf '%s\n' "$(date -Is) queued after direct container" > "$code/QUEUED"

exit_code=$(sudo docker wait arc-diffusiongemma-direct-4epoch-pilot-20260912)
if [[ "$exit_code" != 0 ]] || [[ ! -f "$direct/train_run/COMPLETED" ]]; then
    printf '%s\n' "$(date -Is) direct run did not complete cleanly: exit=$exit_code" > "$code/QUEUE_BLOCKED"
    exit 1
fi

sudo docker run -d \
    --name arc-diffusiongemma-code-4epoch-pilot-20260912 \
    --gpus all --shm-size 16g --entrypoint python3 \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$model:/model:ro" \
    -v "$code/train.py:/work/train.py:ro" \
    -v "$code:/data:ro" \
    -v "$code/train_run:/output" \
    arc/diffusiongemma-train:20260912 /work/train.py \
    > "$code/CODE_CONTAINER_ID"
printf '%s\n' "$(date -Is) code training container started" > "$code/DISPATCHED"
