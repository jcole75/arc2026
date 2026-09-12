#!/usr/bin/env bash
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs
direct=$root/opencode_diffusiongemma_direct_pilot_20260912
code=$root/opencode_diffusiongemma_code_pilot_20260912
evaluation=$root/opencode_diffusiongemma_direct_eval_holdout15_20260912
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model

test -f "$evaluation/data/challenges.json"
test -f "$evaluation/data/PANEL.json"
test ! -e "$evaluation/eval_run/STARTED"
printf '%s\n' "$(date -Is) queued after code training" > "$evaluation/QUEUED"

deadline=$((SECONDS + 3600))
while ! sudo docker inspect arc-diffusiongemma-code-4epoch-pilot-20260912 >/dev/null 2>&1; do
    if [[ -e "$code/QUEUE_BLOCKED" ]] || (( SECONDS >= deadline )); then
        printf '%s\n' "$(date -Is) code container never started" > "$evaluation/QUEUE_BLOCKED"
        exit 1
    fi
    sleep 10
done
code_exit=$(sudo docker wait arc-diffusiongemma-code-4epoch-pilot-20260912)
printf '%s\n' "$(date -Is) code training container exit=$code_exit" > "$evaluation/CODE_PREDECESSOR_STATUS"
if [[ ! -f "$direct/train_run/COMPLETED" ]] || [[ ! -f "$direct/train_run/adapter-epoch-04/adapter_model.safetensors" ]]; then
    printf '%s\n' "$(date -Is) direct checkpoint unavailable" > "$evaluation/QUEUE_BLOCKED"
    exit 1
fi

sudo docker run -d \
    --name arc-diffusiongemma-direct-holdout15-eval-20260912 \
    --gpus all --shm-size 16g --entrypoint python3 \
    -v "$model:/model:ro" \
    -v "$direct/train_run/adapter-epoch-04:/adapter:ro" \
    -v "$evaluation/eval.py:/work/eval.py:ro" \
    -v "$evaluation/data:/data:ro" \
    -v "$evaluation/eval_run:/output" \
    arc/diffusiongemma-train:20260912 /work/eval.py \
    > "$evaluation/EVAL_CONTAINER_ID"
printf '%s\n' "$(date -Is) direct holdout15 evaluation container started" > "$evaluation/DISPATCHED"
