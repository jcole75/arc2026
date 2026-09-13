#!/usr/bin/env bash
set -euo pipefail

runs=/lambda/nfs/east-3/arc2026-drm/runs
merged=/lambda/nfs/east-3/arc2026-models/diffusiongemma-codepilot-merged-20260912
evaluation=$runs/opencode_diffusiongemma_codepilot_eval15_20260912

test -f "$evaluation/PLAN.json"
test -f "$evaluation/challenges.json"
test -f "$evaluation/run.sh"
test ! -e "$evaluation/RUN_STARTED"
printf '%s\n' "$(date -Is) queued after merged model" > "$evaluation/QUEUED"

deadline=$((SECONDS + 3600))
while ! sudo docker inspect arc-diffusiongemma-codepilot-merge-20260912 >/dev/null 2>&1; do
    if [[ -e "$merged/QUEUE_BLOCKED" ]] || (( SECONDS >= deadline )); then
        printf '%s\n' "$(date -Is) merge container never started" > "$evaluation/QUEUE_BLOCKED"
        exit 1
    fi
    sleep 10
done
merge_exit=$(sudo docker wait arc-diffusiongemma-codepilot-merge-20260912)
if [[ "$merge_exit" != 0 || ! -f "$merged/COMPLETED" || ! -f "$merged/model/config.json" ]]; then
    printf '%s\n' "$(date -Is) merge failed: exit=$merge_exit" > "$evaluation/QUEUE_BLOCKED"
    exit 1
fi

sudo docker run -d \
    --name arc-diffusiongemma-codepilot-merged-server-20260912 \
    --gpus all --network host \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    -v "$merged/model:/model:ro" \
    vllm/vllm-openai:v0.28.0 \
    --model /model --served-model-name diffusiongemma-codepilot \
    --host 0.0.0.0 --port 8042 --max-model-len 32768 --max-num-seqs 4 \
    --gpu-memory-utilization 0.84 --attention-backend TRITON_ATTN \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --diffusion-config '{"canvas_length":256}' \
    --hf-overrides '{"diffusion_sampler":"entropy_bound","diffusion_entropy_bound":0.1}' \
    > "$evaluation/SERVER_CONTAINER_ID"
printf '%s\n' "$(date -Is) merged server started" > "$evaluation/SERVER_DISPATCHED"

deadline=$((SECONDS + 600))
until curl -sf -m 5 http://127.0.0.1:8042/v1/models > "$evaluation/models.json" \
      && grep -q diffusiongemma-codepilot "$evaluation/models.json"; do
    if (( SECONDS >= deadline )) || [[ "$(sudo docker inspect -f '{{.State.Running}}' arc-diffusiongemma-codepilot-merged-server-20260912)" != true ]]; then
        printf '%s\n' "$(date -Is) merged model server failed readiness" > "$evaluation/QUEUE_BLOCKED"
        exit 1
    fi
    sleep 5
done
printf '%s\n' "$(date -Is) merged model server ready" > "$evaluation/SERVER_READY"

set +e
"$evaluation/run.sh" > "$evaluation/evaluator.log" 2>&1
eval_exit=$?
set -e
printf '%s\n' "$(date -Is) evaluator exit=$eval_exit" > "$evaluation/EVAL_EXIT"
if [[ "$eval_exit" != 0 || ! -f "$evaluation/submission.json" || ! -f "$evaluation/records.json" ]]; then
    printf '%s\n' "$(date -Is) OpenCode evaluator failed: exit=$eval_exit" > "$evaluation/QUEUE_BLOCKED"
    exit 1
fi
printf '%s\n' "$(date -Is) OpenCode evaluator complete" > "$evaluation/EVAL_COMPLETE"
