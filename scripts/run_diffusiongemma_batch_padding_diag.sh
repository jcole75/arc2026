#!/usr/bin/env bash
set -euo pipefail
base=/lambda/nfs/east-3/arc2026-drm/runs
run_id=${1:-opencode_diffusiongemma_batch_padding_diag_20260913}
root=$base/$run_id
training=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
test -z "$(sudo -n docker ps --format '{{.Names}}')"
container=arc-diffusiongemma-batch-padding-diag2-20260913
sudo -n docker run -d --name "$container" \
  --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" \
  -v "$training/data/train.jsonl:/data/train.jsonl:ro" \
  -v "$root/diagnose_diffusiongemma_batch_padding.py:/work/diagnose_diffusiongemma_batch_padding.py:ro" \
  -v "$root/train_diffusiongemma_direct_eos_batch2.py:/work/train_diffusiongemma_direct_eos_batch2.py:ro" \
  -v "$root/train_diffusiongemma_direct_pilot.py:/work/train_diffusiongemma_direct_pilot.py:ro" \
  -v "$root/output:/output" \
  arc/diffusiongemma-train:20260912 /work/diagnose_diffusiongemma_batch_padding.py > "$root/CONTAINER_ID"
exit_code=$(sudo -n docker wait "$container")
test "$exit_code" = 0
test -f "$root/output/DIAGNOSTIC.json"
printf '%s complete\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
