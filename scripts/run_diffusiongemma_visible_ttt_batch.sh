#!/usr/bin/env bash
# One-owner GH200 optimizer-batch calibration on visible ARC-1.5 pairs.
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_visible_ttt_batch_r3_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_eos_exact2_4ep_20260913/train_run/adapter-epoch-04
container=arc-diffusiongemma-visible-ttt-batch-r3-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s TTT batch benchmark failed exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$root/PLAN.json"
test ! -e "$root/output/STARTED"
test -z "$(sudo docker ps --format '{{.Names}}')"
python3 - "$root" "$adapter" <<'PY'
import hashlib,json,pathlib,sys
root,adapter=map(pathlib.Path,sys.argv[1:])
p=json.loads((root/'PLAN.json').read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
assert p['schema']=='diffusiongemma-visible-ttt-batch-v1'
assert p['batch_sizes']==[1,2,4]
assert sha(root/'data/PANEL.json')==p['panel_sha256']
assert sha(root/'data/challenges.json')==p['challenges_sha256']
assert sha(root/'data/PLAN.json')==sha(root/'PLAN.json')
assert sha(adapter/'adapter_model.safetensors')==p['adapter_sha256']
for name,digest in p['scripts_sha256'].items():
    assert sha(root/'scripts'/name)==digest
PY
sudo docker run -d --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$root/data:/data:ro" \
  -v "$root/scripts:/work:ro" \
  -v "$root/output:/output" arc/diffusiongemma-train:20260912 \
  /work/benchmark_diffusiongemma_visible_ttt_batch.py > "$root/CONTAINER_ID"
printf '%s TTT batch benchmark dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/output/COMPLETED"
printf '%s TTT batch benchmark complete\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
