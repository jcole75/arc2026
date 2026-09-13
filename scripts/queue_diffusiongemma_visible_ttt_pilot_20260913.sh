#!/usr/bin/env bash
# Launch a frozen paired source-disjoint ARC-1.5 TTT mechanism pilot.
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_visible_ttt_paired3_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_eos_exact2_4ep_20260913/train_run/adapter-epoch-04
benchmark=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_visible_ttt_batch_r3_20260913
container=arc-diffusiongemma-visible-ttt-paired3-20260913
trap 'code=$?; if (( code != 0 )); then printf "%s paired TTT pilot failed exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT

test -f "$benchmark/QUEUE_TERMINAL"
test -f "$root/PLAN.json"
test ! -e "$root/output/STARTED"
test -z "$(sudo docker ps --format '{{.Names}}')"
python3 - "$root" "$adapter" "$benchmark" <<'PY'
import hashlib,json,pathlib,sys
root,adapter,benchmark=map(pathlib.Path,sys.argv[1:])
p=json.loads((root/'PLAN.json').read_text())
b=json.loads((benchmark/'output/BENCHMARK.json').read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert p['schema']=='diffusiongemma-visible-ttt-paired-pilot-v1'
assert p['optimizer_batch_size']==b['selected_batch_size']==2
assert p['generation_batch_size']==12
assert p['optimizer_steps_per_task']==512
assert sha(root/'data/PLAN.json')==sha(root/'PLAN.json')
assert sha(root/'data/challenges.json')==p['challenge_sha256']
assert sha(adapter/'adapter_model.safetensors')==p['adapter_sha256']
for name,digest in p['scripts_sha256'].items():
    assert sha(root/'scripts'/name)==digest
PY
sudo docker run -d --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$root/data:/data:ro" -v "$root/scripts:/work:ro" \
  -v "$root/output:/output" arc/diffusiongemma-train:20260912 \
  /work/run_diffusiongemma_visible_ttt_pilot.py > "$root/CONTAINER_ID"
printf '%s paired TTT pilot dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/output/COMPLETED"
printf '%s paired TTT pilot complete\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
