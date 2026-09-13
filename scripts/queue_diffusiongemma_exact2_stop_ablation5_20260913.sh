#!/usr/bin/env bash
# Run the frozen in-sample stopping-criterion ablation after paired TTT.
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_exact2_stop_ablation5_20260913
prior=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_visible_ttt_paired3_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_eos_exact2_4ep_20260913/train_run/adapter-epoch-04
container=arc-diffusiongemma-exact2-stop-ablation5-20260913
trap 'code=$?; if (( code != 0 )); then printf "%s stopping ablation failed exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT

test -f "$prior/QUEUE_TERMINAL"
test -f "$root/PLAN.json"
test ! -e "$root/output/STARTED"
test -z "$(sudo docker ps --format '{{.Names}}')"
python3 - "$root" "$adapter" <<'PY'
import hashlib,json,pathlib,sys
root,adapter=map(pathlib.Path,sys.argv[1:])
p=json.loads((root/'PLAN.json').read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert p['schema']=='diffusiongemma-exact2-stop-ablation5-v1'
assert p['item_count']==5 and p['arms']==['default_stop','full_64_steps']
assert p['samples_per_item_per_arm']==16 and p['generation_batch_size']==12
assert sha(root/'data/PLAN.json')==sha(root/'PLAN.json')
assert sha(root/'data/PROMPTS.json')==p['prompts_sha256']
assert sha(adapter/'adapter_model.safetensors')==p['adapter_sha256']
for name,digest in p['scripts_sha256'].items():
    assert sha(root/'scripts'/name)==digest
PY
sudo docker run -d --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$root/data:/data:ro" -v "$root/scripts:/work:ro" \
  -v "$root/output:/output" arc/diffusiongemma-train:20260912 \
  /work/eval_diffusiongemma_exact2_stop_ablation5.py > "$root/CONTAINER_ID"
printf '%s stopping ablation dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/output/COMPLETED"
printf '%s stopping ablation complete\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
