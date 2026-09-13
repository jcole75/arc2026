#!/usr/bin/env bash
# One GH200 owner: follow the direct ARC-1.5 search with a tiny in-sample check.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
prior=$base/opencode_diffusiongemma_direct_arc15_multisample256_20260913
root=$base/opencode_diffusiongemma_direct_insample_recon15_20260913
training=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=$training/train_run/adapter-epoch-04
container=arc-diffusiongemma-direct-insample-recon15-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s queue failed, exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$root/PLAN.json"
test ! -e "$root/generation/STARTED"
test ! -e "$root/QUEUE_TERMINAL"
printf '%s queued after direct ARC-1.5 sample search\n' "$(date -Is)" > "$root/QUEUED"
for ((attempt=0; attempt<3600; attempt++)); do
  [[ -f "$prior/QUEUE_TERMINAL" || -f "$prior/QUEUE_BLOCKED" ]] && break
  sleep 10
done
test -f "$prior/QUEUE_TERMINAL"

adapter_digest=$(sudo sha256sum "$adapter/adapter_model.safetensors")
export DIRECT_ADAPTER_SHA256=${adapter_digest%% *}
python3 - "$root" <<'PY'
import hashlib, json, os, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
plan = json.loads((root / 'PLAN.json').read_text())
prompts = json.loads((root / 'data/PROMPTS.json').read_text())
assert plan['schema'] == 'diffusiongemma-direct-insample-reconstruction-v1'
assert plan['run_id'] == root.name
assert plan['item_count'] == len(prompts) == 15
assert plan['samples_per_item'] == 16 and plan['batch_size'] == 12
assert plan['query_targets_available_to_generator'] is False
assert sha(root / 'PLAN.json') == sha(root / 'data/PLAN.json')
assert sha(root / 'data/PROMPTS.json') == plan['prompts_sha256']
assert sha(root / 'generator.py') == plan['generator_sha256']
assert os.environ['DIRECT_ADAPTER_SHA256'] == plan['adapter_sha256']
assert not (root / 'data/TARGETS_HOST_ONLY.json').exists()
assert len({row['source_id'] for row in prompts}) == 15
assert all(row['target_available_to_generator'] is False
           and row['messages'][-1]['role'] == 'user' for row in prompts)
assert all(re.fullmatch(r'[a-j\n]+', message['content'])
           for row in prompts for message in row['messages'])
PY
test -z "$(sudo docker ps --format '{{.Names}}')"

sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$root/generator.py:/work/generator.py:ro" \
  -v "$root/eval_diffusiongemma_direct_holdout15.py:/work/eval_diffusiongemma_direct_holdout15.py:ro" \
  -v "$root/data:/data:ro" -v "$root/generation:/output" \
  arc/diffusiongemma-train:20260912 /work/generator.py > "$root/CONTAINER_ID"
printf '%s reconstruction diagnostic dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/generation/COMPLETED"
printf '%s reconstruction diagnostic completed\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
