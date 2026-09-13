#!/usr/bin/env bash
# Single-owner, prompt-only reconstruction gate after the exact-length SFT.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
training=$base/opencode_diffusiongemma_direct_eos_exact2_4ep_20260913
root=$base/opencode_diffusiongemma_direct_eos_exact2_recon15_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=$training/train_run/adapter-epoch-04
container=arc-diffusiongemma-direct-eos-exact2-recon15-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s reconstruction queue failed, exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$root/QUEUE_TEMPLATE.json"
test -f "$root/data/PROMPTS.json"
test ! -e "$root/PLAN.json"
test ! -e "$root/generation/STARTED"
printf '%s waiting for exact-length SFT terminal checkpoint\n' "$(date -Is)" > "$root/QUEUED"
for ((attempt=0; attempt<3600; attempt++)); do
  [[ -f "$training/QUEUE_TERMINAL" || -f "$training/QUEUE_BLOCKED" ]] && break
  sleep 10
done
test -f "$training/QUEUE_TERMINAL"
test -f "$adapter/adapter_model.safetensors"
test -z "$(sudo -n docker ps --format '{{.Names}}')"

python3 - "$root" "$training" "$model" "$adapter" <<'PY'
import hashlib, json, pathlib, sys
root, training, model, adapter = map(pathlib.Path, sys.argv[1:])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
template = json.loads((root / 'QUEUE_TEMPLATE.json').read_text())
assert template['schema'] == 'diffusiongemma-direct-insample-reconstruction-v1'
assert template['run_id'] == root.name
assert template['item_count'] == 15 and template['samples_per_item'] == 16
assert template['batch_size'] == 12 and template['query_targets_available_to_generator'] is False
assert template['parent_train_run_id'] == training.name
assert sha(training / 'PLAN.json') == template['train_plan_sha256']
assert sha(model / 'config.json') == template['model_config_sha256']
assert sha(root / 'data/PROMPTS.json') == template['prompts_sha256']
assert sha(root / 'generator.py') == template['generator_sha256']
assert sha(root / 'eval_diffusiongemma_direct_holdout15.py') == template['parser_sha256']
assert not (root / 'data/TARGETS_HOST_ONLY.json').exists()
prompts = json.loads((root / 'data/PROMPTS.json').read_text())
assert len(prompts) == 15 and len({row['source_id'] for row in prompts}) == 15
assert all(row['target_available_to_generator'] is False for row in prompts)
plan = dict(template, adapter_sha256=sha(adapter / 'adapter_model.safetensors'))
encoded = json.dumps(plan, sort_keys=True, indent=2) + '\n'
(root / 'PLAN.json').write_text(encoded)
(root / 'data/PLAN.json').write_text(encoded)
PY

sudo -n docker run -d --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$root/generator.py:/work/generator.py:ro" \
  -v "$root/eval_diffusiongemma_direct_holdout15.py:/work/eval_diffusiongemma_direct_holdout15.py:ro" \
  -v "$root/data:/data:ro" -v "$root/generation:/output" \
  arc/diffusiongemma-train:20260912 /work/generator.py > "$root/CONTAINER_ID"
printf '%s reconstruction dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo -n docker wait "$container")
test "$exit_code" = 0
test -f "$root/generation/COMPLETED"
printf '%s reconstruction completed\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
