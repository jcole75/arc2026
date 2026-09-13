#!/usr/bin/env bash
# One-owner, read-only SFT loss diagnosis after both existing fit gates.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
train=$base/opencode_diffusiongemma_direct_eos_exact2_4ep_20260913
recon=$base/opencode_diffusiongemma_direct_eos_exact2_recon15_20260913
code=$base/opencode_diffusiongemma_code_insample5_256_20260913
root=$base/opencode_diffusiongemma_direct_eos_exact2_lossdiag15_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=$train/train_run/adapter-epoch-04
trainfile=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913/data/train.jsonl
container=arc-diffusiongemma-direct-eos-exact2-lossdiag15-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s loss diagnostic queue failed, exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$root/QUEUE_TEMPLATE.json"
test -f "$root/diagnostic.py"
test ! -e "$root/PLAN.json"
test ! -e "$root/output/STARTED"
printf '%s waiting for fit gates\n' "$(date -Is)" > "$root/QUEUED"
for ((attempt=0; attempt<3600; attempt++)); do
  [[ -f "$code/QUEUE_TERMINAL" || -f "$code/QUEUE_BLOCKED" ]] && break
  sleep 10
done
test -f "$train/QUEUE_TERMINAL"
test -f "$recon/QUEUE_TERMINAL"
test -f "$code/QUEUE_TERMINAL"
test -f "$adapter/adapter_model.safetensors"
test -z "$(sudo -n docker ps --format '{{.Names}}')"

python3 - "$root" "$train" "$recon" "$model" "$adapter" "$trainfile" <<'PY'
import hashlib, json, pathlib, sys
root, train, recon, model, adapter, trainfile = map(pathlib.Path, sys.argv[1:])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
t = json.loads((root / 'QUEUE_TEMPLATE.json').read_text())
assert t['schema'] == 'diffusiongemma-direct-exact2-content-loss-v1'
assert t['run_id'] == root.name
assert t['batch_size'] == 1 and t['item_count'] == 15
assert t['corruption_levels'] == [0.25, 0.5, 0.75, 1.0]
assert sha(train / 'PLAN.json') == t['train_plan_sha256']
assert sha(trainfile) == t['train_sha256']
assert sha(recon / 'data/PROMPTS.json') == t['prompts_sha256']
assert sha(model / 'config.json') == t['model_config_sha256']
assert sha(root / 'diagnostic.py') == t['diagnostic_script_sha256']
assert sha(root / 'train_diffusiongemma_direct_pilot.py') == t['encoding_script_sha256']
assert sha(root / 'run.sh') == t['queue_script_sha256']
assert not (root / 'TARGETS_HOST_ONLY.json').exists()
p = dict(t, adapter_sha256=sha(adapter / 'adapter_model.safetensors'))
(root / 'PLAN.json').write_text(json.dumps(p, indent=2, sort_keys=True) + '\n')
PY

sudo -n docker run -d --name "$container" --gpus all --network none --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$trainfile:/data/train.jsonl:ro" \
  -v "$recon/data/PROMPTS.json:/data/PROMPTS.json:ro" \
  -v "$root/PLAN.json:/data/PLAN.json:ro" \
  -v "$root/diagnostic.py:/work/diagnostic.py:ro" \
  -v "$root/train_diffusiongemma_direct_pilot.py:/work/train_diffusiongemma_direct_pilot.py:ro" \
  -v "$root/output:/output" \
  arc/diffusiongemma-train:20260912 /work/diagnostic.py > "$root/CONTAINER_ID"
printf '%s loss diagnostic dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo -n docker wait "$container")
test "$exit_code" = 0
test -f "$root/output/COMPLETED"
printf '%s loss diagnostic completed\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
