#!/usr/bin/env bash
# Bounded single-owner stress test of EOS-fill SFT microbatch two.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
prior=$base/opencode_diffusiongemma_direct_eos_batch_20260913
training=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
root=$base/opencode_diffusiongemma_direct_eos_batch2_stress_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-direct-eos-batch2-stress-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s batch-two stress failed, exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$prior/QUEUE_TERMINAL"
test -f "$root/PLAN.json"
test ! -e "$root/stress/STARTED"
python3 - "$root" "$training" "$model" <<'PY'
import hashlib, json, pathlib, sys
root, training, model = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan = json.loads((root / 'PLAN.json').read_text())
assert plan['schema'] == 'diffusiongemma-direct-eos-batch2-stress-v1'
assert plan['run_id'] == root.name
assert plan['batch_size'] == 2 and plan['steps'] == 50
assert sha(training / 'data/train.jsonl') == plan['train_sha256']
assert sha(model / 'config.json') == plan['model_config_sha256']
for name in ('stress.py', 'benchmark_diffusiongemma_direct_eos_batch.py',
             'train_diffusiongemma_direct_pilot.py'):
    assert sha(root / name) == plan['script_sha256'][name]
PY
test -z "$(sudo docker ps --format '{{.Names}}')"
sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" \
  -v "$training/data/train.jsonl:/data/train.jsonl:ro" \
  -v "$root/PLAN.json:/data/PLAN.json:ro" \
  -v "$root/stress.py:/work/stress.py:ro" \
  -v "$root/benchmark_diffusiongemma_direct_eos_batch.py:/work/benchmark_diffusiongemma_direct_eos_batch.py:ro" \
  -v "$root/train_diffusiongemma_direct_pilot.py:/work/train_diffusiongemma_direct_pilot.py:ro" \
  -v "$root/stress:/output" \
  arc/diffusiongemma-train:20260912 /work/stress.py > "$root/CONTAINER_ID"
printf '%s batch-two stress dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/stress/COMPLETED"
printf '%s batch-two stress complete\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
