#!/usr/bin/env bash
# Single-owner GH200 training-batch benchmark after the in-sample diagnostic.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
prior=$base/opencode_diffusiongemma_direct_insample_recon15_20260913
training=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
root=$base/opencode_diffusiongemma_direct_eos_batch_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-direct-eos-batch-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s EOS batch queue failed, exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$root/PLAN.json"
test ! -e "$root/benchmark/STARTED"
printf '%s queued after in-sample reconstruction\n' "$(date -Is)" > "$root/QUEUED"
for ((attempt=0; attempt<3600; attempt++)); do
  [[ -f "$prior/QUEUE_TERMINAL" || -f "$prior/QUEUE_BLOCKED" ]] && break
  sleep 10
done
test -f "$prior/QUEUE_TERMINAL"
python3 - "$root" "$training" "$model" <<'PY'
import hashlib, json, pathlib, sys
root, training, model = map(pathlib.Path, sys.argv[1:])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
plan = json.loads((root / 'PLAN.json').read_text())
assert plan['schema'] == 'diffusiongemma-direct-eos-train-batch-v1'
assert plan['run_id'] == root.name
assert plan['batch_sizes'] == [1, 2, 4]
assert plan['objective'] == 'eos-fill/full-canvas-ce-only'
assert sha(training / 'data/train.jsonl') == plan['train_sha256']
assert sha(model / 'config.json') == plan['model_config_sha256']
assert sha(root / 'benchmark.py') == plan['benchmark_script_sha256']
assert sha(root / 'train_diffusiongemma_direct_pilot.py') == plan['encoding_script_sha256']
PY
test -z "$(sudo docker ps --format '{{.Names}}')"
sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" \
  -v "$training/data/train.jsonl:/data/train.jsonl:ro" \
  -v "$root/PLAN.json:/data/PLAN.json:ro" \
  -v "$root/benchmark.py:/work/benchmark.py:ro" \
  -v "$root/train_diffusiongemma_direct_pilot.py:/work/train_diffusiongemma_direct_pilot.py:ro" \
  -v "$root/benchmark:/output" \
  arc/diffusiongemma-train:20260912 /work/benchmark.py > "$root/CONTAINER_ID"
printf '%s EOS batch benchmark dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/benchmark/COMPLETED"
printf '%s EOS batch benchmark complete\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
