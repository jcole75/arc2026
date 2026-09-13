#!/usr/bin/env bash
# Remote GH200 owner: after expanded-code search, measure direct batch size,
# then generate a frozen candidate pool on input-only ARC-1.5 tasks.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
prior=$base/opencode_diffusiongemma_code_expanded_arc1eval15_20260913
training=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
bench=$base/opencode_diffusiongemma_direct_arc15_batch_20260913
search=$base/opencode_diffusiongemma_direct_arc15_multisample256_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=$training/train_run/adapter-epoch-04
image=arc/diffusiongemma-train:20260912

trap 'code=$?; if (( code != 0 )); then if [[ ! -f "$bench/QUEUE_TERMINAL" ]]; then printf "%s exit=%s\n" "$(date -Is)" "$code" > "$bench/QUEUE_BLOCKED"; fi; printf "%s queue failed, exit=%s\n" "$(date -Is)" "$code" > "$search/QUEUE_BLOCKED"; fi' EXIT
test -f "$bench/PLAN.json"
test -f "$search/PLAN.json"
test ! -e "$bench/benchmark/STARTED"
test ! -e "$search/generation/STARTED"
printf '%s\n' "$$" > "$bench/QUEUE_PID"
printf '%s\n' "$$" > "$search/QUEUE_PID"
printf '%s queued after expanded code evaluation\n' "$(date -Is)" > "$bench/QUEUED"
printf '%s queued after direct-grid batch benchmark\n' "$(date -Is)" > "$search/QUEUED"

for ((attempt=0; attempt<3600; attempt++)); do
  [[ -f "$prior/QUEUE_TERMINAL" || -f "$prior/QUEUE_BLOCKED" ]] && break
  sleep 10
done
[[ -f "$prior/QUEUE_TERMINAL" || -f "$prior/QUEUE_BLOCKED" ]]

adapter_digest=$(sudo -n sha256sum "$adapter/adapter_model.safetensors")
export DIRECT_ADAPTER_SHA256=${adapter_digest%% *}
python3 - "$bench" "$search" <<'PY'
import hashlib, json, os, pathlib, sys
bench, search = map(pathlib.Path, sys.argv[1:])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
b = json.loads((bench / 'PLAN.json').read_text())
s = json.loads((search / 'PLAN.json').read_text())
assert b['run_id'] == bench.name and s['run_id'] == search.name
assert b['schema'] == 'diffusiongemma-direct-arc15-batch-plan-v1'
assert s['schema'] == 'diffusiongemma-direct-arc15-multisample-v1'
for root, plan in ((bench, b), (search, s)):
    assert sha(root / 'data/PANEL.json') == plan['panel_sha256']
    assert sha(root / 'data/challenges.json') == plan['challenge_sha256']
    assert sha(root / 'prompt_builder.py') == plan['prompt_builder_sha256']
    panel = json.loads((root / 'data/PANEL.json').read_text())
    assert len(panel['task_ids']) == 15 and panel['query_count'] == 15
    challenges = json.loads((root / 'data/challenges.json').read_text())
    assert set(challenges) == set(panel['task_ids'])
    assert all(len(t['test']) == 1 and set(t['test'][0]) == {'input'} for t in challenges.values())
assert sha(bench / 'benchmark.py') == b['benchmark_sha256']
assert sha(search / 'generator.py') == s['generator_sha256']
assert os.environ['DIRECT_ADAPTER_SHA256'] == b['adapter_sha256'] == s['adapter_sha256']
assert s['batch_benchmark_run_id'] == b['run_id']
assert s['samples_per_task'] == 256
PY

[[ -z "$(sudo docker ps --format '{{.Names}}')" ]]
sudo docker run -d \
  --name arc-diffusiongemma-direct-arc15-batch-20260913 \
  --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$bench/benchmark.py:/work/benchmark.py:ro" \
  -v "$bench/prompt_builder.py:/work/eval_diffusiongemma_direct_holdout15.py:ro" \
  -v "$bench/data:/data:ro" -v "$bench/benchmark:/output" \
  "$image" /work/benchmark.py > "$bench/CONTAINER_ID"
printf '%s direct-grid batch sweep started\n' "$(date -Is)" > "$bench/DISPATCHED"
exit_code=$(sudo docker wait arc-diffusiongemma-direct-arc15-batch-20260913)
[[ "$exit_code" == 0 && -f "$bench/benchmark/COMPLETED" ]]
cp "$bench/benchmark/BENCHMARK.json" "$search/data/BATCH_SELECTION.json"
cp "$search/PLAN.json" "$search/data/PLAN.json"
printf '%s direct-grid batch sweep completed\n' "$(date -Is)" > "$bench/QUEUE_TERMINAL"

[[ -z "$(sudo docker ps --format '{{.Names}}')" ]]
sudo docker run -d \
  --name arc-diffusiongemma-direct-arc15-multisample-20260913 \
  --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$search/generator.py:/work/generator.py:ro" \
  -v "$search/prompt_builder.py:/work/eval_diffusiongemma_direct_holdout15.py:ro" \
  -v "$search/data:/data:ro" -v "$search/generation:/output" \
  "$image" /work/generator.py > "$search/CONTAINER_ID"
printf '%s direct-grid multisample started\n' "$(date -Is)" > "$search/DISPATCHED"
exit_code=$(sudo docker wait arc-diffusiongemma-direct-arc15-multisample-20260913)
[[ "$exit_code" == 0 && -f "$search/generation/COMPLETED" ]]
printf '%s direct-grid multisample completed\n' "$(date -Is)" > "$search/QUEUE_TERMINAL"
