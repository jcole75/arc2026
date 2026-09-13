#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
train=$base/opencode_diffusiongemma_code_shortfull_4ep_20260913
benchmark=$base/opencode_diffusiongemma_code_batch_benchmark_20260913
root=$base/opencode_diffusiongemma_code_multisample256_arc1_eval15_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-code-multisample256-arc1eval15-20260913

test -f "$root/PLAN.json"
test ! -e "$root/generation/STARTED"
printf '%s\n' "$(date -Is) queued after code batch benchmark" > "$root/QUEUED"
for ((attempt=0; attempt<1800; attempt++)); do
  [[ -f "$benchmark/QUEUE_TERMINAL" || -f "$benchmark/QUEUE_BLOCKED" ]] && break
  sleep 10
done
if [[ ! -f "$benchmark/QUEUE_TERMINAL" ]]; then
  printf '%s\n' "$(date -Is) batch benchmark did not complete cleanly" > "$root/QUEUE_BLOCKED"
  exit 1
fi

python3 - "$root" "$benchmark" <<'PY'
import hashlib, json, pathlib, sys
root, benchmark = (pathlib.Path(s) for s in sys.argv[1:])
plan = json.loads((root / 'PLAN.json').read_text())
panel = json.loads((root / 'data/PANEL.json').read_text())
challenges = json.loads((root / 'data/challenges.json').read_text())
receipt = json.loads((benchmark / 'benchmark/BENCHMARK.json').read_text())
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert plan['schema'] == 'diffusiongemma-code-multisample-panel-v1'
assert plan['panel_ids'] == panel['task_ids'] and set(challenges) == set(plan['panel_ids'])
assert plan['samples_per_task'] == 256 and plan['batch_size_policy'] == 'benchmark'
assert plan['benchmark_run_id'] == receipt['source_run_id']
assert receipt['selected_batch_size'] in (1, 2, 4, 8, 16)
assert len(receipt['trials']) >= 1 and receipt['elapsed_seconds'] > 0
assert sha(root / 'data/challenges.json') == plan['challenge_sha256']
assert sha(root / 'data/PANEL.json') == plan['panel_sha256']
assert sha(root / 'generator.py') == plan['generator_sha256']
assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
PY
adapter_digest=$(sudo sha256sum "$train/train_run/adapter-epoch-04/adapter_model.safetensors")
expected_digest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["adapter_sha256"])' "$root/PLAN.json")
[[ "${adapter_digest%% *}" == "$expected_digest" ]]
cp "$benchmark/benchmark/BENCHMARK.json" "$root/data/BATCH_SELECTION.json"

if [[ -n "$(sudo docker ps --format '{{.Names}}')" ]]; then
  printf '%s\n' "$(date -Is) another container is running; refusing GPU dispatch" > "$root/QUEUE_BLOCKED"
  exit 1
fi
sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" \
  -v "$train/train_run/adapter-epoch-04:/adapter:ro" \
  -v "$root/generator.py:/work/eval.py:ro" \
  -v "$root/data:/data:ro" \
  -v "$root/generation:/output" \
  arc/diffusiongemma-train:20260912 /work/eval.py \
  > "$root/EVAL_CONTAINER_ID"
printf '%s\n' "$(date -Is) ARC-1 source-disjoint code sampling started" > "$root/DISPATCHED"

exit_code=$(sudo docker wait "$container")
if [[ "$exit_code" != 0 ]] || [[ ! -f "$root/generation/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) code sampling failed; exit=$exit_code" > "$root/QUEUE_BLOCKED"
  exit 1
fi
printf '%s\n' "$(date -Is) ARC-1 code sampling complete; host visible-pair scoring pending" > "$root/QUEUE_TERMINAL"
