#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
train=$base/opencode_diffusiongemma_code_verified_expanded_4ep_20260913
benchmark=$base/opencode_diffusiongemma_code_batch_benchmark_20260913
root=$base/opencode_diffusiongemma_code_expanded_arc1eval15_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-code-expanded-arc1eval15-20260913

test -f "$root/PLAN.json"
test ! -e "$root/generation/STARTED"
printf '%s\n' "$(date -Is) queued after verified expanded code SFT" > "$root/QUEUED"
for ((attempt=0; attempt<1800; attempt++)); do
  [[ -f "$train/QUEUE_TERMINAL" || -f "$train/QUEUE_BLOCKED" ]] && break
  sleep 10
done
if [[ ! -f "$train/QUEUE_TERMINAL" ]]; then
  printf '%s\n' "$(date -Is) verified expanded code SFT did not complete cleanly" > "$root/QUEUE_BLOCKED"
  exit 1
fi

python3 - "$root" "$train" "$benchmark" <<'PY'
import hashlib, json, pathlib, sys
root, train, benchmark = (pathlib.Path(s) for s in sys.argv[1:])
plan = json.loads((root / 'PLAN.json').read_text())
panel = json.loads((root / 'data/PANEL.json').read_text())
challenges = json.loads((root / 'data/challenges.json').read_text())
training_plan = json.loads((train / 'PLAN.json').read_text())
config = json.loads((train / 'train_run/CONFIG.json').read_text())
epoch = json.loads((train / 'train_run/EPOCH_04.json').read_text())
receipt = json.loads((benchmark / 'benchmark/BENCHMARK.json').read_text())
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert plan['schema'] == 'diffusiongemma-code-multisample-panel-v1'
assert sha(train / 'PLAN.json') == plan['source_training_plan_sha256']
assert config['data_sha256'] == training_plan['data_sha256']['train.jsonl']
assert config['accepted_rows'] == training_plan['token_fitting_rows'] == plan['source_training_accepted_rows'] == 847
assert epoch['epoch'] == 4 and epoch['steps_total'] == 4 * config['accepted_rows'] and not epoch['stopped']
assert plan['panel_ids'] == panel['task_ids'] and set(challenges) == set(plan['panel_ids'])
assert plan['samples_per_task'] == 256 and plan['batch_size_policy'] == 'benchmark'
assert plan['benchmark_run_id'] == receipt['source_run_id']
assert receipt['selected_batch_size'] in (1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64)
assert sha(root / 'data/challenges.json') == plan['challenge_sha256']
assert sha(root / 'data/PANEL.json') == plan['panel_sha256']
assert sha(root / 'generator.py') == plan['generator_sha256']
assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
assert sum(len(task['test']) for task in challenges.values()) == plan['query_count']
PY
adapter_digest=$(sudo sha256sum "$train/train_run/adapter-epoch-04/adapter_model.safetensors")
python3 - "$root" "$train" "${adapter_digest%% *}" <<'PY'
import json, pathlib, sys
root, train = (pathlib.Path(s) for s in sys.argv[1:3])
digest = sys.argv[3]
(root / 'DISPATCH_RECEIPT.json').write_text(json.dumps({
    'schema': 'diffusiongemma-code-expanded-arc1eval15-dispatch-v1',
    'source_training_run_id': train.name,
    'adapter_epoch_04_sha256': digest,
    'query_labels_on_gh200': False,
}, indent=2) + '\n')
PY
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
printf '%s\n' "$(date -Is) expanded code ARC-1 sample search started" > "$root/DISPATCHED"

exit_code=$(sudo docker wait "$container")
if [[ "$exit_code" != 0 ]] || [[ ! -f "$root/generation/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) expanded code ARC-1 generation failed; exit=$exit_code" > "$root/QUEUE_BLOCKED"
  exit 1
fi
printf '%s\n' "$(date -Is) expanded code ARC-1 generation completed; host scoring pending" > "$root/QUEUE_TERMINAL"
