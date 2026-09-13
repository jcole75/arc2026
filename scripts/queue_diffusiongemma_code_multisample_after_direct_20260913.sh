#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
train=$base/opencode_diffusiongemma_code_shortfull_4ep_20260913
direct=$base/opencode_diffusiongemma_direct_allfamilies2_eval_holdout15_20260913
root=$base/opencode_diffusiongemma_code_multisample256_holdout15_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-code-multisample256-20260913

test -f "$root/PLAN.json"
test ! -e "$root/generation/STARTED"
printf '%s\n' "$(date -Is) queued after direct-grid evaluation" > "$root/QUEUED"

for ((attempt=0; attempt<1800; attempt++)); do
  [[ -f "$direct/QUEUE_TERMINAL" || -f "$direct/QUEUE_BLOCKED" ]] && break
  sleep 10
done
if [[ -f "$direct/QUEUE_BLOCKED" ]] || [[ ! -f "$direct/QUEUE_TERMINAL" ]]; then
  printf '%s\n' "$(date -Is) direct-grid evaluation did not complete cleanly" > "$root/QUEUE_BLOCKED"
  exit 1
fi

python3 - "$train" "$root" <<'PY'
import hashlib, json, pathlib, sys
train, root = (pathlib.Path(s) for s in sys.argv[1:])
plan = json.loads((root / 'PLAN.json').read_text())
panel = json.loads((root / 'data/PANEL.json').read_text())
challenges = json.loads((root / 'data/challenges.json').read_text())
assert plan['samples_per_task'] == 256 and plan['batch_size'] == 2
assert plan['panel_ids'] == panel['task_ids'] and set(challenges) == set(plan['panel_ids'])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(root / 'data/challenges.json') == plan['challenge_sha256']
assert sha(root / 'generator.py') == plan['generator_sha256']
assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
PY
adapter_digest=$(sudo sha256sum "$train/train_run/adapter-epoch-04/adapter_model.safetensors")
expected_digest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["adapter_sha256"])' "$root/PLAN.json")
[[ "${adapter_digest%% *}" == "$expected_digest" ]]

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
printf '%s\n' "$(date -Is) 256-samples-per-task code generation started" > "$root/DISPATCHED"

exit_code=$(sudo docker wait "$container")
if [[ "$exit_code" != 0 ]] || [[ ! -f "$root/generation/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) code sampling failed; exit=$exit_code" > "$root/QUEUE_BLOCKED"
  exit 1
fi
printf '%s\n' "$(date -Is) raw code sampling complete; host visible-pair verification pending" > "$root/QUEUE_TERMINAL"
