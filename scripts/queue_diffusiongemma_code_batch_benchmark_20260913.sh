#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
direct=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
direct_container=arc-diffusiongemma-direct-allfamilies2-4ep-20260913
train=$base/opencode_diffusiongemma_code_shortfull_4ep_20260913
root=$base/opencode_diffusiongemma_code_batch_benchmark_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
container=arc-diffusiongemma-code-batch-benchmark-20260913

test -f "$root/PLAN.json"
test ! -e "$root/benchmark/STARTED"
printf '%s\n' "$(date -Is) queued after direct-grid training; ARC-2 no-TTT smoke deferred" > "$root/QUEUED"
if [[ ! -f "$direct/DIRECT_CONTAINER_ID" ]]; then
  printf '%s\n' "$(date -Is) direct-grid training was not dispatched" > "$root/QUEUE_BLOCKED"
  exit 1
fi
direct_exit=$(sudo docker wait "$direct_container")
if [[ "$direct_exit" != 0 ]] || [[ ! -f "$direct/train_run/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) direct-grid training did not complete cleanly; exit=$direct_exit" > "$root/QUEUE_BLOCKED"
  exit 1
fi
python3 - "$root" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
p = json.loads((root / 'PLAN.json').read_text())
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(root / 'data/challenges.json') == p['challenge_sha256']
assert sha(root / 'data/PANEL.json') == p['panel_sha256']
assert sha(root / 'benchmark.py') == p['benchmark_sha256']
assert sha(root / 'eval_diffusiongemma_code_multisample_holdout15.py') == p['prompt_builder_sha256']
assert len(json.loads((root / 'data/challenges.json').read_text())) == 15
PY
if [[ -n "$(sudo docker ps --format '{{.Names}}')" ]]; then
  printf '%s\n' "$(date -Is) another container is running; refusing GPU dispatch" > "$root/QUEUE_BLOCKED"
  exit 1
fi

sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" \
  -v "$train/train_run/adapter-epoch-04:/adapter:ro" \
  -v "$root/benchmark.py:/work/benchmark.py:ro" \
  -v "$root/eval_diffusiongemma_code_multisample_holdout15.py:/work/eval_diffusiongemma_code_multisample_holdout15.py:ro" \
  -v "$root/data:/data:ro" \
  -v "$root/benchmark:/output" \
  arc/diffusiongemma-train:20260912 /work/benchmark.py \
  > "$root/BENCHMARK_CONTAINER_ID"
printf '%s\n' "$(date -Is) batch benchmark started" > "$root/DISPATCHED"

exit_code=$(sudo docker wait "$container")
if [[ "$exit_code" != 0 ]] || [[ ! -f "$root/benchmark/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) batch benchmark failed; exit=$exit_code" > "$root/QUEUE_BLOCKED"
  exit 1
fi
printf '%s\n' "$(date -Is) batch benchmark complete" > "$root/QUEUE_TERMINAL"
