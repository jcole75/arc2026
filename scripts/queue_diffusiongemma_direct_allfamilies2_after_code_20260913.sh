#!/usr/bin/env bash
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
code_train=$base/opencode_diffusiongemma_code_shortfull_4ep_20260913
code_eval=$base/opencode_diffusiongemma_code_shortfull_eval_holdout15_20260913
direct=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
code_container=arc-diffusiongemma-code-shortfull-4ep-20260913
eval_container=arc-diffusiongemma-code-shortfull-eval15-20260913
direct_container=arc-diffusiongemma-direct-allfamilies2-4ep-20260913

test -f "$direct/PLAN.json"
test -f "$direct/data/train.jsonl"
test -f "$direct/data/train.holdout_audit.json"
test -f "$direct/data/holdout30_ids.json"
test -f "$direct/data/train.py"
test ! -e "$direct/train_run/STARTED"
printf '%s\n' "$(date -Is) queued after independent code generation" > "$direct/QUEUED"

code_exit=$(sudo docker wait "$code_container")
if [[ "$code_exit" != 0 ]] || [[ ! -f "$code_train/train_run/COMPLETED" ]]; then
  printf '%s\n' "$(date -Is) code training failed: exit=$code_exit" > "$direct/QUEUE_BLOCKED"
  exit 1
fi

for ((attempt=0; attempt<120; attempt++)); do
  [[ -f "$code_eval/EVAL_CONTAINER_ID" || -f "$code_eval/QUEUE_BLOCKED" ]] && break
  sleep 5
done
if [[ -f "$code_eval/EVAL_CONTAINER_ID" ]]; then
  eval_exit=$(sudo docker wait "$eval_container")
  printf '%s\n' "$(date -Is) code evaluation container exited: $eval_exit" > "$direct/PREDECESSOR_EVAL_EXIT"
elif [[ -f "$code_eval/QUEUE_BLOCKED" ]]; then
  printf '%s\n' "$(date -Is) code evaluation queue blocked before GPU dispatch" > "$direct/PREDECESSOR_EVAL_EXIT"
else
  printf '%s\n' "$(date -Is) code evaluation dispatch was not observed" > "$direct/QUEUE_BLOCKED"
  exit 1
fi

python3 - "$direct" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
plan = json.loads((root / 'PLAN.json').read_text())
data = root / 'data'
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert plan['epochs'] == 4 and plan['source_receipt']['rows'] == 2232
assert plan['source_receipt']['unique_source_tasks'] == 1116
assert plan['holdout_audit']['rows_matching_two_exact_visible_grids'] == 0
assert digest(data / 'train.jsonl') == plan['train_sha256']
assert digest(data / 'holdout30_ids.json') == plan['holdout_ids_sha256']
assert digest(data / 'train.py') == plan['train_script_sha256']
assert not (root / 'train_run/STARTED').exists()
PY

if [[ -n "$(sudo docker ps --format '{{.Names}}')" ]]; then
  printf '%s\n' "$(date -Is) another container is running; no conflicting GPU dispatch" > "$direct/QUEUE_BLOCKED"
  exit 1
fi

sudo docker run -d \
  --name "$direct_container" \
  --gpus all --shm-size 16g --entrypoint python3 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$model:/model:ro" \
  -v "$direct/data/train.py:/work/train.py:ro" \
  -v "$direct/data:/data:ro" \
  -v "$direct/train_run:/output" \
  arc/diffusiongemma-train:20260912 /work/train.py \
  > "$direct/DIRECT_CONTAINER_ID"
printf '%s\n' "$(date -Is) direct-grid training started" > "$direct/DISPATCHED"
