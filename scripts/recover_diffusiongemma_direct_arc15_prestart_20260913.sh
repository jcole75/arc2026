#!/usr/bin/env bash
# Recover only the direct-grid search after the container exited before STARTED.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
root=$base/opencode_diffusiongemma_direct_arc15_multisample256_20260913
bench=$base/opencode_diffusiongemma_direct_arc15_batch_20260913
training=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=$training/train_run/adapter-epoch-04
container=arc-diffusiongemma-direct-arc15-multisample-20260913
failed_container=${container}-prestart-failed

test -f "$bench/benchmark/COMPLETED"
test -f "$root/QUEUE_BLOCKED"
test ! -e "$root/generation/STARTED"
test ! -e "$root/generation/COMPLETED"
test ! -e "$root/QUEUE_TERMINAL"
test ! -e "$root/RECOVERY_DISPATCHED"
test ! -e "$root/QUEUE_RECOVERY.json"
test ! -e "$root/QUEUE_BLOCKED_PRESTART"
test -f "$root/data/BATCH_SELECTION.json"
test "$(sudo docker inspect -f '{{.State.Status}}' "$container")" = exited
test "$(sudo docker inspect -f '{{.State.ExitCode}}' "$container")" = 1
test -z "$(sudo docker ps --format '{{.Names}}')"

cp "$root/PLAN.json" "$root/data/PLAN.json"
adapter_digest=$(sudo sha256sum "$adapter/adapter_model.safetensors")
export DIRECT_ADAPTER_SHA256=${adapter_digest%% *}
python3 - "$root" "$bench" <<'PY'
import hashlib, json, os, pathlib, sys
root, bench = map(pathlib.Path, sys.argv[1:])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
plan = json.loads((root / 'PLAN.json').read_text())
selection = json.loads((root / 'data/BATCH_SELECTION.json').read_text())
assert sha(root / 'PLAN.json') == sha(root / 'data/PLAN.json')
assert plan['schema'] == 'diffusiongemma-direct-arc15-multisample-v1'
assert plan['run_id'] == root.name and plan['samples_per_task'] == 256
assert sha(root / 'data/PANEL.json') == plan['panel_sha256']
assert sha(root / 'data/challenges.json') == plan['challenge_sha256']
assert sha(root / 'generator.py') == plan['generator_sha256']
assert sha(root / 'prompt_builder.py') == plan['prompt_builder_sha256']
assert selection['schema'] == 'diffusiongemma-direct-arc15-batch-benchmark-v1'
assert selection['run_id'] == plan['batch_benchmark_run_id']
assert selection['selected_batch_size'] == 12
assert os.environ['DIRECT_ADAPTER_SHA256'] == plan['adapter_sha256']
assert (bench / 'benchmark/COMPLETED').is_file()
PY

sudo docker logs "$container" > "$root/PRESTART_FAILURE.log" 2>&1
sudo docker rename "$container" "$failed_container"
mv "$root/QUEUE_BLOCKED" "$root/QUEUE_BLOCKED_PRESTART"
python3 - "$root" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
receipt = {
    'schema': 'diffusiongemma-direct-arc15-prestart-recovery-v1',
    'run_id': root.name,
    'failed_container': 'arc-diffusiongemma-direct-arc15-multisample-20260913-prestart-failed',
    'reason': 'missing /data/PLAN.json; exited before generation/STARTED',
    'failed_log_sha256': sha(root / 'PRESTART_FAILURE.log'),
    'original_queue_blocked_sha256': sha(root / 'QUEUE_BLOCKED_PRESTART'),
    'staged_plan_sha256': sha(root / 'data/PLAN.json'),
    'batch_selection_sha256': sha(root / 'data/BATCH_SELECTION.json'),
    'query_labels_available_to_generator': False,
}
(root / 'QUEUE_RECOVERY.json').write_text(json.dumps(receipt, indent=2) + '\n')
PY

trap 'code=$?; if (( code != 0 )); then printf "%s recovery failed, exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$root/generator.py:/work/generator.py:ro" \
  -v "$root/prompt_builder.py:/work/eval_diffusiongemma_direct_holdout15.py:ro" \
  -v "$root/data:/data:ro" -v "$root/generation:/output" \
  arc/diffusiongemma-train:20260912 /work/generator.py > "$root/RECOVERY_CONTAINER_ID"
printf '%s direct-grid multisample recovery started\n' "$(date -Is)" > "$root/RECOVERY_DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/generation/COMPLETED"
printf '%s direct-grid multisample recovery completed\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
