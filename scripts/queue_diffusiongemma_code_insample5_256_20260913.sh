#!/usr/bin/env bash
# Short in-sample code fit gate, queued behind the direct-grid reconstruction.
set -euo pipefail

base=/lambda/nfs/east-3/arc2026-drm/runs
prior=$base/opencode_diffusiongemma_direct_eos_exact2_recon15_20260913
training=$base/opencode_diffusiongemma_code_verified_expanded_4ep_20260913
root=$base/opencode_diffusiongemma_code_insample5_256_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
adapter=$training/train_run/adapter-epoch-04
container=arc-diffusiongemma-code-insample5-256-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s code in-sample queue failed, exit=%s\n" "$(date -Is)" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$root/PLAN.json"
test ! -e "$root/generation/STARTED"
test ! -e "$root/QUEUE_TERMINAL"
printf '%s waiting for direct reconstruction terminal\n' "$(date -Is)" > "$root/QUEUED"
for ((attempt=0; attempt<3600; attempt++)); do
  [[ -f "$prior/QUEUE_TERMINAL" || -f "$prior/QUEUE_BLOCKED" ]] && break
  sleep 10
done
test -f "$prior/QUEUE_TERMINAL"
test -f "$training/QUEUE_TERMINAL"
test -z "$(sudo -n docker ps --format '{{.Names}}')"

python3 - "$root" "$training" "$model" "$adapter" <<'PY'
import hashlib, json, pathlib, subprocess, sys
root, training, model, adapter = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan = json.loads((root / 'PLAN.json').read_text())
assert plan['schema'] == 'diffusiongemma-code-insample5-256-v1'
assert plan['run_id'] == root.name
assert plan['item_count'] == 5 and plan['samples_per_item'] == 256 and plan['batch_size'] == 8
assert plan['target_code_available_to_generator'] is False
assert sha(training / 'PLAN.json') == plan['training_plan_sha256']
assert sha(model / 'config.json') == plan['model_config_sha256']
assert sha(root / 'data/PROMPTS.json') == plan['prompts_sha256']
assert sha(root / 'data/challenges.json') == plan['challenge_sha256']
assert sha(root / 'generator.py') == plan['generator_sha256']
assert sha(root / 'run.sh') == plan['runner_sha256']
assert not (root / 'data/HOST_TARGET_CODE.json').exists()
actual = subprocess.check_output(['sudo', '-n', 'sha256sum', str(adapter / 'adapter_model.safetensors')], text=True).split()[0]
assert actual == plan['adapter_sha256']
prompts = json.loads((root / 'data/PROMPTS.json').read_text())
challenges = json.loads((root / 'data/challenges.json').read_text())
assert len(prompts) == len(challenges) == 5
assert set(challenges) == {row['item_id'] for row in prompts}
assert all(all(set(test) == {'input'} for test in task['test']) for task in challenges.values())
PY

cp "$root/PLAN.json" "$root/data/PLAN.json"
sudo -n docker run -d --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" -v "$adapter:/adapter:ro" \
  -v "$root/generator.py:/work/generator.py:ro" \
  -v "$root/data:/data:ro" -v "$root/generation:/output" \
  arc/diffusiongemma-train:20260912 /work/generator.py > "$root/CONTAINER_ID"
printf '%s code in-sample generation dispatched\n' "$(date -Is)" > "$root/DISPATCHED"
exit_code=$(sudo -n docker wait "$container")
test "$exit_code" = 0
test -f "$root/generation/COMPLETED"
printf '%s code in-sample generation completed\n' "$(date -Is)" > "$root/QUEUE_TERMINAL"
