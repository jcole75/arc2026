#!/usr/bin/env bash
# Immutable smoke/full runs for EOS-filled exact-length-pair direct-grid SFT.
set -euo pipefail

mode=${1:?expected smoke or train}
base=/lambda/nfs/east-3/arc2026-drm/runs
training=$base/opencode_diffusiongemma_direct_allfamilies2_4ep_20260913
model=/lambda/nfs/east-3/arc2026-models/diffusiongemma-26B-A4B-it-f7f5b7f5/model
if [[ "$mode" == smoke ]]; then
  root=$base/opencode_diffusiongemma_direct_eos_exact2_smoke_20260913
  prior=$base/opencode_diffusiongemma_batch_padding_diag2_20260913
else
  test "$mode" == train
  root=$base/opencode_diffusiongemma_direct_eos_exact2_4ep_20260913
  prior=$base/opencode_diffusiongemma_direct_eos_exact2_smoke_20260913
fi
container=arc-diffusiongemma-direct-eos-exact2-$mode-20260913

trap 'code=$?; if (( code != 0 )); then printf "%s EOS SFT %s failed, exit=%s\n" "$(date -Is)" "$mode" "$code" > "$root/QUEUE_BLOCKED"; fi' EXIT
test -f "$prior/QUEUE_TERMINAL"
test -f "$root/PLAN.json"
test ! -e "$root/train_run/STARTED"
python3 - "$root" "$training" "$model" "$mode" <<'PY'
import hashlib, json, pathlib, sys
root, training, model = map(pathlib.Path, sys.argv[1:4])
mode = sys.argv[4]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan = json.loads((root / 'PLAN.json').read_text())
assert plan['schema'] == 'diffusiongemma-direct-eos-exact2-sft-v1'
assert plan['mode'] == mode and plan['run_id'] == root.name
assert plan['batch_size'] == 2 and plan['epochs'] == 4
assert plan['objective'] == 'eos-fill/full-canvas-ce-only'
assert sha(training / 'data/train.jsonl') == plan['train_sha256']
assert sha(training / 'data/holdout30_ids.json') == plan['holdout_ids_sha256']
assert sha(model / 'config.json') == plan['model_config_sha256']
assert sha(root / 'train.py') == plan['trainer_sha256']
assert sha(root / 'train_diffusiongemma_direct_pilot.py') == plan['encoding_script_sha256']
assert sha(root / 'run.sh') == plan['runner_sha256']
PY
test -z "$(sudo docker ps --format '{{.Names}}')"
sudo docker run -d \
  --name "$container" --gpus all --shm-size 16g --entrypoint python3 \
  -v "$model:/model:ro" \
  -v "$training/data/train.jsonl:/data/train.jsonl:ro" \
  -v "$training/data/holdout30_ids.json:/data/holdout30_ids.json:ro" \
  -v "$root/PLAN.json:/data/PLAN.json:ro" \
  -v "$root/train.py:/work/train.py:ro" \
  -v "$root/train_diffusiongemma_direct_pilot.py:/work/train_diffusiongemma_direct_pilot.py:ro" \
  -v "$root/train_run:/output" \
  arc/diffusiongemma-train:20260912 /work/train.py > "$root/CONTAINER_ID"
printf '%s EOS SFT %s dispatched\n' "$(date -Is)" "$mode" > "$root/DISPATCHED"
exit_code=$(sudo docker wait "$container")
test "$exit_code" = 0
test -f "$root/train_run/COMPLETED"
if [[ "$mode" == smoke ]]; then
  test -f "$root/train_run/SMOKE.json"
else
  test -f "$root/train_run/adapter-epoch-04/adapter_model.safetensors"
fi
printf '%s EOS SFT %s complete\n' "$(date -Is)" "$mode" > "$root/QUEUE_TERMINAL"
